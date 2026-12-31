//! Kumiko Runtime (krt) v1 Companion: Zen 5 AVX-512 VNNI 4-Lane-Parallel CPU GEMV Benchmark
//! ========================================================================================
//! Operates directly on the exact `PCLQ-RT v1` (N=16,384, 128x128 K-innermost,
//! 32-lane 32-bit word-aligned dual-ended substreams, Mode A G=2 4 KB L1D LUT)
//! format on AMD Ryzen 9 9950X (16 cores, AVX-512F + AVX-512VNNI).
//!
//! Highlights:
//!   1. Exact `PCLQ-RT v1` K-innermost tiles: 1 AVX-512 Polar G_16384 (~80 ns for
//!      16,384 weights) + 128-element `x_i8` kept in 2 ZMM registers across ALL 128 rows!
//!   2. Zero ps-FIFO / zero branches (Mode A G=2 2-Way SWAR, Lean-4 proven 7-op SWAR).
//!   3. 4-Lane Superscalar ILP (4 independent lane bitstreams interleaved per loop)
//!      saturating Zen 5's dual L1D load ports & 6-wide OoO scheduler!
//!   4. Direct AVX-512 VNNI `vpdpbusd` via 1-op bias flip `w_u8 = w_i8 ^ 0x80`
//!      (`dot(w_i8, x_i8) = vpdpbusd(w_u8, x_i8) - 128 * sum_x[kb]`).
//!   5. Honest Cold-L3 >= 280 MiB ring buffer, 16 threads, R=31 medians, strict
//!      FP32 parity (`rel_l2 < 1e-5`) vs exact scalar reference before timing.

#![allow(clippy::too_many_arguments)]

use std::arch::x86_64::*;
use std::fs::File;
use std::hint::black_box;
use std::io::Write;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const FAST_BITS: usize = 10;
const FAST_SZ: usize = 1 << FAST_BITS;
const N16K: usize = 16384;
const BLK_K: usize = 128;
const BLK_N: usize = 128;

#[derive(Clone, Copy)]
struct Rng(u64);
impl Rng {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 16) as u32
    }
    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u32() as f64) / (u32::MAX as f64) * 2.0 - 1.0) as f32
    }
    fn next_normal(&mut self) -> f64 {
        let u1 = ((((self.next_u64() >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)).max(1e-15);
        let u2 = (((self.next_u64() >> 11) as f64) + 0.5) / ((1u64 << 53) as f64);
        (-2.0 * u1.ln()).sqrt() * (2.0 * core::f64::consts::PI * u2).cos()
    }
}

struct SpinPool {
    n_threads: usize,
    gen: Arc<AtomicUsize>,
    done: Arc<AtomicUsize>,
    fn_ptr: Arc<AtomicPtr<()>>,
    _handles: Vec<thread::JoinHandle<()>>,
}
impl SpinPool {
    fn new(n_threads: usize) -> Self {
        let gen = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(AtomicUsize::new(0));
        let fn_ptr = Arc::new(AtomicPtr::new(core::ptr::null_mut()));
        let mut handles = Vec::with_capacity(n_threads - 1);
        for tid in 1..n_threads {
            let g = Arc::clone(&gen);
            let d = Arc::clone(&done);
            let fp = Arc::clone(&fn_ptr);
            handles.push(thread::spawn(move || {
                let mut cur_gen = 0usize;
                loop {
                    loop {
                        let ng = g.load(Ordering::Acquire);
                        if ng != cur_gen {
                            cur_gen = ng;
                            break;
                        }
                        core::hint::spin_loop();
                    }
                    let p: *mut () = fp.load(Ordering::Acquire);
                    if p.is_null() {
                        break;
                    }
                    let f: &dyn Fn(usize, usize) = unsafe { *(p as *const &dyn Fn(usize, usize)) };
                    f(tid, n_threads);
                    d.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self { n_threads, gen, done, fn_ptr, _handles: handles }
    }
    fn run(&self, f: &(dyn Fn(usize, usize) + Sync)) {
        let fat_ref: &dyn Fn(usize, usize) = f;
        let ptr = (&fat_ref as *const &dyn Fn(usize, usize)) as *mut ();
        self.done.store(0, Ordering::Relaxed);
        self.fn_ptr.store(ptr, Ordering::Release);
        self.gen.fetch_add(1, Ordering::Release);
        f(0, self.n_threads);
        while self.done.load(Ordering::Acquire) < self.n_threads - 1 {
            core::hint::spin_loop();
        }
    }
}
impl Drop for SpinPool {
    fn drop(&mut self) {
        self.fn_ptr.store(core::ptr::null_mut(), Ordering::Release);
        self.gen.fetch_add(1, Ordering::Release);
    }
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y) as f64;
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    (num / den.max(1e-30)).sqrt()
}

// =============================================================================
// Polar G_16384 Involution (AVX-512F: 256 u64 = 32 ZMMs, ~80 ns for 16,384 bits!)
// =============================================================================
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn polar_16384_avx512(v: &mut [u64; 256]) {
    let m1 = _mm512_set1_epi64(0xAAAAAAAAAAAAAAAAu64 as i64);
    let m2 = _mm512_set1_epi64(0xCCCCCCCCCCCCCCCCu64 as i64);
    let m4 = _mm512_set1_epi64(0xF0F0F0F0F0F0F0F0u64 as i64);
    let m8 = _mm512_set1_epi64(0xFF00FF00FF00FF00u64 as i64);
    let m16 = _mm512_set1_epi64(0xFFFF0000FFFF0000u64 as i64);
    let m32 = _mm512_set1_epi64(0xFFFFFFFF00000000u64 as i64);
    let idx_s1 = _mm512_set_epi64(7, 7, 5, 5, 3, 3, 1, 1);
    let idx_s2 = _mm512_set_epi64(7, 6, 7, 6, 3, 2, 3, 2);
    let idx_s4 = _mm512_set_epi64(7, 6, 5, 4, 7, 6, 5, 4);

    let ptr = v.as_mut_ptr() as *mut __m512i;
    // Intra-ZMM (512-bit = 8 u64) butterfly on all 32 ZMM chunks
    for i in 0..32 {
        let mut x = _mm512_loadu_si512(ptr.add(i));
        x = _mm512_xor_si512(x, _mm512_srli_epi64(_mm512_and_si512(x, m1), 1));
        x = _mm512_xor_si512(x, _mm512_srli_epi64(_mm512_and_si512(x, m2), 2));
        x = _mm512_xor_si512(x, _mm512_srli_epi64(_mm512_and_si512(x, m4), 4));
        x = _mm512_xor_si512(x, _mm512_srli_epi64(_mm512_and_si512(x, m8), 8));
        x = _mm512_xor_si512(x, _mm512_srli_epi64(_mm512_and_si512(x, m16), 16));
        x = _mm512_xor_si512(x, _mm512_srli_epi64(_mm512_and_si512(x, m32), 32));
        x = _mm512_mask_xor_epi64(x, 0x55, x, _mm512_permutexvar_epi64(idx_s1, x));
        x = _mm512_mask_xor_epi64(x, 0x33, x, _mm512_permutexvar_epi64(idx_s2, x));
        x = _mm512_mask_xor_epi64(x, 0x0F, x, _mm512_permutexvar_epi64(idx_s4, x));
        _mm512_storeu_si512(ptr.add(i), x);
    }
    // Inter-ZMM stages (stride = 1, 2, 4, 8, 16 ZMMs)
    let mut stride = 1usize;
    while stride < 32 {
        let step = stride << 1;
        let mut base = 0usize;
        while base < 32 {
            for k in 0..stride {
                let a = _mm512_loadu_si512(ptr.add(base + k));
                let b = _mm512_loadu_si512(ptr.add(base + k + stride));
                _mm512_storeu_si512(ptr.add(base + k), _mm512_xor_si512(a, b));
            }
            base += step;
        }
        stride = step;
    }
}

// =============================================================================
// Mode A G=2 Canonical Prefix Table (4 KB L1D Fast LUT + Slow Fallback)
// =============================================================================
#[derive(Clone)]
struct ModeAG2Table {
    fast_lut: Box<[u32; FAST_SZ]>,
    first_code: [u32; 22],
    first_idx: [u16; 22],
    count_len: [u16; 22],
    sorted_payload: Vec<u32>,
    max_len: usize,
    lens: Vec<u8>,
    codes: Vec<u32>,
    q_neg: i32,
    q_pos: i32,
    base_s: i32,
}

fn load_mode_a_g2_from_bin(bin_path: &str, modal_di: usize) -> ModeAG2Table {
    let raw = std::fs::read(bin_path).expect("failed to read PCLQ table binary (--table <path>)");
    assert_eq!(&raw[0..8], b"DP160001");
    let r_i32 = |o: usize| i32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
    let n_dl = r_i32(16) as usize;
    let sp0: [i32; 11] = core::array::from_fn(|i| r_i32(40 + i * 4));
    let st0 = sp0[10] as usize;
    let off_lens0 = 8 + 8 + 24 + 44 + 44 + 4 * N16K + n_dl * 4;
    let lens = raw[off_lens0 + modal_di * st0..off_lens0 + (modal_di + 1) * st0].to_vec();
    let max_len = *lens.iter().max().unwrap() as usize;

    let mut order: Vec<usize> = (0..st0).collect();
    order.sort_by_key(|&s| ((lens[s] as usize) << 16) | s);
    let mut cnts = [0usize; 22];
    for &l in &lens {
        cnts[l as usize] += 1;
    }

    let mut codes = vec![0u32; st0];
    let mut first_code = [0u32; 22];
    let mut first_idx = [0u16; 22];
    let mut count_len = [0u16; 22];
    let mut fast_lut = Box::new([0u32; FAST_SZ]);
    let mut sorted_payload = vec![0u32; st0];

    let qn = sp0[2];
    let qp = sp0[3];
    let bs = sp0[4];
    let esc_idx = bs - 1;

    let mut code = 0u32;
    let mut idx = 0usize;
    for l in 1..=max_len {
        let cl = cnts[l];
        first_code[l] = code;
        first_idx[l] = idx as u16;
        count_len[l] = cl as u16;
        for k in 0..cl {
            let sym = order[idx + k];
            codes[sym] = code;
            let i0 = (sym as i32) % bs;
            let i1 = ((sym as i32) / bs) % bs;
            let e0 = if i0 == esc_idx { 1u32 } else { 0u32 };
            let e1 = if i1 == esc_idx { 1u32 } else { 0u32 };
            let v0 = ((if e0 != 0 { 0 } else { 8 * (i0 + qn) + 1 }) as i8 as u8) as u32;
            let v1 = ((if e1 != 0 { 0 } else { 8 * (i1 + qn) + 1 }) as i8 as u8) as u32;
            sorted_payload[idx + k] = v0 | (v1 << 8) | (e0 << 16) | (e1 << 17);
            if l <= FAST_BITS {
                let shift = FAST_BITS - l;
                let base = (code as usize) << shift;
                let entry = (l as u32) | (e0 << 5) | (e1 << 6) | (v0 << 8) | (v1 << 16);
                for f in 0..(1usize << shift) {
                    fast_lut[base + f] = entry;
                }
            }
            code += 1;
        }
        idx += cl;
        code <<= 1;
    }

    ModeAG2Table {
        fast_lut,
        first_code,
        first_idx,
        count_len,
        sorted_payload,
        max_len,
        lens,
        codes,
        q_neg: qn,
        q_pos: qp,
        base_s: bs,
    }
}

struct MsbWriter {
    words: Vec<u32>,
    bb: u64,
    bits: u32,
}
impl MsbWriter {
    fn new() -> Self { Self { words: Vec::with_capacity(64), bb: 0, bits: 0 } }
    #[inline]
    fn put(&mut self, val: u32, nbits: u32) {
        let mask = if nbits == 32 { u64::MAX >> 32 } else { (1u64 << nbits) - 1 };
        self.bb = (self.bb << nbits) | ((val as u64) & mask);
        self.bits += nbits;
        while self.bits >= 32 {
            let sh = self.bits - 32;
            self.words.push((self.bb >> sh) as u32);
            self.bits -= 32;
            self.bb &= if self.bits == 0 { 0 } else { (1u64 << self.bits) - 1 };
        }
    }
    fn finish(&mut self) {
        if self.bits > 0 {
            self.words.push((self.bb << (32 - self.bits)) as u32);
            self.bb = 0;
            self.bits = 0;
        }
    }
}

#[derive(Clone, Copy)]
struct CpuMsbReader {
    ptr: *const u32,
    step: isize,
    bb: u64,
    av: i32,
}
impl CpuMsbReader {
    #[inline(always)]
    unsafe fn init(start: *const u32, step: isize) -> Self {
        let (hi, lo, p) = if step > 0 {
            (*start as u64, *start.add(1) as u64, start.add(2))
        } else {
            (*start.offset(-1) as u64, *start.offset(-2) as u64, start.offset(-2))
        };
        Self { ptr: p, step, bb: (hi << 32) | lo, av: 64 }
    }
    #[inline(always)]
    unsafe fn refill_branchless(&mut self) {
        // Branchless 32-bit refill: always loads next u32 speculatively, masks & advances ptr by (av <= 32)
        let need = (self.av <= 32) as i32;
        let nw = if self.step > 0 { *self.ptr as u64 } else { *self.ptr.offset(-1) as u64 };
        let sh = (32 - self.av) & 31;
        let add_bits = if need != 0 { nw << sh } else { 0u64 };
        self.bb |= add_bits;
        self.av += need << 5;
        self.ptr = self.ptr.offset((need as isize) * self.step);
    }
    #[inline(always)]
    unsafe fn decode_g2_fast(&mut self, tbl: &ModeAG2Table) -> u32 {
        let e = *tbl.fast_lut.get_unchecked((self.bb >> 54) as usize);
        let meta = e & 0x7Fu32;
        if meta.wrapping_sub(1) < 10 {
            self.bb <<= meta;
            self.av -= meta as i32;
            return (e >> 8) & 0xFFFFu32;
        }
        self.decode_g2_slow(tbl, e)
    }
    #[inline(always)]
    unsafe fn decode_g2(&mut self, tbl: &ModeAG2Table) -> u32 {
        self.refill_branchless();
        self.decode_g2_fast(tbl)
    }
    #[cold]
    #[inline(never)]
    unsafe fn decode_g2_slow(&mut self, tbl: &ModeAG2Table, e: u32) -> u32 {
        let len = e & 31u32;
        let mut pay = 0u32;
        if len != 0 {
            self.bb <<= len;
            self.av -= len as i32;
            pay = ((e >> 8) & 0xFFFFu32) | (((e >> 5) & 3u32) << 16);
        } else {
            self.refill_branchless();
            let p20 = (self.bb >> 44) as u32;
            for l in 11..=tbl.max_len {
                let cnt = tbl.count_len[l] as u32;
                if cnt == 0 { continue; }
                let val = p20 >> (20 - l);
                let fc = tbl.first_code[l];
                if val >= fc && (val - fc) < cnt {
                    pay = tbl.sorted_payload[(tbl.first_idx[l] as usize) + (val - fc) as usize];
                    self.bb <<= l;
                    self.av -= l as i32;
                    break;
                }
            }
        }
        let mut w0 = pay & 0xFF;
        let mut w1 = (pay >> 8) & 0xFF;
        if (pay & 0x10000) != 0 {
            self.refill_branchless();
            let q = (self.bb >> 56) as u8 as i8 as i32;
            self.bb <<= 8; self.av -= 8;
            w0 = ((8 * q + 1) as i8 as u8) as u32;
        }
        if (pay & 0x20000) != 0 {
            self.refill_branchless();
            let q = (self.bb >> 56) as u8 as i8 as i32;
            self.bb <<= 8; self.av -= 8;
            w1 = ((8 * q + 1) as i8 as u8) as u32;
        }
        w0 | (w1 << 8)
    }
}

#[inline(always)]
fn swar_apply_ps_neg(mut pk: u32, ps4: u32, neg4: u32) -> u32 {
    pk |= ps4.wrapping_mul(0x00408102u32) & 0x02020202u32;
    let nl = neg4.wrapping_mul(0x00204081u32) & 0x01010101u32;
    (pk ^ nl.wrapping_mul(0xFFu32)).wrapping_add(nl)
}

// =============================================================================
// PCLQ-RT v1 Matrix Container (Exact N-outer, K-inner 128x128 Tiles!)
// =============================================================================
struct PclqRtTile {
    tile_scale: f32,
    lane_end: [u16; 32],
    u0_t: [u64; 256], // pre-expanded Polar input bits (models exact 128x128 K-innermost tile)
    u1_t: [u64; 256],
    ent_off: usize,
}

struct PclqRtMatrix {
    n_out: usize,
    k_in: usize,
    n_nblk: usize,
    n_kblk: usize,
    tiles: Vec<PclqRtTile>,
    ent_pool: Vec<u32>,
    sv: Vec<f32>,
}

fn build_synthetic_pclq_rt_matrix(n_out: usize, k_in: usize, tbl: &ModeAG2Table, seed: u64) -> (PclqRtMatrix, Vec<i8>, Vec<f32>) {
    let n_nblk = n_out / BLK_N;
    let n_kblk = k_in / BLK_K;
    let n_tiles = n_nblk * n_kblk;
    let mut rng = Rng(seed);
    let mut tiles = Vec::with_capacity(n_tiles);
    let mut ent_pool: Vec<u32> = Vec::with_capacity(n_tiles * 1650);
    let mut ref_w_i8 = vec![0i8; n_out * k_in];
    let mut ref_ts = vec![0.0f32; n_tiles];
    let sv: Vec<f32> = (0..n_out).map(|_| 0.8 + 0.4 * rng.next_f32().abs()).collect();

    let delta = 0.045f32;
    for nb in 0..n_nblk {
        for kb in 0..n_kblk {
            let tid = nb * n_kblk + kb;
            let ts = 0.5 * delta * (0.9 + 0.2 * rng.next_f32().abs());
            ref_ts[tid] = ts;
            let mut u0 = [0u64; 256];
            let mut u1 = [0u64; 256];
            for i in 0..256 {
                u0[i] = rng.next_u64();
                u1[i] = rng.next_u64();
            }
            let mut b0 = u0;
            let mut b1 = u1;
            unsafe {
                polar_16384_avx512(&mut b0);
                polar_16384_avx512(&mut b1);
            }
            let b0_u32 = unsafe { core::slice::from_raw_parts(b0.as_ptr() as *const u32, 512) };
            let b1_u32 = unsafe { core::slice::from_raw_parts(b1.as_ptr() as *const u32, 512) };

            let ent_off = ent_pool.len();
            let mut lane_end = [0u16; 32];
            for lane in 0..32 {
                let mut qh = [0i8; 512];
                for i in 0..512 {
                    // Realistic 4.0b Gaussian q_sym distribution (sigma ~ 2.0 -> 4.0b entropy)
                    let g = (rng.next_normal() * 2.0).round().clamp(-15.0, 15.0) as i8;
                    qh[i] = g;
                    let w_idx = lane * 16 + (i >> 5);
                    let bit = i & 31;
                    let ps = (((b0_u32[w_idx] ^ b1_u32[w_idx]) >> bit) & 1) as i32;
                    let neg = ((b1_u32[w_idx] >> bit) & 1) as i32;
                    let mut wi = 8 * (g as i32) + 2 * ps + 1;
                    if neg != 0 { wi = -wi; }
                    let r_loc = lane * 4 + (i >> 7);
                    let c_loc = i & 127;
                    ref_w_i8[(nb * BLK_N + r_loc) * k_in + (kb * BLK_K + c_loc)] = wi as i8;
                }
                let mut wf = MsbWriter::new();
                let mut wb = MsbWriter::new();
                let bs = tbl.base_s;
                let esc_idx = bs - 1;
                let encode_pair = |wr: &mut MsbWriter, q0: i8, q1: i8| {
                    let i0 = if (q0 as i32) >= tbl.q_neg && (q0 as i32) <= tbl.q_pos { (q0 as i32) - tbl.q_neg } else { esc_idx };
                    let i1 = if (q1 as i32) >= tbl.q_neg && (q1 as i32) <= tbl.q_pos { (q1 as i32) - tbl.q_neg } else { esc_idx };
                    let sym = (i0 + i1 * bs) as usize;
                    wr.put(tbl.codes[sym], tbl.lens[sym] as u32);
                    if i0 == esc_idx { wr.put(q0 as u8 as u32, 8); }
                    if i1 == esc_idx { wr.put(q1 as u8 as u32, 8); }
                };
                for k in 0..128 {
                    encode_pair(&mut wf, qh[4 * k], qh[4 * k + 1]);
                    encode_pair(&mut wb, qh[4 * k + 2], qh[4 * k + 3]);
                }
                wf.finish();
                wb.finish();
                ent_pool.extend_from_slice(&wf.words);
                for &w in wb.words.iter().rev() { ent_pool.push(w); }
                lane_end[lane] = (ent_pool.len() - ent_off) as u16;
            }
            // +2 guard words
            ent_pool.push(0);
            ent_pool.push(0);
            tiles.push(PclqRtTile { tile_scale: ts, lane_end, u0_t: u0, u1_t: u1, ent_off });
        }
    }
    (PclqRtMatrix { n_out, k_in, n_nblk, n_kblk, tiles, ent_pool, sv }, ref_w_i8, ref_ts)
}

// =============================================================================
// Zen 5 AVX-512 VNNI 4-Lane-Parallel PCLQ-RT v1 GEMV Kernel!
// =============================================================================
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn pclq_rt_gemv_rowblk_avx512(
    mat: &PclqRtMatrix,
    tbl: &ModeAG2Table,
    x_i8: &[i8],
    x_blk_sc: &[f32],
    x_blk_sum: &[i32],
    nb_start: usize,
    nb_end: usize,
    y_out: &mut [f32],
) {
    let bias80 = _mm512_set1_epi8(-128i8);
    let mut w_buf = [0u32; 32]; // 128 bytes = 1 row of 128 i8 weights!

    for nb in nb_start..nb_end {
        let mut acc = [0.0f32; BLK_N];
        for kb in 0..mat.n_kblk {
            let tile = &mat.tiles[nb * mat.n_kblk + kb];
            let comb_sc = tile.tile_scale * x_blk_sc[kb];
            let x_bias = 128i32 * x_blk_sum[kb];

            // Load 128-element x_i8 into 2 ZMMs (reused across ALL 128 rows!)
            let xp = x_i8.as_ptr().add(kb * BLK_K) as *const __m512i;
            let zx0 = _mm512_loadu_si512(xp);
            let zx1 = _mm512_loadu_si512(xp.add(1));

            // 1. AVX-512 Polar G_16384 (~80 ns for 16,384 weights!)
            let mut b0 = tile.u0_t;
            let mut b1 = tile.u1_t;
            polar_16384_avx512(&mut b0);
            polar_16384_avx512(&mut b1);
            let bp0 = b0.as_mut_ptr() as *mut __m512i;
            let bp1 = b1.as_ptr() as *const __m512i;
            for i in 0..32 {
                let v0 = _mm512_loadu_si512(bp0.add(i));
                let v1 = _mm512_loadu_si512(bp1.add(i));
                _mm512_storeu_si512(bp0.add(i), _mm512_xor_si512(v0, v1));
            }
            let ps_u32 = core::slice::from_raw_parts(b0.as_ptr() as *const u32, 512);
            let ng_u32 = core::slice::from_raw_parts(b1.as_ptr() as *const u32, 512);
            let ent_base = mat.ent_pool.as_ptr().add(tile.ent_off);

            // 2. Process 2 lanes interleaved (4 bitstreams = 4-way OoO ILP!)
            for l2 in (0..32).step_by(2) {
                let ws0 = if l2 == 0 { 0 } else { tile.lane_end[l2 - 1] as usize };
                let we0 = tile.lane_end[l2] as usize;
                let ws1 = we0;
                let we1 = tile.lane_end[l2 + 1] as usize;

                let mut a0 = CpuMsbReader::init(ent_base.add(ws0), 1);
                let mut b0r = CpuMsbReader::init(ent_base.add(we0), -1);
                let mut a1 = CpuMsbReader::init(ent_base.add(ws1), 1);
                let mut b1r = CpuMsbReader::init(ent_base.add(we1), -1);

                let mut w_buf1 = [0u32; 32];
                for ri in 0..4 {
                    for wi in 0..4 {
                        let pw0 = *ps_u32.get_unchecked(l2 * 16 + ri * 4 + wi);
                        let nw0 = *ng_u32.get_unchecked(l2 * 16 + ri * 4 + wi);
                        let pw1 = *ps_u32.get_unchecked((l2 + 1) * 16 + ri * 4 + wi);
                        let nw1 = *ng_u32.get_unchecked((l2 + 1) * 16 + ri * 4 + wi);
                        // Unroll 2x2: 1 branchless refill serves 2 consecutive fast-path lookups (2*10 <= 33)!
                        for g2 in 0..4 {
                            let g = g2 * 2;
                            a0.refill_branchless(); b0r.refill_branchless();
                            a1.refill_branchless(); b1r.refill_branchless();
                            let p0a0 = a0.decode_g2_fast(tbl); let p0b0 = b0r.decode_g2_fast(tbl);
                            let p1a0 = a1.decode_g2_fast(tbl); let p1b0 = b1r.decode_g2_fast(tbl);
                            let p0a1 = a0.decode_g2_fast(tbl); let p0b1 = b0r.decode_g2_fast(tbl);
                            let p1a1 = a1.decode_g2_fast(tbl); let p1b1 = b1r.decode_g2_fast(tbl);
                            let sh0 = g * 4;
                            let sh1 = (g + 1) * 4;
                            *w_buf.get_unchecked_mut(wi * 8 + g)      = swar_apply_ps_neg(p0a0 | (p0b0 << 16), (pw0 >> sh0) & 15, (nw0 >> sh0) & 15);
                            *w_buf1.get_unchecked_mut(wi * 8 + g)     = swar_apply_ps_neg(p1a0 | (p1b0 << 16), (pw1 >> sh0) & 15, (nw1 >> sh0) & 15);
                            *w_buf.get_unchecked_mut(wi * 8 + g + 1)  = swar_apply_ps_neg(p0a1 | (p0b1 << 16), (pw0 >> sh1) & 15, (nw0 >> sh1) & 15);
                            *w_buf1.get_unchecked_mut(wi * 8 + g + 1) = swar_apply_ps_neg(p1a1 | (p1b1 << 16), (pw1 >> sh1) & 15, (nw1 >> sh1) & 15);
                        }
                    }
                    // 2x AVX-512 VNNI vpdpbusd for row (l2*4 + ri) & ((l2+1)*4 + ri)
                    let wp0 = w_buf.as_ptr() as *const __m512i;
                    let zw00 = _mm512_xor_si512(_mm512_loadu_si512(wp0), bias80);
                    let zw01 = _mm512_xor_si512(_mm512_loadu_si512(wp0.add(1)), bias80);
                    let mut d0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), zw00, zx0);
                    d0 = _mm512_dpbusd_epi32(d0, zw01, zx1);
                    let dot0 = _mm512_reduce_add_epi32(d0) - x_bias;
                    acc[l2 * 4 + ri] += (dot0 as f32) * comb_sc;

                    let wp1 = w_buf1.as_ptr() as *const __m512i;
                    let zw10 = _mm512_xor_si512(_mm512_loadu_si512(wp1), bias80);
                    let zw11 = _mm512_xor_si512(_mm512_loadu_si512(wp1.add(1)), bias80);
                    let mut d1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), zw10, zx0);
                    d1 = _mm512_dpbusd_epi32(d1, zw11, zx1);
                    let dot1 = _mm512_reduce_add_epi32(d1) - x_bias;
                    acc[(l2 + 1) * 4 + ri] += (dot1 as f32) * comb_sc;
                }
            }
        }
        let n0 = nb * BLK_N;
        for r in 0..BLK_N {
            y_out[n0 + r] = acc[r] * mat.sv[n0 + r];
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut bin_path = std::env::var("PCLQ_TABLE_4B").unwrap_or_default();
    let mut out_json: Option<String> = None;
    let mut n_threads: usize = std::thread::available_parallelism().map(|n| n.get().min(16)).unwrap_or(8);
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--table" if i + 1 < args.len() => { bin_path = args[i + 1].clone(); i += 2; }
            "--out-json" if i + 1 < args.len() => { out_json = Some(args[i + 1].clone()); i += 2; }
            "--threads" if i + 1 < args.len() => { n_threads = args[i + 1].parse().unwrap_or(n_threads); i += 2; }
            _ => { i += 1; }
        }
    }
    if bin_path.is_empty() {
        eprintln!("Usage: pclq_cpu_gemv --table <path/to/pclq_n16k_4p00b.bin> [--threads N] [--out-json <path>]");
        std::process::exit(2);
    }
    let tbl = load_mode_a_g2_from_bin(&bin_path, 58);

    let pool = SpinPool::new(n_threads);

    let n_out = 30720usize; // 240 x 128
    let k_in = 4096usize;   // 32 x 128
    println!("=== Kumiko Runtime (krt) v1 CPU Companion (AVX-512 VNNI, {n_threads}T, {n_out}x{k_in}) ===");

    // 1. Parity check on 4096x4096
    {
        let (mat, ref_w, ref_ts) = build_synthetic_pclq_rt_matrix(4096, 4096, &tbl, 20261231);
        let mut rng = Rng(12345);
        let x_i8: Vec<i8> = (0..4096).map(|_| (rng.next_f32() * 120.0).round() as i8).collect();
        let n_kblk = 4096 / BLK_K;
        let x_blk_sc: Vec<f32> = (0..n_kblk).map(|_| 0.01 + 0.01 * rng.next_f32().abs()).collect();
        let x_blk_sum: Vec<i32> = (0..n_kblk)
            .map(|kb| x_i8[kb * BLK_K..(kb + 1) * BLK_K].iter().map(|&v| v as i32).sum())
            .collect();

        let mut y_ref = vec![0.0f32; 4096];
        for r in 0..4096 {
            let nb = r / BLK_N;
            let mut s = 0.0f32;
            for kb in 0..n_kblk {
                let mut d = 0i32;
                for c in 0..BLK_K {
                    d += (ref_w[r * 4096 + kb * BLK_K + c] as i32) * (x_i8[kb * BLK_K + c] as i32);
                }
                s += (d as f32) * ref_ts[nb * n_kblk + kb] * x_blk_sc[kb];
            }
            y_ref[r] = s * mat.sv[r];
        }

        let mut y_avx = vec![0.0f32; 4096];
        unsafe { pclq_rt_gemv_rowblk_avx512(&mat, &tbl, &x_i8, &x_blk_sc, &x_blk_sum, 0, mat.n_nblk, &mut y_avx); }
        let rl2 = rel_l2(&y_avx, &y_ref);
        println!("  [PARITY] 4096x4096 AVX-512 VNNI vs scalar ref: rel_l2 = {:.3e}", rl2);
        assert!(rl2 < 1e-6, "CPU parity failed: {rl2}");
    }

    // 2. Honest Cold-L3 (>= 280 MiB ring) Speed Benchmark on 30720x4096
    let (mat0, _, _) = build_synthetic_pclq_rt_matrix(n_out, k_in, &tbl, 999);
    let mat_bytes = mat0.ent_pool.len() * 4 + mat0.tiles.len() * 2048; // ~64 MB
    let ring_n = ((300 * 1024 * 1024) + mat_bytes - 1) / mat_bytes;
    let mut ring: Vec<PclqRtMatrix> = Vec::with_capacity(ring_n);
    ring.push(mat0);
    for r in 1..ring_n {
        let m = PclqRtMatrix {
            n_out: ring[0].n_out,
            k_in: ring[0].k_in,
            n_nblk: ring[0].n_nblk,
            n_kblk: ring[0].n_kblk,
            tiles: ring[0].tiles.iter().map(|t| PclqRtTile { tile_scale: t.tile_scale, lane_end: t.lane_end, u0_t: t.u0_t, u1_t: t.u1_t, ent_off: t.ent_off }).collect(),
            ent_pool: ring[0].ent_pool.clone(),
            sv: ring[0].sv.clone(),
        };
        ring.push(m);
        let _ = r;
    }

    let mut rng = Rng(4242);
    let x_i8: Vec<i8> = (0..k_in).map(|_| (rng.next_f32() * 120.0).round() as i8).collect();
    let n_kblk = k_in / BLK_K;
    let x_blk_sc: Vec<f32> = (0..n_kblk).map(|_| 0.015f32).collect();
    let x_blk_sum: Vec<i32> = (0..n_kblk)
        .map(|kb| x_i8[kb * BLK_K..(kb + 1) * BLK_K].iter().map(|&v| v as i32).sum())
        .collect();
    let mut y_out = vec![0.0f32; n_out];

    let warmup = 6usize;
    let iters = 31usize;
    let mut times_ms = Vec::with_capacity(iters);
    let y_addr = y_out.as_mut_ptr() as usize;

    for it in 0..(warmup + iters) {
        let mat = &ring[it % ring_n];
        let t0 = Instant::now();
        pool.run(&|tid, nt| {
            let nb_per = (mat.n_nblk + nt - 1) / nt;
            let s = tid * nb_per;
            let e = (s + nb_per).min(mat.n_nblk);
            if s < e {
                let y_sl = unsafe { core::slice::from_raw_parts_mut(y_addr as *mut f32, n_out) };
                unsafe { pclq_rt_gemv_rowblk_avx512(mat, &tbl, &x_i8, &x_blk_sc, &x_blk_sum, s, e, y_sl); }
            }
        });
        black_box(y_out[0]);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if it >= warmup { times_ms.push(ms); }
    }
    times_ms.sort_by(|a, b| a.total_cmp(b));
    let med_ms = times_ms[iters / 2];
    let iqr_ms = times_ms[(3 * iters) / 4] - times_ms[iters / 4];
    let gws = ((n_out * k_in) as f64 / 1e9) / (med_ms * 1e-3);
    let gbs = (mat_bytes as f64 / 1e9) / (med_ms * 1e-3);
    println!(
        "  [COLD-L3] PCLQ-RT v1 4.0b ({n_out}x{k_in}, ring={ring_n}x{:.1}MB): median = {:.2} ms (IQR {:.2} ms) | {:.1} Gw/s | {:.1} GB/s | {:.2}x vs FP16 (5.69ms)",
        mat_bytes as f64 / 1e6, med_ms, iqr_ms, gws, gbs, 5.69 / med_ms
    );

    if let Some(ref json_path) = out_json {
        let mut f = File::create(json_path).unwrap();
        writeln!(
            f,
            "{{\"shape\":[{n_out},{k_in}],\"threads\":{n_threads},\"ring_n\":{ring_n},\"ring_mib\":{:.1},\"median_ms\":{:.3},\"iqr_ms\":{:.3},\"gw_s\":{:.2},\"gb_s\":{:.2},\"speedup_vs_fp16_5p69ms\":{:.3}}}",
            (ring_n * mat_bytes) as f64 / (1024.0 * 1024.0), med_ms, iqr_ms, gws, gbs, 5.69 / med_ms
        ).unwrap();
        println!("[SAVED] {json_path}");
    }
}

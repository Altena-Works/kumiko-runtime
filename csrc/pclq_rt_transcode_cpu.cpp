// ==============================================================================
// pclq_rt_transcode_cpu.cpp — Multi-Threaded C++ PCLQ-RT v1 Transcoder & Verifier
// ==============================================================================
// Deterministic, 100% bit-exact (`max_diff == 0.0`) CPU transcoder converting
// archive `pclq_n16k_prefix_v1` tensors into warp-parallel `PCLQ-RT v1` tiles:
//   - N-outer, K-inner tile ordering for contiguous VRAM streaming along K
//   - Exact Polar Kronecker Transpose (u_br -> u_br^T) verified per tile
//   - 32-lane word-aligned dual-ended substreams (forward `p_fwd++`, reversed
//     backward `--p_bwd`, +2 guard words, 16-byte tile alignment)
//   - Supports ALL PCLQ modes & bitrates:
//       Mode 0 (MODE_A_G2):    3.5-8.0 bpw Direct 2-Way G=2 SWAR (+ b_raw=0..3)
//       Mode 1 (MODE_A_G3):    3.0 bpw     Direct 2-Way G=3 SWAR
//       Mode 2 (MODE_B_DUALPS): 1.5-2.5 bpw Dual-Stream ps-Split (RLE + RLE/G4)
//   - Sparse FP32 outlier safety net for any |q_sym| > 15 when b_raw == 0
// ==============================================================================

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define DLLEXPORT extern "C" __declspec(dllexport)
#else
#define DLLEXPORT extern "C" __attribute__((visibility("default")))
#endif

static constexpr int N16K = 16384;
static constexpr int FAST_BITS = 10;
static constexpr int FAST_SIZE = 1024;
static constexpr int MAX_CANON_STRIDE = 22;

struct StreamSpec {
    int32_t mode;      // 0 = Group, 1 = RLE-Zero
    int32_t g;         // Group: g, RLE: max_run
    int32_t q_neg;
    int32_t q_pos;
    int32_t base_s;    // Group: n_core+1, RLE: n_nz
    int32_t pad_idx;   // Group: pad_idx, RLE: n_nz_vals
    int32_t nz_vals[4];
    int32_t tbl_stride;
};

static inline uint32_t popcnt32(uint32_t x) {
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return (((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24;
}

static inline uint32_t polar_butterfly_32(uint32_t w) {
    w ^= (w & 0xAAAAAAAAu) >> 1;
    w ^= (w & 0xCCCCCCCCu) >> 2;
    w ^= (w & 0xF0F0F0F0u) >> 4;
    w ^= (w & 0xFF00FF00u) >> 8;
    w ^= (w & 0xFFFF0000u) >> 16;
    return w;
}

static inline void polar_16384_cpu(uint32_t w[512]) {
    for (int i = 0; i < 512; ++i) w[i] = polar_butterfly_32(w[i]);
    for (int stride = 1; stride < 512; stride <<= 1) {
        int step = stride << 1;
        for (int base = 0; base < 512; base += step) {
            for (int k = 0; k < stride; ++k) {
                w[base + k] ^= w[base + k + stride];
            }
        }
    }
}

static inline uint32_t compress_info_bits(uint32_t val, uint32_t mask) {
    if (mask == 0u) return 0u;
    if (mask == 0xFFFFFFFFu) return val;
    uint32_t out = 0u, out_bit = 1u, m = mask;
    while (m) {
        uint32_t lsb = m & (0u - m);
        if (val & lsb) out |= out_bit;
        out_bit <<= 1;
        m ^= lsb;
    }
    return out;
}

static inline uint32_t expand_info_bits(uint32_t bits, uint32_t mask, uint32_t dither_word) {
    if (mask == 0u) return dither_word;
    if (mask == 0xFFFFFFFFu) return bits;
    uint32_t out = dither_word & ~mask;
    uint32_t m = mask;
    uint32_t src = bits;
    while (m) {
        uint32_t lsb = m & (0u - m);
        if (src & 1u) out |= lsb;
        src >>= 1;
        m ^= lsb;
    }
    return out;
}

static inline uint32_t read_bits_lsb_u8(const uint8_t* src, uint32_t bit_pos, int n_bits) {
    uint32_t out = 0u;
    for (int k = 0; k < n_bits; ++k) {
        uint32_t bp = bit_pos + (uint32_t)k;
        if ((src[bp >> 3] >> (bp & 7u)) & 1u) out |= (1u << k);
    }
    return out;
}

static inline void write_bits_lsb_u32(uint32_t* dst, uint32_t bit_pos, uint32_t val, int n_bits) {
    if (n_bits <= 0) return;
    uint32_t w = bit_pos >> 5;
    uint32_t b = bit_pos & 31u;
    uint32_t mask = (n_bits == 32) ? 0xFFFFFFFFu : ((1u << n_bits) - 1u);
    val &= mask;
    dst[w] |= (val << b);
    if (b + (uint32_t)n_bits > 32u) {
        dst[w + 1] |= (val >> (32u - b));
    }
}

static inline uint32_t read_bits_lsb_u32(const uint32_t* src, uint32_t bit_pos, int n_bits) {
    if (n_bits <= 0) return 0u;
    uint32_t w = bit_pos >> 5;
    uint32_t b = bit_pos & 31u;
    uint32_t v = src[w] >> b;
    if (b + (uint32_t)n_bits > 32u) {
        v |= src[w + 1] << (32u - b);
    }
    uint32_t mask = (n_bits == 32) ? 0xFFFFFFFFu : ((1u << n_bits) - 1u);
    return v & mask;
}

static inline uint32_t peek20_dir_u8(const uint8_t* src, int bit_pos, int dir, int var_start, int total_bits) {
    uint32_t out = 0u;
    int p = bit_pos;
    for (int i = 0; i < 20; ++i) {
        uint32_t bit = 0u;
        if (p >= var_start && p < total_bits) {
            bit = (src[(uint32_t)p >> 3] >> ((uint32_t)p & 7u)) & 1u;
        }
        out = (out << 1) | bit;
        p += dir;
    }
    return out;
}

static inline uint8_t read_u8_msb_dir_u8(const uint8_t* src, int& bit_pos, int dir) {
    uint32_t v = 0u;
    for (int i = 0; i < 8; ++i) {
        uint32_t bp = (uint32_t)bit_pos;
        v = (v << 1) | ((src[bp >> 3] >> (bp & 7u)) & 1u);
        bit_pos += dir;
    }
    return (uint8_t)v;
}

static inline int decode_canon_sym_archive(
    const uint8_t* pkt, int& bp, int dir, int var_start, int total_bits,
    const uint32_t* fast_lut, const uint32_t* first_code,
    const uint16_t* first_idx, const uint16_t* count_len,
    const uint16_t* sorted_syms, int max_len
) {
    uint32_t p20 = peek20_dir_u8(pkt, bp, dir, var_start, total_bits);
    uint32_t e = fast_lut[p20 >> (20 - FAST_BITS)];
    uint32_t l = e & 31u;
    if (l != 0u) {
        bp += dir * (int)l;
        return (int)(e >> 5);
    }
    for (int len = FAST_BITS + 1; len <= max_len; ++len) {
        uint32_t cnt = (uint32_t)count_len[len];
        if (cnt == 0u) continue;
        uint32_t val = p20 >> (20 - len);
        uint32_t fc = first_code[len];
        if (val >= fc && (val - fc) < cnt) {
            bp += dir * len;
            return (int)sorted_syms[(uint32_t)first_idx[len] + (val - fc)];
        }
    }
    return 0;
}

static void unpack_stream_archive(
    const uint8_t* pkt, int start_bp, int dir, int var_start, int total_bits,
    int m_out, const StreamSpec& sp,
    const uint32_t* fast_lut, const uint32_t* first_code,
    const uint16_t* first_idx, const uint16_t* count_len,
    const uint16_t* sorted_syms, int max_len,
    int8_t* out_qh
) {
    int bp = start_bp;
    int out_cnt = 0;
    if (sp.mode == 0) {
        const int g = sp.g, qn = sp.q_neg, bs = sp.base_s, esc_idx = bs - 1;
        const int ng = (m_out + g - 1) / g;
        for (int grp = 0; grp < ng; ++grp) {
            int sym = decode_canon_sym_archive(pkt, bp, dir, var_start, total_bits,
                fast_lut, first_code, first_idx, count_len, sorted_syms, max_len);
            for (int k = 0; k < g; ++k) {
                int idx = sym % bs;
                sym /= bs;
                if (out_cnt < m_out) {
                    if (idx == esc_idx) out_qh[out_cnt++] = (int8_t)read_u8_msb_dir_u8(pkt, bp, dir);
                    else out_qh[out_cnt++] = (int8_t)(idx + qn);
                }
            }
        }
    } else {
        const int max_run = sp.g, n_nz = sp.base_s, zrun_sym = max_run * n_nz;
        while (out_cnt < m_out) {
            int sym = decode_canon_sym_archive(pkt, bp, dir, var_start, total_bits,
                fast_lut, first_code, first_idx, count_len, sorted_syms, max_len);
            if (sym == zrun_sym) {
                int emit = m_out - out_cnt;
                if (emit > max_run) emit = max_run;
                for (int r = 0; r < emit; ++r) out_qh[out_cnt++] = 0;
            } else {
                int r = sym / n_nz;
                int j = sym - r * n_nz;
                for (int k = 0; k < r; ++k) out_qh[out_cnt++] = 0;
                if (j == n_nz - 1) out_qh[out_cnt++] = (int8_t)read_u8_msb_dir_u8(pkt, bp, dir);
                else out_qh[out_cnt++] = (int8_t)sp.nz_vals[j];
            }
        }
    }
}

// MSB-first uint32 bit writer for PCLQ-RT v1 lane substreams
struct MsbU32Writer {
    std::vector<uint32_t> words;
    uint64_t bb = 0ull;
    int bits_in = 0;

    inline void reset() { words.clear(); bb = 0ull; bits_in = 0; }
    inline void put(uint32_t val, int nbits) {
        if (nbits <= 0) return;
        uint64_t mask = (nbits == 32) ? 0xFFFFFFFFull : ((1ull << nbits) - 1ull);
        bb = (bb << nbits) | ((uint64_t)val & mask);
        bits_in += nbits;
        while (bits_in >= 32) {
            int shift = bits_in - 32;
            words.push_back((uint32_t)(bb >> shift));
            bits_in -= 32;
            bb &= (bits_in == 0) ? 0ull : ((1ull << bits_in) - 1ull);
        }
    }
    inline void finish() {
        if (bits_in > 0) {
            words.push_back((uint32_t)(bb << (32 - bits_in)));
            bb = 0ull;
            bits_in = 0;
        }
    }
};

// Encode group-coded stream (G=2, G=3, G=4) into MsbU32Writer
static void encode_group_stream_u32(
    const int8_t* vals, int m, const StreamSpec& sp,
    const uint8_t* lens, const uint32_t* codes, MsbU32Writer& wr
) {
    const int g = sp.g, qn = sp.q_neg, qp = sp.q_pos, bs = sp.base_s;
    const int esc_idx = bs - 1, pad_idx = sp.pad_idx;
    const int ng = (m + g - 1) / g;
    for (int grp = 0; grp < ng; ++grp) {
        int sym = 0, mult = 1;
        int n_esc = 0;
        uint8_t esc_bytes[4];
        for (int k = 0; k < g; ++k) {
            int pos = grp * g + k;
            int idx;
            if (pos < m) {
                int q = (int)vals[pos];
                if (q >= qn && q <= qp) idx = q - qn;
                else { idx = esc_idx; esc_bytes[n_esc++] = (uint8_t)(int8_t)q; }
            } else {
                idx = pad_idx;
            }
            sym += idx * mult;
            mult *= bs;
        }
        wr.put(codes[sym], (int)lens[sym]);
        for (int e = 0; e < n_esc; ++e) wr.put((uint32_t)esc_bytes[e], 8);
    }
    wr.finish();
}

// Encode RLE-Zero stream into MsbU32Writer
static void encode_rle_stream_u32(
    const int8_t* vals, int m, const StreamSpec& sp,
    const uint8_t* lens, const uint32_t* codes, MsbU32Writer& wr
) {
    const int max_run = sp.g, n_nz = sp.base_s, n_nz_vals = sp.pad_idx;
    const int zrun_sym = max_run * n_nz;
    int i = 0;
    while (i < m) {
        int r = 0;
        while (r < max_run && (i + r) < m && vals[i + r] == 0) ++r;
        if (r == max_run || (i + r) == m) {
            wr.put(codes[zrun_sym], (int)lens[zrun_sym]);
            i += r;
        } else {
            int q = (int)vals[i + r];
            int j = n_nz - 1;
            for (int k = 0; k < n_nz_vals; ++k) {
                if (sp.nz_vals[k] == q) { j = k; break; }
            }
            int sym = r * n_nz + j;
            wr.put(codes[sym], (int)lens[sym]);
            if (j == n_nz - 1) wr.put((uint32_t)(uint8_t)(int8_t)q, 8);
            i += r + 1;
        }
    }
    wr.finish();
}

struct OutlierEntry {
    int32_t n;
    int32_t k;
    float dv;
};

struct PackedTileBuf {
    std::vector<uint8_t> bytes;
    std::vector<OutlierEntry> outliers;
    int err_code = 0;
};

// ==============================================================================
// EXPORT 1: Transcode entire archive tensor [n_kblk, n_nblk] -> PCLQ-RT v1
// ==============================================================================
DLLEXPORT int pclq_rt_pack_tensor_cpu(
    const uint8_t*  pkt_in,          // [n_kblk * n_nblk * total_bytes]
    const uint16_t* tile_rms_f16,    // [n_kblk * n_nblk] IEEE FP16 bits
    const float*    delta_list,      // [n_dl]
    const uint32_t* info_mask_br,    // [2 * 512]
    const uint32_t* dither_br,       // [2 * 512]
    const uint16_t* prefix_popc_br,  // [2 * 512]
    const uint32_t* info_mask_T,     // [2 * 512] transposed K-inner
    const uint16_t* prefix_popc_T,   // [2 * 512] transposed K-inner
    // Archive decode tables (all n_dl)
    const uint32_t* arch_flut0, const uint32_t* arch_fc0, const uint16_t* arch_fi0,
    const uint16_t* arch_cl0,   const uint16_t* arch_ss0, int arch_ml0,
    const uint32_t* arch_flut1, const uint32_t* arch_fc1, const uint16_t* arch_fi1,
    const uint16_t* arch_cl1,   const uint16_t* arch_ss1, int arch_ml1,
    const int32_t*  sp0_arr,         // [11]
    const int32_t*  sp1_arr,         // [11]
    // Modal RT encode tables (single codebook per stream)
    int rt_mode,                     // 0=MODE_A_G2, 1=MODE_A_G3, 2=MODE_B_DUALPS
    const uint8_t*  rt_lens0, const uint32_t* rt_codes0,
    const uint8_t*  rt_lens1, const uint32_t* rt_codes1,
    int n_kblk, int n_nblk, int blk_k, int blk_n,
    int total_bytes, int k0, int k1, int b_raw,
    // Outputs (caller allocates generous out_buf or queries size first if out_buf == nullptr)
    uint8_t*  out_buf,
    uint64_t  out_buf_cap,
    uint32_t* out_tile_off_16b,      // [n_nblk * n_kblk + 1]
    uint64_t* out_total_bytes,
    uint32_t* out_max_tile_bytes,
    int32_t*  out_n_outliers,
    int32_t*  out_ol_n,              // [ol_cap]
    int32_t*  out_ol_k,              // [ol_cap]
    float*    out_ol_dv,             // [ol_cap]
    int32_t   ol_cap
) {
    auto load_sp = [](const int32_t* a) -> StreamSpec {
        StreamSpec s;
        s.mode = a[0]; s.g = a[1]; s.q_neg = a[2]; s.q_pos = a[3];
        s.base_s = a[4]; s.pad_idx = a[5];
        for (int i = 0; i < 4; ++i) s.nz_vals[i] = a[6 + i];
        s.tbl_stride = a[10];
        return s;
    };
    StreamSpec sp0 = load_sp(sp0_arr);
    StreamSpec sp1 = load_sp(sp1_arr);

    const int n_tiles = n_kblk * n_nblk;
    const int total_bits = total_bytes * 8;
    const int raw_start = 8 + k0 + k1;
    const int var_start = raw_start + b_raw * N16K;
    const uint32_t polar_u32_cnt = (uint32_t)((k0 + k1 + 31) / 32);
    const uint32_t raw_u32_cnt = (uint32_t)(512 * b_raw);
    const int shape_id = (blk_k == 128 && blk_n == 128) ? 0 : 1;

    auto f16_to_f32 = [](uint16_t h) -> float {
        uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
        uint32_t exp  = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x03FFu;
        uint32_t f;
        if (exp == 0u) {
            if (mant == 0u) f = sign;
            else {
                exp = 1u;
                while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
                mant &= 0x03FFu;
                f = sign | ((exp + 112u) << 23) | (mant << 13);
            }
        } else if (exp == 31u) {
            f = sign | 0x7F800000u | (mant << 13);
        } else {
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float out;
        memcpy(&out, &f, 4);
        return out;
    };

    std::vector<PackedTileBuf> tiles(n_tiles);

    #pragma omp parallel for schedule(dynamic, 16)
    for (int t_out = 0; t_out < n_tiles; ++t_out) {
        int nb = t_out / n_kblk;
        int kb = t_out - nb * n_kblk;
        int t_in = kb * n_nblk + nb;

        const uint8_t* pkt = pkt_in + (size_t)t_in * (size_t)total_bytes;
        int di = (int)pkt[0];

        uint32_t u0_br[512], u1_br[512], b0[512], b1[512];
        for (int wi = 0; wi < 512; ++wi) {
            uint32_t m0 = info_mask_br[wi];
            uint32_t bits0 = (m0 != 0u) ? read_bits_lsb_u8(pkt, 8u + (uint32_t)prefix_popc_br[wi], (int)popcnt32(m0)) : 0u;
            u0_br[wi] = expand_info_bits(bits0, m0, dither_br[wi]);
            b0[wi] = u0_br[wi];

            uint32_t m1 = info_mask_br[512 + wi];
            uint32_t bits1 = (m1 != 0u) ? read_bits_lsb_u8(pkt, (uint32_t)(8 + k0) + (uint32_t)prefix_popc_br[512 + wi], (int)popcnt32(m1)) : 0u;
            u1_br[wi] = expand_info_bits(bits1, m1, dither_br[512 + wi]);
            b1[wi] = u1_br[wi];
        }
        polar_16384_cpu(b0);
        polar_16384_cpu(b1);

        int n1 = 0;
        for (int w = 0; w < 512; ++w) n1 += (int)popcnt32(b0[w] ^ b1[w]);
        int n0 = N16K - n1;

        int8_t qh0[N16K], qh1[N16K];
        unpack_stream_archive(pkt, var_start, +1, var_start, total_bits, n0, sp0,
            arch_flut0 + (size_t)di * FAST_SIZE,
            arch_fc0 + (size_t)di * MAX_CANON_STRIDE,
            arch_fi0 + (size_t)di * MAX_CANON_STRIDE,
            arch_cl0 + (size_t)di * MAX_CANON_STRIDE,
            arch_ss0 + (size_t)di * (size_t)sp0.tbl_stride, arch_ml0, qh0);
        unpack_stream_archive(pkt, total_bits - 1, -1, var_start, total_bits, n1, sp1,
            arch_flut1 + (size_t)di * FAST_SIZE,
            arch_fc1 + (size_t)di * MAX_CANON_STRIDE,
            arch_fi1 + (size_t)di * MAX_CANON_STRIDE,
            arch_cl1 + (size_t)di * MAX_CANON_STRIDE,
            arch_ss1 + (size_t)di * (size_t)sp1.tbl_stride, arch_ml1, qh1);

        // Transpose [blk_k, blk_n] -> [blk_n, blk_k] (K-innermost!)
        uint32_t u0_T[512], u1_T[512], b0_T[512], b1_T[512];
        memset(u0_T, 0, sizeof(u0_T));
        memset(u1_T, 0, sizeof(u1_T));
        memset(b0_T, 0, sizeof(b0_T));
        memset(b1_T, 0, sizeof(b1_T));
        int8_t qh_T[N16K];
        uint8_t ps_T[N16K];
        uint8_t rw_T[N16K];

        int i0 = 0, i1 = 0;
        for (int ik = 0; ik < blk_k; ++ik) {
            for (int in = 0; in < blk_n; ++in) {
                int t_nat = ik * blk_n + in;
                int t_T   = in * blk_k + ik;
                int wn = t_nat >> 5, bn = t_nat & 31;
                int wt = t_T >> 5,   bt = t_T & 31;
                uint32_t u0b = (u0_br[wn] >> bn) & 1u;
                uint32_t u1b = (u1_br[wn] >> bn) & 1u;
                uint32_t b0b = (b0[wn] >> bn) & 1u;
                uint32_t b1b = (b1[wn] >> bn) & 1u;
                if (u0b) u0_T[wt] |= (1u << bt);
                if (u1b) u1_T[wt] |= (1u << bt);
                if (b0b) b0_T[wt] |= (1u << bt);
                if (b1b) b1_T[wt] |= (1u << bt);
                uint32_t psb = b0b ^ b1b;
                ps_T[t_T] = (uint8_t)psb;
                qh_T[t_T] = psb ? qh1[i1++] : qh0[i0++];
                if (b_raw > 0) {
                    rw_T[t_T] = (uint8_t)read_bits_lsb_u8(pkt, (uint32_t)(raw_start + t_nat * b_raw), b_raw);
                }
            }
        }

        // Runtime assertion of Exact Polar Kronecker Transpose Theorem
        uint32_t chk0[512], chk1[512];
        memcpy(chk0, u0_T, sizeof(chk0));
        memcpy(chk1, u1_T, sizeof(chk1));
        polar_16384_cpu(chk0);
        polar_16384_cpu(chk1);
        if (memcmp(chk0, b0_T, sizeof(chk0)) != 0 || memcmp(chk1, b1_T, sizeof(chk1)) != 0) {
            tiles[t_out].err_code = -10;
            continue;
        }

        float rms_f32 = f16_to_f32(tile_rms_f16[t_in]);
        float tile_scale = 0.5f * delta_list[di] * rms_f32;

        // Rare-outlier safety clamp for b_raw == 0 (|q_sym| > 15)
        if (b_raw == 0) {
            for (int in = 0; in < blk_n; ++in) {
                for (int ik = 0; ik < blk_k; ++ik) {
                    int t_T = in * blk_k + ik;
                    int q = (int)qh_T[t_T];
                    if (q < -15 || q > 15) {
                        int qc = (q < -15) ? -15 : 15;
                        int ps = (int)ps_T[t_T];
                        int neg = (int)((b1_T[t_T >> 5] >> (t_T & 31)) & 1u);
                        int w_ex = (neg ? -1 : 1) * (8 * q + 2 * ps + 1);
                        int w_cl = (neg ? -1 : 1) * (8 * qc + 2 * ps + 1);
                        tiles[t_out].outliers.push_back({nb * blk_n + in, kb * blk_k + ik, (float)(w_ex - w_cl) * tile_scale});
                        qh_T[t_T] = (int8_t)qc;
                    }
                }
            }
        }

        // Pack 32 lane-independent dual-ended entropy substreams
        uint8_t lane_words[32];
        std::vector<uint32_t> entropy_u32;
        entropy_u32.reserve(2048);
        MsbU32Writer wf, wb;

        for (int lane = 0; lane < 32; ++lane) {
            const int base = lane * 512;
            const size_t prev_sz = entropy_u32.size();
            wf.reset();
            wb.reset();

            if (rt_mode == 0) {
                // MODE_A_G2: Even pairs (4k+0, 4k+1) forward, Odd pairs (4k+2, 4k+3) backward
                int8_t va[256], vb[256];
                for (int k = 0; k < 128; ++k) {
                    va[2 * k + 0] = qh_T[base + 4 * k + 0];
                    va[2 * k + 1] = qh_T[base + 4 * k + 1];
                    vb[2 * k + 0] = qh_T[base + 4 * k + 2];
                    vb[2 * k + 1] = qh_T[base + 4 * k + 3];
                }
                encode_group_stream_u32(va, 256, sp0, rt_lens0, rt_codes0, wf);
                encode_group_stream_u32(vb, 256, sp0, rt_lens0, rt_codes0, wb);
            } else if (rt_mode == 1) {
                // MODE_A_G3: First half [0..255] forward, Second half [256..511] backward
                encode_group_stream_u32(qh_T + base, 256, sp0, rt_lens0, rt_codes0, wf);
                encode_group_stream_u32(qh_T + base + 256, 256, sp0, rt_lens0, rt_codes0, wb);
            } else {
                // MODE_B_DUALPS: ps==0 forward (sp0), ps==1 backward (sp1)
                int8_t v0[512], v1[512];
                int c0 = 0, c1 = 0;
                for (int i = 0; i < 512; ++i) {
                    if (ps_T[base + i]) v1[c1++] = qh_T[base + i];
                    else                v0[c0++] = qh_T[base + i];
                }
                if (sp0.mode == 1) encode_rle_stream_u32(v0, c0, sp0, rt_lens0, rt_codes0, wf);
                else               encode_group_stream_u32(v0, c0, sp0, rt_lens0, rt_codes0, wf);
                if (sp1.mode == 1) encode_rle_stream_u32(v1, c1, sp1, rt_lens1, rt_codes1, wb);
                else               encode_group_stream_u32(v1, c1, sp1, rt_lens1, rt_codes1, wb);
            }

            for (uint32_t w : wf.words) entropy_u32.push_back(w);
            for (int ri = (int)wb.words.size() - 1; ri >= 0; --ri) entropy_u32.push_back(wb.words[ri]);
            size_t lw = entropy_u32.size() - prev_sz;
            if (lw > 255u || entropy_u32.size() > 65530u) {
                tiles[t_out].err_code = -11;
                break;
            }
            lane_words[lane] = (uint8_t)lw;
        }
        if (tiles[t_out].err_code != 0) continue;

        uint32_t raw_bytes = 48u + 4u * polar_u32_cnt + 4u * raw_u32_cnt + 4u * (uint32_t)entropy_u32.size();
        uint32_t payload_bytes = (raw_bytes + 15u) & ~15u;
        auto& buf = tiles[t_out].bytes;
        buf.assign(payload_bytes, 0u);

        uint16_t flags = (uint16_t)((rt_mode & 7)
            | ((tiles[t_out].outliers.empty() ? 0 : 1) << 3)
            | ((b_raw & 15) << 4)
            | ((shape_id & 1) << 8));
        uint16_t tot_ent_u16 = (uint16_t)entropy_u32.size();
        uint32_t zero_u32 = 0u;

        memcpy(buf.data() + 0,  &tile_scale, 4);
        memcpy(buf.data() + 4,  &flags, 2);
        memcpy(buf.data() + 6,  &tot_ent_u16, 2);
        memcpy(buf.data() + 8,  &payload_bytes, 4);
        memcpy(buf.data() + 12, &zero_u32, 4);
        memcpy(buf.data() + 16, lane_words, 32);

        uint32_t* pol_dst = reinterpret_cast<uint32_t*>(buf.data() + 48);
        for (int wi = 0; wi < 512; ++wi) {
            uint32_t m0 = info_mask_T[wi];
            if (m0 != 0u) {
                write_bits_lsb_u32(pol_dst, (uint32_t)prefix_popc_T[wi], compress_info_bits(u0_T[wi], m0), (int)popcnt32(m0));
            }
            uint32_t m1 = info_mask_T[512 + wi];
            if (m1 != 0u) {
                write_bits_lsb_u32(pol_dst, (uint32_t)k0 + (uint32_t)prefix_popc_T[512 + wi], compress_info_bits(u1_T[wi], m1), (int)popcnt32(m1));
            }
        }

        if (b_raw > 0) {
            uint32_t* raw_dst = pol_dst + polar_u32_cnt;
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t* l_dst = raw_dst + lane * (16 * b_raw);
                for (int i = 0; i < 512; ++i) {
                    write_bits_lsb_u32(l_dst, (uint32_t)(i * b_raw), (uint32_t)rw_T[lane * 512 + i], b_raw);
                }
            }
        }

        uint32_t* ent_dst = pol_dst + polar_u32_cnt + raw_u32_cnt;
        memcpy(ent_dst, entropy_u32.data(), entropy_u32.size() * 4u);
    }

    // Aggregate offsets, max_tile_bytes, outliers (+16 B tail guard at end of tensor buffer)
    uint64_t cur_off = 0ull;
    uint32_t max_tb = 0u;
    int32_t tot_ol = 0;
    for (int t = 0; t < n_tiles; ++t) {
        if (tiles[t].err_code != 0) return tiles[t].err_code;
        if (out_tile_off_16b) out_tile_off_16b[t] = (uint32_t)(cur_off >> 4);
        uint32_t tb = (uint32_t)tiles[t].bytes.size();
        if (tb > max_tb) max_tb = tb;
        cur_off += (uint64_t)tb;
        tot_ol += (int32_t)tiles[t].outliers.size();
    }
    if (out_tile_off_16b) out_tile_off_16b[n_tiles] = (uint32_t)(cur_off >> 4);
    uint64_t total_with_guard = cur_off + 16ull;
    if (out_total_bytes) *out_total_bytes = total_with_guard;
    if (out_max_tile_bytes) *out_max_tile_bytes = max_tb;
    if (out_n_outliers) *out_n_outliers = tot_ol;

    if (out_buf != nullptr) {
        if (total_with_guard > out_buf_cap) return -2;
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < n_tiles; ++t) {
            uint64_t off = (uint64_t)out_tile_off_16b[t] << 4;
            memcpy(out_buf + off, tiles[t].bytes.data(), tiles[t].bytes.size());
        }
        memset(out_buf + cur_off, 0, 16);
    }
    if (tot_ol > 0 && out_ol_n && out_ol_k && out_ol_dv) {
        if (tot_ol > ol_cap) return -3;
        int idx = 0;
        for (int t = 0; t < n_tiles; ++t) {
            for (const auto& e : tiles[t].outliers) {
                out_ol_n[idx] = e.n;
                out_ol_k[idx] = e.k;
                out_ol_dv[idx] = e.dv;
                ++idx;
            }
        }
    }
    return 0;
}

// ==============================================================================
// GPU-EQUIVALENT CPU DECODER FOR PCLQ-RT v1 (Exact SWAR + Dual-Ended Parity!)
// ==============================================================================
struct RtMsbReader {
    const uint32_t* ptr;
    int step; // +1 forward, -1 backward
    uint64_t bb;
    int av;

    inline void init(const uint32_t* start, int dir) {
        step = dir;
        if (dir > 0) {
            uint64_t hi = (uint64_t)start[0];
            uint64_t lo = (uint64_t)start[1];
            bb = (hi << 32) | lo;
            ptr = start + 2;
        } else {
            uint64_t hi = (uint64_t)start[-1];
            uint64_t lo = (uint64_t)start[-2];
            bb = (hi << 32) | lo;
            ptr = start - 2;
        }
        av = 64;
    }
    inline void refill() {
        if (av <= 32) {
            uint64_t nw = (step > 0) ? (uint64_t)(*ptr++) : (uint64_t)(*--ptr);
            bb |= nw << (32 - av);
            av += 32;
        }
    }
    inline uint32_t peek10() const { return (uint32_t)(bb >> 54); }
    inline uint32_t peek20() const { return (uint32_t)(bb >> 44); }
    inline void consume(int n) { bb <<= n; av -= n; }
    inline int8_t read_s8() {
        refill();
        int8_t v = (int8_t)(uint8_t)(bb >> 56);
        consume(8);
        return v;
    }
};

static inline uint32_t rt_decode_g2_pair(
    RtMsbReader& bs, const uint32_t* fast_lut,
    const uint32_t* fc, const uint16_t* fi, const uint16_t* cl, const uint32_t* spay,
    int max_len, int b_raw
) {
    bs.refill();
    uint32_t e = fast_lut[bs.peek10()];
    uint32_t meta = e & 0x7Fu;
    if (meta - 1u < 10u) {
        bs.consume((int)meta);
        return (e >> 8) & 0xFFFFu;
    }
    uint32_t pay = 0u;
    uint32_t len = e & 31u;
    if (len != 0u) {
        bs.consume((int)len);
        pay = ((e >> 8) & 0xFFFFu) | (((e >> 5) & 3u) << 16);
    } else {
        uint32_t p20 = bs.peek20();
        for (int l = 11; l <= max_len; ++l) {
            uint32_t cnt = (uint32_t)cl[l];
            if (cnt == 0u) continue;
            uint32_t val = p20 >> (20 - l);
            if (val >= fc[l] && (val - fc[l]) < cnt) {
                pay = spay[(uint32_t)fi[l] + (val - fc[l])];
                bs.consume(l);
                break;
            }
        }
    }
    uint32_t w0 = pay & 0xFFu;
    uint32_t w1 = (pay >> 8) & 0xFFu;
    if (pay & 0x10000u) {
        int q = (int)bs.read_s8();
        w0 = (uint32_t)(uint8_t)(int8_t)((b_raw == 0) ? (8 * q + 1) : q);
    }
    if (pay & 0x20000u) {
        int q = (int)bs.read_s8();
        w1 = (uint32_t)(uint8_t)(int8_t)((b_raw == 0) ? (8 * q + 1) : q);
    }
    return w0 | (w1 << 8);
}

static inline uint32_t rt_decode_g3_triple(
    RtMsbReader& bs, const uint32_t* fast_lut,
    const uint32_t* fc, const uint16_t* fi, const uint16_t* cl, const uint32_t* spay,
    int max_len
) {
    bs.refill();
    uint32_t e = fast_lut[bs.peek10()];
    uint32_t meta = e & 0xFFu;
    if (meta - 1u < 10u) {
        bs.consume((int)meta);
        return e >> 8;
    }
    uint32_t pay = 0u;
    uint32_t len = e & 31u;
    if (len != 0u) {
        bs.consume((int)len);
        pay = e;
    } else {
        uint32_t p20 = bs.peek20();
        for (int l = 11; l <= max_len; ++l) {
            uint32_t cnt = (uint32_t)cl[l];
            if (cnt == 0u) continue;
            uint32_t val = p20 >> (20 - l);
            if (val >= fc[l] && (val - fc[l]) < cnt) {
                pay = spay[(uint32_t)fi[l] + (val - fc[l])];
                bs.consume(l);
                break;
            }
        }
    }
    uint32_t w0 = (pay >> 8) & 0xFFu;
    uint32_t w1 = (pay >> 16) & 0xFFu;
    uint32_t w2 = (pay >> 24) & 0xFFu;
    if (pay & 0x20u) w0 = (uint32_t)(uint8_t)(int8_t)(8 * (int)bs.read_s8() + 1);
    if (pay & 0x40u) w1 = (uint32_t)(uint8_t)(int8_t)(8 * (int)bs.read_s8() + 1);
    if (pay & 0x80u) w2 = (uint32_t)(uint8_t)(int8_t)(8 * (int)bs.read_s8() + 1);
    return w0 | (w1 << 8) | (w2 << 16);
}

static void rt_decode_mode_b_stream(
    RtMsbReader& bs, int m_out, int is_rle, int ps,
    const uint32_t* fast_w, const uint8_t* fast_l,
    const uint32_t* fc, const uint16_t* fi, const uint16_t* cl, const uint32_t* spay,
    int max_len, int8_t* out_w
) {
    int cnt = 0;
    const int8_t zero_w = (int8_t)(2 * ps + 1);
    if (is_rle) {
        while (cnt < m_out) {
            bs.refill();
            uint32_t e = fast_w[bs.peek10()];
            uint32_t len = e & 31u;
            uint32_t pay = e;
            if (len != 0u) {
                bs.consume((int)len);
            } else {
                uint32_t p20 = bs.peek20();
                for (int l = 11; l <= max_len; ++l) {
                    uint32_t c = (uint32_t)cl[l];
                    if (c == 0u) continue;
                    uint32_t val = p20 >> (20 - l);
                    if (val >= fc[l] && (val - fc[l]) < c) {
                        pay = spay[(uint32_t)fi[l] + (val - fc[l])];
                        bs.consume(l);
                        break;
                    }
                }
            }
            int r = (int)((pay >> 8) & 0xFFu);
            if (pay & 0x20u) {
                int emit = m_out - cnt;
                if (emit > r) emit = r;
                for (int k = 0; k < emit; ++k) out_w[cnt++] = zero_w;
            } else {
                for (int k = 0; k < r && cnt < m_out; ++k) out_w[cnt++] = zero_w;
                if (cnt < m_out) {
                    if (pay & 0x40u) {
                        int q = (int)bs.read_s8();
                        out_w[cnt++] = (int8_t)(8 * q + 2 * ps + 1);
                    } else {
                        out_w[cnt++] = (int8_t)((pay >> 16) & 0xFFu);
                    }
                }
            }
        }
    } else {
        // Quad G=4
        while (cnt < m_out) {
            bs.refill();
            uint32_t p10 = bs.peek10();
            uint32_t fl = (uint32_t)fast_l[p10];
            uint32_t w4 = 0u;
            if ((fl & 0x7Fu) != 0u && (fl & 0x80u) == 0u) {
                bs.consume((int)fl);
                w4 = fast_w[p10];
            } else {
                if (fl != 0u) {
                    bs.consume((int)(fl & 0x7Fu));
                    w4 = fast_w[p10];
                } else {
                    uint32_t p20 = bs.peek20();
                    for (int l = 11; l <= max_len; ++l) {
                        uint32_t c = (uint32_t)cl[l];
                        if (c == 0u) continue;
                        uint32_t val = p20 >> (20 - l);
                        if (val >= fc[l] && (val - fc[l]) < c) {
                            w4 = spay[(uint32_t)fi[l] + (val - fc[l])];
                            bs.consume(l);
                            break;
                        }
                    }
                }
                for (int k = 0; k < 4; ++k) {
                    if (((w4 >> (k * 8)) & 0xFFu) == 0x80u) {
                        int q = (int)bs.read_s8();
                        uint32_t wb = (uint32_t)(uint8_t)(int8_t)(8 * q + 2 * ps + 1);
                        w4 = (w4 & ~(0xFFu << (k * 8))) | (wb << (k * 8));
                    }
                }
            }
            for (int k = 0; k < 4 && cnt < m_out; ++k) {
                out_w[cnt++] = (int8_t)((w4 >> (k * 8)) & 0xFFu);
            }
        }
    }
}

// ==============================================================================
// MODE_C_BP3E4 (rt_mode == 3): Bitplaned 3-Bit Base + 4-Bit Escape Stream
// ==============================================================================
struct LsbNib4Writer {
    std::vector<uint32_t> words;
    uint32_t cur = 0u;
    int cnt = 0;

    inline void reset() { words.clear(); cur = 0u; cnt = 0; }
    inline void put4(uint32_t nib) {
        cur |= (nib & 0xFu) << (cnt * 4);
        if (++cnt == 8) {
            words.push_back(cur);
            cur = 0u;
            cnt = 0;
        }
    }
    inline void finish() {
        if (cnt > 0) {
            words.push_back(cur);
            cur = 0u;
            cnt = 0;
        }
    }
};

struct LsbNib4ReaderCpu {
    const uint32_t* ptr = nullptr;
    uint32_t cur = 0u;
    int left = 0;

    inline void init(const uint32_t* start) { ptr = start; cur = 0u; left = 0; }
    inline uint32_t read4() {
        if (left == 0) {
            cur = *ptr++;
            left = 8;
        }
        uint32_t v = cur & 0xFu;
        cur >>= 4;
        --left;
        return v;
    }
    inline int read_esc_q() {
        uint32_t nib = read4();
        if (nib < 15u) return (nib < 8u) ? (-4 - (int)nib) : ((int)nib - 4);
        uint32_t lo = read4();
        uint32_t hi = read4();
        return (int)(int8_t)((hi << 4) | lo);
    }
};

// EXPORT 4: Zero-loss in-memory repack MODE_A_G2 (b_raw==0) -> MODE_C_BP3E4 (rt_mode==3)
DLLEXPORT int pclq_rt_repack_g2_to_bp3e4_cpu(
    const uint8_t*  rt_buf_in,
    const uint32_t* tile_off_in,
    const uint32_t* info_mask_T,     // [2 * 512] (to compute exact pol_cnt)
    const uint32_t* fast_w0,
    const uint32_t* fc0, const uint16_t* fi0, const uint16_t* cl0,
    const uint32_t* spay0, int ml0,
    int n_kblk, int n_nblk, int k0,
    uint8_t*  out_buf,
    uint64_t  out_buf_cap,
    uint32_t* out_tile_off_16b,      // [n_nblk * n_kblk + 1]
    uint64_t* out_total_bytes,
    uint32_t* out_max_tile_bytes
) {
    const int n_tiles = n_nblk * n_kblk;
    uint32_t k1_calc = 0u;
    for (int wi = 0; wi < 512; ++wi) k1_calc += popcnt32(info_mask_T[512 + wi]);
    const uint32_t pol_cnt = ((uint32_t)k0 + k1_calc + 31u) / 32u;
    const uint32_t bp_u32_cnt = 16u * 3u * 32u; // 1536 uint32 = 6144 bytes

    struct Bp3Tile {
        std::vector<uint8_t> bytes;
        int err = 0;
    };
    std::vector<Bp3Tile> tiles(n_tiles);

    #pragma omp parallel for schedule(dynamic, 16)
    for (int t = 0; t < n_tiles; ++t) {
        const uint8_t* tile_in = rt_buf_in + ((size_t)tile_off_in[t] << 4);
        const uint8_t* lw_in = tile_in + 16;
        uint32_t lane_end[32];
        uint32_t acc_w = 0u;
        for (int l = 0; l < 32; ++l) { acc_w += (uint32_t)lw_in[l]; lane_end[l] = acc_w; }

        const uint32_t* pol_src = reinterpret_cast<const uint32_t*>(tile_in + 48);
        const uint32_t* ent_src = pol_src + pol_cnt;

        uint32_t bp_interleaved[16 * 3 * 32];
        memset(bp_interleaved, 0, sizeof(bp_interleaved));

        uint8_t lane_esc_w[32];
        std::vector<uint32_t> esc_u32;
        esc_u32.reserve(256);
        LsbNib4Writer nw;

        for (int lane = 0; lane < 32; ++lane) {
            uint32_t ws = (lane == 0) ? 0u : lane_end[lane - 1];
            uint32_t we = lane_end[lane];
            RtMsbReader bsA, bsB;
            bsA.init(ent_src + ws, +1);
            bsB.init(ent_src + we, -1);

            nw.reset();
            for (int w = 0; w < 16; ++w) {
                uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
                for (int g = 0; g < 8; ++g) {
                    uint32_t pA = rt_decode_g2_pair(bsA, fast_w0, fc0, fi0, cl0, spay0, ml0, 0);
                    uint32_t pB = rt_decode_g2_pair(bsB, fast_w0, fc0, fi0, cl0, spay0, ml0, 0);
                    uint32_t pk = pA | (pB << 16);
                    for (int b = 0; b < 4; ++b) {
                        int iv = (int)(int8_t)((pk >> (b * 8)) & 0xFFu);
                        int q = (iv - 1) / 8;
                        int bit = g * 4 + b;
                        uint32_t c;
                        if (q >= -3 && q <= 3) {
                            c = (uint32_t)(q + 3);
                        } else {
                            c = 7u;
                            if (q >= -11 && q <= -4) {
                                nw.put4((uint32_t)(-4 - q));
                            } else if (q >= 4 && q <= 10) {
                                nw.put4((uint32_t)(q + 4));
                            } else {
                                uint8_t qb = (uint8_t)(int8_t)q;
                                nw.put4(15u);
                                nw.put4(qb & 0xFu);
                                nw.put4((qb >> 4) & 0xFu);
                            }
                        }
                        if (c & 1u) p0 |= (1u << bit);
                        if (c & 2u) p1 |= (1u << bit);
                        if (c & 4u) p2 |= (1u << bit);
                    }
                }
                bp_interleaved[(w * 3 + 0) * 32 + lane] = p0;
                bp_interleaved[(w * 3 + 1) * 32 + lane] = p1;
                bp_interleaved[(w * 3 + 2) * 32 + lane] = p2;
            }
            nw.finish();
            if (nw.words.size() > 255u) {
                tiles[t].err = -11;
                break;
            }
            lane_esc_w[lane] = (uint8_t)nw.words.size();
            for (uint32_t ew : nw.words) esc_u32.push_back(ew);
        }
        if (tiles[t].err != 0) continue;

        uint32_t raw_bytes = 48u + 4u * pol_cnt + 4u * bp_u32_cnt + 4u * (uint32_t)esc_u32.size();
        uint32_t payload_bytes = (raw_bytes + 15u) & ~15u;
        auto& buf = tiles[t].bytes;
        buf.assign(payload_bytes, 0u);

        memcpy(buf.data(), tile_in, 16); // copy tile_scale & flags base
        uint16_t flags = 0u;
        memcpy(&flags, tile_in + 4, 2);
        flags = (uint16_t)((flags & ~7u) | 3u); // rt_mode = 3 (MODE_C_BP3E4)
        uint16_t tot_esc_u16 = (uint16_t)esc_u32.size();
        memcpy(buf.data() + 4, &flags, 2);
        memcpy(buf.data() + 6, &tot_esc_u16, 2);
        memcpy(buf.data() + 8, &payload_bytes, 4);
        memcpy(buf.data() + 16, lane_esc_w, 32);

        uint32_t* pol_dst = reinterpret_cast<uint32_t*>(buf.data() + 48);
        memcpy(pol_dst, pol_src, pol_cnt * 4u);
        uint32_t* bp_dst = pol_dst + pol_cnt;
        memcpy(bp_dst, bp_interleaved, bp_u32_cnt * 4u);
        if (!esc_u32.empty()) {
            memcpy(bp_dst + bp_u32_cnt, esc_u32.data(), esc_u32.size() * 4u);
        }
    }

    uint64_t cur_off = 0ull;
    uint32_t max_tb = 0u;
    for (int t = 0; t < n_tiles; ++t) {
        if (tiles[t].err != 0) return tiles[t].err;
        if (out_tile_off_16b) out_tile_off_16b[t] = (uint32_t)(cur_off >> 4);
        uint32_t tb = (uint32_t)tiles[t].bytes.size();
        if (tb > max_tb) max_tb = tb;
        cur_off += (uint64_t)tb;
    }
    if (out_tile_off_16b) out_tile_off_16b[n_tiles] = (uint32_t)(cur_off >> 4);
    uint64_t total_with_guard = cur_off + 16ull;
    if (out_total_bytes) *out_total_bytes = total_with_guard;
    if (out_max_tile_bytes) *out_max_tile_bytes = max_tb;

    if (out_buf != nullptr) {
        if (total_with_guard > out_buf_cap) return -2;
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < n_tiles; ++t) {
            uint64_t off = (uint64_t)out_tile_off_16b[t] << 4;
            memcpy(out_buf + off, tiles[t].bytes.data(), tiles[t].bytes.size());
        }
        memset(out_buf + cur_off, 0, 16);
    }
    return 0;
}

// ==============================================================================
// MODE_D_NP4P1 (rt_mode == 4): 4-Bit Linear Nibble-Packed + 1-Bit Polar ps + Sparse Escape
// ==============================================================================
// Exact algebraic identity (zero-loss, max_diff == 0.0):
//   w_orig = (1 - 2*neg) * (8*q + 1 + 2*(ps_pol ^ neg))
//   k'     = (neg == 0) ? (2*q + 8) : (-2*q + 7)
//   w_orig = 4 * k' + 2 * ps_pol - 31
// Eliminates neg Polar decode (butterfly + 80 shuffles + 131 partial PDEPs + 16 regs),
// eliminates 6x 32-bit multiplies in swar_bp3_4w, and enables 128-bit uint4 coalesced loads!
static constexpr uint32_t NP4P1_POL_PS_U32_CNT = 68u; // 272 bytes (covers k0 <= 2176, 16B-aligned at +320)

struct WarpStridedNib4ReaderCpu {
    const uint32_t* ptr = nullptr;
    uint32_t cur = 0u;
    int left = 0;

    inline void init(const uint32_t* lane_start) { ptr = lane_start; cur = 0u; left = 0; }
    inline uint32_t read4() {
        if (left == 0) {
            cur = *ptr;
            ptr += 32;
            left = 8;
        }
        uint32_t v = cur & 0xFu;
        cur >>= 4;
        --left;
        return v;
    }
    inline int read_esc_dk_np4() {
        uint32_t nib = read4();
        if (nib < 8u)  return -16 - (int)nib;
        if (nib < 15u) return (int)nib - 8;
        uint32_t lo = read4();
        uint32_t hi = read4();
        return (int)(int8_t)((hi << 4) | lo) - 15;
    }
};

// EXPORT 5: Zero-loss in-memory repack MODE_A_G2 (b_raw==0) -> MODE_D_NP4P1 (rt_mode==4)
// Tile layout (16B header + 272B ps_polar + 8192B uint4 nibs + warp-interleaved 128B-coalesced escapes):
//   +0..15:    tile_scale(f32), flags(u16, mode=4), esc_stride_u32(u16), payload_bytes(u32), pad(u32)
//   +16..287:  g_pol (68 u32 = 272B, 16B aligned)
//   +288..8479: g_nib (16*32 uint4 = 8192B, 32B aligned)
//   +8480..:   g_esc_t[w * 32 + lane] (esc_stride_u32 * 32 u32, 100% 128B coalesced!)
DLLEXPORT int pclq_rt_repack_g2_to_np4p1_cpu(
    const uint8_t*  rt_buf_in,
    const uint32_t* tile_off_in,
    const uint32_t* info_mask_T,     // [2 * 512]
    const uint32_t* dither_T,        // [2 * 512]
    const uint16_t* prefix_popc_T,   // [2 * 512]
    const uint32_t* fast_w0,
    const uint32_t* fc0, const uint16_t* fi0, const uint16_t* cl0,
    const uint32_t* spay0, int ml0,
    int n_kblk, int n_nblk, int k0,
    uint8_t*  out_buf,
    uint64_t  out_buf_cap,
    uint32_t* out_tile_off_16b,      // [n_nblk * n_kblk + 1]
    uint64_t* out_total_bytes,
    uint32_t* out_max_tile_bytes
) {
    if (k0 < 0 || (uint32_t)k0 > NP4P1_POL_PS_U32_CNT * 32u) return -12;
    const int n_tiles = n_nblk * n_kblk;
    uint32_t k1_calc = 0u;
    for (int wi = 0; wi < 512; ++wi) k1_calc += popcnt32(info_mask_T[512 + wi]);
    const uint32_t pol_cnt_in = ((uint32_t)k0 + k1_calc + 31u) / 32u;
    const uint32_t ps_u32_copy = ((uint32_t)k0 + 31u) / 32u;
    const uint32_t nib_u32_cnt = 16u * 32u * 4u; // 2048 uint32 = 8192 bytes

    struct Np4Tile {
        std::vector<uint8_t> bytes;
        int err = 0;
    };
    std::vector<Np4Tile> tiles(n_tiles);

    #pragma omp parallel for schedule(dynamic, 16)
    for (int t = 0; t < n_tiles; ++t) {
        const uint8_t* tile_in = rt_buf_in + ((size_t)tile_off_in[t] << 4);
        const uint8_t* lw_in = tile_in + 16;
        uint32_t lane_end[32];
        uint32_t acc_w = 0u;
        for (int l = 0; l < 32; ++l) { acc_w += (uint32_t)lw_in[l]; lane_end[l] = acc_w; }

        const uint32_t* pol_src = reinterpret_cast<const uint32_t*>(tile_in + 48);
        const uint32_t* ent_src = pol_src + pol_cnt_in;

        // Decode neg Polar plane (b1) once on CPU so GPU never has to!
        uint32_t b1[512];
        for (int wi = 0; wi < 512; ++wi) {
            uint32_t m1 = info_mask_T[512 + wi];
            uint32_t bits1 = (m1 != 0u) ? read_bits_lsb_u32(pol_src, (uint32_t)k0 + (uint32_t)prefix_popc_T[512 + wi], (int)popcnt32(m1)) : 0u;
            b1[wi] = expand_info_bits(bits1, m1, dither_T[512 + wi]);
        }
        polar_16384_cpu(b1);

        // Interleaved uint4 layout: nib_u32[(w * 32 + lane) * 4 + j] for j in 0..3
        uint32_t nib_u32[16 * 32 * 4];
        std::vector<uint32_t> lane_esc[32];
        uint32_t max_lane_esc_w = 0u;
        LsbNib4Writer nw;

        for (int lane = 0; lane < 32; ++lane) {
            uint32_t ws = (lane == 0) ? 0u : lane_end[lane - 1];
            uint32_t we = lane_end[lane];
            RtMsbReader bsA, bsB;
            bsA.init(ent_src + ws, +1);
            bsB.init(ent_src + we, -1);

            nw.reset();
            for (int w = 0; w < 16; ++w) {
                int q_arr[32];
                for (int g = 0; g < 8; ++g) {
                    uint32_t pA = rt_decode_g2_pair(bsA, fast_w0, fc0, fi0, cl0, spay0, ml0, 0);
                    uint32_t pB = rt_decode_g2_pair(bsB, fast_w0, fc0, fi0, cl0, spay0, ml0, 0);
                    uint32_t pk = pA | (pB << 16);
                    for (int b = 0; b < 4; ++b) {
                        int iv = (int)(int8_t)((pk >> (b * 8)) & 0xFFu);
                        q_arr[g * 4 + b] = (iv - 1) >> 3;
                    }
                }
                uint32_t neg_w = b1[lane * 16 + w];
                for (int j = 0; j < 4; ++j) {
                    uint32_t pack32 = 0u;
                    for (int b = 0; b < 4; ++b) {
                        for (int hi = 0; hi < 2; ++hi) {
                            int idx = j * 8 + hi * 4 + b;
                            int q = q_arr[idx];
                            int ng = (int)((neg_w >> idx) & 1u);
                            int kp = (ng == 0) ? (2 * q + 8) : (-2 * q + 7);
                            uint32_t c4;
                            if (kp >= 0 && kp <= 14) {
                                c4 = (uint32_t)kp;
                            } else {
                                c4 = 15u;
                                if (kp >= -8 && kp <= -1) {
                                    nw.put4((uint32_t)(-1 - kp));
                                } else if (kp >= 15 && kp <= 21) {
                                    nw.put4((uint32_t)(kp - 15 + 8));
                                } else {
                                    uint8_t kb = (uint8_t)(int8_t)kp;
                                    nw.put4(15u);
                                    nw.put4(kb & 0xFu);
                                    nw.put4((kb >> 4) & 0xFu);
                                }
                            }
                            pack32 |= (c4 << (b * 8 + hi * 4));
                        }
                    }
                    nib_u32[(w * 32 + lane) * 4 + j] = pack32;
                }
            }
            nw.finish();
            if (nw.words.size() > 65535u) {
                tiles[t].err = -11;
                break;
            }
            if ((uint32_t)nw.words.size() > max_lane_esc_w) max_lane_esc_w = (uint32_t)nw.words.size();
            lane_esc[lane] = std::move(nw.words);
        }
        if (tiles[t].err != 0) continue;

        uint32_t esc_u32_tot = max_lane_esc_w * 32u;
        uint32_t raw_bytes = 16u + 4u * NP4P1_POL_PS_U32_CNT + 4u * nib_u32_cnt + 4u * esc_u32_tot;
        uint32_t payload_bytes = (raw_bytes + 15u) & ~15u;
        auto& buf = tiles[t].bytes;
        buf.assign(payload_bytes, 0u);

        memcpy(buf.data(), tile_in, 16);
        uint16_t flags = 0u;
        memcpy(&flags, tile_in + 4, 2);
        flags = (uint16_t)((flags & ~7u) | 4u); // rt_mode = 4 (MODE_D_NP4P1)
        uint16_t esc_stride_u16 = (uint16_t)max_lane_esc_w;
        memcpy(buf.data() + 4, &flags, 2);
        memcpy(buf.data() + 6, &esc_stride_u16, 2);
        memcpy(buf.data() + 8, &payload_bytes, 4);

        uint32_t* pol_ps_dst = reinterpret_cast<uint32_t*>(buf.data() + 16);
        memcpy(pol_ps_dst, pol_src, ps_u32_copy * 4u);
        uint32_t* nib_dst = pol_ps_dst + NP4P1_POL_PS_U32_CNT;
        memcpy(nib_dst, nib_u32, nib_u32_cnt * 4u);
        uint32_t* esc_dst = nib_dst + nib_u32_cnt;
        for (int lane = 0; lane < 32; ++lane) {
            const auto& v = lane_esc[lane];
            for (size_t w = 0; w < v.size(); ++w) {
                esc_dst[w * 32u + (size_t)lane] = v[w];
            }
        }
    }

    uint64_t cur_off = 0ull;
    uint32_t max_tb = 0u;
    for (int t = 0; t < n_tiles; ++t) {
        if (tiles[t].err != 0) return tiles[t].err;
        if (out_tile_off_16b) out_tile_off_16b[t] = (uint32_t)(cur_off >> 4);
        uint32_t tb = (uint32_t)tiles[t].bytes.size();
        if (tb > max_tb) max_tb = tb;
        cur_off += (uint64_t)tb;
    }
    if (out_tile_off_16b) out_tile_off_16b[n_tiles] = (uint32_t)(cur_off >> 4);
    uint64_t total_with_guard = cur_off + 16ull;
    if (out_total_bytes) *out_total_bytes = total_with_guard;
    if (out_max_tile_bytes) *out_max_tile_bytes = max_tb;

    if (out_buf != nullptr) {
        if (total_with_guard > out_buf_cap) return -2;
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < n_tiles; ++t) {
            uint64_t off = (uint64_t)out_tile_off_16b[t] << 4;
            memcpy(out_buf + off, tiles[t].bytes.data(), tiles[t].bytes.size());
        }
        memset(out_buf + cur_off, 0, 16);
    }
    return 0;
}

// ==============================================================================
// EXPORT 1D: Zero-Loss In-Memory Repack -> MODE_E_ZP4 (rt_mode == 5, v5)
// ==============================================================================
// Eliminates BOTH Polar planes (ps and neg), Huffman LUTs, and inner-loop escapes
// for low-bit PCLQ (1.50 / 2.00 bpw MODE_B_DUALPS, or MODE_A_G3 / G2):
//   w = (2 * u - 15) + dw_outlier,  u in [0..15] (4-bit coalesced uint4 nibbles)
// On real 2.00 bpw weights, 99.995% satisfy |w| <= 15 (dw == 0); the remaining
// 0.005% (~0.8/tile) are merged and sorted by (gn, gk) into the sparse outlier
// array for race-free deterministic fixup with 0.000000 archive parity.
static constexpr uint32_t ZP4_TILE_BYTES = 16u + 16u * 32u * 4u * 4u; // 8208 B (513 * 16B)

DLLEXPORT int pclq_rt_repack_to_zp4_cpu(
    const uint8_t*  rt_buf_in,
    const uint32_t* tile_off_in,
    const uint32_t* info_mask_T,     // [2 * 512]
    const uint32_t* dither_T,        // [2 * 512]
    const uint16_t* prefix_popc_T,   // [2 * 512]
    int in_rt_mode, int is_rle0, int is_rle1, int b_raw,
    const uint32_t* fast_w0, const uint8_t* fast_l0,
    const uint32_t* fc0, const uint16_t* fi0, const uint16_t* cl0, const uint32_t* spay0, int ml0,
    const uint32_t* fast_w1, const uint8_t* fast_l1,
    const uint32_t* fc1, const uint16_t* fi1, const uint16_t* cl1, const uint32_t* spay1, int ml1,
    const int32_t*  in_ol_n, const int32_t* in_ol_k, const float* in_ol_dv, int in_n_outliers,
    int n_kblk, int n_nblk, int blk_k, int blk_n, int k0,
    uint8_t*        out_buf,
    uint64_t        out_buf_cap,
    uint32_t*       out_tile_off_16b,
    uint64_t*       out_total_bytes,
    uint32_t*       out_max_tile_bytes,
    int32_t*        out_ol_n,
    int32_t*        out_ol_k,
    float*          out_ol_dv,
    int             out_ol_cap,
    int32_t*        out_n_outliers
) {
    if (b_raw != 0 || (in_rt_mode != 0 && in_rt_mode != 1 && in_rt_mode != 2)) return -13;
    const int n_tiles = n_nblk * n_kblk;
    uint32_t k1_calc = 0u;
    for (int wi = 0; wi < 512; ++wi) k1_calc += popcnt32(info_mask_T[512 + wi]);
    const uint32_t pol_cnt_in = ((uint32_t)k0 + k1_calc + 31u) / 32u;

    const uint64_t cur_off = (uint64_t)n_tiles * (uint64_t)ZP4_TILE_BYTES;
    const uint64_t total_with_guard = cur_off + 16ull;
    if (out_total_bytes) *out_total_bytes = total_with_guard;
    if (out_max_tile_bytes) *out_max_tile_bytes = ZP4_TILE_BYTES;
    if (out_buf != nullptr && total_with_guard > out_buf_cap) return -2;

    if (out_tile_off_16b) {
        for (int t = 0; t <= n_tiles; ++t) {
            out_tile_off_16b[t] = (uint32_t)(((uint64_t)t * (uint64_t)ZP4_TILE_BYTES) >> 4);
        }
    }

    std::vector<std::vector<OutlierEntry>> tile_ols((size_t)n_tiles);

    #pragma omp parallel for schedule(dynamic, 16)
    for (int t = 0; t < n_tiles; ++t) {
        const int nb = t / n_kblk;
        const int kb = t - nb * n_kblk;
        const uint8_t* tile_in = rt_buf_in + ((size_t)tile_off_in[t] << 4);
        float tile_scale = 0.0f;
        memcpy(&tile_scale, tile_in, 4);

        const uint8_t* lw_in = tile_in + 16;
        uint32_t lane_end[32];
        uint32_t acc_w = 0u;
        for (int l = 0; l < 32; ++l) { acc_w += (uint32_t)lw_in[l]; lane_end[l] = acc_w; }

        const uint32_t* pol_src = reinterpret_cast<const uint32_t*>(tile_in + 48);
        const uint32_t* ent_src = pol_src + pol_cnt_in;

        uint32_t b0[512], b1[512];
        for (int wi = 0; wi < 512; ++wi) {
            uint32_t m0 = info_mask_T[wi];
            uint32_t bits0 = (m0 != 0u) ? read_bits_lsb_u32(pol_src, (uint32_t)prefix_popc_T[wi], (int)popcnt32(m0)) : 0u;
            b0[wi] = expand_info_bits(bits0, m0, dither_T[wi]);
            uint32_t m1 = info_mask_T[512 + wi];
            uint32_t bits1 = (m1 != 0u) ? read_bits_lsb_u32(pol_src, (uint32_t)k0 + (uint32_t)prefix_popc_T[512 + wi], (int)popcnt32(m1)) : 0u;
            b1[wi] = expand_info_bits(bits1, m1, dither_T[512 + wi]);
        }
        polar_16384_cpu(b0);
        polar_16384_cpu(b1);

        uint8_t* tile_out = out_buf ? (out_buf + (size_t)t * (size_t)ZP4_TILE_BYTES) : nullptr;
        uint32_t* nib_dst = tile_out ? reinterpret_cast<uint32_t*>(tile_out + 16) : nullptr;
        if (tile_out) {
            memcpy(tile_out, tile_in, 16);
            uint16_t flags = 0u;
            memcpy(&flags, tile_in + 4, 2);
            flags = (uint16_t)((flags & ~7u) | 5u); // rt_mode = 5 (MODE_E_ZP4)
            uint16_t zero16 = 0u;
            uint32_t pay32 = ZP4_TILE_BYTES;
            memcpy(tile_out + 4, &flags, 2);
            memcpy(tile_out + 6, &zero16, 2);
            memcpy(tile_out + 8, &pay32, 4);
        }

        auto& ols = tile_ols[(size_t)t];
        for (int lane = 0; lane < 32; ++lane) {
            uint32_t ws = (lane == 0) ? 0u : lane_end[lane - 1];
            uint32_t we = lane_end[lane];
            RtMsbReader bsA, bsB;
            bsA.init(ent_src + ws, +1);
            bsB.init(ent_src + we, -1);

            int32_t w_int[512];
            if (in_rt_mode == 0) {
                for (int w = 0; w < 16; ++w) {
                    uint32_t pw = b0[lane * 16 + w] ^ b1[lane * 16 + w];
                    uint32_t nw = b1[lane * 16 + w];
                    for (int g = 0; g < 8; ++g) {
                        uint32_t pA = rt_decode_g2_pair(bsA, fast_w0, fc0, fi0, cl0, spay0, ml0, 0);
                        uint32_t pB = rt_decode_g2_pair(bsB, fast_w0, fc0, fi0, cl0, spay0, ml0, 0);
                        uint32_t pk = pA | (pB << 16);
                        uint32_t ps4 = (pw >> (g * 4)) & 0xFu;
                        uint32_t neg4 = (nw >> (g * 4)) & 0xFu;
                        pk |= (ps4 * 0x00408102u) & 0x02020202u;
                        uint32_t nl = (neg4 * 0x00204081u) & 0x01010101u;
                        pk = (pk ^ (nl * 0xFFu)) + nl;
                        for (int b = 0; b < 4; ++b) w_int[w * 32 + g * 4 + b] = (int32_t)(int8_t)((pk >> (b * 8)) & 0xFFu);
                    }
                }
            } else if (in_rt_mode == 1) {
                uint64_t qbufA = 0ull, qbufB = 0ull;
                int cntA = 0, cntB = 0;
                for (int w = 0; w < 8; ++w) {
                    uint32_t pwA = b0[lane * 16 + w] ^ b1[lane * 16 + w];
                    uint32_t nwA = b1[lane * 16 + w];
                    uint32_t pwB = b0[lane * 16 + 8 + w] ^ b1[lane * 16 + 8 + w];
                    uint32_t nwB = b1[lane * 16 + 8 + w];
                    for (int g = 0; g < 8; ++g) {
                        while (cntA < 4) { qbufA |= ((uint64_t)rt_decode_g3_triple(bsA, fast_w0, fc0, fi0, cl0, spay0, ml0)) << (cntA * 8); cntA += 3; }
                        while (cntB < 4) { qbufB |= ((uint64_t)rt_decode_g3_triple(bsB, fast_w0, fc0, fi0, cl0, spay0, ml0)) << (cntB * 8); cntB += 3; }
                        uint32_t pkA = (uint32_t)(qbufA & 0xFFFFFFFFull); qbufA >>= 32; cntA -= 4;
                        uint32_t pkB = (uint32_t)(qbufB & 0xFFFFFFFFull); qbufB >>= 32; cntB -= 4;
                        pkA |= (((pwA >> (g * 4)) & 0xFu) * 0x00408102u) & 0x02020202u;
                        uint32_t nlA = (((nwA >> (g * 4)) & 0xFu) * 0x00204081u) & 0x01010101u;
                        pkA = (pkA ^ (nlA * 0xFFu)) + nlA;
                        pkB |= (((pwB >> (g * 4)) & 0xFu) * 0x00408102u) & 0x02020202u;
                        uint32_t nlB = (((nwB >> (g * 4)) & 0xFu) * 0x00204081u) & 0x01010101u;
                        pkB = (pkB ^ (nlB * 0xFFu)) + nlB;
                        for (int b = 0; b < 4; ++b) {
                            w_int[w * 32 + g * 4 + b]       = (int32_t)(int8_t)((pkA >> (b * 8)) & 0xFFu);
                            w_int[256 + w * 32 + g * 4 + b] = (int32_t)(int8_t)((pkB >> (b * 8)) & 0xFFu);
                        }
                    }
                }
            } else {
                int n1_l = 0;
                for (int w = 0; w < 16; ++w) n1_l += (int)popcnt32(b0[lane * 16 + w] ^ b1[lane * 16 + w]);
                int n0_l = 512 - n1_l;
                int8_t w0_buf[512], w1_buf[512];
                rt_decode_mode_b_stream(bsA, n0_l, is_rle0, 0, fast_w0, fast_l0, fc0, fi0, cl0, spay0, ml0, w0_buf);
                rt_decode_mode_b_stream(bsB, n1_l, is_rle1, 1, fast_w1, fast_l1, fc1, fi1, cl1, spay1, ml1, w1_buf);
                int i0 = 0, i1 = 0;
                for (int i = 0; i < 512; ++i) {
                    int wi = lane * 16 + (i >> 5);
                    int bi = i & 31;
                    int ps = (int)(((b0[wi] ^ b1[wi]) >> bi) & 1u);
                    int neg = (int)((b1[wi] >> bi) & 1u);
                    int v = ps ? (int)w1_buf[i1++] : (int)w0_buf[i0++];
                    w_int[i] = neg ? -v : v;
                }
            }

            // Pack w_int[512] into coalesced uint4 nibbles u = clamp((w + 15)/2, 0, 15)
            for (int w = 0; w < 16; ++w) {
                for (int j = 0; j < 4; ++j) {
                    uint32_t pack32 = 0u;
                    for (int b = 0; b < 4; ++b) {
                        for (int hi = 0; hi < 2; ++hi) {
                            int idx = j * 8 + hi * 4 + b;
                            int wv = w_int[w * 32 + idx];
                            int u;
                            if (wv < -15) u = 0;
                            else if (wv > 15) u = 15;
                            else u = (wv + 15) >> 1;
                            int w_base = 2 * u - 15;
                            pack32 |= ((uint32_t)u << (b * 8 + hi * 4));
                            if (w_base != wv) {
                                int t_T = lane * 512 + w * 32 + idx;
                                int in_loc = t_T / blk_k;
                                int ik_loc = t_T - in_loc * blk_k;
                                int gn = nb * blk_n + in_loc;
                                int gk = kb * blk_k + ik_loc;
                                float dv = (float)wv * tile_scale - (float)w_base * tile_scale;
                                ols.push_back(OutlierEntry{gn, gk, dv});
                            }
                        }
                    }
                    if (nib_dst) nib_dst[(w * 32 + lane) * 4 + j] = pack32;
                }
            }
        }
    }
    if (out_buf) memset(out_buf + cur_off, 0, 16);

    // Merge incoming archive outliers + ZP4 clamp residuals, sort by (n, k), coalesce duplicates
    size_t est_ol = (size_t)in_n_outliers;
    for (int t = 0; t < n_tiles; ++t) est_ol += tile_ols[(size_t)t].size();
    std::vector<OutlierEntry> all_ol;
    all_ol.reserve(est_ol);
    for (int i = 0; i < in_n_outliers; ++i) {
        all_ol.push_back(OutlierEntry{in_ol_n[i], in_ol_k[i], in_ol_dv[i]});
    }
    for (int t = 0; t < n_tiles; ++t) {
        const auto& v = tile_ols[(size_t)t];
        all_ol.insert(all_ol.end(), v.begin(), v.end());
    }
    std::sort(all_ol.begin(), all_ol.end(), [](const OutlierEntry& a, const OutlierEntry& b) {
        return (a.n != b.n) ? (a.n < b.n) : (a.k < b.k);
    });
    std::vector<OutlierEntry> merged;
    merged.reserve(all_ol.size());
    for (const auto& e : all_ol) {
        if (!merged.empty() && merged.back().n == e.n && merged.back().k == e.k) {
            merged.back().dv += e.dv;
        } else {
            merged.push_back(e);
        }
    }
    std::vector<OutlierEntry> clean;
    clean.reserve(merged.size());
    for (const auto& e : merged) {
        if (e.dv != 0.0f) clean.push_back(e);
    }

    if (out_n_outliers) *out_n_outliers = (int32_t)clean.size();
    if (out_ol_n && out_ol_k && out_ol_dv) {
        if ((int)clean.size() > out_ol_cap) return -3;
        for (size_t i = 0; i < clean.size(); ++i) {
            out_ol_n[i] = clean[i].n;
            out_ol_k[i] = clean[i].k;
            out_ol_dv[i] = clean[i].dv;
        }
    }
    return 0;
}

// ==============================================================================
// EXPORT 2: Decode PCLQ-RT v1/v2 tensor -> FP32 [N, K] (exact SWAR GPU-equivalent)
// ==============================================================================
DLLEXPORT int pclq_rt_decode_to_f32_cpu(
    const uint8_t*  rt_buf,
    const uint32_t* tile_off_16b,
    const uint32_t* info_mask_T,     // [2 * 512]
    const uint32_t* dither_T,        // [2 * 512]
    const uint16_t* prefix_popc_T,   // [2 * 512]
    int rt_mode, int is_rle0, int is_rle1, int b_raw,
    const uint32_t* fast_w0, const uint8_t* fast_l0,
    const uint32_t* fc0, const uint16_t* fi0, const uint16_t* cl0, const uint32_t* spay0, int ml0,
    const uint32_t* fast_w1, const uint8_t* fast_l1,
    const uint32_t* fc1, const uint16_t* fi1, const uint16_t* cl1, const uint32_t* spay1, int ml1,
    const int32_t*  ol_n, const int32_t* ol_k, const float* ol_dv, int n_outliers,
    int n_kblk, int n_nblk, int blk_k, int blk_n, int k0,
    float* out_nk_f32                // [N, K] row-major
) {
    const int N = n_nblk * blk_n;
    const int K = n_kblk * blk_k;
    const int n_tiles = n_nblk * n_kblk;
    const int raw_bias = (b_raw > 0) ? (1 << (b_raw - 1)) : 0;
    const uint32_t polar_u32_cnt = (uint32_t)((k0 + 13533 + 31) / 32); // exact for k1=13533; computed below from masks
    uint32_t k1_calc = 0u;
    for (int wi = 0; wi < 512; ++wi) k1_calc += popcnt32(info_mask_T[512 + wi]);
    const uint32_t pol_cnt_exact = ((uint32_t)k0 + k1_calc + 31u) / 32u;
    const uint32_t raw_u32_cnt = (uint32_t)(512 * b_raw);
    (void)polar_u32_cnt;

    #pragma omp parallel for schedule(dynamic, 16)
    for (int t = 0; t < n_tiles; ++t) {
        int nb = t / n_kblk;
        int kb = t - nb * n_kblk;
        const uint8_t* tile = rt_buf + ((size_t)tile_off_16b[t] << 4);
        float tile_scale;
        memcpy(&tile_scale, tile + 0, 4);
        const uint8_t* lane_words = tile + 16;
        uint32_t lane_end[32];
        uint32_t acc_w = 0u;
        for (int l = 0; l < 32; ++l) { acc_w += (uint32_t)lane_words[l]; lane_end[l] = acc_w; }
        const uint32_t* pol_src  = reinterpret_cast<const uint32_t*>(tile + ((rt_mode == 4 || rt_mode == 5) ? 16 : 48));
        const uint32_t* raw_src  = pol_src + pol_cnt_exact;
        const uint32_t* ent_src  = raw_src + raw_u32_cnt;

        uint32_t b0[512], b1[512];
        if (rt_mode != 5) {
            for (int wi = 0; wi < 512; ++wi) {
                uint32_t m0 = info_mask_T[wi];
                uint32_t bits0 = (m0 != 0u) ? read_bits_lsb_u32(pol_src, (uint32_t)prefix_popc_T[wi], (int)popcnt32(m0)) : 0u;
                b0[wi] = expand_info_bits(bits0, m0, dither_T[wi]);

                if (rt_mode != 4) {
                    uint32_t m1 = info_mask_T[512 + wi];
                    uint32_t bits1 = (m1 != 0u) ? read_bits_lsb_u32(pol_src, (uint32_t)k0 + (uint32_t)prefix_popc_T[512 + wi], (int)popcnt32(m1)) : 0u;
                    b1[wi] = expand_info_bits(bits1, m1, dither_T[512 + wi]);
                }
            }
            polar_16384_cpu(b0);
            if (rt_mode != 4) polar_16384_cpu(b1);
        }

        for (int lane = 0; lane < 32; ++lane) {
            uint32_t ws = (lane == 0) ? 0u : (uint32_t)lane_end[lane - 1];
            uint32_t we = (uint32_t)lane_end[lane];

            int32_t w_int[512];
            if (rt_mode == 5) {
                // MODE_E_ZP4: 16B hdr + 8192B uint4 nibbles (ZERO Polar, ZERO escapes!)
                const uint32_t* nib_src = pol_src;
                for (int w = 0; w < 16; ++w) {
                    const uint32_t* q4 = nib_src + (w * 32 + lane) * 4;
                    for (int j = 0; j < 4; ++j) {
                        uint32_t pack32 = q4[j];
                        for (int b = 0; b < 4; ++b) {
                            for (int hi = 0; hi < 2; ++hi) {
                                int idx = j * 8 + hi * 4 + b;
                                int u = (int)((pack32 >> (b * 8 + hi * 4)) & 0xFu);
                                w_int[w * 32 + idx] = 2 * u - 15;
                            }
                        }
                    }
                }
            } else if (rt_mode == 4) {
                // MODE_D_NP4P1: 16B hdr + 272B ps_polar + 8192B uint4 nibs + warp-interleaved escapes
                const uint32_t* nib_src = pol_src + NP4P1_POL_PS_U32_CNT;
                const uint32_t* esc_src = nib_src + (16u * 32u * 4u);
                WarpStridedNib4ReaderCpu er;
                er.init(esc_src + lane);
                for (int w = 0; w < 16; ++w) {
                    uint32_t pw = b0[lane * 16 + w];
                    const uint32_t* q4 = nib_src + (w * 32 + lane) * 4;
                    for (int j = 0; j < 4; ++j) {
                        uint32_t pack32 = q4[j];
                        for (int b = 0; b < 4; ++b) {
                            for (int hi = 0; hi < 2; ++hi) {
                                int idx = j * 8 + hi * 4 + b;
                                uint32_t c4 = (pack32 >> (b * 8 + hi * 4)) & 0xFu;
                                int ps_bit = (int)((pw >> idx) & 1u);
                                int kp = (c4 < 15u) ? (int)c4 : (15 + er.read_esc_dk_np4());
                                w_int[w * 32 + idx] = 4 * kp + 2 * ps_bit - 31;
                            }
                        }
                    }
                }
            } else if (rt_mode == 3) {
                // MODE_C_BP3E4: lane-interleaved 3-bit bitplanes + 4-bit LSB nibble escape stream
                const uint32_t* bp_src  = pol_src + pol_cnt_exact;
                const uint32_t* esc_src = bp_src + (16u * 3u * 32u);
                LsbNib4ReaderCpu er;
                er.init(esc_src + ws);
                for (int w = 0; w < 16; ++w) {
                    uint32_t p0 = bp_src[(w * 3 + 0) * 32 + lane];
                    uint32_t p1 = bp_src[(w * 3 + 1) * 32 + lane];
                    uint32_t p2 = bp_src[(w * 3 + 2) * 32 + lane];
                    uint32_t pw = b0[lane * 16 + w] ^ b1[lane * 16 + w];
                    uint32_t nw = b1[lane * 16 + w];
                    for (int g = 0; g < 8; ++g) {
                        uint32_t b0g = (p0 >> (g * 4)) & 0xFu;
                        uint32_t b1g = (p1 >> (g * 4)) & 0xFu;
                        uint32_t b2g = (p2 >> (g * 4)) & 0xFu;
                        uint32_t ps4 = (pw >> (g * 4)) & 0xFu;
                        uint32_t ng4 = (nw >> (g * 4)) & 0xFu;
                        uint32_t v = ((ps4 * 0x00408102u) & 0x02020202u)
                                   | ((b0g * 0x01020408u) & 0x08080808u)
                                   | ((b1g * 0x02040810u) & 0x10101010u)
                                   | ((b2g * 0x04081020u) & 0x20202020u);
                        uint32_t pk = (v + 0x69696969u) ^ 0x80808080u;
                        uint32_t nl = (ng4 * 0x00204081u) & 0x01010101u;
                        pk = (pk ^ (nl * 0xFFu)) + nl;
                        for (int b = 0; b < 4; ++b) {
                            w_int[w * 32 + g * 4 + b] = (int32_t)(int8_t)((pk >> (b * 8)) & 0xFFu);
                        }
                    }
                    uint32_t em = p0 & p1 & p2;
                    while (em) {
                        uint32_t lsb = em & (0u - em);
                        int bit = (int)popcnt32(lsb - 1u);
                        em ^= lsb;
                        int q_true = er.read_esc_q();
                        int ps = (int)((pw >> bit) & 1u);
                        int ng = (int)((nw >> bit) & 1u);
                        int wv = 8 * q_true + 2 * ps + 1;
                        w_int[w * 32 + bit] = ng ? -wv : wv;
                    }
                }
            } else {
            RtMsbReader bsA, bsB;
            bsA.init(ent_src + ws, +1);
            bsB.init(ent_src + we, -1);

            if (rt_mode == 0) {
                // MODE_A_G2 (exact SWAR for b_raw==0, split hi/lo for b_raw>0)
                const uint32_t* l_raw = (b_raw > 0) ? (raw_src + lane * (16 * b_raw)) : nullptr;
                for (int w = 0; w < 16; ++w) {
                    uint32_t pw = b0[lane * 16 + w] ^ b1[lane * 16 + w];
                    uint32_t nw = b1[lane * 16 + w];
                    for (int g = 0; g < 8; ++g) {
                        uint32_t pA = rt_decode_g2_pair(bsA, fast_w0, fc0, fi0, cl0, spay0, ml0, b_raw);
                        uint32_t pB = rt_decode_g2_pair(bsB, fast_w0, fc0, fi0, cl0, spay0, ml0, b_raw);
                        uint32_t pk = pA | (pB << 16);
                        uint32_t ps4 = (pw >> (g * 4)) & 0xFu;
                        uint32_t neg4 = (nw >> (g * 4)) & 0xFu;
                        int base4 = w * 32 + g * 4;
                        if (b_raw == 0) {
                            // Exact Lean-4-proven 7-op SWAR!
                            pk |= (ps4 * 0x00408102u) & 0x02020202u;
                            uint32_t nl = (neg4 * 0x00204081u) & 0x01010101u;
                            pk = (pk ^ (nl * 0xFFu)) + nl;
                            for (int b = 0; b < 4; ++b) {
                                w_int[base4 + b] = (int32_t)(int8_t)((pk >> (b * 8)) & 0xFFu);
                            }
                        } else {
                            for (int b = 0; b < 4; ++b) {
                                int qh = (int)(int8_t)((pk >> (b * 8)) & 0xFFu);
                                int rw = (int)read_bits_lsb_u32(l_raw, (uint32_t)((base4 + b) * b_raw), b_raw);
                                int q_sym = ((qh << b_raw) | rw) - raw_bias;
                                int ps = (int)((ps4 >> b) & 1u);
                                int neg = (int)((neg4 >> b) & 1u);
                                int wi_v = 8 * q_sym + 2 * ps + 1;
                                w_int[base4 + b] = neg ? -wi_v : wi_v;
                            }
                        }
                    }
                }
            } else if (rt_mode == 1) {
                // MODE_A_G3: Stream A = [0..255], Stream B = [256..511]
                uint64_t qbufA = 0ull, qbufB = 0ull;
                int cntA = 0, cntB = 0;
                for (int w = 0; w < 8; ++w) {
                    uint32_t pwA = b0[lane * 16 + w] ^ b1[lane * 16 + w];
                    uint32_t nwA = b1[lane * 16 + w];
                    uint32_t pwB = b0[lane * 16 + 8 + w] ^ b1[lane * 16 + 8 + w];
                    uint32_t nwB = b1[lane * 16 + 8 + w];
                    for (int g = 0; g < 8; ++g) {
                        while (cntA < 4) {
                            uint32_t t3 = rt_decode_g3_triple(bsA, fast_w0, fc0, fi0, cl0, spay0, ml0);
                            qbufA |= ((uint64_t)t3) << (cntA * 8);
                            cntA += 3;
                        }
                        while (cntB < 4) {
                            uint32_t t3 = rt_decode_g3_triple(bsB, fast_w0, fc0, fi0, cl0, spay0, ml0);
                            qbufB |= ((uint64_t)t3) << (cntB * 8);
                            cntB += 3;
                        }
                        uint32_t pkA = (uint32_t)(qbufA & 0xFFFFFFFFull); qbufA >>= 32; cntA -= 4;
                        uint32_t pkB = (uint32_t)(qbufB & 0xFFFFFFFFull); qbufB >>= 32; cntB -= 4;

                        uint32_t ps4A = (pwA >> (g * 4)) & 0xFu, neg4A = (nwA >> (g * 4)) & 0xFu;
                        pkA |= (ps4A * 0x00408102u) & 0x02020202u;
                        uint32_t nlA = (neg4A * 0x00204081u) & 0x01010101u;
                        pkA = (pkA ^ (nlA * 0xFFu)) + nlA;

                        uint32_t ps4B = (pwB >> (g * 4)) & 0xFu, neg4B = (nwB >> (g * 4)) & 0xFu;
                        pkB |= (ps4B * 0x00408102u) & 0x02020202u;
                        uint32_t nlB = (neg4B * 0x00204081u) & 0x01010101u;
                        pkB = (pkB ^ (nlB * 0xFFu)) + nlB;

                        for (int b = 0; b < 4; ++b) {
                            w_int[w * 32 + g * 4 + b]       = (int32_t)(int8_t)((pkA >> (b * 8)) & 0xFFu);
                            w_int[256 + w * 32 + g * 4 + b] = (int32_t)(int8_t)((pkB >> (b * 8)) & 0xFFu);
                        }
                    }
                }
            } else {
                // MODE_B_DUALPS
                int n1_l = 0;
                for (int w = 0; w < 16; ++w) n1_l += (int)popcnt32(b0[lane * 16 + w] ^ b1[lane * 16 + w]);
                int n0_l = 512 - n1_l;
                int8_t w0_buf[512], w1_buf[512];
                rt_decode_mode_b_stream(bsA, n0_l, is_rle0, 0, fast_w0, fast_l0, fc0, fi0, cl0, spay0, ml0, w0_buf);
                rt_decode_mode_b_stream(bsB, n1_l, is_rle1, 1, fast_w1, fast_l1, fc1, fi1, cl1, spay1, ml1, w1_buf);
                int i0 = 0, i1 = 0;
                for (int i = 0; i < 512; ++i) {
                    int wi = lane * 16 + (i >> 5);
                    int bi = i & 31;
                    int ps = (int)(((b0[wi] ^ b1[wi]) >> bi) & 1u);
                    int neg = (int)((b1[wi] >> bi) & 1u);
                    int v = ps ? (int)w1_buf[i1++] : (int)w0_buf[i0++];
                    w_int[i] = neg ? -v : v;
                }
            }
            } // end if (rt_mode == 3) else

            // Write lane's 512 weights to out_nk_f32[N, K]
            for (int i = 0; i < 512; ++i) {
                int t_T = lane * 512 + i;
                int in_loc = t_T / blk_k;
                int ik_loc = t_T - in_loc * blk_k;
                int gn = nb * blk_n + in_loc;
                int gk = kb * blk_k + ik_loc;
                out_nk_f32[(size_t)gn * (size_t)K + (size_t)gk] = (float)w_int[i] * tile_scale;
            }
        }
    }

    // Apply sparse FP32 outliers (if any)
    for (int i = 0; i < n_outliers; ++i) {
        out_nk_f32[(size_t)ol_n[i] * (size_t)K + (size_t)ol_k[i]] += ol_dv[i];
    }
    return 0;
}

// ==============================================================================
// EXPORT 3: Archive reference decode -> FP32 [N, K] (for exact parity check)
// ==============================================================================
DLLEXPORT int pclq_archive_decode_to_f32_cpu(
    const uint8_t*  pkt_in,
    const uint16_t* tile_rms_f16,
    const float*    delta_list,
    const uint32_t* info_mask_br,
    const uint32_t* dither_br,
    const uint16_t* prefix_popc_br,
    const uint32_t* arch_flut0, const uint32_t* arch_fc0, const uint16_t* arch_fi0,
    const uint16_t* arch_cl0,   const uint16_t* arch_ss0, int arch_ml0,
    const uint32_t* arch_flut1, const uint32_t* arch_fc1, const uint16_t* arch_fi1,
    const uint16_t* arch_cl1,   const uint16_t* arch_ss1, int arch_ml1,
    const int32_t*  sp0_arr,
    const int32_t*  sp1_arr,
    int n_kblk, int n_nblk, int blk_k, int blk_n,
    int total_bytes, int k0, int k1, int b_raw,
    float* out_nk_f32
) {
    auto load_sp = [](const int32_t* a) -> StreamSpec {
        StreamSpec s;
        s.mode = a[0]; s.g = a[1]; s.q_neg = a[2]; s.q_pos = a[3];
        s.base_s = a[4]; s.pad_idx = a[5];
        for (int i = 0; i < 4; ++i) s.nz_vals[i] = a[6 + i];
        s.tbl_stride = a[10];
        return s;
    };
    StreamSpec sp0 = load_sp(sp0_arr);
    StreamSpec sp1 = load_sp(sp1_arr);
    const int K = n_kblk * blk_k;
    const int n_tiles = n_kblk * n_nblk;
    const int total_bits = total_bytes * 8;
    const int raw_start = 8 + k0 + k1;
    const int var_start = raw_start + b_raw * N16K;
    const int raw_bias = (b_raw > 0) ? (1 << (b_raw - 1)) : 0;

    auto f16_to_f32 = [](uint16_t h) -> float {
        uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
        uint32_t exp  = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x03FFu;
        uint32_t f;
        if (exp == 0u) {
            if (mant == 0u) f = sign;
            else {
                exp = 1u;
                while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
                mant &= 0x03FFu;
                f = sign | ((exp + 112u) << 23) | (mant << 13);
            }
        } else if (exp == 31u) f = sign | 0x7F800000u | (mant << 13);
        else f = sign | ((exp + 112u) << 23) | (mant << 13);
        float out; memcpy(&out, &f, 4); return out;
    };

    #pragma omp parallel for schedule(dynamic, 16)
    for (int t_in = 0; t_in < n_tiles; ++t_in) {
        int kb = t_in / n_nblk;
        int nb = t_in - kb * n_nblk;
        const uint8_t* pkt = pkt_in + (size_t)t_in * (size_t)total_bytes;
        int di = (int)pkt[0];
        uint32_t b0[512], b1[512];
        for (int wi = 0; wi < 512; ++wi) {
            uint32_t m0 = info_mask_br[wi];
            uint32_t bits0 = (m0 != 0u) ? read_bits_lsb_u8(pkt, 8u + (uint32_t)prefix_popc_br[wi], (int)popcnt32(m0)) : 0u;
            b0[wi] = expand_info_bits(bits0, m0, dither_br[wi]);
            uint32_t m1 = info_mask_br[512 + wi];
            uint32_t bits1 = (m1 != 0u) ? read_bits_lsb_u8(pkt, (uint32_t)(8 + k0) + (uint32_t)prefix_popc_br[512 + wi], (int)popcnt32(m1)) : 0u;
            b1[wi] = expand_info_bits(bits1, m1, dither_br[512 + wi]);
        }
        polar_16384_cpu(b0);
        polar_16384_cpu(b1);
        int n1 = 0;
        for (int w = 0; w < 512; ++w) n1 += (int)popcnt32(b0[w] ^ b1[w]);
        int n0 = N16K - n1;
        int8_t qh0[N16K], qh1[N16K];
        unpack_stream_archive(pkt, var_start, +1, var_start, total_bits, n0, sp0,
            arch_flut0 + (size_t)di * FAST_SIZE,
            arch_fc0 + (size_t)di * MAX_CANON_STRIDE,
            arch_fi0 + (size_t)di * MAX_CANON_STRIDE,
            arch_cl0 + (size_t)di * MAX_CANON_STRIDE,
            arch_ss0 + (size_t)di * (size_t)sp0.tbl_stride, arch_ml0, qh0);
        unpack_stream_archive(pkt, total_bits - 1, -1, var_start, total_bits, n1, sp1,
            arch_flut1 + (size_t)di * FAST_SIZE,
            arch_fc1 + (size_t)di * MAX_CANON_STRIDE,
            arch_fi1 + (size_t)di * MAX_CANON_STRIDE,
            arch_cl1 + (size_t)di * MAX_CANON_STRIDE,
            arch_ss1 + (size_t)di * (size_t)sp1.tbl_stride, arch_ml1, qh1);

        float delta_y = delta_list[di];
        float rms_f32 = f16_to_f32(tile_rms_f16[t_in]);
        float tile_scale = 0.5f * delta_y * rms_f32;
        int i0 = 0, i1 = 0;
        for (int ik = 0; ik < blk_k; ++ik) {
            for (int in = 0; in < blk_n; ++in) {
                int t = ik * blk_n + in;
                uint32_t b0b = (b0[t >> 5] >> (t & 31)) & 1u;
                uint32_t b1b = (b1[t >> 5] >> (t & 31)) & 1u;
                uint32_t psb = b0b ^ b1b;
                int32_t qh = (int32_t)(psb ? qh1[i1++] : qh0[i0++]);
                int32_t q_sym = (b_raw == 0) ? qh : (((qh << b_raw) | (int32_t)read_bits_lsb_u8(pkt, (uint32_t)(raw_start + t * b_raw), b_raw)) - raw_bias);
                int32_t q = b1b ? -(q_sym + 1) : q_sym;
                int p = (int)(b0b | (b1b << 1));
                int32_t w_int = 2 * (q * 4 + p) + 1;
                float w = (float)w_int * tile_scale;
                out_nk_f32[(size_t)(nb * blk_n + in) * (size_t)K + (size_t)(kb * blk_k + ik)] = w;
            }
        }
    }
    return 0;
}

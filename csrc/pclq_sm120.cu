// ==============================================================================
// pclq_sm120.cu — Kumiko Runtime (krt) v1 Dedicated Single-GPU Blackwell sm_120 Kernels
// ==============================================================================
// Native PCLQ (N = 16,384, G_4 x G_4096, 0-ANS / 0-Mul, 4-9 KB Fast LUT)
// Pure PCLQ runtime kernels. Zero atomicAdd. Zero register spills.
//
// Kernel Suite:
//   1. Fused 2-Pass Strided Q_L Input Prep + Per-blk_k INT8 Quant (Zero-idiv):
//        - launch_pclq_prep_i8_blk_bf16
//        - launch_pclq_prep_i8_blk_multi_bf16       (Q+K+V+AttnGate, Gate+Up)
//        - launch_pclq_rmsnorm_prep_i8_blk_multi    (RMSNorm + Multi Q_L + INT8)
//        - launch_pclq_silu_mul_prep_i8_blk_bf16    (SiLU*Up + Q_L + INT8)
//        - launch_pclq_sigmoid_mul_prep_i8_blk_bf16 (Sigmoid*Attn + Q_L + INT8)
//   2. Register-Only 1-Warp Polar Involution (`polar_warp_16384`, 0 SMEM) +
//      2-Stage `cp.async` Double-Buffered Tile Streaming:
//        - launch_pclq_gemv_m1                      (M=1 Decode, Mode A/B, b_raw=0..3)
//        - launch_pclq_multi_m1                     (Fused 2/4-Proj M=1 Decode)
//        - launch_pclq_mma_m16                      (M=2..16 5th-Gen TC mma.m16n8k32)
//        - launch_pclq_unpack_i8_nk                 (Prefill >400 Gw/s INT8 Unpack)
//        - launch_pclq_unpack_bf16_nk               (Prefill BF16 Unpack for b_raw>0)
//        - launch_pclq_igemm_tilescaled_bf16        (Tile-Scaled TC mma.m16n8k32 GEMM)
//   3. Single-GPU Companion Kernels:
//        - launch_pclq_int8_lmhead_softcap          (dp4a INT8 LM Head + softcap)
//        - launch_pclq_outlier_fixup                (Sparse FP32 fixup when n_ol > 0)
// ==============================================================================

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

#ifdef _WIN32
#define DLLEXPORT extern "C" __declspec(dllexport)
#else
#define DLLEXPORT extern "C" __attribute__((visibility("default")))
#endif

static constexpr int MAX_CANON_STRIDE = 22;
static constexpr int POLAR_U32_CNT = 488; // exact for k0=2064, k1=13533

// ==============================================================================
// 0. LOW-LEVEL PTX & MATH HELPERS
// ==============================================================================
__device__ __forceinline__ int dp4a_s8s8(int32_t a4, int32_t b4, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a4), "r"(b4), "r"(c));
    return r;
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t d[4], const uint32_t a[4], const uint32_t b[2], const int32_t c[4]
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
#endif
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template<int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

__device__ __forceinline__ uint32_t pack_i8x4(int a0, int a1, int a2, int a3) {
    return ((uint32_t)(uint8_t)(int8_t)a0)
         | (((uint32_t)(uint8_t)(int8_t)a1) << 8)
         | (((uint32_t)(uint8_t)(int8_t)a2) << 16)
         | (((uint32_t)(uint8_t)(int8_t)a3) << 24);
}

// Lean-4 proven 7-op branchless 4-lane SWAR: +2*ps (carry-free OR) & (-1)^neg (zero-carry odd neg)
__device__ __forceinline__ uint32_t swar_apply_ps_neg(uint32_t pk, uint32_t ps4, uint32_t neg4) {
    pk |= (ps4 * 0x00408102u) & 0x02020202u;
    uint32_t nl = (neg4 * 0x00204081u) & 0x01010101u;
    return (pk ^ (nl * 0xFFu)) + nl;
}

__device__ __forceinline__ uint32_t swar_apply_neg_odd(uint32_t pk, uint32_t neg4) {
    uint32_t nl = (neg4 * 0x00204081u) & 0x01010101u;
    return (pk ^ (nl * 0xFFu)) + nl;
}

// ==============================================================================
// 1. ZERO-IDIV FAST BARRETT RECIPROCAL & 2-PASS STRIDED Q_L INPUT PREP
// ==============================================================================
struct FastDiv {
    uint32_t d;
    uint32_t magic;
    uint32_t shift;
};

static inline FastDiv make_fast_div(uint32_t d) {
    FastDiv fd;
    fd.d = d;
    uint32_t s = 0u;
    while ((1u << s) < d) ++s;
    if ((d & (d - 1u)) == 0u) {
        fd.magic = 0u;
        fd.shift = s;
    } else {
        // 2^(s-1) < d < 2^s => ceil(2^(32 + s - 1) / d) < 2^32 (fits cleanly in uint32_t!)
        uint32_t sh = s - 1u;
        uint64_t num = (1ull << (32u + sh)) + (uint64_t)(d - 1u);
        fd.magic = (uint32_t)(num / (uint64_t)d);
        fd.shift = sh;
    }
    return fd;
}

__device__ __forceinline__ int stride_perm_fast(int idx, FastDiv fd) {
    uint32_t u = (uint32_t)idx;
    uint32_t col = (fd.magic == 0u) ? (u >> fd.shift) : (__umulhi(u, fd.magic) >> fd.shift);
    uint32_t rblk = u - col * fd.d;
    return (int)((rblk << 7) + col);
}

__device__ __forceinline__ void h128_warp_reg(float v[4], int lane) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        float s = (lane & mask) ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float o = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask);
            v[i] = fmaf(v[i], s, o);
        }
    }
    const float inv_sq128 = 0.08838834764831844f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= inv_sq128;
}

// Quantize a 128-element warp block v[4] (lane 0..31) into per-blk_k INT8 (blk_k = 128 or 64)
// Directly writes vectorized int8 & blk_scale without a second SMEM pass!
template<int BLK_K>
__device__ __forceinline__ void quantize_h128_blk_and_store(
    float v[4], int lane, int blk128, int8_t* dst_row, float* dst_sc_row
) {
    if constexpr (BLK_K == 128) {
        float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
        am = fmaxf(am, 1e-8f);
        if (lane == 0) dst_sc_row[blk128] = am / 127.0f;
        float inv_sc = 127.0f / am;
        int base = blk128 << 7;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst_row[base + (i << 5) + lane] = (int8_t)max(-127, min(127, __float2int_rn(v[i] * inv_sc)));
        }
    } else {
        // BLK_K == 64: v[0], v[1] = first 64 elements; v[2], v[3] = second 64 elements!
        float am0 = fmaxf(fabsf(v[0]), fabsf(v[1]));
        float am1 = fmaxf(fabsf(v[2]), fabsf(v[3]));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, off));
            am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, off));
        }
        am0 = fmaxf(am0, 1e-8f);
        am1 = fmaxf(am1, 1e-8f);
        if (lane == 0) {
            dst_sc_row[blk128 * 2 + 0] = am0 / 127.0f;
            dst_sc_row[blk128 * 2 + 1] = am1 / 127.0f;
        }
        float inv0 = 127.0f / am0;
        float inv1 = 127.0f / am1;
        int base = blk128 << 7;
        dst_row[base +  0 + lane] = (int8_t)max(-127, min(127, __float2int_rn(v[0] * inv0)));
        dst_row[base + 32 + lane] = (int8_t)max(-127, min(127, __float2int_rn(v[1] * inv0)));
        dst_row[base + 64 + lane] = (int8_t)max(-127, min(127, __float2int_rn(v[2] * inv1)));
        dst_row[base + 96 + lane] = (int8_t)max(-127, min(127, __float2int_rn(v[3] * inv1)));
    }
}

// Single-pass SMEM (only K floats, NOT 2*K! Because pass 2 quantizes directly in registers!)
// K <= 19968 -> 19968 * 4 = 79,872 B fits in FP32 SMEM with ZERO FP16 loss!
template<int ACT_MODE, int BLK_K>
__global__ void k_pclq_prep_i8_blk(
    const __nv_bfloat16* __restrict__ x0,      // x (or gate for SiLU, attn_out for Sigmoid)
    const __nv_bfloat16* __restrict__ x1,      // nullptr (or up for SiLU, attn_gate for Sigmoid)
    const float* __restrict__ su,
    const float* __restrict__ s2,
    int8_t* __restrict__ xq_out,
    float* __restrict__ blk_scales,
    int M, int K, FastDiv fd_nblk
) {
    extern __shared__ float s0[]; // K floats (<= 79,872 B!)
    const int row = blockIdx.x;
    if (row >= M) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_blk128 = K >> 7;
    const int n_kblk = (BLK_K == 128) ? n_blk128 : (n_blk128 << 1);
    const size_t x_off = (size_t)row * (size_t)K;

    for (int blk = warp; blk < n_blk128; blk += n_warps) {
        int base = blk << 7;
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = base + (i << 5) + lane;
            float xv = __bfloat162float(__ldg(&x0[x_off + idx]));
            if constexpr (ACT_MODE == 1) {
                // SiLU(x0) * x1
                float uv = __bfloat162float(__ldg(&x1[x_off + idx]));
                xv = (xv / (1.0f + __expf(-xv))) * uv;
            } else if constexpr (ACT_MODE == 2) {
                // Sigmoid(x1) * x0
                float gv = __bfloat162float(__ldg(&x1[x_off + idx]));
                xv = xv / (1.0f + __expf(-gv));
            }
            v[i] = xv * __ldg(&su[idx]);
        }
        h128_warp_reg(v, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) s0[base + (i << 5) + lane] = v[i];
    }
    __syncthreads();

    int8_t* dst_row = xq_out + x_off;
    float* dst_sc = blk_scales + (size_t)row * (size_t)n_kblk;
    for (int blk = warp; blk < n_blk128; blk += n_warps) {
        int base = blk << 7;
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = base + (i << 5) + lane;
            v[i] = s0[stride_perm_fast(idx, fd_nblk)] * __ldg(&s2[idx]);
        }
        h128_warp_reg(v, lane);
        quantize_h128_blk_and_store<BLK_K>(v, lane, blk, dst_row, dst_sc);
    }
}

// Fused Multi-Proj (optional RMSNorm + 2 or 4 projections in 1 launch!)
// Grid: dim3(M, n_proj) — reads x once per (m, proj) from L2, optionally applies RMSNorm inline!
template<int USE_RMSNORM, int BLK_K>
__global__ void k_pclq_prep_multi_i8_blk(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_w, // nullptr if USE_RMSNORM == 0
    float rms_eps,
    const float* su0, const float* su1, const float* su2, const float* su3,
    const float* s20, const float* s21, const float* s22, const float* s23,
    int8_t* __restrict__ xq_multi,            // [n_proj, M, K]
    float*  __restrict__ sc_multi,            // [n_proj, M, n_kblk]
    int n_proj, int M, int K, FastDiv fd_nblk
) {
    extern __shared__ float s0[]; // K floats
    __shared__ float s_sum[32];
    const int row = blockIdx.x;
    const int pid = blockIdx.y;
    if (row >= M || pid >= n_proj) return;

    const float* su = (pid == 0) ? su0 : ((pid == 1) ? su1 : ((pid == 2) ? su2 : su3));
    const float* s2 = (pid == 0) ? s20 : ((pid == 1) ? s21 : ((pid == 2) ? s22 : s23));
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_blk128 = K >> 7;
    const int n_kblk = (BLK_K == 128) ? n_blk128 : (n_blk128 << 1);
    const size_t x_off = (size_t)row * (size_t)K;

    float inv_rms = 1.0f;
    if constexpr (USE_RMSNORM != 0) {
        float sq = 0.0f;
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            float xv = __bfloat162float(__ldg(&x[x_off + i]));
            sq += xv * xv;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        if (lane == 0) s_sum[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < n_warps) ? s_sum[lane] : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
            if (lane == 0) s_sum[0] = rsqrtf(tot / (float)K + rms_eps);
        }
        __syncthreads();
        inv_rms = s_sum[0];
    }

    for (int blk = warp; blk < n_blk128; blk += n_warps) {
        int base = blk << 7;
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = base + (i << 5) + lane;
            float xv = __bfloat162float(__ldg(&x[x_off + idx]));
            if constexpr (USE_RMSNORM != 0) {
                xv = xv * inv_rms * __bfloat162float(__ldg(&norm_w[idx]));
            }
            v[i] = xv * __ldg(&su[idx]);
        }
        h128_warp_reg(v, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) s0[base + (i << 5) + lane] = v[i];
    }
    __syncthreads();

    int8_t* dst_row = xq_multi + ((size_t)pid * (size_t)M + (size_t)row) * (size_t)K;
    float* dst_sc = sc_multi + ((size_t)pid * (size_t)M + (size_t)row) * (size_t)n_kblk;
    for (int blk = warp; blk < n_blk128; blk += n_warps) {
        int base = blk << 7;
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = base + (i << 5) + lane;
            v[i] = s0[stride_perm_fast(idx, fd_nblk)] * __ldg(&s2[idx]);
        }
        h128_warp_reg(v, lane);
        quantize_h128_blk_and_store<BLK_K>(v, lane, blk, dst_row, dst_sc);
    }
}

// ==============================================================================
// 2. REGISTER-ONLY 1-WARP POLAR G_16384 INVOLUTION (ZERO SMEM, ZERO __syncthreads)
// ==============================================================================
__device__ __forceinline__ uint32_t polar_butterfly_32(uint32_t w) {
    w ^= (w & 0xAAAAAAAAu) >> 1;
    w ^= (w & 0xCCCCCCCCu) >> 2;
    w ^= (w & 0xF0F0F0F0u) >> 4;
    w ^= (w & 0xFF00FF00u) >> 8;
    w ^= (w & 0xFFFF0000u) >> 16;
    return w;
}

__device__ __forceinline__ uint32_t read_u32_unaligned_smem(const uint32_t* src, uint32_t bit_pos) {
    uint32_t w = bit_pos >> 5;
    uint32_t b = bit_pos & 31u;
    uint32_t lo = src[w];
    if (b == 0u) return lo;
    return __funnelshift_r(lo, src[w + 1], b);
}

__device__ __forceinline__ uint32_t expand_info_word(uint32_t bits, uint32_t mask, uint32_t dither) {
    if (mask == 0u) return dither;
    if (mask == 0xFFFFFFFFu) return bits;
    uint32_t out = dither & ~mask;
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

// Exact G_16384 Kronecker Polar Involution across 1 warp (32 lanes x 16 u32 words)
__device__ __forceinline__ void polar_warp_16384(uint32_t v[16], int lane) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = polar_butterfly_32(v[i]);
    // Intra-lane stages (stride = 1, 2, 4, 8)
    #pragma unroll
    for (int i = 0; i < 16; i += 2) v[i] ^= v[i + 1];
    #pragma unroll
    for (int i = 0; i < 16; i += 4) { v[i] ^= v[i + 2]; v[i + 1] ^= v[i + 3]; }
    #pragma unroll
    for (int i = 0; i < 16; i += 8) {
        v[i] ^= v[i + 4]; v[i + 1] ^= v[i + 5]; v[i + 2] ^= v[i + 6]; v[i + 3] ^= v[i + 7];
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] ^= v[i + 8];
    // Inter-lane stages (stride = 16, 32, 64, 128, 256 words)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        bool do_xor = ((lane & mask) == 0);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask);
            if (do_xor) v[i] ^= o;
        }
    }
}

__device__ __forceinline__ void decode_polar_tile_warp(
    const uint32_t* __restrict__ s_pol,
    const uint32_t* __restrict__ info_mask_T,
    const uint32_t* __restrict__ dither_T,
    const uint16_t* __restrict__ prefix_popc_T,
    int k0, int lane,
    uint32_t ps_w[16], uint32_t neg_w[16]
) {
    const int wbase = lane * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int wi = wbase + i;
        uint32_t m0 = __ldg(&info_mask_T[wi]);
        uint32_t d0 = __ldg(&dither_T[wi]);
        if (m0 == 0u) {
            ps_w[i] = d0;
        } else {
            uint32_t bits0 = read_u32_unaligned_smem(s_pol, (uint32_t)__ldg(&prefix_popc_T[wi]));
            ps_w[i] = expand_info_word(bits0, m0, d0);
        }

        uint32_t m1 = __ldg(&info_mask_T[512 + wi]);
        uint32_t d1 = __ldg(&dither_T[512 + wi]);
        if (m1 == 0u) {
            neg_w[i] = d1;
        } else {
            uint32_t bits1 = read_u32_unaligned_smem(s_pol, (uint32_t)k0 + (uint32_t)__ldg(&prefix_popc_T[512 + wi]));
            neg_w[i] = expand_info_word(bits1, m1, d1);
        }
    }
    polar_warp_16384(ps_w, lane);
    polar_warp_16384(neg_w, lane);
    #pragma unroll
    for (int i = 0; i < 16; ++i) ps_w[i] ^= neg_w[i]; // ps = b0 ^ b1, neg = b1
}

// ==============================================================================
// 3. SMEM 64-BIT DUAL-ENDED MSB BITSTREAM & 2-STAGE CANONICAL DECODERS
// ==============================================================================
struct CanonSlowDev {
    uint32_t first_code[MAX_CANON_STRIDE];
    uint16_t first_idx[MAX_CANON_STRIDE];
    uint16_t count_len[MAX_CANON_STRIDE];
    int max_len;
    const uint32_t* sorted_payload;
};

static inline CanonSlowDev make_canon_slow(
    const uint32_t* fc, const uint16_t* fi, const uint16_t* cl, int ml, const uint32_t* spay
) {
    CanonSlowDev s;
    for (int i = 0; i < MAX_CANON_STRIDE; ++i) {
        s.first_code[i] = fc ? fc[i] : 0u;
        s.first_idx[i]  = fi ? fi[i] : 0u;
        s.count_len[i]  = cl ? cl[i] : 0u;
    }
    s.max_len = ml;
    s.sorted_payload = spay;
    return s;
}

template<int DIR>
struct SmemMsbStream {
    const uint32_t* ptr;
    uint64_t bb;
    int av;

    __device__ __forceinline__ void init(const uint32_t* start) {
        if constexpr (DIR > 0) {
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

    __device__ __forceinline__ void refill() {
        if (av <= 32) {
            uint64_t nw;
            if constexpr (DIR > 0) nw = (uint64_t)(*ptr++);
            else                   nw = (uint64_t)(*--ptr);
            bb |= nw << (32 - av);
            av += 32;
        }
    }

    __device__ __forceinline__ uint32_t peek10() const { return (uint32_t)(bb >> 54); }
    __device__ __forceinline__ uint32_t peek20() const { return (uint32_t)(bb >> 44); }
    __device__ __forceinline__ void consume(int n) { bb <<= n; av -= n; }
    __device__ __forceinline__ int8_t read_s8() {
        refill();
        int8_t v = (int8_t)(uint8_t)(bb >> 56);
        consume(8);
        return v;
    }
};

template<int DIR, int B_RAW>
__device__ __forceinline__ uint32_t dev_decode_g2_pair(
    SmemMsbStream<DIR>& bs, const uint32_t* __restrict__ s_lut, const CanonSlowDev& slow
) {
    bs.refill();
    uint32_t e = s_lut[bs.peek10()];
    uint32_t meta = e & 0x7Fu;
    if (__builtin_expect(meta - 1u < 10u, 1)) {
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
        for (int l = 11; l <= slow.max_len; ++l) {
            uint32_t cnt = (uint32_t)slow.count_len[l];
            if (cnt == 0u) continue;
            uint32_t val = p20 >> (20 - l);
            if (val >= slow.first_code[l] && (val - slow.first_code[l]) < cnt) {
                pay = __ldg(&slow.sorted_payload[(uint32_t)slow.first_idx[l] + (val - slow.first_code[l])]);
                bs.consume(l);
                break;
            }
        }
    }
    uint32_t w0 = pay & 0xFFu;
    uint32_t w1 = (pay >> 8) & 0xFFu;
    if (pay & 0x10000u) {
        int q = (int)bs.read_s8();
        w0 = (uint32_t)(uint8_t)(int8_t)((B_RAW == 0) ? (8 * q + 1) : q);
    }
    if (pay & 0x20000u) {
        int q = (int)bs.read_s8();
        w1 = (uint32_t)(uint8_t)(int8_t)((B_RAW == 0) ? (8 * q + 1) : q);
    }
    return w0 | (w1 << 8);
}

template<int DIR>
__device__ __forceinline__ uint32_t dev_decode_g3_triple(
    SmemMsbStream<DIR>& bs, const uint32_t* __restrict__ s_lut, const CanonSlowDev& slow
) {
    bs.refill();
    uint32_t e = s_lut[bs.peek10()];
    uint32_t meta = e & 0xFFu;
    if (__builtin_expect(meta - 1u < 10u, 1)) {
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
        for (int l = 11; l <= slow.max_len; ++l) {
            uint32_t cnt = (uint32_t)slow.count_len[l];
            if (cnt == 0u) continue;
            uint32_t val = p20 >> (20 - l);
            if (val >= slow.first_code[l] && (val - slow.first_code[l]) < cnt) {
                pay = __ldg(&slow.sorted_payload[(uint32_t)slow.first_idx[l] + (val - slow.first_code[l])]);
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

// Mode B stream FIFO refill (RLE-Zero or Quad G=4) — 0 SMEM, pure registers!
template<int DIR, int IS_RLE, int PS_VAL>
struct ModeBStreamState {
    SmemMsbStream<DIR> bs;
    uint64_t qbuf;
    int qcnt;
    int zrem;
    uint8_t pending_nz;
    bool has_pending_nz;

    __device__ __forceinline__ void init(const uint32_t* start) {
        bs.init(start);
        qbuf = 0ull;
        qcnt = 0;
        zrem = 0;
        pending_nz = 0u;
        has_pending_nz = false;
    }

    __device__ __forceinline__ void ensure4(
        const uint32_t* __restrict__ s_fw, const uint8_t* __restrict__ s_fl, const CanonSlowDev& slow
    ) {
        constexpr uint32_t ZW = (PS_VAL == 0) ? 1u : 3u;
        constexpr uint32_t ZW4 = (PS_VAL == 0) ? 0x01010101u : 0x03030303u;
        if constexpr (IS_RLE != 0) {
            while (qcnt < 4) {
                if (zrem >= 4) {
                    qbuf |= ((uint64_t)ZW4) << (qcnt * 8);
                    qcnt += 4;
                    zrem -= 4;
                    continue;
                }
                if (zrem > 0) {
                    qbuf |= ((uint64_t)ZW) << (qcnt * 8);
                    qcnt += 1;
                    zrem -= 1;
                    continue;
                }
                if (has_pending_nz) {
                    qbuf |= ((uint64_t)pending_nz) << (qcnt * 8);
                    qcnt += 1;
                    has_pending_nz = false;
                    continue;
                }
                bs.refill();
                uint32_t e = s_fw[bs.peek10()];
                uint32_t len = e & 31u;
                uint32_t pay = e;
                if (__builtin_expect(len != 0u, 1)) {
                    bs.consume((int)len);
                } else {
                    uint32_t p20 = bs.peek20();
                    for (int l = 11; l <= slow.max_len; ++l) {
                        uint32_t cnt = (uint32_t)slow.count_len[l];
                        if (cnt == 0u) continue;
                        uint32_t val = p20 >> (20 - l);
                        if (val >= slow.first_code[l] && (val - slow.first_code[l]) < cnt) {
                            pay = __ldg(&slow.sorted_payload[(uint32_t)slow.first_idx[l] + (val - slow.first_code[l])]);
                            bs.consume(l);
                            break;
                        }
                    }
                }
                int r = (int)((pay >> 8) & 0xFFu);
                if (pay & 0x20u) {
                    zrem = r;
                } else {
                    zrem = r;
                    if (pay & 0x40u) {
                        pending_nz = (uint8_t)(int8_t)(8 * (int)bs.read_s8() + 2 * PS_VAL + 1);
                    } else {
                        pending_nz = (uint8_t)((pay >> 16) & 0xFFu);
                    }
                    has_pending_nz = true;
                }
            }
        } else {
            // Quad G=4
            if (qcnt < 4) {
                bs.refill();
                uint32_t p10 = bs.peek10();
                uint32_t fl = (uint32_t)s_fl[p10];
                uint32_t w4 = 0u;
                if (__builtin_expect((fl & 0x7Fu) != 0u && (fl & 0x80u) == 0u, 1)) {
                    bs.consume((int)fl);
                    w4 = s_fw[p10];
                } else {
                    if (fl != 0u) {
                        bs.consume((int)(fl & 0x7Fu));
                        w4 = s_fw[p10];
                    } else {
                        uint32_t p20 = bs.peek20();
                        for (int l = 11; l <= slow.max_len; ++l) {
                            uint32_t cnt = (uint32_t)slow.count_len[l];
                            if (cnt == 0u) continue;
                            uint32_t val = p20 >> (20 - l);
                            if (val >= slow.first_code[l] && (val - slow.first_code[l]) < cnt) {
                                w4 = __ldg(&slow.sorted_payload[(uint32_t)slow.first_idx[l] + (val - slow.first_code[l])]);
                                bs.consume(l);
                                break;
                            }
                        }
                    }
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if (((w4 >> (k * 8)) & 0xFFu) == 0x80u) {
                            uint32_t wb = (uint32_t)(uint8_t)(int8_t)(8 * (int)bs.read_s8() + 2 * PS_VAL + 1);
                            w4 = (w4 & ~(0xFFu << (k * 8))) | (wb << (k * 8));
                        }
                    }
                }
                qbuf |= ((uint64_t)w4) << (qcnt * 8);
                qcnt += 4;
            }
        }
    }

    __device__ __forceinline__ uint32_t pop1() {
        uint32_t b = (uint32_t)(qbuf & 0xFFu);
        qbuf >>= 8;
        qcnt -= 1;
        return b;
    }
};

// Helper: unpack 4 consecutive b_raw-bit values from lane's raw_lsb into 4 signed int8 w_lo bytes
template<int B_RAW>
__device__ __forceinline__ uint32_t build_raw_lo_i8x4(
    const uint32_t* __restrict__ l_raw, int base4, uint32_t ps4, uint32_t neg4
) {
    constexpr int RAW_BIAS_8 = 8 << (B_RAW - 1);
    constexpr uint32_t RMASK = (1u << B_RAW) - 1u;
    uint32_t bits = read_u32_unaligned_smem(l_raw, (uint32_t)(base4 * B_RAW));
    uint32_t pk_lo = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        int rw = (int)((bits >> (b * B_RAW)) & RMASK);
        int ps = (int)((ps4 >> b) & 1u);
        int wlo = 8 * rw + 2 * ps + 1 - RAW_BIAS_8;
        if ((neg4 >> b) & 1u) wlo = -wlo;
        pk_lo |= ((uint32_t)(uint8_t)(int8_t)wlo) << (b * 8);
    }
    return pk_lo;
}

// ==============================================================================
// 4. M = 1 DECODE GEMV (2 Warps/CTA, Independent 2-Stage cp.async, 0 __syncthreads in K-loop!)
// ==============================================================================
template<int RT_MODE, int BLK_K, int B_RAW, int IS_RLE0, int IS_RLE1, int SPLIT_K>
__global__ void __launch_bounds__(64, 2)
k_pclq_gemv_m1(
    const uint8_t*  __restrict__ rt_buf,
    const uint32_t* __restrict__ tile_off_16b,
    const uint32_t* __restrict__ info_mask_T,
    const uint32_t* __restrict__ dither_T,
    const uint16_t* __restrict__ prefix_popc_T,
    const uint32_t* __restrict__ fast_w0,
    const uint8_t*  __restrict__ fast_l0,
    const uint32_t* __restrict__ fast_w1,
    const uint8_t*  __restrict__ fast_l1,
    CanonSlowDev                 slow0,
    CanonSlowDev                 slow1,
    const int32_t*  __restrict__ x_i8_pack,   // [K / 4]
    const float*    __restrict__ x_blk_sc,    // [n_kblk]
    const float*    __restrict__ sv,          // [N]
    void*           __restrict__ y_out,       // BF16 [N] if SPLIT_K==0 else FP32 [outer_sk, N]
    int N, int n_kblk, int k0, int tile_stride_b, int outer_sk
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int ROWS_PER_LANE = BLK_N / 32;  // 4 or 8
    constexpr int WORDS_PER_ROW = BLK_K / 32;  // 4 or 2
    constexpr int RAW_U32_CNT = 512 * B_RAW;

    extern __shared__ uint8_t smem_dyn[];
    // Static LUTs + tiny reduction buffer inside smem_dyn
    uint32_t* s_fw0 = reinterpret_cast<uint32_t*>(smem_dyn);
    size_t off_b = 4096u;
    uint32_t* s_fw1 = nullptr;
    uint8_t*  s_fl0 = nullptr;
    uint8_t*  s_fl1 = nullptr;
    if constexpr (RT_MODE == 2) {
        s_fw1 = reinterpret_cast<uint32_t*>(smem_dyn + off_b); off_b += 4096u;
        if constexpr (IS_RLE0 == 0) { s_fl0 = smem_dyn + off_b; off_b += 1024u; }
        if constexpr (IS_RLE1 == 0) { s_fl1 = smem_dyn + off_b; off_b += 1024u; }
    }
    float* s_red = reinterpret_cast<float*>(smem_dyn + off_b); off_b += BLK_N * sizeof(float);
    off_b = (off_b + 15u) & ~15u;
    uint8_t* s_pkt_base = smem_dyn + off_b;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Load modal LUT(s) ONCE per CTA
    for (int i = tid; i < 1024; i += 64) {
        s_fw0[i] = fast_w0[i];
        if constexpr (RT_MODE == 2) {
            s_fw1[i] = fast_w1[i];
            if constexpr (IS_RLE0 == 0) s_fl0[i] = fast_l0[i];
            if constexpr (IS_RLE1 == 0) s_fl1[i] = fast_l1[i];
        }
    }
    __syncthreads();

    const int nb = blockIdx.x;
    const int sk_id = (SPLIT_K != 0) ? blockIdx.y : 0;
    const int kb_per_sk = (n_kblk + outer_sk - 1) / outer_sk;
    const int kb_start = sk_id * kb_per_sk;
    const int kb_end = min(kb_start + kb_per_sk, n_kblk);

    uint8_t* s_stage0 = s_pkt_base + (size_t)(warp * 2 + 0) * (size_t)tile_stride_b;
    uint8_t* s_stage1 = s_pkt_base + (size_t)(warp * 2 + 1) * (size_t)tile_stride_b;

    float acc[ROWS_PER_LANE];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_LANE; ++r) acc[r] = 0.0f;

    auto issue_tile_copy = [&] __device__ (int kb_idx, uint8_t* dst) {
        int t_id = nb * n_kblk + kb_idx;
        uint32_t o0 = __ldg(&tile_off_16b[t_id]);
        uint32_t o1 = __ldg(&tile_off_16b[t_id + 1]);
        int n16 = (int)(o1 - o0);
        const uint8_t* g_src = rt_buf + ((size_t)o0 << 4);
        for (int i = lane; i < n16; i += 32) {
            cp_async_16(dst + (i << 4), g_src + (i << 4));
        }
        cp_async_commit();
    };

    int kb_cur = kb_start + warp;
    if (kb_cur < kb_end) issue_tile_copy(kb_cur, s_stage0);

    int stage = 0;
    for (; kb_cur < kb_end; kb_cur += 2) {
        int kb_next = kb_cur + 2;
        uint8_t* cur_buf = (stage == 0) ? s_stage0 : s_stage1;
        uint8_t* nxt_buf = (stage == 0) ? s_stage1 : s_stage0;
        if (kb_next < kb_end) {
            issue_tile_copy(kb_next, nxt_buf);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();

        const float tile_scale = *reinterpret_cast<const float*>(cur_buf);
        const float combined_scale = tile_scale * __ldg(&x_blk_sc[kb_cur]);

        // 5-shuffle prefix sum of uint8_t lane_words[32]
        uint32_t lw = (uint32_t)cur_buf[16 + lane];
        uint32_t we = lw;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, we, off);
            if (lane >= off) we += prev;
        }
        uint32_t ws = we - lw;

        const uint32_t* s_pol = reinterpret_cast<const uint32_t*>(cur_buf + 48);
        const uint32_t* s_raw = s_pol + POLAR_U32_CNT;
        const uint32_t* s_ent = s_raw + RAW_U32_CNT;

        uint32_t ps_w[16], neg_w[16];
        decode_polar_tile_warp(s_pol, info_mask_T, dither_T, prefix_popc_T, k0, lane, ps_w, neg_w);

        const int32_t* x_tile = x_i8_pack + (size_t)kb_cur * (size_t)(BLK_K >> 2);

        if constexpr (RT_MODE == 0) {
            // MODE_A_G2: 2-way ILP (bsA even pairs + bsB odd pairs -> 4 weights -> 7-op SWAR -> __dp4a)
            SmemMsbStream<+1> bsA; bsA.init(s_ent + ws);
            SmemMsbStream<-1> bsB; bsB.init(s_ent + we);
            const uint32_t* l_raw = (B_RAW > 0) ? (s_raw + lane * (16 * B_RAW)) : nullptr;

            #pragma unroll
            for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                int32_t dot_lo = 0;
                int32_t dot_hi = 0;
                #pragma unroll
                for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                    int w_idx = ri * WORDS_PER_ROW + wi;
                    uint32_t pw = ps_w[w_idx];
                    uint32_t nw = neg_w[w_idx];
                    #pragma unroll 1
                    for (int g = 0; g < 8; ++g) {
                        uint32_t pA = dev_decode_g2_pair<+1, B_RAW>(bsA, s_fw0, slow0);
                        uint32_t pB = dev_decode_g2_pair<-1, B_RAW>(bsB, s_fw0, slow0);
                        uint32_t pk = pA | (pB << 16);
                        uint32_t ps4 = (pw >> (g * 4)) & 0xFu;
                        uint32_t neg4 = (nw >> (g * 4)) & 0xFu;
                        int32_t xv = __ldg(&x_tile[wi * 8 + g]);
                        if constexpr (B_RAW == 0) {
                            pk = swar_apply_ps_neg(pk, ps4, neg4);
                            dot_lo = dp4a_s8s8((int32_t)pk, xv, dot_lo);
                        } else {
                            // Exact split hi/lo INT8 DP4A for b_raw > 0 (e.g. 8.00b)!
                            // Note: qh can be 0 so negate byte-wise safely
                            uint32_t pk_hi = 0u;
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                int qh = (int)(int8_t)((pk >> (b * 8)) & 0xFFu);
                                if ((neg4 >> b) & 1u) qh = -qh;
                                pk_hi |= ((uint32_t)(uint8_t)(int8_t)qh) << (b * 8);
                            }
                            uint32_t pk_lo = build_raw_lo_i8x4<B_RAW>(l_raw, w_idx * 32 + g * 4, ps4, neg4);
                            dot_hi = dp4a_s8s8((int32_t)pk_hi, xv, dot_hi);
                            dot_lo = dp4a_s8s8((int32_t)pk_lo, xv, dot_lo);
                        }
                    }
                }
                if constexpr (B_RAW == 0) {
                    acc[ri] = fmaf((float)dot_lo, combined_scale, acc[ri]);
                } else {
                    float d_tot = (float)((dot_hi * (8 << B_RAW)) + dot_lo);
                    acc[ri] = fmaf(d_tot, combined_scale, acc[ri]);
                }
            }
        } else if constexpr (RT_MODE == 1) {
            // MODE_A_G3: Stream A = first half of rows, Stream B = second half (2x activation reuse!)
            constexpr int HALF_ROWS = ROWS_PER_LANE / 2;
            SmemMsbStream<+1> bsA; bsA.init(s_ent + ws);
            SmemMsbStream<-1> bsB; bsB.init(s_ent + we);
            uint64_t qbufA = 0ull, qbufB = 0ull;
            int cntA = 0, cntB = 0;

            #pragma unroll
            for (int ri = 0; ri < HALF_ROWS; ++ri) {
                int32_t dotA = 0, dotB = 0;
                #pragma unroll
                for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                    int wA = ri * WORDS_PER_ROW + wi;
                    int wB = (ri + HALF_ROWS) * WORDS_PER_ROW + wi;
                    uint32_t pwA = ps_w[wA], nwA = neg_w[wA];
                    uint32_t pwB = ps_w[wB], nwB = neg_w[wB];
                    #pragma unroll 1
                    for (int g = 0; g < 8; ++g) {
                        while (cntA < 4) {
                            qbufA |= ((uint64_t)dev_decode_g3_triple<+1>(bsA, s_fw0, slow0)) << (cntA * 8);
                            cntA += 3;
                        }
                        while (cntB < 4) {
                            qbufB |= ((uint64_t)dev_decode_g3_triple<-1>(bsB, s_fw0, slow0)) << (cntB * 8);
                            cntB += 3;
                        }
                        uint32_t pkA = (uint32_t)(qbufA & 0xFFFFFFFFull); qbufA >>= 32; cntA -= 4;
                        uint32_t pkB = (uint32_t)(qbufB & 0xFFFFFFFFull); qbufB >>= 32; cntB -= 4;
                        pkA = swar_apply_ps_neg(pkA, (pwA >> (g * 4)) & 0xFu, (nwA >> (g * 4)) & 0xFu);
                        pkB = swar_apply_ps_neg(pkB, (pwB >> (g * 4)) & 0xFu, (nwB >> (g * 4)) & 0xFu);
                        int32_t xv = __ldg(&x_tile[wi * 8 + g]);
                        dotA = dp4a_s8s8((int32_t)pkA, xv, dotA);
                        dotB = dp4a_s8s8((int32_t)pkB, xv, dotB);
                    }
                }
                acc[ri]             = fmaf((float)dotA, combined_scale, acc[ri]);
                acc[ri + HALF_ROWS] = fmaf((float)dotB, combined_scale, acc[ri + HALF_ROWS]);
            }
        } else {
            // MODE_B_DUALPS: Dual-Stream ps-Split (RLE + RLE/G4)
            ModeBStreamState<+1, IS_RLE0, 0> st0; st0.init(s_ent + ws);
            ModeBStreamState<-1, IS_RLE1, 1> st1; st1.init(s_ent + we);

            #pragma unroll
            for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                int32_t dot = 0;
                #pragma unroll
                for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                    int w_idx = ri * WORDS_PER_ROW + wi;
                    uint32_t pw = ps_w[w_idx];
                    uint32_t nw = neg_w[w_idx];
                    #pragma unroll 1
                    for (int g = 0; g < 8; ++g) {
                        st0.ensure4(s_fw0, s_fl0, slow0);
                        st1.ensure4(s_fw1, s_fl1, slow1);
                        uint32_t ps4 = (pw >> (g * 4)) & 0xFu;
                        uint32_t pk = 0u;
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            uint32_t wb = ((ps4 >> b) & 1u) ? st1.pop1() : st0.pop1();
                            pk |= wb << (b * 8);
                        }
                        pk = swar_apply_neg_odd(pk, (nw >> (g * 4)) & 0xFu);
                        int32_t xv = __ldg(&x_tile[wi * 8 + g]);
                        dot = dp4a_s8s8((int32_t)pk, xv, dot);
                    }
                }
                acc[ri] = fmaf((float)dot, combined_scale, acc[ri]);
            }
        }
        stage ^= 1;
    }

    // Reduce warp 0 + warp 1 via tiny s_red[BLK_N]
    if (warp == 1) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_LANE; ++r) s_red[lane * ROWS_PER_LANE + r] = acc[r];
    }
    __syncthreads();
    if (warp == 0) {
        const int n_base = nb * BLK_N + lane * ROWS_PER_LANE;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_LANE; ++r) {
            int gn = n_base + r;
            if (gn < N) {
                float val = (acc[r] + s_red[lane * ROWS_PER_LANE + r]) * __ldg(&sv[gn]);
                if constexpr (SPLIT_K == 0) {
                    reinterpret_cast<__nv_bfloat16*>(y_out)[gn] = __float2bfloat16_rn(val);
                } else {
                    reinterpret_cast<float*>(y_out)[(size_t)sk_id * (size_t)N + (size_t)gn] = val;
                }
            }
        }
    }
}

// ==============================================================================
// 4B. FUSED MULTI-PROJECTION M=1 DECODE (Q+K+V+AttnGate or Gate+Up in 1 launch!)
// ==============================================================================
struct MultiProjDesc {
    const uint8_t*  rt_buf[4];
    const uint32_t* tile_off_16b[4];
    const uint32_t* fast_w0[4];
    const uint8_t*  fast_l0[4];
    const uint32_t* fast_w1[4];
    const uint8_t*  fast_l1[4];
    CanonSlowDev    slow0[4];
    CanonSlowDev    slow1[4];
    const int32_t*  x_i8[4];
    const float*    x_sc[4];
    const float*    sv[4];
    void*           y_out[4];
    int             N[4];
    int             nb_cum[5]; // cumulative nb offsets [0, nb0, nb0+nb1, ...]
    int             n_proj;
};

template<int RT_MODE, int BLK_K, int B_RAW, int IS_RLE0, int IS_RLE1, int SPLIT_K>
__global__ void __launch_bounds__(64, 2)
k_pclq_multi_m1(
    MultiProjDesc desc,
    const uint32_t* __restrict__ info_mask_T,
    const uint32_t* __restrict__ dither_T,
    const uint16_t* __restrict__ prefix_popc_T,
    int n_kblk, int k0, int tile_stride_b, int outer_sk
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int ROWS_PER_LANE = BLK_N / 32;
    constexpr int WORDS_PER_ROW = BLK_K / 32;
    constexpr int RAW_U32_CNT = 512 * B_RAW;

    int g_nb = blockIdx.x;
    int pid = 0;
    #pragma unroll
    for (int p = 1; p < 4; ++p) {
        if (p < desc.n_proj && g_nb >= desc.nb_cum[p]) pid = p;
    }
    int nb = g_nb - desc.nb_cum[pid];
    int N = desc.N[pid];

    extern __shared__ uint8_t smem_dyn[];
    uint32_t* s_fw0 = reinterpret_cast<uint32_t*>(smem_dyn);
    size_t off_b = 4096u;
    uint32_t* s_fw1 = nullptr;
    uint8_t*  s_fl0 = nullptr;
    uint8_t*  s_fl1 = nullptr;
    if constexpr (RT_MODE == 2) {
        s_fw1 = reinterpret_cast<uint32_t*>(smem_dyn + off_b); off_b += 4096u;
        if constexpr (IS_RLE0 == 0) { s_fl0 = smem_dyn + off_b; off_b += 1024u; }
        if constexpr (IS_RLE1 == 0) { s_fl1 = smem_dyn + off_b; off_b += 1024u; }
    }
    float* s_red = reinterpret_cast<float*>(smem_dyn + off_b); off_b += BLK_N * sizeof(float);
    off_b = (off_b + 15u) & ~15u;
    uint8_t* s_pkt_base = smem_dyn + off_b;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint32_t* fw0_p = desc.fast_w0[pid];
    const uint32_t* fw1_p = desc.fast_w1[pid];
    const uint8_t*  fl0_p = desc.fast_l0[pid];
    const uint8_t*  fl1_p = desc.fast_l1[pid];
    for (int i = tid; i < 1024; i += 64) {
        s_fw0[i] = fw0_p[i];
        if constexpr (RT_MODE == 2) {
            s_fw1[i] = fw1_p[i];
            if constexpr (IS_RLE0 == 0) s_fl0[i] = fl0_p[i];
            if constexpr (IS_RLE1 == 0) s_fl1[i] = fl1_p[i];
        }
    }
    __syncthreads();

    const uint8_t*  rt_buf = desc.rt_buf[pid];
    const uint32_t* tile_off_16b = desc.tile_off_16b[pid];
    const int32_t*  x_i8_pack = desc.x_i8[pid];
    const float*    x_blk_sc = desc.x_sc[pid];
    const float*    sv = desc.sv[pid];
    void*           y_out = desc.y_out[pid];
    const CanonSlowDev& slow0 = desc.slow0[pid];
    const CanonSlowDev& slow1 = desc.slow1[pid];

    const int sk_id = (SPLIT_K != 0) ? blockIdx.y : 0;
    const int kb_per_sk = (n_kblk + outer_sk - 1) / outer_sk;
    const int kb_start = sk_id * kb_per_sk;
    const int kb_end = min(kb_start + kb_per_sk, n_kblk);

    uint8_t* s_stage0 = s_pkt_base + (size_t)(warp * 2 + 0) * (size_t)tile_stride_b;
    uint8_t* s_stage1 = s_pkt_base + (size_t)(warp * 2 + 1) * (size_t)tile_stride_b;

    float acc[ROWS_PER_LANE];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_LANE; ++r) acc[r] = 0.0f;

    auto issue_tile_copy = [&] __device__ (int kb_idx, uint8_t* dst) {
        int t_id = nb * n_kblk + kb_idx;
        uint32_t o0 = __ldg(&tile_off_16b[t_id]);
        uint32_t o1 = __ldg(&tile_off_16b[t_id + 1]);
        int n16 = (int)(o1 - o0);
        const uint8_t* g_src = rt_buf + ((size_t)o0 << 4);
        for (int i = lane; i < n16; i += 32) cp_async_16(dst + (i << 4), g_src + (i << 4));
        cp_async_commit();
    };

    int kb_cur = kb_start + warp;
    if (kb_cur < kb_end) issue_tile_copy(kb_cur, s_stage0);
    int stage = 0;

    for (; kb_cur < kb_end; kb_cur += 2) {
        int kb_next = kb_cur + 2;
        uint8_t* cur_buf = (stage == 0) ? s_stage0 : s_stage1;
        uint8_t* nxt_buf = (stage == 0) ? s_stage1 : s_stage0;
        if (kb_next < kb_end) { issue_tile_copy(kb_next, nxt_buf); cp_async_wait<1>(); }
        else                  { cp_async_wait<0>(); }
        __syncwarp();

        const float combined_scale = (*reinterpret_cast<const float*>(cur_buf)) * __ldg(&x_blk_sc[kb_cur]);
        uint32_t lw = (uint32_t)cur_buf[16 + lane];
        uint32_t we = lw;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, we, off);
            if (lane >= off) we += prev;
        }
        uint32_t ws = we - lw;

        const uint32_t* s_pol = reinterpret_cast<const uint32_t*>(cur_buf + 48);
        const uint32_t* s_raw = s_pol + POLAR_U32_CNT;
        const uint32_t* s_ent = s_raw + RAW_U32_CNT;

        uint32_t ps_w[16], neg_w[16];
        decode_polar_tile_warp(s_pol, info_mask_T, dither_T, prefix_popc_T, k0, lane, ps_w, neg_w);
        const int32_t* x_tile = x_i8_pack + (size_t)kb_cur * (size_t)(BLK_K >> 2);

        if constexpr (RT_MODE == 0) {
            SmemMsbStream<+1> bsA; bsA.init(s_ent + ws);
            SmemMsbStream<-1> bsB; bsB.init(s_ent + we);
            const uint32_t* l_raw = (B_RAW > 0) ? (s_raw + lane * (16 * B_RAW)) : nullptr;
            #pragma unroll
            for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                int32_t dot_lo = 0, dot_hi = 0;
                #pragma unroll
                for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                    int w_idx = ri * WORDS_PER_ROW + wi;
                    uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                    #pragma unroll 1
                    for (int g = 0; g < 8; ++g) {
                        uint32_t pA = dev_decode_g2_pair<+1, B_RAW>(bsA, s_fw0, slow0);
                        uint32_t pB = dev_decode_g2_pair<-1, B_RAW>(bsB, s_fw0, slow0);
                        uint32_t pk = pA | (pB << 16);
                        uint32_t ps4 = (pw >> (g * 4)) & 0xFu, neg4 = (nw >> (g * 4)) & 0xFu;
                        int32_t xv = __ldg(&x_tile[wi * 8 + g]);
                        if constexpr (B_RAW == 0) {
                            dot_lo = dp4a_s8s8((int32_t)swar_apply_ps_neg(pk, ps4, neg4), xv, dot_lo);
                        } else {
                            uint32_t pk_hi = 0u;
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                int qh = (int)(int8_t)((pk >> (b * 8)) & 0xFFu);
                                if ((neg4 >> b) & 1u) qh = -qh;
                                pk_hi |= ((uint32_t)(uint8_t)(int8_t)qh) << (b * 8);
                            }
                            uint32_t pk_lo = build_raw_lo_i8x4<B_RAW>(l_raw, w_idx * 32 + g * 4, ps4, neg4);
                            dot_hi = dp4a_s8s8((int32_t)pk_hi, xv, dot_hi);
                            dot_lo = dp4a_s8s8((int32_t)pk_lo, xv, dot_lo);
                        }
                    }
                }
                if constexpr (B_RAW == 0) acc[ri] = fmaf((float)dot_lo, combined_scale, acc[ri]);
                else acc[ri] = fmaf((float)((dot_hi * (8 << B_RAW)) + dot_lo), combined_scale, acc[ri]);
            }
        } else if constexpr (RT_MODE == 1) {
            constexpr int HALF_ROWS = ROWS_PER_LANE / 2;
            SmemMsbStream<+1> bsA; bsA.init(s_ent + ws);
            SmemMsbStream<-1> bsB; bsB.init(s_ent + we);
            uint64_t qbufA = 0ull, qbufB = 0ull; int cntA = 0, cntB = 0;
            #pragma unroll
            for (int ri = 0; ri < HALF_ROWS; ++ri) {
                int32_t dotA = 0, dotB = 0;
                #pragma unroll
                for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                    int wA = ri * WORDS_PER_ROW + wi, wB = (ri + HALF_ROWS) * WORDS_PER_ROW + wi;
                    uint32_t pwA = ps_w[wA], nwA = neg_w[wA], pwB = ps_w[wB], nwB = neg_w[wB];
                    #pragma unroll 1
                    for (int g = 0; g < 8; ++g) {
                        while (cntA < 4) { qbufA |= ((uint64_t)dev_decode_g3_triple<+1>(bsA, s_fw0, slow0)) << (cntA * 8); cntA += 3; }
                        while (cntB < 4) { qbufB |= ((uint64_t)dev_decode_g3_triple<-1>(bsB, s_fw0, slow0)) << (cntB * 8); cntB += 3; }
                        uint32_t pkA = (uint32_t)(qbufA & 0xFFFFFFFFull); qbufA >>= 32; cntA -= 4;
                        uint32_t pkB = (uint32_t)(qbufB & 0xFFFFFFFFull); qbufB >>= 32; cntB -= 4;
                        pkA = swar_apply_ps_neg(pkA, (pwA >> (g * 4)) & 0xFu, (nwA >> (g * 4)) & 0xFu);
                        pkB = swar_apply_ps_neg(pkB, (pwB >> (g * 4)) & 0xFu, (nwB >> (g * 4)) & 0xFu);
                        int32_t xv = __ldg(&x_tile[wi * 8 + g]);
                        dotA = dp4a_s8s8((int32_t)pkA, xv, dotA);
                        dotB = dp4a_s8s8((int32_t)pkB, xv, dotB);
                    }
                }
                acc[ri]             = fmaf((float)dotA, combined_scale, acc[ri]);
                acc[ri + HALF_ROWS] = fmaf((float)dotB, combined_scale, acc[ri + HALF_ROWS]);
            }
        } else {
            ModeBStreamState<+1, IS_RLE0, 0> st0; st0.init(s_ent + ws);
            ModeBStreamState<-1, IS_RLE1, 1> st1; st1.init(s_ent + we);
            #pragma unroll
            for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                int32_t dot = 0;
                #pragma unroll
                for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                    int w_idx = ri * WORDS_PER_ROW + wi;
                    uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                    #pragma unroll 1
                    for (int g = 0; g < 8; ++g) {
                        st0.ensure4(s_fw0, s_fl0, slow0);
                        st1.ensure4(s_fw1, s_fl1, slow1);
                        uint32_t ps4 = (pw >> (g * 4)) & 0xFu;
                        uint32_t pk = 0u;
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            uint32_t wb = ((ps4 >> b) & 1u) ? st1.pop1() : st0.pop1();
                            pk |= wb << (b * 8);
                        }
                        pk = swar_apply_neg_odd(pk, (nw >> (g * 4)) & 0xFu);
                        dot = dp4a_s8s8((int32_t)pk, __ldg(&x_tile[wi * 8 + g]), dot);
                    }
                }
                acc[ri] = fmaf((float)dot, combined_scale, acc[ri]);
            }
        }
        stage ^= 1;
    }

    if (warp == 1) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_LANE; ++r) s_red[lane * ROWS_PER_LANE + r] = acc[r];
    }
    __syncthreads();
    if (warp == 0) {
        const int n_base = nb * BLK_N + lane * ROWS_PER_LANE;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_LANE; ++r) {
            int gn = n_base + r;
            if (gn < N) {
                float val = (acc[r] + s_red[lane * ROWS_PER_LANE + r]) * __ldg(&sv[gn]);
                if constexpr (SPLIT_K == 0) reinterpret_cast<__nv_bfloat16*>(y_out)[gn] = __float2bfloat16_rn(val);
                else reinterpret_cast<float*>(y_out)[(size_t)sk_id * (size_t)N + (size_t)gn] = val;
            }
        }
    }
}

// Deterministic Split-K FP32 -> BF16 reduction (vectorized float4 -> 4xBF16, zero atomicAdd!)
__global__ void k_pclq_reduce_sk_bf16(
    const float* __restrict__ partial,
    __nv_bfloat16* __restrict__ y_out,
    int split_k, int total_elems
) {
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    int tot4 = total_elems >> 2;
    if (idx4 >= tot4) return;
    const float4* p4 = reinterpret_cast<const float4*>(partial);
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < split_k; ++k) {
        float4 v = p4[(size_t)k * (size_t)tot4 + (size_t)idx4];
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    __nv_bfloat162 b0 = __floats2bfloat162_rn(s.x, s.y);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(s.z, s.w);
    uint2 u;
    memcpy(&u.x, &b0, 4);
    memcpy(&u.y, &b1, 4);
    reinterpret_cast<uint2*>(y_out)[idx4] = u;
}

// ==============================================================================
// 5. M = 2..16 BATCHED 5TH-GEN TENSOR CORE mma.m16n8k32.s8 (1 Warp/CTA, 2-Stage cp.async)
// ==============================================================================
template<int RT_MODE, int BLK_K, int IS_RLE0, int IS_RLE1, int SPLIT_K>
__global__ void __launch_bounds__(32, 2)
k_pclq_mma_m16(
    const uint8_t*  __restrict__ rt_buf,
    const uint32_t* __restrict__ tile_off_16b,
    const uint32_t* __restrict__ info_mask_T,
    const uint32_t* __restrict__ dither_T,
    const uint16_t* __restrict__ prefix_popc_T,
    const uint32_t* __restrict__ fast_w0,
    const uint8_t*  __restrict__ fast_l0,
    const uint32_t* __restrict__ fast_w1,
    const uint8_t*  __restrict__ fast_l1,
    CanonSlowDev                 slow0,
    CanonSlowDev                 slow1,
    const int32_t*  __restrict__ x_i8_pack,   // [M, K / 4]
    const float*    __restrict__ x_blk_sc,    // [M, n_kblk]
    const float*    __restrict__ sv,          // [N]
    void*           __restrict__ y_out,       // BF16 [M, N] or FP32 [outer_sk, M, N]
    int M, int N, int n_kblk, int k0, int tile_stride_b, int outer_sk
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int ROWS_PER_LANE = BLK_N / 32;  // 4 or 8
    constexpr int WORDS_PER_ROW = BLK_K / 32;  // 4 or 2
    constexpr int K_PACK_BLK = BLK_K / 4;      // 32 or 16

    extern __shared__ uint8_t smem_dyn[];
    uint32_t* s_fw0 = reinterpret_cast<uint32_t*>(smem_dyn);
    size_t off_b = 4096u;
    uint32_t* s_fw1 = nullptr;
    uint8_t*  s_fl0 = nullptr;
    uint8_t*  s_fl1 = nullptr;
    if constexpr (RT_MODE == 2) {
        s_fw1 = reinterpret_cast<uint32_t*>(smem_dyn + off_b); off_b += 4096u;
        if constexpr (IS_RLE0 == 0) { s_fl0 = smem_dyn + off_b; off_b += 1024u; }
        if constexpr (IS_RLE1 == 0) { s_fl1 = smem_dyn + off_b; off_b += 1024u; }
    }
    int32_t* s_w = reinterpret_cast<int32_t*>(smem_dyn + off_b); off_b += 32 * 9 * sizeof(int32_t); // 1152 B
    int32_t* s_x = reinterpret_cast<int32_t*>(smem_dyn + off_b); off_b += 16 * K_PACK_BLK * sizeof(int32_t);
    float*   s_facc = reinterpret_cast<float*>(smem_dyn + off_b); off_b += 16 * BLK_N * sizeof(float);
    off_b = (off_b + 15u) & ~15u;
    uint8_t* s_stage0 = smem_dyn + off_b;
    uint8_t* s_stage1 = s_stage0 + tile_stride_b;

    const int lane = threadIdx.x;
    const int g_id = lane >> 2; // 0..7
    const int t_id = lane & 3;  // 0..3

    for (int i = lane; i < 1024; i += 32) {
        s_fw0[i] = fast_w0[i];
        if constexpr (RT_MODE == 2) {
            s_fw1[i] = fast_w1[i];
            if constexpr (IS_RLE0 == 0) s_fl0[i] = fast_l0[i];
            if constexpr (IS_RLE1 == 0) s_fl1[i] = fast_l1[i];
        }
    }
    for (int i = lane; i < 16 * BLK_N; i += 32) s_facc[i] = 0.0f;
    __syncwarp();

    const int nb = blockIdx.x;
    const int sk_id = (SPLIT_K != 0) ? blockIdx.y : 0;
    const int kb_per_sk = (n_kblk + outer_sk - 1) / outer_sk;
    const int kb_start = sk_id * kb_per_sk;
    const int kb_end = min(kb_start + kb_per_sk, n_kblk);
    const int K_pack = n_kblk * K_PACK_BLK;

    auto issue_tile_copy = [&] __device__ (int kb_idx, uint8_t* dst) {
        int tid_g = nb * n_kblk + kb_idx;
        uint32_t o0 = __ldg(&tile_off_16b[tid_g]);
        uint32_t o1 = __ldg(&tile_off_16b[tid_g + 1]);
        int n16 = (int)(o1 - o0);
        const uint8_t* g_src = rt_buf + ((size_t)o0 << 4);
        for (int i = lane; i < n16; i += 32) cp_async_16(dst + (i << 4), g_src + (i << 4));
        cp_async_commit();
    };

    if (kb_start < kb_end) issue_tile_copy(kb_start, s_stage0);
    int stage = 0;

    for (int kb_cur = kb_start; kb_cur < kb_end; ++kb_cur) {
        uint8_t* cur_buf = (stage == 0) ? s_stage0 : s_stage1;
        uint8_t* nxt_buf = (stage == 0) ? s_stage1 : s_stage0;
        if (kb_cur + 1 < kb_end) { issue_tile_copy(kb_cur + 1, nxt_buf); cp_async_wait<1>(); }
        else                     { cp_async_wait<0>(); }

        // Load s_x[16][K_PACK_BLK] for this kb_cur
        for (int idx = lane; idx < 16 * K_PACK_BLK; idx += 32) {
            int mb = idx / K_PACK_BLK;
            int j = idx - mb * K_PACK_BLK;
            s_x[idx] = (mb < M) ? __ldg(&x_i8_pack[(size_t)mb * (size_t)K_pack + (size_t)kb_cur * K_PACK_BLK + j]) : 0;
        }
        __syncwarp();

        const float tile_scale = *reinterpret_cast<const float*>(cur_buf);
        const float sc_m0 = (g_id < M)     ? (tile_scale * __ldg(&x_blk_sc[(size_t)g_id * n_kblk + kb_cur])) : 0.0f;
        const float sc_m1 = (g_id + 8 < M) ? (tile_scale * __ldg(&x_blk_sc[(size_t)(g_id + 8) * n_kblk + kb_cur])) : 0.0f;

        uint32_t lw = (uint32_t)cur_buf[16 + lane];
        uint32_t we = lw;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, we, off);
            if (lane >= off) we += prev;
        }
        uint32_t ws = we - lw;

        const uint32_t* s_pol = reinterpret_cast<const uint32_t*>(cur_buf + 48);
        const uint32_t* s_ent = s_pol + POLAR_U32_CNT;

        uint32_t ps_w[16], neg_w[16];
        decode_polar_tile_warp(s_pol, info_mask_T, dither_T, prefix_popc_T, k0, lane, ps_w, neg_w);

        auto run_mma_for_row = [&] __device__ (int ri, int32_t iacc[4][4]) {
            // Flush iacc[4][4] into s_facc[16][BLK_N]
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int l0 = nt * 8 + t_id * 2 + 0;
                int l1 = nt * 8 + t_id * 2 + 1;
                int r0 = l0 * ROWS_PER_LANE + ri;
                int r1 = l1 * ROWS_PER_LANE + ri;
                s_facc[g_id * BLK_N + r0]       = fmaf((float)iacc[nt][0], sc_m0, s_facc[g_id * BLK_N + r0]);
                s_facc[g_id * BLK_N + r1]       = fmaf((float)iacc[nt][1], sc_m0, s_facc[g_id * BLK_N + r1]);
                s_facc[(g_id + 8) * BLK_N + r0] = fmaf((float)iacc[nt][2], sc_m1, s_facc[(g_id + 8) * BLK_N + r0]);
                s_facc[(g_id + 8) * BLK_N + r1] = fmaf((float)iacc[nt][3], sc_m1, s_facc[(g_id + 8) * BLK_N + r1]);
            }
        };

        auto mma_k32_step = [&] __device__ (int wi, int32_t iacc[4][4]) {
            __syncwarp();
            int x_off = wi * 8;
            uint32_t a[4];
            a[0] = (uint32_t)s_x[g_id * K_PACK_BLK + x_off + t_id];
            a[1] = (uint32_t)s_x[(g_id + 8) * K_PACK_BLK + x_off + t_id];
            a[2] = (uint32_t)s_x[g_id * K_PACK_BLK + x_off + t_id + 4];
            a[3] = (uint32_t)s_x[(g_id + 8) * K_PACK_BLK + x_off + t_id + 4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b[2];
                b[0] = (uint32_t)s_w[(nt * 8 + g_id) * 9 + t_id];
                b[1] = (uint32_t)s_w[(nt * 8 + g_id) * 9 + t_id + 4];
                mma_m16n8k32_s8(iacc[nt], a, b, iacc[nt]);
            }
            __syncwarp();
        };

        if constexpr (RT_MODE == 0) {
            SmemMsbStream<+1> bsA; bsA.init(s_ent + ws);
            SmemMsbStream<-1> bsB; bsB.init(s_ent + we);
            #pragma unroll
            for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                int32_t iacc[4][4] = {{0}};
                #pragma unroll
                for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                    int w_idx = ri * WORDS_PER_ROW + wi;
                    uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                    #pragma unroll 1
                    for (int g = 0; g < 8; ++g) {
                        uint32_t pA = dev_decode_g2_pair<+1, 0>(bsA, s_fw0, slow0);
                        uint32_t pB = dev_decode_g2_pair<-1, 0>(bsB, s_fw0, slow0);
                        uint32_t pk = swar_apply_ps_neg(pA | (pB << 16), (pw >> (g * 4)) & 0xFu, (nw >> (g * 4)) & 0xFu);
                        s_w[lane * 9 + g] = (int32_t)pk;
                    }
                    mma_k32_step(wi, iacc);
                }
                run_mma_for_row(ri, iacc);
            }
        } else if constexpr (RT_MODE == 1) {
            constexpr int HALF_ROWS = ROWS_PER_LANE / 2;
            SmemMsbStream<+1> bsA; bsA.init(s_ent + ws);
            SmemMsbStream<-1> bsB; bsB.init(s_ent + we);
            uint64_t qbufA = 0ull, qbufB = 0ull; int cntA = 0, cntB = 0;
            #pragma unroll
            for (int ri = 0; ri < HALF_ROWS; ++ri) {
                int32_t iaccA[4][4] = {{0}};
                int32_t iaccB[4][4] = {{0}};
                #pragma unroll
                for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                    int wA = ri * WORDS_PER_ROW + wi, wB = (ri + HALF_ROWS) * WORDS_PER_ROW + wi;
                    uint32_t pwA = ps_w[wA], nwA = neg_w[wA], pwB = ps_w[wB], nwB = neg_w[wB];
                    uint32_t bufB[8];
                    #pragma unroll 1
                    for (int g = 0; g < 8; ++g) {
                        while (cntA < 4) { qbufA |= ((uint64_t)dev_decode_g3_triple<+1>(bsA, s_fw0, slow0)) << (cntA * 8); cntA += 3; }
                        while (cntB < 4) { qbufB |= ((uint64_t)dev_decode_g3_triple<-1>(bsB, s_fw0, slow0)) << (cntB * 8); cntB += 3; }
                        uint32_t pkA = (uint32_t)(qbufA & 0xFFFFFFFFull); qbufA >>= 32; cntA -= 4;
                        uint32_t pkB = (uint32_t)(qbufB & 0xFFFFFFFFull); qbufB >>= 32; cntB -= 4;
                        s_w[lane * 9 + g] = (int32_t)swar_apply_ps_neg(pkA, (pwA >> (g * 4)) & 0xFu, (nwA >> (g * 4)) & 0xFu);
                        bufB[g] = swar_apply_ps_neg(pkB, (pwB >> (g * 4)) & 0xFu, (nwB >> (g * 4)) & 0xFu);
                    }
                    mma_k32_step(wi, iaccA);
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) s_w[lane * 9 + g] = (int32_t)bufB[g];
                    mma_k32_step(wi, iaccB);
                }
                run_mma_for_row(ri, iaccA);
                run_mma_for_row(ri + HALF_ROWS, iaccB);
            }
        } else {
            ModeBStreamState<+1, IS_RLE0, 0> st0; st0.init(s_ent + ws);
            ModeBStreamState<-1, IS_RLE1, 1> st1; st1.init(s_ent + we);
            #pragma unroll
            for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                int32_t iacc[4][4] = {{0}};
                #pragma unroll
                for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                    int w_idx = ri * WORDS_PER_ROW + wi;
                    uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                    #pragma unroll 1
                    for (int g = 0; g < 8; ++g) {
                        st0.ensure4(s_fw0, s_fl0, slow0);
                        st1.ensure4(s_fw1, s_fl1, slow1);
                        uint32_t ps4 = (pw >> (g * 4)) & 0xFu;
                        uint32_t pk = 0u;
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            uint32_t wb = ((ps4 >> b) & 1u) ? st1.pop1() : st0.pop1();
                            pk |= wb << (b * 8);
                        }
                        s_w[lane * 9 + g] = (int32_t)swar_apply_neg_odd(pk, (nw >> (g * 4)) & 0xFu);
                    }
                    mma_k32_step(wi, iacc);
                }
                run_mma_for_row(ri, iacc);
            }
        }
        stage ^= 1;
    }

    __syncwarp();
    // Write s_facc[0..M-1][0..BLK_N-1] * sv[gn] -> y_out
    for (int idx = lane; idx < M * BLK_N; idx += 32) {
        int m = idx / BLK_N;
        int r = idx - m * BLK_N;
        int gn = nb * BLK_N + r;
        if (gn < N) {
            float val = s_facc[m * BLK_N + r] * __ldg(&sv[gn]);
            if constexpr (SPLIT_K == 0) {
                reinterpret_cast<__nv_bfloat16*>(y_out)[(size_t)m * (size_t)N + (size_t)gn] = __float2bfloat16_rn(val);
            } else {
                reinterpret_cast<float*>(y_out)[((size_t)sk_id * (size_t)M + (size_t)m) * (size_t)N + (size_t)gn] = val;
            }
        }
    }
}

// ==============================================================================
// 6. PREFILL PASS 1: ULTRA-FAST PCLQ-RT -> INT8 [N, K] (or BF16 for b_raw > 0) UNPACK
// ==============================================================================
template<int RT_MODE, int BLK_K, int B_RAW, int IS_RLE0, int IS_RLE1>
__global__ void __launch_bounds__(32, 4)
k_pclq_unpack_nk(
    const uint8_t*  __restrict__ rt_buf,
    const uint32_t* __restrict__ tile_off_16b,
    const uint32_t* __restrict__ info_mask_T,
    const uint32_t* __restrict__ dither_T,
    const uint16_t* __restrict__ prefix_popc_T,
    const uint32_t* __restrict__ fast_w0,
    const uint8_t*  __restrict__ fast_l0,
    const uint32_t* __restrict__ fast_w1,
    const uint8_t*  __restrict__ fast_l1,
    CanonSlowDev                 slow0,
    CanonSlowDev                 slow1,
    void*           __restrict__ w_out,        // int8_t [N, K] if B_RAW==0 else bf16 [N, K]
    float*          __restrict__ tile_scales,  // [n_nblk, n_kblk]
    int N, int n_kblk, int n_nblk, int k0
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int ROWS_PER_LANE = BLK_N / 32;
    constexpr int WORDS_PER_ROW = BLK_K / 32;
    constexpr int RAW_U32_CNT = 512 * B_RAW;

    extern __shared__ uint8_t smem_dyn[];
    uint32_t* s_fw0 = reinterpret_cast<uint32_t*>(smem_dyn);
    size_t off_b = 4096u;
    uint32_t* s_fw1 = nullptr;
    uint8_t*  s_fl0 = nullptr;
    uint8_t*  s_fl1 = nullptr;
    if constexpr (RT_MODE == 2) {
        s_fw1 = reinterpret_cast<uint32_t*>(smem_dyn + off_b); off_b += 4096u;
        if constexpr (IS_RLE0 == 0) { s_fl0 = smem_dyn + off_b; off_b += 1024u; }
        if constexpr (IS_RLE1 == 0) { s_fl1 = smem_dyn + off_b; off_b += 1024u; }
    }
    off_b = (off_b + 15u) & ~15u;
    uint8_t* s_pkt = smem_dyn + off_b;

    const int lane = threadIdx.x;
    for (int i = lane; i < 1024; i += 32) {
        s_fw0[i] = fast_w0[i];
        if constexpr (RT_MODE == 2) {
            s_fw1[i] = fast_w1[i];
            if constexpr (IS_RLE0 == 0) s_fl0[i] = fast_l0[i];
            if constexpr (IS_RLE1 == 0) s_fl1[i] = fast_l1[i];
        }
    }

    const int t_id = blockIdx.x;
    const int n_tiles = n_nblk * n_kblk;
    if (t_id >= n_tiles) return;
    const int nb = t_id / n_kblk;
    const int kb = t_id - nb * n_kblk;
    const int K = n_kblk * BLK_K;

    uint32_t o0 = __ldg(&tile_off_16b[t_id]);
    uint32_t o1 = __ldg(&tile_off_16b[t_id + 1]);
    int n16 = (int)(o1 - o0);
    const uint8_t* g_src = rt_buf + ((size_t)o0 << 4);
    for (int i = lane; i < n16; i += 32) cp_async_16(s_pkt + (i << 4), g_src + (i << 4));
    cp_async_commit();
    cp_async_wait<0>();
    __syncwarp();

    float ts = *reinterpret_cast<const float*>(s_pkt);
    if (lane == 0 && tile_scales != nullptr) tile_scales[t_id] = ts;

    uint32_t lw = (uint32_t)s_pkt[16 + lane];
    uint32_t we = lw;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, we, off);
        if (lane >= off) we += prev;
    }
    uint32_t ws = we - lw;

    const uint32_t* s_pol = reinterpret_cast<const uint32_t*>(s_pkt + 48);
    const uint32_t* s_raw = s_pol + POLAR_U32_CNT;
    const uint32_t* s_ent = s_raw + RAW_U32_CNT;

    uint32_t ps_w[16], neg_w[16];
    decode_polar_tile_warp(s_pol, info_mask_T, dither_T, prefix_popc_T, k0, lane, ps_w, neg_w);

    auto store_4 = [&] __device__ (int ri, int wi, int g, uint32_t pk_i8) {
        int gn = nb * BLK_N + lane * ROWS_PER_LANE + ri;
        int gk4 = (kb * BLK_K + wi * 32 + g * 4) >> 2;
        if (gn < N) {
            reinterpret_cast<uint32_t*>(w_out)[(size_t)gn * (size_t)(K >> 2) + (size_t)gk4] = pk_i8;
        }
    };

    if constexpr (RT_MODE == 0) {
        SmemMsbStream<+1> bsA; bsA.init(s_ent + ws);
        SmemMsbStream<-1> bsB; bsB.init(s_ent + we);
        const uint32_t* l_raw = (B_RAW > 0) ? (s_raw + lane * (16 * B_RAW)) : nullptr;
        #pragma unroll
        for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
            int gn = nb * BLK_N + lane * ROWS_PER_LANE + ri;
            #pragma unroll
            for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                int w_idx = ri * WORDS_PER_ROW + wi;
                uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                #pragma unroll 1
                for (int g = 0; g < 8; ++g) {
                    uint32_t pA = dev_decode_g2_pair<+1, B_RAW>(bsA, s_fw0, slow0);
                    uint32_t pB = dev_decode_g2_pair<-1, B_RAW>(bsB, s_fw0, slow0);
                    uint32_t pk = pA | (pB << 16);
                    uint32_t ps4 = (pw >> (g * 4)) & 0xFu, neg4 = (nw >> (g * 4)) & 0xFu;
                    if constexpr (B_RAW == 0) {
                        store_4(ri, wi, g, swar_apply_ps_neg(pk, ps4, neg4));
                    } else if (gn < N) {
                        uint32_t pk_lo = build_raw_lo_i8x4<B_RAW>(l_raw, w_idx * 32 + g * 4, ps4, neg4);
                        int gk = kb * BLK_K + wi * 32 + g * 4;
                        __nv_bfloat16* dst_bf = reinterpret_cast<__nv_bfloat16*>(w_out) + (size_t)gn * (size_t)K + gk;
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            int qh = (int)(int8_t)((pk >> (b * 8)) & 0xFFu);
                            if ((neg4 >> b) & 1u) qh = -qh;
                            int wlo = (int)(int8_t)((pk_lo >> (b * 8)) & 0xFFu);
                            dst_bf[b] = __float2bfloat16_rn((float)(qh * (8 << B_RAW) + wlo) * ts);
                        }
                    }
                }
            }
        }
    } else if constexpr (RT_MODE == 1) {
        constexpr int HALF_ROWS = ROWS_PER_LANE / 2;
        SmemMsbStream<+1> bsA; bsA.init(s_ent + ws);
        SmemMsbStream<-1> bsB; bsB.init(s_ent + we);
        uint64_t qbufA = 0ull, qbufB = 0ull; int cntA = 0, cntB = 0;
        #pragma unroll
        for (int ri = 0; ri < HALF_ROWS; ++ri) {
            #pragma unroll
            for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                int wA = ri * WORDS_PER_ROW + wi, wB = (ri + HALF_ROWS) * WORDS_PER_ROW + wi;
                uint32_t pwA = ps_w[wA], nwA = neg_w[wA], pwB = ps_w[wB], nwB = neg_w[wB];
                #pragma unroll 1
                for (int g = 0; g < 8; ++g) {
                    while (cntA < 4) { qbufA |= ((uint64_t)dev_decode_g3_triple<+1>(bsA, s_fw0, slow0)) << (cntA * 8); cntA += 3; }
                    while (cntB < 4) { qbufB |= ((uint64_t)dev_decode_g3_triple<-1>(bsB, s_fw0, slow0)) << (cntB * 8); cntB += 3; }
                    uint32_t pkA = (uint32_t)(qbufA & 0xFFFFFFFFull); qbufA >>= 32; cntA -= 4;
                    uint32_t pkB = (uint32_t)(qbufB & 0xFFFFFFFFull); qbufB >>= 32; cntB -= 4;
                    store_4(ri,             wi, g, swar_apply_ps_neg(pkA, (pwA >> (g * 4)) & 0xFu, (nwA >> (g * 4)) & 0xFu));
                    store_4(ri + HALF_ROWS, wi, g, swar_apply_ps_neg(pkB, (pwB >> (g * 4)) & 0xFu, (nwB >> (g * 4)) & 0xFu));
                }
            }
        }
    } else {
        ModeBStreamState<+1, IS_RLE0, 0> st0; st0.init(s_ent + ws);
        ModeBStreamState<-1, IS_RLE1, 1> st1; st1.init(s_ent + we);
        #pragma unroll
        for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
            #pragma unroll
            for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                int w_idx = ri * WORDS_PER_ROW + wi;
                uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                #pragma unroll 1
                for (int g = 0; g < 8; ++g) {
                    st0.ensure4(s_fw0, s_fl0, slow0);
                    st1.ensure4(s_fw1, s_fl1, slow1);
                    uint32_t ps4 = (pw >> (g * 4)) & 0xFu;
                    uint32_t pk = 0u;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        uint32_t wb = ((ps4 >> b) & 1u) ? st1.pop1() : st0.pop1();
                        pk |= wb << (b * 8);
                    }
                    store_4(ri, wi, g, swar_apply_neg_odd(pk, (nw >> (g * 4)) & 0xFu));
                }
            }
        }
    }
}

// ==============================================================================
// 7. PREFILL PASS 2: TILE-SCALED 5TH-GEN TENSOR CORE mma.m16n8k32.s8 IGEMM
//    BM=64, BN=64, 4 Warps/CTA (2x2 warp grid, 32x32/warp), exact per-(nb, kb) tile_scale!
// ==============================================================================
template<int BLK_K>
__global__ void __launch_bounds__(128, 3)
k_pclq_igemm_tilescaled_bf16(
    const int32_t* __restrict__ A_i8_pack,   // [M, K / 4]
    const int32_t* __restrict__ B_i8_pack,   // [N, K / 4]
    const float*   __restrict__ x_blk_sc,    // [M, n_kblk]
    const float*   __restrict__ tile_scales, // [n_nblk, n_kblk]
    const float*   __restrict__ sv,          // [N]
    __nv_bfloat16* __restrict__ C_bf16,      // [M, N]
    int M, int N, int K
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int K_STEPS = BLK_K / 32; // 4 or 2

    __shared__ int32_t s_a[64][9];
    __shared__ int32_t s_b[64][9];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1; // 0..1 (each covers 32 M rows)
    const int wn = warp & 1;  // 0..1 (each covers 32 N cols)
    const int g_id = lane >> 2;
    const int t_id = lane & 3;

    const int m_base = blockIdx.y * 64;
    const int n_base = blockIdx.x * 64;
    const int nb = n_base / BLK_N; // exact because 64 divides 128 and 256!
    const int n_kblk = K / BLK_K;
    const int K4 = K >> 2;

    float facc[2][4][4];
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm)
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn)
            facc[tm][tn][0] = facc[tm][tn][1] = facc[tm][tn][2] = facc[tm][tn][3] = 0.0f;

    for (int kb = 0; kb < n_kblk; ++kb) {
        int32_t iacc[2][4][4];
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm)
            #pragma unroll
            for (int tn = 0; tn < 4; ++tn)
                iacc[tm][tn][0] = iacc[tm][tn][1] = iacc[tm][tn][2] = iacc[tm][tn][3] = 0;

        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            const int k4_off = (kb * BLK_K + ks * 32) >> 2;
            // 128 threads load 64x8 int32s = 512 int32s (4 int32s/thread)
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int idx = it * 128 + tid;
                int r = idx >> 3;
                int c = idx & 7;
                int gm = m_base + r;
                int gn = n_base + r;
                s_a[r][c] = (gm < M) ? __ldg(&A_i8_pack[(size_t)gm * K4 + k4_off + c]) : 0;
                s_b[r][c] = (gn < N) ? __ldg(&B_i8_pack[(size_t)gn * K4 + k4_off + c]) : 0;
            }
            __syncthreads();

            uint32_t a_frag[2][4];
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                int r0 = wm * 32 + tm * 16 + g_id;
                a_frag[tm][0] = (uint32_t)s_a[r0    ][t_id];
                a_frag[tm][1] = (uint32_t)s_a[r0 + 8][t_id];
                a_frag[tm][2] = (uint32_t)s_a[r0    ][t_id + 4];
                a_frag[tm][3] = (uint32_t)s_a[r0 + 8][t_id + 4];
            }
            #pragma unroll
            for (int tn = 0; tn < 4; ++tn) {
                int c0 = wn * 32 + tn * 8 + g_id;
                uint32_t b_frag[2];
                b_frag[0] = (uint32_t)s_b[c0][t_id];
                b_frag[1] = (uint32_t)s_b[c0][t_id + 4];
                #pragma unroll
                for (int tm = 0; tm < 2; ++tm) {
                    mma_m16n8k32_s8(iacc[tm][tn], a_frag[tm], b_frag, iacc[tm][tn]);
                }
            }
            __syncthreads();
        }

        const float ts = __ldg(&tile_scales[(size_t)nb * n_kblk + kb]);
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            int gm0 = m_base + wm * 32 + tm * 16 + g_id;
            int gm1 = gm0 + 8;
            float sc0 = (gm0 < M) ? (ts * __ldg(&x_blk_sc[(size_t)gm0 * n_kblk + kb])) : 0.0f;
            float sc1 = (gm1 < M) ? (ts * __ldg(&x_blk_sc[(size_t)gm1 * n_kblk + kb])) : 0.0f;
            #pragma unroll
            for (int tn = 0; tn < 4; ++tn) {
                facc[tm][tn][0] = fmaf((float)iacc[tm][tn][0], sc0, facc[tm][tn][0]);
                facc[tm][tn][1] = fmaf((float)iacc[tm][tn][1], sc0, facc[tm][tn][1]);
                facc[tm][tn][2] = fmaf((float)iacc[tm][tn][2], sc1, facc[tm][tn][2]);
                facc[tm][tn][3] = fmaf((float)iacc[tm][tn][3], sc1, facc[tm][tn][3]);
            }
        }
    }

    // Epilogue: multiply by sv[gn] and write BF16
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        int gm0 = m_base + wm * 32 + tm * 16 + g_id;
        int gm1 = gm0 + 8;
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
            int gn0 = n_base + wn * 32 + tn * 8 + t_id * 2 + 0;
            int gn1 = gn0 + 1;
            if (gn0 < N) {
                float s0 = __ldg(&sv[gn0]);
                if (gm0 < M) C_bf16[(size_t)gm0 * N + gn0] = __float2bfloat16_rn(facc[tm][tn][0] * s0);
                if (gm1 < M) C_bf16[(size_t)gm1 * N + gn0] = __float2bfloat16_rn(facc[tm][tn][2] * s0);
            }
            if (gn1 < N) {
                float s1 = __ldg(&sv[gn1]);
                if (gm0 < M) C_bf16[(size_t)gm0 * N + gn1] = __float2bfloat16_rn(facc[tm][tn][1] * s1);
                if (gm1 < M) C_bf16[(size_t)gm1 * N + gn1] = __float2bfloat16_rn(facc[tm][tn][3] * s1);
            }
        }
    }
}

// ==============================================================================
// 8. FAST INT8 LM-HEAD (dp4a + fused output_multiplier & softcap) & OUTLIER FIXUP
// ==============================================================================
__global__ void k_pclq_quant_row_i8(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ xq,
    float* __restrict__ xsc,
    int M, int K
) {
    __shared__ float s_am[32];
    int row = blockIdx.x;
    if (row >= M) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nw = blockDim.x >> 5;
    size_t off = (size_t)row * K;

    float am = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        am = fmaxf(am, fabsf(__bfloat162float(__ldg(&x[off + i]))));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
    if (lane == 0) s_am[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < nw) ? s_am[lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
        if (lane == 0) { m = fmaxf(m, 1e-8f); s_am[0] = m; xsc[row] = m / 127.0f; }
    }
    __syncthreads();
    float inv_sc = 127.0f / s_am[0];
    int k4 = K >> 2;
    int32_t* dst4 = reinterpret_cast<int32_t*>(xq + off);
    for (int i4 = threadIdx.x; i4 < k4; i4 += blockDim.x) {
        int b = i4 << 2;
        dst4[i4] = (int32_t)pack_i8x4(
            max(-127, min(127, __float2int_rn(__bfloat162float(__ldg(&x[off + b + 0])) * inv_sc))),
            max(-127, min(127, __float2int_rn(__bfloat162float(__ldg(&x[off + b + 1])) * inv_sc))),
            max(-127, min(127, __float2int_rn(__bfloat162float(__ldg(&x[off + b + 2])) * inv_sc))),
            max(-127, min(127, __float2int_rn(__bfloat162float(__ldg(&x[off + b + 3])) * inv_sc)))
        );
    }
}

template<int BM>
__global__ void __launch_bounds__(256, 4)
k_pclq_int8_lmhead_softcap(
    const int32_t* __restrict__ W_i8_pack,  // [V, K / 4]
    const float*   __restrict__ W_sc,       // [V]
    const int32_t* __restrict__ X_i8_pack,  // [M, K / 4]
    const float*   __restrict__ X_sc,       // [M]
    float*         __restrict__ logits_f32, // [M, V]
    float out_mult, float softcap,
    int M, int V, int K4
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int m0 = blockIdx.y * BM;
    if (warp_global >= V || m0 >= M) return;
    int m_rem = min(BM, M - m0);

    const int32_t* wrow = W_i8_pack + (size_t)warp_global * K4;
    int32_t acc[BM];
    #pragma unroll
    for (int b = 0; b < BM; ++b) acc[b] = 0;

    for (int k4 = lane; k4 < K4; k4 += 32) {
        int32_t wv = __ldg(&wrow[k4]);
        #pragma unroll
        for (int b = 0; b < BM; ++b) {
            if (b < m_rem) {
                acc[b] = dp4a_s8s8(wv, __ldg(&X_i8_pack[(size_t)(m0 + b) * K4 + k4]), acc[b]);
            }
        }
    }
    float wsc = __ldg(&W_sc[warp_global]) * out_mult;
    #pragma unroll
    for (int b = 0; b < BM; ++b) {
        if (b >= m_rem) break;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc[b] += __shfl_xor_sync(0xFFFFFFFFu, acc[b], o);
        if (lane == 0) {
            float v = (float)acc[b] * wsc * __ldg(&X_sc[m0 + b]);
            if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
            logits_f32[(size_t)(m0 + b) * V + warp_global] = v;
        }
    }
}

__global__ void k_pclq_outlier_fixup(
    const int32_t* __restrict__ ol_n,
    const int32_t* __restrict__ ol_k,
    const float*   __restrict__ ol_dv,
    const int8_t*  __restrict__ x_i8,
    const float*   __restrict__ x_blk_sc,
    const float*   __restrict__ sv,
    __nv_bfloat16* __restrict__ y_bf16,
    int n_ol, int M, int N, int K, int blk_k
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ol) return;
    int gn = ol_n[i], gk = ol_k[i];
    float dv = ol_dv[i] * sv[gn];
    int kb = gk / blk_k;
    int n_kblk = K / blk_k;
    for (int m = 0; m < M; ++m) {
        float xv = (float)x_i8[(size_t)m * K + gk] * x_blk_sc[(size_t)m * n_kblk + kb];
        float cur = __bfloat162float(y_bf16[(size_t)m * N + gn]);
        y_bf16[(size_t)m * N + gn] = __float2bfloat16_rn(cur + dv * xv);
    }
}

// ==============================================================================
// 9. C DLL LAUNCH EXPORTS
// ==============================================================================
static inline size_t calc_m1_smem(int rt_mode, int is_rle0, int is_rle1, int blk_k, int tile_stride_b) {
    int blk_n = 16384 / blk_k;
    size_t off = 4096u;
    if (rt_mode == 2) {
        off += 4096u;
        if (!is_rle0) off += 1024u;
        if (!is_rle1) off += 1024u;
    }
    off += (size_t)blk_n * sizeof(float);
    off = (off + 15u) & ~15u;
    return off + 4u * (size_t)tile_stride_b; // 2 warps x 2 stages
}

static inline size_t calc_m16_smem(int rt_mode, int is_rle0, int is_rle1, int blk_k, int tile_stride_b) {
    int blk_n = 16384 / blk_k;
    size_t off = 4096u;
    if (rt_mode == 2) {
        off += 4096u;
        if (!is_rle0) off += 1024u;
        if (!is_rle1) off += 1024u;
    }
    off += 32u * 9u * sizeof(int32_t);
    off += 16u * (size_t)(blk_k / 4) * sizeof(int32_t);
    off += 16u * (size_t)blk_n * sizeof(float);
    off = (off + 15u) & ~15u;
    return off + 2u * (size_t)tile_stride_b; // 1 warp x 2 stages
}

static inline size_t calc_unpack_smem(int rt_mode, int is_rle0, int is_rle1, int tile_stride_b) {
    size_t off = 4096u;
    if (rt_mode == 2) {
        off += 4096u;
        if (!is_rle0) off += 1024u;
        if (!is_rle1) off += 1024u;
    }
    off = (off + 15u) & ~15u;
    return off + (size_t)tile_stride_b;
}

template<typename Fn>
static inline void ensure_smem(Fn kernel, size_t smem_b) {
    if (smem_b > 48000u) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_b);
    }
}

DLLEXPORT void launch_pclq_prep_i8_blk_bf16(
    const void* x, const float* su, const float* s2,
    int8_t* xq_out, float* blk_scales, int M, int K, int blk_k, void* stream
) {
    int n_blk128 = K >> 7;
    int nw = (n_blk128 < 32) ? n_blk128 : 32;
    size_t sm = (size_t)K * sizeof(float);
    FastDiv fd = make_fast_div((uint32_t)n_blk128);
    if (blk_k == 128) {
        ensure_smem(k_pclq_prep_i8_blk<0, 128>, sm);
        k_pclq_prep_i8_blk<0, 128><<<M, nw * 32, sm, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)x, nullptr, su, s2, xq_out, blk_scales, M, K, fd);
    } else {
        ensure_smem(k_pclq_prep_i8_blk<0, 64>, sm);
        k_pclq_prep_i8_blk<0, 64><<<M, nw * 32, sm, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)x, nullptr, su, s2, xq_out, blk_scales, M, K, fd);
    }
}

DLLEXPORT void launch_pclq_silu_mul_prep_i8_blk_bf16(
    const void* gate, const void* up, const float* su, const float* s2,
    int8_t* xq_out, float* blk_scales, int M, int K, int blk_k, void* stream
) {
    int n_blk128 = K >> 7;
    int nw = (n_blk128 < 32) ? n_blk128 : 32;
    size_t sm = (size_t)K * sizeof(float);
    FastDiv fd = make_fast_div((uint32_t)n_blk128);
    if (blk_k == 128) {
        ensure_smem(k_pclq_prep_i8_blk<1, 128>, sm);
        k_pclq_prep_i8_blk<1, 128><<<M, nw * 32, sm, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)gate, (const __nv_bfloat16*)up, su, s2, xq_out, blk_scales, M, K, fd);
    } else {
        ensure_smem(k_pclq_prep_i8_blk<1, 64>, sm);
        k_pclq_prep_i8_blk<1, 64><<<M, nw * 32, sm, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)gate, (const __nv_bfloat16*)up, su, s2, xq_out, blk_scales, M, K, fd);
    }
}

DLLEXPORT void launch_pclq_sigmoid_mul_prep_i8_blk_bf16(
    const void* attn_out, const void* attn_gate, const float* su, const float* s2,
    int8_t* xq_out, float* blk_scales, int M, int K, int blk_k, void* stream
) {
    int n_blk128 = K >> 7;
    int nw = (n_blk128 < 32) ? n_blk128 : 32;
    size_t sm = (size_t)K * sizeof(float);
    FastDiv fd = make_fast_div((uint32_t)n_blk128);
    if (blk_k == 128) {
        ensure_smem(k_pclq_prep_i8_blk<2, 128>, sm);
        k_pclq_prep_i8_blk<2, 128><<<M, nw * 32, sm, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)attn_out, (const __nv_bfloat16*)attn_gate, su, s2, xq_out, blk_scales, M, K, fd);
    } else {
        ensure_smem(k_pclq_prep_i8_blk<2, 64>, sm);
        k_pclq_prep_i8_blk<2, 64><<<M, nw * 32, sm, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)attn_out, (const __nv_bfloat16*)attn_gate, su, s2, xq_out, blk_scales, M, K, fd);
    }
}

DLLEXPORT void launch_pclq_prep_multi_i8_blk_bf16(
    const void* x, const void* norm_w, float rms_eps,
    const float* su0, const float* su1, const float* su2, const float* su3,
    const float* s20, const float* s21, const float* s22, const float* s23,
    int8_t* xq_multi, float* sc_multi, int n_proj, int M, int K, int blk_k, void* stream
) {
    int n_blk128 = K >> 7;
    int nw = (n_blk128 < 32) ? n_blk128 : 32;
    size_t sm = (size_t)K * sizeof(float);
    FastDiv fd = make_fast_div((uint32_t)n_blk128);
    dim3 grid(M, n_proj, 1);
    if (norm_w == nullptr) {
        if (blk_k == 128) {
            ensure_smem(k_pclq_prep_multi_i8_blk<0, 128>, sm);
            k_pclq_prep_multi_i8_blk<0, 128><<<grid, nw * 32, sm, (cudaStream_t)stream>>>(
                (const __nv_bfloat16*)x, nullptr, rms_eps, su0, su1, su2, su3, s20, s21, s22, s23,
                xq_multi, sc_multi, n_proj, M, K, fd);
        } else {
            ensure_smem(k_pclq_prep_multi_i8_blk<0, 64>, sm);
            k_pclq_prep_multi_i8_blk<0, 64><<<grid, nw * 32, sm, (cudaStream_t)stream>>>(
                (const __nv_bfloat16*)x, nullptr, rms_eps, su0, su1, su2, su3, s20, s21, s22, s23,
                xq_multi, sc_multi, n_proj, M, K, fd);
        }
    } else {
        if (blk_k == 128) {
            ensure_smem(k_pclq_prep_multi_i8_blk<1, 128>, sm);
            k_pclq_prep_multi_i8_blk<1, 128><<<grid, nw * 32, sm, (cudaStream_t)stream>>>(
                (const __nv_bfloat16*)x, (const __nv_bfloat16*)norm_w, rms_eps, su0, su1, su2, su3, s20, s21, s22, s23,
                xq_multi, sc_multi, n_proj, M, K, fd);
        } else {
            ensure_smem(k_pclq_prep_multi_i8_blk<1, 64>, sm);
            k_pclq_prep_multi_i8_blk<1, 64><<<grid, nw * 32, sm, (cudaStream_t)stream>>>(
                (const __nv_bfloat16*)x, (const __nv_bfloat16*)norm_w, rms_eps, su0, su1, su2, su3, s20, s21, s22, s23,
                xq_multi, sc_multi, n_proj, M, K, fd);
        }
    }
}

#define DISPATCH_M1(MODE, BLKK, BRAW, R0, R1) do { \
    if (outer_sk <= 1) { \
        ensure_smem(k_pclq_gemv_m1<MODE, BLKK, BRAW, R0, R1, 0>, smem_b); \
        k_pclq_gemv_m1<MODE, BLKK, BRAW, R0, R1, 0><<<dim3(n_nblk, 1, 1), 64, smem_b, st>>>( \
            rt_buf, tile_off_16b, info_mask_T, dither_T, prefix_popc_T, \
            fast_w0, fast_l0, fast_w1, fast_l1, s0, s1, x_i8_pack, x_blk_sc, sv, y_out, N, n_kblk, k0, tile_stride_b, 1); \
    } else { \
        ensure_smem(k_pclq_gemv_m1<MODE, BLKK, BRAW, R0, R1, 1>, smem_b); \
        k_pclq_gemv_m1<MODE, BLKK, BRAW, R0, R1, 1><<<dim3(n_nblk, outer_sk, 1), 64, smem_b, st>>>( \
            rt_buf, tile_off_16b, info_mask_T, dither_T, prefix_popc_T, \
            fast_w0, fast_l0, fast_w1, fast_l1, s0, s1, x_i8_pack, x_blk_sc, sv, sk_buf, N, n_kblk, k0, tile_stride_b, outer_sk); \
        int tot4 = N >> 2; \
        k_pclq_reduce_sk_bf16<<<(tot4 + 255) / 256, 256, 0, st>>>(sk_buf, (__nv_bfloat16*)y_out, outer_sk, N); \
    } \
} while (0)

DLLEXPORT void launch_pclq_gemv_m1(
    const uint8_t* rt_buf, const uint32_t* tile_off_16b,
    const uint32_t* info_mask_T, const uint32_t* dither_T, const uint16_t* prefix_popc_T,
    const uint32_t* fast_w0, const uint8_t* fast_l0, const uint32_t* fast_w1, const uint8_t* fast_l1,
    const uint32_t* fc0, const uint16_t* fi0, const uint16_t* cl0, int ml0, const uint32_t* sp0,
    const uint32_t* fc1, const uint16_t* fi1, const uint16_t* cl1, int ml1, const uint32_t* sp1,
    const int32_t* x_i8_pack, const float* x_blk_sc, const float* sv,
    void* y_out, float* sk_buf,
    int rt_mode, int blk_k, int b_raw, int is_rle0, int is_rle1,
    int N, int n_kblk, int k0, int max_tile_bytes, int outer_sk, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    CanonSlowDev s0 = make_canon_slow(fc0, fi0, cl0, ml0, sp0);
    CanonSlowDev s1 = make_canon_slow(fc1, fi1, cl1, ml1, sp1);
    int blk_n = 16384 / blk_k;
    int n_nblk = (N + blk_n - 1) / blk_n;
    int tile_stride_b = ((max_tile_bytes + 15) & ~15) + 16;
    size_t smem_b = calc_m1_smem(rt_mode, is_rle0, is_rle1, blk_k, tile_stride_b);

    if (rt_mode == 0 && b_raw == 0) {
        if (blk_k == 128) DISPATCH_M1(0, 128, 0, 0, 0);
        else              DISPATCH_M1(0,  64, 0, 0, 0);
    } else if (rt_mode == 0 && b_raw == 3) {
        if (blk_k == 128) DISPATCH_M1(0, 128, 3, 0, 0);
        else              DISPATCH_M1(0,  64, 3, 0, 0);
    } else if (rt_mode == 1) {
        if (blk_k == 128) DISPATCH_M1(1, 128, 0, 0, 0);
        else              DISPATCH_M1(1,  64, 0, 0, 0);
    } else if (rt_mode == 2 && is_rle0 && is_rle1) {
        if (blk_k == 128) DISPATCH_M1(2, 128, 0, 1, 1);
        else              DISPATCH_M1(2,  64, 0, 1, 1);
    } else {
        if (blk_k == 128) DISPATCH_M1(2, 128, 0, 1, 0);
        else              DISPATCH_M1(2,  64, 0, 1, 0);
    }
}

#define DISPATCH_MULTI_M1(MODE, BLKK, BRAW, R0, R1) do { \
    if (outer_sk <= 1) { \
        ensure_smem(k_pclq_multi_m1<MODE, BLKK, BRAW, R0, R1, 0>, smem_b); \
        k_pclq_multi_m1<MODE, BLKK, BRAW, R0, R1, 0><<<dim3(tot_nb, 1, 1), 64, smem_b, st>>>( \
            desc, info_mask_T, dither_T, prefix_popc_T, n_kblk, k0, tile_stride_b, 1); \
    } else { \
        ensure_smem(k_pclq_multi_m1<MODE, BLKK, BRAW, R0, R1, 1>, smem_b); \
        k_pclq_multi_m1<MODE, BLKK, BRAW, R0, R1, 1><<<dim3(tot_nb, outer_sk, 1), 64, smem_b, st>>>( \
            desc, info_mask_T, dither_T, prefix_popc_T, n_kblk, k0, tile_stride_b, outer_sk); \
        for (int p = 0; p < n_proj; ++p) { \
            int tot4 = desc.N[p] >> 2; \
            k_pclq_reduce_sk_bf16<<<(tot4 + 255) / 256, 256, 0, st>>>( \
                (const float*)desc.y_out[p], (__nv_bfloat16*)final_y[p], outer_sk, desc.N[p]); \
        } \
    } \
} while (0)

DLLEXPORT void launch_pclq_multi_m1(
    int n_proj,
    const uint8_t* const* rt_bufs, const uint32_t* const* tile_offs,
    const uint32_t* const* fw0s, const uint8_t* const* fl0s,
    const uint32_t* const* fw1s, const uint8_t* const* fl1s,
    const uint32_t* const* fc0s, const uint16_t* const* fi0s, const uint16_t* const* cl0s, const int* ml0s, const uint32_t* const* sp0s,
    const uint32_t* const* fc1s, const uint16_t* const* fi1s, const uint16_t* const* cl1s, const int* ml1s, const uint32_t* const* sp1s,
    const int32_t* const* x_i8s, const float* const* x_scs, const float* const* svs,
    void* const* y_outs, float* sk_buf, const int* Ns,
    const uint32_t* info_mask_T, const uint32_t* dither_T, const uint16_t* prefix_popc_T,
    int rt_mode, int blk_k, int b_raw, int is_rle0, int is_rle1,
    int n_kblk, int k0, int max_tile_bytes, int outer_sk, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    MultiProjDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.n_proj = n_proj;
    int blk_n = 16384 / blk_k;
    int tot_nb = 0;
    void* final_y[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t sk_off = 0u;
    for (int p = 0; p < n_proj; ++p) {
        desc.rt_buf[p] = rt_bufs[p];
        desc.tile_off_16b[p] = tile_offs[p];
        desc.fast_w0[p] = fw0s[p]; desc.fast_l0[p] = fl0s[p];
        desc.fast_w1[p] = fw1s[p]; desc.fast_l1[p] = fl1s[p];
        desc.slow0[p] = make_canon_slow(fc0s[p], fi0s[p], cl0s[p], ml0s[p], sp0s[p]);
        desc.slow1[p] = make_canon_slow(fc1s[p], fi1s[p], cl1s[p], ml1s[p], sp1s[p]);
        desc.x_i8[p] = x_i8s[p]; desc.x_sc[p] = x_scs[p]; desc.sv[p] = svs[p];
        desc.N[p] = Ns[p];
        desc.nb_cum[p] = tot_nb;
        tot_nb += (Ns[p] + blk_n - 1) / blk_n;
        final_y[p] = y_outs[p];
        if (outer_sk > 1) {
            desc.y_out[p] = (void*)(sk_buf + sk_off);
            sk_off += (size_t)outer_sk * (size_t)Ns[p];
        } else {
            desc.y_out[p] = y_outs[p];
        }
    }
    desc.nb_cum[n_proj] = tot_nb;

    int tile_stride_b = ((max_tile_bytes + 15) & ~15) + 16;
    size_t smem_b = calc_m1_smem(rt_mode, is_rle0, is_rle1, blk_k, tile_stride_b);

    if (rt_mode == 0 && b_raw == 0) {
        if (blk_k == 128) DISPATCH_MULTI_M1(0, 128, 0, 0, 0);
        else              DISPATCH_MULTI_M1(0,  64, 0, 0, 0);
    } else if (rt_mode == 0 && b_raw == 3) {
        if (blk_k == 128) DISPATCH_MULTI_M1(0, 128, 3, 0, 0);
        else              DISPATCH_MULTI_M1(0,  64, 3, 0, 0);
    } else if (rt_mode == 1) {
        if (blk_k == 128) DISPATCH_MULTI_M1(1, 128, 0, 0, 0);
        else              DISPATCH_MULTI_M1(1,  64, 0, 0, 0);
    } else if (rt_mode == 2 && is_rle0 && is_rle1) {
        if (blk_k == 128) DISPATCH_MULTI_M1(2, 128, 0, 1, 1);
        else              DISPATCH_MULTI_M1(2,  64, 0, 1, 1);
    } else {
        if (blk_k == 128) DISPATCH_MULTI_M1(2, 128, 0, 1, 0);
        else              DISPATCH_MULTI_M1(2,  64, 0, 1, 0);
    }
}

#define DISPATCH_M16(MODE, BLKK, R0, R1) do { \
    if (outer_sk <= 1) { \
        ensure_smem(k_pclq_mma_m16<MODE, BLKK, R0, R1, 0>, smem_b); \
        k_pclq_mma_m16<MODE, BLKK, R0, R1, 0><<<dim3(n_nblk, 1, 1), 32, smem_b, st>>>( \
            rt_buf, tile_off_16b, info_mask_T, dither_T, prefix_popc_T, \
            fast_w0, fast_l0, fast_w1, fast_l1, s0, s1, x_i8_pack, x_blk_sc, sv, y_out, M, N, n_kblk, k0, tile_stride_b, 1); \
    } else { \
        ensure_smem(k_pclq_mma_m16<MODE, BLKK, R0, R1, 1>, smem_b); \
        k_pclq_mma_m16<MODE, BLKK, R0, R1, 1><<<dim3(n_nblk, outer_sk, 1), 32, smem_b, st>>>( \
            rt_buf, tile_off_16b, info_mask_T, dither_T, prefix_popc_T, \
            fast_w0, fast_l0, fast_w1, fast_l1, s0, s1, x_i8_pack, x_blk_sc, sv, sk_buf, M, N, n_kblk, k0, tile_stride_b, outer_sk); \
        int tot4 = (M * N) >> 2; \
        k_pclq_reduce_sk_bf16<<<(tot4 + 255) / 256, 256, 0, st>>>(sk_buf, (__nv_bfloat16*)y_out, outer_sk, M * N); \
    } \
} while (0)

DLLEXPORT void launch_pclq_mma_m16(
    const uint8_t* rt_buf, const uint32_t* tile_off_16b,
    const uint32_t* info_mask_T, const uint32_t* dither_T, const uint16_t* prefix_popc_T,
    const uint32_t* fast_w0, const uint8_t* fast_l0, const uint32_t* fast_w1, const uint8_t* fast_l1,
    const uint32_t* fc0, const uint16_t* fi0, const uint16_t* cl0, int ml0, const uint32_t* sp0,
    const uint32_t* fc1, const uint16_t* fi1, const uint16_t* cl1, int ml1, const uint32_t* sp1,
    const int32_t* x_i8_pack, const float* x_blk_sc, const float* sv,
    void* y_out, float* sk_buf,
    int rt_mode, int blk_k, int is_rle0, int is_rle1,
    int M, int N, int n_kblk, int k0, int max_tile_bytes, int outer_sk, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    CanonSlowDev s0 = make_canon_slow(fc0, fi0, cl0, ml0, sp0);
    CanonSlowDev s1 = make_canon_slow(fc1, fi1, cl1, ml1, sp1);
    int blk_n = 16384 / blk_k;
    int n_nblk = (N + blk_n - 1) / blk_n;
    int tile_stride_b = ((max_tile_bytes + 15) & ~15) + 16;
    size_t smem_b = calc_m16_smem(rt_mode, is_rle0, is_rle1, blk_k, tile_stride_b);

    if (rt_mode == 0) {
        if (blk_k == 128) DISPATCH_M16(0, 128, 0, 0);
        else              DISPATCH_M16(0,  64, 0, 0);
    } else if (rt_mode == 1) {
        if (blk_k == 128) DISPATCH_M16(1, 128, 0, 0);
        else              DISPATCH_M16(1,  64, 0, 0);
    } else if (is_rle0 && is_rle1) {
        if (blk_k == 128) DISPATCH_M16(2, 128, 1, 1);
        else              DISPATCH_M16(2,  64, 1, 1);
    } else {
        if (blk_k == 128) DISPATCH_M16(2, 128, 1, 0);
        else              DISPATCH_M16(2,  64, 1, 0);
    }
}

#define DISPATCH_UNPACK(MODE, BLKK, BRAW, R0, R1) do { \
    ensure_smem(k_pclq_unpack_nk<MODE, BLKK, BRAW, R0, R1>, smem_b); \
    k_pclq_unpack_nk<MODE, BLKK, BRAW, R0, R1><<<n_nblk * n_kblk, 32, smem_b, st>>>( \
        rt_buf, tile_off_16b, info_mask_T, dither_T, prefix_popc_T, \
        fast_w0, fast_l0, fast_w1, fast_l1, s0, s1, w_out, tile_scales, N, n_kblk, n_nblk, k0); \
} while (0)

DLLEXPORT void launch_pclq_unpack_nk(
    const uint8_t* rt_buf, const uint32_t* tile_off_16b,
    const uint32_t* info_mask_T, const uint32_t* dither_T, const uint16_t* prefix_popc_T,
    const uint32_t* fast_w0, const uint8_t* fast_l0, const uint32_t* fast_w1, const uint8_t* fast_l1,
    const uint32_t* fc0, const uint16_t* fi0, const uint16_t* cl0, int ml0, const uint32_t* sp0,
    const uint32_t* fc1, const uint16_t* fi1, const uint16_t* cl1, int ml1, const uint32_t* sp1,
    void* w_out, float* tile_scales,
    int rt_mode, int blk_k, int b_raw, int is_rle0, int is_rle1,
    int N, int n_kblk, int k0, int max_tile_bytes, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    CanonSlowDev s0 = make_canon_slow(fc0, fi0, cl0, ml0, sp0);
    CanonSlowDev s1 = make_canon_slow(fc1, fi1, cl1, ml1, sp1);
    int blk_n = 16384 / blk_k;
    int n_nblk = (N + blk_n - 1) / blk_n;
    int tile_stride_b = ((max_tile_bytes + 15) & ~15) + 16;
    size_t smem_b = calc_unpack_smem(rt_mode, is_rle0, is_rle1, tile_stride_b);

    if (rt_mode == 0 && b_raw == 0) {
        if (blk_k == 128) DISPATCH_UNPACK(0, 128, 0, 0, 0);
        else              DISPATCH_UNPACK(0,  64, 0, 0, 0);
    } else if (rt_mode == 0 && b_raw == 3) {
        if (blk_k == 128) DISPATCH_UNPACK(0, 128, 3, 0, 0);
        else              DISPATCH_UNPACK(0,  64, 3, 0, 0);
    } else if (rt_mode == 1) {
        if (blk_k == 128) DISPATCH_UNPACK(1, 128, 0, 0, 0);
        else              DISPATCH_UNPACK(1,  64, 0, 0, 0);
    } else if (rt_mode == 2 && is_rle0 && is_rle1) {
        if (blk_k == 128) DISPATCH_UNPACK(2, 128, 0, 1, 1);
        else              DISPATCH_UNPACK(2,  64, 0, 1, 1);
    } else {
        if (blk_k == 128) DISPATCH_UNPACK(2, 128, 0, 1, 0);
        else              DISPATCH_UNPACK(2,  64, 0, 1, 0);
    }
}

DLLEXPORT void launch_pclq_igemm_tilescaled_bf16(
    const int32_t* A_i8_pack, const int32_t* B_i8_pack,
    const float* x_blk_sc, const float* tile_scales, const float* sv,
    void* C_bf16, int M, int N, int K, int blk_k, void* stream
) {
    dim3 grid((N + 63) / 64, (M + 63) / 64, 1);
    if (blk_k == 128) {
        k_pclq_igemm_tilescaled_bf16<128><<<grid, 128, 0, (cudaStream_t)stream>>>(
            A_i8_pack, B_i8_pack, x_blk_sc, tile_scales, sv, (__nv_bfloat16*)C_bf16, M, N, K);
    } else {
        k_pclq_igemm_tilescaled_bf16<64><<<grid, 128, 0, (cudaStream_t)stream>>>(
            A_i8_pack, B_i8_pack, x_blk_sc, tile_scales, sv, (__nv_bfloat16*)C_bf16, M, N, K);
    }
}

DLLEXPORT void launch_pclq_int8_lmhead_softcap(
    const void* x_bf16, int8_t* tmp_xq, float* tmp_xsc,
    const int32_t* W_i8_pack, const float* W_sc,
    float* logits_f32, float out_mult, float softcap,
    int M, int V, int K, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    k_pclq_quant_row_i8<<<M, 256, 0, st>>>((const __nv_bfloat16*)x_bf16, tmp_xq, tmp_xsc, M, K);
    int bx = (V + 7) / 8;
    int K4 = K >> 2;
    if (M == 1) {
        k_pclq_int8_lmhead_softcap<1><<<dim3(bx, 1, 1), 256, 0, st>>>(
            W_i8_pack, W_sc, (const int32_t*)tmp_xq, tmp_xsc, logits_f32, out_mult, softcap, M, V, K4);
    } else if (M <= 4) {
        k_pclq_int8_lmhead_softcap<4><<<dim3(bx, 1, 1), 256, 0, st>>>(
            W_i8_pack, W_sc, (const int32_t*)tmp_xq, tmp_xsc, logits_f32, out_mult, softcap, M, V, K4);
    } else {
        k_pclq_int8_lmhead_softcap<8><<<dim3(bx, (M + 7) / 8, 1), 256, 0, st>>>(
            W_i8_pack, W_sc, (const int32_t*)tmp_xq, tmp_xsc, logits_f32, out_mult, softcap, M, V, K4);
    }
}

DLLEXPORT void launch_pclq_outlier_fixup(
    const int32_t* ol_n, const int32_t* ol_k, const float* ol_dv,
    const int8_t* x_i8, const float* x_blk_sc, const float* sv,
    void* y_bf16, int n_ol, int M, int N, int K, int blk_k, void* stream
) {
    if (n_ol <= 0) return;
    k_pclq_outlier_fixup<<<(n_ol + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        ol_n, ol_k, ol_dv, x_i8, x_blk_sc, sv, (__nv_bfloat16*)y_bf16, n_ol, M, N, K, blk_k);
}

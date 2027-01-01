// ==============================================================================
// krt_kernels.cu — Kumiko Runtime (krt) v2 Cross-GPU Speed-of-Light CUDA Suite
// ==============================================================================
// Portable across NVIDIA sm_80, sm_86, sm_89, sm_90a, sm_100a, sm_120.
// Pure PCLQ (N = 16,384, G_4 x G_4096, 0-ANS / 0-Mul). Zero float atomicAdd.
//
// v2 Upgrades over v1:
//   - Cross-GPU HAL (`KrtDeviceProfile`) + Persisting L2 + `cp.async.cg` + `L2::evict_first`
//   - SMEM-Adaptive Q_L Prep (FP32 SMEM -> FP16 SMEM -> L2-Tiled fallback for arbitrary K)
//   - Fused 4-in-1 PostNorm + Residual + PreNorm + Multi-Q_L (eliminates 4 PyTorch ops/half-layer)
//   - R1: Persistent Stream-K M=1 Single & Multi-Proj (1-warp/CTA, 0 wave quant, single-kernel
//         deterministic barrier reduction, 4 LUT backends incl. Reg-L0 + SMEM/TMU Dual-Port +
//         Multi-Symbol 2-pair 10-bit LUT)
//   - R2: Persistent Stream-K M=2..16 TC MMA (Speculative Tree & Small-Batch)
//   - R3: Fused On-the-Fly M=17..64 TC MMA (Zero Global DRAM Unpack Round-Trip!)
//   - R4: 128x128 3-Stage cp.async.cg + Zero-Bank-Conflict + L2 Z-Swizzle Tile-Scaled TC IGEMM
//   - Option 1 Full O(T) Paged KV (BF16/FP8/INT8/Q4) + GQA Split-KV Flash Decode + Sparse Pruner
//   - Q4_0 Group-64 & INT8 TC LM-Head + GPU Argmax
//   - Pure C++ Layer Engine (`krt_engine_*`) + 100% backward-compatible v1 `launch_pclq_*` API
// ==============================================================================

#include "krt_arch_hal.cuh"
#include "krt_rt_kv_pruner.cuh"
#include "krt_paged_kv_attn.cuh"
#include "krt_spatial_index.cuh"
#include "krt_moe.cuh"

// ==============================================================================
// 1. SMEM-ADAPTIVE Q_L INPUT PREP & FUSED 4-IN-1 NORM/RESIDUAL/Q_L KERNELS
// ==============================================================================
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

// SMEM_PREC: 0 = FP32 SMEM (4*K B), 1 = FP16 SMEM (2*K B, up to K=49152!), 2 = global scratch fallback
template<int ACT_MODE, int BLK_K, int SMEM_PREC>
__global__ void k_krt_prep_i8_blk(
    const __nv_bfloat16* __restrict__ x0,
    const __nv_bfloat16* __restrict__ x1,
    const float* __restrict__ su,
    const float* __restrict__ s2,
    int8_t* __restrict__ xq_out,
    float* __restrict__ blk_scales,
    float* __restrict__ g_tmp, // only used when SMEM_PREC == 2, [M, K]
    int M, int K, FastDiv fd_nblk
) {
    extern __shared__ uint8_t s_raw[];
    float*  s_f32 = reinterpret_cast<float*>(s_raw);
    __half* s_f16 = reinterpret_cast<__half*>(s_raw);

    const int row = blockIdx.x;
    if (row >= M) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_blk128 = K >> 7;
    const int n_kblk = (BLK_K == 128) ? n_blk128 : (n_blk128 << 1);
    const size_t x_off = (size_t)row * (size_t)K;
    float* g_row = (SMEM_PREC == 2) ? (g_tmp + x_off) : nullptr;

    krt_pdl_wait_primary();

    for (int blk = warp; blk < n_blk128; blk += n_warps) {
        int base = blk << 7;
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = base + (i << 5) + lane;
            float xv = __bfloat162float(__ldg(&x0[x_off + idx]));
            if constexpr (ACT_MODE == 1) {
                float uv = __bfloat162float(__ldg(&x1[x_off + idx]));
                xv = (xv / (1.0f + __expf(-xv))) * uv;
            } else if constexpr (ACT_MODE == 2) {
                float gv = __bfloat162float(__ldg(&x1[x_off + idx]));
                xv = xv / (1.0f + __expf(-gv));
            }
            v[i] = xv * __ldg(&su[idx]);
        }
        h128_warp_reg(v, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = base + (i << 5) + lane;
            if constexpr (SMEM_PREC == 0)      s_f32[idx] = v[i];
            else if constexpr (SMEM_PREC == 1) s_f16[idx] = __float2half_rn(v[i]);
            else                               g_row[idx] = v[i];
        }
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
            int pidx = stride_perm_fast(idx, fd_nblk);
            float sv_p;
            if constexpr (SMEM_PREC == 0)      sv_p = s_f32[pidx];
            else if constexpr (SMEM_PREC == 1) sv_p = __half2float(s_f16[pidx]);
            else                               sv_p = g_row[pidx];
            v[i] = sv_p * __ldg(&s2[idx]);
        }
        h128_warp_reg(v, lane);
        quantize_h128_blk_and_store<BLK_K>(v, lane, blk, dst_row, dst_sc);
    }
    krt_pdl_trigger_secondary();
}

// Fused Multi-Proj (optional RMSNorm with configurable weight_offset: 0.0=standard, 1.0=centered)
template<int USE_RMSNORM, int BLK_K, int SMEM_PREC>
__global__ void k_krt_prep_multi_i8_blk(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_w,
    float rms_eps, float norm_w_offset,
    const float* su0, const float* su1, const float* su2, const float* su3,
    const float* s20, const float* s21, const float* s22, const float* s23,
    int8_t* __restrict__ xq_multi,
    float*  __restrict__ sc_multi,
    float*  __restrict__ g_tmp,
    int n_proj, int M, int K, FastDiv fd_nblk
) {
    extern __shared__ uint8_t s_raw[];
    float*  s_f32 = reinterpret_cast<float*>(s_raw);
    __half* s_f16 = reinterpret_cast<__half*>(s_raw);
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
    float* g_row = (SMEM_PREC == 2) ? (g_tmp + ((size_t)pid * M + row) * K) : nullptr;

    krt_pdl_wait_primary();

    float inv_rms = 1.0f;
    if constexpr (USE_RMSNORM != 0) {
        float sq = 0.0f;
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            float xv = __bfloat162float(__ldg(&x[x_off + i]));
            sq = fmaf(xv, xv, sq);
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
                float nw = (norm_w != nullptr) ? (norm_w_offset + __bfloat162float(__ldg(&norm_w[idx]))) : 1.0f;
                xv = __bfloat162float(__float2bfloat16_rn(xv * inv_rms * nw));
            }
            v[i] = xv * __ldg(&su[idx]);
        }
        h128_warp_reg(v, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = base + (i << 5) + lane;
            if constexpr (SMEM_PREC == 0)      s_f32[idx] = v[i];
            else if constexpr (SMEM_PREC == 1) s_f16[idx] = __float2half_rn(v[i]);
            else                               g_row[idx] = v[i];
        }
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
            int pidx = stride_perm_fast(idx, fd_nblk);
            float sv_p;
            if constexpr (SMEM_PREC == 0)      sv_p = s_f32[pidx];
            else if constexpr (SMEM_PREC == 1) sv_p = __half2float(s_f16[pidx]);
            else                               sv_p = g_row[pidx];
            v[i] = sv_p * __ldg(&s2[idx]);
        }
        h128_warp_reg(v, lane);
        quantize_h128_blk_and_store<BLK_K>(v, lane, blk, dst_row, dst_sc);
    }
    krt_pdl_trigger_secondary();
}

// ==============================================================================
// Fused 2-Stage Helper for Pure C++ Layer Engine (Fixes G1: zero PyTorch ops!)
// Stage A: res[m] += post_norm(proj_out[m])   (in-place update of res in L2!)
// Stage B: (optional) final_norm(res[m]) -> out_bf16[m]  (for embed_norm / final_norm)
// Note: Stage A runs in 1 CTA/row (< 2 us, 100% L2-resident) so res is updated ONCE
// before multi-proj CTAs (blockIdx.y = 0..n_proj-1) read res concurrently!
// ==============================================================================
__global__ void k_krt_postnorm_res_add(
    __nv_bfloat16*       __restrict__ res,       // [M, K] in-place residual stream
    const __nv_bfloat16* __restrict__ proj_out,  // [M, K] o_proj or down_proj output
    const __nv_bfloat16* __restrict__ post_w,    // [K] post_norm weight (nullptr -> no post_norm)
    float post_eps, float post_w_offset, int M, int K
) {
    __shared__ float s_sum[32];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const size_t off = (size_t)row * (size_t)K;

    krt_pdl_wait_primary();

    float inv_rms = 1.0f;
    if (post_w != nullptr) {
        float sq = 0.0f;
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            float v = __bfloat162float(__ldg(&proj_out[off + i]));
            sq = fmaf(v, v, sq);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
        if (lane == 0) s_sum[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < n_warps) ? s_sum[lane] : 0.0f;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, o);
            if (lane == 0) s_sum[0] = rsqrtf(tot / (float)K + post_eps);
        }
        __syncthreads();
        inv_rms = s_sum[0];
    }

    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float p = __bfloat162float(__ldg(&proj_out[off + i]));
        if (post_w != nullptr) {
            float w = post_w_offset + __bfloat162float(__ldg(&post_w[i]));
            p = __bfloat162float(__float2bfloat16_rn(p * inv_rms * w));
        }
        float r = __bfloat162float(res[off + i]);
        res[off + i] = __float2bfloat16_rn(r + p);
    }
    krt_pdl_trigger_secondary();
}

__global__ void k_krt_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w, // nullptr -> scale-free RMSNorm (embed_norm!)
    __nv_bfloat16*       __restrict__ y_out,
    float eps, float w_offset, int M, int K
) {
    __shared__ float s_sum[32];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const size_t off = (size_t)row * (size_t)K;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = __bfloat162float(__ldg(&x_in[off + i]));
        sq = fmaf(v, v, sq);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < n_warps) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, o);
        if (lane == 0) s_sum[0] = rsqrtf(tot / (float)K + eps);
    }
    __syncthreads();
    float inv_rms = s_sum[0];

    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = __bfloat162float(__ldg(&x_in[off + i])) * inv_rms;
        if (w != nullptr) v *= (w_offset + __bfloat162float(__ldg(&w[i])));
        y_out[off + i] = __float2bfloat16_rn(v);
    }
}

// ==============================================================================
// Wave-2 Fused Layer Engine Kernels (Cuts 13 -> 9 kernels/layer = -208 launches/tok!)
// ==============================================================================
// 1. Fused GQA Split-KV Combine + Optional Sigmoid(AttnGate) + Q_L Prep for o_proj
//    Eliminates k_krt_gqa_split_combine + d_attn_out DRAM round-trip (52 launches/tok!)
template<int HAS_GATE, int BLK_K>
__global__ void k_krt_gqa_combine_and_prep_o(
    const float*         __restrict__ part_o,    // [n_q_heads, n_splits, head_dim]
    const float*         __restrict__ part_m,    // [n_q_heads, n_splits]
    const float*         __restrict__ part_l,    // [n_q_heads, n_splits]
    const __nv_bfloat16* __restrict__ attn_gate, // [K] (nullptr if HAS_GATE==0)
    const float*         __restrict__ su,        // [K]
    const float*         __restrict__ s2,        // [K]
    int8_t*              __restrict__ xq_out,    // [K]
    float*               __restrict__ blk_sc,    // [n_kblk]
    int n_q_heads, int n_splits, int head_dim, int K, FastDiv fd_nblk
) {
    extern __shared__ float s_f32[];
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_blk128 = K >> 7;

    krt_pdl_wait_primary();

    for (int blk = warp; blk < n_blk128; blk += n_warps) {
        int base = blk << 7;
        float v[4];
        // Fast path when head_dim == 128 (1 warp = 1 Q-head, 1 shared softmax combine factor!)
        if (head_dim == 128) {
            const int qh = blk;
            float g_m = -1e30f;
            for (int sp = 0; sp < n_splits; ++sp) {
                float l = __ldg(&part_l[(size_t)qh * n_splits + sp]);
                if (l > 0.0f) g_m = fmaxf(g_m, __ldg(&part_m[(size_t)qh * n_splits + sp]));
            }
            float g_l = 0.0f;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int sp = 0; sp < n_splits; ++sp) {
                float l = __ldg(&part_l[(size_t)qh * n_splits + sp]);
                if (l <= 0.0f) continue;
                float m = __ldg(&part_m[(size_t)qh * n_splits + sp]);
                float w = l * __expf(m - g_m);
                g_l += w;
                const float* po = part_o + ((size_t)qh * n_splits + sp) * 128;
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[i] = fmaf(w, __ldg(&po[(i << 5) + lane]), acc[i]);
            }
            float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int idx = base + (i << 5) + lane;
                float xv = __bfloat162float(__float2bfloat16_rn(acc[i] * inv_l));
                if constexpr (HAS_GATE != 0) {
                    float gv = __bfloat162float(__ldg(&attn_gate[idx]));
                    xv = xv / (1.0f + __expf(-gv));
                }
                v[i] = xv * __ldg(&su[idx]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int idx = base + (i << 5) + lane;
                int qh = idx / head_dim;
                int d  = idx - qh * head_dim;
                float g_m = -1e30f;
                for (int sp = 0; sp < n_splits; ++sp) {
                    float l = __ldg(&part_l[(size_t)qh * n_splits + sp]);
                    if (l > 0.0f) g_m = fmaxf(g_m, __ldg(&part_m[(size_t)qh * n_splits + sp]));
                }
                float g_l = 0.0f, acc_e = 0.0f;
                for (int sp = 0; sp < n_splits; ++sp) {
                    float l = __ldg(&part_l[(size_t)qh * n_splits + sp]);
                    if (l <= 0.0f) continue;
                    float m = __ldg(&part_m[(size_t)qh * n_splits + sp]);
                    float w = l * __expf(m - g_m);
                    g_l += w;
                    acc_e = fmaf(w, __ldg(&part_o[((size_t)qh * n_splits + sp) * head_dim + d]), acc_e);
                }
                float xv = __bfloat162float(__float2bfloat16_rn((g_l > 0.0f) ? (acc_e / g_l) : 0.0f));
                if constexpr (HAS_GATE != 0) {
                    float gv = __bfloat162float(__ldg(&attn_gate[idx]));
                    xv = xv / (1.0f + __expf(-gv));
                }
                v[i] = xv * __ldg(&su[idx]);
            }
        }
        h128_warp_reg(v, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_f32[base + (i << 5) + lane] = v[i];
    }
    __syncthreads();

    for (int blk = warp; blk < n_blk128; blk += n_warps) {
        int base = blk << 7;
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = base + (i << 5) + lane;
            int pidx = stride_perm_fast(idx, fd_nblk);
            v[i] = s_f32[pidx] * __ldg(&s2[idx]);
        }
        h128_warp_reg(v, lane);
        quantize_h128_blk_and_store<BLK_K>(v, lane, blk, xq_out, blk_sc);
    }
    krt_pdl_trigger_secondary();
}

// 2. Fused 4-in-1: PostNorm + Residual Add (ping-pong res_in -> res_out by pid==0, 100% race-free!)
//    + PreNorm + Multi-Q_L + INT8
//    Eliminates k_krt_postnorm_res_add between o_proj->FFN and down_proj->NextAttn (103 launches/tok!)
//    SMEM layout: s_rnew[K] (__nv_bfloat16, 2*K B) + s_h1[K] (FP32 4*K B or FP16 2*K B)
template<int BLK_K, int SMEM_PREC>
__global__ void k_krt_postnorm_res_and_prep_multi(
    const __nv_bfloat16* __restrict__ res_in,    // [M, K] READ-ONLY input residual stream
    __nv_bfloat16*       __restrict__ res_out,   // [M, K] WRITE-ONLY output residual stream (res_out != res_in!)
    const __nv_bfloat16* __restrict__ proj_out,  // [M, K] o_proj or down_proj output
    const __nv_bfloat16* __restrict__ post_w,    // [K] post_norm weight (nullptr -> no post_norm)
    float post_eps, float post_w_offset,
    const __nv_bfloat16* __restrict__ pre_w,     // [K] next pre_norm weight
    float pre_eps, float pre_w_offset,
    const float* su0, const float* su1, const float* su2, const float* su3,
    const float* s20, const float* s21, const float* s22, const float* s23,
    int8_t* __restrict__ xq_multi,
    float*  __restrict__ sc_multi,
    int n_proj, int M, int K, FastDiv fd_nblk
) {
    extern __shared__ uint8_t s_raw[];
    __nv_bfloat16* s_rnew = reinterpret_cast<__nv_bfloat16*>(s_raw);
    size_t h1_off = (((size_t)K * sizeof(__nv_bfloat16)) + 15u) & ~15u;
    float*  s_f32 = reinterpret_cast<float*>(s_raw + h1_off);
    __half* s_f16 = reinterpret_cast<__half*>(s_raw + h1_off);
    __shared__ float s_sum[32];

    const int row = blockIdx.x;
    const int pid = blockIdx.y;
    if (row >= M || pid >= n_proj) return;

    const float* su = (pid == 0) ? su0 : ((pid == 1) ? su1 : ((pid == 2) ? su2 : su3));
    const float* s2 = (pid == 0) ? s20 : ((pid == 1) ? s21 : ((pid == 2) ? s22 : s23));
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_blk128 = K >> 7;
    const int n_kblk   = (BLK_K == 128) ? n_blk128 : (n_blk128 << 1);
    const size_t x_off = (size_t)row * (size_t)K;

    krt_pdl_wait_primary();

    // Stage A: Post-Norm RMS of proj_out
    float post_inv_rms = 1.0f;
    if (post_w != nullptr) {
        float sq = 0.0f;
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            float pv = __bfloat162float(__ldg(&proj_out[x_off + i]));
            sq = fmaf(pv, pv, sq);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
        if (lane == 0) s_sum[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < n_warps) ? s_sum[lane] : 0.0f;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, o);
            if (lane == 0) s_sum[0] = rsqrtf(tot / (float)K + post_eps);
        }
        __syncthreads();
        post_inv_rms = s_sum[0];
    }

    // Stage B: Compute updated residual r_new -> s_rnew (and pid==0 writes back to res!) + accumulate Pre-Norm sq!
    float pre_sq = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float p = __bfloat162float(__ldg(&proj_out[x_off + i]));
        if (post_w != nullptr) {
            float w = post_w_offset + __bfloat162float(__ldg(&post_w[i]));
            p = __bfloat162float(__float2bfloat16_rn(p * post_inv_rms * w));
        }
        float r = __bfloat162float(__ldg(&res_in[x_off + i]));
        __nv_bfloat16 rn_bf = __float2bfloat16_rn(r + p);
        s_rnew[i] = rn_bf;
        if (pid == 0) res_out[x_off + i] = rn_bf;
        float rn = __bfloat162float(rn_bf);
        pre_sq = fmaf(rn, rn, pre_sq);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) pre_sq += __shfl_xor_sync(0xFFFFFFFFu, pre_sq, o);
    if (lane == 0) s_sum[warp] = pre_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < n_warps) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, o);
        if (lane == 0) s_sum[0] = rsqrtf(tot / (float)K + pre_eps);
    }
    __syncthreads();
    float pre_inv_rms = s_sum[0];

    // Stage C: Pre-Norm + Q_L Pass 1
    for (int blk = warp; blk < n_blk128; blk += n_warps) {
        int base = blk << 7;
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = base + (i << 5) + lane;
            float xv = __bfloat162float(s_rnew[idx]);
            float nw = (pre_w != nullptr) ? (pre_w_offset + __bfloat162float(__ldg(&pre_w[idx]))) : 1.0f;
            xv = __bfloat162float(__float2bfloat16_rn(xv * pre_inv_rms * nw));
            v[i] = xv * __ldg(&su[idx]);
        }
        h128_warp_reg(v, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = base + (i << 5) + lane;
            if constexpr (SMEM_PREC == 0) s_f32[idx] = v[i];
            else                          s_f16[idx] = __float2half_rn(v[i]);
        }
    }
    __syncthreads();

    // Stage D: Stride Perm + s2 + Q_L Pass 2 + INT8 Quant
    int8_t* dst_row = xq_multi + ((size_t)pid * (size_t)M + (size_t)row) * (size_t)K;
    float*  dst_sc  = sc_multi + ((size_t)pid * (size_t)M + (size_t)row) * (size_t)n_kblk;
    for (int blk = warp; blk < n_blk128; blk += n_warps) {
        int base = blk << 7;
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = base + (i << 5) + lane;
            int pidx = stride_perm_fast(idx, fd_nblk);
            float sv_p = (SMEM_PREC == 0) ? s_f32[pidx] : __half2float(s_f16[pidx]);
            v[i] = sv_p * __ldg(&s2[idx]);
        }
        h128_warp_reg(v, lane);
        quantize_h128_blk_and_store<BLK_K>(v, lane, blk, dst_row, dst_sc);
    }
    krt_pdl_trigger_secondary();
}

// 3. Fused Final Tail: PostNorm + Residual Add + Final RMSNorm (saves 1 launch at layer L-1)
__global__ void k_krt_postnorm_res_finalnorm_bf16(
    __nv_bfloat16*       __restrict__ res,
    const __nv_bfloat16* __restrict__ proj_out,
    const __nv_bfloat16* __restrict__ post_w,
    float post_eps, float post_w_offset,
    const __nv_bfloat16* __restrict__ final_w,
    float final_eps, float final_w_offset,
    __nv_bfloat16*       __restrict__ y_final,
    int M, int K
) {
    __shared__ float s_sum[32];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nw   = blockDim.x >> 5;
    const size_t off = (size_t)row * (size_t)K;

    float post_inv = 1.0f;
    if (post_w != nullptr) {
        float sq = 0.0f;
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            float v = __bfloat162float(__ldg(&proj_out[off + i]));
            sq = fmaf(v, v, sq);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
        if (lane == 0) s_sum[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < nw) ? s_sum[lane] : 0.0f;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, o);
            if (lane == 0) s_sum[0] = rsqrtf(tot / (float)K + post_eps);
        }
        __syncthreads();
        post_inv = s_sum[0];
    }

    float fsq = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float p = __bfloat162float(__ldg(&proj_out[off + i]));
        if (post_w != nullptr) {
            float w = post_w_offset + __bfloat162float(__ldg(&post_w[i]));
            p = __bfloat162float(__float2bfloat16_rn(p * post_inv * w));
        }
        float r = __bfloat162float(res[off + i]);
        __nv_bfloat16 rn_bf = __float2bfloat16_rn(r + p);
        res[off + i] = rn_bf;
        float rn = __bfloat162float(rn_bf);
        fsq = fmaf(rn, rn, fsq);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) fsq += __shfl_xor_sync(0xFFFFFFFFu, fsq, o);
    if (lane == 0) s_sum[warp] = fsq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, o);
        if (lane == 0) s_sum[0] = rsqrtf(tot / (float)K + final_eps);
    }
    __syncthreads();
    float finv = s_sum[0];

    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = __bfloat162float(res[off + i]) * finv;
        if (final_w != nullptr) v *= (final_w_offset + __bfloat162float(__ldg(&final_w[i])));
        y_final[off + i] = __float2bfloat16_rn(v);
    }
}

// ==============================================================================
// 2. R1: HARDWARE-ADAPTIVE PERSISTENT STREAM-K M=1 DECODE (1 Warp/CTA, 0 __syncthreads!)
// ==============================================================================
// Supports:
//   - Single or Multi (1..4) projections in ONE launch
//   - Zero wave quantization on ANY SM count (28 / 70 / 76 / 108 / 128 / 132 / 148 / 170 SMs)
//   - Single-kernel deterministic global barrier reduction (0 float atomicAdd, 0 2nd kernel!)
//   - cp.async.cg + L2::evict_first streaming weight loads
//   - All 4 LUT backends (SMEM, Reg-L0+SMEM, L1Tex, SMEM+Tex Dual-Port) + Multi-Symbol 2-Pair LUT!
struct KrtMultiProjDesc {
    const uint8_t*  rt_buf[4];
    const uint32_t* tile_off_16b[4];
    const uint32_t* fast_w0[4];
    const uint8_t*  fast_l0[4];
    const uint32_t* fast_w1[4];
    const uint8_t*  fast_l1[4];
    const uint32_t* reg_lut32[4];   // optional [32] top-5-bit prefix table for Reg-L0
    const uint32_t* fast_w2_val[4]; // optional [1024] multi-symbol 2-pair values (MODE_A_G2, b_raw=0)
    const uint8_t*  fast_w2_len[4]; // optional [1024] multi-symbol 2-pair total bit lengths
    CanonSlowDev    slow0[4];
    CanonSlowDev    slow1[4];
    const int32_t*  x_i8[4];
    const float*    x_sc[4];
    const float*    sv[4];
    __nv_bfloat16*  y_out[4];
    int             N[4];
    int             nb_cum[5];
    int             n_proj;
};

template<int RT_MODE, int BLK_K, int B_RAW, int IS_RLE0, int IS_RLE1, int LUT_MODE>
__global__ void __launch_bounds__(32, 4)
k_krt_streamk_multi_m1(
    KrtMultiProjDesc desc,
    const uint32_t* __restrict__ info_mask_T,
    const uint32_t* __restrict__ dither_T,
    const uint16_t* __restrict__ prefix_popc_T,
    float*          __restrict__ sk_partials, // [tot_nb * KRT_MAX_STREAMK_SPLITS * BLK_N]
    int32_t*        __restrict__ sk_done,     // [tot_nb] zero-initialized, self-resetting!
    int n_kblk, int k0, int tile_stride_b, int total_work_tiles, int num_ctas
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int ROWS_PER_LANE = BLK_N / 32;
    constexpr int WORDS_PER_ROW = BLK_K / 32;
    constexpr int RAW_U32_CNT = 512 * B_RAW;
    constexpr bool LOAD_SMEM_LUT = (LUT_MODE != KRT_LUT_L1TEX);

    const int cta  = blockIdx.x;
    const int lane = threadIdx.x;
    if (cta >= num_ctas) return;

    const int w_begin = (int)(((uint64_t)cta * (uint64_t)total_work_tiles) / (uint64_t)num_ctas);
    const int w_end   = (int)(((uint64_t)(cta + 1) * (uint64_t)total_work_tiles) / (uint64_t)num_ctas);
    if (w_begin >= w_end) return;

    extern __shared__ uint8_t smem_dyn[];
    uint32_t* s_fw0 = nullptr;
    uint32_t* s_fw1 = nullptr;
    uint8_t*  s_fl0 = nullptr;
    uint8_t*  s_fl1 = nullptr;
    size_t off_b = 0u;
    if constexpr (LOAD_SMEM_LUT) {
        s_fw0 = reinterpret_cast<uint32_t*>(smem_dyn + off_b); off_b += 4096u;
        if constexpr (RT_MODE == 2) {
            if constexpr (LUT_MODE != KRT_LUT_SMEM_TEX_DUAL) {
                s_fw1 = reinterpret_cast<uint32_t*>(smem_dyn + off_b); off_b += 4096u;
            }
            if constexpr (IS_RLE0 == 0) { s_fl0 = smem_dyn + off_b; off_b += 1024u; }
            if constexpr (IS_RLE1 == 0 && LUT_MODE != KRT_LUT_SMEM_TEX_DUAL) { s_fl1 = smem_dyn + off_b; off_b += 1024u; }
        }
    }
    off_b = (off_b + 15u) & ~15u;
    uint8_t* s_stage0 = smem_dyn + off_b;
    uint8_t* s_stage1 = s_stage0 + tile_stride_b;

    const uint64_t cache_pol = krt_evict_first_policy();
    krt_pdl_wait_primary();

    const int nb_first = w_begin / n_kblk;
    const int nb_last  = (w_end - 1) / n_kblk;
    int loaded_pid = -1;
    uint32_t reg_l0_lane = 0u;

    for (int nb_g = nb_first; nb_g <= nb_last; ++nb_g) {
        int pid = 0;
        #pragma unroll
        for (int p = 1; p < 4; ++p) {
            if (p < desc.n_proj && nb_g >= desc.nb_cum[p]) pid = p;
        }
        const int nb = nb_g - desc.nb_cum[pid];
        const int N  = desc.N[pid];

        // Load projection modal LUT only when switching projections (typically ONCE per CTA!)
        if (pid != loaded_pid) {
            if constexpr (LOAD_SMEM_LUT) {
                const uint32_t* fw0_p = desc.fast_w0[pid];
                for (int i = lane; i < 1024; i += 32) s_fw0[i] = __ldg(&fw0_p[i]);
                if constexpr (RT_MODE == 2) {
                    if constexpr (LUT_MODE != KRT_LUT_SMEM_TEX_DUAL) {
                        const uint32_t* fw1_p = desc.fast_w1[pid];
                        for (int i = lane; i < 1024; i += 32) s_fw1[i] = __ldg(&fw1_p[i]);
                    }
                    if constexpr (IS_RLE0 == 0) {
                        const uint8_t* fl0_p = desc.fast_l0[pid];
                        for (int i = lane; i < 1024; i += 32) s_fl0[i] = __ldg(&fl0_p[i]);
                    }
                    if constexpr (IS_RLE1 == 0 && LUT_MODE != KRT_LUT_SMEM_TEX_DUAL) {
                        const uint8_t* fl1_p = desc.fast_l1[pid];
                        for (int i = lane; i < 1024; i += 32) s_fl1[i] = __ldg(&fl1_p[i]);
                    }
                }
            }
            if constexpr (LUT_MODE == KRT_LUT_REGL0_SMEM) {
                const uint32_t* rl = desc.reg_lut32[pid];
                reg_l0_lane = (rl != nullptr) ? __ldg(&rl[lane]) : 0u;
            }
            __syncwarp();
            loaded_pid = pid;
        }

        const int kb_lo = max(0, w_begin - nb_g * n_kblk);
        const int kb_hi = min(n_kblk, w_end - nb_g * n_kblk);

        const uint8_t*  rt_buf       = desc.rt_buf[pid];
        const uint32_t* tile_off_16b = desc.tile_off_16b[pid];
        const uint32_t* g_fw0        = desc.fast_w0[pid];
        const uint8_t*  g_fl0        = desc.fast_l0[pid];
        const uint32_t* g_fw1        = desc.fast_w1[pid];
        const uint8_t*  g_fl1        = desc.fast_l1[pid];
        const uint32_t* g_fw2_val    = desc.fast_w2_val[pid];
        const uint8_t*  g_fw2_len    = desc.fast_w2_len[pid];
        const CanonSlowDev& slow0    = desc.slow0[pid];
        const CanonSlowDev& slow1    = desc.slow1[pid];
        const int32_t*  x_i8_pack    = desc.x_i8[pid];
        const float*    x_blk_sc     = desc.x_sc[pid];
        const float*    sv           = desc.sv[pid];
        __nv_bfloat16*  y_out        = desc.y_out[pid];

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
                cp_async_cg_evict_16(dst + (i << 4), g_src + (i << 4), cache_pol);
            }
            cp_async_commit();
        };

        issue_tile_copy(kb_lo, s_stage0);
        int stage = 0;

        for (int kb_cur = kb_lo; kb_cur < kb_hi; ++kb_cur) {
            uint8_t* cur_buf = (stage == 0) ? s_stage0 : s_stage1;
            uint8_t* nxt_buf = (stage == 0) ? s_stage1 : s_stage0;
            if (kb_cur + 1 < kb_hi) {
                issue_tile_copy(kb_cur + 1, nxt_buf);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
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
            const uint32_t* s_raw = s_pol + KRT_POLAR_U32_CNT;
            const uint32_t* s_ent = s_raw + RAW_U32_CNT;

            uint32_t ps_w[16], neg_w[16];
            decode_polar_tile_warp(s_pol, info_mask_T, dither_T, prefix_popc_T, k0, lane, ps_w, neg_w);

            const int32_t* x_tile = x_i8_pack + (size_t)kb_cur * (size_t)(BLK_K >> 2);

            if constexpr (RT_MODE == 0) {
                SmemMsbStream<+1> bsA; bsA.init(s_ent + ws);
                SmemMsbStream<-1> bsB; bsB.init(s_ent + we);
                const uint32_t* l_raw = (B_RAW > 0) ? (s_raw + lane * (16 * B_RAW)) : nullptr;

                if constexpr (B_RAW == 0) {
                    if (g_fw2_len == nullptr) {
                        #pragma unroll
                        for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                            int32_t dot_lo = 0;
                            #pragma unroll
                            for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                                int w_idx = ri * WORDS_PER_ROW + wi;
                                uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                                #pragma unroll 1
                                for (int g = 0; g < 8; ++g) {
                                    uint32_t pA = dev_decode_g2_pair_v2<+1, 0, LUT_MODE>(bsA, s_fw0, g_fw0, reg_l0_lane, slow0);
                                    uint32_t pB = dev_decode_g2_pair_v2<-1, 0, LUT_MODE>(bsB, s_fw0, g_fw0, reg_l0_lane, slow0);
                                    uint32_t pk = swar_apply_ps_neg(pA | (pB << 16), (pw >> (g * 4)) & 0xFu, (nw >> (g * 4)) & 0xFu);
                                    dot_lo = dp4a_s8s8((int32_t)pk, __ldg(&x_tile[wi * 8 + g]), dot_lo);
                                }
                            }
                            acc[ri] = fmaf((float)dot_lo, combined_scale, acc[ri]);
                        }
                    } else {
                        #pragma unroll
                        for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                            int32_t dot_lo = 0;
                            #pragma unroll
                            for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                                int w_idx = ri * WORDS_PER_ROW + wi;
                                uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                                #pragma unroll 1
                                for (int g = 0; g < 8; g += 2) {
                                    uint32_t pA0, pA1, pB0, pB1;
                                    dev_decode_g2_two_pairs<+1, LUT_MODE>(bsA, s_fw0, g_fw0, g_fw2_val, g_fw2_len, reg_l0_lane, slow0, pA0, pA1);
                                    dev_decode_g2_two_pairs<-1, LUT_MODE>(bsB, s_fw0, g_fw0, g_fw2_val, g_fw2_len, reg_l0_lane, slow0, pB0, pB1);
                                    uint32_t pk0 = swar_apply_ps_neg(pA0 | (pB0 << 16), (pw >> (g * 4)) & 0xFu, (nw >> (g * 4)) & 0xFu);
                                    uint32_t pk1 = swar_apply_ps_neg(pA1 | (pB1 << 16), (pw >> ((g + 1) * 4)) & 0xFu, (nw >> ((g + 1) * 4)) & 0xFu);
                                    dot_lo = dp4a_s8s8((int32_t)pk0, __ldg(&x_tile[wi * 8 + g]), dot_lo);
                                    dot_lo = dp4a_s8s8((int32_t)pk1, __ldg(&x_tile[wi * 8 + g + 1]), dot_lo);
                                }
                            }
                            acc[ri] = fmaf((float)dot_lo, combined_scale, acc[ri]);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                        int32_t dot_lo = 0, dot_hi = 0;
                        #pragma unroll
                        for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                            int w_idx = ri * WORDS_PER_ROW + wi;
                            uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                            #pragma unroll 1
                            for (int g = 0; g < 8; ++g) {
                                uint32_t pA = dev_decode_g2_pair_v2<+1, B_RAW, LUT_MODE>(bsA, s_fw0, g_fw0, reg_l0_lane, slow0);
                                uint32_t pB = dev_decode_g2_pair_v2<-1, B_RAW, LUT_MODE>(bsB, s_fw0, g_fw0, reg_l0_lane, slow0);
                                uint32_t pk = pA | (pB << 16);
                                uint32_t ps4 = (pw >> (g * 4)) & 0xFu, neg4 = (nw >> (g * 4)) & 0xFu;
                                int32_t xv = __ldg(&x_tile[wi * 8 + g]);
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
                        acc[ri] = fmaf((float)((dot_hi * (8 << B_RAW)) + dot_lo), combined_scale, acc[ri]);
                    }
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
                            while (cntA < 4) { qbufA |= ((uint64_t)dev_decode_g3_triple_v2<+1, LUT_MODE>(bsA, s_fw0, g_fw0, reg_l0_lane, slow0)) << (cntA * 8); cntA += 3; }
                            while (cntB < 4) { qbufB |= ((uint64_t)dev_decode_g3_triple_v2<-1, LUT_MODE>(bsB, s_fw0, g_fw0, reg_l0_lane, slow0)) << (cntB * 8); cntB += 3; }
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
                ModeBStreamState<+1, IS_RLE0, 0, LUT_MODE> st0; st0.init(s_ent + ws);
                ModeBStreamState<-1, IS_RLE1, 1, LUT_MODE> st1; st1.init(s_ent + we);
                #pragma unroll
                for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                    int32_t dot = 0;
                    #pragma unroll
                    for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                        int w_idx = ri * WORDS_PER_ROW + wi;
                        uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                        #pragma unroll 1
                        for (int g = 0; g < 8; ++g) {
                            st0.ensure4(s_fw0, s_fl0, g_fw0, g_fl0, slow0);
                            st1.ensure4(s_fw1, s_fl1, g_fw1, g_fl1, slow1);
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

        // Deterministic Single-Kernel Epilogue / Stream-K Barrier Reduction (Zero float atomicAdd!)
        const int n_base = nb * BLK_N + lane * ROWS_PER_LANE;
        if (kb_lo == 0 && kb_hi == n_kblk) {
            // Complete row-block owned by this CTA -> direct write, 0 extra DRAM traffic!
            #pragma unroll
            for (int r = 0; r < ROWS_PER_LANE; ++r) {
                int gn = n_base + r;
                if (gn < N) y_out[gn] = __float2bfloat16_rn(acc[r] * __ldg(&sv[gn]));
            }
        } else {
            // Row-block split across consecutive CTAs [cta_first .. cta_last]
            uint64_t t0 = (uint64_t)nb_g * (uint64_t)n_kblk;
            uint64_t t1 = t0 + (uint64_t)n_kblk - 1ull;
            int cta_first  = (int)(((t0 + 1ull) * (uint64_t)num_ctas - 1ull) / (uint64_t)total_work_tiles);
            int cta_last   = (int)(((t1 + 1ull) * (uint64_t)num_ctas - 1ull) / (uint64_t)total_work_tiles);
            int num_splits = cta_last - cta_first + 1;
            int slot       = cta - cta_first;

            float* my_slot = sk_partials + ((size_t)nb_g * KRT_MAX_STREAMK_SPLITS + (size_t)slot) * BLK_N;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_LANE; ++r) my_slot[lane * ROWS_PER_LANE + r] = acc[r];
            __syncwarp();
            __threadfence();

            int is_last = 0;
            if (lane == 0) {
                int prev = atomicAdd(&sk_done[nb_g], 1);
                is_last = (prev == num_splits - 1) ? 1 : 0;
            }
            is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);

            if (is_last) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) {
                    int gn = n_base + r;
                    if (gn < N) {
                        float sum = 0.0f;
                        int local_r = lane * ROWS_PER_LANE + r;
                        for (int s = 0; s < num_splits; ++s) {
                            sum += sk_partials[((size_t)nb_g * KRT_MAX_STREAMK_SPLITS + (size_t)s) * BLK_N + local_r];
                        }
                        y_out[gn] = __float2bfloat16_rn(sum * __ldg(&sv[gn]));
                    }
                }
                __syncwarp();
                if (lane == 0) sk_done[nb_g] = 0; // self-reset for CUDA Graph replay!
            }
        }
    }
    krt_pdl_trigger_secondary();
}

// ==============================================================================
// 2B. R1 HIGH-OCCUPANCY 4-WARP/CTA SHARED-LUT DIRECT-L1 STREAM-K M=1 DECODE
// ==============================================================================
// Eliminates per-warp 2x8.4KB cp.async SMEM staging so SMEM drops from 21 KB/warp
// to 1-4 KB/warp -> 12-16 warps/SM (3-4 warps per warp scheduler instead of 0.75!)
// Deduplicates identical modal LUT pointers across fused projections (e.g. Q+K+V+G
// or Gate+Up sharing one LUT!) with ZERO cross-warp races and ZERO spills!
// Template-specialized USE_FW2 + compact 13-bit u16 LUT (MODE_A_G2, b_raw=0) +
// register-packed lut_slots_pk keeps SASS < 35 KiB and local stack spills = 0B!
template<int RT_MODE, int BLK_K, int B_RAW, int IS_RLE0, int IS_RLE1, int LUT_MODE, bool USE_FW2 = false>
__global__ void __launch_bounds__(128, 4)
k_krt_streamk_4w_l1stream_m1(
    KrtMultiProjDesc desc,
    const uint32_t* __restrict__ info_mask_T,
    const uint32_t* __restrict__ dither_T,
    const uint16_t* __restrict__ prefix_popc_T,
    float*          __restrict__ sk_partials,
    int32_t*        __restrict__ sk_done,
    int n_kblk, int k0, int total_work_tiles, int num_workers
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int ROWS_PER_LANE = BLK_N / 32;
    constexpr int WORDS_PER_ROW = BLK_K / 32;
    constexpr int RAW_U32_CNT = 512 * B_RAW;
    constexpr bool LOAD_SMEM_LUT = (LUT_MODE != KRT_LUT_4W_L1TEX_L1STREAM);
    constexpr bool LOAD_SMEM_S1  = (RT_MODE == 2) && (LUT_MODE == KRT_LUT_4W_SMEM_L1STREAM);
    constexpr bool USE_LUT13     = (RT_MODE == 0) && (B_RAW == 0) && (!USE_FW2) && (LUT_MODE == KRT_LUT_4W_SMEM_L1STREAM);

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int worker = blockIdx.x * 4 + warp;

    // Deduplicate modal LUT pointers across fused projections [0..n_proj-1] in a single register (0 stack spill!)
    uint32_t lut_slots_pk = 0u;
    if constexpr (LOAD_SMEM_LUT) {
        int n_unique = 1;
        for (int p = 1; p < desc.n_proj; ++p) {
            int found = -1;
            for (int q = 0; q < p; ++q) {
                if (desc.fast_w0[p] == desc.fast_w0[q] &&
                    (RT_MODE != 2 || (desc.fast_w1[p] == desc.fast_w1[q] && desc.fast_l0[p] == desc.fast_l0[q] && desc.fast_l1[p] == desc.fast_l1[q]))) {
                    found = (int)((lut_slots_pk >> (q * 4)) & 0xFu);
                    break;
                }
            }
            uint32_t sl_u = (found >= 0) ? (uint32_t)found : (uint32_t)(n_unique++);
            lut_slots_pk |= (sl_u << (p * 4));
        }
    }

    extern __shared__ uint8_t smem_dyn[];
    const size_t per_slot_b =
        (USE_LUT13 ? 16384u : 4096u)
        + (LOAD_SMEM_S1 ? 4096u : 0u)
        + ((RT_MODE == 2 && IS_RLE0 == 0) ? 1024u : 0u)
        + ((LOAD_SMEM_S1 && IS_RLE1 == 0) ? 1024u : 0u);

    if constexpr (LOAD_SMEM_LUT) {
        int loaded_mask = 0;
        for (int p = 0; p < desc.n_proj; ++p) {
            int sl = (int)((lut_slots_pk >> (p * 4)) & 0xFu);
            if (loaded_mask & (1 << sl)) continue;
            loaded_mask |= (1 << sl);
            uint8_t* base = smem_dyn + (size_t)sl * per_slot_b;
            if constexpr (USE_LUT13) {
                uint16_t* s_lut13 = reinterpret_cast<uint16_t*>(base);
                krt_build_s_lut13_128t(s_lut13, desc.fast_w0[p], desc.slow0[p], tid);
            } else {
                uint32_t* s_fw0 = reinterpret_cast<uint32_t*>(base);
                size_t off = 4096u;
                const uint32_t* fw0_p = desc.fast_w0[p];
                for (int i = tid; i < 1024; i += 128) s_fw0[i] = __ldg(&fw0_p[i]);
                if constexpr (LOAD_SMEM_S1) {
                    uint32_t* s_fw1 = reinterpret_cast<uint32_t*>(base + off); off += 4096u;
                    const uint32_t* fw1_p = desc.fast_w1[p];
                    for (int i = tid; i < 1024; i += 128) s_fw1[i] = __ldg(&fw1_p[i]);
                }
                if constexpr (RT_MODE == 2 && IS_RLE0 == 0) {
                    uint8_t* s_fl0 = base + off; off += 1024u;
                    const uint8_t* fl0_p = desc.fast_l0[p];
                    for (int i = tid; i < 1024; i += 128) s_fl0[i] = __ldg(&fl0_p[i]);
                }
                if constexpr (LOAD_SMEM_S1 && IS_RLE1 == 0) {
                    uint8_t* s_fl1 = base + off;
                    const uint8_t* fl1_p = desc.fast_l1[p];
                    for (int i = tid; i < 1024; i += 128) s_fl1[i] = __ldg(&fl1_p[i]);
                }
            }
        }
        __syncthreads();
    }

    if (worker >= num_workers) return;
    const int w_begin = (int)(((uint64_t)worker * (uint64_t)total_work_tiles) / (uint64_t)num_workers);
    const int w_end   = (int)(((uint64_t)(worker + 1) * (uint64_t)total_work_tiles) / (uint64_t)num_workers);
    if (w_begin >= w_end) return;

    krt_pdl_wait_primary();

    const int nb_first = w_begin / n_kblk;
    const int nb_last  = (w_end - 1) / n_kblk;

    for (int nb_g = nb_first; nb_g <= nb_last; ++nb_g) {
        int pid = 0;
        #pragma unroll
        for (int p = 1; p < 4; ++p) {
            if (p < desc.n_proj && nb_g >= desc.nb_cum[p]) pid = p;
        }
        const int nb = nb_g - desc.nb_cum[pid];
        const int N  = desc.N[pid];

        const uint32_t* s_fw0   = nullptr;
        const uint16_t* s_lut13 = nullptr;
        const uint32_t* s_fw1   = nullptr;
        const uint8_t*  s_fl0   = nullptr;
        const uint8_t*  s_fl1   = nullptr;
        if constexpr (LOAD_SMEM_LUT) {
            int sl = (int)((lut_slots_pk >> (pid * 4)) & 0xFu);
            uint8_t* base = smem_dyn + (size_t)sl * per_slot_b;
            if constexpr (USE_LUT13) {
                s_lut13 = reinterpret_cast<const uint16_t*>(base);
            } else {
                s_fw0 = reinterpret_cast<const uint32_t*>(base);
                size_t off = 4096u;
                if constexpr (LOAD_SMEM_S1) { s_fw1 = reinterpret_cast<const uint32_t*>(base + off); off += 4096u; }
                if constexpr (RT_MODE == 2 && IS_RLE0 == 0) { s_fl0 = base + off; off += 1024u; }
                if constexpr (LOAD_SMEM_S1 && IS_RLE1 == 0) { s_fl1 = base + off; }
            }
        }
        (void)s_lut13;

        const int kb_lo = max(0, w_begin - nb_g * n_kblk);
        const int kb_hi = min(n_kblk, w_end - nb_g * n_kblk);

        const uint8_t*  rt_buf       = desc.rt_buf[pid];
        const uint32_t* tile_off_16b = desc.tile_off_16b[pid];
        const uint32_t* g_fw0        = desc.fast_w0[pid];
        const uint8_t*  g_fl0        = desc.fast_l0[pid];
        const uint32_t* g_fw1        = desc.fast_w1[pid];
        const uint8_t*  g_fl1        = desc.fast_l1[pid];
        const uint32_t* g_fw2_val    = desc.fast_w2_val[pid];
        const uint8_t*  g_fw2_len    = desc.fast_w2_len[pid];
        const CanonSlowDev& slow0    = desc.slow0[pid];
        const CanonSlowDev& slow1    = desc.slow1[pid];
        const int32_t*  x_i8_pack    = desc.x_i8[pid];
        const float*    x_blk_sc     = desc.x_sc[pid];
        const float*    sv           = desc.sv[pid];
        __nv_bfloat16*  y_out        = desc.y_out[pid];

        float acc[ROWS_PER_LANE];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_LANE; ++r) acc[r] = 0.0f;

        for (int kb_cur = kb_lo; kb_cur < kb_hi; ++kb_cur) {
            int t_id = nb * n_kblk + kb_cur;
            uint32_t o0 = __ldg(&tile_off_16b[t_id]);
            const uint8_t* g_tile = rt_buf + ((size_t)o0 << 4);

            const float combined_scale = __ldg(reinterpret_cast<const float*>(g_tile)) * __ldg(&x_blk_sc[kb_cur]);

            uint32_t lw = (uint32_t)__ldg(&g_tile[16 + lane]);
            uint32_t we = lw;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, we, off);
                if (lane >= off) we += prev;
            }
            uint32_t ws = we - lw;

            const uint32_t* g_pol = reinterpret_cast<const uint32_t*>(g_tile + 48);
            const uint32_t* g_raw = g_pol + KRT_POLAR_U32_CNT;
            const uint32_t* g_ent = g_raw + RAW_U32_CNT;

            uint32_t ps_w[16], neg_w[16];
            decode_polar_tile_warp_ldg(g_pol, info_mask_T, dither_T, prefix_popc_T, k0, lane, ps_w, neg_w);

            const int32_t* x_tile = x_i8_pack + (size_t)kb_cur * (size_t)(BLK_K >> 2);

            if constexpr (RT_MODE == 0) {
                SmemMsbStream<+1, true> bsA; bsA.init(g_ent + ws);
                SmemMsbStream<-1, true> bsB; bsB.init(g_ent + we);
                const uint32_t* l_raw = (B_RAW > 0) ? (g_raw + lane * (16 * B_RAW)) : nullptr;

                if constexpr (B_RAW == 0) {
                    if constexpr (!USE_FW2) {
                        #pragma unroll
                        for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                            int32_t dot_lo = 0;
                            #pragma unroll
                            for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                                int w_idx = ri * WORDS_PER_ROW + wi;
                                uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                                #pragma unroll 1
                                for (int g = 0; g < 8; ++g) {
                                    uint32_t pA, pB;
                                    if constexpr (USE_LUT13) {
                                        pA = dev_decode_g2_pair_13b<+1, true>(bsA, s_lut13, slow0);
                                        pB = dev_decode_g2_pair_13b<-1, true>(bsB, s_lut13, slow0);
                                    } else {
                                        pA = dev_decode_g2_pair_v2<+1, 0, LUT_MODE, true>(bsA, s_fw0, g_fw0, 0u, slow0);
                                        pB = dev_decode_g2_pair_v2<-1, 0, LUT_MODE, true>(bsB, s_fw0, g_fw0, 0u, slow0);
                                    }
                                    uint32_t pk = swar_apply_ps_neg(pA | (pB << 16), (pw >> (g * 4)) & 0xFu, (nw >> (g * 4)) & 0xFu);
                                    dot_lo = dp4a_s8s8((int32_t)pk, __ldg(&x_tile[wi * 8 + g]), dot_lo);
                                }
                            }
                            acc[ri] = fmaf((float)dot_lo, combined_scale, acc[ri]);
                        }
                    } else {
                        #pragma unroll
                        for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                            int32_t dot_lo = 0;
                            #pragma unroll
                            for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                                int w_idx = ri * WORDS_PER_ROW + wi;
                                uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                                #pragma unroll 1
                                for (int g = 0; g < 8; g += 2) {
                                    uint32_t pA0, pA1, pB0, pB1;
                                    dev_decode_g2_two_pairs<+1, LUT_MODE, true>(bsA, s_fw0, g_fw0, g_fw2_val, g_fw2_len, 0u, slow0, pA0, pA1);
                                    dev_decode_g2_two_pairs<-1, LUT_MODE, true>(bsB, s_fw0, g_fw0, g_fw2_val, g_fw2_len, 0u, slow0, pB0, pB1);
                                    uint32_t pk0 = swar_apply_ps_neg(pA0 | (pB0 << 16), (pw >> (g * 4)) & 0xFu, (nw >> (g * 4)) & 0xFu);
                                    uint32_t pk1 = swar_apply_ps_neg(pA1 | (pB1 << 16), (pw >> ((g + 1) * 4)) & 0xFu, (nw >> ((g + 1) * 4)) & 0xFu);
                                    dot_lo = dp4a_s8s8((int32_t)pk0, __ldg(&x_tile[wi * 8 + g]), dot_lo);
                                    dot_lo = dp4a_s8s8((int32_t)pk1, __ldg(&x_tile[wi * 8 + g + 1]), dot_lo);
                                }
                            }
                            acc[ri] = fmaf((float)dot_lo, combined_scale, acc[ri]);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                        int32_t dot_lo = 0, dot_hi = 0;
                        #pragma unroll
                        for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                            int w_idx = ri * WORDS_PER_ROW + wi;
                            uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                            #pragma unroll 1
                            for (int g = 0; g < 8; ++g) {
                                uint32_t pA = dev_decode_g2_pair_v2<+1, B_RAW, LUT_MODE, true>(bsA, s_fw0, g_fw0, 0u, slow0);
                                uint32_t pB = dev_decode_g2_pair_v2<-1, B_RAW, LUT_MODE, true>(bsB, s_fw0, g_fw0, 0u, slow0);
                                uint32_t pk = pA | (pB << 16);
                                uint32_t ps4 = (pw >> (g * 4)) & 0xFu, neg4 = (nw >> (g * 4)) & 0xFu;
                                int32_t xv = __ldg(&x_tile[wi * 8 + g]);
                                uint32_t pk_hi = 0u;
                                #pragma unroll
                                for (int b = 0; b < 4; ++b) {
                                    int qh = (int)(int8_t)((pk >> (b * 8)) & 0xFFu);
                                    if ((neg4 >> b) & 1u) qh = -qh;
                                    pk_hi |= ((uint32_t)(uint8_t)(int8_t)qh) << (b * 8);
                                }
                                uint32_t pk_lo = build_raw_lo_i8x4<B_RAW, true>(l_raw, w_idx * 32 + g * 4, ps4, neg4);
                                dot_hi = dp4a_s8s8((int32_t)pk_hi, xv, dot_hi);
                                dot_lo = dp4a_s8s8((int32_t)pk_lo, xv, dot_lo);
                            }
                        }
                        acc[ri] = fmaf((float)((dot_hi * (8 << B_RAW)) + dot_lo), combined_scale, acc[ri]);
                    }
                }
            } else if constexpr (RT_MODE == 1) {
                constexpr int HALF_ROWS = ROWS_PER_LANE / 2;
                SmemMsbStream<+1, true> bsA; bsA.init(g_ent + ws);
                SmemMsbStream<-1, true> bsB; bsB.init(g_ent + we);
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
                            while (cntA < 4) { qbufA |= ((uint64_t)dev_decode_g3_triple_v2<+1, LUT_MODE, true>(bsA, s_fw0, g_fw0, 0u, slow0)) << (cntA * 8); cntA += 3; }
                            while (cntB < 4) { qbufB |= ((uint64_t)dev_decode_g3_triple_v2<-1, LUT_MODE, true>(bsB, s_fw0, g_fw0, 0u, slow0)) << (cntB * 8); cntB += 3; }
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
                ModeBStreamState<+1, IS_RLE0, 0, LUT_MODE, true> st0; st0.init(g_ent + ws);
                ModeBStreamState<-1, IS_RLE1, 1, LUT_MODE, true> st1; st1.init(g_ent + we);
                #pragma unroll
                for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                    int32_t dot = 0;
                    #pragma unroll
                    for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                        int w_idx = ri * WORDS_PER_ROW + wi;
                        uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                        #pragma unroll 1
                        for (int g = 0; g < 8; ++g) {
                            st0.ensure4(s_fw0, s_fl0, g_fw0, g_fl0, slow0);
                            st1.ensure4(s_fw1, s_fl1, g_fw1, g_fl1, slow1);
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
        }

        // Deterministic Single-Kernel Epilogue / Stream-K Barrier Reduction (Zero float atomicAdd!)
        const int n_base = nb * BLK_N + lane * ROWS_PER_LANE;
        if (kb_lo == 0 && kb_hi == n_kblk) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_LANE; ++r) {
                int gn = n_base + r;
                if (gn < N) y_out[gn] = __float2bfloat16_rn(acc[r] * __ldg(&sv[gn]));
            }
        } else {
            uint64_t t0 = (uint64_t)nb_g * (uint64_t)n_kblk;
            uint64_t t1 = t0 + (uint64_t)n_kblk - 1ull;
            int w_first    = (int)(((t0 + 1ull) * (uint64_t)num_workers - 1ull) / (uint64_t)total_work_tiles);
            int w_last     = (int)(((t1 + 1ull) * (uint64_t)num_workers - 1ull) / (uint64_t)total_work_tiles);
            int num_splits = w_last - w_first + 1;
            int slot       = worker - w_first;

            float* my_slot = sk_partials + ((size_t)nb_g * KRT_MAX_STREAMK_SPLITS + (size_t)slot) * BLK_N;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_LANE; ++r) my_slot[lane * ROWS_PER_LANE + r] = acc[r];
            __syncwarp();
            __threadfence();

            int is_last = 0;
            if (lane == 0) {
                int prev = atomicAdd(&sk_done[nb_g], 1);
                is_last = (prev == num_splits - 1) ? 1 : 0;
            }
            is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);

            if (is_last) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) {
                    int gn = n_base + r;
                    if (gn < N) {
                        float sum = 0.0f;
                        int local_r = lane * ROWS_PER_LANE + r;
                        for (int s = 0; s < num_splits; ++s) {
                            sum += sk_partials[((size_t)nb_g * KRT_MAX_STREAMK_SPLITS + (size_t)s) * BLK_N + local_r];
                        }
                        y_out[gn] = __float2bfloat16_rn(sum * __ldg(&sv[gn]));
                    }
                }
                __syncwarp();
                if (lane == 0) sk_done[nb_g] = 0;
            }
        }
    }
    krt_pdl_trigger_secondary();
}

// ==============================================================================
// 2C. R1 ZERO-LUT ZERO-SMEM BITPLANED 3-BIT + 4-BIT ESCAPE STREAM-K M=1 DECODE
// ==============================================================================
// RT_MODE == 3 (MODE_C_BP3E4): 100% bit-exact with MODE_A_G2 (b_raw == 0).
// Eliminates ALL Huffman serial dependencies, LUT lookups, and SMEM usage!
// 100% coalesced 128-byte bitplane loads + 6 CTAs/SM (24 warps/SM) -> bandwidth-bound!
struct KrtBp3MultiDesc {
    const uint8_t*  rt_buf[4];
    const uint32_t* tile_off_16b[4];
    const int32_t*  x_i8[4];
    const float*    x_sc[4];
    const float*    sv[4];
    __nv_bfloat16*  y_out[4];
    int N[4];
    int nb_cum[5];
    int n_proj;
};

template<int BLK_K>
__global__ void __launch_bounds__(128, 6)
k_krt_streamk_bp3e4_m1(
    KrtBp3MultiDesc desc,
    const uint32_t* __restrict__ info_mask_T,
    const uint32_t* __restrict__ dither_T,
    const uint16_t* __restrict__ prefix_popc_T,
    float*          __restrict__ sk_partials,
    int32_t*        __restrict__ sk_done,
    int n_kblk, int k0, int total_work_tiles, int num_workers
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int ROWS_PER_LANE = BLK_N / 32;
    constexpr int WORDS_PER_ROW = BLK_K / 32;

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int worker = blockIdx.x * 4 + warp;

    if (worker >= num_workers) return;
    const int w_begin = (int)(((uint64_t)worker * (uint64_t)total_work_tiles) / (uint64_t)num_workers);
    const int w_end   = (int)(((uint64_t)(worker + 1) * (uint64_t)total_work_tiles) / (uint64_t)num_workers);
    if (w_begin >= w_end) return;

    krt_pdl_wait_primary();

    const int nb_first = w_begin / n_kblk;
    const int nb_last  = (w_end - 1) / n_kblk;

    for (int nb_g = nb_first; nb_g <= nb_last; ++nb_g) {
        int pid = 0;
        #pragma unroll
        for (int p = 1; p < 4; ++p) {
            if (p < desc.n_proj && nb_g >= desc.nb_cum[p]) pid = p;
        }
        const int nb = nb_g - desc.nb_cum[pid];
        const int N  = desc.N[pid];
        const int kb_lo = max(0, w_begin - nb_g * n_kblk);
        const int kb_hi = min(n_kblk, w_end - nb_g * n_kblk);

        const uint8_t*  rt_buf       = desc.rt_buf[pid];
        const uint32_t* tile_off_16b = desc.tile_off_16b[pid];
        const int32_t*  x_i8_pack    = desc.x_i8[pid];
        const float*    x_blk_sc     = desc.x_sc[pid];
        const float*    sv           = desc.sv[pid];
        __nv_bfloat16*  y_out        = desc.y_out[pid];

        float acc[ROWS_PER_LANE];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_LANE; ++r) acc[r] = 0.0f;

        for (int kb_cur = kb_lo; kb_cur < kb_hi; ++kb_cur) {
            int t_id = nb * n_kblk + kb_cur;
            uint32_t o0 = __ldg(&tile_off_16b[t_id]);
            const uint8_t* g_tile = rt_buf + ((size_t)o0 << 4);

            const float combined_scale = __ldg(reinterpret_cast<const float*>(g_tile)) * __ldg(&x_blk_sc[kb_cur]);

            uint32_t lw = (uint32_t)__ldg(&g_tile[16 + lane]);
            uint32_t we = lw;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, we, off);
                if (lane >= off) we += prev;
            }
            uint32_t ws = we - lw;

            const uint32_t* g_pol = reinterpret_cast<const uint32_t*>(g_tile + 48);
            const uint32_t* g_bp  = g_pol + KRT_POLAR_U32_CNT;
            const uint32_t* g_esc = g_bp + (16u * 3u * 32u);

            uint32_t ps_w[16], neg_w[16];
            decode_polar_tile_warp_ldg(g_pol, info_mask_T, dither_T, prefix_popc_T, k0, lane, ps_w, neg_w);

            const int32_t* x_tile = x_i8_pack + (size_t)kb_cur * (size_t)(BLK_K >> 2);
            const int8_t*  x_bytes = reinterpret_cast<const int8_t*>(x_tile);
            LsbNib4Stream esc_bs;
            esc_bs.init(g_esc + ws);

            #pragma unroll
            for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                int32_t dot_lo  = 0;
                int32_t dot_esc = 0;
                #pragma unroll
                for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                    int w_idx = ri * WORDS_PER_ROW + wi;
                    uint32_t p0 = __ldg(&g_bp[(w_idx * 3 + 0) * 32 + lane]);
                    uint32_t p1 = __ldg(&g_bp[(w_idx * 3 + 1) * 32 + lane]);
                    uint32_t p2 = __ldg(&g_bp[(w_idx * 3 + 2) * 32 + lane]);
                    uint32_t pw = ps_w[w_idx];
                    uint32_t nw = neg_w[w_idx];

                    uint32_t s0 = p0, s1 = p1, s2 = p2, sp = pw, sn = nw;
                    #pragma unroll 1
                    for (int g = 0; g < 8; ++g) {
                        uint32_t pk = swar_bp3_4w(s0, s1, s2, sp, sn);
                        dot_lo = dp4a_s8s8((int32_t)pk, __ldg(&x_tile[wi * 8 + g]), dot_lo);
                        s0 >>= 4; s1 >>= 4; s2 >>= 4; sp >>= 4; sn >>= 4;
                    }
                    uint32_t em = p0 & p1 & p2;
                    while (em) {
                        int bit = __ffs(em) - 1;
                        em &= em - 1u;
                        int dq = esc_bs.read_esc_q() - 4;
                        if ((nw >> bit) & 1u) dq = -dq;
                        dot_esc += dq * (int)__ldg(&x_bytes[wi * 32 + bit]);
                    }
                }
                acc[ri] = fmaf((float)(dot_lo + (dot_esc << 3)), combined_scale, acc[ri]);
            }
        }

        const int n_base = nb * BLK_N + lane * ROWS_PER_LANE;
        if (kb_lo == 0 && kb_hi == n_kblk) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_LANE; ++r) {
                int gn = n_base + r;
                if (gn < N) y_out[gn] = __float2bfloat16_rn(acc[r] * __ldg(&sv[gn]));
            }
        } else {
            uint64_t t0 = (uint64_t)nb_g * (uint64_t)n_kblk;
            uint64_t t1 = t0 + (uint64_t)n_kblk - 1ull;
            int w_first    = (int)(((t0 + 1ull) * (uint64_t)num_workers - 1ull) / (uint64_t)total_work_tiles);
            int w_last     = (int)(((t1 + 1ull) * (uint64_t)num_workers - 1ull) / (uint64_t)total_work_tiles);
            int num_splits = w_last - w_first + 1;
            int slot       = worker - w_first;

            float* my_slot = sk_partials + ((size_t)nb_g * KRT_MAX_STREAMK_SPLITS + (size_t)slot) * BLK_N;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_LANE; ++r) my_slot[lane * ROWS_PER_LANE + r] = acc[r];
            __syncwarp();
            __threadfence();

            int is_last = 0;
            if (lane == 0) {
                int prev = atomicAdd(&sk_done[nb_g], 1);
                is_last = (prev == num_splits - 1) ? 1 : 0;
            }
            is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);

            if (is_last) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) {
                    int gn = n_base + r;
                    if (gn < N) {
                        float sum = 0.0f;
                        int local_r = lane * ROWS_PER_LANE + r;
                        for (int s = 0; s < num_splits; ++s) {
                            sum += sk_partials[((size_t)nb_g * KRT_MAX_STREAMK_SPLITS + (size_t)s) * BLK_N + local_r];
                        }
                        y_out[gn] = __float2bfloat16_rn(sum * __ldg(&sv[gn]));
                    }
                }
                __syncwarp();
                if (lane == 0) sk_done[nb_g] = 0;
            }
        }
    }
    krt_pdl_trigger_secondary();
}

// ==============================================================================
// 2D. R1 & R2-SPEC ULTRA-FAST MODE_D_NP4P1 (rt_mode == 4) & MODE_E_ZP4 (rt_mode == 5)
// ==============================================================================
// MODE_D_NP4P1 (v5 zero-stack, lockstep deferred escapes):
//   w = (4 * c4 + 2 * ps_pol) + 4 * dk_esc - 31 (max_diff == 0.0).
//   - Eliminates s_acc SMEM (scalar reg acc[ROWS_PER_LANE]), uses LDS.128 s_x4 + 2-stage __ldcs
//     uint4 software prefetch, and runs a 100% branchless dp4a hot loop!
//   - Overwrites consumed s_ps[warp][w_idx][lane] with packed em32 (Lean 4 Theorem 27), then
//     drains all tile escapes in a single warp-lockstep loop (~4.3x fewer warp iterations,
//     100% 128B-coalesced escape refills, 0 extra VRAM, 0 stack/spill, 64 KB L1 headroom!).
template<int BLK_K, bool FAST_PS>
__global__ void __launch_bounds__(128, 6)
k_krt_streamk_np4p1_m1(
    KrtBp3MultiDesc desc,
    const uint32_t* __restrict__ ps_fast_tbl,
    const uint32_t* __restrict__ info_mask_T,
    const uint32_t* __restrict__ dither_T,
    const uint16_t* __restrict__ prefix_popc_T,
    float*          __restrict__ sk_partials,
    int32_t*        __restrict__ sk_done,
    int n_kblk, int total_work_tiles, int num_workers, int sk_stride
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int ROWS_PER_LANE = BLK_N / 32;
    constexpr int WORDS_PER_ROW = BLK_K / 32;
    constexpr int K4_BLK = BLK_K >> 2;

    __shared__ uint32_t s_ps[4][16][32];
    __shared__ alignas(16) int32_t s_x[4][K4_BLK];
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int worker = blockIdx.x * 4 + warp;

    if (worker >= num_workers) return;
    const int w_begin = (int)(((uint64_t)worker * (uint64_t)total_work_tiles) / (uint64_t)num_workers);
    const int w_end   = (int)(((uint64_t)(worker + 1) * (uint64_t)total_work_tiles) / (uint64_t)num_workers);
    if (w_begin >= w_end) return;

    int32_t*      s_xw = s_x[warp];
    const int4*   s_x4 = reinterpret_cast<const int4*>(s_xw);
    const int8_t* s_xb = reinterpret_cast<const int8_t*>(s_xw);

    krt_pdl_wait_primary();

    const int nb_first = w_begin / n_kblk;
    const int nb_last  = (w_end - 1) / n_kblk;

    for (int nb_g = nb_first; nb_g <= nb_last; ++nb_g) {
        int pid = 0;
        #pragma unroll
        for (int p = 1; p < 4; ++p) {
            if (p < desc.n_proj && nb_g >= desc.nb_cum[p]) pid = p;
        }
        const int nb = nb_g - desc.nb_cum[pid];
        const int N  = desc.N[pid];
        const int kb_lo = max(0, w_begin - nb_g * n_kblk);
        const int kb_hi = min(n_kblk, w_end - nb_g * n_kblk);

        const uint8_t*  rt_buf       = desc.rt_buf[pid];
        const uint32_t* tile_off_16b = desc.tile_off_16b[pid];
        const int32_t*  x_i8_pack    = desc.x_i8[pid];
        const float*    x_blk_sc     = desc.x_sc[pid];
        const float*    sv           = desc.sv[pid];
        __nv_bfloat16*  y_out        = desc.y_out[pid];

        float acc[ROWS_PER_LANE];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_LANE; ++r) acc[r] = 0.0f;

        for (int kb_cur = kb_lo; kb_cur < kb_hi; ++kb_cur) {
            int t_id = nb * n_kblk + kb_cur;
            uint32_t o0 = __ldg(&tile_off_16b[t_id]);
            const uint8_t* g_tile = rt_buf + ((size_t)o0 << 4);

            const float combined_scale = __ldg(reinterpret_cast<const float*>(g_tile)) * __ldg(&x_blk_sc[kb_cur]);

            // Stage x_tile [K4_BLK] into SMEM once per warp & compute x_sum via warp shuffle
            const int32_t* x_tile = x_i8_pack + (size_t)kb_cur * (size_t)K4_BLK;
            int32_t x_part = 0;
            if (lane < K4_BLK) {
                int32_t xv = __ldg(&x_tile[lane]);
                s_xw[lane] = xv;
                x_part = dp4a_s8s8(0x01010101, xv, 0);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) x_part += __shfl_xor_sync(0xFFFFFFFFu, x_part, off);
            const int32_t bias_term = -31 * x_part;

            const uint32_t* g_pol = reinterpret_cast<const uint32_t*>(g_tile + 16);
            const uint4*    g_nib = reinterpret_cast<const uint4*>(g_pol + KRT_POLAR_PS_U32_CNT);
            const uint32_t* g_esc = reinterpret_cast<const uint32_t*>(g_nib + 16u * 32u);

            {
                uint32_t ps_w[16];
                decode_polar_ps_only_warp_ldg<FAST_PS>(g_pol, ps_fast_tbl, info_mask_T, dither_T, prefix_popc_T, lane, ps_w);
                #pragma unroll
                for (int i = 0; i < 16; ++i) s_ps[warp][i][lane] = ps_w[i];
            }

            // Phase 2: 100% branchless dp4a hot loop with 2-stage __ldcs uint4 prefetch + LDS.128 x loads
            // Also preload first warp-coalesced escape word to hide DRAM latency behind dp4a!
            const bool tile_has_esc = (__ldg(reinterpret_cast<const uint16_t*>(g_tile + 6)) != 0u);
            uint32_t esc_w0 = tile_has_esc ? __ldg(g_esc + lane) : 0u;
            uint32_t any_esc = 0u;
            uint4 q_cur = __ldcs(&g_nib[lane]);
            #pragma unroll 1
            for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                int32_t dot_lo = bias_term;
                #pragma unroll 1
                for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                    const int w_idx = ri * WORDS_PER_ROW + wi;
                    uint4 q_nxt;
                    if (w_idx + 1 < 16) q_nxt = __ldcs(&g_nib[(w_idx + 1) * 32 + lane]);
                    uint32_t pw = s_ps[warp][w_idx][lane];
                    int4 xv0 = s_x4[wi * 2 + 0];
                    int4 xv1 = s_x4[wi * 2 + 1];
                    auto step_lo = [&] __device__ (uint32_t pk, int32_t x0, int32_t x1) -> uint32_t {
                        uint32_t lo = ((pk << 2) & 0x3C3C3C3Cu) | swar_spread_ps4_alu(pw);
                        uint32_t hi = ((pk >> 2) & 0x3C3C3C3Cu) | swar_spread_ps4_alu(pw >> 4);
                        pw >>= 8;
                        dot_lo = dp4a_s8s8((int32_t)lo, x0, dot_lo);
                        dot_lo = dp4a_s8s8((int32_t)hi, x1, dot_lo);
                        return swar_pack_em8_u32(pk);
                    };
                    uint32_t em32 = step_lo(q_cur.x, xv0.x, xv0.y);
                    em32 |= step_lo(q_cur.y, xv0.z, xv0.w) << 8;
                    em32 |= step_lo(q_cur.z, xv1.x, xv1.y) << 16;
                    em32 |= step_lo(q_cur.w, xv1.z, xv1.w) << 24;
                    s_ps[warp][w_idx][lane] = em32;
                    any_esc |= em32;
                    if (w_idx + 1 < 16) q_cur = q_nxt;
                }
                #pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) {
                    if (r == ri) acc[r] = fmaf((float)dot_lo, combined_scale, acc[r]);
                }
            }

            // Phase 3: Single warp-lockstep tile-wide escape drain (zero divergence inside dp4a!)
            if (tile_has_esc && __any_sync(0xFFFFFFFFu, any_esc != 0u)) {
                WarpStridedNib4Stream esc_bs;
                esc_bs.init_preloaded(g_esc + lane + 32, esc_w0);
                int32_t dot_esc[ROWS_PER_LANE];
                #pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) dot_esc[r] = 0;

                int w_cur = 0;
                uint32_t cur_em = s_ps[warp][0][lane];
                while (cur_em == 0u && ++w_cur < 16) cur_em = s_ps[warp][w_cur][lane];

                while (cur_em != 0u) {
                    int bit = __ffs(cur_em) - 1;
                    cur_em &= cur_em - 1u;
                    int ri_e = (BLK_K == 128) ? (w_cur >> 2) : (w_cur >> 1);
                    int wi_e = (BLK_K == 128) ? (w_cur & 3)  : (w_cur & 1);
                    int w_off = (bit & 24) | ((bit & 1) << 2) | ((bit & 6) >> 1);
                    int prod = esc_bs.read_esc_dk_np4() * (int)s_xb[wi_e * 32 + w_off];
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_LANE; ++r) {
                        if (r == ri_e) dot_esc[r] += prod;
                    }
                    while (cur_em == 0u && ++w_cur < 16) cur_em = s_ps[warp][w_cur][lane];
                }

                const float esc_scale = combined_scale * 4.0f;
                #pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) {
                    acc[r] = fmaf((float)dot_esc[r], esc_scale, acc[r]);
                }
            }
        }

        const int n_base = nb * BLK_N + lane * ROWS_PER_LANE;
        if (kb_lo == 0 && kb_hi == n_kblk) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_LANE; ++r) {
                int gn = n_base + r;
                if (gn < N) y_out[gn] = __float2bfloat16_rn(acc[r] * __ldg(&sv[gn]));
            }
        } else {
            uint64_t t0 = (uint64_t)nb_g * (uint64_t)n_kblk;
            uint64_t t1 = t0 + (uint64_t)n_kblk - 1ull;
            int w_first    = (int)(((t0 + 1ull) * (uint64_t)num_workers - 1ull) / (uint64_t)total_work_tiles);
            int w_last     = (int)(((t1 + 1ull) * (uint64_t)num_workers - 1ull) / (uint64_t)total_work_tiles);
            int num_splits = w_last - w_first + 1;
            int slot       = worker - w_first;

            float* my_slot = sk_partials + ((size_t)nb_g * (size_t)sk_stride + (size_t)slot) * BLK_N;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_LANE; ++r) my_slot[lane * ROWS_PER_LANE + r] = acc[r];
            __syncwarp();
            __threadfence();

            int is_last = 0;
            if (lane == 0) {
                int prev = atomicAdd(&sk_done[nb_g], 1);
                is_last = (prev == num_splits - 1) ? 1 : 0;
            }
            is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);

            if (is_last) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) {
                    int gn = n_base + r;
                    if (gn < N) {
                        float sum = 0.0f;
                        int local_r = lane * ROWS_PER_LANE + r;
                        for (int s = 0; s < num_splits; ++s) {
                            sum += sk_partials[((size_t)nb_g * (size_t)sk_stride + (size_t)s) * BLK_N + local_r];
                        }
                        y_out[gn] = __float2bfloat16_rn(sum * __ldg(&sv[gn]));
                    }
                }
                __syncwarp();
                if (lane == 0) sk_done[nb_g] = 0;
            }
        }
    }
    krt_pdl_trigger_secondary();
}

// Fused On-the-Fly Tensor Core mma.m16n8k32.s8 Speculative Verify Stream-K (M = 2..16, MB in {8, 16}):
// v5 Zero-SMEM-Acc + Branchless TC + Deferred Lockstep Escapes:
//   - Eliminates s_facc_all (16-32 KB SMEM -> 0 B for BLK_K=128 or MB=8) -> 4 CTAs/SM (16 warps/SM) + L1!
//   - Pads s_x[4][MB][K4_BLK+4] for 0-way bank conflicts on mma a[0..3] loads.
//   - Splits W = W_base + 4*dW_esc (exact integer identity): Phase 2 runs 100% branchless mma with
//     2-stage __ldcs uint4 prefetch + esc_w0 preload; Phase 3 drains escapes in lockstep via idle s_w!
template<int BLK_K, int MB, bool FAST_PS>
__global__ void __launch_bounds__(128, (BLK_K == 128 && MB <= 8) ? 4 : (((BLK_K == 128) || (MB <= 8)) ? 3 : 1))
k_krt_streamk_np4p1_tc_mbatch(
    KrtBp3MultiDesc desc,
    const uint32_t* __restrict__ ps_fast_tbl,
    const uint32_t* __restrict__ info_mask_T,
    const uint32_t* __restrict__ dither_T,
    const uint16_t* __restrict__ prefix_popc_T,
    float*          __restrict__ sk_partials,
    int32_t*        __restrict__ sk_done,
    int M, int n_kblk, int total_work_tiles, int num_workers, int sk_stride
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int ROWS_PER_LANE = BLK_N / 32;
    constexpr int WORDS_PER_ROW = BLK_K / 32;
    constexpr int K4_BLK = BLK_K >> 2;
    constexpr int SX_STRIDE = K4_BLK + 4; // +4 padding -> exact 0-way bank conflict for (g_id, t_id)!
    constexpr bool USE_REG_FACC = (BLK_K == 128) || (MB == 8);
    constexpr int FACC_N = (MB == 16) ? 4 : 2;

    __shared__ uint32_t s_ps[4][16][32];
    __shared__ int32_t  s_x[4][MB][SX_STRIDE];
    __shared__ int32_t  s_w[4][32][9];
    __shared__ float    s_scm[4][MB];
    extern __shared__ float s_facc_all[]; // used only when !USE_REG_FACC (BLK_K=64, MB=16)

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g_id   = lane >> 2;
    const int t_id   = lane & 3;
    const int worker = blockIdx.x * 4 + warp;
    if (worker >= num_workers) return;

    const int w_begin = (int)(((uint64_t)worker * (uint64_t)total_work_tiles) / (uint64_t)num_workers);
    const int w_end   = (int)(((uint64_t)(worker + 1) * (uint64_t)total_work_tiles) / (uint64_t)num_workers);
    if (w_begin >= w_end) return;

    float* s_facc_w = USE_REG_FACC ? nullptr : (s_facc_all + (size_t)warp * ((size_t)MB * BLK_N));
    const int K4_tot = n_kblk * K4_BLK;

    krt_pdl_wait_primary();

    const int nb_first = w_begin / n_kblk;
    const int nb_last  = (w_end - 1) / n_kblk;

    for (int nb_g = nb_first; nb_g <= nb_last; ++nb_g) {
        int pid = 0;
        #pragma unroll
        for (int p = 1; p < 4; ++p) {
            if (p < desc.n_proj && nb_g >= desc.nb_cum[p]) pid = p;
        }
        const int nb = nb_g - desc.nb_cum[pid];
        const int N  = desc.N[pid];
        const int kb_lo = max(0, w_begin - nb_g * n_kblk);
        const int kb_hi = min(n_kblk, w_end - nb_g * n_kblk);

        const uint8_t*  rt_buf       = desc.rt_buf[pid];
        const uint32_t* tile_off_16b = desc.tile_off_16b[pid];
        const int32_t*  x_i8_pack    = desc.x_i8[pid];
        const float*    x_blk_sc     = desc.x_sc[pid];
        const float*    sv           = desc.sv[pid];
        __nv_bfloat16*  y_out        = desc.y_out[pid];

        float facc[USE_REG_FACC ? ROWS_PER_LANE : 1][USE_REG_FACC ? 4 : 1][USE_REG_FACC ? FACC_N : 1];
        if constexpr (USE_REG_FACC) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_LANE; ++r)
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    #pragma unroll
                    for (int k = 0; k < FACC_N; ++k) facc[r][nt][k] = 0.0f;
        } else {
            for (int idx = lane; idx < MB * BLK_N; idx += 32) s_facc_w[idx] = 0.0f;
            __syncwarp();
        }

        for (int kb_cur = kb_lo; kb_cur < kb_hi; ++kb_cur) {
            int t_id_g = nb * n_kblk + kb_cur;
            uint32_t o0 = __ldg(&tile_off_16b[t_id_g]);
            const uint8_t* g_tile = rt_buf + ((size_t)o0 << 4);
            const float tile_scale = __ldg(reinterpret_cast<const float*>(g_tile));
            const bool tile_has_esc = (__ldg(reinterpret_cast<const uint16_t*>(g_tile + 6)) != 0u);

            for (int idx = lane; idx < MB * K4_BLK; idx += 32) {
                int m = idx / K4_BLK;
                int j = idx - m * K4_BLK;
                s_x[warp][m][j] = (m < M) ? __ldg(&x_i8_pack[(size_t)m * (size_t)K4_tot + (size_t)kb_cur * K4_BLK + j]) : 0;
            }
            if (lane < MB) {
                s_scm[warp][lane] = (lane < M) ? (tile_scale * __ldg(&x_blk_sc[(size_t)lane * (size_t)n_kblk + kb_cur])) : 0.0f;
            }
            __syncwarp();

            const uint32_t* g_pol = reinterpret_cast<const uint32_t*>(g_tile + 16);
            const uint4*    g_nib = reinterpret_cast<const uint4*>(g_pol + KRT_POLAR_PS_U32_CNT);
            const uint32_t* g_esc = reinterpret_cast<const uint32_t*>(g_nib + 16u * 32u);

            {
                uint32_t ps_w[16];
                decode_polar_ps_only_warp_ldg<FAST_PS>(g_pol, ps_fast_tbl, info_mask_T, dither_T, prefix_popc_T, lane, ps_w);
                #pragma unroll
                for (int i = 0; i < 16; ++i) s_ps[warp][i][lane] = ps_w[i];
            }

            // Preload first warp-coalesced escape word & first uint4 nibble behind Phase 2 MMA!
            uint32_t esc_w0 = tile_has_esc ? __ldg(g_esc + lane) : 0u;
            uint32_t any_esc = 0u;
            uint4 q_cur = __ldcs(&g_nib[lane]);

            const float sc0 = s_scm[warp][g_id];
            const float sc1 = (MB == 16) ? s_scm[warp][g_id + 8] : 0.0f;

            // Phase 2: 100% branchless Tensor Core mma.m16n8k32.s8 on W_base (0 escape branches, 0 byte SMEM RMW!)
            #pragma unroll 1
            for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                int32_t iacc[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) iacc[nt][0] = iacc[nt][1] = iacc[nt][2] = iacc[nt][3] = 0;

                #pragma unroll 1
                for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                    const int w_idx = ri * WORDS_PER_ROW + wi;
                    uint4 q_nxt;
                    if (w_idx + 1 < 16) q_nxt = __ldcs(&g_nib[(w_idx + 1) * 32 + lane]);
                    uint32_t pw = s_ps[warp][w_idx][lane];
                    uint32_t* dst_w = reinterpret_cast<uint32_t*>(s_w[warp][lane]);
                    auto dec_base_tc = [&] __device__ (uint32_t pk, int j) -> uint32_t {
                        uint32_t lo = ((pk << 2) & 0x3C3C3C3Cu) | swar_spread_ps4_alu(pw);
                        uint32_t hi = ((pk >> 2) & 0x3C3C3C3Cu) | swar_spread_ps4_alu(pw >> 4);
                        pw >>= 8;
                        dst_w[j * 2 + 0] = (lo + 0x61616161u) ^ 0x80808080u;
                        dst_w[j * 2 + 1] = (hi + 0x61616161u) ^ 0x80808080u;
                        return swar_pack_em8_u32(pk);
                    };
                    uint32_t em32 = dec_base_tc(q_cur.x, 0);
                    em32 |= dec_base_tc(q_cur.y, 1) << 8;
                    em32 |= dec_base_tc(q_cur.z, 2) << 16;
                    em32 |= dec_base_tc(q_cur.w, 3) << 24;
                    s_ps[warp][w_idx][lane] = em32;
                    any_esc |= em32;
                    if (w_idx + 1 < 16) q_cur = q_nxt;
                    __syncwarp();

                    const int x_off = wi * 8;
                    uint32_t a[4];
                    a[0] = (uint32_t)s_x[warp][g_id][x_off + t_id];
                    a[2] = (uint32_t)s_x[warp][g_id][x_off + t_id + 4];
                    if constexpr (MB == 16) {
                        a[1] = (uint32_t)s_x[warp][g_id + 8][x_off + t_id];
                        a[3] = (uint32_t)s_x[warp][g_id + 8][x_off + t_id + 4];
                    } else {
                        a[1] = 0u;
                        a[3] = 0u;
                    }
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        uint32_t b[2];
                        b[0] = (uint32_t)s_w[warp][nt * 8 + g_id][t_id];
                        b[1] = (uint32_t)s_w[warp][nt * 8 + g_id][t_id + 4];
                        mma_m16n8k32_s8(iacc[nt], a, b, iacc[nt]);
                    }
                    __syncwarp();
                }

                if constexpr (USE_REG_FACC) {
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_LANE; ++r) {
                        if (r == ri) {
                            #pragma unroll
                            for (int nt = 0; nt < 4; ++nt) {
                                facc[r][nt][0] = fmaf((float)iacc[nt][0], sc0, facc[r][nt][0]);
                                facc[r][nt][1] = fmaf((float)iacc[nt][1], sc0, facc[r][nt][1]);
                                if constexpr (MB == 16) {
                                    facc[r][nt][2] = fmaf((float)iacc[nt][2], sc1, facc[r][nt][2]);
                                    facc[r][nt][3] = fmaf((float)iacc[nt][3], sc1, facc[r][nt][3]);
                                }
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        int l0 = nt * 8 + t_id * 2 + 0;
                        int l1 = nt * 8 + t_id * 2 + 1;
                        int r0 = l0 * ROWS_PER_LANE + ri;
                        int r1 = l1 * ROWS_PER_LANE + ri;
                        s_facc_w[g_id * BLK_N + r0] = fmaf((float)iacc[nt][0], sc0, s_facc_w[g_id * BLK_N + r0]);
                        s_facc_w[g_id * BLK_N + r1] = fmaf((float)iacc[nt][1], sc0, s_facc_w[g_id * BLK_N + r1]);
                        if constexpr (MB == 16) {
                            s_facc_w[(g_id + 8) * BLK_N + r0] = fmaf((float)iacc[nt][2], sc1, s_facc_w[(g_id + 8) * BLK_N + r0]);
                            s_facc_w[(g_id + 8) * BLK_N + r1] = fmaf((float)iacc[nt][3], sc1, s_facc_w[(g_id + 8) * BLK_N + r1]);
                        }
                    }
                }
            }

            // Phase 3: Deferred lockstep escape drain (4 * X * dW_esc^T), transposed via idle s_w[warp][32][9]!
            if (tile_has_esc && __any_sync(0xFFFFFFFFu, any_esc != 0u)) {
                WarpStridedNib4Stream esc_bs;
                esc_bs.init_preloaded(g_esc + lane + 32, esc_w0);
                const float esc_sc0 = sc0 * 4.0f;
                const float esc_sc1 = sc1 * 4.0f;

                #pragma unroll 1
                for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                    int32_t de[MB];
                    #pragma unroll
                    for (int m = 0; m < MB; ++m) de[m] = 0;

                    int wi_c = 0;
                    uint32_t cur_em = s_ps[warp][ri * WORDS_PER_ROW][lane];
                    while (cur_em == 0u && ++wi_c < WORDS_PER_ROW) {
                        cur_em = s_ps[warp][ri * WORDS_PER_ROW + wi_c][lane];
                    }
                    uint32_t has_ri = __any_sync(0xFFFFFFFFu, cur_em != 0u);
                    if (!has_ri) continue;

                    while (cur_em != 0u) {
                        int bit = __ffs(cur_em) - 1;
                        cur_em &= cur_em - 1u;
                        int w_off = (bit & 24) | ((bit & 1) << 2) | ((bit & 6) >> 1);
                        int k_pos = wi_c * 32 + w_off;
                        int dk = esc_bs.read_esc_dk_np4();
                        #pragma unroll
                        for (int m = 0; m < MB; ++m) {
                            if (m < M) {
                                const int8_t* xbm = reinterpret_cast<const int8_t*>(s_x[warp][m]);
                                de[m] += dk * (int)xbm[k_pos];
                            }
                        }
                        while (cur_em == 0u && ++wi_c < WORDS_PER_ROW) {
                            cur_em = s_ps[warp][ri * WORDS_PER_ROW + wi_c][lane];
                        }
                    }

                    // Transpose de[0..7] via idle s_w[warp][lane][0..7] -> MMA fragment owners (0 bank conflicts!)
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) s_w[warp][lane][m] = de[m];
                    __syncwarp();
                    if constexpr (USE_REG_FACC) {
                        #pragma unroll
                        for (int r = 0; r < ROWS_PER_LANE; ++r) {
                            if (r == ri) {
                                #pragma unroll
                                for (int nt = 0; nt < 4; ++nt) {
                                    int l0 = nt * 8 + t_id * 2 + 0;
                                    int l1 = nt * 8 + t_id * 2 + 1;
                                    facc[r][nt][0] = fmaf((float)s_w[warp][l0][g_id], esc_sc0, facc[r][nt][0]);
                                    facc[r][nt][1] = fmaf((float)s_w[warp][l1][g_id], esc_sc0, facc[r][nt][1]);
                                }
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            int l0 = nt * 8 + t_id * 2 + 0;
                            int l1 = nt * 8 + t_id * 2 + 1;
                            int r0 = l0 * ROWS_PER_LANE + ri;
                            int r1 = l1 * ROWS_PER_LANE + ri;
                            s_facc_w[g_id * BLK_N + r0] = fmaf((float)s_w[warp][l0][g_id], esc_sc0, s_facc_w[g_id * BLK_N + r0]);
                            s_facc_w[g_id * BLK_N + r1] = fmaf((float)s_w[warp][l1][g_id], esc_sc0, s_facc_w[g_id * BLK_N + r1]);
                        }
                    }
                    __syncwarp();

                    if constexpr (MB == 16) {
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) s_w[warp][lane][m] = de[m + 8];
                        __syncwarp();
                        if constexpr (USE_REG_FACC) {
                            #pragma unroll
                            for (int r = 0; r < ROWS_PER_LANE; ++r) {
                                if (r == ri) {
                                    #pragma unroll
                                    for (int nt = 0; nt < 4; ++nt) {
                                        int l0 = nt * 8 + t_id * 2 + 0;
                                        int l1 = nt * 8 + t_id * 2 + 1;
                                        facc[r][nt][2] = fmaf((float)s_w[warp][l0][g_id], esc_sc1, facc[r][nt][2]);
                                        facc[r][nt][3] = fmaf((float)s_w[warp][l1][g_id], esc_sc1, facc[r][nt][3]);
                                    }
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int nt = 0; nt < 4; ++nt) {
                                int l0 = nt * 8 + t_id * 2 + 0;
                                int l1 = nt * 8 + t_id * 2 + 1;
                                int r0 = l0 * ROWS_PER_LANE + ri;
                                int r1 = l1 * ROWS_PER_LANE + ri;
                                s_facc_w[(g_id + 8) * BLK_N + r0] = fmaf((float)s_w[warp][l0][g_id], esc_sc1, s_facc_w[(g_id + 8) * BLK_N + r0]);
                                s_facc_w[(g_id + 8) * BLK_N + r1] = fmaf((float)s_w[warp][l1][g_id], esc_sc1, s_facc_w[(g_id + 8) * BLK_N + r1]);
                            }
                        }
                        __syncwarp();
                    }
                }
            }
        }
        __syncwarp();

        if (kb_lo == 0 && kb_hi == n_kblk) {
            if constexpr (USE_REG_FACC) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        int r0 = (nt * 8 + t_id * 2 + 0) * ROWS_PER_LANE + r;
                        int r1 = (nt * 8 + t_id * 2 + 1) * ROWS_PER_LANE + r;
                        int gn0 = nb * BLK_N + r0;
                        int gn1 = nb * BLK_N + r1;
                        if (gn0 < N) {
                            float sv0 = __ldg(&sv[gn0]);
                            if (g_id < M) y_out[(size_t)g_id * (size_t)N + (size_t)gn0] = __float2bfloat16_rn(facc[r][nt][0] * sv0);
                            if constexpr (MB == 16) {
                                if (g_id + 8 < M) y_out[(size_t)(g_id + 8) * (size_t)N + (size_t)gn0] = __float2bfloat16_rn(facc[r][nt][2] * sv0);
                            }
                        }
                        if (gn1 < N) {
                            float sv1 = __ldg(&sv[gn1]);
                            if (g_id < M) y_out[(size_t)g_id * (size_t)N + (size_t)gn1] = __float2bfloat16_rn(facc[r][nt][1] * sv1);
                            if constexpr (MB == 16) {
                                if (g_id + 8 < M) y_out[(size_t)(g_id + 8) * (size_t)N + (size_t)gn1] = __float2bfloat16_rn(facc[r][nt][3] * sv1);
                            }
                        }
                    }
                }
            } else {
                for (int r = lane; r < BLK_N; r += 32) {
                    int gn = nb * BLK_N + r;
                    if (gn < N) {
                        float sv_g = __ldg(&sv[gn]);
                        for (int m = 0; m < M; ++m) {
                            y_out[(size_t)m * (size_t)N + (size_t)gn] =
                                __float2bfloat16_rn(s_facc_w[m * BLK_N + r] * sv_g);
                        }
                    }
                }
            }
        } else {
            uint64_t t0 = (uint64_t)nb_g * (uint64_t)n_kblk;
            uint64_t t1 = t0 + (uint64_t)n_kblk - 1ull;
            int w_first    = (int)(((t0 + 1ull) * (uint64_t)num_workers - 1ull) / (uint64_t)total_work_tiles);
            int w_last     = (int)(((t1 + 1ull) * (uint64_t)num_workers - 1ull) / (uint64_t)total_work_tiles);
            int num_splits = w_last - w_first + 1;
            int slot       = worker - w_first;

            float* my_slot = sk_partials + (((size_t)nb_g * (size_t)sk_stride + (size_t)slot) * (size_t)MB) * BLK_N;
            if constexpr (USE_REG_FACC) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        int r0 = (nt * 8 + t_id * 2 + 0) * ROWS_PER_LANE + r;
                        int r1 = (nt * 8 + t_id * 2 + 1) * ROWS_PER_LANE + r;
                        if (g_id < M) {
                            my_slot[(size_t)g_id * BLK_N + r0] = facc[r][nt][0];
                            my_slot[(size_t)g_id * BLK_N + r1] = facc[r][nt][1];
                        }
                        if constexpr (MB == 16) {
                            if (g_id + 8 < M) {
                                my_slot[(size_t)(g_id + 8) * BLK_N + r0] = facc[r][nt][2];
                                my_slot[(size_t)(g_id + 8) * BLK_N + r1] = facc[r][nt][3];
                            }
                        }
                    }
                }
            } else {
                for (int m = 0; m < M; ++m) {
                    float* dst_m = my_slot + (size_t)m * BLK_N;
                    for (int r = lane; r < BLK_N; r += 32) dst_m[r] = s_facc_w[m * BLK_N + r];
                }
            }
            __syncwarp();
            __threadfence();

            int is_last = 0;
            if (lane == 0) {
                int prev = atomicAdd(&sk_done[nb_g], 1);
                is_last = (prev == num_splits - 1) ? 1 : 0;
            }
            is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);

            if (is_last) {
                for (int r = lane; r < BLK_N; r += 32) {
                    int gn = nb * BLK_N + r;
                    if (gn < N) {
                        float sv_g = __ldg(&sv[gn]);
                        for (int m = 0; m < M; ++m) {
                            float sum = 0.0f;
                            for (int s = 0; s < num_splits; ++s) {
                                sum += sk_partials[((((size_t)nb_g * (size_t)sk_stride + (size_t)s) * (size_t)MB + (size_t)m) * BLK_N) + r];
                            }
                            y_out[(size_t)m * (size_t)N + (size_t)gn] = __float2bfloat16_rn(sum * sv_g);
                        }
                    }
                }
                __syncwarp();
                if (lane == 0) sk_done[nb_g] = 0;
            }
        }
    }
    krt_pdl_trigger_secondary();
}

// Legacy scalar fallback retained for reference; dispatch routes M=2..16 to k_krt_streamk_np4p1_tc_mbatch
template<int BLK_K, int MB, bool FAST_PS>
__global__ void __launch_bounds__(128, (MB <= 8) ? 4 : 2)
k_krt_streamk_np4p1_mbatch(
    KrtBp3MultiDesc desc,
    const uint32_t* __restrict__ ps_fast_tbl,
    const uint32_t* __restrict__ info_mask_T,
    const uint32_t* __restrict__ dither_T,
    const uint16_t* __restrict__ prefix_popc_T,
    float*          __restrict__ sk_partials,
    int32_t*        __restrict__ sk_done,
    int M, int n_kblk, int total_work_tiles, int num_workers, int sk_stride
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int ROWS_PER_LANE = BLK_N / 32;
    constexpr int WORDS_PER_ROW = BLK_K / 32;
    constexpr int K4_BLK = BLK_K >> 2;

    __shared__ uint32_t s_ps[4][16][32];
    __shared__ int32_t  s_x[4][MB][K4_BLK];
    __shared__ float    s_scm[4][MB];
    __shared__ int32_t  s_biasm[4][MB];
    extern __shared__ float s_acc_all[]; // [4, ROWS_PER_LANE, MB, 32]
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int worker = blockIdx.x * 4 + warp;
    if (worker >= num_workers) return;

    const int w_begin = (int)(((uint64_t)worker * (uint64_t)total_work_tiles) / (uint64_t)num_workers);
    const int w_end   = (int)(((uint64_t)(worker + 1) * (uint64_t)total_work_tiles) / (uint64_t)num_workers);
    if (w_begin >= w_end) return;

    float* s_acc_w = s_acc_all + (size_t)warp * (ROWS_PER_LANE * MB * 32);
    const int K4_tot = n_kblk * K4_BLK;

    krt_pdl_wait_primary();

    const int nb_first = w_begin / n_kblk;
    const int nb_last  = (w_end - 1) / n_kblk;

    for (int nb_g = nb_first; nb_g <= nb_last; ++nb_g) {
        int pid = 0;
        #pragma unroll
        for (int p = 1; p < 4; ++p) {
            if (p < desc.n_proj && nb_g >= desc.nb_cum[p]) pid = p;
        }
        const int nb = nb_g - desc.nb_cum[pid];
        const int N  = desc.N[pid];
        const int kb_lo = max(0, w_begin - nb_g * n_kblk);
        const int kb_hi = min(n_kblk, w_end - nb_g * n_kblk);

        const uint8_t*  rt_buf       = desc.rt_buf[pid];
        const uint32_t* tile_off_16b = desc.tile_off_16b[pid];
        const int32_t*  x_i8_pack    = desc.x_i8[pid];
        const float*    x_blk_sc     = desc.x_sc[pid];
        const float*    sv           = desc.sv[pid];
        __nv_bfloat16*  y_out        = desc.y_out[pid];

        #pragma unroll 1
        for (int r = 0; r < ROWS_PER_LANE; ++r) {
            #pragma unroll
            for (int m = 0; m < MB; ++m) s_acc_w[(r * MB + m) * 32 + lane] = 0.0f;
        }

        for (int kb_cur = kb_lo; kb_cur < kb_hi; ++kb_cur) {
            int t_id = nb * n_kblk + kb_cur;
            uint32_t o0 = __ldg(&tile_off_16b[t_id]);
            const uint8_t* g_tile = rt_buf + ((size_t)o0 << 4);
            const float tile_scale = __ldg(reinterpret_cast<const float*>(g_tile));
            const bool has_esc = (__ldg(reinterpret_cast<const uint16_t*>(g_tile + 6)) != 0u);

            // Stage x_tile [M, K4_BLK] into SMEM + warp-uniform s_scm/s_biasm (0 stack!)
            #pragma unroll 1
            for (int m = 0; m < MB; ++m) {
                if (m < M) {
                    const int32_t* xt = x_i8_pack + (size_t)m * (size_t)K4_tot + (size_t)kb_cur * (size_t)K4_BLK;
                    int32_t xp = 0;
                    if (lane < K4_BLK) {
                        int32_t xv = __ldg(&xt[lane]);
                        s_x[warp][m][lane] = xv;
                        xp = dp4a_s8s8(0x01010101, xv, 0);
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) xp += __shfl_xor_sync(0xFFFFFFFFu, xp, off);
                    if (lane == 0) {
                        s_scm[warp][m]   = tile_scale * __ldg(&x_blk_sc[(size_t)m * (size_t)n_kblk + kb_cur]);
                        s_biasm[warp][m] = -31 * xp;
                    }
                } else if (lane == 0) {
                    s_scm[warp][m]   = 0.0f;
                    s_biasm[warp][m] = 0;
                }
            }
            __syncwarp();

            const uint32_t* g_pol = reinterpret_cast<const uint32_t*>(g_tile + 16);
            const uint4*    g_nib = reinterpret_cast<const uint4*>(g_pol + KRT_POLAR_PS_U32_CNT);
            const uint32_t* g_esc = reinterpret_cast<const uint32_t*>(g_nib + 16u * 32u);

            {
                uint32_t ps_w[16];
                decode_polar_ps_only_warp_ldg<FAST_PS>(g_pol, ps_fast_tbl, info_mask_T, dither_T, prefix_popc_T, lane, ps_w);
                #pragma unroll
                for (int i = 0; i < 16; ++i) s_ps[warp][i][lane] = ps_w[i];
            }

            WarpStridedNib4Stream esc_bs;
            if (has_esc) esc_bs.init(g_esc + lane);

            #pragma unroll 1
            for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                int32_t dot_lo[MB];
                int32_t dot_esc[MB];
                #pragma unroll
                for (int m = 0; m < MB; ++m) { dot_lo[m] = s_biasm[warp][m]; dot_esc[m] = 0; }

                #pragma unroll 1
                for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                    int w_idx = ri * WORDS_PER_ROW + wi;
                    uint4 q = __ldg(&g_nib[w_idx * 32 + lane]);
                    uint32_t pw = s_ps[warp][w_idx][lane];
                    auto step_mb = [&] __device__ (uint32_t pk, int j) {
                        uint32_t lo = ((pk & 0x0F0F0F0Fu) << 2) | swar_spread_ps4_alu(pw);
                        uint32_t hi = (((pk >> 4) & 0x0F0F0F0Fu) << 2) | swar_spread_ps4_alu(pw >> 4);
                        pw >>= 8;
                        int x_off = wi * 8 + j * 2;
                        #pragma unroll
                        for (int m = 0; m < MB; ++m) {
                            dot_lo[m] = dp4a_s8s8((int32_t)lo, s_x[warp][m][x_off + 0], dot_lo[m]);
                            dot_lo[m] = dp4a_s8s8((int32_t)hi, s_x[warp][m][x_off + 1], dot_lo[m]);
                        }
                        if (has_esc) {
                            uint32_t em8 = (pk & (pk >> 1) & (pk >> 2) & (pk >> 3)) & 0x11111111u;
                            while (em8) {
                                int bit = __ffs(em8) - 1;
                                em8 &= em8 - 1u;
                                int b_off = wi * 32 + j * 8 + (bit >> 3) + (bit & 4);
                                int dk = esc_bs.read_esc_dk_np4();
                                #pragma unroll
                                for (int m = 0; m < MB; ++m) {
                                    const int8_t* xbm = reinterpret_cast<const int8_t*>(s_x[warp][m]);
                                    dot_esc[m] += dk * (int)xbm[b_off];
                                }
                            }
                        }
                    };
                    step_mb(q.x, 0);
                    step_mb(q.y, 1);
                    step_mb(q.z, 2);
                    step_mb(q.w, 3);
                }
                #pragma unroll
                for (int m = 0; m < MB; ++m) {
                    if (m < M) {
                        float v = s_acc_w[(ri * MB + m) * 32 + lane];
                        v = fmaf((float)(dot_lo[m] + (dot_esc[m] << 2)), s_scm[warp][m], v);
                        s_acc_w[(ri * MB + m) * 32 + lane] = v;
                    }
                }
            }
        }

        const int n_base = nb * BLK_N + lane * ROWS_PER_LANE;
        if (kb_lo == 0 && kb_hi == n_kblk) {
            #pragma unroll 1
            for (int r = 0; r < ROWS_PER_LANE; ++r) {
                int gn = n_base + r;
                if (gn < N) {
                    float sv_g = __ldg(&sv[gn]);
                    #pragma unroll
                    for (int m = 0; m < MB; ++m) {
                        if (m < M) {
                            y_out[(size_t)m * (size_t)N + (size_t)gn] =
                                __float2bfloat16_rn(s_acc_w[(r * MB + m) * 32 + lane] * sv_g);
                        }
                    }
                }
            }
        } else {
            uint64_t t0 = (uint64_t)nb_g * (uint64_t)n_kblk;
            uint64_t t1 = t0 + (uint64_t)n_kblk - 1ull;
            int w_first    = (int)(((t0 + 1ull) * (uint64_t)num_workers - 1ull) / (uint64_t)total_work_tiles);
            int w_last     = (int)(((t1 + 1ull) * (uint64_t)num_workers - 1ull) / (uint64_t)total_work_tiles);
            int num_splits = w_last - w_first + 1;
            int slot       = worker - w_first;

            float* my_slot = sk_partials + (((size_t)nb_g * (size_t)sk_stride + (size_t)slot) * (size_t)MB) * BLK_N;
            #pragma unroll 1
            for (int m = 0; m < M; ++m) {
                float* dst_m = my_slot + (size_t)m * BLK_N + lane * ROWS_PER_LANE;
                #pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) dst_m[r] = s_acc_w[(r * MB + m) * 32 + lane];
            }
            __syncwarp();
            __threadfence();

            int is_last = 0;
            if (lane == 0) {
                int prev = atomicAdd(&sk_done[nb_g], 1);
                is_last = (prev == num_splits - 1) ? 1 : 0;
            }
            is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);

            if (is_last) {
                #pragma unroll 1
                for (int r = 0; r < ROWS_PER_LANE; ++r) {
                    int gn = n_base + r;
                    if (gn < N) {
                        float sv_g = __ldg(&sv[gn]);
                        int local_r = lane * ROWS_PER_LANE + r;
                        #pragma unroll 1
                        for (int m = 0; m < M; ++m) {
                            float sum = 0.0f;
                            for (int s = 0; s < num_splits; ++s) {
                                sum += sk_partials[((((size_t)nb_g * (size_t)sk_stride + (size_t)s) * (size_t)MB + (size_t)m) * BLK_N) + local_r];
                            }
                            y_out[(size_t)m * (size_t)N + (size_t)gn] = __float2bfloat16_rn(sum * sv_g);
                        }
                    }
                }
                __syncwarp();
                if (lane == 0) sk_done[nb_g] = 0;
            }
        }
    }
    krt_pdl_trigger_secondary();
}

// ==============================================================================
// 2E. ZERO-POLAR MODE_E_ZP4 (rt_mode == 5, v5) STREAM-K M=1 & M=2..16
// ==============================================================================
// Exact odd-lattice identity (Lean 4 Theorem 19): w = (2 * u - 15) + dw_outlier, u in [0..15].
// v5 bandwidth-saturated: ZERO Polar, ZERO LUT, ZERO s_acc SMEM (reg acc[ROWS_PER_LANE]),
// 2-stage __ldcs uint4 software prefetch + LDS.128 s_x4 + 2-op nibble unpack + Carveout=0 (100% L1)!
template<int BLK_K>
__global__ void __launch_bounds__(128, 8)
k_krt_streamk_zp4_m1(
    KrtBp3MultiDesc desc,
    float*          __restrict__ sk_partials,
    int32_t*        __restrict__ sk_done,
    int n_kblk, int total_work_tiles, int num_workers, int sk_stride
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int ROWS_PER_LANE = BLK_N / 32;
    constexpr int WORDS_PER_ROW = BLK_K / 32;
    constexpr int K4_BLK = BLK_K >> 2;

    __shared__ alignas(16) int32_t s_x[4][K4_BLK];
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int worker = blockIdx.x * 4 + warp;

    if (worker >= num_workers) return;
    const int w_begin = (int)(((uint64_t)worker * (uint64_t)total_work_tiles) / (uint64_t)num_workers);
    const int w_end   = (int)(((uint64_t)(worker + 1) * (uint64_t)total_work_tiles) / (uint64_t)num_workers);
    if (w_begin >= w_end) return;

    int32_t*    s_xw = s_x[warp];
    const int4* s_x4 = reinterpret_cast<const int4*>(s_xw);
    krt_pdl_wait_primary();

    const int nb_first = w_begin / n_kblk;
    const int nb_last  = (w_end - 1) / n_kblk;

    for (int nb_g = nb_first; nb_g <= nb_last; ++nb_g) {
        int pid = 0;
        #pragma unroll
        for (int p = 1; p < 4; ++p) {
            if (p < desc.n_proj && nb_g >= desc.nb_cum[p]) pid = p;
        }
        const int nb = nb_g - desc.nb_cum[pid];
        const int N  = desc.N[pid];
        const int kb_lo = max(0, w_begin - nb_g * n_kblk);
        const int kb_hi = min(n_kblk, w_end - nb_g * n_kblk);

        const uint8_t*  rt_buf       = desc.rt_buf[pid];
        const uint32_t* tile_off_16b = desc.tile_off_16b[pid];
        const int32_t*  x_i8_pack    = desc.x_i8[pid];
        const float*    x_blk_sc     = desc.x_sc[pid];
        const float*    sv           = desc.sv[pid];
        __nv_bfloat16*  y_out        = desc.y_out[pid];

        float acc[ROWS_PER_LANE];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_LANE; ++r) acc[r] = 0.0f;

        for (int kb_cur = kb_lo; kb_cur < kb_hi; ++kb_cur) {
            int t_id = nb * n_kblk + kb_cur;
            uint32_t o0 = __ldg(&tile_off_16b[t_id]);
            const uint8_t* g_tile = rt_buf + ((size_t)o0 << 4);
            const float combined_scale = __ldg(reinterpret_cast<const float*>(g_tile)) * __ldg(&x_blk_sc[kb_cur]);

            const int32_t* x_tile = x_i8_pack + (size_t)kb_cur * (size_t)K4_BLK;
            int32_t x_part = 0;
            if (lane < K4_BLK) {
                int32_t xv = __ldg(&x_tile[lane]);
                s_xw[lane] = xv;
                x_part = dp4a_s8s8(0x01010101, xv, 0);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) x_part += __shfl_xor_sync(0xFFFFFFFFu, x_part, off);
            const int32_t bias_term = -15 * x_part;

            const uint4* g_nib = reinterpret_cast<const uint4*>(g_tile + 16);
            uint4 q_cur = __ldcs(&g_nib[lane]);

            #pragma unroll 1
            for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                int32_t dot = bias_term;
                #pragma unroll 1
                for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                    const int w_idx = ri * WORDS_PER_ROW + wi;
                    uint4 q_nxt;
                    if (w_idx + 1 < 16) q_nxt = __ldcs(&g_nib[(w_idx + 1) * 32 + lane]);
                    int4 xv0 = s_x4[wi * 2 + 0];
                    int4 xv1 = s_x4[wi * 2 + 1];
                    auto step_zp4 = [&] __device__ (uint32_t pk, int32_t x0, int32_t x1) {
                        uint32_t lo = (pk << 1) & 0x1E1E1E1Eu;
                        uint32_t hi = (pk >> 3) & 0x1E1E1E1Eu;
                        dot = dp4a_s8s8((int32_t)lo, x0, dot);
                        dot = dp4a_s8s8((int32_t)hi, x1, dot);
                    };
                    step_zp4(q_cur.x, xv0.x, xv0.y);
                    step_zp4(q_cur.y, xv0.z, xv0.w);
                    step_zp4(q_cur.z, xv1.x, xv1.y);
                    step_zp4(q_cur.w, xv1.z, xv1.w);
                    if (w_idx + 1 < 16) q_cur = q_nxt;
                }
                #pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) {
                    if (r == ri) acc[r] = fmaf((float)dot, combined_scale, acc[r]);
                }
            }
        }

        const int n_base = nb * BLK_N + lane * ROWS_PER_LANE;
        if (kb_lo == 0 && kb_hi == n_kblk) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_LANE; ++r) {
                int gn = n_base + r;
                if (gn < N) y_out[gn] = __float2bfloat16_rn(acc[r] * __ldg(&sv[gn]));
            }
        } else {
            uint64_t t0 = (uint64_t)nb_g * (uint64_t)n_kblk;
            uint64_t t1 = t0 + (uint64_t)n_kblk - 1ull;
            int w_first    = (int)(((t0 + 1ull) * (uint64_t)num_workers - 1ull) / (uint64_t)total_work_tiles);
            int w_last     = (int)(((t1 + 1ull) * (uint64_t)num_workers - 1ull) / (uint64_t)total_work_tiles);
            int num_splits = w_last - w_first + 1;
            int slot       = worker - w_first;

            float* my_slot = sk_partials + ((size_t)nb_g * (size_t)sk_stride + (size_t)slot) * BLK_N;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_LANE; ++r) my_slot[lane * ROWS_PER_LANE + r] = acc[r];
            __syncwarp();
            __threadfence();

            int is_last = 0;
            if (lane == 0) {
                int prev = atomicAdd(&sk_done[nb_g], 1);
                is_last = (prev == num_splits - 1) ? 1 : 0;
            }
            is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);

            if (is_last) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) {
                    int gn = n_base + r;
                    if (gn < N) {
                        float sum = 0.0f;
                        int local_r = lane * ROWS_PER_LANE + r;
                        for (int s = 0; s < num_splits; ++s) {
                            sum += sk_partials[((size_t)nb_g * (size_t)sk_stride + (size_t)s) * BLK_N + local_r];
                        }
                        y_out[gn] = __float2bfloat16_rn(sum * __ldg(&sv[gn]));
                    }
                }
                __syncwarp();
                if (lane == 0) sk_done[nb_g] = 0;
            }
        }
    }
    krt_pdl_trigger_secondary();
}

// Fused On-the-Fly Tensor Core mma.m16n8k32.s8 Speculative/Batched Stream-K for MODE_E_ZP4 (M = 2..16, MB in {8, 16}):
// v5 Zero-SMEM-Acc + 2-Stage __ldcs Prefetch + 0-Bank-Conflict s_x + 2-Op SWAR (Lean 4 Theorem 20):
//   - Eliminates s_facc_all (16-32 KB -> 0 B for BLK_K=128 or MB=8) -> 4-6 CTAs/SM + 50% L1!
template<int BLK_K, int MB>
__global__ void __launch_bounds__(128, (BLK_K == 128 && MB <= 8) ? 4 : (((BLK_K == 128) || (MB <= 8)) ? 3 : 1))
k_krt_streamk_zp4_tc_mbatch(
    KrtBp3MultiDesc desc,
    float*          __restrict__ sk_partials,
    int32_t*        __restrict__ sk_done,
    int M, int n_kblk, int total_work_tiles, int num_workers, int sk_stride
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int ROWS_PER_LANE = BLK_N / 32;
    constexpr int WORDS_PER_ROW = BLK_K / 32;
    constexpr int K4_BLK = BLK_K >> 2;
    constexpr int SX_STRIDE = K4_BLK + 4;
    constexpr bool USE_REG_FACC = (BLK_K == 128) || (MB == 8);
    constexpr int FACC_N = (MB == 16) ? 4 : 2;

    __shared__ int32_t s_x[4][MB][SX_STRIDE];
    __shared__ int32_t s_w[4][32][9];
    __shared__ float   s_scm[4][MB];
    extern __shared__ float s_facc_all[]; // used only when !USE_REG_FACC (BLK_K=64, MB=16)

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g_id   = lane >> 2;
    const int t_id   = lane & 3;
    const int worker = blockIdx.x * 4 + warp;
    if (worker >= num_workers) return;

    const int w_begin = (int)(((uint64_t)worker * (uint64_t)total_work_tiles) / (uint64_t)num_workers);
    const int w_end   = (int)(((uint64_t)(worker + 1) * (uint64_t)total_work_tiles) / (uint64_t)num_workers);
    if (w_begin >= w_end) return;

    float* s_facc_w = USE_REG_FACC ? nullptr : (s_facc_all + (size_t)warp * ((size_t)MB * BLK_N));
    const int K4_tot = n_kblk * K4_BLK;

    krt_pdl_wait_primary();

    const int nb_first = w_begin / n_kblk;
    const int nb_last  = (w_end - 1) / n_kblk;

    for (int nb_g = nb_first; nb_g <= nb_last; ++nb_g) {
        int pid = 0;
        #pragma unroll
        for (int p = 1; p < 4; ++p) {
            if (p < desc.n_proj && nb_g >= desc.nb_cum[p]) pid = p;
        }
        const int nb = nb_g - desc.nb_cum[pid];
        const int N  = desc.N[pid];
        const int kb_lo = max(0, w_begin - nb_g * n_kblk);
        const int kb_hi = min(n_kblk, w_end - nb_g * n_kblk);

        const uint8_t*  rt_buf       = desc.rt_buf[pid];
        const uint32_t* tile_off_16b = desc.tile_off_16b[pid];
        const int32_t*  x_i8_pack    = desc.x_i8[pid];
        const float*    x_blk_sc     = desc.x_sc[pid];
        const float*    sv           = desc.sv[pid];
        __nv_bfloat16*  y_out        = desc.y_out[pid];

        float facc[USE_REG_FACC ? ROWS_PER_LANE : 1][USE_REG_FACC ? 4 : 1][USE_REG_FACC ? FACC_N : 1];
        if constexpr (USE_REG_FACC) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_LANE; ++r)
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    #pragma unroll
                    for (int k = 0; k < FACC_N; ++k) facc[r][nt][k] = 0.0f;
        } else {
            for (int idx = lane; idx < MB * BLK_N; idx += 32) s_facc_w[idx] = 0.0f;
            __syncwarp();
        }

        for (int kb_cur = kb_lo; kb_cur < kb_hi; ++kb_cur) {
            int t_id_g = nb * n_kblk + kb_cur;
            uint32_t o0 = __ldg(&tile_off_16b[t_id_g]);
            const uint8_t* g_tile = rt_buf + ((size_t)o0 << 4);
            const float tile_scale = __ldg(reinterpret_cast<const float*>(g_tile));

            for (int idx = lane; idx < MB * K4_BLK; idx += 32) {
                int m = idx / K4_BLK;
                int j = idx - m * K4_BLK;
                s_x[warp][m][j] = (m < M) ? __ldg(&x_i8_pack[(size_t)m * (size_t)K4_tot + (size_t)kb_cur * K4_BLK + j]) : 0;
            }
            if (lane < MB) {
                s_scm[warp][lane] = (lane < M) ? (tile_scale * __ldg(&x_blk_sc[(size_t)lane * (size_t)n_kblk + kb_cur])) : 0.0f;
            }
            __syncwarp();

            const uint4* g_nib = reinterpret_cast<const uint4*>(g_tile + 16);
            const float sc0 = s_scm[warp][g_id];
            const float sc1 = (MB == 16) ? s_scm[warp][g_id + 8] : 0.0f;
            uint4 q_cur = __ldcs(&g_nib[lane]);

            #pragma unroll 1
            for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                int32_t iacc[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) iacc[nt][0] = iacc[nt][1] = iacc[nt][2] = iacc[nt][3] = 0;

                #pragma unroll 1
                for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                    const int w_idx = ri * WORDS_PER_ROW + wi;
                    uint4 q_nxt;
                    if (w_idx + 1 < 16) q_nxt = __ldcs(&g_nib[(w_idx + 1) * 32 + lane]);
                    uint32_t* dst_w = reinterpret_cast<uint32_t*>(s_w[warp][lane]);
                    auto dec_zp4_tc = [&] __device__ (uint32_t pk, int j_off) {
                        uint32_t lo = (pk << 1) & 0x1E1E1E1Eu;
                        uint32_t hi = (pk >> 3) & 0x1E1E1E1Eu;
                        dst_w[j_off + 0] = (lo + 0x71717171u) ^ 0x80808080u;
                        dst_w[j_off + 1] = (hi + 0x71717171u) ^ 0x80808080u;
                    };
                    dec_zp4_tc(q_cur.x, 0);
                    dec_zp4_tc(q_cur.y, 2);
                    dec_zp4_tc(q_cur.z, 4);
                    dec_zp4_tc(q_cur.w, 6);
                    if (w_idx + 1 < 16) q_cur = q_nxt;
                    __syncwarp();

                    const int x_off = wi * 8;
                    uint32_t a[4];
                    a[0] = (uint32_t)s_x[warp][g_id][x_off + t_id];
                    a[2] = (uint32_t)s_x[warp][g_id][x_off + t_id + 4];
                    if constexpr (MB == 16) {
                        a[1] = (uint32_t)s_x[warp][g_id + 8][x_off + t_id];
                        a[3] = (uint32_t)s_x[warp][g_id + 8][x_off + t_id + 4];
                    } else {
                        a[1] = 0u;
                        a[3] = 0u;
                    }
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        uint32_t b[2];
                        b[0] = (uint32_t)s_w[warp][nt * 8 + g_id][t_id];
                        b[1] = (uint32_t)s_w[warp][nt * 8 + g_id][t_id + 4];
                        mma_m16n8k32_s8(iacc[nt], a, b, iacc[nt]);
                    }
                    __syncwarp();
                }

                if constexpr (USE_REG_FACC) {
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_LANE; ++r) {
                        if (r == ri) {
                            #pragma unroll
                            for (int nt = 0; nt < 4; ++nt) {
                                facc[r][nt][0] = fmaf((float)iacc[nt][0], sc0, facc[r][nt][0]);
                                facc[r][nt][1] = fmaf((float)iacc[nt][1], sc0, facc[r][nt][1]);
                                if constexpr (MB == 16) {
                                    facc[r][nt][2] = fmaf((float)iacc[nt][2], sc1, facc[r][nt][2]);
                                    facc[r][nt][3] = fmaf((float)iacc[nt][3], sc1, facc[r][nt][3]);
                                }
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        int l0 = nt * 8 + t_id * 2 + 0;
                        int l1 = nt * 8 + t_id * 2 + 1;
                        int r0 = l0 * ROWS_PER_LANE + ri;
                        int r1 = l1 * ROWS_PER_LANE + ri;
                        s_facc_w[g_id * BLK_N + r0] = fmaf((float)iacc[nt][0], sc0, s_facc_w[g_id * BLK_N + r0]);
                        s_facc_w[g_id * BLK_N + r1] = fmaf((float)iacc[nt][1], sc0, s_facc_w[g_id * BLK_N + r1]);
                        if constexpr (MB == 16) {
                            s_facc_w[(g_id + 8) * BLK_N + r0] = fmaf((float)iacc[nt][2], sc1, s_facc_w[(g_id + 8) * BLK_N + r0]);
                            s_facc_w[(g_id + 8) * BLK_N + r1] = fmaf((float)iacc[nt][3], sc1, s_facc_w[(g_id + 8) * BLK_N + r1]);
                        }
                    }
                }
            }
        }
        __syncwarp();

        if (kb_lo == 0 && kb_hi == n_kblk) {
            if constexpr (USE_REG_FACC) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        int r0 = (nt * 8 + t_id * 2 + 0) * ROWS_PER_LANE + r;
                        int r1 = (nt * 8 + t_id * 2 + 1) * ROWS_PER_LANE + r;
                        int gn0 = nb * BLK_N + r0;
                        int gn1 = nb * BLK_N + r1;
                        if (gn0 < N) {
                            float sv0 = __ldg(&sv[gn0]);
                            if (g_id < M) y_out[(size_t)g_id * (size_t)N + (size_t)gn0] = __float2bfloat16_rn(facc[r][nt][0] * sv0);
                            if constexpr (MB == 16) {
                                if (g_id + 8 < M) y_out[(size_t)(g_id + 8) * (size_t)N + (size_t)gn0] = __float2bfloat16_rn(facc[r][nt][2] * sv0);
                            }
                        }
                        if (gn1 < N) {
                            float sv1 = __ldg(&sv[gn1]);
                            if (g_id < M) y_out[(size_t)g_id * (size_t)N + (size_t)gn1] = __float2bfloat16_rn(facc[r][nt][1] * sv1);
                            if constexpr (MB == 16) {
                                if (g_id + 8 < M) y_out[(size_t)(g_id + 8) * (size_t)N + (size_t)gn1] = __float2bfloat16_rn(facc[r][nt][3] * sv1);
                            }
                        }
                    }
                }
            } else {
                for (int r = lane; r < BLK_N; r += 32) {
                    int gn = nb * BLK_N + r;
                    if (gn < N) {
                        float sv_g = __ldg(&sv[gn]);
                        for (int m = 0; m < M; ++m) {
                            y_out[(size_t)m * (size_t)N + (size_t)gn] =
                                __float2bfloat16_rn(s_facc_w[m * BLK_N + r] * sv_g);
                        }
                    }
                }
            }
        } else {
            uint64_t t0 = (uint64_t)nb_g * (uint64_t)n_kblk;
            uint64_t t1 = t0 + (uint64_t)n_kblk - 1ull;
            int w_first    = (int)(((t0 + 1ull) * (uint64_t)num_workers - 1ull) / (uint64_t)total_work_tiles);
            int w_last     = (int)(((t1 + 1ull) * (uint64_t)num_workers - 1ull) / (uint64_t)total_work_tiles);
            int num_splits = w_last - w_first + 1;
            int slot       = worker - w_first;

            float* my_slot = sk_partials + (((size_t)nb_g * (size_t)sk_stride + (size_t)slot) * (size_t)MB) * BLK_N;
            if constexpr (USE_REG_FACC) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        int r0 = (nt * 8 + t_id * 2 + 0) * ROWS_PER_LANE + r;
                        int r1 = (nt * 8 + t_id * 2 + 1) * ROWS_PER_LANE + r;
                        if (g_id < M) {
                            my_slot[(size_t)g_id * BLK_N + r0] = facc[r][nt][0];
                            my_slot[(size_t)g_id * BLK_N + r1] = facc[r][nt][1];
                        }
                        if constexpr (MB == 16) {
                            if (g_id + 8 < M) {
                                my_slot[(size_t)(g_id + 8) * BLK_N + r0] = facc[r][nt][2];
                                my_slot[(size_t)(g_id + 8) * BLK_N + r1] = facc[r][nt][3];
                            }
                        }
                    }
                }
            } else {
                for (int m = 0; m < M; ++m) {
                    float* dst_m = my_slot + (size_t)m * BLK_N;
                    for (int r = lane; r < BLK_N; r += 32) dst_m[r] = s_facc_w[m * BLK_N + r];
                }
            }
            __syncwarp();
            __threadfence();

            int is_last = 0;
            if (lane == 0) {
                int prev = atomicAdd(&sk_done[nb_g], 1);
                is_last = (prev == num_splits - 1) ? 1 : 0;
            }
            is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);

            if (is_last) {
                for (int r = lane; r < BLK_N; r += 32) {
                    int gn = nb * BLK_N + r;
                    if (gn < N) {
                        float sv_g = __ldg(&sv[gn]);
                        for (int m = 0; m < M; ++m) {
                            float sum = 0.0f;
                            for (int s = 0; s < num_splits; ++s) {
                                sum += sk_partials[((((size_t)nb_g * (size_t)sk_stride + (size_t)s) * (size_t)MB + (size_t)m) * BLK_N) + r];
                            }
                            y_out[(size_t)m * (size_t)N + (size_t)gn] = __float2bfloat16_rn(sum * sv_g);
                        }
                    }
                }
                __syncwarp();
                if (lane == 0) sk_done[nb_g] = 0;
            }
        }
    }
    krt_pdl_trigger_secondary();
}

template<int BLK_K, int MB>
__global__ void __launch_bounds__(128, (MB <= 8) ? 4 : 2)
k_krt_streamk_zp4_mbatch(
    KrtBp3MultiDesc desc,
    float*          __restrict__ sk_partials,
    int32_t*        __restrict__ sk_done,
    int M, int n_kblk, int total_work_tiles, int num_workers, int sk_stride
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int ROWS_PER_LANE = BLK_N / 32;
    constexpr int WORDS_PER_ROW = BLK_K / 32;
    constexpr int K4_BLK = BLK_K >> 2;

    __shared__ int32_t s_x[4][MB][K4_BLK];
    __shared__ float   s_scm[4][MB];
    __shared__ int32_t s_biasm[4][MB];
    extern __shared__ float s_acc_all[]; // [4, ROWS_PER_LANE, MB, 32]
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int worker = blockIdx.x * 4 + warp;
    if (worker >= num_workers) return;

    const int w_begin = (int)(((uint64_t)worker * (uint64_t)total_work_tiles) / (uint64_t)num_workers);
    const int w_end   = (int)(((uint64_t)(worker + 1) * (uint64_t)total_work_tiles) / (uint64_t)num_workers);
    if (w_begin >= w_end) return;

    float* s_acc_w = s_acc_all + (size_t)warp * (ROWS_PER_LANE * MB * 32);
    const int K4_tot = n_kblk * K4_BLK;

    krt_pdl_wait_primary();

    const int nb_first = w_begin / n_kblk;
    const int nb_last  = (w_end - 1) / n_kblk;

    for (int nb_g = nb_first; nb_g <= nb_last; ++nb_g) {
        int pid = 0;
        #pragma unroll
        for (int p = 1; p < 4; ++p) {
            if (p < desc.n_proj && nb_g >= desc.nb_cum[p]) pid = p;
        }
        const int nb = nb_g - desc.nb_cum[pid];
        const int N  = desc.N[pid];
        const int kb_lo = max(0, w_begin - nb_g * n_kblk);
        const int kb_hi = min(n_kblk, w_end - nb_g * n_kblk);

        const uint8_t*  rt_buf       = desc.rt_buf[pid];
        const uint32_t* tile_off_16b = desc.tile_off_16b[pid];
        const int32_t*  x_i8_pack    = desc.x_i8[pid];
        const float*    x_blk_sc     = desc.x_sc[pid];
        const float*    sv           = desc.sv[pid];
        __nv_bfloat16*  y_out        = desc.y_out[pid];

        #pragma unroll 1
        for (int r = 0; r < ROWS_PER_LANE; ++r) {
            #pragma unroll
            for (int m = 0; m < MB; ++m) s_acc_w[(r * MB + m) * 32 + lane] = 0.0f;
        }

        for (int kb_cur = kb_lo; kb_cur < kb_hi; ++kb_cur) {
            int t_id = nb * n_kblk + kb_cur;
            uint32_t o0 = __ldg(&tile_off_16b[t_id]);
            const uint8_t* g_tile = rt_buf + ((size_t)o0 << 4);
            const float tile_scale = __ldg(reinterpret_cast<const float*>(g_tile));

            #pragma unroll 1
            for (int m = 0; m < MB; ++m) {
                if (m < M) {
                    const int32_t* xt = x_i8_pack + (size_t)m * (size_t)K4_tot + (size_t)kb_cur * (size_t)K4_BLK;
                    int32_t xp = 0;
                    if (lane < K4_BLK) {
                        int32_t xv = __ldg(&xt[lane]);
                        s_x[warp][m][lane] = xv;
                        xp = dp4a_s8s8(0x01010101, xv, 0);
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) xp += __shfl_xor_sync(0xFFFFFFFFu, xp, off);
                    if (lane == 0) {
                        s_scm[warp][m]   = tile_scale * __ldg(&x_blk_sc[(size_t)m * (size_t)n_kblk + kb_cur]);
                        s_biasm[warp][m] = -15 * xp;
                    }
                } else if (lane == 0) {
                    s_scm[warp][m]   = 0.0f;
                    s_biasm[warp][m] = 0;
                }
            }
            __syncwarp();

            const uint4* g_nib = reinterpret_cast<const uint4*>(g_tile + 16);

            #pragma unroll 1
            for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                int32_t dot[MB];
                #pragma unroll
                for (int m = 0; m < MB; ++m) dot[m] = s_biasm[warp][m];

                #pragma unroll 1
                for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                    int w_idx = ri * WORDS_PER_ROW + wi;
                    uint4 q = __ldg(&g_nib[w_idx * 32 + lane]);
                    auto step_zmb = [&] __device__ (uint32_t pk, int j_off) {
                        uint32_t lo = (pk & 0x0F0F0F0Fu) << 1;
                        uint32_t hi = ((pk >> 4) & 0x0F0F0F0Fu) << 1;
                        int x_off = wi * 8 + j_off;
                        #pragma unroll
                        for (int m = 0; m < MB; ++m) {
                            dot[m] = dp4a_s8s8((int32_t)lo, s_x[warp][m][x_off + 0], dot[m]);
                            dot[m] = dp4a_s8s8((int32_t)hi, s_x[warp][m][x_off + 1], dot[m]);
                        }
                    };
                    step_zmb(q.x, 0);
                    step_zmb(q.y, 2);
                    step_zmb(q.z, 4);
                    step_zmb(q.w, 6);
                }
                #pragma unroll
                for (int m = 0; m < MB; ++m) {
                    if (m < M) {
                        float v = s_acc_w[(ri * MB + m) * 32 + lane];
                        s_acc_w[(ri * MB + m) * 32 + lane] = fmaf((float)dot[m], s_scm[warp][m], v);
                    }
                }
            }
        }

        const int n_base = nb * BLK_N + lane * ROWS_PER_LANE;
        if (kb_lo == 0 && kb_hi == n_kblk) {
            #pragma unroll 1
            for (int r = 0; r < ROWS_PER_LANE; ++r) {
                int gn = n_base + r;
                if (gn < N) {
                    float sv_g = __ldg(&sv[gn]);
                    #pragma unroll
                    for (int m = 0; m < MB; ++m) {
                        if (m < M) {
                            y_out[(size_t)m * (size_t)N + (size_t)gn] =
                                __float2bfloat16_rn(s_acc_w[(r * MB + m) * 32 + lane] * sv_g);
                        }
                    }
                }
            }
        } else {
            uint64_t t0 = (uint64_t)nb_g * (uint64_t)n_kblk;
            uint64_t t1 = t0 + (uint64_t)n_kblk - 1ull;
            int w_first    = (int)(((t0 + 1ull) * (uint64_t)num_workers - 1ull) / (uint64_t)total_work_tiles);
            int w_last     = (int)(((t1 + 1ull) * (uint64_t)num_workers - 1ull) / (uint64_t)total_work_tiles);
            int num_splits = w_last - w_first + 1;
            int slot       = worker - w_first;

            float* my_slot = sk_partials + (((size_t)nb_g * (size_t)sk_stride + (size_t)slot) * (size_t)MB) * BLK_N;
            #pragma unroll 1
            for (int m = 0; m < M; ++m) {
                float* dst_m = my_slot + (size_t)m * BLK_N + lane * ROWS_PER_LANE;
                #pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) dst_m[r] = s_acc_w[(r * MB + m) * 32 + lane];
            }
            __syncwarp();
            __threadfence();

            int is_last = 0;
            if (lane == 0) {
                int prev = atomicAdd(&sk_done[nb_g], 1);
                is_last = (prev == num_splits - 1) ? 1 : 0;
            }
            is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);

            if (is_last) {
                #pragma unroll 1
                for (int r = 0; r < ROWS_PER_LANE; ++r) {
                    int gn = n_base + r;
                    if (gn < N) {
                        float sv_g = __ldg(&sv[gn]);
                        int local_r = lane * ROWS_PER_LANE + r;
                        #pragma unroll 1
                        for (int m = 0; m < M; ++m) {
                            float sum = 0.0f;
                            for (int s = 0; s < num_splits; ++s) {
                                sum += sk_partials[((((size_t)nb_g * (size_t)sk_stride + (size_t)s) * (size_t)MB + (size_t)m) * BLK_N) + local_r];
                            }
                            y_out[(size_t)m * (size_t)N + (size_t)gn] = __float2bfloat16_rn(sum * sv_g);
                        }
                    }
                }
                __syncwarp();
                if (lane == 0) sk_done[nb_g] = 0;
            }
        }
    }
    krt_pdl_trigger_secondary();
}

// ==============================================================================
// 3. R2: M = 2..16 BATCHED / SPECULATIVE TREE TC mma.m16n8k32.s8 (Direct-L1 Stream)
// ==============================================================================
// Direct-L1 __ldg tile stream drops SMEM from 32-40 KB -> 15-23 KB (2-3x higher occupancy!)
template<int RT_MODE, int BLK_K, int IS_RLE0, int IS_RLE1, int SPLIT_K>
__global__ void __launch_bounds__(32, 4)
k_krt_mma_m16(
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
    const int32_t*  __restrict__ x_i8_pack,
    const float*    __restrict__ x_blk_sc,
    const float*    __restrict__ sv,
    void*           __restrict__ y_out,
    int M, int N, int n_kblk, int k0, int tile_stride_b, int outer_sk
) {
    (void)tile_stride_b;
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int ROWS_PER_LANE = BLK_N / 32;
    constexpr int WORDS_PER_ROW = BLK_K / 32;
    constexpr int K_PACK_BLK = BLK_K / 4;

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
    int32_t* s_w = reinterpret_cast<int32_t*>(smem_dyn + off_b); off_b += 32 * 9 * sizeof(int32_t);
    int32_t* s_x = reinterpret_cast<int32_t*>(smem_dyn + off_b); off_b += 16 * K_PACK_BLK * sizeof(int32_t);
    float*   s_facc = reinterpret_cast<float*>(smem_dyn + off_b);
    (void)s_fw1; (void)s_fl0; (void)s_fl1;

    const int lane = threadIdx.x;
    const int g_id = lane >> 2;
    const int t_id = lane & 3;

    for (int i = lane; i < 1024; i += 32) {
        s_fw0[i] = __ldg(&fast_w0[i]);
        if constexpr (RT_MODE == 2) {
            s_fw1[i] = __ldg(&fast_w1[i]);
            if constexpr (IS_RLE0 == 0) s_fl0[i] = __ldg(&fast_l0[i]);
            if constexpr (IS_RLE1 == 0) s_fl1[i] = __ldg(&fast_l1[i]);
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

    for (int kb_cur = kb_start; kb_cur < kb_end; ++kb_cur) {
        for (int idx = lane; idx < 16 * K_PACK_BLK; idx += 32) {
            int mb = idx / K_PACK_BLK;
            int j = idx - mb * K_PACK_BLK;
            s_x[idx] = (mb < M) ? __ldg(&x_i8_pack[(size_t)mb * (size_t)K_pack + (size_t)kb_cur * K_PACK_BLK + j]) : 0;
        }
        __syncwarp();

        int tid_g = nb * n_kblk + kb_cur;
        uint32_t o0 = __ldg(&tile_off_16b[tid_g]);
        const uint8_t* g_tile = rt_buf + ((size_t)o0 << 4);

        const float tile_scale = __ldg(reinterpret_cast<const float*>(g_tile));
        const float sc_m0 = (g_id < M)     ? (tile_scale * __ldg(&x_blk_sc[(size_t)g_id * n_kblk + kb_cur])) : 0.0f;
        const float sc_m1 = (g_id + 8 < M) ? (tile_scale * __ldg(&x_blk_sc[(size_t)(g_id + 8) * n_kblk + kb_cur])) : 0.0f;

        uint32_t lw = (uint32_t)__ldg(&g_tile[16 + lane]);
        uint32_t we = lw;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, we, off);
            if (lane >= off) we += prev;
        }
        uint32_t ws = we - lw;

        const uint32_t* g_pol = reinterpret_cast<const uint32_t*>(g_tile + 48);
        const uint32_t* g_ent = g_pol + KRT_POLAR_U32_CNT;

        uint32_t ps_w[16], neg_w[16];
        decode_polar_tile_warp_ldg(g_pol, info_mask_T, dither_T, prefix_popc_T, k0, lane, ps_w, neg_w);

        auto run_mma_for_row = [&] __device__ (int ri, int32_t iacc[4][4]) {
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
            SmemMsbStream<+1, true> bsA; bsA.init(g_ent + ws);
            SmemMsbStream<-1, true> bsB; bsB.init(g_ent + we);
            #pragma unroll
            for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                int32_t iacc[4][4] = {{0}};
                #pragma unroll
                for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                    int w_idx = ri * WORDS_PER_ROW + wi;
                    uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                    #pragma unroll 1
                    for (int g = 0; g < 8; ++g) {
                        uint32_t pA = dev_decode_g2_pair_v2<+1, 0, KRT_LUT_SMEM, true>(bsA, s_fw0, fast_w0, 0u, slow0);
                        uint32_t pB = dev_decode_g2_pair_v2<-1, 0, KRT_LUT_SMEM, true>(bsB, s_fw0, fast_w0, 0u, slow0);
                        uint32_t pk = swar_apply_ps_neg(pA | (pB << 16), (pw >> (g * 4)) & 0xFu, (nw >> (g * 4)) & 0xFu);
                        s_w[lane * 9 + g] = (int32_t)pk;
                    }
                    mma_k32_step(wi, iacc);
                }
                run_mma_for_row(ri, iacc);
            }
        } else if constexpr (RT_MODE == 1) {
            constexpr int HALF_ROWS = ROWS_PER_LANE / 2;
            SmemMsbStream<+1, true> bsA; bsA.init(g_ent + ws);
            SmemMsbStream<-1, true> bsB; bsB.init(g_ent + we);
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
                        while (cntA < 4) { qbufA |= ((uint64_t)dev_decode_g3_triple_v2<+1, KRT_LUT_SMEM, true>(bsA, s_fw0, fast_w0, 0u, slow0)) << (cntA * 8); cntA += 3; }
                        while (cntB < 4) { qbufB |= ((uint64_t)dev_decode_g3_triple_v2<-1, KRT_LUT_SMEM, true>(bsB, s_fw0, fast_w0, 0u, slow0)) << (cntB * 8); cntB += 3; }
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
            ModeBStreamState<+1, IS_RLE0, 0, KRT_LUT_SMEM, true> st0; st0.init(g_ent + ws);
            ModeBStreamState<-1, IS_RLE1, 1, KRT_LUT_SMEM, true> st1; st1.init(g_ent + we);
            #pragma unroll
            for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                int32_t iacc[4][4] = {{0}};
                #pragma unroll
                for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                    int w_idx = ri * WORDS_PER_ROW + wi;
                    uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                    #pragma unroll 1
                    for (int g = 0; g < 8; ++g) {
                        st0.ensure4(s_fw0, s_fl0, fast_w0, fast_l0, slow0);
                        st1.ensure4(s_fw1, s_fl1, fast_w1, fast_l1, slow1);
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
    }

    __syncwarp();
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
// 4. R3 (NEW): MEDIUM-BATCH FUSED ON-THE-FLY TC MMA (M = 17..64, ZERO DRAM UNPACK!)
//    BM = 64 (4 warps) for BLK_K=128, BM = 32 (2 warps) for BLK_K=64
//    Direct-L1 __ldg tile stream drops SMEM from ~64 KB -> ~47 KB (2 CTAs/SM!)
//    and eliminates stack frame spills in RT_MODE==1 via SMEM s_w_bufB!
// ==============================================================================
template<int RT_MODE, int BLK_K, int IS_RLE0, int IS_RLE1>
__global__ void __launch_bounds__((BLK_K == 128) ? 128 : 64, 2)
k_krt_fused_mma_m64(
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
    __nv_bfloat16*  __restrict__ y_out,       // [M, N]
    int M, int N, int n_kblk, int k0, int tile_stride_b
) {
    (void)tile_stride_b;
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int BM = (BLK_K == 128) ? 64 : 32;
    constexpr int N_WARPS = BM / 16;           // 4 or 2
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
    int32_t* s_w_full = reinterpret_cast<int32_t*>(smem_dyn + off_b); off_b += WORDS_PER_ROW * 32 * 9 * sizeof(int32_t);
    int32_t* s_w_alt  = nullptr;
    if constexpr (RT_MODE == 1) {
        s_w_alt = reinterpret_cast<int32_t*>(smem_dyn + off_b); off_b += WORDS_PER_ROW * 32 * 9 * sizeof(int32_t);
    }
    int32_t* s_x      = reinterpret_cast<int32_t*>(smem_dyn + off_b); off_b += BM * K_PACK_BLK * sizeof(int32_t);
    float*   s_facc   = reinterpret_cast<float*>(smem_dyn + off_b);
    (void)s_fw1; (void)s_fl0; (void)s_fl1; (void)s_w_alt;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int t_id = lane & 3;
    const int nb   = blockIdx.x;
    const int m0   = blockIdx.y * BM;
    const int K_pack = n_kblk * K_PACK_BLK;

    for (int i = tid; i < 1024; i += N_WARPS * 32) {
        s_fw0[i] = __ldg(&fast_w0[i]);
        if constexpr (RT_MODE == 2) {
            s_fw1[i] = __ldg(&fast_w1[i]);
            if constexpr (IS_RLE0 == 0) s_fl0[i] = __ldg(&fast_l0[i]);
            if constexpr (IS_RLE1 == 0) s_fl1[i] = __ldg(&fast_l1[i]);
        }
    }
    for (int i = tid; i < BM * BLK_N; i += N_WARPS * 32) s_facc[i] = 0.0f;
    __syncthreads();

    for (int kb_cur = 0; kb_cur < n_kblk; ++kb_cur) {
        for (int idx = tid; idx < BM * K_PACK_BLK; idx += N_WARPS * 32) {
            int mb = idx / K_PACK_BLK;
            int j  = idx - mb * K_PACK_BLK;
            int gm = m0 + mb;
            s_x[idx] = (gm < M) ? __ldg(&x_i8_pack[(size_t)gm * (size_t)K_pack + (size_t)kb_cur * K_PACK_BLK + j]) : 0;
        }
        __syncthreads();

        int tid_g = nb * n_kblk + kb_cur;
        uint32_t o0 = __ldg(&tile_off_16b[tid_g]);
        const uint8_t* g_tile = rt_buf + ((size_t)o0 << 4);

        const float tile_scale = __ldg(reinterpret_cast<const float*>(g_tile));
        const int wm = warp * 16;
        const int gm0 = m0 + wm + g_id;
        const int gm1 = gm0 + 8;
        const float sc_m0 = (gm0 < M) ? (tile_scale * __ldg(&x_blk_sc[(size_t)gm0 * n_kblk + kb_cur])) : 0.0f;
        const float sc_m1 = (gm1 < M) ? (tile_scale * __ldg(&x_blk_sc[(size_t)gm1 * n_kblk + kb_cur])) : 0.0f;

        uint32_t ps_w[16], neg_w[16];
        uint32_t ws = 0u, we = 0u;
        const uint32_t* g_ent = reinterpret_cast<const uint32_t*>(g_tile + 48) + KRT_POLAR_U32_CNT;
        if (warp == 0) {
            uint32_t lw = (uint32_t)__ldg(&g_tile[16 + lane]);
            we = lw;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, we, off);
                if (lane >= off) we += prev;
            }
            ws = we - lw;
            decode_polar_tile_warp_ldg(reinterpret_cast<const uint32_t*>(g_tile + 48), info_mask_T, dither_T, prefix_popc_T, k0, lane, ps_w, neg_w);
        }

        auto exec_all_warps_mma = [&] __device__ (int ri, const int32_t* sw_base) {
            __syncthreads();
            int32_t iacc[4][4] = {{0}};
            #pragma unroll
            for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                int x_off = wi * 8;
                uint32_t a[4];
                a[0] = (uint32_t)s_x[(wm + g_id)     * K_PACK_BLK + x_off + t_id];
                a[1] = (uint32_t)s_x[(wm + g_id + 8) * K_PACK_BLK + x_off + t_id];
                a[2] = (uint32_t)s_x[(wm + g_id)     * K_PACK_BLK + x_off + t_id + 4];
                a[3] = (uint32_t)s_x[(wm + g_id + 8) * K_PACK_BLK + x_off + t_id + 4];
                const int32_t* sw_wi = sw_base + wi * (32 * 9);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t b[2];
                    b[0] = (uint32_t)sw_wi[(nt * 8 + g_id) * 9 + t_id];
                    b[1] = (uint32_t)sw_wi[(nt * 8 + g_id) * 9 + t_id + 4];
                    mma_m16n8k32_s8(iacc[nt], a, b, iacc[nt]);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int l0 = nt * 8 + t_id * 2 + 0;
                int l1 = nt * 8 + t_id * 2 + 1;
                int r0 = l0 * ROWS_PER_LANE + ri;
                int r1 = l1 * ROWS_PER_LANE + ri;
                s_facc[(wm + g_id)     * BLK_N + r0] = fmaf((float)iacc[nt][0], sc_m0, s_facc[(wm + g_id)     * BLK_N + r0]);
                s_facc[(wm + g_id)     * BLK_N + r1] = fmaf((float)iacc[nt][1], sc_m0, s_facc[(wm + g_id)     * BLK_N + r1]);
                s_facc[(wm + g_id + 8) * BLK_N + r0] = fmaf((float)iacc[nt][2], sc_m1, s_facc[(wm + g_id + 8) * BLK_N + r0]);
                s_facc[(wm + g_id + 8) * BLK_N + r1] = fmaf((float)iacc[nt][3], sc_m1, s_facc[(wm + g_id + 8) * BLK_N + r1]);
            }
            __syncthreads();
        };

        if constexpr (RT_MODE == 0) {
            SmemMsbStream<+1, true> bsA;
            SmemMsbStream<-1, true> bsB;
            if (warp == 0) { bsA.init(g_ent + ws); bsB.init(g_ent + we); }
            #pragma unroll
            for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                if (warp == 0) {
                    #pragma unroll
                    for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                        int w_idx = ri * WORDS_PER_ROW + wi;
                        uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                        int32_t* sw_wi = s_w_full + wi * (32 * 9);
                        #pragma unroll 1
                        for (int g = 0; g < 8; ++g) {
                            uint32_t pA = dev_decode_g2_pair_v2<+1, 0, KRT_LUT_SMEM, true>(bsA, s_fw0, fast_w0, 0u, slow0);
                            uint32_t pB = dev_decode_g2_pair_v2<-1, 0, KRT_LUT_SMEM, true>(bsB, s_fw0, fast_w0, 0u, slow0);
                            sw_wi[lane * 9 + g] = (int32_t)swar_apply_ps_neg(pA | (pB << 16), (pw >> (g * 4)) & 0xFu, (nw >> (g * 4)) & 0xFu);
                        }
                    }
                }
                exec_all_warps_mma(ri, s_w_full);
            }
        } else if constexpr (RT_MODE == 1) {
            constexpr int HALF_ROWS = ROWS_PER_LANE / 2;
            SmemMsbStream<+1, true> bsA; SmemMsbStream<-1, true> bsB;
            uint64_t qbufA = 0ull, qbufB = 0ull; int cntA = 0, cntB = 0;
            if (warp == 0) { bsA.init(g_ent + ws); bsB.init(g_ent + we); }
            #pragma unroll
            for (int ri = 0; ri < HALF_ROWS; ++ri) {
                if (warp == 0) {
                    #pragma unroll
                    for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                        int wA = ri * WORDS_PER_ROW + wi, wB = (ri + HALF_ROWS) * WORDS_PER_ROW + wi;
                        uint32_t pwA = ps_w[wA], nwA = neg_w[wA], pwB = ps_w[wB], nwB = neg_w[wB];
                        int32_t* swA = s_w_full + wi * (32 * 9);
                        int32_t* swB = s_w_alt  + wi * (32 * 9);
                        #pragma unroll 1
                        for (int g = 0; g < 8; ++g) {
                            while (cntA < 4) { qbufA |= ((uint64_t)dev_decode_g3_triple_v2<+1, KRT_LUT_SMEM, true>(bsA, s_fw0, fast_w0, 0u, slow0)) << (cntA * 8); cntA += 3; }
                            while (cntB < 4) { qbufB |= ((uint64_t)dev_decode_g3_triple_v2<-1, KRT_LUT_SMEM, true>(bsB, s_fw0, fast_w0, 0u, slow0)) << (cntB * 8); cntB += 3; }
                            uint32_t pkA = (uint32_t)(qbufA & 0xFFFFFFFFull); qbufA >>= 32; cntA -= 4;
                            uint32_t pkB = (uint32_t)(qbufB & 0xFFFFFFFFull); qbufB >>= 32; cntB -= 4;
                            swA[lane * 9 + g] = (int32_t)swar_apply_ps_neg(pkA, (pwA >> (g * 4)) & 0xFu, (nwA >> (g * 4)) & 0xFu);
                            swB[lane * 9 + g] = (int32_t)swar_apply_ps_neg(pkB, (pwB >> (g * 4)) & 0xFu, (nwB >> (g * 4)) & 0xFu);
                        }
                    }
                }
                exec_all_warps_mma(ri, s_w_full);
                exec_all_warps_mma(ri + HALF_ROWS, s_w_alt);
            }
        } else {
            ModeBStreamState<+1, IS_RLE0, 0, KRT_LUT_SMEM, true> st0;
            ModeBStreamState<-1, IS_RLE1, 1, KRT_LUT_SMEM, true> st1;
            if (warp == 0) { st0.init(g_ent + ws); st1.init(g_ent + we); }
            #pragma unroll
            for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                if (warp == 0) {
                    #pragma unroll
                    for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                        int w_idx = ri * WORDS_PER_ROW + wi;
                        uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                        int32_t* sw_wi = s_w_full + wi * (32 * 9);
                        #pragma unroll 1
                        for (int g = 0; g < 8; ++g) {
                            st0.ensure4(s_fw0, s_fl0, fast_w0, fast_l0, slow0);
                            st1.ensure4(s_fw1, s_fl1, fast_w1, fast_l1, slow1);
                            uint32_t ps4 = (pw >> (g * 4)) & 0xFu;
                            uint32_t pk = 0u;
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                uint32_t wb = ((ps4 >> b) & 1u) ? st1.pop1() : st0.pop1();
                                pk |= wb << (b * 8);
                            }
                            sw_wi[lane * 9 + g] = (int32_t)swar_apply_neg_odd(pk, (nw >> (g * 4)) & 0xFu);
                        }
                    }
                }
                exec_all_warps_mma(ri, s_w_full);
            }
        }
    }

    for (int idx = tid; idx < BM * BLK_N; idx += N_WARPS * 32) {
        int mb = idx / BLK_N;
        int r  = idx - mb * BLK_N;
        int gm = m0 + mb;
        int gn = nb * BLK_N + r;
        if (gm < M && gn < N) {
            y_out[(size_t)gm * (size_t)N + (size_t)gn] = __float2bfloat16_rn(s_facc[idx] * __ldg(&sv[gn]));
        }
    }
}

// ==============================================================================
// 5. R4: PREFILL PASS 1 COALESCED 4-WARP/CTA UNPACK + PASS 2 128x128 4-STAGE
//        XOR-SWIZZLED ldmatrix 1-SYNC L2-SWIZZLED TILE-SCALED TC IGEMM
// ==============================================================================
// Persistent 4-warp/CTA unpack (B_RAW==0):
//   - Loads modal LUT ONCE per CTA (4 warps share s_fw0, 0 redundant reloads across 8K tiles!)
//   - Direct L1/L2 __ldg tile stream (no cp.async tile SMEM -> 16 warps/SM!)
//   - Warp-local SMEM transpose staging flushes 100% coalesced 128B (BLK_K=128) or 64B (BLK_K=64)
//     contiguous rows to w_out, eliminating 32x uncoalesced write amplification!
template<int RT_MODE, int BLK_K, int B_RAW, int IS_RLE0, int IS_RLE1>
__global__ void __launch_bounds__((B_RAW == 0) ? 128 : 32, 4)
k_krt_unpack_nk(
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
    void*           __restrict__ w_out,
    float*          __restrict__ tile_scales,
    int N, int n_kblk, int n_nblk, int k0, int nb_start = 0
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int ROWS_PER_LANE = BLK_N / 32;
    constexpr int WORDS_PER_ROW = BLK_K / 32;
    constexpr int RAW_U32_CNT = 512 * B_RAW;
    constexpr bool USE_LUT13 = (RT_MODE == 0) && (B_RAW == 0);

    extern __shared__ uint8_t smem_dyn[];
    uint32_t* s_fw0   = reinterpret_cast<uint32_t*>(smem_dyn);
    uint16_t* s_lut13 = reinterpret_cast<uint16_t*>(smem_dyn);
    size_t off_b = USE_LUT13 ? 16384u : 4096u;
    uint32_t* s_fw1 = nullptr;
    uint8_t*  s_fl0 = nullptr;
    uint8_t*  s_fl1 = nullptr;
    if constexpr (RT_MODE == 2) {
        s_fw1 = reinterpret_cast<uint32_t*>(smem_dyn + off_b); off_b += 4096u;
        if constexpr (IS_RLE0 == 0) { s_fl0 = smem_dyn + off_b; off_b += 1024u; }
        if constexpr (IS_RLE1 == 0) { s_fl1 = smem_dyn + off_b; off_b += 1024u; }
    }
    (void)s_fw0; (void)s_lut13; (void)s_fw1; (void)s_fl0; (void)s_fl1; (void)RAW_U32_CNT;
    off_b = (off_b + 15u) & ~15u;

    if constexpr (B_RAW == 0) {
        constexpr int K4_BLK = BLK_K / 4;          // 32 (BLK_K=128) or 16 (BLK_K=64)
        constexpr int ROW_STRIDE = K4_BLK + 1;     // +1 padding -> 0 SMEM bank conflicts!
        constexpr int WARP_OUT_U32 = 32 * ROW_STRIDE;

        const int tid  = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        if constexpr (USE_LUT13) {
            krt_build_s_lut13_128t(s_lut13, fast_w0, slow0, tid);
        } else {
            for (int i = tid; i < 1024; i += 128) {
                s_fw0[i] = __ldg(&fast_w0[i]);
                if constexpr (RT_MODE == 2) {
                    s_fw1[i] = __ldg(&fast_w1[i]);
                    if constexpr (IS_RLE0 == 0) s_fl0[i] = __ldg(&fast_l0[i]);
                    if constexpr (IS_RLE1 == 0) s_fl1[i] = __ldg(&fast_l1[i]);
                }
            }
        }
        __syncthreads();

        uint32_t* s_out_w = reinterpret_cast<uint32_t*>(smem_dyn + off_b) + warp * WARP_OUT_U32;
        const int total_tiles = n_nblk * n_kblk;
        const int total_warps = gridDim.x * 4;
        const int K4_tot = (n_kblk * BLK_K) >> 2;
        uint32_t* w_out_u32 = reinterpret_cast<uint32_t*>(w_out);

        auto flush_row_slice = [&] __device__ (int nb, int kb, int ri) {
            __syncwarp();
            if constexpr (BLK_K == 128) {
                const size_t k_off = (size_t)kb * 32u + (size_t)lane;
                #pragma unroll
                for (int r = 0; r < 32; ++r) {
                    int gn = nb * BLK_N + r * ROWS_PER_LANE + ri;
                    if (gn < N) w_out_u32[(size_t)gn * (size_t)K4_tot + k_off] = s_out_w[r * ROW_STRIDE + lane];
                }
            } else {
                const int half_w = lane >> 4;
                const int col16  = lane & 15;
                const size_t k_off = (size_t)kb * 16u + (size_t)col16;
                #pragma unroll
                for (int r = 0; r < 32; r += 2) {
                    int rr = r + half_w;
                    int gn = nb * BLK_N + rr * ROWS_PER_LANE + ri;
                    if (gn < N) w_out_u32[(size_t)gn * (size_t)K4_tot + k_off] = s_out_w[rr * ROW_STRIDE + col16];
                }
            }
            __syncwarp();
        };

        for (int t_id = blockIdx.x * 4 + warp; t_id < total_tiles; t_id += total_warps) {
            const int nb = t_id / n_kblk;
            const int kb = t_id - nb * n_kblk;
            const int t_id_g = (nb_start + nb) * n_kblk + kb;

            uint32_t o0 = __ldg(&tile_off_16b[t_id_g]);
            const uint8_t* g_tile = rt_buf + ((size_t)o0 << 4);
            float ts = __ldg(reinterpret_cast<const float*>(g_tile));
            if (lane == 0 && tile_scales != nullptr) tile_scales[t_id] = ts;

            uint32_t lw = (uint32_t)__ldg(&g_tile[16 + lane]);
            uint32_t we = lw;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, we, off);
                if (lane >= off) we += prev;
            }
            uint32_t ws = we - lw;

            const uint32_t* g_pol = reinterpret_cast<const uint32_t*>(g_tile + 48);
            const uint32_t* g_ent = g_pol + KRT_POLAR_U32_CNT;

            uint32_t ps_w[16], neg_w[16];
            decode_polar_tile_warp_ldg(g_pol, info_mask_T, dither_T, prefix_popc_T, k0, lane, ps_w, neg_w);

            if constexpr (RT_MODE == 0) {
                SmemMsbStream<+1, true> bsA; bsA.init(g_ent + ws);
                SmemMsbStream<-1, true> bsB; bsB.init(g_ent + we);
                #pragma unroll
                for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                    #pragma unroll
                    for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                        int w_idx = ri * WORDS_PER_ROW + wi;
                        uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                        #pragma unroll 1
                        for (int g = 0; g < 8; ++g) {
                            uint32_t pA = dev_decode_g2_pair_13b<+1, true>(bsA, s_lut13, slow0);
                            uint32_t pB = dev_decode_g2_pair_13b<-1, true>(bsB, s_lut13, slow0);
                            s_out_w[lane * ROW_STRIDE + wi * 8 + g] = swar_apply_ps_neg(pA | (pB << 16), (pw >> (g * 4)) & 0xFu, (nw >> (g * 4)) & 0xFu);
                        }
                    }
                    flush_row_slice(nb, kb, ri);
                }
            } else if constexpr (RT_MODE == 1) {
                constexpr int HALF_ROWS = ROWS_PER_LANE / 2;
                SmemMsbStream<+1, true> bsA; bsA.init(g_ent + ws);
                SmemMsbStream<-1, true> bsB; bsB.init(g_ent + we);
                uint64_t qbufA = 0ull, qbufB = 0ull; int cntA = 0, cntB = 0;
                #pragma unroll
                for (int ri = 0; ri < HALF_ROWS; ++ri) {
                    uint32_t tmpB[WORDS_PER_ROW * 8];
                    #pragma unroll
                    for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                        int wA = ri * WORDS_PER_ROW + wi, wB = (ri + HALF_ROWS) * WORDS_PER_ROW + wi;
                        uint32_t pwA = ps_w[wA], nwA = neg_w[wA], pwB = ps_w[wB], nwB = neg_w[wB];
                        #pragma unroll 1
                        for (int g = 0; g < 8; ++g) {
                            while (cntA < 4) { qbufA |= ((uint64_t)dev_decode_g3_triple_v2<+1, KRT_LUT_SMEM, true>(bsA, s_fw0, fast_w0, 0u, slow0)) << (cntA * 8); cntA += 3; }
                            while (cntB < 4) { qbufB |= ((uint64_t)dev_decode_g3_triple_v2<-1, KRT_LUT_SMEM, true>(bsB, s_fw0, fast_w0, 0u, slow0)) << (cntB * 8); cntB += 3; }
                            uint32_t pkA = (uint32_t)(qbufA & 0xFFFFFFFFull); qbufA >>= 32; cntA -= 4;
                            uint32_t pkB = (uint32_t)(qbufB & 0xFFFFFFFFull); qbufB >>= 32; cntB -= 4;
                            s_out_w[lane * ROW_STRIDE + wi * 8 + g] = swar_apply_ps_neg(pkA, (pwA >> (g * 4)) & 0xFu, (nwA >> (g * 4)) & 0xFu);
                            tmpB[wi * 8 + g]                        = swar_apply_ps_neg(pkB, (pwB >> (g * 4)) & 0xFu, (nwB >> (g * 4)) & 0xFu);
                        }
                    }
                    flush_row_slice(nb, kb, ri);
                    #pragma unroll
                    for (int idx = 0; idx < WORDS_PER_ROW * 8; ++idx) s_out_w[lane * ROW_STRIDE + idx] = tmpB[idx];
                    flush_row_slice(nb, kb, ri + HALF_ROWS);
                }
            } else {
                ModeBStreamState<+1, IS_RLE0, 0, KRT_LUT_SMEM, true> st0; st0.init(g_ent + ws);
                ModeBStreamState<-1, IS_RLE1, 1, KRT_LUT_SMEM, true> st1; st1.init(g_ent + we);
                #pragma unroll
                for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
                    #pragma unroll
                    for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                        int w_idx = ri * WORDS_PER_ROW + wi;
                        uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                        #pragma unroll 1
                        for (int g = 0; g < 8; ++g) {
                            st0.ensure4(s_fw0, s_fl0, fast_w0, fast_l0, slow0);
                            st1.ensure4(s_fw1, s_fl1, fast_w1, fast_l1, slow1);
                            uint32_t ps4 = (pw >> (g * 4)) & 0xFu;
                            uint32_t pk = 0u;
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                uint32_t wb = ((ps4 >> b) & 1u) ? st1.pop1() : st0.pop1();
                                pk |= wb << (b * 8);
                            }
                            s_out_w[lane * ROW_STRIDE + wi * 8 + g] = swar_apply_neg_odd(pk, (nw >> (g * 4)) & 0xFu);
                        }
                    }
                    flush_row_slice(nb, kb, ri);
                }
            }
        }
        return;
    } else {
        // High-bitrate B_RAW > 0 (e.g. 6.0-8.0 bpw BF16 unpack)
        uint8_t* s_pkt = smem_dyn + off_b;
        const int lane = threadIdx.x;
        for (int i = lane; i < 1024; i += 32) s_fw0[i] = __ldg(&fast_w0[i]);

        const int t_id = blockIdx.x;
        if (t_id >= n_nblk * n_kblk) return;
        const int nb = t_id / n_kblk;
        const int kb = t_id - nb * n_kblk;
        const int t_id_g = (nb_start + nb) * n_kblk + kb;
        const int K  = n_kblk * BLK_K;
        const uint64_t cache_pol = krt_evict_first_policy();

        uint32_t o0 = __ldg(&tile_off_16b[t_id_g]);
        uint32_t o1 = __ldg(&tile_off_16b[t_id_g + 1]);
        int n16 = (int)(o1 - o0);
        const uint8_t* g_src = rt_buf + ((size_t)o0 << 4);
        for (int i = lane; i < n16; i += 32) cp_async_cg_evict_16(s_pkt + (i << 4), g_src + (i << 4), cache_pol);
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
        const uint32_t* s_raw = s_pol + KRT_POLAR_U32_CNT;
        const uint32_t* s_ent = s_raw + RAW_U32_CNT;

        uint32_t ps_w[16], neg_w[16];
        decode_polar_tile_warp(s_pol, info_mask_T, dither_T, prefix_popc_T, k0, lane, ps_w, neg_w);

        SmemMsbStream<+1> bsA; bsA.init(s_ent + ws);
        SmemMsbStream<-1> bsB; bsB.init(s_ent + we);
        const uint32_t* l_raw = s_raw + lane * (16 * B_RAW);
        #pragma unroll
        for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
            int gn = nb * BLK_N + lane * ROWS_PER_LANE + ri;
            #pragma unroll
            for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                int w_idx = ri * WORDS_PER_ROW + wi;
                uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                #pragma unroll 1
                for (int g = 0; g < 8; ++g) {
                    uint32_t pA = dev_decode_g2_pair_v2<+1, B_RAW>(bsA, s_fw0, fast_w0, 0u, slow0);
                    uint32_t pB = dev_decode_g2_pair_v2<-1, B_RAW>(bsB, s_fw0, fast_w0, 0u, slow0);
                    uint32_t pk = pA | (pB << 16);
                    uint32_t ps4 = (pw >> (g * 4)) & 0xFu, neg4 = (nw >> (g * 4)) & 0xFu;
                    if (gn < N) {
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
    }
}

// Fast 4-Warp Coalesced Dual-Plane INT8 Unpack for High-Bitrate B_RAW > 0 (6.00/8.00 bpw, MODE_A_G2):
// Decomposes exact integer weight w_int = qh * (8 << B_RAW) + wlo into two coalesced INT8 [N, K] planes
// (`w_hi_out`, `w_lo_out`) with zero BF16 mantissa truncation and full nb_start strip support!
template<int BLK_K, int B_RAW>
__global__ void __launch_bounds__(128, 4)
k_krt_unpack_braw_hilo_nk(
    const uint8_t*  __restrict__ rt_buf,
    const uint32_t* __restrict__ tile_off_16b,
    const uint32_t* __restrict__ info_mask_T,
    const uint32_t* __restrict__ dither_T,
    const uint16_t* __restrict__ prefix_popc_T,
    const uint32_t* __restrict__ fast_w0,
    CanonSlowDev                 slow0,
    uint32_t*       __restrict__ w_hi_out,
    uint32_t*       __restrict__ w_lo_out,
    float*          __restrict__ tile_scales,
    int N, int n_kblk, int n_nblk, int k0, int nb_start = 0
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int ROWS_PER_LANE = BLK_N / 32;
    constexpr int WORDS_PER_ROW = BLK_K / 32;
    constexpr int RAW_U32_CNT = 512 * B_RAW;
    constexpr int K4_BLK = BLK_K / 4;
    constexpr int ROW_STRIDE = K4_BLK + 1;
    constexpr int WARP_OUT_U32 = 32 * ROW_STRIDE;

    extern __shared__ uint8_t smem_dyn[];
    uint32_t* s_fw0 = reinterpret_cast<uint32_t*>(smem_dyn);
    uint32_t* s_hi_base = reinterpret_cast<uint32_t*>(smem_dyn + 4096u);
    uint32_t* s_lo_base = s_hi_base + 4u * WARP_OUT_U32;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int i = tid; i < 1024; i += 128) s_fw0[i] = __ldg(&fast_w0[i]);
    __syncthreads();

    uint32_t* s_out_hi = s_hi_base + warp * WARP_OUT_U32;
    uint32_t* s_out_lo = s_lo_base + warp * WARP_OUT_U32;
    const int total_tiles = n_nblk * n_kblk;
    const int total_warps = gridDim.x * 4;
    const int K4_tot = (n_kblk * BLK_K) >> 2;

    auto flush_row_slice_pair = [&] __device__ (int nb, int kb, int ri) {
        __syncwarp();
        if constexpr (BLK_K == 128) {
            const size_t k_off = (size_t)kb * 32u + (size_t)lane;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                int gn = nb * BLK_N + r * ROWS_PER_LANE + ri;
                if (gn < N) {
                    size_t dst_idx = (size_t)gn * (size_t)K4_tot + k_off;
                    w_hi_out[dst_idx] = s_out_hi[r * ROW_STRIDE + lane];
                    w_lo_out[dst_idx] = s_out_lo[r * ROW_STRIDE + lane];
                }
            }
        } else {
            const int half_w = lane >> 4;
            const int col16  = lane & 15;
            const size_t k_off = (size_t)kb * 16u + (size_t)col16;
            #pragma unroll
            for (int r = 0; r < 32; r += 2) {
                int rr = r + half_w;
                int gn = nb * BLK_N + rr * ROWS_PER_LANE + ri;
                if (gn < N) {
                    size_t dst_idx = (size_t)gn * (size_t)K4_tot + k_off;
                    w_hi_out[dst_idx] = s_out_hi[rr * ROW_STRIDE + col16];
                    w_lo_out[dst_idx] = s_out_lo[rr * ROW_STRIDE + col16];
                }
            }
        }
        __syncwarp();
    };

    for (int t_id = blockIdx.x * 4 + warp; t_id < total_tiles; t_id += total_warps) {
        const int nb = t_id / n_kblk;
        const int kb = t_id - nb * n_kblk;
        const int t_id_g = (nb_start + nb) * n_kblk + kb;

        uint32_t o0 = __ldg(&tile_off_16b[t_id_g]);
        const uint8_t* g_tile = rt_buf + ((size_t)o0 << 4);
        float ts = __ldg(reinterpret_cast<const float*>(g_tile));
        if (lane == 0 && tile_scales != nullptr) tile_scales[t_id] = ts;

        uint32_t lw = (uint32_t)__ldg(&g_tile[16 + lane]);
        uint32_t we = lw;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, we, off);
            if (lane >= off) we += prev;
        }
        uint32_t ws = we - lw;

        const uint32_t* g_pol = reinterpret_cast<const uint32_t*>(g_tile + 48);
        const uint32_t* g_raw = g_pol + KRT_POLAR_U32_CNT;
        const uint32_t* g_ent = g_raw + RAW_U32_CNT;

        uint32_t ps_w[16], neg_w[16];
        decode_polar_tile_warp_ldg(g_pol, info_mask_T, dither_T, prefix_popc_T, k0, lane, ps_w, neg_w);

        SmemMsbStream<+1, true> bsA; bsA.init(g_ent + ws);
        SmemMsbStream<-1, true> bsB; bsB.init(g_ent + we);
        const uint32_t* l_raw = g_raw + lane * (16 * B_RAW);
        #pragma unroll
        for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
            #pragma unroll
            for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                int w_idx = ri * WORDS_PER_ROW + wi;
                uint32_t pw = ps_w[w_idx], nw = neg_w[w_idx];
                #pragma unroll 1
                for (int g = 0; g < 8; ++g) {
                    uint32_t pA = dev_decode_g2_pair_v2<+1, B_RAW, KRT_LUT_SMEM, true>(bsA, s_fw0, fast_w0, 0u, slow0);
                    uint32_t pB = dev_decode_g2_pair_v2<-1, B_RAW, KRT_LUT_SMEM, true>(bsB, s_fw0, fast_w0, 0u, slow0);
                    uint32_t pk = pA | (pB << 16);
                    uint32_t ps4 = (pw >> (g * 4)) & 0xFu, neg4 = (nw >> (g * 4)) & 0xFu;
                    uint32_t pk_hi = 0u;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        int qh = (int)(int8_t)((pk >> (b * 8)) & 0xFFu);
                        if ((neg4 >> b) & 1u) qh = -qh;
                        pk_hi |= ((uint32_t)(uint8_t)(int8_t)qh) << (b * 8);
                    }
                    uint32_t pk_lo = build_raw_lo_i8x4<B_RAW, true>(l_raw, w_idx * 32 + g * 4, ps4, neg4);
                    s_out_hi[lane * ROW_STRIDE + wi * 8 + g] = pk_hi;
                    s_out_lo[lane * ROW_STRIDE + wi * 8 + g] = pk_lo;
                }
            }
            flush_row_slice_pair(nb, kb, ri);
        }
    }
}

// Fast Zero-LUT Unpack for MODE_C_BP3E4 (RT_MODE == 3) -> Coalesced INT8 [N, K]
template<int BLK_K>
__global__ void __launch_bounds__(128, 6)
k_krt_unpack_bp3e4_nk(
    const uint8_t*  __restrict__ rt_buf,
    const uint32_t* __restrict__ tile_off_16b,
    const uint32_t* __restrict__ info_mask_T,
    const uint32_t* __restrict__ dither_T,
    const uint16_t* __restrict__ prefix_popc_T,
    void*           __restrict__ w_out,
    float*          __restrict__ tile_scales,
    int N, int n_kblk, int n_nblk, int k0, int nb_start = 0
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int ROWS_PER_LANE = BLK_N / 32;
    constexpr int WORDS_PER_ROW = BLK_K / 32;
    constexpr int K4_BLK = BLK_K / 4;
    constexpr int ROW_STRIDE = K4_BLK + 1;
    constexpr int WARP_OUT_U32 = 32 * ROW_STRIDE;

    extern __shared__ uint32_t s_out_all[];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t* s_out_w = s_out_all + warp * WARP_OUT_U32;

    const int total_tiles = n_nblk * n_kblk;
    const int total_warps = gridDim.x * 4;
    const int K4_tot = (n_kblk * BLK_K) >> 2;
    uint32_t* w_out_u32 = reinterpret_cast<uint32_t*>(w_out);

    auto flush_row_slice = [&] __device__ (int nb, int kb, int ri) {
        __syncwarp();
        if constexpr (BLK_K == 128) {
            const size_t k_off = (size_t)kb * 32u + (size_t)lane;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                int gn = nb * BLK_N + r * ROWS_PER_LANE + ri;
                if (gn < N) w_out_u32[(size_t)gn * (size_t)K4_tot + k_off] = s_out_w[r * ROW_STRIDE + lane];
            }
        } else {
            const int half_w = lane >> 4;
            const int col16  = lane & 15;
            const size_t k_off = (size_t)kb * 16u + (size_t)col16;
            #pragma unroll
            for (int r = 0; r < 32; r += 2) {
                int rr = r + half_w;
                int gn = nb * BLK_N + rr * ROWS_PER_LANE + ri;
                if (gn < N) w_out_u32[(size_t)gn * (size_t)K4_tot + k_off] = s_out_w[rr * ROW_STRIDE + col16];
            }
        }
        __syncwarp();
    };

    for (int t_id = blockIdx.x * 4 + warp; t_id < total_tiles; t_id += total_warps) {
        const int nb = t_id / n_kblk;
        const int kb = t_id - nb * n_kblk;
        const int t_id_g = (nb_start + nb) * n_kblk + kb;

        uint32_t o0 = __ldg(&tile_off_16b[t_id_g]);
        const uint8_t* g_tile = rt_buf + ((size_t)o0 << 4);
        float ts = __ldg(reinterpret_cast<const float*>(g_tile));
        if (lane == 0 && tile_scales != nullptr) tile_scales[t_id] = ts;

        uint32_t lw = (uint32_t)__ldg(&g_tile[16 + lane]);
        uint32_t we = lw;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, we, off);
            if (lane >= off) we += prev;
        }
        uint32_t ws = we - lw;

        const uint32_t* g_pol = reinterpret_cast<const uint32_t*>(g_tile + 48);
        const uint32_t* g_bp  = g_pol + KRT_POLAR_U32_CNT;
        const uint32_t* g_esc = g_bp + (16u * 3u * 32u);

        uint32_t ps_w[16], neg_w[16];
        decode_polar_tile_warp_ldg(g_pol, info_mask_T, dither_T, prefix_popc_T, k0, lane, ps_w, neg_w);

        LsbNib4Stream esc_bs;
        esc_bs.init(g_esc + ws);

        #pragma unroll
        for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
            #pragma unroll
            for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                int w_idx = ri * WORDS_PER_ROW + wi;
                uint32_t p0 = __ldg(&g_bp[(w_idx * 3 + 0) * 32 + lane]);
                uint32_t p1 = __ldg(&g_bp[(w_idx * 3 + 1) * 32 + lane]);
                uint32_t p2 = __ldg(&g_bp[(w_idx * 3 + 2) * 32 + lane]);
                uint32_t pw = ps_w[w_idx];
                uint32_t nw = neg_w[w_idx];

                uint32_t* dst_wi = s_out_w + lane * ROW_STRIDE + wi * 8;
                uint32_t s0 = p0, s1 = p1, s2 = p2, sp = pw, sn = nw;
                #pragma unroll 1
                for (int g = 0; g < 8; ++g) {
                    dst_wi[g] = swar_bp3_4w(s0, s1, s2, sp, sn);
                    s0 >>= 4; s1 >>= 4; s2 >>= 4; sp >>= 4; sn >>= 4;
                }
                int8_t* dst_bytes = reinterpret_cast<int8_t*>(dst_wi);
                uint32_t em = p0 & p1 & p2;
                while (em) {
                    int bit = __ffs(em) - 1;
                    em &= em - 1u;
                    int q_true = esc_bs.read_esc_q();
                    int ps = (int)((pw >> bit) & 1u);
                    int ng = (int)((nw >> bit) & 1u);
                    int wv = (q_true << 3) + (ps << 1) + 1;
                    if (ng) wv = -wv;
                    dst_bytes[bit] = (int8_t)wv;
                }
            }
            flush_row_slice(nb, kb, ri);
        }
    }
}

// Ultra-Fast Unpack for MODE_D_NP4P1 (RT_MODE == 4, v5 zero-stack) -> Coalesced INT8 [N, K]
template<int BLK_K, bool FAST_PS>
__global__ void __launch_bounds__(128, 4)
k_krt_unpack_np4p1_nk(
    const uint8_t*  __restrict__ rt_buf,
    const uint32_t* __restrict__ tile_off_16b,
    const uint32_t* __restrict__ ps_fast_tbl,
    const uint32_t* __restrict__ info_mask_T,
    const uint32_t* __restrict__ dither_T,
    const uint16_t* __restrict__ prefix_popc_T,
    void*           __restrict__ w_out,
    float*          __restrict__ tile_scales,
    int N, int n_kblk, int n_nblk, int nb_start = 0
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int ROWS_PER_LANE = BLK_N / 32;
    constexpr int WORDS_PER_ROW = BLK_K / 32;
    constexpr int K4_BLK = BLK_K / 4;
    constexpr int ROW_STRIDE = K4_BLK + 1;
    constexpr int WARP_OUT_U32 = 32 * ROW_STRIDE;

    __shared__ uint32_t s_ps[4][16][32];
    extern __shared__ uint32_t s_out_all[];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t* s_out_w = s_out_all + warp * WARP_OUT_U32;

    const int total_tiles = n_nblk * n_kblk;
    const int total_warps = gridDim.x * 4;
    const int K4_tot = (n_kblk * BLK_K) >> 2;
    uint32_t* w_out_u32 = reinterpret_cast<uint32_t*>(w_out);

    auto flush_row_slice = [&] __device__ (int nb, int kb, int ri) {
        __syncwarp();
        if constexpr (BLK_K == 128) {
            const size_t k_off = (size_t)kb * 32u + (size_t)lane;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                int gn = nb * BLK_N + r * ROWS_PER_LANE + ri;
                if (gn < N) w_out_u32[(size_t)gn * (size_t)K4_tot + k_off] = s_out_w[r * ROW_STRIDE + lane];
            }
        } else {
            const int half_w = lane >> 4;
            const int col16  = lane & 15;
            const size_t k_off = (size_t)kb * 16u + (size_t)col16;
            #pragma unroll
            for (int r = 0; r < 32; r += 2) {
                int rr = r + half_w;
                int gn = nb * BLK_N + rr * ROWS_PER_LANE + ri;
                if (gn < N) w_out_u32[(size_t)gn * (size_t)K4_tot + k_off] = s_out_w[rr * ROW_STRIDE + col16];
            }
        }
        __syncwarp();
    };

    for (int t_id = blockIdx.x * 4 + warp; t_id < total_tiles; t_id += total_warps) {
        const int nb = t_id / n_kblk;
        const int kb = t_id - nb * n_kblk;
        const int t_id_g = (nb_start + nb) * n_kblk + kb;

        uint32_t o0 = __ldg(&tile_off_16b[t_id_g]);
        const uint8_t* g_tile = rt_buf + ((size_t)o0 << 4);
        float ts = __ldg(reinterpret_cast<const float*>(g_tile));
        if (lane == 0 && tile_scales != nullptr) tile_scales[t_id] = ts;
        const bool has_esc = (__ldg(reinterpret_cast<const uint16_t*>(g_tile + 6)) != 0u);

        const uint32_t* g_pol = reinterpret_cast<const uint32_t*>(g_tile + 16);
        const uint4*    g_nib = reinterpret_cast<const uint4*>(g_pol + KRT_POLAR_PS_U32_CNT);
        const uint32_t* g_esc = reinterpret_cast<const uint32_t*>(g_nib + 16u * 32u);

        {
            uint32_t ps_w[16];
            decode_polar_ps_only_warp_ldg<FAST_PS>(g_pol, ps_fast_tbl, info_mask_T, dither_T, prefix_popc_T, lane, ps_w);
            #pragma unroll
            for (int i = 0; i < 16; ++i) s_ps[warp][i][lane] = ps_w[i];
        }

        WarpStridedNib4Stream esc_bs;
        if (has_esc) esc_bs.init(g_esc + lane);

        #pragma unroll 1
        for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
            uint32_t row_em[WORDS_PER_ROW];
            uint32_t any_row_esc = 0u;
            uint4 q_cur = __ldcs(&g_nib[(ri * WORDS_PER_ROW) * 32 + lane]);
            #pragma unroll
            for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                int w_idx = ri * WORDS_PER_ROW + wi;
                uint4 q_nxt;
                if (wi + 1 < WORDS_PER_ROW) q_nxt = __ldcs(&g_nib[(w_idx + 1) * 32 + lane]);
                uint32_t pw = s_ps[warp][w_idx][lane];
                uint32_t* dst_wi = s_out_w + lane * ROW_STRIDE + wi * 8;
                auto step_unp = [&] __device__ (uint32_t pk, int j) -> uint32_t {
                    uint32_t lo = ((pk << 2) & 0x3C3C3C3Cu) | swar_spread_ps4_alu(pw);
                    uint32_t hi = ((pk >> 2) & 0x3C3C3C3Cu) | swar_spread_ps4_alu(pw >> 4);
                    pw >>= 8;
                    dst_wi[j * 2 + 0] = (lo + 0x61616161u) ^ 0x80808080u;
                    dst_wi[j * 2 + 1] = (hi + 0x61616161u) ^ 0x80808080u;
                    return swar_pack_em8_u32(pk);
                };
                uint32_t em32 = step_unp(q_cur.x, 0);
                em32 |= step_unp(q_cur.y, 1) << 8;
                em32 |= step_unp(q_cur.z, 2) << 16;
                em32 |= step_unp(q_cur.w, 3) << 24;
                row_em[wi] = em32;
                any_row_esc |= em32;
                if (wi + 1 < WORDS_PER_ROW) q_cur = q_nxt;
            }
            if (has_esc && __any_sync(0xFFFFFFFFu, any_row_esc != 0u)) {
                int8_t* row_bytes = reinterpret_cast<int8_t*>(s_out_w + lane * ROW_STRIDE);
                int wi_c = 0;
                uint32_t cur_em = row_em[0];
                while (cur_em == 0u && ++wi_c < WORDS_PER_ROW) {
                    #pragma unroll
                    for (int w = 0; w < WORDS_PER_ROW; ++w) if (w == wi_c) cur_em = row_em[w];
                }
                while (cur_em != 0u) {
                    int bit = __ffs(cur_em) - 1;
                    cur_em &= cur_em - 1u;
                    int w_off = (bit & 24) | ((bit & 1) << 2) | ((bit & 6) >> 1);
                    int dk = esc_bs.read_esc_dk_np4();
                    int pos_b = wi_c * 32 + w_off;
                    row_bytes[pos_b] = (int8_t)((int)row_bytes[pos_b] + (dk << 2));
                    while (cur_em == 0u && ++wi_c < WORDS_PER_ROW) {
                        #pragma unroll
                        for (int w = 0; w < WORDS_PER_ROW; ++w) if (w == wi_c) cur_em = row_em[w];
                    }
                }
            }
            flush_row_slice(nb, kb, ri);
        }
    }
}

// Zero-Polar Unpack for MODE_E_ZP4 (RT_MODE == 5, v5) -> Coalesced INT8 [N, K]
// Carry-free signed bias -15 (Lean 4 Theorem 20): ((2*u) + 0x71) ^ 0x80 == 2*u - 15!
template<int BLK_K>
__global__ void __launch_bounds__(128, 6)
k_krt_unpack_zp4_nk(
    const uint8_t*  __restrict__ rt_buf,
    const uint32_t* __restrict__ tile_off_16b,
    void*           __restrict__ w_out,
    float*          __restrict__ tile_scales,
    int N, int n_kblk, int n_nblk, int nb_start = 0
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int ROWS_PER_LANE = BLK_N / 32;
    constexpr int WORDS_PER_ROW = BLK_K / 32;
    constexpr int K4_BLK = BLK_K / 4;
    constexpr int ROW_STRIDE = K4_BLK + 1;
    constexpr int WARP_OUT_U32 = 32 * ROW_STRIDE;

    extern __shared__ uint32_t s_out_all[];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t* s_out_w = s_out_all + warp * WARP_OUT_U32;

    const int total_tiles = n_nblk * n_kblk;
    const int total_warps = gridDim.x * 4;
    const int K4_tot = (n_kblk * BLK_K) >> 2;
    uint32_t* w_out_u32 = reinterpret_cast<uint32_t*>(w_out);

    auto flush_row_slice = [&] __device__ (int nb, int kb, int ri) {
        __syncwarp();
        if constexpr (BLK_K == 128) {
            const size_t k_off = (size_t)kb * 32u + (size_t)lane;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                int gn = nb * BLK_N + r * ROWS_PER_LANE + ri;
                if (gn < N) w_out_u32[(size_t)gn * (size_t)K4_tot + k_off] = s_out_w[r * ROW_STRIDE + lane];
            }
        } else {
            const int half_w = lane >> 4;
            const int col16  = lane & 15;
            const size_t k_off = (size_t)kb * 16u + (size_t)col16;
            #pragma unroll
            for (int r = 0; r < 32; r += 2) {
                int rr = r + half_w;
                int gn = nb * BLK_N + rr * ROWS_PER_LANE + ri;
                if (gn < N) w_out_u32[(size_t)gn * (size_t)K4_tot + k_off] = s_out_w[rr * ROW_STRIDE + col16];
            }
        }
        __syncwarp();
    };

    for (int t_id = blockIdx.x * 4 + warp; t_id < total_tiles; t_id += total_warps) {
        const int nb = t_id / n_kblk;
        const int kb = t_id - nb * n_kblk;
        const int t_id_g = (nb_start + nb) * n_kblk + kb;

        uint32_t o0 = __ldg(&tile_off_16b[t_id_g]);
        const uint8_t* g_tile = rt_buf + ((size_t)o0 << 4);
        float ts = __ldg(reinterpret_cast<const float*>(g_tile));
        if (lane == 0 && tile_scales != nullptr) tile_scales[t_id] = ts;

        const uint4* g_nib = reinterpret_cast<const uint4*>(g_tile + 16);

        #pragma unroll 1
        for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
            uint4 q_cur = __ldcs(&g_nib[(ri * WORDS_PER_ROW) * 32 + lane]);
            #pragma unroll
            for (int wi = 0; wi < WORDS_PER_ROW; ++wi) {
                int w_idx = ri * WORDS_PER_ROW + wi;
                uint4 q_nxt;
                if (wi + 1 < WORDS_PER_ROW) q_nxt = __ldcs(&g_nib[(w_idx + 1) * 32 + lane]);
                uint32_t* dst_wi = s_out_w + lane * ROW_STRIDE + wi * 8;
                auto step_uzp4 = [&] __device__ (uint32_t pk, int j_off) {
                    uint32_t lo = (pk << 1) & 0x1E1E1E1Eu;
                    uint32_t hi = (pk >> 3) & 0x1E1E1E1Eu;
                    dst_wi[j_off + 0] = (lo + 0x71717171u) ^ 0x80808080u;
                    dst_wi[j_off + 1] = (hi + 0x71717171u) ^ 0x80808080u;
                };
                step_uzp4(q_cur.x, 0);
                step_uzp4(q_cur.y, 2);
                step_uzp4(q_cur.z, 4);
                step_uzp4(q_cur.w, 6);
                if (wi + 1 < WORDS_PER_ROW) q_cur = q_nxt;
            }
            flush_row_slice(nb, kb, ri);
        }
    }
}

// v5 K_STAGE=64 High-Occupancy Prefill TC IGEMM: 128x64, 3-Stage cp.async.cg + 2-Bit XOR Swizzle + ldmatrix
// Halves __syncthreads() barriers, eliminates idle load threads on B, doubles MMA burst (16 MMAs/sync),
// and fits 2 CTAs/SM (16 warps/SM) in 36 KB static SMEM (72 KB/SM <= 99 KB across sm_80..sm_120)!
template<int BLK_K>
__global__ void __launch_bounds__(256, 2)
k_krt_igemm_v4_128x64_k64(
    const int32_t* __restrict__ A_i8_pack,   // [M, K / 4]
    const int32_t* __restrict__ B_i8_pack,   // [N, K / 4]
    const float*   __restrict__ x_blk_sc,    // [M, n_kblk]
    const float*   __restrict__ tile_scales, // [n_nblk, n_kblk]
    const float*   __restrict__ sv,          // [N]
    __nv_bfloat16* __restrict__ C_bf16,      // [M, ldc] (ldc == N if ldc <= 0)
    int M, int N, int K, int ldc = 0
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int K64_STEPS = BLK_K / 64; // 2 (BLK_K=128) or 1 (BLK_K=64)
    constexpr int STAGES = 3;
    constexpr int GROUP_M = 8;

    // 3 stages x (128x16 + 64x16) int32s = 36 KB SMEM/CTA -> 72 KB/SM at 2 CTAs/SM (0 opt-in needed!)
    __shared__ __align__(16) int32_t s_a[STAGES][128][16];
    __shared__ __align__(16) int32_t s_b[STAGES][64][16];

    const int grid_m = (M + 127) >> 7;
    const int grid_n = (N + 63) >> 6;
    const int lin_id = blockIdx.y * grid_n + blockIdx.x;
    const int grp_sz = GROUP_M * grid_n;
    const int grp_id = lin_id / grp_sz;
    const int first_m = grp_id * GROUP_M;
    const int cur_gm = min(grid_m - first_m, GROUP_M);
    const int in_grp = lin_id - grp_id * grp_sz;
    const int bm = first_m + (in_grp % cur_gm);
    const int bn = in_grp / cur_gm;
    if (bm >= grid_m || bn >= grid_n) return;

    const int m_base = bm << 7;
    const int n_base = bn << 6;
    const int nb = n_base / BLK_N;
    const int n_kblk = K / BLK_K;
    const int total_k64 = K >> 6;
    const int K4 = K >> 2;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1; // 0..3 (32 M-rows each)
    const int wn   = warp & 1;  // 0..1 (32 N-cols each)
    const int g_id = lane >> 2;
    const int t_id = lane & 3;

    const int a_lane_r  = lane & 15;
    const int a_lane_ch = (lane >> 4) & 1;
    const int b_lane_r  = lane & 7;
    const int b_lane_ch = (lane >> 3) & 1;

    // 256 threads = 64 rows x 4 chunks (16B each): ZERO idle threads for both A (2x64 rows) & B (64 rows)!
    const int ld_r      = tid >> 2;       // 0..63
    const int ld_ch     = tid & 3;        // 0..3
    const int ld_c4     = ld_ch << 2;     // 0, 4, 8, 12
    const int ld_swz_c4 = (ld_ch ^ ((ld_r >> 1) & 3)) << 2; // 2-bit XOR swizzle -> 0 bank conflicts!
    const int gm_ld0    = m_base + ld_r;
    const int gm_ld1    = m_base + ld_r + 64;
    const int gn_ld     = n_base + ld_r;
    const bool pred_a0  = (gm_ld0 < M);
    const bool pred_a1  = (gm_ld1 < M);
    const bool pred_b   = (gn_ld < N);
    const int32_t* a_row0 = A_i8_pack + (size_t)(pred_a0 ? gm_ld0 : 0) * (size_t)K4;
    const int32_t* a_row1 = A_i8_pack + (size_t)(pred_a1 ? gm_ld1 : 0) * (size_t)K4;
    const int32_t* b_row  = B_i8_pack + (size_t)(pred_b  ? gn_ld  : 0) * (size_t)K4;

    auto issue_k64 = [&] __device__ (int k64_global, int stg) {
        int k4_off = k64_global * 16 + ld_c4;
        cp_async_cg_16_pred(&s_a[stg][ld_r][ld_swz_c4],      a_row0 + k4_off, pred_a0);
        cp_async_cg_16_pred(&s_a[stg][ld_r + 64][ld_swz_c4], a_row1 + k4_off, pred_a1);
        cp_async_cg_16_pred(&s_b[stg][ld_r][ld_swz_c4],      b_row  + k4_off, pred_b);
        cp_async_commit();
    };

    float facc[2][4][4];
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm)
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn)
            facc[tm][tn][0] = facc[tm][tn][1] = facc[tm][tn][2] = facc[tm][tn][3] = 0.0f;

    for (int p = 0; p < STAGES - 1 && p < total_k64; ++p) {
        issue_k64(p, p);
    }

    for (int kb = 0; kb < n_kblk; ++kb) {
        int32_t iacc[2][4][4];
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm)
            #pragma unroll
            for (int tn = 0; tn < 4; ++tn)
                iacc[tm][tn][0] = iacc[tm][tn][1] = iacc[tm][tn][2] = iacc[tm][tn][3] = 0;

        #pragma unroll
        for (int ks64 = 0; ks64 < K64_STEPS; ++ks64) {
            const int k64_g = kb * K64_STEPS + ks64;
            const int stg   = k64_g % STAGES;
            const int pref  = k64_g + (STAGES - 1);
            if (pref < total_k64) {
                cp_async_wait<STAGES - 2>();
                __syncthreads();
                issue_k64(pref, pref % STAGES);
            } else {
                cp_async_wait<0>();
                __syncthreads();
            }

            // Two back-to-back k=32 MMA bursts (16 mma instructions) per single __syncthreads()!
            #pragma unroll
            for (int ksub = 0; ksub < 2; ++ksub) {
                uint32_t a_frag[2][4];
                #pragma unroll
                for (int tm = 0; tm < 2; ++tm) {
                    int r  = wm * 32 + tm * 16 + a_lane_r;
                    int ch = (ksub << 1) | a_lane_ch;
                    int c4 = (ch ^ ((r >> 1) & 3)) << 2;
                    ldmatrix_x4_b16(a_frag[tm], &s_a[stg][r][c4]);
                }
                #pragma unroll
                for (int tn = 0; tn < 4; ++tn) {
                    int c  = wn * 32 + tn * 8 + b_lane_r;
                    int ch = (ksub << 1) | b_lane_ch;
                    int c4 = (ch ^ ((c >> 1) & 3)) << 2;
                    uint32_t b_frag[2];
                    ldmatrix_x2_b16(b_frag, &s_b[stg][c][c4]);
                    #pragma unroll
                    for (int tm = 0; tm < 2; ++tm) {
                        mma_m16n8k32_s8(iacc[tm][tn], a_frag[tm], b_frag, iacc[tm][tn]);
                    }
                }
            }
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

    const int out_stride = (ldc > 0) ? ldc : N;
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
                if (gm0 < M) C_bf16[(size_t)gm0 * out_stride + gn0] = __float2bfloat16_rn(facc[tm][tn][0] * s0);
                if (gm1 < M) C_bf16[(size_t)gm1 * out_stride + gn0] = __float2bfloat16_rn(facc[tm][tn][2] * s0);
            }
            if (gn1 < N) {
                float s1 = __ldg(&sv[gn1]);
                if (gm0 < M) C_bf16[(size_t)gm0 * out_stride + gn1] = __float2bfloat16_rn(facc[tm][tn][1] * s1);
                if (gm1 < M) C_bf16[(size_t)gm1 * out_stride + gn1] = __float2bfloat16_rn(facc[tm][tn][3] * s1);
            }
        }
    }
}

// v5 Dual-Plane INT8 Tensor-Core Prefill IGEMM for High-Bitrate B_RAW > 0 (6.00/8.00 bpw):
// Exact parity with M=1 Stream-K: w_int = w_hi * hi_shift + w_lo, 2-stage cp.async.cg in 32 KB SMEM (2 CTAs/SM, 0 opt-in).
template<int BLK_K>
__global__ void __launch_bounds__(256, 2)
k_krt_igemm_v4_hilo_128x64_k64(
    const int32_t* __restrict__ A_i8_pack,   // [M, K / 4]
    const int32_t* __restrict__ B_hi_pack,   // [N, K / 4]
    const int32_t* __restrict__ B_lo_pack,   // [N, K / 4]
    const float*   __restrict__ x_blk_sc,    // [M, n_kblk]
    const float*   __restrict__ tile_scales, // [n_nblk, n_kblk]
    const float*   __restrict__ sv,          // [N]
    __nv_bfloat16* __restrict__ C_bf16,      // [M, ldc] (ldc == N if ldc <= 0)
    int hi_shift,
    int M, int N, int K, int ldc = 0
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int K64_STEPS = BLK_K / 64;
    constexpr int GROUP_M = 8;

    // 2 stages x (128x16 + 64x16 + 64x16) int32s = 32 KB static SMEM/CTA (2 CTAs/SM = 64 KB <= 99 KB)
    __shared__ __align__(16) int32_t s_a[2][128][16];
    __shared__ __align__(16) int32_t s_b_hi[2][64][16];
    __shared__ __align__(16) int32_t s_b_lo[2][64][16];

    const int grid_m = (M + 127) >> 7;
    const int grid_n = (N + 63) >> 6;
    const int lin_id = blockIdx.y * grid_n + blockIdx.x;
    const int grp_sz = GROUP_M * grid_n;
    const int grp_id = lin_id / grp_sz;
    const int first_m = grp_id * GROUP_M;
    const int cur_gm = min(grid_m - first_m, GROUP_M);
    const int in_grp = lin_id - grp_id * grp_sz;
    const int bm = first_m + (in_grp % cur_gm);
    const int bn = in_grp / cur_gm;
    if (bm >= grid_m || bn >= grid_n) return;

    const int m_base = bm << 7;
    const int n_base = bn << 6;
    const int nb = n_base / BLK_N;
    const int n_kblk = K / BLK_K;
    const int total_k64 = K >> 6;
    const int K4 = K >> 2;
    const float hi_shift_f = (float)hi_shift;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int g_id = lane >> 2;
    const int t_id = lane & 3;

    const int a_lane_r  = lane & 15;
    const int a_lane_ch = (lane >> 4) & 1;
    const int b_lane_r  = lane & 7;
    const int b_lane_ch = (lane >> 3) & 1;

    const int ld_r      = tid >> 2;
    const int ld_ch     = tid & 3;
    const int ld_c4     = ld_ch << 2;
    const int ld_swz_c4 = (ld_ch ^ ((ld_r >> 1) & 3)) << 2;
    const int gm_ld0    = m_base + ld_r;
    const int gm_ld1    = m_base + ld_r + 64;
    const int gn_ld     = n_base + ld_r;
    const bool pred_a0  = (gm_ld0 < M);
    const bool pred_a1  = (gm_ld1 < M);
    const bool pred_b   = (gn_ld < N);
    const int32_t* a_row0   = A_i8_pack + (size_t)(pred_a0 ? gm_ld0 : 0) * (size_t)K4;
    const int32_t* a_row1   = A_i8_pack + (size_t)(pred_a1 ? gm_ld1 : 0) * (size_t)K4;
    const int32_t* b_hi_row = B_hi_pack + (size_t)(pred_b  ? gn_ld  : 0) * (size_t)K4;
    const int32_t* b_lo_row = B_lo_pack + (size_t)(pred_b  ? gn_ld  : 0) * (size_t)K4;

    auto issue_k64 = [&] __device__ (int k64_global, int stg) {
        int k4_off = k64_global * 16 + ld_c4;
        cp_async_cg_16_pred(&s_a[stg][ld_r][ld_swz_c4],      a_row0   + k4_off, pred_a0);
        cp_async_cg_16_pred(&s_a[stg][ld_r + 64][ld_swz_c4], a_row1   + k4_off, pred_a1);
        cp_async_cg_16_pred(&s_b_hi[stg][ld_r][ld_swz_c4],   b_hi_row + k4_off, pred_b);
        cp_async_cg_16_pred(&s_b_lo[stg][ld_r][ld_swz_c4],   b_lo_row + k4_off, pred_b);
        cp_async_commit();
    };

    float facc[2][4][4];
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm)
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn)
            facc[tm][tn][0] = facc[tm][tn][1] = facc[tm][tn][2] = facc[tm][tn][3] = 0.0f;

    if (total_k64 > 0) {
        issue_k64(0, 0);
    }

    for (int kb = 0; kb < n_kblk; ++kb) {
        const float ts = __ldg(&tile_scales[(size_t)nb * n_kblk + kb]);
        float sc0_arr[2], sc1_arr[2];
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            int gm0 = m_base + wm * 32 + tm * 16 + g_id;
            int gm1 = gm0 + 8;
            sc0_arr[tm] = (gm0 < M) ? (ts * __ldg(&x_blk_sc[(size_t)gm0 * n_kblk + kb])) : 0.0f;
            sc1_arr[tm] = (gm1 < M) ? (ts * __ldg(&x_blk_sc[(size_t)gm1 * n_kblk + kb])) : 0.0f;
        }

        #pragma unroll
        for (int ks64 = 0; ks64 < K64_STEPS; ++ks64) {
            const int k64_g = kb * K64_STEPS + ks64;
            const int stg   = k64_g & 1;
            const int pref  = k64_g + 1;
            if (pref < total_k64) {
                issue_k64(pref, pref & 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            int32_t iacc[2][4][4];
            // Pass 1: HI plane (scaled by hi_shift = 8 << B_RAW)
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm)
                #pragma unroll
                for (int tn = 0; tn < 4; ++tn)
                    iacc[tm][tn][0] = iacc[tm][tn][1] = iacc[tm][tn][2] = iacc[tm][tn][3] = 0;

            #pragma unroll
            for (int ksub = 0; ksub < 2; ++ksub) {
                uint32_t a_frag[2][4];
                #pragma unroll
                for (int tm = 0; tm < 2; ++tm) {
                    int r  = wm * 32 + tm * 16 + a_lane_r;
                    int ch = (ksub << 1) | a_lane_ch;
                    int c4 = (ch ^ ((r >> 1) & 3)) << 2;
                    ldmatrix_x4_b16(a_frag[tm], &s_a[stg][r][c4]);
                }
                #pragma unroll
                for (int tn = 0; tn < 4; ++tn) {
                    int c  = wn * 32 + tn * 8 + b_lane_r;
                    int ch = (ksub << 1) | b_lane_ch;
                    int c4 = (ch ^ ((c >> 1) & 3)) << 2;
                    uint32_t b_frag[2];
                    ldmatrix_x2_b16(b_frag, &s_b_hi[stg][c][c4]);
                    #pragma unroll
                    for (int tm = 0; tm < 2; ++tm) {
                        mma_m16n8k32_s8(iacc[tm][tn], a_frag[tm], b_frag, iacc[tm][tn]);
                    }
                }
            }
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                float sc0_h = sc0_arr[tm] * hi_shift_f;
                float sc1_h = sc1_arr[tm] * hi_shift_f;
                #pragma unroll
                for (int tn = 0; tn < 4; ++tn) {
                    facc[tm][tn][0] = fmaf((float)iacc[tm][tn][0], sc0_h, facc[tm][tn][0]);
                    facc[tm][tn][1] = fmaf((float)iacc[tm][tn][1], sc0_h, facc[tm][tn][1]);
                    facc[tm][tn][2] = fmaf((float)iacc[tm][tn][2], sc1_h, facc[tm][tn][2]);
                    facc[tm][tn][3] = fmaf((float)iacc[tm][tn][3], sc1_h, facc[tm][tn][3]);
                }
            }

            // Pass 2: LO plane (unit scale)
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm)
                #pragma unroll
                for (int tn = 0; tn < 4; ++tn)
                    iacc[tm][tn][0] = iacc[tm][tn][1] = iacc[tm][tn][2] = iacc[tm][tn][3] = 0;

            #pragma unroll
            for (int ksub = 0; ksub < 2; ++ksub) {
                uint32_t a_frag[2][4];
                #pragma unroll
                for (int tm = 0; tm < 2; ++tm) {
                    int r  = wm * 32 + tm * 16 + a_lane_r;
                    int ch = (ksub << 1) | a_lane_ch;
                    int c4 = (ch ^ ((r >> 1) & 3)) << 2;
                    ldmatrix_x4_b16(a_frag[tm], &s_a[stg][r][c4]);
                }
                #pragma unroll
                for (int tn = 0; tn < 4; ++tn) {
                    int c  = wn * 32 + tn * 8 + b_lane_r;
                    int ch = (ksub << 1) | b_lane_ch;
                    int c4 = (ch ^ ((c >> 1) & 3)) << 2;
                    uint32_t b_frag[2];
                    ldmatrix_x2_b16(b_frag, &s_b_lo[stg][c][c4]);
                    #pragma unroll
                    for (int tm = 0; tm < 2; ++tm) {
                        mma_m16n8k32_s8(iacc[tm][tn], a_frag[tm], b_frag, iacc[tm][tn]);
                    }
                }
            }
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                float sc0 = sc0_arr[tm];
                float sc1 = sc1_arr[tm];
                #pragma unroll
                for (int tn = 0; tn < 4; ++tn) {
                    facc[tm][tn][0] = fmaf((float)iacc[tm][tn][0], sc0, facc[tm][tn][0]);
                    facc[tm][tn][1] = fmaf((float)iacc[tm][tn][1], sc0, facc[tm][tn][1]);
                    facc[tm][tn][2] = fmaf((float)iacc[tm][tn][2], sc1, facc[tm][tn][2]);
                    facc[tm][tn][3] = fmaf((float)iacc[tm][tn][3], sc1, facc[tm][tn][3]);
                }
            }
            __syncthreads();
        }
    }

    const int out_stride = (ldc > 0) ? ldc : N;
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
                if (gm0 < M) C_bf16[(size_t)gm0 * out_stride + gn0] = __float2bfloat16_rn(facc[tm][tn][0] * s0);
                if (gm1 < M) C_bf16[(size_t)gm1 * out_stride + gn0] = __float2bfloat16_rn(facc[tm][tn][2] * s0);
            }
            if (gn1 < N) {
                float s1 = __ldg(&sv[gn1]);
                if (gm0 < M) C_bf16[(size_t)gm0 * out_stride + gn1] = __float2bfloat16_rn(facc[tm][tn][1] * s1);
                if (gm1 < M) C_bf16[(size_t)gm1 * out_stride + gn1] = __float2bfloat16_rn(facc[tm][tn][3] * s1);
            }
        }
    }
}

// v5 Blackwell sm_120a Native Block-Scaled MXFP4 (e2m1 x e2m1 -> f32) Prefill GEMM (~700 TOPS!):
// Each K=64 tile is ONLY 32 bytes/row (HALF of INT8!), using 4-stage cp.async.cg in 24 KB SMEM (2 CTAs/SM).
// Uses unit ue8m0 hardware scales (0x7F7F7F7F, layout-invariant) paired with exact FP32 per-BLK_K tile scales.
__device__ __forceinline__ uint8_t quant_f32_to_e2m1_nib(float v) {
    uint8_t s = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t m;
    if      (a < 0.25f) m = 0u; // 0.0
    else if (a < 0.75f) m = 1u; // 0.5
    else if (a < 1.25f) m = 2u; // 1.0
    else if (a < 1.75f) m = 3u; // 1.5
    else if (a < 2.50f) m = 4u; // 2.0
    else if (a < 3.50f) m = 5u; // 3.0
    else if (a < 5.00f) m = 6u; // 4.0
    else                m = 7u; // 6.0
    return (uint8_t)(s | m);
}

template<int BLK_K>
__global__ void k_krt_quant_bf16_to_mxfp4_e2m1(
    const __nv_bfloat16* __restrict__ X_bf16,    // [M, K]
    uint32_t*            __restrict__ X_fp4_pk,  // [M, K / 8] (8 e2m1 nibbles per uint32)
    float*               __restrict__ X_blk_sc,  // [M, K / BLK_K]
    int M, int K
) {
    const int row = blockIdx.x;
    const int kb  = blockIdx.y;
    const int n_kblk = K / BLK_K;
    if (row >= M || kb >= n_kblk) return;
    const int lane = threadIdx.x;
    constexpr int ELEMS_PER_LANE = BLK_K / 32; // 4 (BLK_K=128) or 2 (BLK_K=64)
    const __nv_bfloat16* xrow = X_bf16 + (size_t)row * (size_t)K + (size_t)kb * BLK_K;

    float vals[ELEMS_PER_LANE];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_LANE; ++i) {
        float v = __bfloat162float(__ldg(&xrow[lane * ELEMS_PER_LANE + i]));
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    float sc = fmaxf(amax * (1.0f / 6.0f), 1e-8f);
    float inv_sc = 1.0f / sc;
    if (lane == 0) X_blk_sc[(size_t)row * n_kblk + kb] = sc;

    // Pack 8 e2m1 nibbles per uint32 via warp shuffle
    uint32_t nibs = 0u;
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_LANE; ++i) {
        nibs |= ((uint32_t)quant_f32_to_e2m1_nib(vals[i] * inv_sc)) << (i * 4);
    }
    uint32_t* dst = X_fp4_pk + (size_t)row * (size_t)(K >> 3) + (size_t)kb * (BLK_K >> 3);
    if constexpr (BLK_K == 128) {
        // Each lane holds 4 nibbles (16 bits); pair (even, odd) lanes -> 1 uint32 (16 uint32/block)
        uint32_t hi16 = __shfl_down_sync(0xFFFFFFFFu, nibs, 1);
        if ((lane & 1) == 0) dst[lane >> 1] = nibs | (hi16 << 16);
    } else {
        // Each lane holds 2 nibbles (8 bits); group 4 lanes -> 1 uint32 (8 uint32/block)
        uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, nibs, 1);
        uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, nibs, 2);
        uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, nibs, 3);
        if ((lane & 3) == 0) dst[lane >> 2] = nibs | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

template<int BLK_K>
__global__ void __launch_bounds__(256, 2)
k_krt_gemm_mxfp4_128x64_sm120a(
    const uint32_t* __restrict__ A_fp4_pack,  // [M, K / 8] (32B per K=64)
    const uint32_t* __restrict__ B_fp4_pack,  // [N, K / 8] (32B per K=64)
    const float*    __restrict__ x_blk_sc,    // [M, n_kblk]
    const float*    __restrict__ tile_scales, // [n_nblk, n_kblk]
    const float*    __restrict__ sv,          // [N]
    __nv_bfloat16*  __restrict__ C_bf16,      // [M, N]
    int M, int N, int K
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int K64_STEPS = BLK_K / 64; // 2 (BLK_K=128) or 1 (BLK_K=64)
    constexpr int STAGES = 4;
    constexpr int GROUP_M = 8;

    // 4 stages x (128x8 + 64x8) uint32 = 24 KB SMEM/CTA -> 2 CTAs/SM = 16 warps/SM!
    __shared__ __align__(16) uint32_t s_a[STAGES][128][8];
    __shared__ __align__(16) uint32_t s_b[STAGES][64][8];

    const int grid_m = (M + 127) >> 7;
    const int grid_n = (N + 63) >> 6;
    const int lin_id = blockIdx.y * grid_n + blockIdx.x;
    const int grp_sz = GROUP_M * grid_n;
    const int grp_id = lin_id / grp_sz;
    const int first_m = grp_id * GROUP_M;
    const int cur_gm = min(grid_m - first_m, GROUP_M);
    const int in_grp = lin_id - grp_id * grp_sz;
    const int bm = first_m + (in_grp % cur_gm);
    const int bn = in_grp / cur_gm;
    if (bm >= grid_m || bn >= grid_n) return;

    const int m_base = bm << 7;
    const int n_base = bn << 6;
    const int nb = n_base / BLK_N;
    const int n_kblk = K / BLK_K;
    const int total_k64 = K >> 6;
    const int K8 = K >> 3;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int g_id = lane >> 2;
    const int t_id = lane & 3;

    const int a_lane_r  = lane & 15;
    const int a_lane_ch = (lane >> 4) & 1;
    const int b_lane_r  = lane & 7;
    const int b_lane_ch = (lane >> 3) & 1;

    const int ld_r      = tid >> 1;
    const int ld_chunk  = tid & 1;
    const int ld_c4     = ld_chunk << 2;
    const int ld_swz_c4 = (ld_chunk ^ ((ld_r >> 2) & 1)) << 2;
    const int gm_ld = m_base + ld_r;
    const int gn_ld = n_base + ld_r;
    const bool pred_a = (gm_ld < M);
    const bool pred_b = (tid < 128) && (gn_ld < N);
    const uint32_t* a_row_ptr = A_fp4_pack + (size_t)(pred_a ? gm_ld : 0) * (size_t)K8;
    const uint32_t* b_row_ptr = B_fp4_pack + (size_t)(pred_b ? gn_ld : 0) * (size_t)K8;

    auto issue_k64_fp4 = [&] __device__ (int k64_global, int stg) {
        int k8_off = k64_global * 8 + ld_c4;
        cp_async_cg_16_pred(&s_a[stg][ld_r][ld_swz_c4], a_row_ptr + k8_off, pred_a);
        if (tid < 128) {
            cp_async_cg_16_pred(&s_b[stg][ld_r][ld_swz_c4], b_row_ptr + k8_off, pred_b);
        }
        cp_async_commit();
    };

    float facc[2][4][4];
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm)
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn)
            facc[tm][tn][0] = facc[tm][tn][1] = facc[tm][tn][2] = facc[tm][tn][3] = 0.0f;

    for (int p = 0; p < STAGES - 1 && p < total_k64; ++p) {
        issue_k64_fp4(p, p);
    }

    for (int kb = 0; kb < n_kblk; ++kb) {
        float fsub[2][4][4];
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm)
            #pragma unroll
            for (int tn = 0; tn < 4; ++tn)
                fsub[tm][tn][0] = fsub[tm][tn][1] = fsub[tm][tn][2] = fsub[tm][tn][3] = 0.0f;

        #pragma unroll
        for (int ks64 = 0; ks64 < K64_STEPS; ++ks64) {
            const int k64_g = kb * K64_STEPS + ks64;
            const int stg   = k64_g & 3;
            const int pref  = k64_g + (STAGES - 1);
            if (pref < total_k64) {
                cp_async_wait<STAGES - 2>();
                __syncthreads();
                issue_k64_fp4(pref, pref & 3);
            } else {
                cp_async_wait<0>();
                __syncthreads();
            }

            uint32_t a_frag[2][4];
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                int r  = wm * 32 + tm * 16 + a_lane_r;
                int c4 = (a_lane_ch ^ ((r >> 2) & 1)) << 2;
                ldmatrix_x4_b16(a_frag[tm], &s_a[stg][r][c4]);
            }
            #pragma unroll
            for (int tn = 0; tn < 4; ++tn) {
                int c  = wn * 32 + tn * 8 + b_lane_r;
                int c4 = (b_lane_ch ^ ((c >> 2) & 1)) << 2;
                uint32_t b_frag[2];
                ldmatrix_x2_b16(b_frag, &s_b[stg][c][c4]);
                #pragma unroll
                for (int tm = 0; tm < 2; ++tm) {
                    mma_m16n8k64_mxf4_sm120a(fsub[tm][tn], a_frag[tm], b_frag, fsub[tm][tn]);
                }
            }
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
                facc[tm][tn][0] = fmaf(fsub[tm][tn][0], sc0, facc[tm][tn][0]);
                facc[tm][tn][1] = fmaf(fsub[tm][tn][1], sc0, facc[tm][tn][1]);
                facc[tm][tn][2] = fmaf(fsub[tm][tn][2], sc1, facc[tm][tn][2]);
                facc[tm][tn][3] = fmaf(fsub[tm][tn][3], sc1, facc[tm][tn][3]);
            }
        }
    }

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

// v5 High-Occupancy Prefill TC IGEMM: 128x64, 4-Stage cp.async.cg + XOR Swizzle + ldmatrix
// Halves register pressure vs 128x128 (<=128 regs, 24 KB SMEM -> 2 CTAs/SM = 16 warps/SM!)
template<int BLK_K>
__global__ void __launch_bounds__(256, 2)
k_krt_igemm_v3_128x64(
    const int32_t* __restrict__ A_i8_pack,   // [M, K / 4]
    const int32_t* __restrict__ B_i8_pack,   // [N, K / 4]
    const float*   __restrict__ x_blk_sc,    // [M, n_kblk]
    const float*   __restrict__ tile_scales, // [n_nblk, n_kblk]
    const float*   __restrict__ sv,          // [N]
    __nv_bfloat16* __restrict__ C_bf16,      // [M, ldc] (ldc == N if ldc <= 0)
    int M, int N, int K, int ldc = 0
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int K_STEPS = BLK_K / 32;
    constexpr int STAGES = 4;
    constexpr int GROUP_M = 8;

    // 4 stages x (128x8 + 64x8) int32s = 24 KB SMEM/CTA -> 48 KB/SM at 2 CTAs/SM!
    __shared__ __align__(16) int32_t s_a[STAGES][128][8];
    __shared__ __align__(16) int32_t s_b[STAGES][64][8];

    const int grid_m = (M + 127) >> 7;
    const int grid_n = (N + 63) >> 6;
    const int lin_id = blockIdx.y * grid_n + blockIdx.x;
    const int grp_sz = GROUP_M * grid_n;
    const int grp_id = lin_id / grp_sz;
    const int first_m = grp_id * GROUP_M;
    const int cur_gm = min(grid_m - first_m, GROUP_M);
    const int in_grp = lin_id - grp_id * grp_sz;
    const int bm = first_m + (in_grp % cur_gm);
    const int bn = in_grp / cur_gm;
    if (bm >= grid_m || bn >= grid_n) return;

    const int m_base = bm << 7;
    const int n_base = bn << 6;
    const int nb = n_base / BLK_N; // 64 divides BLK_N (128 or 256) evenly -> single tile scale!
    const int n_kblk = K / BLK_K;
    const int total_ks = K >> 5;
    const int K4 = K >> 2;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1; // 0..3 (32 M-rows each = 2 x 16)
    const int wn   = warp & 1;  // 0..1 (32 N-cols each = 4 x 8)
    const int g_id = lane >> 2;
    const int t_id = lane & 3;

    const int a_lane_r  = lane & 15;
    const int a_lane_ch = (lane >> 4) & 1;
    const int b_lane_r  = lane & 7;
    const int b_lane_ch = (lane >> 3) & 1;

    const int ld_r      = tid >> 1;       // 0..127
    const int ld_chunk  = tid & 1;        // 0 or 1
    const int ld_c4     = ld_chunk << 2;  // 0 or 4
    const int ld_swz_c4 = (ld_chunk ^ ((ld_r >> 2) & 1)) << 2;
    const int gm_ld = m_base + ld_r;
    const int gn_ld = n_base + ld_r;
    const bool pred_a = (gm_ld < M);
    const bool pred_b = (tid < 128) && (gn_ld < N);
    const int32_t* a_row_ptr = A_i8_pack + (size_t)(pred_a ? gm_ld : 0) * (size_t)K4;
    const int32_t* b_row_ptr = B_i8_pack + (size_t)(pred_b ? gn_ld : 0) * (size_t)K4;

    auto issue_kstep = [&] __device__ (int ks_global, int stg) {
        int k4_off = ks_global * 8 + ld_c4;
        cp_async_cg_16_pred(&s_a[stg][ld_r][ld_swz_c4], a_row_ptr + k4_off, pred_a);
        if (tid < 128) {
            cp_async_cg_16_pred(&s_b[stg][ld_r][ld_swz_c4], b_row_ptr + k4_off, pred_b);
        }
        cp_async_commit();
    };

    float facc[2][4][4];
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm)
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn)
            facc[tm][tn][0] = facc[tm][tn][1] = facc[tm][tn][2] = facc[tm][tn][3] = 0.0f;

    for (int p = 0; p < STAGES - 1 && p < total_ks; ++p) {
        issue_kstep(p, p);
    }

    for (int kb = 0; kb < n_kblk; ++kb) {
        int32_t iacc[2][4][4];
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm)
            #pragma unroll
            for (int tn = 0; tn < 4; ++tn)
                iacc[tm][tn][0] = iacc[tm][tn][1] = iacc[tm][tn][2] = iacc[tm][tn][3] = 0;

        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            const int ks_g = kb * K_STEPS + ks;
            const int stg  = ks_g & 3;
            const int pref = ks_g + (STAGES - 1);
            if (pref < total_ks) {
                cp_async_wait<STAGES - 2>();
                __syncthreads();
                issue_kstep(pref, pref & 3);
            } else {
                cp_async_wait<0>();
                __syncthreads();
            }

            uint32_t a_frag[2][4];
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                int r  = wm * 32 + tm * 16 + a_lane_r;
                int c4 = (a_lane_ch ^ ((r >> 2) & 1)) << 2;
                ldmatrix_x4_b16(a_frag[tm], &s_a[stg][r][c4]);
            }
            #pragma unroll
            for (int tn = 0; tn < 4; ++tn) {
                int c  = wn * 32 + tn * 8 + b_lane_r;
                int c4 = (b_lane_ch ^ ((c >> 2) & 1)) << 2;
                uint32_t b_frag[2];
                ldmatrix_x2_b16(b_frag, &s_b[stg][c][c4]);
                #pragma unroll
                for (int tm = 0; tm < 2; ++tm) {
                    mma_m16n8k32_s8(iacc[tm][tn], a_frag[tm], b_frag, iacc[tm][tn]);
                }
            }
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

    const int out_stride = (ldc > 0) ? ldc : N;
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
                if (gm0 < M) C_bf16[(size_t)gm0 * out_stride + gn0] = __float2bfloat16_rn(facc[tm][tn][0] * s0);
                if (gm1 < M) C_bf16[(size_t)gm1 * out_stride + gn0] = __float2bfloat16_rn(facc[tm][tn][2] * s0);
            }
            if (gn1 < N) {
                float s1 = __ldg(&sv[gn1]);
                if (gm0 < M) C_bf16[(size_t)gm0 * out_stride + gn1] = __float2bfloat16_rn(facc[tm][tn][1] * s1);
                if (gm1 < M) C_bf16[(size_t)gm1 * out_stride + gn1] = __float2bfloat16_rn(facc[tm][tn][3] * s1);
            }
        }
    }
}

// Upgraded Prefill Pass 2: 128x128 4-Stage cp.async.cg + 1-Bit XOR Swizzle + ldmatrix.x4/x2 + 1-Sync/K-Step + L2 Z-Swizzle TC IGEMM
template<int BLK_K>
__global__ void __launch_bounds__(256, 1)
k_krt_igemm_v2_128x128(
    const int32_t* __restrict__ A_i8_pack,   // [M, K / 4]
    const int32_t* __restrict__ B_i8_pack,   // [N, K / 4]
    const float*   __restrict__ x_blk_sc,    // [M, n_kblk]
    const float*   __restrict__ tile_scales, // [n_nblk, n_kblk]
    const float*   __restrict__ sv,          // [N]
    __nv_bfloat16* __restrict__ C_bf16,      // [M, ldc] (ldc == N if ldc <= 0)
    int M, int N, int K, int ldc = 0
) {
    constexpr int BLK_N = 16384 / BLK_K;
    constexpr int K_STEPS = BLK_K / 32; // 4 or 2
    constexpr int STAGES = 4;
    constexpr int GROUP_M = 8;

    // 4 stages x 128 x 8 int32s (32B row, 1-bit XOR swizzled -> 0 bank conflicts with ldmatrix!) = 32 KB total
    __shared__ __align__(16) int32_t s_a[STAGES][128][8];
    __shared__ __align__(16) int32_t s_b[STAGES][128][8];

    // L2 Z-Order CTA Swizzling across M-stripes of size GROUP_M
    const int grid_m = (M + 127) >> 7;
    const int grid_n = (N + 127) >> 7;
    const int lin_id = blockIdx.y * grid_n + blockIdx.x;
    const int grp_sz = GROUP_M * grid_n;
    const int grp_id = lin_id / grp_sz;
    const int first_m = grp_id * GROUP_M;
    const int cur_gm = min(grid_m - first_m, GROUP_M);
    const int in_grp = lin_id - grp_id * grp_sz;
    const int bm = first_m + (in_grp % cur_gm);
    const int bn = in_grp / cur_gm;
    if (bm >= grid_m || bn >= grid_n) return;

    const int m_base = bm << 7;
    const int n_base = bn << 7;
    const int nb = n_base / BLK_N;
    const int n_kblk = K / BLK_K;
    const int total_ks = K >> 5;
    const int K4 = K >> 2;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2; // 0..1 (64 M-rows each = 4 x 16)
    const int wn   = warp & 3;  // 0..3 (32 N-cols each = 4 x 8)
    const int g_id = lane >> 2;
    const int t_id = lane & 3;

    // Precomputed ldmatrix lane coordinates (constant across all K steps!)
    const int a_lane_r  = lane & 15;
    const int a_lane_ch = (lane >> 4) & 1;
    const int b_lane_r  = lane & 7;
    const int b_lane_ch = (lane >> 3) & 1;

    // Async load mapping: 256 threads load 128 x 8 int32s (1 uint4 = 4 int32s per thread, XOR-swizzled!)
    const int ld_r      = tid >> 1;       // 0..127
    const int ld_chunk  = tid & 1;        // 0 or 1
    const int ld_c4     = ld_chunk << 2;  // 0 or 4
    const int ld_swz_c4 = (ld_chunk ^ ((ld_r >> 2) & 1)) << 2;
    const int gm_ld = m_base + ld_r;
    const int gn_ld = n_base + ld_r;
    const bool pred_a = (gm_ld < M);
    const bool pred_b = (gn_ld < N);
    const int32_t* a_row_ptr = A_i8_pack + (size_t)(pred_a ? gm_ld : 0) * (size_t)K4;
    const int32_t* b_row_ptr = B_i8_pack + (size_t)(pred_b ? gn_ld : 0) * (size_t)K4;

    auto issue_kstep = [&] __device__ (int ks_global, int stg) {
        int k4_off = ks_global * 8 + ld_c4;
        cp_async_cg_16_pred(&s_a[stg][ld_r][ld_swz_c4], a_row_ptr + k4_off, pred_a);
        cp_async_cg_16_pred(&s_b[stg][ld_r][ld_swz_c4], b_row_ptr + k4_off, pred_b);
        cp_async_commit();
    };

    float facc[4][4][4];
    #pragma unroll
    for (int tm = 0; tm < 4; ++tm)
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn)
            facc[tm][tn][0] = facc[tm][tn][1] = facc[tm][tn][2] = facc[tm][tn][3] = 0.0f;

    // Prime 3 pipeline stages ahead (stages 0, 1, 2; stage 3 left free for first overlap write!)
    for (int p = 0; p < STAGES - 1 && p < total_ks; ++p) {
        issue_kstep(p, p);
    }

    for (int kb = 0; kb < n_kblk; ++kb) {
        int32_t iacc[4][4][4];
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm)
            #pragma unroll
            for (int tn = 0; tn < 4; ++tn)
                iacc[tm][tn][0] = iacc[tm][tn][1] = iacc[tm][tn][2] = iacc[tm][tn][3] = 0;

        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            const int ks_g = kb * K_STEPS + ks;
            const int stg  = ks_g & 3;
            const int pref = ks_g + (STAGES - 1);
            if (pref < total_ks) {
                cp_async_wait<STAGES - 2>();
                __syncthreads();
                issue_kstep(pref, pref & 3);
            } else {
                cp_async_wait<0>();
                __syncthreads();
            }

            uint32_t a_frag[4][4];
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                int r  = wm * 64 + tm * 16 + a_lane_r;
                int c4 = (a_lane_ch ^ ((r >> 2) & 1)) << 2;
                ldmatrix_x4_b16(a_frag[tm], &s_a[stg][r][c4]);
            }
            #pragma unroll
            for (int tn = 0; tn < 4; ++tn) {
                int c  = wn * 32 + tn * 8 + b_lane_r;
                int c4 = (b_lane_ch ^ ((c >> 2) & 1)) << 2;
                uint32_t b_frag[2];
                ldmatrix_x2_b16(b_frag, &s_b[stg][c][c4]);
                #pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    mma_m16n8k32_s8(iacc[tm][tn], a_frag[tm], b_frag, iacc[tm][tn]);
                }
            }
        }

        const float ts = __ldg(&tile_scales[(size_t)nb * n_kblk + kb]);
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            int gm0 = m_base + wm * 64 + tm * 16 + g_id;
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

    const int out_stride = (ldc > 0) ? ldc : N;
    #pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
        int gm0 = m_base + wm * 64 + tm * 16 + g_id;
        int gm1 = gm0 + 8;
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
            int gn0 = n_base + wn * 32 + tn * 8 + t_id * 2 + 0;
            int gn1 = gn0 + 1;
            if (gn0 < N) {
                float s0 = __ldg(&sv[gn0]);
                if (gm0 < M) C_bf16[(size_t)gm0 * out_stride + gn0] = __float2bfloat16_rn(facc[tm][tn][0] * s0);
                if (gm1 < M) C_bf16[(size_t)gm1 * out_stride + gn0] = __float2bfloat16_rn(facc[tm][tn][2] * s0);
            }
            if (gn1 < N) {
                float s1 = __ldg(&sv[gn1]);
                if (gm0 < M) C_bf16[(size_t)gm0 * out_stride + gn1] = __float2bfloat16_rn(facc[tm][tn][1] * s1);
                if (gm1 < M) C_bf16[(size_t)gm1 * out_stride + gn1] = __float2bfloat16_rn(facc[tm][tn][3] * s1);
            }
        }
    }
}

// ==============================================================================
// 5B. v5 Pure-Bit 128x128 IGEMM, Zero-Unpack ZP4 Prefill & MODE_F_FITQ2 (rt_mode=6)
// ==============================================================================
#include "krt_fitq2_igemm_v5.cuh"

// ==============================================================================
// 6. QUANTIZED LM-HEAD (INT8 + Q4_0 GROUP-64 ZERO-BORROW DP4A) + GPU ARGMAX
// ==============================================================================
__global__ void k_krt_quant_row_i8_grp64(
    const __nv_bfloat16* __restrict__ x,
    int8_t*  __restrict__ xq,
    float*   __restrict__ xsc,
    int32_t* __restrict__ x_grp_sum, // optional [M, K/64] sum of xq per group-64 (for Q4_0 zero-borrow!)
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
    int n_grp = K >> 6;
    int32_t* dst4 = reinterpret_cast<int32_t*>(xq + off);
    if (x_grp_sum != nullptr) {
        // 1 warp processes groups of 64 elements (2 elements per lane -> exact warp reduction!)
        int32_t* gsum_row = x_grp_sum + (size_t)row * n_grp;
        for (int g = warp; g < n_grp; g += nw) {
            int base = g << 6;
            int q0 = max(-127, min(127, __float2int_rn(__bfloat162float(__ldg(&x[off + base + lane * 2 + 0])) * inv_sc)));
            int q1 = max(-127, min(127, __float2int_rn(__bfloat162float(__ldg(&x[off + base + lane * 2 + 1])) * inv_sc)));
            xq[off + base + lane * 2 + 0] = (int8_t)q0;
            xq[off + base + lane * 2 + 1] = (int8_t)q1;
            int s = q0 + q1;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
            if (lane == 0) gsum_row[g] = s;
        }
    } else {
        int k4 = K >> 2;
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
}

// Q4_0 Group-64 LM-Head (2x smaller VRAM & 2x less DRAM BW than INT8!)
// Vectorized uint4 (128-bit = 32 weights/load) + SMEM X broadcast for BM==1 (8x less X traffic!)
// Weight storage:
//   W_q4_pack [V, K/8] uint32_t: within each 8-weight chunk (1 uint32):
//     low nibbles  (bits 0..3, 8..11, 16..19, 24..27) = weights 0, 1, 2, 3 stored as (q + 8) in [1..15]
//     high nibbles (bits 4..7, 12..15, 20..23, 28..31) = weights 4, 5, 6, 7 stored as (q + 8) in [1..15]
//   W_grp_sc [V, K/64] __half: per-group scale (amax / 7.0)
// Exact identity: dot(q, x) = dot(q + 8, x) - 8 * sum(x)
template<int BM>
__global__ void __launch_bounds__(256, (BM <= 8) ? 4 : 2)
k_krt_q4_lmhead_softcap(
    const uint32_t* __restrict__ W_q4_pack,  // [V, K / 8] (32B-aligned rows since K%64==0)
    const __half*   __restrict__ W_grp_sc,   // [V, K / 64]
    const int32_t*  __restrict__ X_i8_pack,  // [M, K / 4]
    const float*    __restrict__ X_sc,       // [M]
    const int32_t*  __restrict__ X_grp_sum,  // [M, K / 64]
    float*          __restrict__ logits_f32, // [M, V]
    float out_mult, float softcap,
    int M, int V, int K
) {
    extern __shared__ int32_t s_lm_buf[];
    const int n_grp = K >> 6;
    const int K4    = K >> 2;
    const int K8    = K >> 3;
    const int tid   = threadIdx.x;
    const int v_row = (blockIdx.x * blockDim.x + tid) >> 5;
    const int lane  = tid & 31;
    const int m0    = blockIdx.y * BM;

    // For M=1, stage X_i8_pack [K/4] + X_grp_sum [K/64] into SMEM ONCE shared across all 8 warps!
    int32_t* s_x    = s_lm_buf;
    int32_t* s_gsum = s_lm_buf + K4;
    (void)s_x; (void)s_gsum;
    if constexpr (BM == 1) {
        if (m0 < M) {
            const int32_t* xr0 = X_i8_pack + (size_t)m0 * K4;
            const int32_t* gs0 = X_grp_sum + (size_t)m0 * n_grp;
            for (int i = tid; i < K4; i += 256)    s_x[i]    = __ldg(&xr0[i]);
            for (int i = tid; i < n_grp; i += 256) s_gsum[i] = __ldg(&gs0[i]);
        }
        __syncthreads();
    }

    if (v_row >= V || m0 >= M) return;
    const int m_rem = min(BM, M - m0);

    const uint4*  w_row_u4 = reinterpret_cast<const uint4*>(W_q4_pack + (size_t)v_row * K8);
    const __half* sc_row   = W_grp_sc + (size_t)v_row * n_grp;

    float acc[BM];
    #pragma unroll
    for (int b = 0; b < BM; ++b) acc[b] = 0.0f;

    // 2 lanes per group of 64 weights -> 16 groups/iter across 32 lanes!
    // Each lane loads 1 uint4 (16B = 32 weights) -> 4x wider coalesced memory loads & 1 shuffle/group!
    const int grp_sub = lane >> 1; // 0..15
    const int half_g  = lane & 1;  // 0 or 1 (32 weights = 8 int32s of X)

    for (int g0 = 0; g0 < n_grp; g0 += 16) {
        int g = g0 + grp_sub;
        int32_t d_sub[BM];
        #pragma unroll
        for (int b = 0; b < BM; ++b) d_sub[b] = 0;

        float gsc = 0.0f;
        if (g < n_grp) {
            uint4 pk4 = __ldg(&w_row_u4[g * 2 + half_g]);
            uint32_t ws[4] = {pk4.x, pk4.y, pk4.z, pk4.w};
            if (half_g == 0) gsc = __half2float(__ldg(&sc_row[g]));
            int x_base = g * 16 + half_g * 8;

            if constexpr (BM == 1) {
                int32_t d = 0;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int32_t lo4 = (int32_t)(ws[k] & 0x0F0F0F0Fu);
                    int32_t hi4 = (int32_t)((ws[k] >> 4) & 0x0F0F0F0Fu);
                    d = dp4a_s8s8(lo4, s_x[x_base + k * 2 + 0], d);
                    d = dp4a_s8s8(hi4, s_x[x_base + k * 2 + 1], d);
                }
                d_sub[0] = d;
            } else {
                #pragma unroll
                for (int b = 0; b < BM; ++b) {
                    if (b < m_rem) {
                        const int32_t* xr = X_i8_pack + (size_t)(m0 + b) * K4 + x_base;
                        int32_t d = 0;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            int32_t lo4 = (int32_t)(ws[k] & 0x0F0F0F0Fu);
                            int32_t hi4 = (int32_t)((ws[k] >> 4) & 0x0F0F0F0Fu);
                            d = dp4a_s8s8(lo4, __ldg(&xr[k * 2 + 0]), d);
                            d = dp4a_s8s8(hi4, __ldg(&xr[k * 2 + 1]), d);
                        }
                        d_sub[b] = d;
                    }
                }
            }
        }

        // Single 2-lane butterfly combines half_g=0 and half_g=1 into one exact group-64 dot!
        #pragma unroll
        for (int b = 0; b < BM; ++b) {
            if (b >= m_rem) break;
            int32_t s = d_sub[b] + __shfl_xor_sync(0xFFFFFFFFu, d_sub[b], 1);
            if (half_g == 0 && g < n_grp) {
                int32_t gsum = (BM == 1) ? s_gsum[g] : __ldg(&X_grp_sum[(size_t)(m0 + b) * n_grp + g]);
                acc[b] = fmaf((float)(s - 8 * gsum), gsc, acc[b]);
            }
        }
    }

    // Reduce the 16 even-lane group accumulators (lanes 0, 2, ..., 30; odd lanes hold 0.0f)
    #pragma unroll
    for (int b = 0; b < BM; ++b) {
        if (b >= m_rem) break;
        float tot = acc[b];
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 16);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 8);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 4);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 2);
        if (lane == 0) {
            float v = tot * out_mult * __ldg(&X_sc[m0 + b]);
            if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
            logits_f32[(size_t)(m0 + b) * V + v_row] = v;
        }
    }
}

template<int BM>
__global__ void __launch_bounds__(256, (BM <= 8) ? 4 : 2)
k_krt_int8_lmhead_softcap(
    const int32_t* __restrict__ W_i8_pack,
    const float*   __restrict__ W_sc,
    const int32_t* __restrict__ X_i8_pack,
    const float*   __restrict__ X_sc,
    float*         __restrict__ logits_f32,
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
            if (b < m_rem) acc[b] = dp4a_s8s8(wv, __ldg(&X_i8_pack[(size_t)(m0 + b) * K4 + k4]), acc[b]);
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

// Fast 1-CTA-per-row Deterministic GPU Argmax (M rows of length V -> int32_t out_tok[M])
__global__ void k_krt_argmax_f32(
    const float* __restrict__ logits,
    int32_t*     __restrict__ out_tok,
    int M, int V
) {
    __shared__ float   s_val[32];
    __shared__ int32_t s_idx[32];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nw   = blockDim.x >> 5;
    const float* lp = logits + (size_t)row * V;

    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = __ldg(&lp[i]);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov   = __shfl_xor_sync(0xFFFFFFFFu, best_v, o);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < nw) ? s_val[lane] : -1e38f;
        int32_t bi = (lane < nw) ? s_idx[lane] : 0;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov   = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out_tok[row] = bi;
    }
}

__global__ void k_krt_reduce_sk_bf16(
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

// Race-free deterministic row-grouped sparse outlier fixup (v5: 2D grid over (n_ol, M)!):
// Expects (ol_n, ol_k) sorted ascending by ol_n; first thread of each unique row `gn`
// accumulates all entries for `gn` across a tile of M_TILE rows in FP32 with a single BF16 write.
static constexpr int KRT_OUTLIER_M_TILE = 32;

__global__ void k_krt_outlier_fixup(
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
    int gn = __ldg(&ol_n[i]);
    if (i > 0 && __ldg(&ol_n[i - 1]) == gn) return;
    int end = i + 1;
    while (end < n_ol && __ldg(&ol_n[end]) == gn) ++end;
    int m0 = blockIdx.y * KRT_OUTLIER_M_TILE;
    int m1 = min(M, m0 + KRT_OUTLIER_M_TILE);
    if (m0 >= m1) return;
    float sv_g = __ldg(&sv[gn]);
    int n_kblk = K / blk_k;
    if (end == i + 1) {
        int gk = __ldg(&ol_k[i]);
        int kb = gk / blk_k;
        float dv_sv = __ldg(&ol_dv[i]) * sv_g;
        for (int m = m0; m < m1; ++m) {
            float xv = (float)__ldg(&x_i8[(size_t)m * K + gk]) * __ldg(&x_blk_sc[(size_t)m * n_kblk + kb]);
            float cur = __bfloat162float(y_bf16[(size_t)m * N + gn]);
            y_bf16[(size_t)m * N + gn] = __float2bfloat16_rn(fmaf(dv_sv, xv, cur));
        }
    } else {
        for (int m = m0; m < m1; ++m) {
            float sum_dvx = 0.0f;
            for (int j = i; j < end; ++j) {
                int gk = __ldg(&ol_k[j]);
                int kb = gk / blk_k;
                float xv = (float)__ldg(&x_i8[(size_t)m * K + gk]) * __ldg(&x_blk_sc[(size_t)m * n_kblk + kb]);
                sum_dvx = fmaf(__ldg(&ol_dv[j]), xv, sum_dvx);
            }
            float cur = __bfloat162float(y_bf16[(size_t)m * N + gn]);
            y_bf16[(size_t)m * N + gn] = __float2bfloat16_rn(fmaf(sum_dvx, sv_g, cur));
        }
    }
}

struct KrtOutlierMultiDesc {
    const int32_t* ol_n[4];
    const int32_t* ol_k[4];
    const float*   ol_dv[4];
    const int8_t*  x_i8[4];
    const float*   x_sc[4];
    const float*   sv[4];
    __nv_bfloat16* y_out[4];
    int            N[4];
    int            ol_cum[5];
    int            n_proj;
    int            K;
    int            blk_k;
};

__global__ void k_krt_outlier_fixup_multi(KrtOutlierMultiDesc desc, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = desc.ol_cum[desc.n_proj];
    if (idx >= tot) return;
    int pid = 0;
    #pragma unroll
    for (int p = 1; p < 4; ++p) {
        if (p < desc.n_proj && idx >= desc.ol_cum[p]) pid = p;
    }
    int base = desc.ol_cum[pid];
    int n_ol = desc.ol_cum[pid + 1] - base;
    int i    = idx - base;
    const int32_t* ol_n = desc.ol_n[pid];
    int gn = __ldg(&ol_n[i]);
    if (i > 0 && __ldg(&ol_n[i - 1]) == gn) return;
    int end = i + 1;
    while (end < n_ol && __ldg(&ol_n[end]) == gn) ++end;
    int m0 = blockIdx.y * KRT_OUTLIER_M_TILE;
    int m1 = min(M, m0 + KRT_OUTLIER_M_TILE);
    if (m0 >= m1) return;

    const int32_t* ol_k   = desc.ol_k[pid];
    const float*   ol_dv  = desc.ol_dv[pid];
    const int8_t*  x_i8   = desc.x_i8[pid];
    const float*   x_sc   = desc.x_sc[pid];
    __nv_bfloat16* y_bf16 = desc.y_out[pid];
    int N = desc.N[pid], K = desc.K, blk_k = desc.blk_k;
    int n_kblk = K / blk_k;
    float sv_g = __ldg(&desc.sv[pid][gn]);
    if (end == i + 1) {
        int gk = __ldg(&ol_k[i]);
        int kb = gk / blk_k;
        float dv_sv = __ldg(&ol_dv[i]) * sv_g;
        for (int m = m0; m < m1; ++m) {
            float xv = (float)__ldg(&x_i8[(size_t)m * K + gk]) * __ldg(&x_sc[(size_t)m * n_kblk + kb]);
            float cur = __bfloat162float(y_bf16[(size_t)m * N + gn]);
            y_bf16[(size_t)m * N + gn] = __float2bfloat16_rn(fmaf(dv_sv, xv, cur));
        }
    } else {
        for (int m = m0; m < m1; ++m) {
            float sum_dvx = 0.0f;
            for (int j = i; j < end; ++j) {
                int gk = __ldg(&ol_k[j]);
                int kb = gk / blk_k;
                float xv = (float)__ldg(&x_i8[(size_t)m * K + gk]) * __ldg(&x_sc[(size_t)m * n_kblk + kb]);
                sum_dvx = fmaf(__ldg(&ol_dv[j]), xv, sum_dvx);
            }
            float cur = __bfloat162float(y_bf16[(size_t)m * N + gn]);
            y_bf16[(size_t)m * N + gn] = __float2bfloat16_rn(fmaf(sum_dvx, sv_g, cur));
        }
    }
}

static inline void launch_krt_outlier_fixup_2d(
    const int32_t* ol_n, const int32_t* ol_k, const float* ol_dv,
    const int8_t* x_i8, const float* x_blk_sc, const float* sv,
    __nv_bfloat16* y_bf16, int n_ol, int M, int N, int K, int blk_k, cudaStream_t st
) {
    if (n_ol <= 0 || M <= 0) return;
    dim3 grid((n_ol + 255) / 256, (M + KRT_OUTLIER_M_TILE - 1) / KRT_OUTLIER_M_TILE, 1);
    k_krt_outlier_fixup<<<grid, 256, 0, st>>>(
        ol_n, ol_k, ol_dv, x_i8, x_blk_sc, sv, y_bf16, n_ol, M, N, K, blk_k);
}

// ==============================================================================
// 7. HOST DISPATCH HELPERS & PURE C++ LAYER ENGINE
// ==============================================================================
static inline size_t calc_streamk_m1_smem(int rt_mode, int is_rle0, int is_rle1, int lut_mode, int tile_stride_b) {
    size_t off = 0u;
    if (lut_mode != KRT_LUT_L1TEX) {
        off += 4096u;
        if (rt_mode == 2) {
            if (lut_mode != KRT_LUT_SMEM_TEX_DUAL) off += 4096u;
            if (!is_rle0) off += 1024u;
            if (!is_rle1 && lut_mode != KRT_LUT_SMEM_TEX_DUAL) off += 1024u;
        }
    }
    off = (off + 15u) & ~15u;
    return off + 2u * (size_t)tile_stride_b;
}

static inline size_t calc_m16_smem(int rt_mode, int is_rle0, int is_rle1, int blk_k, int tile_stride_b) {
    (void)tile_stride_b;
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
    return (off + 15u) & ~15u;
}

static inline size_t calc_m64_smem(int rt_mode, int is_rle0, int is_rle1, int blk_k, int tile_stride_b) {
    (void)tile_stride_b;
    int blk_n = 16384 / blk_k;
    int bm = (blk_k == 128) ? 64 : 32;
    int wpr = blk_k / 32;
    size_t off = 4096u;
    if (rt_mode == 2) {
        off += 4096u;
        if (!is_rle0) off += 1024u;
        if (!is_rle1) off += 1024u;
    }
    off += (size_t)wpr * 32u * 9u * sizeof(int32_t);
    if (rt_mode == 1) off += (size_t)wpr * 32u * 9u * sizeof(int32_t);
    off += (size_t)bm * (size_t)(blk_k / 4) * sizeof(int32_t);
    off += (size_t)bm * (size_t)blk_n * sizeof(float);
    return (off + 15u) & ~15u;
}

static inline size_t calc_unpack_smem(int rt_mode, int blk_k, int b_raw, int is_rle0, int is_rle1, int tile_stride_b) {
    if (rt_mode == 3 || rt_mode == 4 || rt_mode == 5) {
        size_t row_stride = (size_t)(blk_k / 4) + 1u;
        return 4u * 32u * row_stride * sizeof(uint32_t);
    }
    size_t off = (rt_mode == 0 && b_raw == 0) ? 16384u : 4096u;
    if (rt_mode == 2) {
        off += 4096u;
        if (!is_rle0) off += 1024u;
        if (!is_rle1) off += 1024u;
    }
    off = (off + 15u) & ~15u;
    if (b_raw == 0) {
        size_t row_stride = (size_t)(blk_k / 4) + 1u;
        return off + 4u * 32u * row_stride * sizeof(uint32_t);
    }
    return off + (size_t)tile_stride_b;
}

template<typename Fn>
static inline void ensure_smem(Fn kernel, size_t smem_b) {
    if (smem_b > 16384u) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, kernel) == cudaSuccess) {
            if ((size_t)attr.sharedSizeBytes + smem_b > 49152u) {
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_b);
            }
        } else if (smem_b > 48000u) {
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_b);
        }
    }
}

static inline int get_cur_max_smem_optin() {
    int dev = 0, max_opt = 48 * 1024;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        cudaDeviceGetAttribute(&max_opt, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    }
    return max_opt;
}

static inline int get_cur_num_sms() {
    int dev = 0, sms = 70;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    }
    return sms;
}

// Compute adaptive Persistent Stream-K CTA count (0% wave quantization + guaranteed <= KRT_MAX_STREAMK_SPLITS!)
static inline int compute_streamk_ctas(int tot_nb, int n_kblk, int num_sms, int ctas_per_sm) {
    int total_work = tot_nb * n_kblk;
    if (total_work <= 0) return 0;
    int target = num_sms * max(1, ctas_per_sm);
    if (tot_nb >= target) {
        // Plenty of N-blocks: align CTA count to exact waves without unnecessary splits
        return tot_nb;
    }
    // Cap so every row-block is split across at most KRT_MAX_STREAMK_SPLITS CTAs!
    // Max CTAs such that ceil(n_kblk / (W / G)) <= KRT_MAX_STREAMK_SPLITS:
    // G <= tot_nb * (KRT_MAX_STREAMK_SPLITS - 1) safely guarantees num_splits <= KRT_MAX_STREAMK_SPLITS!
    int max_safe_g = tot_nb * min(n_kblk, KRT_MAX_STREAMK_SPLITS - 1);
    if (max_safe_g < tot_nb) max_safe_g = tot_nb;
    int g = min(target, min(total_work, max_safe_g));
    return max(1, g);
}

template<int ACT_MODE, int BLK_K>
static inline void dispatch_prep_adaptive(
    const __nv_bfloat16* x0, const __nv_bfloat16* x1,
    const float* su, const float* s2,
    int8_t* xq_out, float* blk_scales, float* g_tmp,
    int M, int K, cudaStream_t st
) {
    int n_blk128 = K >> 7;
    int nw = (n_blk128 < 32) ? n_blk128 : 32;
    FastDiv fd = make_fast_div((uint32_t)n_blk128);
    int max_opt = get_cur_max_smem_optin();
    size_t sm_f32 = (size_t)K * sizeof(float);
    size_t sm_f16 = (size_t)K * sizeof(__half);
    if (sm_f32 <= (size_t)max_opt) {
        ensure_smem(k_krt_prep_i8_blk<ACT_MODE, BLK_K, 0>, sm_f32);
        k_krt_prep_i8_blk<ACT_MODE, BLK_K, 0><<<M, nw * 32, sm_f32, st>>>(x0, x1, su, s2, xq_out, blk_scales, nullptr, M, K, fd);
    } else if (sm_f16 <= (size_t)max_opt) {
        ensure_smem(k_krt_prep_i8_blk<ACT_MODE, BLK_K, 1>, sm_f16);
        k_krt_prep_i8_blk<ACT_MODE, BLK_K, 1><<<M, nw * 32, sm_f16, st>>>(x0, x1, su, s2, xq_out, blk_scales, nullptr, M, K, fd);
    } else {
        k_krt_prep_i8_blk<ACT_MODE, BLK_K, 2><<<M, nw * 32, 0, st>>>(x0, x1, su, s2, xq_out, blk_scales, g_tmp, M, K, fd);
    }
}

template<int USE_RMSNORM, int BLK_K>
static inline void dispatch_prep_multi_adaptive(
    const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float rms_eps, float norm_w_offset,
    const float* su0, const float* su1, const float* su2, const float* su3,
    const float* s20, const float* s21, const float* s22, const float* s23,
    int8_t* xq_multi, float* sc_multi, float* g_tmp,
    int n_proj, int M, int K, cudaStream_t st
) {
    int n_blk128 = K >> 7;
    int nw = (n_blk128 < 32) ? n_blk128 : 32;
    FastDiv fd = make_fast_div((uint32_t)n_blk128);
    dim3 grid(M, n_proj, 1);
    int max_opt = get_cur_max_smem_optin();
    size_t sm_f32 = (size_t)K * sizeof(float);
    size_t sm_f16 = (size_t)K * sizeof(__half);
    if (sm_f32 <= (size_t)max_opt) {
        ensure_smem(k_krt_prep_multi_i8_blk<USE_RMSNORM, BLK_K, 0>, sm_f32);
        k_krt_prep_multi_i8_blk<USE_RMSNORM, BLK_K, 0><<<grid, nw * 32, sm_f32, st>>>(
            x, norm_w, rms_eps, norm_w_offset, su0, su1, su2, su3, s20, s21, s22, s23, xq_multi, sc_multi, nullptr, n_proj, M, K, fd);
    } else if (sm_f16 <= (size_t)max_opt) {
        ensure_smem(k_krt_prep_multi_i8_blk<USE_RMSNORM, BLK_K, 1>, sm_f16);
        k_krt_prep_multi_i8_blk<USE_RMSNORM, BLK_K, 1><<<grid, nw * 32, sm_f16, st>>>(
            x, norm_w, rms_eps, norm_w_offset, su0, su1, su2, su3, s20, s21, s22, s23, xq_multi, sc_multi, nullptr, n_proj, M, K, fd);
    } else {
        k_krt_prep_multi_i8_blk<USE_RMSNORM, BLK_K, 2><<<grid, nw * 32, 0, st>>>(
            x, norm_w, rms_eps, norm_w_offset, su0, su1, su2, su3, s20, s21, s22, s23, xq_multi, sc_multi, g_tmp, n_proj, M, K, fd);
    }
}

template<int BLK_K>
static inline void dispatch_postnorm_res_and_prep_multi(
    const __nv_bfloat16* res_in, __nv_bfloat16* res_out, const __nv_bfloat16* proj_out,
    const __nv_bfloat16* post_w, float post_eps, float post_w_offset,
    const __nv_bfloat16* pre_w, float pre_eps, float pre_w_offset,
    const float* su0, const float* su1, const float* su2, const float* su3,
    const float* s20, const float* s21, const float* s22, const float* s23,
    int8_t* xq_multi, float* sc_multi,
    int n_proj, int M, int K, cudaStream_t st
) {
    int n_blk128 = K >> 7;
    int nw = (n_blk128 < 32) ? n_blk128 : 32;
    FastDiv fd = make_fast_div((uint32_t)n_blk128);
    dim3 grid(M, n_proj, 1);
    int max_opt = get_cur_max_smem_optin();
    size_t rnew_b = (((size_t)K * sizeof(__nv_bfloat16)) + 15u) & ~15u;
    size_t sm_f32 = rnew_b + (size_t)K * sizeof(float);
    size_t sm_f16 = rnew_b + (size_t)K * sizeof(__half);
    if (sm_f32 <= (size_t)max_opt) {
        ensure_smem(k_krt_postnorm_res_and_prep_multi<BLK_K, 0>, sm_f32);
        k_krt_postnorm_res_and_prep_multi<BLK_K, 0><<<grid, nw * 32, sm_f32, st>>>(
            res_in, res_out, proj_out, post_w, post_eps, post_w_offset, pre_w, pre_eps, pre_w_offset,
            su0, su1, su2, su3, s20, s21, s22, s23, xq_multi, sc_multi, n_proj, M, K, fd);
    } else if (sm_f16 <= (size_t)max_opt) {
        ensure_smem(k_krt_postnorm_res_and_prep_multi<BLK_K, 1>, sm_f16);
        k_krt_postnorm_res_and_prep_multi<BLK_K, 1><<<grid, nw * 32, sm_f16, st>>>(
            res_in, res_out, proj_out, post_w, post_eps, post_w_offset, pre_w, pre_eps, pre_w_offset,
            su0, su1, su2, su3, s20, s21, s22, s23, xq_multi, sc_multi, n_proj, M, K, fd);
    } else {
        // Fallback for giant K > 24K
        cudaMemcpyAsync(res_out, res_in, (size_t)M * (size_t)K * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
        k_krt_postnorm_res_add<<<M, 256, 0, st>>>(res_out, proj_out, post_w, post_eps, post_w_offset, M, K);
        dispatch_prep_multi_adaptive<1, BLK_K>(
            res_out, pre_w, pre_eps, pre_w_offset, su0, su1, su2, su3, s20, s21, s22, s23,
            xq_multi, sc_multi, nullptr, n_proj, M, K, st);
    }
}

template<int HAS_GATE, int BLK_K>
static inline void dispatch_gqa_combine_and_prep_o(
    const float* part_o, const float* part_m, const float* part_l,
    const __nv_bfloat16* attn_gate, const float* su, const float* s2,
    int8_t* xq_out, float* blk_sc,
    int n_q_heads, int n_splits, int head_dim, int K, cudaStream_t st
) {
    int n_blk128 = K >> 7;
    int nw = (n_blk128 < 32) ? n_blk128 : 32;
    FastDiv fd = make_fast_div((uint32_t)n_blk128);
    size_t sm_f32 = (size_t)K * sizeof(float);
    ensure_smem(k_krt_gqa_combine_and_prep_o<HAS_GATE, BLK_K>, sm_f32);
    k_krt_gqa_combine_and_prep_o<HAS_GATE, BLK_K><<<1, nw * 32, sm_f32, st>>>(
        part_o, part_m, part_l, attn_gate, su, s2, xq_out, blk_sc,
        n_q_heads, n_splits, head_dim, K, fd);
}

template<typename Fn>
static inline void ensure_l1_carveout(Fn kernel, size_t smem_b, int carveout_pct = 25) {
    ensure_smem(kernel, smem_b);
    cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, carveout_pct);
}

static inline size_t calc_streamk_4w_l1stream_smem(
    const KrtMultiProjDesc& desc, int rt_mode, int b_raw, int is_rle0, int is_rle1, int lut_mode, bool use_fw2
) {
    if (rt_mode == 3 || lut_mode == KRT_LUT_4W_L1TEX_L1STREAM) return 0u;
    int n_unique = 1;
    for (int p = 1; p < desc.n_proj; ++p) {
        bool dup = false;
        for (int q = 0; q < p; ++q) {
            if (desc.fast_w0[p] == desc.fast_w0[q] &&
                (rt_mode != 2 || (desc.fast_w1[p] == desc.fast_w1[q] && desc.fast_l0[p] == desc.fast_l0[q] && desc.fast_l1[p] == desc.fast_l1[q]))) {
                dup = true; break;
            }
        }
        if (!dup) ++n_unique;
    }
    bool load_s1 = (rt_mode == 2) && (lut_mode == KRT_LUT_4W_SMEM_L1STREAM);
    bool use_lut13 = (rt_mode == 0) && (b_raw == 0) && (!use_fw2) && (lut_mode == KRT_LUT_4W_SMEM_L1STREAM);
    size_t per_slot = (use_lut13 ? 16384u : 4096u)
        + (load_s1 ? 4096u : 0u)
        + ((rt_mode == 2 && !is_rle0) ? 1024u : 0u)
        + ((load_s1 && !is_rle1) ? 1024u : 0u);
    return (size_t)n_unique * per_slot;
}

#define KRT_LAUNCH_STREAMK_LUT(MODE, BLKK, BRAW, R0, R1, LM) do { \
    ensure_smem(k_krt_streamk_multi_m1<MODE, BLKK, BRAW, R0, R1, LM>, smem_b); \
    k_krt_streamk_multi_m1<MODE, BLKK, BRAW, R0, R1, LM><<<num_ctas, 32, smem_b, st>>>( \
        desc, info_mask_T, dither_T, prefix_popc_T, sk_partials, sk_done, \
        n_kblk, k0, tile_stride_b, total_work, num_ctas); \
} while (0)

#define KRT_LAUNCH_STREAMK_4W_LUT_FW2(MODE, BLKK, BRAW, R0, R1, LM, FW2) do { \
    size_t sm4 = calc_streamk_4w_l1stream_smem(desc, MODE, BRAW, R0, R1, LM, FW2); \
    int w_per_sm = (ctas_per_sm >= 8) ? ctas_per_sm : (ctas_per_sm * 4); \
    int num_w = compute_streamk_ctas(tot_nb, n_kblk, num_sms, w_per_sm); \
    int grid4 = (num_w + 3) / 4; \
    int cpct = (sm4 >= 16384u) ? 50 : 25; \
    ensure_l1_carveout(k_krt_streamk_4w_l1stream_m1<MODE, BLKK, BRAW, R0, R1, LM, FW2>, sm4, cpct); \
    k_krt_streamk_4w_l1stream_m1<MODE, BLKK, BRAW, R0, R1, LM, FW2><<<grid4, 128, sm4, st>>>( \
        desc, info_mask_T, dither_T, prefix_popc_T, sk_partials, sk_done, \
        n_kblk, k0, total_work, num_w); \
} while (0)

#define KRT_LAUNCH_STREAMK_4W_LUT(MODE, BLKK, BRAW, R0, R1, LM) do { \
    if ((MODE) == 0 && (BRAW) == 0 && any_fw2) { \
        KRT_LAUNCH_STREAMK_4W_LUT_FW2(MODE, BLKK, BRAW, R0, R1, LM, true); \
    } else { \
        KRT_LAUNCH_STREAMK_4W_LUT_FW2(MODE, BLKK, BRAW, R0, R1, LM, false); \
    } \
} while (0)

#define KRT_DISPATCH_STREAMK(MODE, BLKK, BRAW, R0, R1) do { \
    if      (lut_mode == KRT_LUT_4W_SMEM_L1STREAM)  KRT_LAUNCH_STREAMK_4W_LUT(MODE, BLKK, BRAW, R0, R1, KRT_LUT_4W_SMEM_L1STREAM); \
    else if (lut_mode == KRT_LUT_4W_L1TEX_L1STREAM) KRT_LAUNCH_STREAMK_4W_LUT(MODE, BLKK, BRAW, R0, R1, KRT_LUT_4W_L1TEX_L1STREAM); \
    else if (lut_mode == KRT_LUT_4W_DUAL_L1STREAM)  KRT_LAUNCH_STREAMK_4W_LUT(MODE, BLKK, BRAW, R0, R1, KRT_LUT_4W_DUAL_L1STREAM); \
    else if (lut_mode == KRT_LUT_REGL0_SMEM)        KRT_LAUNCH_STREAMK_LUT(MODE, BLKK, BRAW, R0, R1, KRT_LUT_REGL0_SMEM); \
    else if (lut_mode == KRT_LUT_L1TEX)             KRT_LAUNCH_STREAMK_LUT(MODE, BLKK, BRAW, R0, R1, KRT_LUT_L1TEX); \
    else if (lut_mode == KRT_LUT_SMEM_TEX_DUAL)     KRT_LAUNCH_STREAMK_LUT(MODE, BLKK, BRAW, R0, R1, KRT_LUT_SMEM_TEX_DUAL); \
    else                                            KRT_LAUNCH_STREAMK_LUT(MODE, BLKK, BRAW, R0, R1, KRT_LUT_SMEM); \
} while (0)

static inline int compute_streamk_ctas_cap(int tot_nb, int n_kblk, int num_sms, int ctas_per_sm, int max_splits) {
    int total_work = tot_nb * n_kblk;
    if (total_work <= 0) return 0;
    int target = num_sms * max(1, ctas_per_sm);
    int cap = max(1, tot_nb * max(1, min(n_kblk, max_splits - 1)));
    if (target > cap) target = cap;
    if (target > total_work) target = total_work;
    return max(1, target);
}

static inline void compute_safe_streamk_mbatch_plan(
    int tot_nb, int n_kblk, int blk_n, int mb, int num_sms, int w_per_sm,
    size_t sk_partials_cap, int* out_num_w, int* out_sk_stride
) {
    int total_work = tot_nb * n_kblk;
    int num_w = min(total_work, max(1, num_sms * w_per_sm));
    if (sk_partials_cap > 0u && tot_nb > 0 && mb > 0 && blk_n > 0) {
        size_t denom = (size_t)tot_nb * (size_t)mb * (size_t)blk_n;
        size_t max_sk = sk_partials_cap / denom;
        if (max_sk >= 3u) {
            size_t max_w = (max_sk - 2u) * (size_t)tot_nb;
            if ((size_t)num_w > max_w) num_w = (int)max_w;
        } else {
            num_w = min(num_w, tot_nb);
        }
    }
    if (num_w < 1) num_w = 1;
    int sk_stride = (num_w + tot_nb - 1) / max(1, tot_nb) + 2;
    *out_num_w = num_w;
    *out_sk_stride = sk_stride;
}

static inline void dispatch_streamk_np4p1_mbatch_impl(
    const KrtBp3MultiDesc& bdesc,
    const uint32_t* ps_fast_tbl,
    const uint32_t* info_mask_T, const uint32_t* dither_T, const uint16_t* prefix_popc_T,
    float* sk_partials, int32_t* sk_done,
    int M, int blk_k, int n_kblk, int num_sms, int ctas_per_sm, cudaStream_t st,
    size_t sk_partials_cap = 0u
) {
    int tot_nb = bdesc.nb_cum[bdesc.n_proj];
    int total_work = tot_nb * n_kblk;
    const int blk_n = 16384 / blk_k;
    const int mb = (M <= 8) ? 8 : 16;
    const bool use_reg_facc = (blk_k == 128) || (mb == 8);
    int w_per_sm = (mb == 8) ? ((blk_k == 128) ? 16 : 12) : ((blk_k == 128) ? 16 : 4);
    int num_w = 1, sk_stride = 3;
    compute_safe_streamk_mbatch_plan(tot_nb, n_kblk, blk_n, mb, num_sms, w_per_sm, sk_partials_cap, &num_w, &sk_stride);
    int grid4 = (num_w + 3) / 4;
    size_t sm = use_reg_facc ? 0u : ((size_t)4 * (size_t)mb * (size_t)blk_n * sizeof(float));
    int carve = use_reg_facc ? 75 : 100;
    if (mb == 8) {
        if (blk_k == 128) {
            if (ps_fast_tbl) { ensure_l1_carveout(k_krt_streamk_np4p1_tc_mbatch<128, 8, true>,  sm, carve); k_krt_streamk_np4p1_tc_mbatch<128, 8, true> <<<grid4, 128, sm, st>>>(bdesc, ps_fast_tbl, info_mask_T, dither_T, prefix_popc_T, sk_partials, sk_done, M, n_kblk, total_work, num_w, sk_stride); }
            else             { ensure_l1_carveout(k_krt_streamk_np4p1_tc_mbatch<128, 8, false>, sm, carve); k_krt_streamk_np4p1_tc_mbatch<128, 8, false><<<grid4, 128, sm, st>>>(bdesc, ps_fast_tbl, info_mask_T, dither_T, prefix_popc_T, sk_partials, sk_done, M, n_kblk, total_work, num_w, sk_stride); }
        } else {
            if (ps_fast_tbl) { ensure_l1_carveout(k_krt_streamk_np4p1_tc_mbatch<64, 8, true>,  sm, carve); k_krt_streamk_np4p1_tc_mbatch<64, 8, true> <<<grid4, 128, sm, st>>>(bdesc, ps_fast_tbl, info_mask_T, dither_T, prefix_popc_T, sk_partials, sk_done, M, n_kblk, total_work, num_w, sk_stride); }
            else             { ensure_l1_carveout(k_krt_streamk_np4p1_tc_mbatch<64, 8, false>, sm, carve); k_krt_streamk_np4p1_tc_mbatch<64, 8, false><<<grid4, 128, sm, st>>>(bdesc, ps_fast_tbl, info_mask_T, dither_T, prefix_popc_T, sk_partials, sk_done, M, n_kblk, total_work, num_w, sk_stride); }
        }
    } else {
        if (blk_k == 128) {
            if (ps_fast_tbl) { ensure_l1_carveout(k_krt_streamk_np4p1_tc_mbatch<128, 16, true>,  sm, carve); k_krt_streamk_np4p1_tc_mbatch<128, 16, true> <<<grid4, 128, sm, st>>>(bdesc, ps_fast_tbl, info_mask_T, dither_T, prefix_popc_T, sk_partials, sk_done, M, n_kblk, total_work, num_w, sk_stride); }
            else             { ensure_l1_carveout(k_krt_streamk_np4p1_tc_mbatch<128, 16, false>, sm, carve); k_krt_streamk_np4p1_tc_mbatch<128, 16, false><<<grid4, 128, sm, st>>>(bdesc, ps_fast_tbl, info_mask_T, dither_T, prefix_popc_T, sk_partials, sk_done, M, n_kblk, total_work, num_w, sk_stride); }
        } else {
            if (ps_fast_tbl) { ensure_l1_carveout(k_krt_streamk_np4p1_tc_mbatch<64, 16, true>,  sm, carve); k_krt_streamk_np4p1_tc_mbatch<64, 16, true> <<<grid4, 128, sm, st>>>(bdesc, ps_fast_tbl, info_mask_T, dither_T, prefix_popc_T, sk_partials, sk_done, M, n_kblk, total_work, num_w, sk_stride); }
            else             { ensure_l1_carveout(k_krt_streamk_np4p1_tc_mbatch<64, 16, false>, sm, carve); k_krt_streamk_np4p1_tc_mbatch<64, 16, false><<<grid4, 128, sm, st>>>(bdesc, ps_fast_tbl, info_mask_T, dither_T, prefix_popc_T, sk_partials, sk_done, M, n_kblk, total_work, num_w, sk_stride); }
        }
    }
    (void)ctas_per_sm;
}

static inline void dispatch_streamk_zp4_mbatch_impl(
    const KrtBp3MultiDesc& bdesc,
    float* sk_partials, int32_t* sk_done,
    int M, int blk_k, int n_kblk, int num_sms, int ctas_per_sm, cudaStream_t st,
    size_t sk_partials_cap = 0u
) {
    int tot_nb = bdesc.nb_cum[bdesc.n_proj];
    int total_work = tot_nb * n_kblk;
    const int blk_n = 16384 / blk_k;
    const int mb = (M <= 8) ? 8 : 16;
    const bool use_reg_facc = (blk_k == 128) || (mb == 8);
    int w_per_sm = (mb == 8) ? ((blk_k == 128) ? 24 : 16) : ((blk_k == 128) ? 16 : 4);
    int num_w = 1, sk_stride = 3;
    compute_safe_streamk_mbatch_plan(tot_nb, n_kblk, blk_n, mb, num_sms, w_per_sm, sk_partials_cap, &num_w, &sk_stride);
    int grid4 = (num_w + 3) / 4;
    size_t sm = use_reg_facc ? 0u : ((size_t)4 * (size_t)mb * (size_t)blk_n * sizeof(float));
    int carve = use_reg_facc ? 50 : 100;
    if (mb == 8) {
        if (blk_k == 128) { ensure_l1_carveout(k_krt_streamk_zp4_tc_mbatch<128, 8>, sm, carve); k_krt_streamk_zp4_tc_mbatch<128, 8><<<grid4, 128, sm, st>>>(bdesc, sk_partials, sk_done, M, n_kblk, total_work, num_w, sk_stride); }
        else              { ensure_l1_carveout(k_krt_streamk_zp4_tc_mbatch<64, 8>,  sm, carve); k_krt_streamk_zp4_tc_mbatch<64, 8> <<<grid4, 128, sm, st>>>(bdesc, sk_partials, sk_done, M, n_kblk, total_work, num_w, sk_stride); }
    } else {
        if (blk_k == 128) { ensure_l1_carveout(k_krt_streamk_zp4_tc_mbatch<128, 16>, sm, carve); k_krt_streamk_zp4_tc_mbatch<128, 16><<<grid4, 128, sm, st>>>(bdesc, sk_partials, sk_done, M, n_kblk, total_work, num_w, sk_stride); }
        else              { ensure_l1_carveout(k_krt_streamk_zp4_tc_mbatch<64, 16>,  sm, carve); k_krt_streamk_zp4_tc_mbatch<64, 16> <<<grid4, 128, sm, st>>>(bdesc, sk_partials, sk_done, M, n_kblk, total_work, num_w, sk_stride); }
    }
    (void)ctas_per_sm;
}

static inline void dispatch_streamk_fitq2_mbatch_impl(
    const KrtBp3MultiDesc& bdesc,
    float* sk_partials, int32_t* sk_done,
    int M, int n_kblk, int num_sms, int b_raw, cudaStream_t st,
    size_t sk_partials_cap = 0u
) {
    int tot_nb = bdesc.nb_cum[bdesc.n_proj];
    int total_work = tot_nb * n_kblk;
    const int mb = (M <= 8) ? 8 : 16;
    const bool row_sc = (b_raw != 0);
    int w_per_sm = (mb == 8) ? (row_sc ? 24 : 16) : (row_sc ? 16 : 12);
    int num_w = 1, sk_stride = 3;
    compute_safe_streamk_mbatch_plan(tot_nb, n_kblk, 128, mb, num_sms, w_per_sm, sk_partials_cap, &num_w, &sk_stride);
    int grid4 = (num_w + 3) / 4;
    if (mb == 8) {
        if (row_sc) { ensure_l1_carveout(k_krt_streamk_fitq2_tc_mbatch<8, true>,  0u, 25); k_krt_streamk_fitq2_tc_mbatch<8, true> <<<grid4, 128, 0, st>>>(bdesc, sk_partials, sk_done, M, n_kblk, total_work, num_w, sk_stride); }
        else        { ensure_l1_carveout(k_krt_streamk_fitq2_tc_mbatch<8, false>, 0u, 25); k_krt_streamk_fitq2_tc_mbatch<8, false><<<grid4, 128, 0, st>>>(bdesc, sk_partials, sk_done, M, n_kblk, total_work, num_w, sk_stride); }
    } else {
        if (row_sc) { ensure_l1_carveout(k_krt_streamk_fitq2_tc_mbatch<16, true>,  0u, 25); k_krt_streamk_fitq2_tc_mbatch<16, true> <<<grid4, 128, 0, st>>>(bdesc, sk_partials, sk_done, M, n_kblk, total_work, num_w, sk_stride); }
        else        { ensure_l1_carveout(k_krt_streamk_fitq2_tc_mbatch<16, false>, 0u, 25); k_krt_streamk_fitq2_tc_mbatch<16, false><<<grid4, 128, 0, st>>>(bdesc, sk_partials, sk_done, M, n_kblk, total_work, num_w, sk_stride); }
    }
}

static inline void dispatch_streamk_multi_m1_impl(
    const KrtMultiProjDesc& desc,
    const uint32_t* info_mask_T, const uint32_t* dither_T, const uint16_t* prefix_popc_T,
    float* sk_partials, int32_t* sk_done,
    int rt_mode, int blk_k, int b_raw, int is_rle0, int is_rle1,
    int n_kblk, int k0, int max_tile_bytes, int lut_mode, int num_sms, int ctas_per_sm,
    cudaStream_t st,
    const uint32_t* ps_fast_tbl = nullptr
) {
    int tot_nb = desc.nb_cum[desc.n_proj];
    int total_work = tot_nb * n_kblk;
    if (rt_mode == 6) {
        KrtBp3MultiDesc bdesc;
        memset(&bdesc, 0, sizeof(bdesc));
        bdesc.n_proj = desc.n_proj;
        for (int i = 0; i < desc.n_proj; ++i) {
            bdesc.rt_buf[i]       = desc.rt_buf[i];
            bdesc.tile_off_16b[i] = desc.tile_off_16b[i];
            bdesc.x_i8[i]         = desc.x_i8[i];
            bdesc.x_sc[i]         = desc.x_sc[i];
            bdesc.sv[i]           = desc.sv[i];
            bdesc.y_out[i]        = desc.y_out[i];
            bdesc.N[i]            = desc.N[i];
            bdesc.nb_cum[i]       = desc.nb_cum[i];
        }
        bdesc.nb_cum[desc.n_proj] = desc.nb_cum[desc.n_proj];
        const int tot_nh = tot_nb * 2;
        const int half_work = tot_nh * n_kblk;
        int w_per_sm = (ctas_per_sm >= 12) ? min(ctas_per_sm, 32) : 24;
        // Avoid excessive Stream-K split contention on small-N projections (e.g. o_proj): >=4 K-blocks/warp
        int max_sensible_w = max(tot_nh, half_work / 4);
        int num_w = min(min(half_work, max_sensible_w), num_sms * w_per_sm);
        if (num_w < 1) num_w = 1;
        int sk_stride = (num_w + tot_nh - 1) / max(1, tot_nh) + 2;
        int grid4 = (num_w + 3) / 4;
        const bool had16 = (is_rle0 != 0);
        const bool row_sc = (b_raw != 0);
        if (had16) {
            if (row_sc) { cudaFuncSetAttribute(k_krt_streamk_fitq2_m1<true, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 0); k_krt_streamk_fitq2_m1<true, true> <<<grid4, 128, 0, st>>>(bdesc, sk_partials, sk_done, n_kblk, half_work, num_w, sk_stride); }
            else        { cudaFuncSetAttribute(k_krt_streamk_fitq2_m1<true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 0); k_krt_streamk_fitq2_m1<true, false><<<grid4, 128, 0, st>>>(bdesc, sk_partials, sk_done, n_kblk, half_work, num_w, sk_stride); }
        } else {
            if (row_sc) { cudaFuncSetAttribute(k_krt_streamk_fitq2_m1<false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 0); k_krt_streamk_fitq2_m1<false, true> <<<grid4, 128, 0, st>>>(bdesc, sk_partials, sk_done, n_kblk, half_work, num_w, sk_stride); }
            else        { cudaFuncSetAttribute(k_krt_streamk_fitq2_m1<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 0); k_krt_streamk_fitq2_m1<false, false><<<grid4, 128, 0, st>>>(bdesc, sk_partials, sk_done, n_kblk, half_work, num_w, sk_stride); }
        }
        return;
    }
    if (rt_mode == 5) {
        KrtBp3MultiDesc bdesc;
        memset(&bdesc, 0, sizeof(bdesc));
        bdesc.n_proj = desc.n_proj;
        for (int i = 0; i < desc.n_proj; ++i) {
            bdesc.rt_buf[i]       = desc.rt_buf[i];
            bdesc.tile_off_16b[i] = desc.tile_off_16b[i];
            bdesc.x_i8[i]         = desc.x_i8[i];
            bdesc.x_sc[i]         = desc.x_sc[i];
            bdesc.sv[i]           = desc.sv[i];
            bdesc.y_out[i]        = desc.y_out[i];
            bdesc.N[i]            = desc.N[i];
            bdesc.nb_cum[i]       = desc.nb_cum[i];
        }
        bdesc.nb_cum[desc.n_proj] = desc.nb_cum[desc.n_proj];
        int w_per_sm = (ctas_per_sm >= 12) ? ctas_per_sm : 32;
        int num_w = min(total_work, num_sms * w_per_sm);
        if (num_w < 1) num_w = 1;
        int sk_stride = (num_w + tot_nb - 1) / max(1, tot_nb) + 2;
        int grid4 = (num_w + 3) / 4;
        if (blk_k == 128) {
            cudaFuncSetAttribute(k_krt_streamk_zp4_m1<128>, cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            k_krt_streamk_zp4_m1<128><<<grid4, 128, 0, st>>>(bdesc, sk_partials, sk_done, n_kblk, total_work, num_w, sk_stride);
        } else {
            cudaFuncSetAttribute(k_krt_streamk_zp4_m1<64>, cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            k_krt_streamk_zp4_m1<64><<<grid4, 128, 0, st>>>(bdesc, sk_partials, sk_done, n_kblk, total_work, num_w, sk_stride);
        }
        return;
    }
    if (rt_mode == 4) {
        KrtBp3MultiDesc bdesc;
        memset(&bdesc, 0, sizeof(bdesc));
        bdesc.n_proj = desc.n_proj;
        for (int i = 0; i < desc.n_proj; ++i) {
            bdesc.rt_buf[i]       = desc.rt_buf[i];
            bdesc.tile_off_16b[i] = desc.tile_off_16b[i];
            bdesc.x_i8[i]         = desc.x_i8[i];
            bdesc.x_sc[i]         = desc.x_sc[i];
            bdesc.sv[i]           = desc.sv[i];
            bdesc.y_out[i]        = desc.y_out[i];
            bdesc.N[i]            = desc.N[i];
            bdesc.nb_cum[i]       = desc.nb_cum[i];
        }
        bdesc.nb_cum[desc.n_proj] = desc.nb_cum[desc.n_proj];
        int w_per_sm = (ctas_per_sm >= 12) ? min(ctas_per_sm, 24) : 24;
        int num_w = min(total_work, num_sms * w_per_sm);
        if (num_w < 1) num_w = 1;
        int sk_stride = (num_w + tot_nb - 1) / max(1, tot_nb) + 2;
        int grid4 = (num_w + 3) / 4;
        if (blk_k == 128) {
            if (ps_fast_tbl) {
                cudaFuncSetAttribute(k_krt_streamk_np4p1_m1<128, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                k_krt_streamk_np4p1_m1<128, true><<<grid4, 128, 0, st>>>(bdesc, ps_fast_tbl, info_mask_T, dither_T, prefix_popc_T, sk_partials, sk_done, n_kblk, total_work, num_w, sk_stride);
            } else {
                cudaFuncSetAttribute(k_krt_streamk_np4p1_m1<128, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                k_krt_streamk_np4p1_m1<128, false><<<grid4, 128, 0, st>>>(bdesc, ps_fast_tbl, info_mask_T, dither_T, prefix_popc_T, sk_partials, sk_done, n_kblk, total_work, num_w, sk_stride);
            }
        } else {
            if (ps_fast_tbl) {
                cudaFuncSetAttribute(k_krt_streamk_np4p1_m1<64, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                k_krt_streamk_np4p1_m1<64, true><<<grid4, 128, 0, st>>>(bdesc, ps_fast_tbl, info_mask_T, dither_T, prefix_popc_T, sk_partials, sk_done, n_kblk, total_work, num_w, sk_stride);
            } else {
                cudaFuncSetAttribute(k_krt_streamk_np4p1_m1<64, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                k_krt_streamk_np4p1_m1<64, false><<<grid4, 128, 0, st>>>(bdesc, ps_fast_tbl, info_mask_T, dither_T, prefix_popc_T, sk_partials, sk_done, n_kblk, total_work, num_w, sk_stride);
            }
        }
        return;
    }
    if (rt_mode == 3) {
        KrtBp3MultiDesc bdesc;
        memset(&bdesc, 0, sizeof(bdesc));
        bdesc.n_proj = desc.n_proj;
        for (int i = 0; i < desc.n_proj; ++i) {
            bdesc.rt_buf[i]       = desc.rt_buf[i];
            bdesc.tile_off_16b[i] = desc.tile_off_16b[i];
            bdesc.x_i8[i]         = desc.x_i8[i];
            bdesc.x_sc[i]         = desc.x_sc[i];
            bdesc.sv[i]           = desc.sv[i];
            bdesc.y_out[i]        = desc.y_out[i];
            bdesc.N[i]            = desc.N[i];
            bdesc.nb_cum[i]       = desc.nb_cum[i];
        }
        bdesc.nb_cum[desc.n_proj] = desc.nb_cum[desc.n_proj];
        int w_per_sm = (ctas_per_sm >= 12) ? ctas_per_sm : 24;
        int num_w = compute_streamk_ctas(tot_nb, n_kblk, num_sms, w_per_sm);
        int grid4 = (num_w + 3) / 4;
        if (blk_k == 128) {
            cudaFuncSetAttribute(k_krt_streamk_bp3e4_m1<128>, cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            k_krt_streamk_bp3e4_m1<128><<<grid4, 128, 0, st>>>(
                bdesc, info_mask_T, dither_T, prefix_popc_T, sk_partials, sk_done,
                n_kblk, k0, total_work, num_w);
        } else {
            cudaFuncSetAttribute(k_krt_streamk_bp3e4_m1<64>, cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            k_krt_streamk_bp3e4_m1<64><<<grid4, 128, 0, st>>>(
                bdesc, info_mask_T, dither_T, prefix_popc_T, sk_partials, sk_done,
                n_kblk, k0, total_work, num_w);
        }
        return;
    }
    bool any_fw2 = false;
    for (int i = 0; i < desc.n_proj; ++i) {
        if (desc.fast_w2_len[i] != nullptr) { any_fw2 = true; break; }
    }
    int num_ctas = compute_streamk_ctas(tot_nb, n_kblk, num_sms, ctas_per_sm);
    int tile_stride_b = ((max_tile_bytes + 15) & ~15) + 16;
    size_t smem_b = calc_streamk_m1_smem(rt_mode, is_rle0, is_rle1, lut_mode, tile_stride_b);

    if (rt_mode == 0 && b_raw == 0) {
        if (blk_k == 128) KRT_DISPATCH_STREAMK(0, 128, 0, 0, 0);
        else              KRT_DISPATCH_STREAMK(0,  64, 0, 0, 0);
    } else if (rt_mode == 0 && b_raw == 1) {
        if (blk_k == 128) KRT_DISPATCH_STREAMK(0, 128, 1, 0, 0);
        else              KRT_DISPATCH_STREAMK(0,  64, 1, 0, 0);
    } else if (rt_mode == 0 && b_raw == 3) {
        if (blk_k == 128) KRT_DISPATCH_STREAMK(0, 128, 3, 0, 0);
        else              KRT_DISPATCH_STREAMK(0,  64, 3, 0, 0);
    } else if (rt_mode == 1) {
        if (blk_k == 128) KRT_DISPATCH_STREAMK(1, 128, 0, 0, 0);
        else              KRT_DISPATCH_STREAMK(1,  64, 0, 0, 0);
    } else if (rt_mode == 2 && is_rle0 && is_rle1) {
        if (blk_k == 128) KRT_DISPATCH_STREAMK(2, 128, 0, 1, 1);
        else              KRT_DISPATCH_STREAMK(2,  64, 0, 1, 1);
    } else {
        if (blk_k == 128) KRT_DISPATCH_STREAMK(2, 128, 0, 1, 0);
        else              KRT_DISPATCH_STREAMK(2,  64, 0, 1, 0);
    }
}

#define KRT_DISPATCH_M16(MODE, BLKK, R0, R1) do { \
    if (outer_sk <= 1) { \
        ensure_smem(k_krt_mma_m16<MODE, BLKK, R0, R1, 0>, smem_b); \
        k_krt_mma_m16<MODE, BLKK, R0, R1, 0><<<dim3(n_nblk, 1, 1), 32, smem_b, st>>>( \
            rt_buf, tile_off_16b, info_mask_T, dither_T, prefix_popc_T, \
            fast_w0, fast_l0, fast_w1, fast_l1, s0, s1, x_i8_pack, x_blk_sc, sv, y_out, M, N, n_kblk, k0, tile_stride_b, 1); \
    } else { \
        ensure_smem(k_krt_mma_m16<MODE, BLKK, R0, R1, 1>, smem_b); \
        k_krt_mma_m16<MODE, BLKK, R0, R1, 1><<<dim3(n_nblk, outer_sk, 1), 32, smem_b, st>>>( \
            rt_buf, tile_off_16b, info_mask_T, dither_T, prefix_popc_T, \
            fast_w0, fast_l0, fast_w1, fast_l1, s0, s1, x_i8_pack, x_blk_sc, sv, sk_buf, M, N, n_kblk, k0, tile_stride_b, outer_sk); \
        int tot4 = (M * N) >> 2; \
        k_krt_reduce_sk_bf16<<<(tot4 + 255) / 256, 256, 0, st>>>(sk_buf, (__nv_bfloat16*)y_out, outer_sk, M * N); \
    } \
} while (0)

#define KRT_DISPATCH_M64(MODE, BLKK, R0, R1) do { \
    int bm = (BLKK == 128) ? 64 : 32; \
    int threads = (BLKK == 128) ? 128 : 64; \
    ensure_smem(k_krt_fused_mma_m64<MODE, BLKK, R0, R1>, smem_b); \
    k_krt_fused_mma_m64<MODE, BLKK, R0, R1><<<dim3(n_nblk, (M + bm - 1) / bm, 1), threads, smem_b, st>>>( \
        rt_buf, tile_off_16b, info_mask_T, dither_T, prefix_popc_T, \
        fast_w0, fast_l0, fast_w1, fast_l1, s0, s1, x_i8_pack, x_blk_sc, sv, (__nv_bfloat16*)y_out, M, N, n_kblk, k0, tile_stride_b); \
} while (0)

#define KRT_DISPATCH_UNPACK_BP3_STRIP(BLKK, NB_START) do { \
    int total_t = n_nblk * n_kblk; \
    int grid_u = min((total_t + 3) / 4, get_cur_num_sms() * 6); \
    if (grid_u < 1) grid_u = 1; \
    ensure_l1_carveout(k_krt_unpack_bp3e4_nk<BLKK>, smem_b, 100); \
    k_krt_unpack_bp3e4_nk<BLKK><<<grid_u, 128, smem_b, st>>>( \
        rt_buf, tile_off_16b, info_mask_T, dither_T, prefix_popc_T, \
        w_out, tile_scales, N, n_kblk, n_nblk, k0, (NB_START)); \
} while (0)
#define KRT_DISPATCH_UNPACK_BP3(BLKK) KRT_DISPATCH_UNPACK_BP3_STRIP(BLKK, 0)

#define KRT_DISPATCH_UNPACK_ZP4_STRIP(BLKK, NB_START) do { \
    int total_t = n_nblk * n_kblk; \
    int grid_u = min((total_t + 3) / 4, get_cur_num_sms() * 6); \
    if (grid_u < 1) grid_u = 1; \
    ensure_l1_carveout(k_krt_unpack_zp4_nk<BLKK>, smem_b, 50); \
    k_krt_unpack_zp4_nk<BLKK><<<grid_u, 128, smem_b, st>>>( \
        rt_buf, tile_off_16b, w_out, tile_scales, N, n_kblk, n_nblk, (NB_START)); \
} while (0)
#define KRT_DISPATCH_UNPACK_ZP4(BLKK) KRT_DISPATCH_UNPACK_ZP4_STRIP(BLKK, 0)

#define KRT_DISPATCH_UNPACK_NP4_STRIP(BLKK, PS_TBL, NB_START) do { \
    int total_t = n_nblk * n_kblk; \
    int grid_u = min((total_t + 3) / 4, get_cur_num_sms() * 4); \
    if (grid_u < 1) grid_u = 1; \
    if ((PS_TBL) != nullptr) { \
        ensure_l1_carveout(k_krt_unpack_np4p1_nk<BLKK, true>, smem_b, 75); \
        k_krt_unpack_np4p1_nk<BLKK, true><<<grid_u, 128, smem_b, st>>>( \
            rt_buf, tile_off_16b, (PS_TBL), info_mask_T, dither_T, prefix_popc_T, \
            w_out, tile_scales, N, n_kblk, n_nblk, (NB_START)); \
    } else { \
        ensure_l1_carveout(k_krt_unpack_np4p1_nk<BLKK, false>, smem_b, 75); \
        k_krt_unpack_np4p1_nk<BLKK, false><<<grid_u, 128, smem_b, st>>>( \
            rt_buf, tile_off_16b, nullptr, info_mask_T, dither_T, prefix_popc_T, \
            w_out, tile_scales, N, n_kblk, n_nblk, (NB_START)); \
    } \
} while (0)
#define KRT_DISPATCH_UNPACK_NP4(BLKK, PS_TBL) KRT_DISPATCH_UNPACK_NP4_STRIP(BLKK, PS_TBL, 0)

#define KRT_DISPATCH_UNPACK_STRIP(MODE, BLKK, BRAW, R0, R1, NB_START) do { \
    if ((BRAW) == 0) { \
        int total_t = n_nblk * n_kblk; \
        int grid_u = min((total_t + 3) / 4, get_cur_num_sms() * 4); \
        if (grid_u < 1) grid_u = 1; \
        ensure_l1_carveout(k_krt_unpack_nk<MODE, BLKK, BRAW, R0, R1>, smem_b, 100); \
        k_krt_unpack_nk<MODE, BLKK, BRAW, R0, R1><<<grid_u, 128, smem_b, st>>>( \
            rt_buf, tile_off_16b, info_mask_T, dither_T, prefix_popc_T, \
            fast_w0, fast_l0, fast_w1, fast_l1, s0, s1, w_out, tile_scales, N, n_kblk, n_nblk, k0, (NB_START)); \
    } else { \
        ensure_smem(k_krt_unpack_nk<MODE, BLKK, BRAW, R0, R1>, smem_b); \
        k_krt_unpack_nk<MODE, BLKK, BRAW, R0, R1><<<n_nblk * n_kblk, 32, smem_b, st>>>( \
            rt_buf, tile_off_16b, info_mask_T, dither_T, prefix_popc_T, \
            fast_w0, fast_l0, fast_w1, fast_l1, s0, s1, w_out, tile_scales, N, n_kblk, n_nblk, k0, (NB_START)); \
    } \
} while (0)
#define KRT_DISPATCH_UNPACK(MODE, BLKK, BRAW, R0, R1) KRT_DISPATCH_UNPACK_STRIP(MODE, BLKK, BRAW, R0, R1, 0)

#define KRT_DISPATCH_UNPACK_BRAW_HILO_STRIP(BLKK, BRAW, NB_START) do { \
    int total_t = n_nblk * n_kblk; \
    int grid_u = min((total_t + 3) / 4, get_cur_num_sms() * 4); \
    if (grid_u < 1) grid_u = 1; \
    size_t sm_hilo = 4096u + 2u * 4u * 32u * (size_t)((BLKK) / 4 + 1) * sizeof(uint32_t); \
    uint32_t* w_hi_ptr = reinterpret_cast<uint32_t*>(w_out); \
    uint32_t* w_lo_ptr = reinterpret_cast<uint32_t*>(reinterpret_cast<int8_t*>(w_out) + (size_t)N * (size_t)(n_kblk * (BLKK))); \
    ensure_l1_carveout(k_krt_unpack_braw_hilo_nk<BLKK, BRAW>, sm_hilo, 75); \
    k_krt_unpack_braw_hilo_nk<BLKK, BRAW><<<grid_u, 128, sm_hilo, st>>>( \
        rt_buf, tile_off_16b, info_mask_T, dither_T, prefix_popc_T, \
        fast_w0, s0, w_hi_ptr, w_lo_ptr, tile_scales, N, n_kblk, n_nblk, k0, (NB_START)); \
} while (0)

// Include Pure C++ Layer Engine (uses all dispatch helpers above)
#include "krt_layer_engine.cuh"

// ==============================================================================
// 8. C DLL EXPORTS (v2 `krt_*` API + 100% Backward-Compatible v1 `launch_pclq_*`)
// ==============================================================================
KRT_EXPORT int krt_probe_device_profile(int device_id, KrtDeviceProfile* out) {
    return krt_probe_device_profile_impl(device_id, out);
}

KRT_EXPORT int krt_configure_persisting_l2(void* stream, void* base_ptr, uint64_t num_bytes, float hit_ratio) {
    return krt_configure_persisting_l2_impl((cudaStream_t)stream, base_ptr, (size_t)num_bytes, hit_ratio);
}

KRT_EXPORT int krt_reset_persisting_l2(void* stream) {
    return krt_reset_persisting_l2_impl((cudaStream_t)stream);
}

KRT_EXPORT void launch_pclq_prep_i8_blk_bf16(
    const void* x, const float* su, const float* s2,
    int8_t* xq_out, float* blk_scales, int M, int K, int blk_k, void* stream
) {
    if (blk_k == 128) dispatch_prep_adaptive<0, 128>((const __nv_bfloat16*)x, nullptr, su, s2, xq_out, blk_scales, nullptr, M, K, (cudaStream_t)stream);
    else              dispatch_prep_adaptive<0,  64>((const __nv_bfloat16*)x, nullptr, su, s2, xq_out, blk_scales, nullptr, M, K, (cudaStream_t)stream);
}

KRT_EXPORT void launch_krt_prep_i8_blk_adaptive(
    const void* x0, const void* x1, const float* su, const float* s2,
    int8_t* xq_out, float* blk_scales, float* g_tmp,
    int act_mode, int M, int K, int blk_k, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    if (act_mode == 1) {
        if (blk_k == 128) dispatch_prep_adaptive<1, 128>((const __nv_bfloat16*)x0, (const __nv_bfloat16*)x1, su, s2, xq_out, blk_scales, g_tmp, M, K, st);
        else              dispatch_prep_adaptive<1,  64>((const __nv_bfloat16*)x0, (const __nv_bfloat16*)x1, su, s2, xq_out, blk_scales, g_tmp, M, K, st);
    } else if (act_mode == 2) {
        if (blk_k == 128) dispatch_prep_adaptive<2, 128>((const __nv_bfloat16*)x0, (const __nv_bfloat16*)x1, su, s2, xq_out, blk_scales, g_tmp, M, K, st);
        else              dispatch_prep_adaptive<2,  64>((const __nv_bfloat16*)x0, (const __nv_bfloat16*)x1, su, s2, xq_out, blk_scales, g_tmp, M, K, st);
    } else {
        if (blk_k == 128) dispatch_prep_adaptive<0, 128>((const __nv_bfloat16*)x0, nullptr, su, s2, xq_out, blk_scales, g_tmp, M, K, st);
        else              dispatch_prep_adaptive<0,  64>((const __nv_bfloat16*)x0, nullptr, su, s2, xq_out, blk_scales, g_tmp, M, K, st);
    }
}

KRT_EXPORT void launch_pclq_silu_mul_prep_i8_blk_bf16(
    const void* gate, const void* up, const float* su, const float* s2,
    int8_t* xq_out, float* blk_scales, int M, int K, int blk_k, void* stream
) {
    launch_krt_prep_i8_blk_adaptive(gate, up, su, s2, xq_out, blk_scales, nullptr, 1, M, K, blk_k, stream);
}

KRT_EXPORT void launch_pclq_sigmoid_mul_prep_i8_blk_bf16(
    const void* attn_out, const void* attn_gate, const float* su, const float* s2,
    int8_t* xq_out, float* blk_scales, int M, int K, int blk_k, void* stream
) {
    launch_krt_prep_i8_blk_adaptive(attn_out, attn_gate, su, s2, xq_out, blk_scales, nullptr, 2, M, K, blk_k, stream);
}

KRT_EXPORT void launch_krt_prep_multi_i8_blk_v2(
    const void* x, const void* norm_w, float rms_eps, float norm_w_offset,
    const float* su0, const float* su1, const float* su2, const float* su3,
    const float* s20, const float* s21, const float* s22, const float* s23,
    int8_t* xq_multi, float* sc_multi, float* g_tmp,
    int n_proj, int M, int K, int blk_k, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    if (norm_w == nullptr && rms_eps < 0.0f) {
        if (blk_k == 128) dispatch_prep_multi_adaptive<0, 128>((const __nv_bfloat16*)x, nullptr, 0.0f, 0.0f, su0, su1, su2, su3, s20, s21, s22, s23, xq_multi, sc_multi, g_tmp, n_proj, M, K, st);
        else              dispatch_prep_multi_adaptive<0,  64>((const __nv_bfloat16*)x, nullptr, 0.0f, 0.0f, su0, su1, su2, su3, s20, s21, s22, s23, xq_multi, sc_multi, g_tmp, n_proj, M, K, st);
    } else {
        if (blk_k == 128) dispatch_prep_multi_adaptive<1, 128>((const __nv_bfloat16*)x, (const __nv_bfloat16*)norm_w, rms_eps, norm_w_offset, su0, su1, su2, su3, s20, s21, s22, s23, xq_multi, sc_multi, g_tmp, n_proj, M, K, st);
        else              dispatch_prep_multi_adaptive<1,  64>((const __nv_bfloat16*)x, (const __nv_bfloat16*)norm_w, rms_eps, norm_w_offset, su0, su1, su2, su3, s20, s21, s22, s23, xq_multi, sc_multi, g_tmp, n_proj, M, K, st);
    }
}

KRT_EXPORT void launch_pclq_prep_multi_i8_blk_bf16(
    const void* x, const void* norm_w, float rms_eps,
    const float* su0, const float* su1, const float* su2, const float* su3,
    const float* s20, const float* s21, const float* s22, const float* s23,
    int8_t* xq_multi, float* sc_multi, int n_proj, int M, int K, int blk_k, void* stream
) {
    launch_krt_prep_multi_i8_blk_v2(
        x, norm_w, (norm_w == nullptr) ? -1.0f : rms_eps, 0.0f,
        su0, su1, su2, su3, s20, s21, s22, s23, xq_multi, sc_multi, nullptr, n_proj, M, K, blk_k, stream);
}

// Persistent Stream-K v2 Single & Multi M=1 Export
KRT_EXPORT void launch_krt_streamk_multi_m1(
    int n_proj,
    const uint8_t* const* rt_bufs, const uint32_t* const* tile_offs,
    const uint32_t* const* fw0s, const uint8_t* const* fl0s,
    const uint32_t* const* fw1s, const uint8_t* const* fl1s,
    const uint32_t* const* reg_luts, const uint32_t* const* fw2_vals, const uint8_t* const* fw2_lens,
    const uint32_t* const* fc0s, const uint16_t* const* fi0s, const uint16_t* const* cl0s, const int* ml0s, const uint32_t* const* sp0s,
    const uint32_t* const* fc1s, const uint16_t* const* fi1s, const uint16_t* const* cl1s, const int* ml1s, const uint32_t* const* sp1s,
    const int32_t* const* x_i8s, const float* const* x_scs, const float* const* svs,
    void* const* y_outs, float* sk_partials, int32_t* sk_done, const int* Ns,
    const uint32_t* info_mask_T, const uint32_t* dither_T, const uint16_t* prefix_popc_T,
    int rt_mode, int blk_k, int b_raw, int is_rle0, int is_rle1,
    int n_kblk, int k0, int max_tile_bytes, int lut_mode, int num_sms, int ctas_per_sm, void* stream
) {
    KrtMultiProjDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.n_proj = n_proj;
    int blk_n = 16384 / blk_k;
    int tot_nb = 0;
    for (int p = 0; p < n_proj; ++p) {
        desc.rt_buf[p]       = rt_bufs[p];
        desc.tile_off_16b[p] = tile_offs[p];
        desc.fast_w0[p]      = fw0s[p]; desc.fast_l0[p] = fl0s[p];
        desc.fast_w1[p]      = fw1s[p]; desc.fast_l1[p] = fl1s[p];
        desc.reg_lut32[p]    = reg_luts ? reg_luts[p] : nullptr;
        desc.fast_w2_val[p]  = fw2_vals ? fw2_vals[p] : nullptr;
        desc.fast_w2_len[p]  = fw2_lens ? fw2_lens[p] : nullptr;
        desc.slow0[p]        = make_canon_slow(fc0s[p], fi0s[p], cl0s[p], ml0s[p], sp0s[p]);
        desc.slow1[p]        = make_canon_slow(fc1s[p], fi1s[p], cl1s[p], ml1s[p], sp1s[p]);
        desc.x_i8[p]         = x_i8s[p]; desc.x_sc[p] = x_scs[p]; desc.sv[p] = svs[p];
        desc.y_out[p]        = (__nv_bfloat16*)y_outs[p];
        desc.N[p]            = Ns[p];
        desc.nb_cum[p]       = tot_nb;
        tot_nb += (Ns[p] + blk_n - 1) / blk_n;
    }
    desc.nb_cum[n_proj] = tot_nb;
    if (num_sms <= 0) num_sms = get_cur_num_sms();
    if (ctas_per_sm <= 0) ctas_per_sm = 3;
    dispatch_streamk_multi_m1_impl(
        desc, info_mask_T, dither_T, prefix_popc_T, sk_partials, sk_done,
        rt_mode, blk_k, b_raw, is_rle0, is_rle1, n_kblk, k0, max_tile_bytes,
        lut_mode, num_sms, ctas_per_sm, (cudaStream_t)stream);
}

// Backward-compatible v1 single-proj M=1 entry (routes to v2 Stream-K with internal sk_done!)
static int32_t* g_compat_sk_done = nullptr;
static int      g_compat_sk_done_cap = 0;

static inline int32_t* ensure_compat_sk_done(int need_nb, cudaStream_t st) {
    if (need_nb > g_compat_sk_done_cap) {
        if (g_compat_sk_done) cudaFree(g_compat_sk_done);
        g_compat_sk_done_cap = max(need_nb, 4096);
        cudaMalloc(&g_compat_sk_done, (size_t)g_compat_sk_done_cap * sizeof(int32_t));
        cudaMemsetAsync(g_compat_sk_done, 0, (size_t)g_compat_sk_done_cap * sizeof(int32_t), st);
    }
    return g_compat_sk_done;
}

KRT_EXPORT void launch_pclq_gemv_m1(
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
    (void)outer_sk;
    cudaStream_t st = (cudaStream_t)stream;
    int blk_n = 16384 / blk_k;
    int n_nblk = (N + blk_n - 1) / blk_n;
    int32_t* done_ptr = ensure_compat_sk_done(n_nblk, st);
    KrtMultiProjDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.n_proj = 1;
    desc.rt_buf[0] = rt_buf; desc.tile_off_16b[0] = tile_off_16b;
    desc.fast_w0[0] = fast_w0; desc.fast_l0[0] = fast_l0;
    desc.fast_w1[0] = fast_w1; desc.fast_l1[0] = fast_l1;
    desc.slow0[0] = make_canon_slow(fc0, fi0, cl0, ml0, sp0);
    desc.slow1[0] = make_canon_slow(fc1, fi1, cl1, ml1, sp1);
    desc.x_i8[0] = x_i8_pack; desc.x_sc[0] = x_blk_sc; desc.sv[0] = sv;
    desc.y_out[0] = (__nv_bfloat16*)y_out; desc.N[0] = N;
    desc.nb_cum[0] = 0; desc.nb_cum[1] = n_nblk;
    dispatch_streamk_multi_m1_impl(
        desc, info_mask_T, dither_T, prefix_popc_T, sk_buf, done_ptr,
        rt_mode, blk_k, b_raw, is_rle0, is_rle1, n_kblk, k0, max_tile_bytes,
        KRT_LUT_SMEM_TEX_DUAL, get_cur_num_sms(), 3, st);
}

KRT_EXPORT void launch_pclq_multi_m1(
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
    (void)outer_sk;
    cudaStream_t st = (cudaStream_t)stream;
    int blk_n = 16384 / blk_k;
    int tot_nb = 0;
    for (int p = 0; p < n_proj; ++p) tot_nb += (Ns[p] + blk_n - 1) / blk_n;
    int32_t* done_ptr = ensure_compat_sk_done(tot_nb, st);
    launch_krt_streamk_multi_m1(
        n_proj, rt_bufs, tile_offs, fw0s, fl0s, fw1s, fl1s,
        nullptr, nullptr, nullptr,
        fc0s, fi0s, cl0s, ml0s, sp0s, fc1s, fi1s, cl1s, ml1s, sp1s,
        x_i8s, x_scs, svs, y_outs, sk_buf, done_ptr, Ns,
        info_mask_T, dither_T, prefix_popc_T,
        rt_mode, blk_k, b_raw, is_rle0, is_rle1, n_kblk, k0, max_tile_bytes,
        KRT_LUT_SMEM_TEX_DUAL, get_cur_num_sms(), 3, stream);
}

KRT_EXPORT void launch_pclq_mma_m16(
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
        if (blk_k == 128) KRT_DISPATCH_M16(0, 128, 0, 0);
        else              KRT_DISPATCH_M16(0,  64, 0, 0);
    } else if (rt_mode == 1) {
        if (blk_k == 128) KRT_DISPATCH_M16(1, 128, 0, 0);
        else              KRT_DISPATCH_M16(1,  64, 0, 0);
    } else if (is_rle0 && is_rle1) {
        if (blk_k == 128) KRT_DISPATCH_M16(2, 128, 1, 1);
        else              KRT_DISPATCH_M16(2,  64, 1, 1);
    } else {
        if (blk_k == 128) KRT_DISPATCH_M16(2, 128, 1, 0);
        else              KRT_DISPATCH_M16(2,  64, 1, 0);
    }
}

// R3 Fused Medium-Batch (M = 17..64) Export — returns 0 if launched, 1 if SMEM exceeds opt-in (caller uses R4)
KRT_EXPORT int launch_krt_fused_mma_m64(
    const uint8_t* rt_buf, const uint32_t* tile_off_16b,
    const uint32_t* info_mask_T, const uint32_t* dither_T, const uint16_t* prefix_popc_T,
    const uint32_t* fast_w0, const uint8_t* fast_l0, const uint32_t* fast_w1, const uint8_t* fast_l1,
    const uint32_t* fc0, const uint16_t* fi0, const uint16_t* cl0, int ml0, const uint32_t* sp0,
    const uint32_t* fc1, const uint16_t* fi1, const uint16_t* cl1, int ml1, const uint32_t* sp1,
    const int32_t* x_i8_pack, const float* x_blk_sc, const float* sv,
    void* y_out,
    int rt_mode, int blk_k, int is_rle0, int is_rle1,
    int M, int N, int n_kblk, int k0, int max_tile_bytes, void* stream
) {
    int tile_stride_b = ((max_tile_bytes + 15) & ~15) + 16;
    size_t smem_b = calc_m64_smem(rt_mode, is_rle0, is_rle1, blk_k, tile_stride_b);
    if ((int)smem_b > get_cur_max_smem_optin()) return 1;

    cudaStream_t st = (cudaStream_t)stream;
    CanonSlowDev s0 = make_canon_slow(fc0, fi0, cl0, ml0, sp0);
    CanonSlowDev s1 = make_canon_slow(fc1, fi1, cl1, ml1, sp1);
    int blk_n = 16384 / blk_k;
    int n_nblk = (N + blk_n - 1) / blk_n;

    if (rt_mode == 0) {
        if (blk_k == 128) KRT_DISPATCH_M64(0, 128, 0, 0);
        else              KRT_DISPATCH_M64(0,  64, 0, 0);
    } else if (rt_mode == 1) {
        if (blk_k == 128) KRT_DISPATCH_M64(1, 128, 0, 0);
        else              KRT_DISPATCH_M64(1,  64, 0, 0);
    } else if (is_rle0 && is_rle1) {
        if (blk_k == 128) KRT_DISPATCH_M64(2, 128, 1, 1);
        else              KRT_DISPATCH_M64(2,  64, 1, 1);
    } else {
        if (blk_k == 128) KRT_DISPATCH_M64(2, 128, 1, 0);
        else              KRT_DISPATCH_M64(2,  64, 1, 0);
    }
    return 0;
}

KRT_EXPORT void launch_pclq_unpack_nk(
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
    size_t smem_b = calc_unpack_smem(rt_mode, blk_k, b_raw, is_rle0, is_rle1, tile_stride_b);

    if (rt_mode == 5) {
        if (blk_k == 128) KRT_DISPATCH_UNPACK_ZP4(128);
        else              KRT_DISPATCH_UNPACK_ZP4(64);
    } else if (rt_mode == 4) {
        if (blk_k == 128) KRT_DISPATCH_UNPACK_NP4(128, (const uint32_t*)nullptr);
        else              KRT_DISPATCH_UNPACK_NP4(64,  (const uint32_t*)nullptr);
    } else if (rt_mode == 3) {
        if (blk_k == 128) KRT_DISPATCH_UNPACK_BP3(128);
        else              KRT_DISPATCH_UNPACK_BP3(64);
    } else if (rt_mode == 0 && b_raw == 0) {
        if (blk_k == 128) KRT_DISPATCH_UNPACK(0, 128, 0, 0, 0);
        else              KRT_DISPATCH_UNPACK(0,  64, 0, 0, 0);
    } else if (rt_mode == 0 && b_raw == 1) {
        if (blk_k == 128) KRT_DISPATCH_UNPACK(0, 128, 1, 0, 0);
        else              KRT_DISPATCH_UNPACK(0,  64, 1, 0, 0);
    } else if (rt_mode == 0 && b_raw == 3) {
        if (blk_k == 128) KRT_DISPATCH_UNPACK(0, 128, 3, 0, 0);
        else              KRT_DISPATCH_UNPACK(0,  64, 3, 0, 0);
    } else if (rt_mode == 1) {
        if (blk_k == 128) KRT_DISPATCH_UNPACK(1, 128, 0, 0, 0);
        else              KRT_DISPATCH_UNPACK(1,  64, 0, 0, 0);
    } else if (rt_mode == 2 && is_rle0 && is_rle1) {
        if (blk_k == 128) KRT_DISPATCH_UNPACK(2, 128, 0, 1, 1);
        else              KRT_DISPATCH_UNPACK(2,  64, 0, 1, 1);
    } else {
        if (blk_k == 128) KRT_DISPATCH_UNPACK(2, 128, 0, 1, 0);
        else              KRT_DISPATCH_UNPACK(2,  64, 0, 1, 0);
    }
}

KRT_EXPORT void launch_pclq_igemm_tilescaled_bf16(
    const int32_t* A_i8_pack, const int32_t* B_i8_pack,
    const float* x_blk_sc, const float* tile_scales, const float* sv,
    void* C_bf16, int M, int N, int K, int blk_k, void* stream
) {
    if (M <= 1536) {
        dim3 grid((N + 63) / 64, (M + 127) / 128, 1);
        if (blk_k == 128) {
            k_krt_igemm_v4_128x64_k64<128><<<grid, 256, 0, (cudaStream_t)stream>>>(
                A_i8_pack, B_i8_pack, x_blk_sc, tile_scales, sv, (__nv_bfloat16*)C_bf16, M, N, K);
        } else {
            k_krt_igemm_v4_128x64_k64<64><<<grid, 256, 0, (cudaStream_t)stream>>>(
                A_i8_pack, B_i8_pack, x_blk_sc, tile_scales, sv, (__nv_bfloat16*)C_bf16, M, N, K);
        }
    } else {
        dim3 grid((N + 127) / 128, (M + 127) / 128, 1);
        if (blk_k == 128) {
            k_krt_igemm_v2_128x128<128><<<grid, 256, 0, (cudaStream_t)stream>>>(
                A_i8_pack, B_i8_pack, x_blk_sc, tile_scales, sv, (__nv_bfloat16*)C_bf16, M, N, K);
        } else {
            k_krt_igemm_v2_128x128<64><<<grid, 256, 0, (cudaStream_t)stream>>>(
                A_i8_pack, B_i8_pack, x_blk_sc, tile_scales, sv, (__nv_bfloat16*)C_bf16, M, N, K);
        }
    }
}

KRT_EXPORT void launch_krt_igemm_v5_fused_zp4(
    const int32_t* A_i8_pack, const uint8_t* rt_buf, const uint32_t* tile_off_16b,
    const float* x_blk_sc, const float* sv, void* C_bf16,
    int M, int N, int K, int blk_k, void* stream
) {
    dim3 grid((N + 63) / 64, (M + 127) / 128, 1);
    if (blk_k == 128) {
        k_krt_igemm_v5_fused_zp4_128x64_k64<128><<<grid, 256, 0, (cudaStream_t)stream>>>(
            A_i8_pack, rt_buf, tile_off_16b, x_blk_sc, sv, (__nv_bfloat16*)C_bf16, M, N, K);
    } else {
        k_krt_igemm_v5_fused_zp4_128x64_k64<64><<<grid, 256, 0, (cudaStream_t)stream>>>(
            A_i8_pack, rt_buf, tile_off_16b, x_blk_sc, sv, (__nv_bfloat16*)C_bf16, M, N, K);
    }
}

KRT_EXPORT void launch_krt_igemm_v5_fused_fitq2(
    const int32_t* A_i8_pack, const uint8_t* rt_buf, const uint32_t* tile_off_16b,
    const float* x_blk_sc, const float* sv, void* C_bf16,
    int M, int N, int K, int row_sc, void* stream
) {
    if (row_sc != 0) {
        KrtBp3MultiDesc bdesc;
        memset(&bdesc, 0, sizeof(bdesc));
        bdesc.n_proj          = 1;
        bdesc.rt_buf[0]       = rt_buf;
        bdesc.tile_off_16b[0] = tile_off_16b;
        bdesc.x_i8[0]         = A_i8_pack;
        bdesc.x_sc[0]         = x_blk_sc;
        bdesc.sv[0]           = sv;
        bdesc.y_out[0]        = (__nv_bfloat16*)C_bf16;
        bdesc.N[0]            = N;
        bdesc.nb_cum[0]       = 0;
        bdesc.nb_cum[1]       = (N + 127) / 128;
        dim3 grid(bdesc.nb_cum[1], (M + 127) / 128, 1);
        ensure_l1_carveout(k_krt_igemm_v5_fused_fitq2_rowsc_multi_128x128_k64, 0u, 100);
        k_krt_igemm_v5_fused_fitq2_rowsc_multi_128x128_k64<<<grid, 256, 0, (cudaStream_t)stream>>>(bdesc, M, K);
    } else {
        dim3 grid((N + 63) / 64, (M + 127) / 128, 1);
        k_krt_igemm_v5_fused_fitq2_128x64_k64<<<grid, 256, 0, (cudaStream_t)stream>>>(
            A_i8_pack, rt_buf, tile_off_16b, x_blk_sc, sv, (__nv_bfloat16*)C_bf16, M, N, K);
    }
}

// v5 Blackwell sm_120a Native MXFP4 (e2m1) Quantize & GEMM C API (~700 TOPS on RTX 5070 Ti!)
KRT_EXPORT void launch_krt_quant_bf16_to_mxfp4_e2m1(
    const void* X_bf16, uint32_t* X_fp4_pack, float* X_blk_sc,
    int M, int K, int blk_k, void* stream
) {
    if (M <= 0 || K <= 0) return;
    int n_kblk = K / blk_k;
    dim3 grid(M, n_kblk, 1);
    if (blk_k == 128) {
        k_krt_quant_bf16_to_mxfp4_e2m1<128><<<grid, 32, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)X_bf16, X_fp4_pack, X_blk_sc, M, K);
    } else {
        k_krt_quant_bf16_to_mxfp4_e2m1<64><<<grid, 32, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)X_bf16, X_fp4_pack, X_blk_sc, M, K);
    }
}

KRT_EXPORT int launch_krt_mxfp4_gemm_bf16(
    const uint32_t* A_fp4_pack, const uint32_t* B_fp4_pack,
    const float* x_blk_sc, const float* tile_scales, const float* sv,
    void* C_bf16, int M, int N, int K, int blk_k, void* stream
) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -1;
    int maj = 0, minr = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev);
    if (maj < 12) return -38; // Requires Blackwell sm_120a (mxf4 block_scale m16n8k64)
    dim3 grid((N + 63) / 64, (M + 127) / 128, 1);
    if (blk_k == 128) {
        k_krt_gemm_mxfp4_128x64_sm120a<128><<<grid, 256, 0, (cudaStream_t)stream>>>(
            A_fp4_pack, B_fp4_pack, x_blk_sc, tile_scales, sv, (__nv_bfloat16*)C_bf16, M, N, K);
    } else {
        k_krt_gemm_mxfp4_128x64_sm120a<64><<<grid, 256, 0, (cudaStream_t)stream>>>(
            A_fp4_pack, B_fp4_pack, x_blk_sc, tile_scales, sv, (__nv_bfloat16*)C_bf16, M, N, K);
    }
    return 0;
}

KRT_EXPORT void launch_pclq_int8_lmhead_softcap(
    const void* x_bf16, int8_t* tmp_xq, float* tmp_xsc,
    const int32_t* W_i8_pack, const float* W_sc,
    float* logits_f32, float out_mult, float softcap,
    int M, int V, int K, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    k_krt_quant_row_i8_grp64<<<M, 256, 0, st>>>((const __nv_bfloat16*)x_bf16, tmp_xq, tmp_xsc, nullptr, M, K);
    int bx = (V + 7) / 8;
    int K4 = K >> 2;
    if (M == 1) {
        k_krt_int8_lmhead_softcap<1><<<dim3(bx, 1, 1), 256, 0, st>>>(
            W_i8_pack, W_sc, (const int32_t*)tmp_xq, tmp_xsc, logits_f32, out_mult, softcap, M, V, K4);
    } else if (M <= 4) {
        k_krt_int8_lmhead_softcap<4><<<dim3(bx, 1, 1), 256, 0, st>>>(
            W_i8_pack, W_sc, (const int32_t*)tmp_xq, tmp_xsc, logits_f32, out_mult, softcap, M, V, K4);
    } else if (M <= 8) {
        k_krt_int8_lmhead_softcap<8><<<dim3(bx, 1, 1), 256, 0, st>>>(
            W_i8_pack, W_sc, (const int32_t*)tmp_xq, tmp_xsc, logits_f32, out_mult, softcap, M, V, K4);
    } else {
        k_krt_int8_lmhead_softcap<16><<<dim3(bx, (M + 15) / 16, 1), 256, 0, st>>>(
            W_i8_pack, W_sc, (const int32_t*)tmp_xq, tmp_xsc, logits_f32, out_mult, softcap, M, V, K4);
    }
}

KRT_EXPORT void launch_krt_q4_lmhead_softcap(
    const void* x_bf16, int8_t* tmp_xq, float* tmp_xsc, int32_t* tmp_x_gsum,
    const uint32_t* W_q4_pack, const void* W_grp_sc_f16,
    float* logits_f32, float out_mult, float softcap,
    int M, int V, int K, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    k_krt_quant_row_i8_grp64<<<M, 256, 0, st>>>((const __nv_bfloat16*)x_bf16, tmp_xq, tmp_xsc, tmp_x_gsum, M, K);
    int bx = (V + 7) / 8;
    if (M == 1) {
        size_t smem_x = ((size_t)(K >> 2) + (size_t)(K >> 6)) * sizeof(int32_t);
        ensure_smem(k_krt_q4_lmhead_softcap<1>, smem_x);
        k_krt_q4_lmhead_softcap<1><<<dim3(bx, 1, 1), 256, smem_x, st>>>(
            W_q4_pack, (const __half*)W_grp_sc_f16, (const int32_t*)tmp_xq, tmp_xsc, tmp_x_gsum,
            logits_f32, out_mult, softcap, M, V, K);
    } else if (M <= 4) {
        k_krt_q4_lmhead_softcap<4><<<dim3(bx, 1, 1), 256, 0, st>>>(
            W_q4_pack, (const __half*)W_grp_sc_f16, (const int32_t*)tmp_xq, tmp_xsc, tmp_x_gsum,
            logits_f32, out_mult, softcap, M, V, K);
    } else if (M <= 8) {
        k_krt_q4_lmhead_softcap<8><<<dim3(bx, 1, 1), 256, 0, st>>>(
            W_q4_pack, (const __half*)W_grp_sc_f16, (const int32_t*)tmp_xq, tmp_xsc, tmp_x_gsum,
            logits_f32, out_mult, softcap, M, V, K);
    } else {
        k_krt_q4_lmhead_softcap<16><<<dim3(bx, (M + 15) / 16, 1), 256, 0, st>>>(
            W_q4_pack, (const __half*)W_grp_sc_f16, (const int32_t*)tmp_xq, tmp_xsc, tmp_x_gsum,
            logits_f32, out_mult, softcap, M, V, K);
    }
}

KRT_EXPORT void launch_krt_argmax_f32(const float* logits, int32_t* out_tok, int M, int V, void* stream) {
    k_krt_argmax_f32<<<M, 256, 0, (cudaStream_t)stream>>>(logits, out_tok, M, V);
}

KRT_EXPORT void launch_pclq_outlier_fixup(
    const int32_t* ol_n, const int32_t* ol_k, const float* ol_dv,
    const int8_t* x_i8, const float* x_blk_sc, const float* sv,
    void* y_bf16, int n_ol, int M, int N, int K, int blk_k, void* stream
) {
    launch_krt_outlier_fixup_2d(
        ol_n, ol_k, ol_dv, x_i8, x_blk_sc, sv, (__nv_bfloat16*)y_bf16, n_ol, M, N, K, blk_k, (cudaStream_t)stream);
}

// Standalone Paged KV & GQA Attention C Exports (for Python unit tests & standalone usage)
KRT_EXPORT void launch_krt_qknorm_rope_paged_kv_write(
    void* Q_bf16, const void* K_bf16, const void* V_bf16,
    void* k_pool, void* v_pool, void* k_scales, void* v_scales,
    void* page_centroids, void* page_aabbs, int kv_dtype, int max_pages,
    const int32_t* block_table, const int32_t* pos_ids, const int32_t* pos_gpu, const int32_t* kv_slots,
    int M, int n_q_heads, int n_kv_heads, int head_dim,
    float rms_eps, float qk_scale_factor, float rope_theta, int apply_qk_norm, void* stream
) {
    KrtLayerKvDesc kv{k_pool, v_pool, (__half*)k_scales, (__half*)v_scales,
                      (__half*)page_centroids, (KrtPageAabb3D*)page_aabbs, kv_dtype, max_pages, nullptr};
    krt_dispatch_qknorm_rope_kv_write(
        (__nv_bfloat16*)Q_bf16, (const __nv_bfloat16*)K_bf16, (const __nv_bfloat16*)V_bf16,
        kv, block_table, pos_ids, pos_gpu, kv_slots,
        M, n_q_heads, n_kv_heads, head_dim, rms_eps, qk_scale_factor, rope_theta, apply_qk_norm,
        (cudaStream_t)stream);
}

KRT_EXPORT void launch_krt_gqa_paged_decode(
    const void* Q_bf16,
    void* k_pool, void* v_pool, void* k_scales, void* v_scales,
    void* page_centroids, void* page_aabbs, int kv_dtype, int max_pages,
    const int32_t* block_table, const int32_t* cur_len_gpu,
    const int32_t* active_pages, const int32_t* n_active_gpu,
    float* part_o, float* part_m, float* part_l, void* out_bf16,
    int n_q_heads, int n_kv_heads, int head_dim, int n_splits,
    int sliding_window, float attn_scale, int active_stride, void* stream
) {
    KrtLayerKvDesc kv{k_pool, v_pool, (__half*)k_scales, (__half*)v_scales,
                      (__half*)page_centroids, (KrtPageAabb3D*)page_aabbs, kv_dtype, max_pages, nullptr};
    krt_dispatch_gqa_paged_decode(
        (const __nv_bfloat16*)Q_bf16, kv, block_table, cur_len_gpu, active_pages, n_active_gpu,
        part_o, part_m, part_l, (__nv_bfloat16*)out_bf16,
        n_q_heads, n_kv_heads, head_dim, n_splits, sliding_window, attn_scale, active_stride,
        (cudaStream_t)stream);
}

KRT_EXPORT void launch_krt_gqa_paged_prefill_or_tree(
    const void* Q_bf16,
    void* k_pool, void* v_pool, void* k_scales, void* v_scales,
    int kv_dtype, int max_pages,
    const int32_t* block_table, const int32_t* pos_ids, const uint32_t* tree_mask,
    void* out_bf16, int M, int n_q_heads, int n_kv_heads, int head_dim,
    int prefix_len, int start_pos, int sliding_window, float attn_scale, void* stream
) {
    KrtLayerKvDesc kv{k_pool, v_pool, (__half*)k_scales, (__half*)v_scales, nullptr, nullptr, kv_dtype, max_pages, nullptr};
    krt_dispatch_gqa_paged_prefill_or_tree(
        (const __nv_bfloat16*)Q_bf16, kv, block_table, pos_ids, tree_mask, (__nv_bfloat16*)out_bf16,
        M, n_q_heads, n_kv_heads, head_dim, prefix_len, start_pos, sliding_window, attn_scale,
        (cudaStream_t)stream);
}

KRT_EXPORT void launch_krt_sparse_kv_prune_pages(
    const void* Q_bf16, const void* page_centroids, const void* page_aabbs,
    const int32_t* block_table, const int32_t* cur_len_gpu,
    float* page_scores, int32_t* active_pages, int32_t* n_active_out,
    int n_q_heads, int n_kv_heads, int head_dim,
    int sliding_window, int sink_pages, int recent_pages, int topk_pages, void* stream
) {
    k_krt_sparse_kv_prune_pages<<<n_kv_heads, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)Q_bf16, (const __half*)page_centroids, (const KrtPageAabb3D*)page_aabbs,
        block_table, cur_len_gpu, page_scores, active_pages, n_active_out,
        n_q_heads, n_kv_heads, head_dim, sliding_window, sink_pages, recent_pages, topk_pages);
}

KRT_EXPORT void launch_krt_postnorm_res_add(
    void* res_bf16, const void* proj_out_bf16, const void* post_w_bf16,
    float post_eps, float post_w_offset, int M, int K, void* stream
) {
    k_krt_postnorm_res_add<<<M, 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)res_bf16, (const __nv_bfloat16*)proj_out_bf16, (const __nv_bfloat16*)post_w_bf16,
        post_eps, post_w_offset, M, K);
}

KRT_EXPORT void launch_krt_rmsnorm_bf16(
    const void* x_in, const void* w, void* y_out,
    float eps, float w_offset, int M, int K, void* stream
) {
    k_krt_rmsnorm_bf16<<<M, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x_in, (const __nv_bfloat16*)w, (__nv_bfloat16*)y_out,
        eps, w_offset, M, K);
}

// ==============================================================================
// Kumiko Runtime (krt) v3 C API Exports — Noesis-Halo, Spatial Index & MoE
// ==============================================================================
KRT_EXPORT void launch_krt_gqa_paged_decode_v3(
    const void* Q_bf16,
    void* k_pool, void* v_pool, void* k_scales, void* v_scales,
    void* page_centroids, void* page_aabbs, const float* slot_log_mult,
    int kv_dtype, int max_pages,
    const int32_t* block_table, const int32_t* cur_len_gpu,
    const int32_t* active_pages, const int32_t* n_active_gpu, const int32_t* active_buf_idx_gpu,
    float* part_o, float* part_m, float* part_l, void* out_bf16,
    int n_q_heads, int n_kv_heads, int head_dim, int n_splits,
    int sliding_window, float attn_scale, int active_stride, void* stream
) {
    KrtLayerKvDesc kv{k_pool, v_pool, (__half*)k_scales, (__half*)v_scales,
                      (__half*)page_centroids, (KrtPageAabb3D*)page_aabbs, kv_dtype, max_pages, slot_log_mult};
    krt_dispatch_gqa_paged_decode(
        (const __nv_bfloat16*)Q_bf16, kv, block_table, cur_len_gpu, active_pages, n_active_gpu,
        part_o, part_m, part_l, (__nv_bfloat16*)out_bf16,
        n_q_heads, n_kv_heads, head_dim, n_splits, sliding_window, attn_scale, active_stride,
        (cudaStream_t)stream, active_buf_idx_gpu);
}

KRT_EXPORT void launch_krt_gqa_paged_prefill_v3(
    const void* Q_bf16,
    void* k_pool, void* v_pool, void* k_scales, void* v_scales, const float* slot_log_mult,
    int kv_dtype, int max_pages,
    const int32_t* block_table, const int32_t* pos_ids, const uint32_t* tree_mask,
    void* out_bf16, int M, int n_q_heads, int n_kv_heads, int head_dim,
    int prefix_len, int start_pos, int sliding_window, float attn_scale, void* stream
) {
    KrtLayerKvDesc kv{k_pool, v_pool, (__half*)k_scales, (__half*)v_scales, nullptr, nullptr, kv_dtype, max_pages, slot_log_mult};
    krt_dispatch_gqa_paged_prefill_or_tree(
        (const __nv_bfloat16*)Q_bf16, kv, block_table, pos_ids, tree_mask, (__nv_bfloat16*)out_bf16,
        M, n_q_heads, n_kv_heads, head_dim, prefix_len, start_pos, sliding_window, attn_scale,
        (cudaStream_t)stream);
}

KRT_EXPORT void launch_krt_gqa_halo_desk_prefill(
    const void* Q_bf16,
    void* k_pool, void* v_pool, void* k_scales, void* v_scales, const float* slot_log_mult,
    int kv_dtype, int max_pages,
    const int32_t* block_table, void* out_bf16,
    int M, int n_q_heads, int n_kv_heads, int head_dim,
    int desk_len, int window_base, int window_size, int ring_chunk_start, float attn_scale, void* stream
) {
    KrtLayerKvDesc kv{k_pool, v_pool, (__half*)k_scales, (__half*)v_scales, nullptr, nullptr, kv_dtype, max_pages, slot_log_mult};
    krt_dispatch_gqa_halo_desk_prefill(
        (const __nv_bfloat16*)Q_bf16, kv, block_table, (__nv_bfloat16*)out_bf16,
        M, n_q_heads, n_kv_heads, head_dim, desk_len, window_base, window_size, ring_chunk_start,
        attn_scale, (cudaStream_t)stream);
}

KRT_EXPORT void launch_krt_paged_kv_extract_f32(
    void* k_pool, void* v_pool, void* k_scales, void* v_scales,
    int kv_dtype, int max_pages,
    const int32_t* block_table, const int32_t* slot_indices,
    float* out_k_f32, float* out_v_f32, int n_ev, int n_kv_heads, int head_dim, void* stream
) {
    KrtLayerKvDesc kv{k_pool, v_pool, (__half*)k_scales, (__half*)v_scales, nullptr, nullptr, kv_dtype, max_pages, nullptr};
    krt_dispatch_paged_kv_extract_f32(kv, block_table, slot_indices, out_k_f32, out_v_f32, n_ev, n_kv_heads, head_dim, (cudaStream_t)stream);
}

KRT_EXPORT void launch_krt_paged_kv_inject_f32(
    const float* in_k_f32, const float* in_v_f32,
    void* k_pool, void* v_pool, void* k_scales, void* v_scales,
    int kv_dtype, int max_pages,
    const int32_t* block_table, const int32_t* slot_indices,
    int n_inj, int n_kv_heads, int head_dim, void* stream
) {
    KrtLayerKvDesc kv{k_pool, v_pool, (__half*)k_scales, (__half*)v_scales, nullptr, nullptr, kv_dtype, max_pages, nullptr};
    krt_dispatch_paged_kv_inject_f32(in_k_f32, in_v_f32, kv, block_table, slot_indices, n_inj, n_kv_heads, head_dim, (cudaStream_t)stream);
}

KRT_EXPORT void launch_krt_gqa_query_mean_f32(
    const void* Q_bf16, float* out_q_mean, int M, int n_q_heads, int n_kv_heads, int head_dim, void* stream
) {
    k_krt_gqa_query_mean_f32<<<dim3(M, n_kv_heads, 1), 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)Q_bf16, out_q_mean, M, n_q_heads, n_kv_heads, head_dim);
}

// Spatial Index Engine C Exports (CUDA 2-Stage IVF, Prefix/Interval, 2-Stage 128D KV Pruner, Native 3D VLA)
KRT_EXPORT void launch_krt_idx_project_4x3d_f16(
    const void* vecs_f16, void* out_sub_f32, int N, int D, void* stream
) {
    if (N <= 0) return;
    k_krt_idx_project_4x3d_f16<<<(N + 3) / 4, 128, 0, (cudaStream_t)stream>>>(
        (const __half*)vecs_f16, (KrtMultiSubspace3D*)out_sub_f32, N, D);
}

KRT_EXPORT void launch_krt_idx_ivf_query(
    const void* queries_f16, const void* filters,
    const void* centroids_f16, int32_t* probe_ids_scratch,
    const int32_t* list_offsets, const int32_t* list_item_ids,
    const void* list_vecs_f16, const void* list_meta,
    int32_t* out_ids, float* out_scores, int32_t* out_cnt,
    int Q, int C, int D, int nprobe, int top_k, void* stream
) {
    if (Q <= 0 || C <= 0) return;
    cudaStream_t st = (cudaStream_t)stream;
    size_t smem1 = ((size_t)((D + 7) & ~7) + (size_t)C) * sizeof(float);
    ensure_smem(k_krt_idx_ivf_select_clusters, smem1);
    k_krt_idx_ivf_select_clusters<<<Q, 256, smem1, st>>>(
        (const __half*)queries_f16, (const __half*)centroids_f16, probe_ids_scratch, Q, C, D, nprobe);

    size_t smem2 = ((size_t)((D + 7) & ~7) + 8u * 64u) * sizeof(float) + 8u * 64u * sizeof(int32_t);
    ensure_smem(k_krt_idx_ivf_filtered_rerank, smem2);
    k_krt_idx_ivf_filtered_rerank<<<Q, 256, smem2, st>>>(
        (const __half*)queries_f16, (const KrtSpatialFilter*)filters, probe_ids_scratch,
        list_offsets, list_item_ids, (const __half*)list_vecs_f16, (const KrtItemMeta*)list_meta,
        out_ids, out_scores, out_cnt, Q, D, nprobe, top_k);
}

KRT_EXPORT void launch_krt_idx_prefix_interval_match(
    const uint64_t* sorted_hashes, const int32_t* entry_lens,
    const int32_t* entry_blocks, const int32_t* entry_tenants,
    const uint64_t* q_hashes, const int32_t* q_min_lens,
    const int32_t* q_max_lens, const int32_t* q_tenants,
    int32_t* out_block_ids, int32_t* out_match_len, int N, int Q, void* stream
) {
    if (Q <= 0) return;
    k_krt_idx_prefix_interval_match<<<(Q + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        sorted_hashes, entry_lens, entry_blocks, entry_tenants,
        q_hashes, q_min_lens, q_max_lens, q_tenants, out_block_ids, out_match_len, N, Q);
}

KRT_EXPORT void launch_krt_build_macro_centroids(
    const void* page_centroids_f16, const int32_t* block_table,
    void* macro_centroids_f16, int n_pages, int n_kv_heads, int head_dim, void* stream
) {
    int n_mb = (n_pages + KRT_MACRO_PAGES - 1) / KRT_MACRO_PAGES;
    if (n_mb <= 0) return;
    k_krt_build_macro_centroids<<<dim3(n_mb, n_kv_heads, 1), 128, 0, (cudaStream_t)stream>>>(
        (const __half*)page_centroids_f16, block_table, (__half*)macro_centroids_f16,
        n_pages, n_kv_heads, head_dim);
}

KRT_EXPORT void launch_krt_sparse_kv_prune_2stage_128d(
    const void* Q_bf16, const void* macro_centroids_f16,
    const void* page_centroids_f16, const void* page_aabbs,
    const int32_t* block_table, const int32_t* cur_len_gpu,
    float* macro_scores, int32_t* sel_macros, float* cand_scores, int32_t* cand_lps,
    int32_t* active_pages_out, int32_t* n_active_out,
    int n_q_heads, int n_kv_heads, int head_dim,
    int sliding_window, int sink_pages, int recent_pages, int topk_pages, int top_macros, void* stream
) {
    k_krt_sparse_kv_prune_2stage_128d<<<n_kv_heads, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)Q_bf16, (const __half*)macro_centroids_f16,
        (const __half*)page_centroids_f16, (const KrtPageAabb3D*)page_aabbs,
        block_table, cur_len_gpu, macro_scores, sel_macros, cand_scores, cand_lps,
        active_pages_out, n_active_out,
        n_q_heads, n_kv_heads, head_dim, sliding_window, sink_pages, recent_pages, topk_pages, top_macros);
}

KRT_EXPORT void launch_krt_double_buf_swap(int32_t* active_buf_idx, void* stream) {
    k_krt_double_buf_swap<<<1, 1, 0, (cudaStream_t)stream>>>(active_buf_idx);
}

KRT_EXPORT void launch_krt_spatial_3d_radius_query(
    const float* points_xyz, const float* queries_xyz, const float* radii_sq,
    int32_t* out_ids, int32_t* out_cnt, int N, int Q, int max_hits, void* stream
) {
    if (Q <= 0) return;
    k_krt_spatial_3d_radius_query<<<Q, 256, 0, (cudaStream_t)stream>>>(
        points_xyz, queries_xyz, radii_sq, out_ids, out_cnt, N, Q, max_hits);
}

// Sparse MoE C Exports
KRT_EXPORT void launch_krt_moe_router_topk_f32(
    const float* logits, int32_t* topk_ids, float* topk_weights,
    int M, int E, int K, int mode, int renormalize, void* stream
) {
    if (M <= 0 || E <= 0) return;
    size_t smem = (size_t)E * sizeof(float);
    k_krt_moe_router_topk_f32<<<M, 256, smem, (cudaStream_t)stream>>>(
        logits, topk_ids, topk_weights, M, E, K, mode, renormalize);
}

KRT_EXPORT void launch_krt_moe_weighted_combine_bf16(
    const void* expert_outs_bf16, const float* topk_weights,
    const void* shared_out_bf16, void* y_out_bf16,
    int M, int K, int H, void* stream
) {
    if (M <= 0) return;
    k_krt_moe_weighted_combine_bf16<<<dim3(M, (H + 255) / 256, 1), 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)expert_outs_bf16, topk_weights,
        (const __nv_bfloat16*)shared_out_bf16, (__nv_bfloat16*)y_out_bf16, M, K, H);
}

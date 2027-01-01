// ==============================================================================
// krt_paged_kv_attn.cuh — Kumiko Runtime (krt) v2 Full O(T) Paged KV & Attention
// ==============================================================================
// Supports:
//   - Full O(T) Paged KV Cache (PAGE_SIZE = 16) in 4 dtypes:
//       KRT_KV_BF16     (0): exact BF16 reference
//       KRT_KV_FP8_E4M3 (1): FP8 E4M3FN + per-token-head FP16 scale (2x smaller)
//       KRT_KV_INT8     (2): INT8 symmetric + per-token-head FP16 scale (2x smaller)
//       KRT_KV_Q4       (3): Q4_0 group-32 (scale, min) (3.6x smaller -> 64K-128K on 16GB!)
//   - Fused QK-RMSNorm + qk_scale_factor + RoPE + Paged KV Write + Page Centroid/AABB
//   - 16:1 GQA-Grouped Split-KV Paged Flash Decode (zero dense mask, exact SWA/Full,
//     optional sparse active_page_list from k_krt_sparse_kv_prune_pages)
//   - Speculative Tree-Mask Paged Attention Verify (M = 2..16) + Accepted KV Commit
//   - Chunked Prefill Paged Causal / Sliding-Window Flash Attention (zero dense mask)
// ==============================================================================
#pragma once

#include <cuda_fp8.h>
#include "krt_arch_hal.cuh"
#include "krt_rt_kv_pruner.cuh"

enum KrtKvDtype : int {
    KRT_KV_BF16     = 0,
    KRT_KV_FP8_E4M3 = 1,
    KRT_KV_INT8     = 2,
    KRT_KV_Q4       = 3,
};

// Unified Paged KV descriptor for a single layer
struct KrtLayerKvDesc {
    void*          k_pool;        // [max_pages, n_kv_heads, 16, head_dim] (or head_dim/2 for Q4)
    void*          v_pool;        // [max_pages, n_kv_heads, 16, head_dim] (or head_dim/2 for Q4)
    __half*        k_scales;      // FP8/INT8: [max_pages, n_kv_heads, 16]; Q4: [max_pages, n_kv_heads, 16, head_dim/32, 2]
    __half*        v_scales;      // same layout as k_scales
    __half*        page_centroids;// optional [max_pages, n_kv_heads, head_dim] for sparse KV pruning
    KrtPageAabb3D* page_aabbs;    // optional [max_pages, n_kv_heads] 3D projected Key AABBs
    int            kv_dtype;      // KrtKvDtype
    int            max_pages;
    const float*   slot_log_mult; // v3 optional [max_pages * 16] FP32 +log(m_r) bias & -1e30 mask (nullptr = Option 1 O(T))
};

// ==============================================================================
// 1. Paged KV Element Quantize / Dequantize Helpers
// ==============================================================================
template<int KV_DTYPE>
__device__ __forceinline__ void krt_kv_write_vec_warp(
    const float* __restrict__ s_vec, // [head_dim] in SMEM
    void*        __restrict__ pool,
    __half*      __restrict__ scales,
    int phys_page, int kvh, int slot, int n_kv_heads, int head_dim, int lane
) {
    const size_t tok_idx = ((size_t)phys_page * (size_t)n_kv_heads + (size_t)kvh) * (size_t)KRT_PAGE_SIZE + (size_t)slot;
    if constexpr (KV_DTYPE == KRT_KV_BF16) {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pool) + tok_idx * (size_t)head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            dst[d] = __float2bfloat16_rn(s_vec[d]);
        }
    } else if constexpr (KV_DTYPE == KRT_KV_FP8_E4M3) {
        float am = 0.0f;
        for (int d = lane; d < head_dim; d += 32) am = fmaxf(am, fabsf(s_vec[d]));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
        float sc = fmaxf(am / 448.0f, 1e-7f);
        float inv = 1.0f / sc;
        if (lane == 0) scales[tok_idx] = __float2half_rn(sc);
        __nv_fp8_e4m3* dst = reinterpret_cast<__nv_fp8_e4m3*>(pool) + tok_idx * (size_t)head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            float v = fminf(fmaxf(s_vec[d] * inv, -448.0f), 448.0f);
            dst[d] = __nv_fp8_e4m3(v);
        }
    } else if constexpr (KV_DTYPE == KRT_KV_INT8) {
        float am = 0.0f;
        for (int d = lane; d < head_dim; d += 32) am = fmaxf(am, fabsf(s_vec[d]));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
        float sc = fmaxf(am / 127.0f, 1e-7f);
        float inv = 1.0f / sc;
        if (lane == 0) scales[tok_idx] = __float2half_rn(sc);
        int8_t* dst = reinterpret_cast<int8_t*>(pool) + tok_idx * (size_t)head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            dst[d] = (int8_t)max(-127, min(127, __float2int_rn(s_vec[d] * inv)));
        }
    } else {
        // KRT_KV_Q4: group-32 asymmetric 4-bit (2 elems/byte) + (scale, min) FP16 pair per group
        int n_grp = head_dim >> 5;
        uint8_t* dst = reinterpret_cast<uint8_t*>(pool) + tok_idx * (size_t)(head_dim >> 1);
        __half* sc_dst = scales + tok_idx * (size_t)(n_grp * 2);
        for (int g = 0; g < n_grp; ++g) {
            float v = s_vec[g * 32 + lane];
            float vmin = v, vmax = v;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                vmin = fminf(vmin, __shfl_xor_sync(0xFFFFFFFFu, vmin, o));
                vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, o));
            }
            float sc = fmaxf((vmax - vmin) / 15.0f, 1e-7f);
            float inv = 1.0f / sc;
            uint32_t q = (uint32_t)max(0, min(15, __float2int_rn((v - vmin) * inv)));
            uint32_t q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
            if ((lane & 1) == 0) {
                dst[g * 16 + (lane >> 1)] = (uint8_t)(q | (q_hi << 4));
            }
            if (lane == 0) {
                sc_dst[g * 2 + 0] = __float2half_rn(sc);
                sc_dst[g * 2 + 1] = __float2half_rn(vmin);
            }
        }
    }
}

template<int KV_DTYPE>
__device__ __forceinline__ float krt_kv_load_elem(
    const void*   __restrict__ pool,
    const __half* __restrict__ scales,
    int phys_page, int kvh, int slot, int d, int n_kv_heads, int head_dim
) {
    const size_t tok_idx = ((size_t)phys_page * (size_t)n_kv_heads + (size_t)kvh) * (size_t)KRT_PAGE_SIZE + (size_t)slot;
    if constexpr (KV_DTYPE == KRT_KV_BF16) {
        const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(pool) + tok_idx * (size_t)head_dim;
        return __bfloat162float(__ldg(&src[d]));
    } else if constexpr (KV_DTYPE == KRT_KV_FP8_E4M3) {
        const __nv_fp8_e4m3* src = reinterpret_cast<const __nv_fp8_e4m3*>(pool) + tok_idx * (size_t)head_dim;
        float sc = __half2float(__ldg(&scales[tok_idx]));
        return float(src[d]) * sc;
    } else if constexpr (KV_DTYPE == KRT_KV_INT8) {
        const int8_t* src = reinterpret_cast<const int8_t*>(pool) + tok_idx * (size_t)head_dim;
        float sc = __half2float(__ldg(&scales[tok_idx]));
        return (float)__ldg(&src[d]) * sc;
    } else {
        int n_grp = head_dim >> 5;
        int g = d >> 5;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(pool) + tok_idx * (size_t)(head_dim >> 1);
        const __half* sc_src = scales + tok_idx * (size_t)(n_grp * 2);
        float sc   = __half2float(__ldg(&sc_src[g * 2 + 0]));
        float vmin = __half2float(__ldg(&sc_src[g * 2 + 1]));
        uint8_t pk = __ldg(&src[d >> 1]);
        uint32_t q = (d & 1) ? ((uint32_t)pk >> 4) : ((uint32_t)pk & 0xFu);
        return fmaf((float)q, sc, vmin);
    }
}

// ==============================================================================
// 2. Fused QK-RMSNorm + qk_scale + RoPE + Paged KV Write + Page Centroid/AABB
// ==============================================================================
// Grid: dim3(M, n_q_heads + n_kv_heads, 1), Block: 32 threads (1 warp per head)
//   blockIdx.y < n_q_heads  -> normalizes Q[m, qh], scales by qk_scale, applies RoPE in-place
//   blockIdx.y >= n_q_heads -> normalizes K[m, kvh], applies RoPE, writes K & V to Paged KV!
template<int KV_DTYPE>
__global__ void k_krt_qknorm_rope_paged_kv_write(
    __nv_bfloat16*       __restrict__ Q,            // [M, n_q_heads, head_dim] (in-place)
    const __nv_bfloat16* __restrict__ K_in,         // [M, n_kv_heads, head_dim]
    const __nv_bfloat16* __restrict__ V_in,         // [M, n_kv_heads, head_dim]
    KrtLayerKvDesc                    kv,
    const int32_t*       __restrict__ block_table,  // [max_pages] logical -> physical page
    const int32_t*       __restrict__ pos_ids,      // [M] RoPE positions, OR nullptr to use pos_gpu[0]+m
    const int32_t*       __restrict__ pos_gpu,      // [1] base position when pos_ids == nullptr
    const int32_t*       __restrict__ kv_slots,     // optional [M] explicit KV logical slots (for branching trees)
    int M, int n_q_heads, int n_kv_heads, int head_dim,
    float rms_eps, float qk_scale_factor, float rope_theta, int apply_qk_norm,
    int ring_cap = 0
) {
    const int m = blockIdx.x;
    const int h_global = blockIdx.y;
    if (m >= M) return;
    const int lane = threadIdx.x;
    const int pos = (pos_ids != nullptr) ? pos_ids[m] : (pos_gpu[0] + m);
    // When both pos_ids and pos_gpu are supplied (speculative tree verify), RoPE uses exact tree
    // depth `pos_ids[m]` while KV writes to unique sequential draft slot `pos_gpu[0] + m` so
    // sibling branches never collide!
    const int base_kv_pos = (pos_ids != nullptr && pos_gpu != nullptr) ? (pos_gpu[0] + m) : pos;
    const int kv_pos = (kv_slots != nullptr) ? kv_slots[m] : ((ring_cap > 0) ? (base_kv_pos % ring_cap) : base_kv_pos);
    const int half_d = head_dim >> 1;

    __shared__ float s_vec[256];

    if (h_global < n_q_heads) {
        const int qh = h_global;
        __nv_bfloat16* q_ptr = Q + ((size_t)m * n_q_heads + qh) * head_dim;
        float sq = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            float v = __bfloat162float(q_ptr[d]);
            s_vec[d] = v;
            sq = fmaf(v, v, sq);
        }
        if (apply_qk_norm) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
            float sc = rsqrtf(sq / (float)head_dim + rms_eps) * qk_scale_factor;
            for (int d = lane; d < head_dim; d += 32) s_vec[d] *= sc;
        } else if (qk_scale_factor != 1.0f) {
            for (int d = lane; d < head_dim; d += 32) s_vec[d] *= qk_scale_factor;
        }
        __syncwarp();
        if (rope_theta > 0.0f) {
            const float neg_log_step = -logf(rope_theta) * (2.0f / (float)head_dim);
            for (int d = lane; d < half_d; d += 32) {
                float inv_f = __expf((float)d * neg_log_step);
                float ang = (float)pos * inv_f;
                float c, s;
                __sincosf(ang, &s, &c);
                float x0 = s_vec[d];
                float x1 = s_vec[d + half_d];
                q_ptr[d]          = __float2bfloat16_rn(fmaf(x0, c, -x1 * s));
                q_ptr[d + half_d] = __float2bfloat16_rn(fmaf(x1, c,  x0 * s));
            }
        } else {
            for (int d = lane; d < head_dim; d += 32) q_ptr[d] = __float2bfloat16_rn(s_vec[d]);
        }
    } else {
        const int kvh = h_global - n_q_heads;
        if (kvh >= n_kv_heads) return;
        const __nv_bfloat16* k_ptr = K_in + ((size_t)m * n_kv_heads + kvh) * head_dim;
        const __nv_bfloat16* v_ptr = V_in + ((size_t)m * n_kv_heads + kvh) * head_dim;

        // 1. K: optional QK-RMSNorm + RoPE -> s_vec -> Paged K Pool
        float sq = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            float v = __bfloat162float(__ldg(&k_ptr[d]));
            s_vec[d] = v;
            sq = fmaf(v, v, sq);
        }
        if (apply_qk_norm) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
            float sc = rsqrtf(sq / (float)head_dim + rms_eps);
            for (int d = lane; d < head_dim; d += 32) s_vec[d] *= sc;
        }
        __syncwarp();
        if (rope_theta > 0.0f) {
            const float neg_log_step = -logf(rope_theta) * (2.0f / (float)head_dim);
            for (int d = lane; d < half_d; d += 32) {
                float inv_f = __expf((float)d * neg_log_step);
                float ang = (float)pos * inv_f;
                float c, s;
                __sincosf(ang, &s, &c);
                float x0 = s_vec[d];
                float x1 = s_vec[d + half_d];
                s_vec[d]          = fmaf(x0, c, -x1 * s);
                s_vec[d + half_d] = fmaf(x1, c,  x0 * s);
            }
            __syncwarp();
        }

        const int lp = kv_pos / KRT_PAGE_SIZE;
        const int slot = kv_pos - lp * KRT_PAGE_SIZE;
        const int pp = __ldg(&block_table[lp]);
        krt_kv_write_vec_warp<KV_DTYPE>(s_vec, kv.k_pool, kv.k_scales, pp, kvh, slot, n_kv_heads, head_dim, lane);

        // Optional incremental page centroid & 3D AABB update when sparse metadata is enabled
        if (kv.page_centroids != nullptr && slot == KRT_PAGE_SIZE - 1) {
            // Recompute exact page centroid & 3D AABB across all 16 tokens in this closed page
            __half* cent = kv.page_centroids + ((size_t)pp * n_kv_heads + kvh) * head_dim;
            for (int d = lane; d < head_dim; d += 32) {
                float sum = 0.0f;
                for (int sl = 0; sl < KRT_PAGE_SIZE; ++sl) {
                    sum += krt_kv_load_elem<KV_DTYPE>(kv.k_pool, kv.k_scales, pp, kvh, sl, d, n_kv_heads, head_dim);
                }
                cent[d] = __float2half_rn(sum * (1.0f / (float)KRT_PAGE_SIZE));
            }
            if (kv.page_aabbs != nullptr && lane == 0) {
                KrtPageAabb3D box;
                box.min_v[0] = box.min_v[1] = box.min_v[2] =  1e30f;
                box.max_v[0] = box.max_v[1] = box.max_v[2] = -1e30f;
                float inv = rsqrtf((float)head_dim);
                for (int sl = 0; sl < KRT_PAGE_SIZE; ++sl) {
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f;
                    for (int d = 0; d < head_dim; ++d) {
                        float v = krt_kv_load_elem<KV_DTYPE>(kv.k_pool, kv.k_scales, pp, kvh, sl, d, n_kv_heads, head_dim);
                        p0 += ((d & 1) ? -v : v);
                        p1 += (((d >> 1) & 1) ? -v : v);
                        p2 += (((d >> 2) & 1) ? -v : v);
                    }
                    float p3[3] = {p0 * inv, p1 * inv, p2 * inv};
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        box.min_v[i] = fminf(box.min_v[i], p3[i]);
                        box.max_v[i] = fmaxf(box.max_v[i], p3[i]);
                    }
                }
                kv.page_aabbs[(size_t)pp * n_kv_heads + kvh] = box;
            }
        }
        __syncwarp();

        // 2. V -> s_vec -> Paged V Pool
        for (int d = lane; d < head_dim; d += 32) {
            s_vec[d] = __bfloat162float(__ldg(&v_ptr[d]));
        }
        __syncwarp();
        krt_kv_write_vec_warp<KV_DTYPE>(s_vec, kv.v_pool, kv.v_scales, pp, kvh, slot, n_kv_heads, head_dim, lane);
    }
}

// ==============================================================================
// 3. 16:1 GQA-Grouped Split-KV Paged Flash Decode (M = 1, Zero Dense Mask!)
// ==============================================================================
// Grid: dim3(n_kv_heads, n_splits, 1), Block: 128 threads (4 warps)
// Loads each K/V page ONCE into SMEM and reuses across all gqa_ratio Q-heads!
template<int KV_DTYPE, int HEAD_DIM>
__global__ void __launch_bounds__(128, 2)
k_krt_gqa_paged_flash_decode_split(
    const __nv_bfloat16* __restrict__ Q,            // [n_q_heads, HEAD_DIM]
    KrtLayerKvDesc                    kv,
    const int32_t*       __restrict__ block_table,  // [max_pages]
    const int32_t*       __restrict__ cur_len_gpu,  // [1] total valid tokens (inclusive of current token)
    const int32_t*       __restrict__ active_pages, // optional [n_kv_heads, active_stride] (nullptr = full O(T))
    const int32_t*       __restrict__ n_active_gpu, // optional [n_kv_heads]
    float*               __restrict__ part_o,       // [n_q_heads, n_splits, HEAD_DIM]
    float*               __restrict__ part_m,       // [n_q_heads, n_splits]
    float*               __restrict__ part_l,       // [n_q_heads, n_splits]
    int n_q_heads, int n_kv_heads, int n_splits,
    int sliding_window, float attn_scale, int active_stride,
    const int32_t*       __restrict__ active_buf_idx_gpu = nullptr, // v3 optional [1] double-buffer index (0 or 1)
    int ring_pages = 0,                                             // v3 optional SWA circular ring pages (0 = linear O(T))
    int cur_len_bias = 0                                            // v3 optional bias (+1 when cur_len_gpu points to pos_gpu)
) {
    static_assert(HEAD_DIM % 32 == 0 && HEAD_DIM <= 256, "HEAD_DIM must be multiple of 32 and <= 256");
    constexpr int D_PER_LANE = HEAD_DIM / 32; // 4 for HEAD_DIM=128
    constexpr int MAX_GQA_PER_WARP = 8;       // supports up to 32:1 GQA (4 warps x 8 = 32 Q-heads/KV-head!)

    const int kvh = blockIdx.x;
    const int sp  = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa_ratio = n_q_heads / n_kv_heads;
    const int cur_len = cur_len_gpu[0] + cur_len_bias;
    const int t_start = (sliding_window > 0 && cur_len > sliding_window) ? (cur_len - sliding_window) : 0;

    // Determine logical page list range owned by this split (supports v3 async double-buffered candidates!)
    const bool use_sparse = (active_pages != nullptr && n_active_gpu != nullptr);
    const int  buf_sel    = (use_sparse && active_buf_idx_gpu != nullptr) ? (__ldg(&active_buf_idx_gpu[0]) & 1) : 0;
    const int32_t* act_pages_cur = use_sparse ? (active_pages + (size_t)buf_sel * (size_t)n_kv_heads * (size_t)active_stride) : nullptr;
    const int32_t* n_act_cur     = use_sparse ? (n_active_gpu + (size_t)buf_sel * (size_t)n_kv_heads) : nullptr;
    const int first_lp = t_start / KRT_PAGE_SIZE;
    const int last_lp  = (cur_len - 1) / KRT_PAGE_SIZE;
    const int n_total_pages = use_sparse ? n_act_cur[kvh] : (last_lp - first_lp + 1);
    const int pages_per_sp = (n_total_pages + n_splits - 1) / n_splits;
    const int p_begin = sp * pages_per_sp;
    const int p_end   = min(p_begin + pages_per_sp, n_total_pages);

    // Load Q heads assigned to this warp into registers (0 SMEM bank conflicts!)
    float q_reg[MAX_GQA_PER_WARP][D_PER_LANE];
    float o_acc[MAX_GQA_PER_WARP][D_PER_LANE];
    float m_max[MAX_GQA_PER_WARP];
    float l_sum[MAX_GQA_PER_WARP];
    int   q_cnt = 0;

    for (int r = warp; r < gqa_ratio && q_cnt < MAX_GQA_PER_WARP; r += 4) {
        int qh = kvh * gqa_ratio + r;
        const __nv_bfloat16* qp = Q + (size_t)qh * HEAD_DIM;
        #pragma unroll
        for (int i = 0; i < D_PER_LANE; ++i) {
            q_reg[q_cnt][i] = __bfloat162float(__ldg(&qp[i * 32 + lane])) * attn_scale;
            o_acc[q_cnt][i] = 0.0f;
        }
        m_max[q_cnt] = -1e30f;
        l_sum[q_cnt] = 0.0f;
        ++q_cnt;
    }

    __shared__ __half s_k[KRT_PAGE_SIZE][HEAD_DIM];
    __shared__ __half s_v[KRT_PAGE_SIZE][HEAD_DIM];

    for (int pi = p_begin; pi < p_end; ++pi) {
        const int lp_logical = use_sparse ? __ldg(&act_pages_cur[(size_t)kvh * active_stride + pi]) : (first_lp + pi);
        const int lp = (ring_pages > 0 && !use_sparse) ? (lp_logical % ring_pages) : lp_logical;
        const int pp = __ldg(&block_table[lp]);
        const int page_t0 = lp_logical * KRT_PAGE_SIZE;

        // Vectorized collaborative load of 16xHEAD_DIM K & V into SMEM ONCE for all Q-heads!
        // 128 threads = 16 tokens x 8 threads/token -> each thread loads ELEMS_PER_T = HEAD_DIM/8 contiguous elements!
        {
            constexpr int ELEMS_PER_T = HEAD_DIM / 8; // 8 (HD=64), 16 (HD=128), 32 (HD=256)
            const int sl  = tid >> 3;  // 0..15
            const int sub = tid & 7;   // 0..7
            const int d0  = sub * ELEMS_PER_T;
            const int tok = page_t0 + sl;
            if (tok >= t_start && tok < cur_len) {
                const size_t tok_idx = ((size_t)pp * (size_t)n_kv_heads + (size_t)kvh) * (size_t)KRT_PAGE_SIZE + (size_t)sl;
                if constexpr (KV_DTYPE == KRT_KV_BF16) {
                    const uint4* ks = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(kv.k_pool) + tok_idx * HEAD_DIM + d0);
                    const uint4* vs = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(kv.v_pool) + tok_idx * HEAD_DIM + d0);
                    #pragma unroll
                    for (int c = 0; c < ELEMS_PER_T / 8; ++c) {
                        uint4 kv4 = __ldg(&ks[c]);
                        uint4 vv4 = __ldg(&vs[c]);
                        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kv4);
                        const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vv4);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            s_k[sl][d0 + c * 8 + j] = __float2half_rn(__bfloat162float(kb[j]));
                            s_v[sl][d0 + c * 8 + j] = __float2half_rn(__bfloat162float(vb[j]));
                        }
                    }
                } else if constexpr (KV_DTYPE == KRT_KV_FP8_E4M3) {
                    const float ksc = __half2float(__ldg(&kv.k_scales[tok_idx]));
                    const float vsc = __half2float(__ldg(&kv.v_scales[tok_idx]));
                    const uint2* ks = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(kv.k_pool) + tok_idx * HEAD_DIM + d0);
                    const uint2* vs = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(kv.v_pool) + tok_idx * HEAD_DIM + d0);
                    #pragma unroll
                    for (int c = 0; c < ELEMS_PER_T / 8; ++c) {
                        uint2 kv2 = __ldg(&ks[c]);
                        uint2 vv2 = __ldg(&vs[c]);
                        const __nv_fp8_e4m3* kb = reinterpret_cast<const __nv_fp8_e4m3*>(&kv2);
                        const __nv_fp8_e4m3* vb = reinterpret_cast<const __nv_fp8_e4m3*>(&vv2);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            s_k[sl][d0 + c * 8 + j] = __float2half_rn(float(kb[j]) * ksc);
                            s_v[sl][d0 + c * 8 + j] = __float2half_rn(float(vb[j]) * vsc);
                        }
                    }
                } else if constexpr (KV_DTYPE == KRT_KV_INT8) {
                    const float ksc = __half2float(__ldg(&kv.k_scales[tok_idx]));
                    const float vsc = __half2float(__ldg(&kv.v_scales[tok_idx]));
                    const uint2* ks = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(kv.k_pool) + tok_idx * HEAD_DIM + d0);
                    const uint2* vs = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(kv.v_pool) + tok_idx * HEAD_DIM + d0);
                    #pragma unroll
                    for (int c = 0; c < ELEMS_PER_T / 8; ++c) {
                        uint2 kv2 = __ldg(&ks[c]);
                        uint2 vv2 = __ldg(&vs[c]);
                        const int8_t* kb = reinterpret_cast<const int8_t*>(&kv2);
                        const int8_t* vb = reinterpret_cast<const int8_t*>(&vv2);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            s_k[sl][d0 + c * 8 + j] = __float2half_rn((float)kb[j] * ksc);
                            s_v[sl][d0 + c * 8 + j] = __float2half_rn((float)vb[j] * vsc);
                        }
                    }
                } else {
                    const int n_grp = HEAD_DIM >> 5;
                    const uint8_t* ks = reinterpret_cast<const uint8_t*>(kv.k_pool) + tok_idx * (HEAD_DIM >> 1) + (d0 >> 1);
                    const uint8_t* vs = reinterpret_cast<const uint8_t*>(kv.v_pool) + tok_idx * (HEAD_DIM >> 1) + (d0 >> 1);
                    const __half* ksc_p = kv.k_scales + tok_idx * (n_grp * 2);
                    const __half* vsc_p = kv.v_scales + tok_idx * (n_grp * 2);
                    #pragma unroll
                    for (int c = 0; c < ELEMS_PER_T; c += 8) {
                        int g = (d0 + c) >> 5;
                        float ksc = __half2float(__ldg(&ksc_p[g * 2 + 0]));
                        float kmn = __half2float(__ldg(&ksc_p[g * 2 + 1]));
                        float vsc = __half2float(__ldg(&vsc_p[g * 2 + 0]));
                        float vmn = __half2float(__ldg(&vsc_p[g * 2 + 1]));
                        uint32_t kpk = __ldg(reinterpret_cast<const uint32_t*>(ks + (c >> 1)));
                        uint32_t vpk = __ldg(reinterpret_cast<const uint32_t*>(vs + (c >> 1)));
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            uint32_t kb = (kpk >> (j * 8)) & 0xFFu;
                            uint32_t vb = (vpk >> (j * 8)) & 0xFFu;
                            s_k[sl][d0 + c + j * 2 + 0] = __float2half_rn(fmaf((float)(kb & 0xFu), ksc, kmn));
                            s_k[sl][d0 + c + j * 2 + 1] = __float2half_rn(fmaf((float)(kb >> 4),   ksc, kmn));
                            s_v[sl][d0 + c + j * 2 + 0] = __float2half_rn(fmaf((float)(vb & 0xFu), vsc, vmn));
                            s_v[sl][d0 + c + j * 2 + 1] = __float2half_rn(fmaf((float)(vb >> 4),   vsc, vmn));
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int j = 0; j < ELEMS_PER_T; ++j) {
                    s_k[sl][d0 + j] = __float2half_rn(0.0f);
                    s_v[sl][d0 + j] = __float2half_rn(0.0f);
                }
            }
        }
        __syncthreads();

        // Compute exact online FlashAttention over valid tokens in this page
        for (int sl = 0; sl < KRT_PAGE_SIZE; ++sl) {
            int tok = page_t0 + sl;
            if (tok < t_start || tok >= cur_len) continue;
            float log_m = (kv.slot_log_mult != nullptr) ? __ldg(&kv.slot_log_mult[tok]) : 0.0f;
            if (log_m < -1e29f) continue;
            float k_val[D_PER_LANE];
            float v_val[D_PER_LANE];
            #pragma unroll
            for (int i = 0; i < D_PER_LANE; ++i) {
                k_val[i] = __half2float(s_k[sl][i * 32 + lane]);
                v_val[i] = __half2float(s_v[sl][i * 32 + lane]);
            }
            for (int qi = 0; qi < q_cnt; ++qi) {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < D_PER_LANE; ++i) dot = fmaf(q_reg[qi][i], k_val[i], dot);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);
                dot += log_m;

                float m_new = fmaxf(m_max[qi], dot);
                float alpha = __expf(m_max[qi] - m_new);
                float beta  = __expf(dot - m_new);
                l_sum[qi] = fmaf(l_sum[qi], alpha, beta);
                #pragma unroll
                for (int i = 0; i < D_PER_LANE; ++i) {
                    o_acc[qi][i] = fmaf(o_acc[qi][i], alpha, beta * v_val[i]);
                }
                m_max[qi] = m_new;
            }
        }
        __syncthreads();
    }

    // Write per-split online softmax partials
    for (int qi = 0; qi < q_cnt; ++qi) {
        int qh = kvh * gqa_ratio + (warp + qi * 4);
        size_t o_base = ((size_t)qh * n_splits + sp) * HEAD_DIM;
        float inv_l = (l_sum[qi] > 0.0f) ? (1.0f / l_sum[qi]) : 0.0f;
        #pragma unroll
        for (int i = 0; i < D_PER_LANE; ++i) {
            part_o[o_base + i * 32 + lane] = o_acc[qi][i] * inv_l;
        }
        if (lane == 0) {
            part_m[(size_t)qh * n_splits + sp] = m_max[qi];
            part_l[(size_t)qh * n_splits + sp] = l_sum[qi];
        }
    }
}

// Fast Split-KV Log-Sum-Exp Combine (1 CTA per Q-head, 128 threads, < 1.5 us)
__global__ void k_krt_gqa_split_combine(
    const float*   __restrict__ part_o, // [n_q_heads, n_splits, head_dim]
    const float*   __restrict__ part_m, // [n_q_heads, n_splits]
    const float*   __restrict__ part_l, // [n_q_heads, n_splits]
    __nv_bfloat16* __restrict__ out,    // [n_q_heads, head_dim]
    int n_q_heads, int n_splits, int head_dim
) {
    const int qh = blockIdx.x;
    if (qh >= n_q_heads) return;
    const int d = threadIdx.x;
    if (d >= head_dim) return;

    float g_m = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l = __ldg(&part_l[(size_t)qh * n_splits + sp]);
        if (l > 0.0f) g_m = fmaxf(g_m, __ldg(&part_m[(size_t)qh * n_splits + sp]));
    }
    float g_l = 0.0f;
    float acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l = __ldg(&part_l[(size_t)qh * n_splits + sp]);
        if (l <= 0.0f) continue;
        float m = __ldg(&part_m[(size_t)qh * n_splits + sp]);
        float w = l * __expf(m - g_m);
        g_l += w;
        acc = fmaf(w, __ldg(&part_o[((size_t)qh * n_splits + sp) * head_dim + d]), acc);
    }
    float res = (g_l > 0.0f) ? (acc / g_l) : 0.0f;
    out[(size_t)qh * head_dim + d] = __float2bfloat16_rn(res);
}

// ==============================================================================
// 3B. CUDA-Graph-Safe Split-KV Speculative Tree Attention (M = 2..8, prefix_len_gpu)
// ==============================================================================
// Grid: dim3(n_kv_heads, n_splits, M), Block: 128 threads (4 warps x GQA Q-heads)
// Reuses vectorized SMEM page load of flash_decode_split across all 16 Q-heads per KV-head,
// reads `prefix_len_gpu[0]` dynamically (0 CUDA Graph recaptures!), and adds masked draft
// tokens [prefix_len .. prefix_len + M) in split 0.
template<int KV_DTYPE, int HEAD_DIM>
__global__ void __launch_bounds__(128, 2)
k_krt_gqa_paged_tree_split(
    const __nv_bfloat16* __restrict__ Q,              // [M, n_q_heads, HEAD_DIM]
    KrtLayerKvDesc                    kv,
    const int32_t*       __restrict__ block_table,    // [max_pages]
    const int32_t*       __restrict__ pos_ids,        // [M] token positions (or nullptr -> prefix_len + m)
    const int32_t*       __restrict__ prefix_len_gpu, // [1] prefix KV length on GPU (CUDA-Graph safe!)
    const uint32_t*      __restrict__ tree_mask,      // [M] causal/tree bitmask over draft tokens 0..M-1
    float*               __restrict__ part_o,         // [M, n_q_heads, n_splits, HEAD_DIM]
    float*               __restrict__ part_m,         // [M, n_q_heads, n_splits]
    float*               __restrict__ part_l,         // [M, n_q_heads, n_splits]
    int M, int n_q_heads, int n_kv_heads, int n_splits,
    int sliding_window, float attn_scale, int ring_pages = 0
) {
    constexpr int D_PER_LANE = HEAD_DIM / 32;
    constexpr int MAX_GQA_PER_WARP = 8;

    const int kvh = blockIdx.x;
    const int sp  = blockIdx.y;
    const int m   = blockIdx.z;
    if (kvh >= n_kv_heads || sp >= n_splits || m >= M) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa_ratio = n_q_heads / n_kv_heads;
    const int prefix_len = prefix_len_gpu[0];
    const int my_pos = (pos_ids != nullptr) ? __ldg(&pos_ids[m]) : (prefix_len + m);
    const int t_start = (sliding_window > 0 && (my_pos + 1) > sliding_window) ? (my_pos + 1 - sliding_window) : 0;

    // Prefix pages span [t_start .. prefix_len)
    const int first_lp = t_start / KRT_PAGE_SIZE;
    const int last_lp  = (prefix_len > t_start) ? ((prefix_len - 1) / KRT_PAGE_SIZE) : (first_lp - 1);
    const int n_total_pages = max(0, last_lp - first_lp + 1);
    const int pages_per_sp = (n_total_pages + n_splits - 1) / n_splits;
    const int p_begin = sp * pages_per_sp;
    const int p_end   = min(p_begin + pages_per_sp, n_total_pages);

    float q_reg[MAX_GQA_PER_WARP][D_PER_LANE];
    float o_acc[MAX_GQA_PER_WARP][D_PER_LANE];
    float m_max[MAX_GQA_PER_WARP];
    float l_sum[MAX_GQA_PER_WARP];
    int   q_cnt = 0;

    for (int r = warp; r < gqa_ratio && q_cnt < MAX_GQA_PER_WARP; r += 4) {
        int qh = kvh * gqa_ratio + r;
        const __nv_bfloat16* qp = Q + ((size_t)m * n_q_heads + qh) * HEAD_DIM;
        #pragma unroll
        for (int i = 0; i < D_PER_LANE; ++i) {
            q_reg[q_cnt][i] = __bfloat162float(__ldg(&qp[i * 32 + lane])) * attn_scale;
            o_acc[q_cnt][i] = 0.0f;
        }
        m_max[q_cnt] = -1e30f;
        l_sum[q_cnt] = 0.0f;
        ++q_cnt;
    }

    __shared__ __half s_k[KRT_PAGE_SIZE][HEAD_DIM];
    __shared__ __half s_v[KRT_PAGE_SIZE][HEAD_DIM];

    for (int pi = p_begin; pi < p_end; ++pi) {
        const int lp_logical = first_lp + pi;
        const int lp = (ring_pages > 0) ? (lp_logical % ring_pages) : lp_logical;
        const int pp = __ldg(&block_table[lp]);
        const int page_t0 = lp_logical * KRT_PAGE_SIZE;
        {
            constexpr int ELEMS_PER_T = HEAD_DIM / 8;
            const int sl  = tid >> 3;
            const int sub = tid & 7;
            const int d0  = sub * ELEMS_PER_T;
            const int tok = page_t0 + sl;
            if (tok >= t_start && tok < prefix_len) {
                const size_t tok_idx = ((size_t)pp * (size_t)n_kv_heads + (size_t)kvh) * (size_t)KRT_PAGE_SIZE + (size_t)sl;
                if constexpr (KV_DTYPE == KRT_KV_BF16) {
                    const uint4* ks = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(kv.k_pool) + tok_idx * HEAD_DIM + d0);
                    const uint4* vs = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(kv.v_pool) + tok_idx * HEAD_DIM + d0);
                    #pragma unroll
                    for (int c = 0; c < ELEMS_PER_T / 8; ++c) {
                        uint4 kv4 = __ldg(&ks[c]); uint4 vv4 = __ldg(&vs[c]);
                        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kv4);
                        const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vv4);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            s_k[sl][d0 + c * 8 + j] = __float2half_rn(__bfloat162float(kb[j]));
                            s_v[sl][d0 + c * 8 + j] = __float2half_rn(__bfloat162float(vb[j]));
                        }
                    }
                } else if constexpr (KV_DTYPE == KRT_KV_FP8_E4M3) {
                    const float ksc = __half2float(__ldg(&kv.k_scales[tok_idx]));
                    const float vsc = __half2float(__ldg(&kv.v_scales[tok_idx]));
                    const uint2* ks = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(kv.k_pool) + tok_idx * HEAD_DIM + d0);
                    const uint2* vs = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(kv.v_pool) + tok_idx * HEAD_DIM + d0);
                    #pragma unroll
                    for (int c = 0; c < ELEMS_PER_T / 8; ++c) {
                        uint2 kv2 = __ldg(&ks[c]); uint2 vv2 = __ldg(&vs[c]);
                        const __nv_fp8_e4m3* kb = reinterpret_cast<const __nv_fp8_e4m3*>(&kv2);
                        const __nv_fp8_e4m3* vb = reinterpret_cast<const __nv_fp8_e4m3*>(&vv2);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            s_k[sl][d0 + c * 8 + j] = __float2half_rn(float(kb[j]) * ksc);
                            s_v[sl][d0 + c * 8 + j] = __float2half_rn(float(vb[j]) * vsc);
                        }
                    }
                } else if constexpr (KV_DTYPE == KRT_KV_INT8) {
                    const float ksc = __half2float(__ldg(&kv.k_scales[tok_idx]));
                    const float vsc = __half2float(__ldg(&kv.v_scales[tok_idx]));
                    const uint2* ks = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(kv.k_pool) + tok_idx * HEAD_DIM + d0);
                    const uint2* vs = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(kv.v_pool) + tok_idx * HEAD_DIM + d0);
                    #pragma unroll
                    for (int c = 0; c < ELEMS_PER_T / 8; ++c) {
                        uint2 kv2 = __ldg(&ks[c]); uint2 vv2 = __ldg(&vs[c]);
                        const int8_t* kb = reinterpret_cast<const int8_t*>(&kv2);
                        const int8_t* vb = reinterpret_cast<const int8_t*>(&vv2);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            s_k[sl][d0 + c * 8 + j] = __float2half_rn((float)kb[j] * ksc);
                            s_v[sl][d0 + c * 8 + j] = __float2half_rn((float)vb[j] * vsc);
                        }
                    }
                } else {
                    const int n_grp = HEAD_DIM >> 5;
                    const uint8_t* ks = reinterpret_cast<const uint8_t*>(kv.k_pool) + tok_idx * (HEAD_DIM >> 1) + (d0 >> 1);
                    const uint8_t* vs = reinterpret_cast<const uint8_t*>(kv.v_pool) + tok_idx * (HEAD_DIM >> 1) + (d0 >> 1);
                    const __half* ksc_p = kv.k_scales + tok_idx * (n_grp * 2);
                    const __half* vsc_p = kv.v_scales + tok_idx * (n_grp * 2);
                    #pragma unroll
                    for (int c = 0; c < ELEMS_PER_T; c += 8) {
                        int g = (d0 + c) >> 5;
                        float ksc = __half2float(__ldg(&ksc_p[g * 2 + 0]));
                        float kmn = __half2float(__ldg(&ksc_p[g * 2 + 1]));
                        float vsc = __half2float(__ldg(&vsc_p[g * 2 + 0]));
                        float vmn = __half2float(__ldg(&vsc_p[g * 2 + 1]));
                        uint32_t kpk = __ldg(reinterpret_cast<const uint32_t*>(ks + (c >> 1)));
                        uint32_t vpk = __ldg(reinterpret_cast<const uint32_t*>(vs + (c >> 1)));
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            uint32_t kb = (kpk >> (j * 8)) & 0xFFu;
                            uint32_t vb = (vpk >> (j * 8)) & 0xFFu;
                            s_k[sl][d0 + c + j * 2 + 0] = __float2half_rn(fmaf((float)(kb & 0xFu), ksc, kmn));
                            s_k[sl][d0 + c + j * 2 + 1] = __float2half_rn(fmaf((float)(kb >> 4),   ksc, kmn));
                            s_v[sl][d0 + c + j * 2 + 0] = __float2half_rn(fmaf((float)(vb & 0xFu), vsc, vmn));
                            s_v[sl][d0 + c + j * 2 + 1] = __float2half_rn(fmaf((float)(vb >> 4),   vsc, vmn));
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int j = 0; j < ELEMS_PER_T; ++j) {
                    s_k[sl][d0 + j] = __float2half_rn(0.0f);
                    s_v[sl][d0 + j] = __float2half_rn(0.0f);
                }
            }
        }
        __syncthreads();

        for (int sl = 0; sl < KRT_PAGE_SIZE; ++sl) {
            int tok = page_t0 + sl;
            if (tok < t_start || tok >= prefix_len) continue;
            float log_m = (kv.slot_log_mult != nullptr) ? __ldg(&kv.slot_log_mult[tok]) : 0.0f;
            if (log_m < -1e29f) continue;
            float k_val[D_PER_LANE];
            float v_val[D_PER_LANE];
            #pragma unroll
            for (int i = 0; i < D_PER_LANE; ++i) {
                k_val[i] = __half2float(s_k[sl][i * 32 + lane]);
                v_val[i] = __half2float(s_v[sl][i * 32 + lane]);
            }
            for (int qi = 0; qi < q_cnt; ++qi) {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < D_PER_LANE; ++i) dot = fmaf(q_reg[qi][i], k_val[i], dot);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);
                dot += log_m;
                float m_new = fmaxf(m_max[qi], dot);
                float alpha = __expf(m_max[qi] - m_new);
                float beta  = __expf(dot - m_new);
                l_sum[qi] = fmaf(l_sum[qi], alpha, beta);
                #pragma unroll
                for (int i = 0; i < D_PER_LANE; ++i) o_acc[qi][i] = fmaf(o_acc[qi][i], alpha, beta * v_val[i]);
                m_max[qi] = m_new;
            }
        }
        __syncthreads();
    }

    // Split 0 also attends the active draft tokens [prefix_len .. prefix_len + M) according to tree_mask[m]
    if (sp == 0) {
        uint32_t mask = (tree_mask != nullptr) ? __ldg(&tree_mask[m]) : ((1u << (m + 1)) - 1u);
        for (int j = 0; j < M; ++j) {
            if (!((mask >> j) & 1u)) continue;
            int j_pos = (pos_ids != nullptr) ? __ldg(&pos_ids[j]) : (prefix_len + j);
            if (j_pos < t_start) continue;
            int tok = prefix_len + j;
            int lp = tok / KRT_PAGE_SIZE;
            int sl = tok - lp * KRT_PAGE_SIZE;
            if (ring_pages > 0) lp %= ring_pages;
            int pp = __ldg(&block_table[lp]);
            float k_val[D_PER_LANE];
            float v_val[D_PER_LANE];
            #pragma unroll
            for (int i = 0; i < D_PER_LANE; ++i) {
                int d = i * 32 + lane;
                // Match k_krt_gqa_paged_flash_decode_split's __half SMEM dequantization so
                // speculative verification matches M=1 decode without FP16-vs-FP32 KV drift.
                k_val[i] = __half2float(__float2half_rn(krt_kv_load_elem<KV_DTYPE>(kv.k_pool, kv.k_scales, pp, kvh, sl, d, n_kv_heads, HEAD_DIM)));
                v_val[i] = __half2float(__float2half_rn(krt_kv_load_elem<KV_DTYPE>(kv.v_pool, kv.v_scales, pp, kvh, sl, d, n_kv_heads, HEAD_DIM)));
            }
            for (int qi = 0; qi < q_cnt; ++qi) {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < D_PER_LANE; ++i) dot = fmaf(q_reg[qi][i], k_val[i], dot);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);
                float m_new = fmaxf(m_max[qi], dot);
                float alpha = __expf(m_max[qi] - m_new);
                float beta  = __expf(dot - m_new);
                l_sum[qi] = fmaf(l_sum[qi], alpha, beta);
                #pragma unroll
                for (int i = 0; i < D_PER_LANE; ++i) o_acc[qi][i] = fmaf(o_acc[qi][i], alpha, beta * v_val[i]);
                m_max[qi] = m_new;
            }
        }
    }

    for (int qi = 0; qi < q_cnt; ++qi) {
        int qh = kvh * gqa_ratio + (warp + qi * 4);
        size_t mq = (size_t)m * (size_t)n_q_heads + (size_t)qh;
        size_t o_base = (mq * n_splits + sp) * HEAD_DIM;
        float inv_l = (l_sum[qi] > 0.0f) ? (1.0f / l_sum[qi]) : 0.0f;
        #pragma unroll
        for (int i = 0; i < D_PER_LANE; ++i) part_o[o_base + i * 32 + lane] = o_acc[qi][i] * inv_l;
        if (lane == 0) {
            part_m[mq * n_splits + sp] = m_max[qi];
            part_l[mq * n_splits + sp] = l_sum[qi];
        }
    }
}

__global__ void k_krt_gqa_tree_split_combine(
    const float*   __restrict__ part_o, // [M, n_q_heads, n_splits, head_dim]
    const float*   __restrict__ part_m, // [M, n_q_heads, n_splits]
    const float*   __restrict__ part_l, // [M, n_q_heads, n_splits]
    __nv_bfloat16* __restrict__ out,    // [M, n_q_heads, head_dim]
    int M, int n_q_heads, int n_splits, int head_dim
) {
    const int qh = blockIdx.x;
    const int m  = blockIdx.y;
    if (qh >= n_q_heads || m >= M) return;
    const int d = threadIdx.x;
    if (d >= head_dim) return;

    const size_t mq = (size_t)m * (size_t)n_q_heads + (size_t)qh;
    float g_m = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l = __ldg(&part_l[mq * n_splits + sp]);
        if (l > 0.0f) g_m = fmaxf(g_m, __ldg(&part_m[mq * n_splits + sp]));
    }
    float g_l = 0.0f;
    float acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l = __ldg(&part_l[mq * n_splits + sp]);
        if (l <= 0.0f) continue;
        float mv = __ldg(&part_m[mq * n_splits + sp]);
        float w = l * __expf(mv - g_m);
        g_l += w;
        acc = fmaf(w, __ldg(&part_o[(mq * n_splits + sp) * head_dim + d]), acc);
    }
    out[mq * head_dim + d] = __float2bfloat16_rn((g_l > 0.0f) ? (acc / g_l) : 0.0f);
}

// ==============================================================================
// 4. Speculative Tree-Mask Paged Attention Verify (M = 2..16) & Prefill Paged Attn
// ==============================================================================
// Grid: dim3(n_q_heads, M, 1), Block: 32 threads (1 warp per (qh, m))
// Supports BOTH:
//   - Speculative Tree Verification (`tree_mask != nullptr`, attending to prefix [0..prefix_len)
//     plus draft tokens j where (tree_mask[m] >> j) & 1)
//   - Chunked Prefill (`tree_mask == nullptr`, causal attending to [t_start .. start_pos + m])
template<int KV_DTYPE, int HEAD_DIM>
__global__ void __launch_bounds__(32, 4)
k_krt_gqa_paged_prefill_or_tree(
    const __nv_bfloat16* __restrict__ Q,            // [M, n_q_heads, HEAD_DIM]
    KrtLayerKvDesc                    kv,
    const int32_t*       __restrict__ block_table,  // [max_pages]
    const int32_t*       __restrict__ pos_ids,      // [M] token positions (or nullptr -> start_pos + m)
    const uint32_t*      __restrict__ tree_mask,    // [M] bitmask over draft tokens 0..M-1 (nullptr = causal prefill)
    __nv_bfloat16*       __restrict__ out,          // [M, n_q_heads, HEAD_DIM]
    int M, int n_q_heads, int n_kv_heads,
    int prefix_len, int start_pos, int sliding_window, float attn_scale,
    int ring_pages = 0
) {
    constexpr int D_PER_LANE = HEAD_DIM / 32;
    const int qh = blockIdx.x;
    const int m  = blockIdx.y;
    if (qh >= n_q_heads || m >= M) return;
    const int lane = threadIdx.x;
    const int gqa_ratio = n_q_heads / n_kv_heads;
    const int kvh = qh / gqa_ratio;

    const int my_pos = (pos_ids != nullptr) ? pos_ids[m] : (start_pos + m);
    const int t_start = (sliding_window > 0 && (my_pos + 1) > sliding_window) ? (my_pos + 1 - sliding_window) : 0;

    float q_reg[D_PER_LANE];
    float o_acc[D_PER_LANE];
    const __nv_bfloat16* qp = Q + ((size_t)m * n_q_heads + qh) * HEAD_DIM;
    #pragma unroll
    for (int i = 0; i < D_PER_LANE; ++i) {
        q_reg[i] = __bfloat162float(__ldg(&qp[i * 32 + lane])) * attn_scale;
        o_acc[i] = 0.0f;
    }
    float m_max = -1e30f;
    float l_sum = 0.0f;

    auto attend_token = [&] __device__ (int tok_pos) {
        float log_m = (kv.slot_log_mult != nullptr) ? __ldg(&kv.slot_log_mult[tok_pos]) : 0.0f;
        if (log_m < -1e29f) return;
        int lp = tok_pos / KRT_PAGE_SIZE;
        int sl = tok_pos - lp * KRT_PAGE_SIZE;
        if (ring_pages > 0) lp %= ring_pages;
        int pp = __ldg(&block_table[lp]);
        float dot = 0.0f;
        float v_val[D_PER_LANE];
        #pragma unroll
        for (int i = 0; i < D_PER_LANE; ++i) {
            int d = i * 32 + lane;
            float kv_k = krt_kv_load_elem<KV_DTYPE>(kv.k_pool, kv.k_scales, pp, kvh, sl, d, n_kv_heads, HEAD_DIM);
            v_val[i]   = krt_kv_load_elem<KV_DTYPE>(kv.v_pool, kv.v_scales, pp, kvh, sl, d, n_kv_heads, HEAD_DIM);
            dot = fmaf(q_reg[i], kv_k, dot);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);
        dot += log_m;
        float m_new = fmaxf(m_max, dot);
        float alpha = __expf(m_max - m_new);
        float beta  = __expf(dot - m_new);
        l_sum = fmaf(l_sum, alpha, beta);
        #pragma unroll
        for (int i = 0; i < D_PER_LANE; ++i) o_acc[i] = fmaf(o_acc[i], alpha, beta * v_val[i]);
        m_max = m_new;
    };

    if (tree_mask == nullptr) {
        // Standard causal / sliding-window prefill: attend [t_start .. my_pos]
        for (int tok = t_start; tok <= my_pos; ++tok) {
            attend_token(tok);
        }
    } else {
        // Speculative tree verify:
        //   (a) Attend prefix KV [t_start .. prefix_len)
        for (int tok = t_start; tok < prefix_len; ++tok) {
            attend_token(tok);
        }
        //   (b) Attend active draft tokens stored at [prefix_len .. prefix_len + M) according to tree_mask[m]
        uint32_t mask = __ldg(&tree_mask[m]);
        for (int j = 0; j < M; ++j) {
            if ((mask >> j) & 1u) {
                int j_pos = (pos_ids != nullptr) ? pos_ids[j] : (prefix_len + j);
                if (j_pos >= t_start) {
                    attend_token(prefix_len + j);
                }
            }
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16* op = out + ((size_t)m * n_q_heads + qh) * HEAD_DIM;
    #pragma unroll
    for (int i = 0; i < D_PER_LANE; ++i) {
        op[i * 32 + lane] = __float2bfloat16_rn(o_acc[i] * inv_l);
    }
}

// ==============================================================================
// 4B. Tiled Tensor-Core FlashAttention-2 Paged Prefill (mma.m16n8k16.bf16)
// ==============================================================================
// Grid: dim3(n_q_heads, (M + 63) / 64, 1), Block: 128 threads (4 warps x 16 Q-tokens = BM=64)
// Loads BN=32 KV tokens (2 KV pages) ONCE into SMEM (s_k[32][HD], s_vt[HD][36]) via
// vectorized loads and reuses across all 64 query tokens using BF16 Tensor Cores!
// Supports ALL 4 KV dtypes (BF16/FP8/INT8/Q4), Full & Sliding-Window, and start_pos >= 0.
template<int KV_DTYPE, int HEAD_DIM>
__global__ void __launch_bounds__(128, 2)
k_krt_gqa_paged_flash_prefill_tc(
    const __nv_bfloat16* __restrict__ Q,            // [M, n_q_heads, HEAD_DIM]
    KrtLayerKvDesc                    kv,
    const int32_t*       __restrict__ block_table,  // [max_pages]
    const int32_t*       __restrict__ pos_ids,      // optional [M] (nullptr -> start_pos + m)
    __nv_bfloat16*       __restrict__ out,          // [M, n_q_heads, HEAD_DIM]
    int M, int n_q_heads, int n_kv_heads,
    int start_pos, int sliding_window, float attn_scale,
    int ring_pages = 0
) {
    constexpr int BM = 64;
    constexpr int BN = 32; // 2 KV pages of 16 tokens
    constexpr int K_TILES = HEAD_DIM / 16; // 4 (HD=64), 8 (HD=128), 16 (HD=256)
    constexpr int D_TILES = HEAD_DIM / 8;  // 8 (HD=64), 16 (HD=128), 32 (HD=256)

    const int qh   = blockIdx.x;
    const int m0   = blockIdx.y * BM;
    if (qh >= n_q_heads || m0 >= M) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2; // 0..7
    const int t_id = lane & 3;  // 0..3
    const int gqa_ratio = n_q_heads / n_kv_heads;
    const int kvh  = qh / gqa_ratio;

    const int m_r0 = m0 + warp * 16 + g_id;
    const int m_r1 = m_r0 + 8;
    const int pos0 = (m_r0 < M) ? ((pos_ids != nullptr) ? __ldg(&pos_ids[m_r0]) : (start_pos + m_r0)) : -1;
    const int pos1 = (m_r1 < M) ? ((pos_ids != nullptr) ? __ldg(&pos_ids[m_r1]) : (start_pos + m_r1)) : -1;
    const int tlo0 = (sliding_window > 0 && (pos0 + 1) > sliding_window) ? (pos0 + 1 - sliding_window) : 0;
    const int tlo1 = (sliding_window > 0 && (pos1 + 1) > sliding_window) ? (pos1 + 1 - sliding_window) : 0;

    // CTA-wide KV span [kv_begin .. kv_end]
    const int m_first = m0;
    const int m_last  = min(m0 + BM - 1, M - 1);
    const int cta_min_pos = (pos_ids != nullptr) ? __ldg(&pos_ids[m_first]) : (start_pos + m_first);
    const int cta_max_pos = (pos_ids != nullptr) ? __ldg(&pos_ids[m_last])  : (start_pos + m_last);
    const int kv_begin_tok = (sliding_window > 0 && (cta_min_pos + 1) > sliding_window) ? (cta_min_pos + 1 - sliding_window) : 0;
    const int kv_tile_start = (kv_begin_tok / BN) * BN;
    const int kv_end_tok    = cta_max_pos + 1;

    // Preload Q [16, HEAD_DIM] BF16 directly into MMA A-fragments in registers!
    uint32_t q_frag[K_TILES][4];
    const __nv_bfloat16* qp0 = (m_r0 < M) ? (Q + ((size_t)m_r0 * n_q_heads + qh) * HEAD_DIM) : nullptr;
    const __nv_bfloat16* qp1 = (m_r1 < M) ? (Q + ((size_t)m_r1 * n_q_heads + qh) * HEAD_DIM) : nullptr;
    #pragma unroll
    for (int kt = 0; kt < K_TILES; ++kt) {
        int d0 = kt * 16 + t_id * 2;
        int d1 = d0 + 8;
        q_frag[kt][0] = (qp0 != nullptr) ? __ldg(reinterpret_cast<const uint32_t*>(qp0 + d0)) : 0u;
        q_frag[kt][1] = (qp1 != nullptr) ? __ldg(reinterpret_cast<const uint32_t*>(qp1 + d0)) : 0u;
        q_frag[kt][2] = (qp0 != nullptr) ? __ldg(reinterpret_cast<const uint32_t*>(qp0 + d1)) : 0u;
        q_frag[kt][3] = (qp1 != nullptr) ? __ldg(reinterpret_cast<const uint32_t*>(qp1 + d1)) : 0u;
    }

    float o_acc[D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    float m_max0 = -1e30f, m_max1 = -1e30f;
    float l_sum0 = 0.0f,   l_sum1 = 0.0f;

    // SMEM: s_k[32][HEAD_DIM] (8 KB @ HD=128) + s_vt[HEAD_DIM][36] (9 KB @ HD=128, padded stride -> 0 bank conflicts!)
    __shared__ __nv_bfloat16 s_k[BN][HEAD_DIM];
    __shared__ __nv_bfloat16 s_vt[HEAD_DIM][BN + 4];
    __shared__ float         s_log_m[BN];

    for (int kv_t0 = kv_tile_start; kv_t0 < kv_end_tok; kv_t0 += BN) {
        if (tid < BN) {
            int tok_m = kv_t0 + tid;
            s_log_m[tid] = (kv.slot_log_mult != nullptr && tok_m < kv_end_tok) ? __ldg(&kv.slot_log_mult[tok_m]) : 0.0f;
        }
        // 1. Collaboratively load 32 tokens (2 KV pages) of K & V into s_k & s_vt!
        //    128 threads = 32 tokens x 4 threads/token -> each thread loads HEAD_DIM/4 contiguous elems!
        {
            constexpr int ELEMS_T = HEAD_DIM / 4; // 16 (HD=64), 32 (HD=128), 64 (HD=256)
            const int sl_g = tid >> 2;  // 0..31
            const int sub  = tid & 3;   // 0..3
            const int d0   = sub * ELEMS_T;
            const int tok  = kv_t0 + sl_g;
            if (tok < kv_end_tok) {
                int lp         = tok / KRT_PAGE_SIZE;
                const int slot = tok - lp * KRT_PAGE_SIZE;
                if (ring_pages > 0) lp %= ring_pages;
                const int pp   = __ldg(&block_table[lp]);
                const size_t tok_idx = ((size_t)pp * (size_t)n_kv_heads + (size_t)kvh) * (size_t)KRT_PAGE_SIZE + (size_t)slot;
                if constexpr (KV_DTYPE == KRT_KV_BF16) {
                    const uint4* ks = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(kv.k_pool) + tok_idx * HEAD_DIM + d0);
                    const uint4* vs = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(kv.v_pool) + tok_idx * HEAD_DIM + d0);
                    #pragma unroll
                    for (int c = 0; c < ELEMS_T / 8; ++c) {
                        uint4 kv4 = __ldg(&ks[c]);
                        uint4 vv4 = __ldg(&vs[c]);
                        *reinterpret_cast<uint4*>(&s_k[sl_g][d0 + c * 8]) = kv4;
                        const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vv4);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) s_vt[d0 + c * 8 + j][sl_g] = vb[j];
                    }
                } else if constexpr (KV_DTYPE == KRT_KV_FP8_E4M3) {
                    const float ksc = __half2float(__ldg(&kv.k_scales[tok_idx]));
                    const float vsc = __half2float(__ldg(&kv.v_scales[tok_idx]));
                    const uint2* ks = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(kv.k_pool) + tok_idx * HEAD_DIM + d0);
                    const uint2* vs = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(kv.v_pool) + tok_idx * HEAD_DIM + d0);
                    #pragma unroll
                    for (int c = 0; c < ELEMS_T / 8; ++c) {
                        uint2 kv2 = __ldg(&ks[c]);
                        uint2 vv2 = __ldg(&vs[c]);
                        const __nv_fp8_e4m3* kb = reinterpret_cast<const __nv_fp8_e4m3*>(&kv2);
                        const __nv_fp8_e4m3* vb = reinterpret_cast<const __nv_fp8_e4m3*>(&vv2);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            s_k[sl_g][d0 + c * 8 + j]  = __float2bfloat16_rn(float(kb[j]) * ksc);
                            s_vt[d0 + c * 8 + j][sl_g] = __float2bfloat16_rn(float(vb[j]) * vsc);
                        }
                    }
                } else if constexpr (KV_DTYPE == KRT_KV_INT8) {
                    const float ksc = __half2float(__ldg(&kv.k_scales[tok_idx]));
                    const float vsc = __half2float(__ldg(&kv.v_scales[tok_idx]));
                    const uint2* ks = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(kv.k_pool) + tok_idx * HEAD_DIM + d0);
                    const uint2* vs = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(kv.v_pool) + tok_idx * HEAD_DIM + d0);
                    #pragma unroll
                    for (int c = 0; c < ELEMS_T / 8; ++c) {
                        uint2 kv2 = __ldg(&ks[c]);
                        uint2 vv2 = __ldg(&vs[c]);
                        const int8_t* kb = reinterpret_cast<const int8_t*>(&kv2);
                        const int8_t* vb = reinterpret_cast<const int8_t*>(&vv2);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            s_k[sl_g][d0 + c * 8 + j]  = __float2bfloat16_rn((float)kb[j] * ksc);
                            s_vt[d0 + c * 8 + j][sl_g] = __float2bfloat16_rn((float)vb[j] * vsc);
                        }
                    }
                } else {
                    const int n_grp = HEAD_DIM >> 5;
                    const uint8_t* ks = reinterpret_cast<const uint8_t*>(kv.k_pool) + tok_idx * (HEAD_DIM >> 1) + (d0 >> 1);
                    const uint8_t* vs = reinterpret_cast<const uint8_t*>(kv.v_pool) + tok_idx * (HEAD_DIM >> 1) + (d0 >> 1);
                    const __half* ksc_p = kv.k_scales + tok_idx * (n_grp * 2);
                    const __half* vsc_p = kv.v_scales + tok_idx * (n_grp * 2);
                    #pragma unroll
                    for (int c = 0; c < ELEMS_T; c += 8) {
                        int g = (d0 + c) >> 5;
                        float ksc = __half2float(__ldg(&ksc_p[g * 2 + 0]));
                        float kmn = __half2float(__ldg(&ksc_p[g * 2 + 1]));
                        float vsc = __half2float(__ldg(&vsc_p[g * 2 + 0]));
                        float vmn = __half2float(__ldg(&vsc_p[g * 2 + 1]));
                        uint32_t kpk = __ldg(reinterpret_cast<const uint32_t*>(ks + (c >> 1)));
                        uint32_t vpk = __ldg(reinterpret_cast<const uint32_t*>(vs + (c >> 1)));
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            uint32_t kb = (kpk >> (j * 8)) & 0xFFu;
                            uint32_t vb = (vpk >> (j * 8)) & 0xFFu;
                            s_k[sl_g][d0 + c + j * 2 + 0]  = __float2bfloat16_rn(fmaf((float)(kb & 0xFu), ksc, kmn));
                            s_k[sl_g][d0 + c + j * 2 + 1]  = __float2bfloat16_rn(fmaf((float)(kb >> 4),   ksc, kmn));
                            s_vt[d0 + c + j * 2 + 0][sl_g] = __float2bfloat16_rn(fmaf((float)(vb & 0xFu), vsc, vmn));
                            s_vt[d0 + c + j * 2 + 1][sl_g] = __float2bfloat16_rn(fmaf((float)(vb >> 4),   vsc, vmn));
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int j = 0; j < ELEMS_T; ++j) {
                    s_k[sl_g][d0 + j]  = __float2bfloat16_rn(0.0f);
                    s_vt[d0 + j][sl_g] = __float2bfloat16_rn(0.0f);
                }
            }
        }
        __syncthreads();

        // 2. Tensor Core S = Q @ K^T -> s_acc[4][4] ([16, 32] per warp)
        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;

        #pragma unroll
        for (int kt = 0; kt < K_TILES; ++kt) {
            int d0 = kt * 16 + t_id * 2;
            int d1 = d0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int kn = nt * 8 + g_id;
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(&s_k[kn][d0]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_k[kn][d1]);
                mma_m16n8k16_bf16(s_acc[nt], q_frag[kt], b, s_acc[nt]);
            }
        }

        // 3. Causal + Sliding-Window Masking + Optional +log(m_r) Multiplicity Bias + Online Softmax!
        float m_tile0 = -1e30f, m_tile1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int s0 = nt * 8 + t_id * 2 + 0;
            int s1 = s0 + 1;
            int c0 = kv_t0 + s0;
            int c1 = kv_t0 + s1;
            float lm0 = s_log_m[s0];
            float lm1 = s_log_m[s1];
            bool v00 = (m_r0 < M) && (c0 >= tlo0) && (c0 <= pos0) && (lm0 > -1e29f);
            bool v01 = (m_r0 < M) && (c1 >= tlo0) && (c1 <= pos0) && (lm1 > -1e29f);
            bool v10 = (m_r1 < M) && (c0 >= tlo1) && (c0 <= pos1) && (lm0 > -1e29f);
            bool v11 = (m_r1 < M) && (c1 >= tlo1) && (c1 <= pos1) && (lm1 > -1e29f);
            s_acc[nt][0] = v00 ? (s_acc[nt][0] * attn_scale + lm0) : -1e30f;
            s_acc[nt][1] = v01 ? (s_acc[nt][1] * attn_scale + lm1) : -1e30f;
            s_acc[nt][2] = v10 ? (s_acc[nt][2] * attn_scale + lm0) : -1e30f;
            s_acc[nt][3] = v11 ? (s_acc[nt][3] * attn_scale + lm1) : -1e30f;
            m_tile0 = fmaxf(m_tile0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            m_tile1 = fmaxf(m_tile1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 2));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 1));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 2));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 1));

        float m_new0 = fmaxf(m_max0, m_tile0);
        float m_new1 = fmaxf(m_max1, m_tile1);
        float alpha0 = (m_max0 > -1e29f) ? __expf(m_max0 - m_new0) : 0.0f;
        float alpha1 = (m_max1 > -1e29f) ? __expf(m_max1 - m_new1) : 0.0f;

        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
        }
        l_sum0 *= alpha0;
        l_sum1 *= alpha1;
        m_max0 = m_new0;
        m_max1 = m_new1;

        float l_tile0 = 0.0f, l_tile1 = 0.0f;
        uint32_t p_frag[2][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p00 = (s_acc[nt][0] > -1e29f) ? __expf(s_acc[nt][0] - m_new0) : 0.0f;
            float p01 = (s_acc[nt][1] > -1e29f) ? __expf(s_acc[nt][1] - m_new0) : 0.0f;
            float p10 = (s_acc[nt][2] > -1e29f) ? __expf(s_acc[nt][2] - m_new1) : 0.0f;
            float p11 = (s_acc[nt][3] > -1e29f) ? __expf(s_acc[nt][3] - m_new1) : 0.0f;
            l_tile0 += p00 + p01;
            l_tile1 += p10 + p11;
            int kp = nt >> 1;
            int hi = (nt & 1) << 1;
            p_frag[kp][hi + 0] = pack_bf16x2_from_f32(p00, p01);
            p_frag[kp][hi + 1] = pack_bf16x2_from_f32(p10, p11);
        }
        l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 2);
        l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 1);
        l_tile1 += __shfl_xor_sync(0xFFFFFFFFu, l_tile1, 2);
        l_tile1 += __shfl_xor_sync(0xFFFFFFFFu, l_tile1, 1);
        l_sum0 += l_tile0;
        l_sum1 += l_tile1;

        // 4. Tensor Core O += P @ V (using transposed s_vt[d][sl] -> direct MMA B-fragment!)
        #pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            int s0 = kp * 16 + t_id * 2;
            int s1 = s0 + 8;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                int dn = dt * 8 + g_id;
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(&s_vt[dn][s0]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_vt[dn][s1]);
                mma_m16n8k16_bf16(o_acc[dt], p_frag[kp], b, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize by l_sum and write BF16 output
    float inv_l0 = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
    float inv_l1 = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
    __nv_bfloat16* op0 = (m_r0 < M) ? (out + ((size_t)m_r0 * n_q_heads + qh) * HEAD_DIM) : nullptr;
    __nv_bfloat16* op1 = (m_r1 < M) ? (out + ((size_t)m_r1 * n_q_heads + qh) * HEAD_DIM) : nullptr;
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        int d0 = dt * 8 + t_id * 2;
        if (op0 != nullptr) {
            op0[d0 + 0] = __float2bfloat16_rn(o_acc[dt][0] * inv_l0);
            op0[d0 + 1] = __float2bfloat16_rn(o_acc[dt][1] * inv_l0);
        }
        if (op1 != nullptr) {
            op1[d0 + 0] = __float2bfloat16_rn(o_acc[dt][2] * inv_l1);
            op1[d0 + 1] = __float2bfloat16_rn(o_acc[dt][3] * inv_l1);
        }
    }
}

// Dispatch helpers for Paged KV Attention
static inline void krt_dispatch_qknorm_rope_kv_write(
    __nv_bfloat16* Q, const __nv_bfloat16* K_in, const __nv_bfloat16* V_in,
    KrtLayerKvDesc kv, const int32_t* block_table,
    const int32_t* pos_ids, const int32_t* pos_gpu, const int32_t* kv_slots,
    int M, int n_q_heads, int n_kv_heads, int head_dim,
    float rms_eps, float qk_scale_factor, float rope_theta, int apply_qk_norm,
    cudaStream_t st, int ring_cap = 0
) {
    dim3 grid(M, n_q_heads + n_kv_heads, 1);
    switch (kv.kv_dtype) {
        case KRT_KV_BF16:
            k_krt_qknorm_rope_paged_kv_write<KRT_KV_BF16><<<grid, 32, 0, st>>>(
                Q, K_in, V_in, kv, block_table, pos_ids, pos_gpu, kv_slots,
                M, n_q_heads, n_kv_heads, head_dim, rms_eps, qk_scale_factor, rope_theta, apply_qk_norm, ring_cap);
            break;
        case KRT_KV_FP8_E4M3:
            k_krt_qknorm_rope_paged_kv_write<KRT_KV_FP8_E4M3><<<grid, 32, 0, st>>>(
                Q, K_in, V_in, kv, block_table, pos_ids, pos_gpu, kv_slots,
                M, n_q_heads, n_kv_heads, head_dim, rms_eps, qk_scale_factor, rope_theta, apply_qk_norm, ring_cap);
            break;
        case KRT_KV_INT8:
            k_krt_qknorm_rope_paged_kv_write<KRT_KV_INT8><<<grid, 32, 0, st>>>(
                Q, K_in, V_in, kv, block_table, pos_ids, pos_gpu, kv_slots,
                M, n_q_heads, n_kv_heads, head_dim, rms_eps, qk_scale_factor, rope_theta, apply_qk_norm, ring_cap);
            break;
        default:
            k_krt_qknorm_rope_paged_kv_write<KRT_KV_Q4><<<grid, 32, 0, st>>>(
                Q, K_in, V_in, kv, block_table, pos_ids, pos_gpu, kv_slots,
                M, n_q_heads, n_kv_heads, head_dim, rms_eps, qk_scale_factor, rope_theta, apply_qk_norm, ring_cap);
            break;
    }
}

#define KRT_DISPATCH_PAGED_DECODE_HD(KVD, HD) do { \
    k_krt_gqa_paged_flash_decode_split<KVD, HD><<<dim3(n_kv_heads, n_splits, 1), 128, 0, st>>>( \
        Q, kv, block_table, cur_len_gpu, active_pages, n_active_gpu, \
        part_o, part_m, part_l, n_q_heads, n_kv_heads, n_splits, sliding_window, attn_scale, active_stride, \
        active_buf_idx_gpu, ring_pages, cur_len_bias); \
    k_krt_gqa_split_combine<<<n_q_heads, HD, 0, st>>>(part_o, part_m, part_l, out, n_q_heads, n_splits, HD); \
} while (0)

static inline void krt_dispatch_gqa_paged_decode(
    const __nv_bfloat16* Q, KrtLayerKvDesc kv,
    const int32_t* block_table, const int32_t* cur_len_gpu,
    const int32_t* active_pages, const int32_t* n_active_gpu,
    float* part_o, float* part_m, float* part_l, __nv_bfloat16* out,
    int n_q_heads, int n_kv_heads, int head_dim, int n_splits,
    int sliding_window, float attn_scale, int active_stride, cudaStream_t st,
    const int32_t* active_buf_idx_gpu = nullptr, int ring_pages = 0, int cur_len_bias = 0
) {
    if (head_dim == 128) {
        if      (kv.kv_dtype == KRT_KV_BF16)     KRT_DISPATCH_PAGED_DECODE_HD(KRT_KV_BF16, 128);
        else if (kv.kv_dtype == KRT_KV_FP8_E4M3) KRT_DISPATCH_PAGED_DECODE_HD(KRT_KV_FP8_E4M3, 128);
        else if (kv.kv_dtype == KRT_KV_INT8)     KRT_DISPATCH_PAGED_DECODE_HD(KRT_KV_INT8, 128);
        else                                     KRT_DISPATCH_PAGED_DECODE_HD(KRT_KV_Q4, 128);
    } else if (head_dim == 64) {
        if      (kv.kv_dtype == KRT_KV_BF16)     KRT_DISPATCH_PAGED_DECODE_HD(KRT_KV_BF16, 64);
        else if (kv.kv_dtype == KRT_KV_FP8_E4M3) KRT_DISPATCH_PAGED_DECODE_HD(KRT_KV_FP8_E4M3, 64);
        else if (kv.kv_dtype == KRT_KV_INT8)     KRT_DISPATCH_PAGED_DECODE_HD(KRT_KV_INT8, 64);
        else                                     KRT_DISPATCH_PAGED_DECODE_HD(KRT_KV_Q4, 64);
    } else {
        if      (kv.kv_dtype == KRT_KV_BF16)     KRT_DISPATCH_PAGED_DECODE_HD(KRT_KV_BF16, 256);
        else if (kv.kv_dtype == KRT_KV_FP8_E4M3) KRT_DISPATCH_PAGED_DECODE_HD(KRT_KV_FP8_E4M3, 256);
        else if (kv.kv_dtype == KRT_KV_INT8)     KRT_DISPATCH_PAGED_DECODE_HD(KRT_KV_INT8, 256);
        else                                     KRT_DISPATCH_PAGED_DECODE_HD(KRT_KV_Q4, 256);
    }
}

#define KRT_DISPATCH_PAGED_PREFILL_HD(KVD, HD) do { \
    if ((HD) <= 128 && tree_mask == nullptr && M >= 16) { \
        k_krt_gqa_paged_flash_prefill_tc<KVD, ((HD) <= 128 ? (HD) : 128)><<<dim3(n_q_heads, (M + 63) / 64, 1), 128, 0, st>>>( \
            Q, kv, block_table, pos_ids, out, M, n_q_heads, n_kv_heads, \
            start_pos, sliding_window, attn_scale, ring_pages); \
    } else { \
        k_krt_gqa_paged_prefill_or_tree<KVD, HD><<<dim3(n_q_heads, M, 1), 32, 0, st>>>( \
            Q, kv, block_table, pos_ids, tree_mask, out, M, n_q_heads, n_kv_heads, \
            prefix_len, start_pos, sliding_window, attn_scale, ring_pages); \
    } \
} while (0)

static inline void krt_dispatch_gqa_paged_prefill_or_tree(
    const __nv_bfloat16* Q, KrtLayerKvDesc kv,
    const int32_t* block_table, const int32_t* pos_ids, const uint32_t* tree_mask,
    __nv_bfloat16* out, int M, int n_q_heads, int n_kv_heads, int head_dim,
    int prefix_len, int start_pos, int sliding_window, float attn_scale, cudaStream_t st,
    int ring_pages = 0
) {
    if (head_dim == 128) {
        if      (kv.kv_dtype == KRT_KV_BF16)     KRT_DISPATCH_PAGED_PREFILL_HD(KRT_KV_BF16, 128);
        else if (kv.kv_dtype == KRT_KV_FP8_E4M3) KRT_DISPATCH_PAGED_PREFILL_HD(KRT_KV_FP8_E4M3, 128);
        else if (kv.kv_dtype == KRT_KV_INT8)     KRT_DISPATCH_PAGED_PREFILL_HD(KRT_KV_INT8, 128);
        else                                     KRT_DISPATCH_PAGED_PREFILL_HD(KRT_KV_Q4, 128);
    } else if (head_dim == 64) {
        if      (kv.kv_dtype == KRT_KV_BF16)     KRT_DISPATCH_PAGED_PREFILL_HD(KRT_KV_BF16, 64);
        else if (kv.kv_dtype == KRT_KV_FP8_E4M3) KRT_DISPATCH_PAGED_PREFILL_HD(KRT_KV_FP8_E4M3, 64);
        else if (kv.kv_dtype == KRT_KV_INT8)     KRT_DISPATCH_PAGED_PREFILL_HD(KRT_KV_INT8, 64);
        else                                     KRT_DISPATCH_PAGED_PREFILL_HD(KRT_KV_Q4, 64);
    } else {
        if      (kv.kv_dtype == KRT_KV_BF16)     KRT_DISPATCH_PAGED_PREFILL_HD(KRT_KV_BF16, 256);
        else if (kv.kv_dtype == KRT_KV_FP8_E4M3) KRT_DISPATCH_PAGED_PREFILL_HD(KRT_KV_FP8_E4M3, 256);
        else if (kv.kv_dtype == KRT_KV_INT8)     KRT_DISPATCH_PAGED_PREFILL_HD(KRT_KV_INT8, 256);
        else                                     KRT_DISPATCH_PAGED_PREFILL_HD(KRT_KV_Q4, 256);
    }
}

#define KRT_DISPATCH_PAGED_TREE_SPLIT_HD(KVD, HD) do { \
    k_krt_gqa_paged_tree_split<KVD, HD><<<dim3(n_kv_heads, n_splits, M), 128, 0, st>>>( \
        Q, kv, block_table, pos_ids, prefix_len_gpu, tree_mask, \
        part_o, part_m, part_l, M, n_q_heads, n_kv_heads, n_splits, sliding_window, attn_scale, ring_pages); \
    k_krt_gqa_tree_split_combine<<<dim3(n_q_heads, M, 1), HD, 0, st>>>( \
        part_o, part_m, part_l, out, M, n_q_heads, n_splits, HD); \
} while (0)

static inline void krt_dispatch_gqa_paged_tree_split(
    const __nv_bfloat16* Q, KrtLayerKvDesc kv,
    const int32_t* block_table, const int32_t* pos_ids,
    const int32_t* prefix_len_gpu, const uint32_t* tree_mask,
    float* part_o, float* part_m, float* part_l, __nv_bfloat16* out,
    int M, int n_q_heads, int n_kv_heads, int head_dim, int n_splits,
    int sliding_window, float attn_scale, cudaStream_t st, int ring_pages = 0
) {
    if (head_dim == 128) {
        if      (kv.kv_dtype == KRT_KV_BF16)     KRT_DISPATCH_PAGED_TREE_SPLIT_HD(KRT_KV_BF16, 128);
        else if (kv.kv_dtype == KRT_KV_FP8_E4M3) KRT_DISPATCH_PAGED_TREE_SPLIT_HD(KRT_KV_FP8_E4M3, 128);
        else if (kv.kv_dtype == KRT_KV_INT8)     KRT_DISPATCH_PAGED_TREE_SPLIT_HD(KRT_KV_INT8, 128);
        else                                     KRT_DISPATCH_PAGED_TREE_SPLIT_HD(KRT_KV_Q4, 128);
    } else if (head_dim == 64) {
        if      (kv.kv_dtype == KRT_KV_BF16)     KRT_DISPATCH_PAGED_TREE_SPLIT_HD(KRT_KV_BF16, 64);
        else if (kv.kv_dtype == KRT_KV_FP8_E4M3) KRT_DISPATCH_PAGED_TREE_SPLIT_HD(KRT_KV_FP8_E4M3, 64);
        else if (kv.kv_dtype == KRT_KV_INT8)     KRT_DISPATCH_PAGED_TREE_SPLIT_HD(KRT_KV_INT8, 64);
        else                                     KRT_DISPATCH_PAGED_TREE_SPLIT_HD(KRT_KV_Q4, 64);
    } else {
        if      (kv.kv_dtype == KRT_KV_BF16)     KRT_DISPATCH_PAGED_TREE_SPLIT_HD(KRT_KV_BF16, 256);
        else if (kv.kv_dtype == KRT_KV_FP8_E4M3) KRT_DISPATCH_PAGED_TREE_SPLIT_HD(KRT_KV_FP8_E4M3, 256);
        else if (kv.kv_dtype == KRT_KV_INT8)     KRT_DISPATCH_PAGED_TREE_SPLIT_HD(KRT_KV_INT8, 256);
        else                                     KRT_DISPATCH_PAGED_TREE_SPLIT_HD(KRT_KV_Q4, 256);
    }
}

// ==============================================================================
// 5. Kumiko Runtime v3 — Noesis-Halo Working Desk Prefill + Evict/Inject Kernels
// ==============================================================================
// Exact Causal Working-Desk Prefill over circular window ring [window_base .. window_base + window_size)
// with Sink + Recall Bank + exact +log(m_r) multiplicity conservation (O(1) wrap-around masking!).
// Grid: dim3(n_q_heads, M, 1), Block: 32 threads
template<int KV_DTYPE, int HEAD_DIM>
__global__ void __launch_bounds__(32, 4)
k_krt_gqa_halo_desk_prefill(
    const __nv_bfloat16* __restrict__ Q,            // [M, n_q_heads, HEAD_DIM]
    KrtLayerKvDesc                    kv,
    const int32_t*       __restrict__ block_table,  // [max_pages]
    __nv_bfloat16*       __restrict__ out,          // [M, n_q_heads, HEAD_DIM]
    int M, int n_q_heads, int n_kv_heads,
    int desk_len, int window_base, int window_size, int ring_chunk_start, float attn_scale
) {
    constexpr int D_PER_LANE = HEAD_DIM / 32;
    const int qh = blockIdx.x;
    const int m  = blockIdx.y;
    if (qh >= n_q_heads || m >= M) return;
    const int lane = threadIdx.x;
    const int kvh  = qh / (n_q_heads / n_kv_heads);

    float q_reg[D_PER_LANE];
    float o_acc[D_PER_LANE];
    const __nv_bfloat16* qp = Q + ((size_t)m * n_q_heads + qh) * HEAD_DIM;
    #pragma unroll
    for (int i = 0; i < D_PER_LANE; ++i) {
        q_reg[i] = __bfloat162float(__ldg(&qp[i * 32 + lane])) * attn_scale;
        o_acc[i] = 0.0f;
    }
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (int s = 0; s < desk_len; ++s) {
        float log_m = (kv.slot_log_mult != nullptr) ? __ldg(&kv.slot_log_mult[s]) : 0.0f;
        if (log_m < -1e29f) continue;

        // Exact O(1) causal check for ring-written chunk [ring_chunk_start .. ring_chunk_start + M) mod window_size
        if (s >= window_base && window_size > 0) {
            int ring_s = s - window_base;
            int off = ring_s - ring_chunk_start;
            if (off < 0) off += window_size;
            if (off < M && off > m) continue; // future token in current chunk -> masked!
        }

        int lp = s / KRT_PAGE_SIZE;
        int sl = s - lp * KRT_PAGE_SIZE;
        int pp = __ldg(&block_table[lp]);
        float dot = 0.0f;
        float v_val[D_PER_LANE];
        #pragma unroll
        for (int i = 0; i < D_PER_LANE; ++i) {
            int d = i * 32 + lane;
            float kv_k = krt_kv_load_elem<KV_DTYPE>(kv.k_pool, kv.k_scales, pp, kvh, sl, d, n_kv_heads, HEAD_DIM);
            v_val[i]   = krt_kv_load_elem<KV_DTYPE>(kv.v_pool, kv.v_scales, pp, kvh, sl, d, n_kv_heads, HEAD_DIM);
            dot = fmaf(q_reg[i], kv_k, dot);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);
        dot += log_m;

        float m_new = fmaxf(m_max, dot);
        float alpha = __expf(m_max - m_new);
        float beta  = __expf(dot - m_new);
        l_sum = fmaf(l_sum, alpha, beta);
        #pragma unroll
        for (int i = 0; i < D_PER_LANE; ++i) o_acc[i] = fmaf(o_acc[i], alpha, beta * v_val[i]);
        m_max = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16* op = out + ((size_t)m * n_q_heads + qh) * HEAD_DIM;
    #pragma unroll
    for (int i = 0; i < D_PER_LANE; ++i) {
        op[i * 32 + lane] = __float2bfloat16_rn(o_acc[i] * inv_l);
    }
}

// Extract evicted logical slots `slot_indices[n_ev]` from Paged KV into [n_kv_heads, n_ev, head_dim] FP32
// for `llama_noesis_halo_ingest_evicted` (supports BF16 / FP8 / INT8 / Q4!).
// Grid: dim3(n_ev, n_kv_heads, 1), Block: 32 threads
template<int KV_DTYPE>
__global__ void k_krt_paged_kv_extract_f32(
    KrtLayerKvDesc               kv,
    const int32_t* __restrict__  block_table,
    const int32_t* __restrict__  slot_indices, // [n_ev] logical KV slot indices
    float*         __restrict__  out_k_f32,    // [n_kv_heads, n_ev, head_dim]
    float*         __restrict__  out_v_f32,    // [n_kv_heads, n_ev, head_dim]
    int n_ev, int n_kv_heads, int head_dim
) {
    const int ei  = blockIdx.x;
    const int kvh = blockIdx.y;
    const int lane = threadIdx.x;
    if (ei >= n_ev || kvh >= n_kv_heads) return;

    const int s  = __ldg(&slot_indices[ei]);
    const int lp = s / KRT_PAGE_SIZE;
    const int sl = s - lp * KRT_PAGE_SIZE;
    const int pp = __ldg(&block_table[lp]);

    float* kd = out_k_f32 + ((size_t)kvh * n_ev + ei) * head_dim;
    float* vd = out_v_f32 + ((size_t)kvh * n_ev + ei) * head_dim;
    for (int d = lane; d < head_dim; d += 32) {
        kd[d] = krt_kv_load_elem<KV_DTYPE>(kv.k_pool, kv.k_scales, pp, kvh, sl, d, n_kv_heads, head_dim);
        vd[d] = krt_kv_load_elem<KV_DTYPE>(kv.v_pool, kv.v_scales, pp, kvh, sl, d, n_kv_heads, head_dim);
    }
}

// Inject RoPE-rephased FP32 K/V [n_kv_heads, n_inj, head_dim] from `llama_noesis_halo_gather_blocks_kv`
// into Paged KV logical slots `slot_indices[n_inj]` (supports BF16 / FP8 / INT8 / Q4!).
// Grid: dim3(n_inj, n_kv_heads, 1), Block: 32 threads
template<int KV_DTYPE>
__global__ void k_krt_paged_kv_inject_f32(
    const float*   __restrict__  in_k_f32,     // [n_kv_heads, n_inj, head_dim]
    const float*   __restrict__  in_v_f32,     // [n_kv_heads, n_inj, head_dim]
    KrtLayerKvDesc               kv,
    const int32_t* __restrict__  block_table,
    const int32_t* __restrict__  slot_indices, // [n_inj] logical KV slot indices
    int n_inj, int n_kv_heads, int head_dim
) {
    const int ii   = blockIdx.x;
    const int kvh  = blockIdx.y;
    const int lane = threadIdx.x;
    if (ii >= n_inj || kvh >= n_kv_heads) return;

    const int s  = __ldg(&slot_indices[ii]);
    const int lp = s / KRT_PAGE_SIZE;
    const int sl = s - lp * KRT_PAGE_SIZE;
    const int pp = __ldg(&block_table[lp]);

    __shared__ float s_vec[256];
    const float* ks = in_k_f32 + ((size_t)kvh * n_inj + ii) * head_dim;
    for (int d = lane; d < head_dim; d += 32) s_vec[d] = __ldg(&ks[d]);
    __syncwarp();
    krt_kv_write_vec_warp<KV_DTYPE>(s_vec, kv.k_pool, kv.k_scales, pp, kvh, sl, n_kv_heads, head_dim, lane);
    __syncwarp();

    const float* vs = in_v_f32 + ((size_t)kvh * n_inj + ii) * head_dim;
    for (int d = lane; d < head_dim; d += 32) s_vec[d] = __ldg(&vs[d]);
    __syncwarp();
    krt_kv_write_vec_warp<KV_DTYPE>(s_vec, kv.v_pool, kv.v_scales, pp, kvh, sl, n_kv_heads, head_dim, lane);
}

// Compute GQA-group-averaged query [M, n_kv_heads, head_dim] FP32 for Noesis-Halo Tier-3 TBCR routing
// Grid: dim3(M, n_kv_heads, 1), Block: 128 threads
__global__ void k_krt_gqa_query_mean_f32(
    const __nv_bfloat16* __restrict__ Q,          // [M, n_q_heads, head_dim]
    float*               __restrict__ out_q_mean, // [M, n_kv_heads, head_dim]
    int M, int n_q_heads, int n_kv_heads, int head_dim
) {
    const int m   = blockIdx.x;
    const int kvh = blockIdx.y;
    const int tid = threadIdx.x;
    if (m >= M || kvh >= n_kv_heads) return;
    const int gqa_ratio = n_q_heads / n_kv_heads;
    const float inv = 1.0f / (float)gqa_ratio;
    float* dst = out_q_mean + ((size_t)m * n_kv_heads + kvh) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int r = 0; r < gqa_ratio; ++r) {
            int qh = kvh * gqa_ratio + r;
            acc += __bfloat162float(__ldg(&Q[((size_t)m * n_q_heads + qh) * head_dim + d]));
        }
        dst[d] = acc * inv;
    }
}

static inline void krt_dispatch_paged_kv_extract_f32(
    KrtLayerKvDesc kv, const int32_t* block_table, const int32_t* slot_indices,
    float* out_k_f32, float* out_v_f32, int n_ev, int n_kv_heads, int head_dim, cudaStream_t st
) {
    if (n_ev <= 0) return;
    dim3 grid(n_ev, n_kv_heads, 1);
    switch (kv.kv_dtype) {
        case KRT_KV_BF16:     k_krt_paged_kv_extract_f32<KRT_KV_BF16><<<grid, 32, 0, st>>>(kv, block_table, slot_indices, out_k_f32, out_v_f32, n_ev, n_kv_heads, head_dim); break;
        case KRT_KV_FP8_E4M3: k_krt_paged_kv_extract_f32<KRT_KV_FP8_E4M3><<<grid, 32, 0, st>>>(kv, block_table, slot_indices, out_k_f32, out_v_f32, n_ev, n_kv_heads, head_dim); break;
        case KRT_KV_INT8:     k_krt_paged_kv_extract_f32<KRT_KV_INT8><<<grid, 32, 0, st>>>(kv, block_table, slot_indices, out_k_f32, out_v_f32, n_ev, n_kv_heads, head_dim); break;
        default:              k_krt_paged_kv_extract_f32<KRT_KV_Q4><<<grid, 32, 0, st>>>(kv, block_table, slot_indices, out_k_f32, out_v_f32, n_ev, n_kv_heads, head_dim); break;
    }
}

static inline void krt_dispatch_paged_kv_inject_f32(
    const float* in_k_f32, const float* in_v_f32, KrtLayerKvDesc kv,
    const int32_t* block_table, const int32_t* slot_indices,
    int n_inj, int n_kv_heads, int head_dim, cudaStream_t st
) {
    if (n_inj <= 0) return;
    dim3 grid(n_inj, n_kv_heads, 1);
    switch (kv.kv_dtype) {
        case KRT_KV_BF16:     k_krt_paged_kv_inject_f32<KRT_KV_BF16><<<grid, 32, 0, st>>>(in_k_f32, in_v_f32, kv, block_table, slot_indices, n_inj, n_kv_heads, head_dim); break;
        case KRT_KV_FP8_E4M3: k_krt_paged_kv_inject_f32<KRT_KV_FP8_E4M3><<<grid, 32, 0, st>>>(in_k_f32, in_v_f32, kv, block_table, slot_indices, n_inj, n_kv_heads, head_dim); break;
        case KRT_KV_INT8:     k_krt_paged_kv_inject_f32<KRT_KV_INT8><<<grid, 32, 0, st>>>(in_k_f32, in_v_f32, kv, block_table, slot_indices, n_inj, n_kv_heads, head_dim); break;
        default:              k_krt_paged_kv_inject_f32<KRT_KV_Q4><<<grid, 32, 0, st>>>(in_k_f32, in_v_f32, kv, block_table, slot_indices, n_inj, n_kv_heads, head_dim); break;
    }
}

static inline void krt_dispatch_gqa_halo_desk_prefill(
    const __nv_bfloat16* Q, KrtLayerKvDesc kv, const int32_t* block_table,
    __nv_bfloat16* out, int M, int n_q_heads, int n_kv_heads, int head_dim,
    int desk_len, int window_base, int window_size, int ring_chunk_start, float attn_scale, cudaStream_t st
) {
    dim3 grid(n_q_heads, M, 1);
    #define KRT_HALO_DESK_CASE(KVD, HD) \
        k_krt_gqa_halo_desk_prefill<KVD, HD><<<grid, 32, 0, st>>>( \
            Q, kv, block_table, out, M, n_q_heads, n_kv_heads, desk_len, window_base, window_size, ring_chunk_start, attn_scale)
    if (head_dim == 128) {
        if      (kv.kv_dtype == KRT_KV_BF16)     KRT_HALO_DESK_CASE(KRT_KV_BF16, 128);
        else if (kv.kv_dtype == KRT_KV_FP8_E4M3) KRT_HALO_DESK_CASE(KRT_KV_FP8_E4M3, 128);
        else if (kv.kv_dtype == KRT_KV_INT8)     KRT_HALO_DESK_CASE(KRT_KV_INT8, 128);
        else                                     KRT_HALO_DESK_CASE(KRT_KV_Q4, 128);
    } else if (head_dim == 64) {
        if      (kv.kv_dtype == KRT_KV_BF16)     KRT_HALO_DESK_CASE(KRT_KV_BF16, 64);
        else if (kv.kv_dtype == KRT_KV_FP8_E4M3) KRT_HALO_DESK_CASE(KRT_KV_FP8_E4M3, 64);
        else if (kv.kv_dtype == KRT_KV_INT8)     KRT_HALO_DESK_CASE(KRT_KV_INT8, 64);
        else                                     KRT_HALO_DESK_CASE(KRT_KV_Q4, 64);
    } else {
        if      (kv.kv_dtype == KRT_KV_BF16)     KRT_HALO_DESK_CASE(KRT_KV_BF16, 256);
        else if (kv.kv_dtype == KRT_KV_FP8_E4M3) KRT_HALO_DESK_CASE(KRT_KV_FP8_E4M3, 256);
        else if (kv.kv_dtype == KRT_KV_INT8)     KRT_HALO_DESK_CASE(KRT_KV_INT8, 256);
        else                                     KRT_HALO_DESK_CASE(KRT_KV_Q4, 256);
    }
    #undef KRT_HALO_DESK_CASE
}

// ==============================================================================
// 6. v5 Zero-Requantization Branching Speculative Tree KV Slot Compaction
// ==============================================================================
// Copies accepted non-contiguous draft tree KV slots `prefix_len + src_nodes[k]`
// to contiguous slots `prefix_len + k` (`k = 0..n_acc-1`) in ascending order.
// Safe in-place (0 temp buffer, bit-exact raw KV bytes + scales) whenever
// `src_nodes[k] >= k` (guaranteed by topological parent < child tree ordering;
// proven in Lean 4 Theorem 24).
// Grid: dim3(n_kv_heads, 1, 1), Block: 32 threads (1 warp per KV head)
template<int KV_DTYPE>
__global__ void k_krt_kv_compact_accepted_slots(
    KrtLayerKvDesc                kv,
    const int32_t* __restrict__   block_table,
    int                           prefix_len,
    const int32_t* __restrict__   src_nodes, // [n_acc] accepted tree node indices (ascending, src_nodes[k] >= k)
    int                           n_acc,
    int                           n_kv_heads,
    int                           head_dim,
    int                           ring_cap
) {
    const int kvh  = blockIdx.x;
    const int lane = threadIdx.x;
    if (kvh >= n_kv_heads) return;

    for (int k = 0; k < n_acc; ++k) {
        const int node = src_nodes[k];
        if (node == k) continue;
        int src_pos = prefix_len + node;
        int dst_pos = prefix_len + k;
        if (ring_cap > 0) {
            src_pos %= ring_cap;
            dst_pos %= ring_cap;
        }
        const int s_lp = src_pos / KRT_PAGE_SIZE;
        const int s_sl = src_pos - s_lp * KRT_PAGE_SIZE;
        const int d_lp = dst_pos / KRT_PAGE_SIZE;
        const int d_sl = dst_pos - d_lp * KRT_PAGE_SIZE;
        const int s_pp = __ldg(&block_table[s_lp]);
        const int d_pp = __ldg(&block_table[d_lp]);
        const size_t s_idx = ((size_t)s_pp * (size_t)n_kv_heads + (size_t)kvh) * (size_t)KRT_PAGE_SIZE + (size_t)s_sl;
        const size_t d_idx = ((size_t)d_pp * (size_t)n_kv_heads + (size_t)kvh) * (size_t)KRT_PAGE_SIZE + (size_t)d_sl;

        if constexpr (KV_DTYPE == KRT_KV_BF16) {
            const uint16_t* ks = reinterpret_cast<const uint16_t*>(kv.k_pool) + s_idx * head_dim;
            uint16_t*       kd = reinterpret_cast<uint16_t*>(kv.k_pool)       + d_idx * head_dim;
            const uint16_t* vs = reinterpret_cast<const uint16_t*>(kv.v_pool) + s_idx * head_dim;
            uint16_t*       vd = reinterpret_cast<uint16_t*>(kv.v_pool)       + d_idx * head_dim;
            for (int d = lane; d < head_dim; d += 32) { kd[d] = ks[d]; vd[d] = vs[d]; }
        } else if constexpr (KV_DTYPE == KRT_KV_FP8_E4M3 || KV_DTYPE == KRT_KV_INT8) {
            const uint8_t* ks = reinterpret_cast<const uint8_t*>(kv.k_pool) + s_idx * head_dim;
            uint8_t*       kd = reinterpret_cast<uint8_t*>(kv.k_pool)       + d_idx * head_dim;
            const uint8_t* vs = reinterpret_cast<const uint8_t*>(kv.v_pool) + s_idx * head_dim;
            uint8_t*       vd = reinterpret_cast<uint8_t*>(kv.v_pool)       + d_idx * head_dim;
            for (int d = lane; d < head_dim; d += 32) { kd[d] = ks[d]; vd[d] = vs[d]; }
            if (lane == 0) {
                kv.k_scales[d_idx] = kv.k_scales[s_idx];
                kv.v_scales[d_idx] = kv.v_scales[s_idx];
            }
        } else {
            const int half_d = head_dim >> 1;
            const int sc_per_tok = (head_dim >> 5) * 2;
            const uint8_t* ks = reinterpret_cast<const uint8_t*>(kv.k_pool) + s_idx * half_d;
            uint8_t*       kd = reinterpret_cast<uint8_t*>(kv.k_pool)       + d_idx * half_d;
            const uint8_t* vs = reinterpret_cast<const uint8_t*>(kv.v_pool) + s_idx * half_d;
            uint8_t*       vd = reinterpret_cast<uint8_t*>(kv.v_pool)       + d_idx * half_d;
            for (int d = lane; d < half_d; d += 32) { kd[d] = ks[d]; vd[d] = vs[d]; }
            for (int g = lane; g < sc_per_tok; g += 32) {
                kv.k_scales[d_idx * sc_per_tok + g] = kv.k_scales[s_idx * sc_per_tok + g];
                kv.v_scales[d_idx * sc_per_tok + g] = kv.v_scales[s_idx * sc_per_tok + g];
            }
        }
        __syncwarp();
    }
}

static inline void krt_dispatch_kv_compact_accepted_slots(
    KrtLayerKvDesc kv, const int32_t* block_table, int prefix_len,
    const int32_t* src_nodes_gpu, int n_acc, int n_kv_heads, int head_dim, int ring_cap, cudaStream_t st
) {
    if (n_acc <= 1) return;
    switch (kv.kv_dtype) {
        case KRT_KV_BF16:     k_krt_kv_compact_accepted_slots<KRT_KV_BF16><<<n_kv_heads, 32, 0, st>>>(kv, block_table, prefix_len, src_nodes_gpu, n_acc, n_kv_heads, head_dim, ring_cap); break;
        case KRT_KV_FP8_E4M3: k_krt_kv_compact_accepted_slots<KRT_KV_FP8_E4M3><<<n_kv_heads, 32, 0, st>>>(kv, block_table, prefix_len, src_nodes_gpu, n_acc, n_kv_heads, head_dim, ring_cap); break;
        case KRT_KV_INT8:     k_krt_kv_compact_accepted_slots<KRT_KV_INT8><<<n_kv_heads, 32, 0, st>>>(kv, block_table, prefix_len, src_nodes_gpu, n_acc, n_kv_heads, head_dim, ring_cap); break;
        default:              k_krt_kv_compact_accepted_slots<KRT_KV_Q4><<<n_kv_heads, 32, 0, st>>>(kv, block_table, prefix_len, src_nodes_gpu, n_acc, n_kv_heads, head_dim, ring_cap); break;
    }
}

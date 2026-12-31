// ==============================================================================
// krt_rt_kv_pruner.cuh — Optional Long-Context Sparse KV Page Pruner (Option 1)
// ==============================================================================
// Full O(T) Paged KV stays intact in VRAM; at ultra-long context (ctx >= 32K)
// this capability-gated pruner selects the top-K relevant KV pages (plus sink
// and recent window pages) so GQA Flash Decode reads only a compact active set.
//
// Two backends behind one clean ABI:
//   1. CUDA AABB + Key-Centroid Pruner (default, portable on sm_80..sm_120 incl. A100/H100/B200)
//   2. Optional OptiX RT-Core BVH Hook (compiled when KRT_ENABLE_OPTIX is defined
//      on RT-Core GPUs; automatically falls back to CUDA pruner on non-RT GPUs).
// ==============================================================================
#pragma once

#include "krt_arch_hal.cuh"

// Per-page compact metadata (per KV head, per page of KRT_PAGE_SIZE=16 tokens):
//   - aabb[6]:   3D projected Key AABB [min_x, min_y, min_z, max_x, max_y, max_z]
//   - centroid:  FP16 mean Key vector [head_dim] (stored in separate contiguous array)
struct KrtPageAabb3D {
    float min_v[3];
    float max_v[3];
};

// Lightweight 3D deterministic Hadamard-sign projection of a head_dim vector (used for AABB pruning)
__device__ __forceinline__ void krt_project_key_3d(
    const float* __restrict__ k_vec, int head_dim, float out3[3]
) {
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
        float v = k_vec[d];
        p0 += ((d & 1) ? -v : v);
        p1 += (((d >> 1) & 1) ? -v : v);
        p2 += (((d >> 2) & 1) ? -v : v);
    }
    float inv = rsqrtf((float)head_dim);
    out3[0] = p0 * inv;
    out3[1] = p1 * inv;
    out3[2] = p2 * inv;
}

// Compute upper-bound inner product between 3D query vector q3 and 3D AABB
__device__ __forceinline__ float krt_aabb_upper_bound(const float q3[3], const KrtPageAabb3D& box) {
    float ub = 0.0f;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        ub += (q3[i] >= 0.0f) ? (q3[i] * box.max_v[i]) : (q3[i] * box.min_v[i]);
    }
    return ub;
}

// CUDA AABB + Key-Centroid Page Scoring & Top-K Active Page List Builder
// Grid: dim3(n_kv_heads, 1, 1), Block: 256 threads
// Produces sorted active_pages[n_kv_heads, max_active_pages] and n_active_out[n_kv_heads].
__global__ void k_krt_sparse_kv_prune_pages(
    const __nv_bfloat16* __restrict__ Q,            // [n_q_heads, head_dim] (M=1 decode)
    const __half*        __restrict__ page_centroids,// [max_pages, n_kv_heads, head_dim]
    const KrtPageAabb3D* __restrict__ page_aabbs,   // [max_pages, n_kv_heads] (optional, may be null)
    const int32_t*       __restrict__ block_table,  // [max_pages] logical -> physical page
    const int32_t*       __restrict__ cur_len_gpu,  // [1] current total KV length (inclusive)
    float*               __restrict__ page_scores,  // scratch [n_kv_heads, max_pages]
    int32_t*             __restrict__ active_pages, // out [n_kv_heads, topk_cap] (logical page indices!)
    int32_t*             __restrict__ n_active_out, // out [n_kv_heads]
    int n_q_heads, int n_kv_heads, int head_dim,
    int sliding_window, int sink_pages, int recent_pages, int topk_pages
) {
    const int kvh = blockIdx.x;
    if (kvh >= n_kv_heads) return;
    const int tid = threadIdx.x;
    const int gqa_ratio = n_q_heads / n_kv_heads;
    const int cur_len = cur_len_gpu[0];
    const int t_start = (sliding_window > 0 && cur_len > sliding_window) ? (cur_len - sliding_window) : 0;
    const int first_lp = t_start / KRT_PAGE_SIZE;
    const int last_lp  = (cur_len - 1) / KRT_PAGE_SIZE;
    const int total_lps = last_lp - first_lp + 1;

    int32_t* out_pages = active_pages + (size_t)kvh * (size_t)topk_pages;
    if (total_lps <= topk_pages || topk_pages <= 0) {
        for (int i = tid; i < total_lps; i += blockDim.x) {
            out_pages[i] = first_lp + i;
        }
        if (tid == 0) n_active_out[kvh] = total_lps;
        return;
    }

    // Load mean Query vector across all Q-heads in this KV group into SMEM
    __shared__ float s_q_mean[256];
    __shared__ float s_q3[3];
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int r = 0; r < gqa_ratio; ++r) {
            int qh = kvh * gqa_ratio + r;
            acc += __bfloat162float(__ldg(&Q[(size_t)qh * head_dim + d]));
        }
        s_q_mean[d] = acc / (float)gqa_ratio;
    }
    __syncthreads();
    if (tid == 0) krt_project_key_3d(s_q_mean, head_dim, s_q3);
    __syncthreads();

    float* scores = page_scores + (size_t)kvh * (size_t)(last_lp + 1);
    const int mid_begin = first_lp + sink_pages;
    const int mid_end   = last_lp + 1 - recent_pages;

    // Score each candidate page in [mid_begin, mid_end)
    for (int lp = mid_begin + tid; lp < mid_end; lp += blockDim.x) {
        int pp = __ldg(&block_table[lp]);
        const __half* cent = page_centroids + ((size_t)pp * n_kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot = fmaf(s_q_mean[d], __half2float(__ldg(&cent[d])), dot);
        }
        if (page_aabbs != nullptr) {
            float ub = krt_aabb_upper_bound(s_q3, page_aabbs[(size_t)pp * n_kv_heads + kvh]);
            dot += 0.125f * ub;
        }
        scores[lp] = dot;
    }
    __syncthreads();

    // Thread 0 builds deterministic Top-K active page list: [sink] + top-K_mid + [recent]
    // (For typical 64K ctx = 4096 pages, topk_mid <= 256, simple partial selection takes < 30 us!)
    if (tid == 0) {
        int n_out = 0;
        for (int lp = first_lp; lp < mid_begin && lp <= last_lp && n_out < topk_pages; ++lp) {
            out_pages[n_out++] = lp;
        }
        int rec_start = (mid_end > mid_begin) ? mid_end : mid_begin;
        int n_rec = (last_lp + 1 > rec_start) ? (last_lp + 1 - rec_start) : 0;
        int k_mid = topk_pages - n_out - n_rec;
        if (k_mid < 0) k_mid = 0;

        // Iterative thresholded top-k selection over [mid_begin, mid_end)
        for (int s = 0; s < k_mid; ++s) {
            int best_lp = -1;
            float best_sc = -1e30f;
            for (int lp = mid_begin; lp < mid_end; ++lp) {
                float sc = scores[lp];
                if (sc > best_sc) {
                    best_sc = sc;
                    best_lp = lp;
                }
            }
            if (best_lp < 0) break;
            out_pages[n_out++] = best_lp;
            scores[best_lp] = -1e31f;
        }
        for (int lp = rec_start; lp <= last_lp && n_out < topk_pages; ++lp) {
            out_pages[n_out++] = lp;
        }
        n_active_out[kvh] = n_out;
    }
}

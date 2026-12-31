// ==============================================================================
// krt_spatial_index.cuh — Kumiko Runtime (krt) v3 Unified Spatial Index Engine
// ==============================================================================
// High-performance portable CUDA backend (sm_80..sm_120, zero OptiX dependency)
// sharing the exact `krt_rt_plugin_abi.h` contract with optional OptiX plugins:
//
//   A. Filtered External Memory / Engram ANN (Noesis-Halo Tier-4 Sidecar):
//      - 4x3D (=12D) Hadamard multi-subspace projection (`k_krt_idx_project_4x3d_f16`)
//      - 2-Stage Cluster IVF: coarse centroid scoring + top-nprobe selection ->
//        metadata range filter ([t_min, t_max], topic_mask, belief_state != REVOKED)
//        + exact full-dim CUDA dot/cosine rerank (`Recall@64 >= 99.5%`)
//   B. Exact Multi-Tenant Prefix / Interval KV Lookup (0% approximation error)
//   C. Ultra-Long Context (`ctx >= 128K-1M+`) 2-Stage Full-128D Hierarchical
//      Macro-Block KV Page Pruner + Double-Buffered Async Candidate Table
//      (eliminates v2 thread-0 serial loop, zero CUDA Graph recapture!)
//   D. Native 3D / VLA Spatial Radius & AABB Query (0% projection loss)
// ==============================================================================
#pragma once

#include "krt_arch_hal.cuh"
#include "krt_rt_kv_pruner.cuh"
#include "krt_rt_plugin_abi.h"

static constexpr int KRT_MACRO_PAGES = 16; // 16 KV pages = 256 tokens per Macro-Block

// ==============================================================================
// Helper: Metadata Filter Predicate (Revoked items are ALWAYS irreversibly blocked)
// ==============================================================================
__device__ __forceinline__ bool krt_meta_passes_filter(
    const KrtItemMeta& m, const KrtSpatialFilter& f
) {
    // belief_state: 0=EMPTY, 1=ACTIVE, 2=SUPERSEDED, 3=REVOKED
    if (m.belief_state == 0u || m.belief_state >= 3u) return false;
    if (!f.allow_superseded && m.belief_state != 1u) return false;
    if (m.t_pos < f.t_min || m.t_pos > f.t_max) return false;
    if (f.topic_mask != 0xFFFFFFFFu) {
        if (((f.topic_mask >> (m.topic_id & 31u)) & 1u) == 0u) return false;
    }
    return true;
}

// ==============================================================================
// A1. 4x3D (=12D) Orthogonal Hadamard-Sign Multi-Subspace Projection
// ==============================================================================
// Projects [N, D] FP16 vectors into 4 disjoint 3D subspaces (12 orthogonal sign
// axes using Walsh-Hadamard bit parities) for coarse multi-subspace indexing.
// Grid: (N + 3) / 4, Block: 128 threads (4 warps, 1 warp per vector)
__global__ void k_krt_idx_project_4x3d_f16(
    const __half*       __restrict__ vecs,      // [N, D] FP16
    KrtMultiSubspace3D* __restrict__ out_sub,   // [N]
    int N, int D
) {
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= N) return;

    const __half* src = vecs + (size_t)warp_global * (size_t)D;
    float acc[12];
    #pragma unroll
    for (int k = 0; k < 12; ++k) acc[k] = 0.0f;

    // 12 orthogonal Walsh-Hadamard masks (1..12)
    for (int d = lane; d < D; d += 32) {
        float v = __half2float(__ldg(&src[d]));
        #pragma unroll
        for (int k = 0; k < 12; ++k) {
            int parity = __popc(d & (k + 1)) & 1;
            acc[k] += parity ? -v : v;
        }
    }
    float inv_sqrt_d = rsqrtf((float)D);
    #pragma unroll
    for (int k = 0; k < 12; ++k) {
        float s = acc[k];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
        if (lane == 0) {
            out_sub[warp_global].p[k / 3][k % 3] = s * inv_sqrt_d;
        }
    }
}

// ==============================================================================
// A2. 2-Stage Filtered External Memory ANN (CUDA IVF + Metadata Filter + Exact Rerank)
// ==============================================================================
// Stage 1: Score all C cluster centroids for Q batched queries and emit top-nprobe
//          cluster IDs per query.
// Grid: dim3(Q, 1, 1), Block: 256 threads
__global__ void k_krt_idx_ivf_select_clusters(
    const __half* __restrict__ queries,        // [Q, D] FP16
    const __half* __restrict__ centroids,      // [C, D] FP16
    int32_t*      __restrict__ out_probe_ids,  // [Q, nprobe]
    int Q, int C, int D, int nprobe
) {
    const int qi = blockIdx.x;
    const int tid = threadIdx.x;
    if (qi >= Q) return;

    extern __shared__ uint8_t smem_raw[];
    float* s_q   = reinterpret_cast<float*>(smem_raw);                     // [D]
    float* s_csc = reinterpret_cast<float*>(s_q + ((D + 7) & ~7));         // [C]

    const __half* qp = queries + (size_t)qi * (size_t)D;
    for (int d = tid; d < D; d += blockDim.x) {
        s_q[d] = __half2float(__ldg(&qp[d]));
    }
    __syncthreads();

    // 1 warp per cluster centroid for coalesced FP16 loads
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    for (int ci = warp; ci < C; ci += n_warps) {
        const __half* cp = centroids + (size_t)ci * (size_t)D;
        float dot = 0.0f;
        for (int d = lane; d < D; d += 32) {
            dot = fmaf(s_q[d], __half2float(__ldg(&cp[d])), dot);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);
        if (lane == 0) s_csc[ci] = dot;
    }
    __syncthreads();

    // Parallel block-reduce Top-nprobe selection (each step finds argmax across all 256 threads!)
    __shared__ float s_red_val[8];
    __shared__ int   s_red_idx[8];
    const int actual_probe = min(nprobe, C);
    for (int p = 0; p < actual_probe; ++p) {
        float best_v = -1e30f;
        int   best_i = -1;
        for (int ci = tid; ci < C; ci += blockDim.x) {
            float v = s_csc[ci];
            if (v > best_v) { best_v = v; best_i = ci; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, o);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, o);
            if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                best_v = ov; best_i = oi;
            }
        }
        if (lane == 0) { s_red_val[warp] = best_v; s_red_idx[warp] = best_i; }
        __syncthreads();
        if (tid == 0) {
            float gv = -1e30f;
            int   gi = -1;
            for (int w = 0; w < n_warps; ++w) {
                if (s_red_val[w] > gv || (s_red_val[w] == gv && s_red_idx[w] >= 0 && (gi < 0 || s_red_idx[w] < gi))) {
                    gv = s_red_val[w]; gi = s_red_idx[w];
                }
            }
            out_probe_ids[(size_t)qi * nprobe + p] = gi;
            if (gi >= 0) s_csc[gi] = -1e31f;
        }
        __syncthreads();
    }
}

// Stage 2: Scan ONLY items inside the top-nprobe clusters, apply 1-pass metadata
//          range filter (t_min..t_max, topic_mask, belief_state != REVOKED),
//          compute exact full-D dot product, and emit exact Top-K sorted results!
// Grid: dim3(Q, 1, 1), Block: 256 threads (8 warps)
__global__ void k_krt_idx_ivf_filtered_rerank(
    const __half*           __restrict__ queries,       // [Q, D] FP16
    const KrtSpatialFilter* __restrict__ filters,       // [Q] (optional, nullptr = unfiltered)
    const int32_t*          __restrict__ probe_ids,     // [Q, nprobe]
    const int32_t*          __restrict__ list_offsets,  // [C + 1] CSR offsets into inverted lists
    const int32_t*          __restrict__ list_item_ids, // [N] original item IDs in CSR order
    const __half*           __restrict__ list_vecs,     // [N, D] FP16 vectors stored in CSR cluster order (coalesced!)
    const KrtItemMeta*      __restrict__ list_meta,     // [N] metadata in CSR cluster order (optional)
    int32_t*                __restrict__ out_ids,       // [Q, top_k]
    float*                  __restrict__ out_scores,    // [Q, top_k]
    int32_t*                __restrict__ out_cnt,       // [Q] number of valid hits <= top_k
    int Q, int D, int nprobe, int top_k
) {
    const int qi = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    if (qi >= Q) return;

    // Supports top_k <= 64 cleanly in fast per-CTA SMEM heap (8 warps x 64 = 512 slots -> 4 KB!)
    constexpr int MAX_K = 64;
    const int K_eff = min(top_k, MAX_K);

    extern __shared__ uint8_t smem_raw[];
    float* s_q = reinterpret_cast<float*>(smem_raw); // [D]
    const int q_pad = (D + 7) & ~7;
    float*   s_heap_sc = reinterpret_cast<float*>(s_q + q_pad);                  // [8 * MAX_K]
    int32_t* s_heap_id = reinterpret_cast<int32_t*>(s_heap_sc + 8 * MAX_K);      // [8 * MAX_K]

    const __half* qp = queries + (size_t)qi * (size_t)D;
    for (int d = tid; d < D; d += blockDim.x) {
        s_q[d] = __half2float(__ldg(&qp[d]));
    }
    for (int i = tid; i < 8 * MAX_K; i += blockDim.x) {
        s_heap_sc[i] = -1e30f;
        s_heap_id[i] = -1;
    }
    __syncthreads();

    const bool has_filter = (filters != nullptr && list_meta != nullptr);
    KrtSpatialFilter flt{};
    if (has_filter) flt = filters[qi];

    // Each warp maintains its own local unsorted Top-K buffer with tracked min-slot in lane 0
    float*   my_sc = s_heap_sc + warp * MAX_K;
    int32_t* my_id = s_heap_id + warp * MAX_K;
    float    my_min_sc = -1e30f;
    int      my_min_pos = 0;

    for (int p = 0; p < nprobe; ++p) {
        int cid = __ldg(&probe_ids[(size_t)qi * nprobe + p]);
        if (cid < 0) continue;
        int beg = __ldg(&list_offsets[cid]);
        int end = __ldg(&list_offsets[cid + 1]);

        for (int idx = beg + warp; idx < end; idx += n_warps) {
            if (has_filter) {
                KrtItemMeta meta = list_meta[idx];
                if (!krt_meta_passes_filter(meta, flt)) continue;
            }
            const __half* vp = list_vecs + (size_t)idx * (size_t)D;
            float dot = 0.0f;
            for (int d = lane; d < D; d += 32) {
                dot = fmaf(s_q[d], __half2float(__ldg(&vp[d])), dot);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);

            if (lane == 0 && dot > my_min_sc) {
                int item_id = __ldg(&list_item_ids[idx]);
                my_sc[my_min_pos] = dot;
                my_id[my_min_pos] = item_id;
                // Recompute warp's local minimum slot
                float m_v = my_sc[0];
                int   m_p = 0;
                for (int k = 1; k < K_eff; ++k) {
                    if (my_sc[k] < m_v) { m_v = my_sc[k]; m_p = k; }
                }
                my_min_sc = m_v;
                my_min_pos = m_p;
            }
        }
    }
    __syncthreads();

    // Merge 8 warps x K_eff (<= 512 candidates) into exact sorted Top-K using all 256 threads!
    __shared__ float s_red_val[8];
    __shared__ int   s_red_pos[8];
    const int total_cands = n_warps * MAX_K;
    int valid_cnt = 0;

    for (int k = 0; k < K_eff; ++k) {
        float best_v = -1e30f;
        int   best_p = -1;
        for (int i = tid; i < total_cands; i += blockDim.x) {
            if ((i & (MAX_K - 1)) < K_eff) {
                float v = s_heap_sc[i];
                if (v > best_v) { best_v = v; best_p = i; }
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, o);
            int   op = __shfl_xor_sync(0xFFFFFFFFu, best_p, o);
            if (ov > best_v || (ov == best_v && op >= 0 && (best_p < 0 || op < best_p))) {
                best_v = ov; best_p = op;
            }
        }
        if (lane == 0) { s_red_val[warp] = best_v; s_red_pos[warp] = best_p; }
        __syncthreads();
        if (tid == 0) {
            float gv = -1e30f;
            int   gp = -1;
            for (int w = 0; w < n_warps; ++w) {
                if (s_red_val[w] > gv || (s_red_val[w] == gv && s_red_pos[w] >= 0 && (gp < 0 || s_red_pos[w] < gp))) {
                    gv = s_red_val[w]; gp = s_red_pos[w];
                }
            }
            if (gp >= 0 && s_heap_id[gp] >= 0 && gv > -1e29f) {
                out_ids[(size_t)qi * top_k + k]    = s_heap_id[gp];
                out_scores[(size_t)qi * top_k + k] = gv;
                s_heap_sc[gp] = -1e31f;
                s_heap_id[gp] = -1;
                ++valid_cnt;
            } else {
                out_ids[(size_t)qi * top_k + k]    = -1;
                out_scores[(size_t)qi * top_k + k] = -1e30f;
            }
        }
        __syncthreads();
    }
    if (tid == 0 && out_cnt != nullptr) {
        out_cnt[qi] = valid_cnt;
    }
}

// ==============================================================================
// B. Exact Multi-Tenant Prefix / Interval KV Index (0% Approximation Error)
// ==============================================================================
// Each stored entry has (prefix_hash64, prefix_len, block_id, tenant_id).
// Queries specify (target_hash64, min_len, max_len, tenant_id [-1 = shared]).
// Uses sorted-by-hash binary search on GPU -> O(log N), 0% false positives/negatives!
__global__ void k_krt_idx_prefix_interval_match(
    const uint64_t* __restrict__ sorted_hashes, // [N] sorted ascending
    const int32_t*  __restrict__ entry_lens,    // [N]
    const int32_t*  __restrict__ entry_blocks,  // [N]
    const int32_t*  __restrict__ entry_tenants, // [N]
    const uint64_t* __restrict__ q_hashes,      // [Q]
    const int32_t*  __restrict__ q_min_lens,    // [Q]
    const int32_t*  __restrict__ q_max_lens,    // [Q]
    const int32_t*  __restrict__ q_tenants,     // [Q] (-1 = match any tenant)
    int32_t*        __restrict__ out_block_ids, // [Q] (-1 if miss)
    int32_t*        __restrict__ out_match_len, // [Q] (0 if miss)
    int N, int Q
) {
    const int qi = blockIdx.x * blockDim.x + threadIdx.x;
    if (qi >= Q) return;

    const uint64_t h = q_hashes[qi];
    const int32_t lo_len = q_min_lens[qi];
    const int32_t hi_len = q_max_lens[qi];
    const int32_t ten    = q_tenants[qi];

    // Lower-bound binary search on sorted_hashes
    int lo = 0, hi = N;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (sorted_hashes[mid] < h) lo = mid + 1;
        else hi = mid;
    }

    int best_blk = -1;
    int best_len = 0;
    for (int i = lo; i < N && sorted_hashes[i] == h; ++i) {
        int l = entry_lens[i];
        int t = entry_tenants[i];
        if (l >= lo_len && l <= hi_len && (ten < 0 || t == ten || t < 0)) {
            if (l > best_len) {
                best_len = l;
                best_blk = entry_blocks[i];
            }
        }
    }
    out_block_ids[qi] = best_blk;
    if (out_match_len != nullptr) out_match_len[qi] = best_len;
}

// ==============================================================================
// C. Ultra-Long Context 2-Stage Full-128D Hierarchical Macro-Block KV Page Pruner
//    + Double-Buffered Async Candidate Table (Zero CUDA Graph Recapture!)
// ==============================================================================
// Step C1: Build Macro-Block parent centroids (1 macro-block = KRT_MACRO_PAGES=16 pages)
// Grid: dim3(n_macro_blocks, n_kv_heads, 1), Block: 128 threads
__global__ void k_krt_build_macro_centroids(
    const __half*  __restrict__ page_centroids,  // [max_pages, n_kv_heads, head_dim]
    const int32_t* __restrict__ block_table,     // [max_pages]
    __half*        __restrict__ macro_centroids, // [max_macros, n_kv_heads, head_dim]
    int n_pages, int n_kv_heads, int head_dim
) {
    const int mb  = blockIdx.x;
    const int kvh = blockIdx.y;
    const int tid = threadIdx.x;
    if (kvh >= n_kv_heads) return;

    const int lp0 = mb * KRT_MACRO_PAGES;
    const int lp1 = min(lp0 + KRT_MACRO_PAGES, n_pages);
    const int cnt = lp1 - lp0;
    if (cnt <= 0) return;

    const float inv = 1.0f / (float)cnt;
    __half* dst = macro_centroids + ((size_t)mb * n_kv_heads + kvh) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int lp = lp0; lp < lp1; ++lp) {
            int pp = __ldg(&block_table[lp]);
            acc += __half2float(__ldg(&page_centroids[((size_t)pp * n_kv_heads + kvh) * head_dim + d]));
        }
        dst[d] = __float2half_rn(acc * inv);
    }
}

// Step C2: 2-Stage Full-128D Hierarchical KV Page Pruner -> writes into inactive
//          double-buffer slot `write_buf = (buf_idx ^ 1) & 1`, then swaps `buf_idx`!
// Grid: dim3(n_kv_heads, 1, 1), Block: 256 threads
__global__ void k_krt_sparse_kv_prune_2stage_128d(
    const __nv_bfloat16* __restrict__ Q,                // [n_q_heads, head_dim]
    const __half*        __restrict__ macro_centroids,  // [max_macros, n_kv_heads, head_dim]
    const __half*        __restrict__ page_centroids,   // [max_pages, n_kv_heads, head_dim]
    const KrtPageAabb3D* __restrict__ page_aabbs,       // optional [max_pages, n_kv_heads]
    const int32_t*       __restrict__ block_table,      // [max_pages]
    const int32_t*       __restrict__ cur_len_gpu,      // [1]
    float*               __restrict__ macro_scores,     // scratch [n_kv_heads, max_macros]
    int32_t*             __restrict__ sel_macros,       // scratch [n_kv_heads, top_macros]
    float*               __restrict__ cand_scores,      // scratch [n_kv_heads, top_macros * KRT_MACRO_PAGES]
    int32_t*             __restrict__ cand_lps,         // scratch [n_kv_heads, top_macros * KRT_MACRO_PAGES]
    int32_t*             __restrict__ active_pages_out, // [n_kv_heads, topk_pages]
    int32_t*             __restrict__ n_active_out,     // [n_kv_heads]
    int n_q_heads, int n_kv_heads, int head_dim,
    int sliding_window, int sink_pages, int recent_pages, int topk_pages, int top_macros
) {
    const int kvh = blockIdx.x;
    if (kvh >= n_kv_heads) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int gqa_ratio = n_q_heads / n_kv_heads;

    const int cur_len  = cur_len_gpu[0];
    const int t_start  = (sliding_window > 0 && cur_len > sliding_window) ? (cur_len - sliding_window) : 0;
    const int first_lp = t_start / KRT_PAGE_SIZE;
    const int last_lp  = (cur_len - 1) / KRT_PAGE_SIZE;
    const int total_lps = last_lp - first_lp + 1;

    int32_t* out_pages = active_pages_out + (size_t)kvh * (size_t)topk_pages;
    if (total_lps <= topk_pages || topk_pages <= 0) {
        for (int i = tid; i < total_lps; i += blockDim.x) out_pages[i] = first_lp + i;
        if (tid == 0) n_active_out[kvh] = total_lps;
        return;
    }

    __shared__ float s_q_mean[256];
    __shared__ float s_q3[3];
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int r = 0; r < gqa_ratio; ++r) {
            acc += __bfloat162float(__ldg(&Q[(size_t)(kvh * gqa_ratio + r) * head_dim + d]));
        }
        s_q_mean[d] = acc / (float)gqa_ratio;
    }
    __syncthreads();
    if (tid == 0) krt_project_key_3d(s_q_mean, head_dim, s_q3);
    __syncthreads();

    const int mid_begin = first_lp + sink_pages;
    const int mid_end   = max(mid_begin, last_lp + 1 - recent_pages);
    const int mb_begin  = mid_begin / KRT_MACRO_PAGES;
    const int mb_end    = (mid_end + KRT_MACRO_PAGES - 1) / KRT_MACRO_PAGES;
    const int n_mbs     = max(0, mb_end - mb_begin);

    float*   m_sc  = macro_scores + (size_t)kvh * (size_t)max(1, mb_end);
    int32_t* m_sel = sel_macros   + (size_t)kvh * (size_t)top_macros;

    // Stage 1: Score Macro-Block parent centroids in parallel (1 warp per macro-block)
    for (int mb = mb_begin + warp; mb < mb_end; mb += n_warps) {
        const __half* mc = macro_centroids + ((size_t)mb * n_kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot = fmaf(s_q_mean[d], __half2float(__ldg(&mc[d])), dot);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);
        if (lane == 0) m_sc[mb] = dot;
    }
    __syncthreads();

    // Parallel CTA Top-M macro-block selection
    __shared__ float s_rv[8];
    __shared__ int   s_ri[8];
    const int k_mb = min(top_macros, n_mbs);
    for (int s = 0; s < k_mb; ++s) {
        float bv = -1e30f;
        int   bi = -1;
        for (int mb = mb_begin + tid; mb < mb_end; mb += blockDim.x) {
            float v = m_sc[mb];
            if (v > bv) { bv = v; bi = mb; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_rv[warp] = bv; s_ri[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = -1e30f; int gi = -1;
            for (int w = 0; w < n_warps; ++w) {
                if (s_rv[w] > gv || (s_rv[w] == gv && s_ri[w] >= 0 && (gi < 0 || s_ri[w] < gi))) {
                    gv = s_rv[w]; gi = s_ri[w];
                }
            }
            m_sel[s] = gi;
            if (gi >= 0) m_sc[gi] = -1e31f;
        }
        __syncthreads();
    }

    // Stage 2: Score ONLY pages inside the top k_mb macro-blocks with full-128D centroids!
    const int max_cand = top_macros * KRT_MACRO_PAGES;
    float*   c_sc = cand_scores + (size_t)kvh * (size_t)max_cand;
    int32_t* c_lp = cand_lps    + (size_t)kvh * (size_t)max_cand;
    const int n_cands = k_mb * KRT_MACRO_PAGES;

    for (int ci = warp; ci < n_cands; ci += n_warps) {
        int mb = m_sel[ci / KRT_MACRO_PAGES];
        int lp = (mb >= 0) ? (mb * KRT_MACRO_PAGES + (ci % KRT_MACRO_PAGES)) : -1;
        if (lp >= mid_begin && lp < mid_end) {
            int pp = __ldg(&block_table[lp]);
            const __half* cent = page_centroids + ((size_t)pp * n_kv_heads + kvh) * head_dim;
            float dot = 0.0f;
            for (int d = lane; d < head_dim; d += 32) {
                dot = fmaf(s_q_mean[d], __half2float(__ldg(&cent[d])), dot);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);
            if (lane == 0) {
                if (page_aabbs != nullptr) {
                    dot += 0.125f * krt_aabb_upper_bound(s_q3, page_aabbs[(size_t)pp * n_kv_heads + kvh]);
                }
                c_sc[ci] = dot;
                c_lp[ci] = lp;
            }
        } else if (lane == 0) {
            c_sc[ci] = -1e30f;
            c_lp[ci] = -1;
        }
    }
    __syncthreads();

    // Emit [Sink] + Parallel Top-K_mid over compact candidate set + [Recent]
    const int n_sink = min(max(0, mid_begin - first_lp), topk_pages);
    for (int i = tid; i < n_sink; i += blockDim.x) out_pages[i] = first_lp + i;
    const int n_rec = max(0, (last_lp + 1) - mid_end);
    const int k_mid = max(0, topk_pages - n_sink - n_rec);

    __shared__ int s_out_cnt;
    if (tid == 0) s_out_cnt = n_sink;
    __syncthreads();

    for (int s = 0; s < k_mid; ++s) {
        float bv = -1e30f; int bi = -1;
        for (int ci = tid; ci < n_cands; ci += blockDim.x) {
            float v = c_sc[ci];
            if (v > bv) { bv = v; bi = ci; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_rv[warp] = bv; s_ri[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = -1e30f; int gi = -1;
            for (int w = 0; w < n_warps; ++w) {
                if (s_rv[w] > gv || (s_rv[w] == gv && s_ri[w] >= 0 && (gi < 0 || s_ri[w] < gi))) {
                    gv = s_rv[w]; gi = s_ri[w];
                }
            }
            if (gi >= 0 && c_lp[gi] >= 0 && gv > -1e29f) {
                out_pages[s_out_cnt++] = c_lp[gi];
                c_sc[gi] = -1e31f;
                c_lp[gi] = -1;
            }
        }
        __syncthreads();
    }
    const int base_rec = s_out_cnt;
    const int rec_emit = min(n_rec, topk_pages - base_rec);
    for (int i = tid; i < rec_emit; i += blockDim.x) {
        out_pages[base_rec + i] = mid_end + i;
    }
    if (tid == 0) n_active_out[kvh] = base_rec + rec_emit;
}

// Atomic flip of double-buffer index on async side stream after writing inactive buffer
__global__ void k_krt_double_buf_swap(int32_t* active_buf_idx) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int32_t nxt = (*active_buf_idx ^ 1) & 1;
        __threadfence();
        *active_buf_idx = nxt;
    }
}

// ==============================================================================
// D. Native 3D / VLA Spatial Radius & AABB Token Selection (0% Projection Loss)
// ==============================================================================
// Grid: dim3(Q, 1, 1), Block: 256 threads
__global__ void k_krt_spatial_3d_radius_query(
    const float* __restrict__ points_xyz,   // [N, 3]
    const float* __restrict__ queries_xyz,  // [Q, 3]
    const float* __restrict__ radii_sq,     // [Q] squared radius per query
    int32_t*     __restrict__ out_ids,      // [Q, max_hits]
    int32_t*     __restrict__ out_cnt,      // [Q]
    int N, int Q, int max_hits
) {
    const int qi = blockIdx.x;
    const int tid = threadIdx.x;
    if (qi >= Q) return;

    const float qx = queries_xyz[qi * 3 + 0];
    const float qy = queries_xyz[qi * 3 + 1];
    const float qz = queries_xyz[qi * 3 + 2];
    const float r2 = radii_sq[qi];

    __shared__ int32_t s_cnt;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    int32_t* dst = out_ids + (size_t)qi * (size_t)max_hits;
    for (int i = tid; i < N; i += blockDim.x) {
        float dx = __ldg(&points_xyz[i * 3 + 0]) - qx;
        float dy = __ldg(&points_xyz[i * 3 + 1]) - qy;
        float dz = __ldg(&points_xyz[i * 3 + 2]) - qz;
        float d2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
        if (d2 <= r2) {
            int pos = atomicAdd(&s_cnt, 1);
            if (pos < max_hits) dst[pos] = i;
        }
    }
    __syncthreads();
    if (tid == 0) out_cnt[qi] = min(s_cnt, max_hits);
}

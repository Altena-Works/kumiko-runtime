// ==============================================================================
// krt_rt_plugin_abi.h — Kumiko Runtime (krt) v3 Optional OptiX RT-Core Plugin ABI
// ==============================================================================
// Clean pure-C dynamic plugin boundary so core `krt_cuda.{dll,so}` has ZERO
// compile-time dependency on the NVIDIA OptiX SDK and runs identically on
// RTX GPUs (with or without OptiX) and datacenter GPUs (A100/H100/B200).
//
// Design invariants (5 Necessary Conditions for RT Core):
//   1. High read/write ratio (static Tier-4 memory or macro-block updates)
//   2. Strictly executed on an Async Side Stream OUTSIDE M=1 Decode CUDA Graphs
//   3. Multi-Ray batched queries (amortizes optixLaunch overhead)
//   4. Multi-Subspace 4x3D (=12D) + metadata range filter + exact CUDA rerank
//   5. Kill-First Gate RT-0: enabled only where >= 2.0x faster than CUDA IVF
//      at Recall@64 >= 99.0%
// ==============================================================================
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KRT_RT_PLUGIN_ABI_VERSION 300

typedef enum KrtSpatialBackend {
    KRT_SPATIAL_BACKEND_CUDA_IVF_2STAGE = 0, // Portable default (sm_80..sm_120)
    KRT_SPATIAL_BACKEND_OPTIX_BVH_AABB  = 1, // Optional Ada/Blackwell RT-Core AABB BVH
    KRT_SPATIAL_BACKEND_OPTIX_BVH_LSS   = 2, // Optional Blackwell 4th-gen RT-Core LSS BVH
} KrtSpatialBackend;

typedef enum KrtSpatialPrimitiveMode {
    KRT_PRIM_MULTI_SUBSPACE_4X3D = 0, // 4x 3D AABBs (12D) + metadata range
    KRT_PRIM_INTERVAL_EXACT      = 1, // Exact 64-bit prefix/interval matching
    KRT_PRIM_NATIVE_3D_VLA       = 2, // Native 3D (x,y,z) point-cloud / VLA
} KrtSpatialPrimitiveMode;

// Compact 4x3D (12D) projected subspace coordinates per item (48 bytes)
typedef struct KrtMultiSubspace3D {
    float p[4][3];
} KrtMultiSubspace3D;

// Compact per-item metadata for 1-pass filtered ANN (aligned 16 bytes)
typedef struct KrtItemMeta {
    int64_t  t_pos;        // logical timestamp / token position
    uint32_t topic_id;     // topic / tenant / bucket ID (0..31 for bitmask, or exact)
    uint32_t belief_state; // 0=EMPTY, 1=ACTIVE, 2=SUPERSEDED, 3=REVOKED
} KrtItemMeta;

// Query-time metadata range filter (aligned 32 bytes)
typedef struct KrtSpatialFilter {
    int64_t  t_min;             // inclusive minimum t_pos (INT64_MIN = unbounded)
    int64_t  t_max;             // inclusive maximum t_pos (INT64_MAX = unbounded)
    uint32_t topic_mask;        // bitmask over topic_id % 32 (0xFFFFFFFFu = all topics)
    uint32_t allow_superseded;  // 0 = ACTIVE only (1), 1 = ACTIVE(1) or SUPERSEDED(2); REVOKED(3) ALWAYS blocked!
    float    radius_sq;         // optional squared radius for native 3D / LSS queries (<=0 disables)
    uint32_t reserved;
} KrtSpatialFilter;

// Dynamic plugin function table exported by optional `krt_rt_index.{dll,so}`
typedef struct KrtRtPluginV3 {
    uint32_t abi_version;
    uint32_t backend_kind; // KrtSpatialBackend

    void* (*create)(int32_t max_items, int32_t n_subspaces_3d, int32_t primitive_mode);
    void  (*destroy)(void* handle);

    // Build or refit BVH on async side_stream (call on document load / macro-block seal only)
    int32_t (*build_or_refit)(
        void*                     handle,
        const KrtMultiSubspace3D* d_subspaces,
        const KrtItemMeta*        d_meta,
        int32_t                   n_items,
        void*                     side_stream);

    // Batched multi-ray coarse candidate query on side_stream (zero sync with main decode stream)
    int32_t (*query_batch)(
        void*                     handle,
        const KrtMultiSubspace3D* d_queries,
        const KrtSpatialFilter*   d_filters,
        int32_t                   n_queries,
        int32_t                   cand_cap,
        int32_t*                  d_out_cand_ids, // [n_queries, cand_cap]
        int32_t*                  d_out_cand_cnt, // [n_queries]
        void*                     side_stream);
} KrtRtPluginV3;

// Entry point symbol exported by `krt_rt_index.{dll,so}`:
//   KRT_EXPORT int32_t krt_rt_plugin_query_v3(KrtRtPluginV3* out_table);
typedef int32_t (*KrtRtPluginQueryFn)(KrtRtPluginV3* out_table);

#ifdef __cplusplus
}
#endif

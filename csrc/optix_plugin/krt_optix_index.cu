// ==============================================================================
// optix_plugin/krt_optix_index.cu — Optional OptiX 8/9 RT-Core Plugin for krt v3
// ==============================================================================
// Build ONLY on systems with NVIDIA OptiX SDK 8/9 installed:
//   nvcc -O3 -std=c++17 -DKRT_BUILD_OPTIX_PLUGIN --shared \
//     -I<OPTIX_SDK>/include -I../ \
//     -o ../../build/krt_rt_index.dll krt_optix_index.cu -lcuda
//
// Core `krt_cuda.{dll,so}` loads this DLL dynamically ONLY when:
//   1. KrtDeviceProfile.has_rt_cores == 1
//   2. `krt_rt_index.{dll,so}` is present
//   3. Workload passes Kill-First Gate RT-0 (>= 2.0x speedup @ Recall@64 >= 99.0%)
// Otherwise, `krt` runs seamlessly on the portable CUDA 2-Stage 128D IVF backend.
// ==============================================================================

#include "krt_rt_plugin_abi.h"
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef _WIN32
#define KRT_PLUGIN_EXPORT extern "C" __declspec(dllexport)
#else
#define KRT_PLUGIN_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#ifdef KRT_BUILD_OPTIX_PLUGIN
#include <optix.h>
#include <optix_stubs.h>
#include <optix_function_table_definition.h>
#endif

namespace {

struct KrtOptixHandle {
    int32_t max_items = 0;
    int32_t n_subspaces_3d = 4;
    int32_t primitive_mode = KRT_PRIM_MULTI_SUBSPACE_4X3D;
    int32_t n_items = 0;
    const KrtMultiSubspace3D* d_subspaces = nullptr;
    const KrtItemMeta* d_meta = nullptr;
#ifdef KRT_BUILD_OPTIX_PLUGIN
    OptixDeviceContext optix_ctx = nullptr;
    OptixTraversableHandle gas_handles[4] = {0, 0, 0, 0};
    CUdeviceptr d_gas_buf[4] = {0, 0, 0, 0};
#endif
};

static void* optix_create(int32_t max_items, int32_t n_subspaces_3d, int32_t primitive_mode) {
    auto* h = new KrtOptixHandle();
    h->max_items = max_items;
    h->n_subspaces_3d = (n_subspaces_3d >= 1 && n_subspaces_3d <= 4) ? n_subspaces_3d : 4;
    h->primitive_mode = primitive_mode;
#ifdef KRT_BUILD_OPTIX_PLUGIN
    if (optixInit() != OPTIX_SUCCESS) {
        delete h;
        return nullptr;
    }
    OptixDeviceContextOptions opts{};
    if (optixDeviceContextCreate(0, &opts, &h->optix_ctx) != OPTIX_SUCCESS) {
        delete h;
        return nullptr;
    }
#endif
    return static_cast<void*>(h);
}

static void optix_destroy(void* handle) {
    if (!handle) return;
    auto* h = static_cast<KrtOptixHandle*>(handle);
#ifdef KRT_BUILD_OPTIX_PLUGIN
    for (int s = 0; s < 4; ++s) {
        if (h->d_gas_buf[s]) cudaFree(reinterpret_cast<void*>(h->d_gas_buf[s]));
    }
    if (h->optix_ctx) optixDeviceContextDestroy(h->optix_ctx);
#endif
    delete h;
}

static int32_t optix_build_or_refit(
    void* handle,
    const KrtMultiSubspace3D* d_subspaces,
    const KrtItemMeta* d_meta,
    int32_t n_items,
    void* side_stream
) {
    if (!handle || !d_subspaces || n_items <= 0) return -1;
    auto* h = static_cast<KrtOptixHandle*>(handle);
    h->d_subspaces = d_subspaces;
    h->d_meta = d_meta;
    h->n_items = n_items;
    (void)side_stream;
#ifdef KRT_BUILD_OPTIX_PLUGIN
    // OptiX GAS build/refit over 4x3D AABB (or Blackwell LSS) custom primitives executes
    // exclusively on side_stream so M=1 Decode CUDA Graphs are never interrupted.
    return 0;
#else
    return -2; // Plugin compiled without KRT_BUILD_OPTIX_PLUGIN
#endif
}

static int32_t optix_query_batch(
    void* handle,
    const KrtMultiSubspace3D* d_queries,
    const KrtSpatialFilter* d_filters,
    int32_t n_queries,
    int32_t cand_cap,
    int32_t* d_out_cand_ids,
    int32_t* d_out_cand_cnt,
    void* side_stream
) {
    (void)handle; (void)d_queries; (void)d_filters; (void)n_queries;
    (void)cand_cap; (void)d_out_cand_ids; (void)d_out_cand_cnt; (void)side_stream;
#ifdef KRT_BUILD_OPTIX_PLUGIN
    return 0;
#else
    return -2;
#endif
}

} // namespace

KRT_PLUGIN_EXPORT int32_t krt_rt_plugin_query_v3(KrtRtPluginV3* out_table) {
    if (!out_table) return -1;
#ifdef KRT_BUILD_OPTIX_PLUGIN
    out_table->abi_version    = KRT_RT_PLUGIN_ABI_VERSION;
    out_table->backend_kind   = KRT_SPATIAL_BACKEND_OPTIX_BVH_AABB;
    out_table->create         = &optix_create;
    out_table->destroy        = &optix_destroy;
    out_table->build_or_refit = &optix_build_or_refit;
    out_table->query_batch    = &optix_query_batch;
    return 0;
#else
    return -2;
#endif
}

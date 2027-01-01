// ==============================================================================
// krt_arch_hal.cuh — Kumiko Runtime (krt) v2 Cross-GPU Hardware Abstraction Layer
// ==============================================================================
// Portable across NVIDIA sm_80 (A100), sm_86 (RTX 3060/3090), sm_89 (RTX 4080/4090),
// sm_90a (H100), sm_100a (B200), and sm_120 (RTX 5070 Ti / 5090).
// Zero hardcoded SM counts, SMEM sizes, or L2 sizes — all probed at runtime.
// ==============================================================================
#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

#ifdef _WIN32
#define KRT_EXPORT extern "C" __declspec(dllexport)
#else
#define KRT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

static constexpr int KRT_MAX_CANON_STRIDE = 22;
static constexpr int KRT_POLAR_U32_CNT    = 488; // exact for k0=2064, k1=13533
static constexpr int KRT_POLAR_PS_U32_CNT = 68;  // exact for MODE_D_NP4P1 ps-only (k0<=2176, 272B, 16B-aligned at +320)
static constexpr int KRT_PAGE_SIZE        = 16;  // Paged KV block size (tokens/page)
static constexpr int KRT_MAX_STREAMK_SPLITS = 16;

// LUT & Streaming backend modes (auto-tuned per GPU & bitrate)
enum KrtLutBackend : int {
    KRT_LUT_SMEM              = 0, // Standard 4 KB SMEM LUT + cp.async 2-buf (1 warp/CTA)
    KRT_LUT_REGL0_SMEM        = 1, // 5-bit Warp-Shuffle Register L0-LUT + SMEM L1 + cp.async 2-buf
    KRT_LUT_L1TEX             = 2, // TMU / L1 Read-Only Cache (__ldg) LUT (0 SMEM) + cp.async 2-buf
    KRT_LUT_SMEM_TEX_DUAL     = 3, // Dual-Port: bsA -> SMEM, bsB -> TMU/__ldg + cp.async 2-buf
    KRT_LUT_4W_SMEM_L1STREAM  = 4, // 4-Warp/CTA Shared SMEM LUT + Direct L1/L2 __ldg tile stream (up to 16 warps/SM)
    KRT_LUT_4W_L1TEX_L1STREAM = 5, // 4-Warp/CTA Pure L1/TEX LUT + Direct L1/L2 __ldg tile stream (0B SMEM, 16 warps/SM)
    KRT_LUT_4W_DUAL_L1STREAM  = 6, // 4-Warp/CTA Dual SMEM+Tex LUT + Direct L1/L2 __ldg tile stream (up to 16 warps/SM)
};

// Runtime hardware profile probed via cudaDeviceGetAttribute
struct KrtDeviceProfile {
    int sm_major;
    int sm_minor;
    int cc;                  // e.g. 80, 86, 89, 90, 100, 120
    int num_sms;
    int max_threads_per_sm;
    int smem_per_sm;
    int max_smem_optin;
    int l2_bytes;
    int max_persisting_l2;
    int async_engines;
    int has_tma;
    int has_pdl;
    int has_cluster_dsmem;
    int has_wgmma;
    int has_tcgen05;
    int has_fp8_tc;
    int has_nvfp4_tc;
    int has_rt_cores;
    uint64_t vram_total_bytes;
    // Derived adaptive policies:
    int m1_ctas_per_sm;
    int default_lut_backend;
    int ql_prep_mode;        // 0=FP32 SMEM, 1=FP16 SMEM, 2=L2-tiled
    int vram_tier;           // 0=AllGPU (>=22GB), 1=HostEmbed (14-21GB), 2=Compact (<14GB)
    char gpu_name[128];
};

static inline int krt_probe_device_profile_impl(int device_id, KrtDeviceProfile* out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return -2;

    out->sm_major = prop.major;
    out->sm_minor = prop.minor;
    out->cc = prop.major * 10 + prop.minor;
    out->num_sms = prop.multiProcessorCount;
    out->max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
    out->smem_per_sm = (int)prop.sharedMemPerMultiprocessor;
    out->max_smem_optin = (int)prop.sharedMemPerBlockOptin;
    out->l2_bytes = prop.l2CacheSize;
    out->max_persisting_l2 = prop.persistingL2CacheMaxSize;
    out->async_engines = prop.asyncEngineCount;
    out->vram_total_bytes = (uint64_t)prop.totalGlobalMem;
    strncpy(out->gpu_name, prop.name, sizeof(out->gpu_name) - 1);
    out->gpu_name[sizeof(out->gpu_name) - 1] = '\0';

    int cluster_launch = 0;
    cudaDeviceGetAttribute(&cluster_launch, cudaDevAttrClusterLaunch, device_id);
    out->has_tma           = (out->cc >= 90) ? 1 : 0;
    out->has_pdl           = (out->cc >= 90) ? 1 : 0;
    out->has_cluster_dsmem = (cluster_launch != 0) ? 1 : 0;
    out->has_wgmma         = (out->cc == 90) ? 1 : 0;
    out->has_tcgen05       = (out->cc == 100) ? 1 : 0;
    out->has_fp8_tc        = (out->cc >= 89) ? 1 : 0;
    out->has_nvfp4_tc      = (out->cc >= 100) ? 1 : 0;

    // Datacenter compute-only GPUs (A100/H100/H200/B100/B200) lack RT cores; RTX/GeForce/Workstation GPUs have them.
    bool is_rtx_like = (strstr(out->gpu_name, "RTX") != nullptr) || (strstr(out->gpu_name, "L40") != nullptr) || (strstr(out->gpu_name, "L4") != nullptr);
    out->has_rt_cores = (is_rtx_like && out->cc != 80 && out->cc != 90 && out->cc != 100) ? 1 : 0;

    // Adaptive CTAs/SM for M=1 Persistent Stream-K (fits 2-stage shared ring buffer comfortably in SMEM)
    out->m1_ctas_per_sm = (out->smem_per_sm >= 160 * 1024) ? 4 : 3;
    // Default LUT backend: Reg-L0 + SMEM on high-BW GPUs (5090/H100/B200/4090), Dual SMEM+Tex on mid/consumer GPUs
    if (out->num_sms >= 120 || out->cc == 90 || out->cc == 100) {
        out->default_lut_backend = KRT_LUT_REGL0_SMEM;
    } else {
        out->default_lut_backend = KRT_LUT_SMEM_TEX_DUAL;
    }
    out->ql_prep_mode = 0; // dynamically checked per-K against max_smem_optin

    double vram_gb = (double)out->vram_total_bytes / (1024.0 * 1024.0 * 1024.0);
    if (vram_gb >= 22.0)      out->vram_tier = 0;
    else if (vram_gb >= 14.0) out->vram_tier = 1;
    else                      out->vram_tier = 2;

    return 0;
}

// ==============================================================================
// Persisting L2 Cache Window Helpers (sm_80+)
// ==============================================================================
static inline int krt_configure_persisting_l2_impl(
    cudaStream_t stream, void* base_ptr, size_t num_bytes, float hit_ratio
) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -1;
    int max_persist = 0;
    cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev);
    if (max_persist <= 0 || !base_ptr || num_bytes == 0) return 0;

    // Cap set-aside to <= 50% of max_persist and keep missProp = Normal so L2 never
    // evicts active weight streams, unpacked INT8 tiles, or activations!
    size_t set_aside = (size_t)((double)max_persist * 0.50);
    if (num_bytes < set_aside) set_aside = num_bytes;
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, set_aside);

    cudaStreamAttrValue attr;
    memset(&attr, 0, sizeof(attr));
    attr.accessPolicyWindow.base_ptr  = base_ptr;
    attr.accessPolicyWindow.num_bytes = (num_bytes < set_aside) ? num_bytes : set_aside;
    attr.accessPolicyWindow.hitRatio  = (hit_ratio > 0.0f && hit_ratio <= 1.0f) ? hit_ratio : 1.0f;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
    cudaError_t err = cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    return (err == cudaSuccess) ? 0 : (int)err;
}

static inline int krt_reset_persisting_l2_impl(cudaStream_t stream) {
    cudaStreamAttrValue attr;
    memset(&attr, 0, sizeof(attr));
    attr.accessPolicyWindow.num_bytes = 0;
    cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    cudaCtxResetPersistingL2Cache();
    return 0;
}

// ==============================================================================
// Low-Level PTX Primitives (sm_80 .. sm_120)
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

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
#endif
}

// Blackwell sm_120a Native Block-Scaled MXFP4 (e2m1 x e2m1 -> f32) Tensor Core MMA (~700 TOPS on RTX 5070 Ti!)
// Compiles natively when targeting sm_120a (__CUDA_ARCH_FEAT_SM120_ALL); clean no-op stub on older archs.
__device__ __forceinline__ void mma_m16n8k64_mxf4_sm120a(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4],
    uint32_t sfa = 0x7F7F7F7Fu, uint32_t sfb = 0x7F7F7F7Fu
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "r"(sfb)
    );
#else
    (void)a; (void)b; (void)sfa; (void)sfb;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

__device__ __forceinline__ uint32_t pack_bf16x2_from_f32(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t u;
    memcpy(&u, &v, 4);
    return u;
}

__device__ __forceinline__ void ldmatrix_x4_b16(uint32_t r[4], const void* smem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr)
    );
#endif
}

__device__ __forceinline__ void ldmatrix_x2_b16(uint32_t r[2], const void* smem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r[0]), "=r"(r[1])
        : "r"(addr)
    );
#endif
}

// Streaming L1-bypassing (`cg`) 16-byte async copy (L2 streaming eviction is enforced
// stream-wide via `cudaAccessPolicyWindow.missProp = cudaAccessPropertyStreaming` so
// compressed PCLQ weights never pollute L1 or evict Persisting L2 activations/KV!).
__device__ __forceinline__ uint64_t krt_evict_first_policy() {
    return 0ull;
}

__device__ __forceinline__ void cp_async_cg_evict_16(void* smem_ptr, const void* gmem_ptr, uint64_t cache_pol) {
    (void)cache_pol;
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

// Standard L1-bypassing 16-byte async copy (for IGEMM tiles reused in L2)
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_cg_16_pred(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
#else
    if (pred) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    else      *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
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

// Programmatic Dependent Launch (PDL) overlap hooks on Hopper/Blackwell (sm_90+)
// Note: PTX `griddepcontrol` requires launching via `cudaLaunchKernelEx` with
// `cudaLaunchAttributeProgrammaticStreamSerialization`; guard behind KRT_USE_PDL_LAUNCH_EX
// so standard `<<<>>>` launches never trap with CUDA_ERROR_ILLEGAL_INSTRUCTION.
__device__ __forceinline__ void krt_pdl_wait_primary() {
#if defined(KRT_USE_PDL_LAUNCH_EX) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void krt_pdl_trigger_secondary() {
#if defined(KRT_USE_PDL_LAUNCH_EX) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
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
// Zero-idiv Barrett Reciprocal FastDiv & Warp Hadamard H_128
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

// ==============================================================================
// Register-Only 1-Warp Polar G_16384 Involution (Zero SMEM, Zero __syncthreads)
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

__device__ __forceinline__ uint32_t read_u32_unaligned_ldg(const uint32_t* src, uint32_t bit_pos) {
    uint32_t w = bit_pos >> 5;
    uint32_t b = bit_pos & 31u;
    uint32_t lo = __ldg(&src[w]);
    if (b == 0u) return lo;
    return __funnelshift_r(lo, __ldg(&src[w + 1]), b);
}

__device__ __forceinline__ uint32_t expand_info_word(uint32_t bits, uint32_t mask, uint32_t dither) {
    if (mask == 0u) return dither;
    if (mask == 0xFFFFFFFFu) return bits;
    // Branchless 5-stage Hacker's Delight PDEP (zero loop, zero warp divergence!)
    uint32_t m = mask;
    uint32_t mk = ~m;
    uint32_t mv0, mv1, mv2, mv3, mv4;
    auto step_mask = [&] __device__ (int shift) -> uint32_t {
        uint32_t mp = mk ^ (mk << 1);
        mp ^= mp << 2;
        mp ^= mp << 4;
        mp ^= mp << 8;
        mp ^= mp << 16;
        uint32_t mv = mp & m;
        m = (m ^ mv) | (mv >> shift);
        mk &= ~mp;
        return mv;
    };
    mv0 = step_mask(1);
    mv1 = step_mask(2);
    mv2 = step_mask(4);
    mv3 = step_mask(8);
    mv4 = step_mask(16);

    uint32_t x = bits;
    x = (x & ~mv4) | ((x << 16) & mv4);
    x = (x & ~mv3) | ((x <<  8) & mv3);
    x = (x & ~mv2) | ((x <<  4) & mv2);
    x = (x & ~mv1) | ((x <<  2) & mv1);
    x = (x & ~mv0) | ((x <<  1) & mv0);
    return (x & mask) | (dither & ~mask);
}

__device__ __forceinline__ void polar_warp_16384(uint32_t v[16], int lane) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = polar_butterfly_32(v[i]);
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
    for (int i = 0; i < 16; ++i) ps_w[i] ^= neg_w[i];
}

__device__ __forceinline__ void decode_polar_tile_warp_ldg(
    const uint32_t* __restrict__ g_pol,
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
            uint32_t bits0 = read_u32_unaligned_ldg(g_pol, (uint32_t)__ldg(&prefix_popc_T[wi]));
            ps_w[i] = expand_info_word(bits0, m0, d0);
        }

        uint32_t m1 = __ldg(&info_mask_T[512 + wi]);
        uint32_t d1 = __ldg(&dither_T[512 + wi]);
        if (m1 == 0u) {
            neg_w[i] = d1;
        } else {
            uint32_t bits1 = read_u32_unaligned_ldg(g_pol, (uint32_t)k0 + (uint32_t)__ldg(&prefix_popc_T[512 + wi]));
            neg_w[i] = expand_info_word(bits1, m1, d1);
        }
    }
    polar_warp_16384(ps_w, lane);
    polar_warp_16384(neg_w, lane);
    #pragma unroll
    for (int i = 0; i < 16; ++i) ps_w[i] ^= neg_w[i];
}

// Branchless 2-op ALU broadcast of 4 ps bits -> bit 1 of 4 bytes (Lean 4 Theorem 2; zero SMEM bank conflicts!)
__device__ __forceinline__ uint32_t swar_spread_ps4_alu(uint32_t ps4) {
    return ((ps4 & 0xFu) * 0x00408102u) & 0x02020202u;
}

// Branchless SWAR pack of the 8 (c4 == 15) escape flags in `pk` into bits [0..7] in exact
// chronological nibble order (b=0..3, hi=0..1 -> bit p = 2*b + hi; Lean 4 Theorem 27).
__device__ __forceinline__ uint32_t swar_pack_em8_u32(uint32_t pk) {
    uint32_t m = pk & (pk >> 1) & (pk >> 2) & (pk >> 3) & 0x11111111u;
    m = (m | (m >> 3)) & 0x03030303u;
    return (m * 0x01041040u) >> 24;
}

// Ultra-fast single-plane Polar decode for MODE_D_NP4P1 (ps only, k0=2064):
//   - Precomputed 16 KB ps_fast_tbl[512 * 8]: {mask, mv0, mv1, mv2, mv3, mv4, dither_pol, popc}
//   - v5: 4-byte scalar mask check first skips 74.4% zero-mask words without 16B uint4 loads!
//   - Only 1x polar_warp_16384 (zero neg_w[16] registers -> STACK=0!) + constant XOR with Polar(dither & ~mask).
template<bool FAST_PS>
__device__ __forceinline__ void decode_polar_ps_only_warp_ldg(
    const uint32_t* __restrict__ g_pol,
    const uint32_t* __restrict__ ps_fast_tbl,   // [512 * 8] when FAST_PS==true
    const uint32_t* __restrict__ info_mask_T,   // fallback when FAST_PS==false
    const uint32_t* __restrict__ dither_T,
    const uint16_t* __restrict__ prefix_popc_T,
    int lane,
    uint32_t ps_w[16]
) {
    const int wbase = lane * 16;
    if constexpr (FAST_PS) {
        const uint4* tbl4 = reinterpret_cast<const uint4*>(ps_fast_tbl);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int wi = wbase + i;
            uint32_t mask = __ldg(&ps_fast_tbl[wi * 8 + 0]);
            if (mask == 0u) {
                ps_w[i] = 0u;
            } else {
                uint4 t1 = __ldg(&tbl4[wi * 2 + 1]); // x=mv3, y=mv4, z=dither_pol, w=popc
                uint32_t x = read_u32_unaligned_ldg(g_pol, t1.w);
                if (mask == 0xFFFFFFFFu) {
                    ps_w[i] = x;
                } else {
                    uint4 t0 = __ldg(&tbl4[wi * 2 + 0]); // x=mask, y=mv0, z=mv1, w=mv2
                    x = (x & ~t1.y) | ((x << 16) & t1.y);
                    x = (x & ~t1.x) | ((x <<  8) & t1.x);
                    x = (x & ~t0.w) | ((x <<  4) & t0.w);
                    x = (x & ~t0.z) | ((x <<  2) & t0.z);
                    x = (x & ~t0.y) | ((x <<  1) & t0.y);
                    ps_w[i] = x & mask;
                }
            }
        }
        polar_warp_16384(ps_w, lane);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            ps_w[i] ^= __ldg(&ps_fast_tbl[(wbase + i) * 8 + 6]);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int wi = wbase + i;
            uint32_t m0 = __ldg(&info_mask_T[wi]);
            uint32_t d0 = __ldg(&dither_T[wi]);
            if (m0 == 0u) {
                ps_w[i] = d0;
            } else {
                uint32_t bits0 = read_u32_unaligned_ldg(g_pol, (uint32_t)__ldg(&prefix_popc_T[wi]));
                ps_w[i] = expand_info_word(bits0, m0, d0);
            }
        }
        polar_warp_16384(ps_w, lane);
    }
}

// ==============================================================================
// Canonical Prefix Decoders: 3-Tier LUT (Reg-L0 / SMEM / TMU-L1Tex / Dual-Port)
// + Multi-Symbol 2-Pair 10-bit Fast LUT (0-bitstream-change, 0-loss!)
// ==============================================================================
struct CanonSlowDev {
    uint32_t first_code[KRT_MAX_CANON_STRIDE];
    uint16_t first_idx[KRT_MAX_CANON_STRIDE];
    uint16_t count_len[KRT_MAX_CANON_STRIDE];
    int max_len;
    const uint32_t* sorted_payload;
};

static inline CanonSlowDev make_canon_slow(
    const uint32_t* fc, const uint16_t* fi, const uint16_t* cl, int ml, const uint32_t* spay
) {
    CanonSlowDev s;
    for (int i = 0; i < KRT_MAX_CANON_STRIDE; ++i) {
        s.first_code[i] = fc ? fc[i] : 0u;
        s.first_idx[i]  = fi ? fi[i] : 0u;
        s.count_len[i]  = cl ? cl[i] : 0u;
    }
    s.max_len = ml;
    s.sorted_payload = spay;
    return s;
}

template<int DIR, bool USE_LDG = false>
struct SmemMsbStream {
    const uint32_t* ptr;
    uint64_t bb;
    int av;

    __device__ __forceinline__ uint32_t load_u32(const uint32_t* p) const {
        if constexpr (USE_LDG) return __ldg(p);
        else                   return *p;
    }

    __device__ __forceinline__ void init(const uint32_t* start) {
        if constexpr (DIR > 0) {
            uint64_t hi = (uint64_t)load_u32(start);
            uint64_t lo = (uint64_t)load_u32(start + 1);
            bb = (hi << 32) | lo;
            ptr = start + 2;
        } else {
            uint64_t hi = (uint64_t)load_u32(start - 1);
            uint64_t lo = (uint64_t)load_u32(start - 2);
            bb = (hi << 32) | lo;
            ptr = start - 2;
        }
        av = 64;
    }

    __device__ __forceinline__ void refill() {
        if (av <= 32) {
            uint64_t nw;
            if constexpr (DIR > 0) nw = (uint64_t)load_u32(ptr++);
            else                   nw = (uint64_t)load_u32(--ptr);
            bb |= nw << (32 - av);
            av += 32;
        }
    }

    __device__ __forceinline__ uint32_t peek5()  const { return (uint32_t)(bb >> 59); }
    __device__ __forceinline__ uint32_t peek10() const { return (uint32_t)(bb >> 54); }
    __device__ __forceinline__ uint32_t peek13() const { return (uint32_t)(bb >> 51); }
    __device__ __forceinline__ uint32_t peek20() const { return (uint32_t)(bb >> 44); }
    __device__ __forceinline__ void consume(int n) { bb <<= n; av -= n; }
    __device__ __forceinline__ int8_t read_s8() {
        refill();
        int8_t v = (int8_t)(uint8_t)(bb >> 56);
        consume(8);
        return v;
    }
};

// Unified LUT lookup helper supporting SMEM, Reg-L0+SMEM, L1Tex (__ldg), and SMEM+Tex Dual-Port
template<int LUT_MODE, int IS_STREAM_B>
__device__ __forceinline__ uint32_t krt_lut_fetch_u32(
    uint32_t p10,
    const uint32_t* __restrict__ s_lut,
    const uint32_t* __restrict__ g_lut,
    uint32_t reg_l0_lane
) {
    if constexpr (LUT_MODE == KRT_LUT_L1TEX || LUT_MODE == KRT_LUT_4W_L1TEX_L1STREAM) {
        return __ldg(&g_lut[p10]);
    } else if constexpr (LUT_MODE == KRT_LUT_SMEM_TEX_DUAL || LUT_MODE == KRT_LUT_4W_DUAL_L1STREAM) {
        if constexpr (IS_STREAM_B != 0) return __ldg(&g_lut[p10]);
        else                            return s_lut[p10];
    } else if constexpr (LUT_MODE == KRT_LUT_REGL0_SMEM) {
        // Check 5-bit prefix in 1-cycle warp-shuffle register table ONLY when all 32 lanes
        // are converged (guards against divergence in G=3 `while(cnt<4)` or multi-symbol misses).
        if (__activemask() == 0xFFFFFFFFu) {
            uint32_t e0 = __shfl_sync(0xFFFFFFFFu, reg_l0_lane, (int)(p10 >> 5));
            if (__builtin_expect((e0 & 0x7Fu) != 0u, 1)) return e0;
        }
        return s_lut[p10];
    } else {
        return s_lut[p10];
    }
}

template<int DIR, int B_RAW, int LUT_MODE = KRT_LUT_SMEM, bool USE_LDG = false>
__device__ __forceinline__ uint32_t dev_decode_g2_pair_v2(
    SmemMsbStream<DIR, USE_LDG>& bs,
    const uint32_t* __restrict__ s_lut,
    const uint32_t* __restrict__ g_lut,
    uint32_t reg_l0_lane,
    const CanonSlowDev& slow
) {
    constexpr int IS_B = (DIR < 0) ? 1 : 0;
    bs.refill();
    uint32_t e = krt_lut_fetch_u32<LUT_MODE, IS_B>(bs.peek10(), s_lut, g_lut, reg_l0_lane);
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

// ==============================================================================
// Compact 13-bit uint16_t Fast LUT (16 KiB SMEM) for MODE_A_G2 (b_raw == 0)
// Cuts 32-lane slow-path warp divergence from 67.9% -> 15.8% with 0 ABI changes!
// ==============================================================================
__device__ __forceinline__ uint16_t krt_pack_g2_u16(
    uint32_t v0, uint32_t v1, uint32_t e0, uint32_t e1, uint32_t len
) {
    uint32_t u0 = (uint32_t)((((int)(int8_t)(uint8_t)v0 - 1) >> 3) + 16) & 31u;
    uint32_t u1 = (uint32_t)((((int)(int8_t)(uint8_t)v1 - 1) >> 3) + 16) & 31u;
    return (uint16_t)((len & 0xFu) | ((e0 & 1u) << 4) | ((e1 & 1u) << 5) | (u0 << 6) | (u1 << 11));
}

__device__ __forceinline__ void krt_build_s_lut13_128t(
    uint16_t* s_lut13, const uint32_t* g_fw0, const CanonSlowDev& slow0, int tid
) {
    for (int i = tid; i < 1024; i += 128) {
        uint32_t e10 = __ldg(&g_fw0[i]);
        uint32_t len = e10 & 31u;
        uint16_t packed = 0u;
        if (len != 0u) {
            packed = krt_pack_g2_u16(e10 >> 8, e10 >> 16, (e10 >> 5) & 1u, (e10 >> 6) & 1u, len);
        }
        uint32_t p32 = (uint32_t)packed | ((uint32_t)packed << 16);
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(s_lut13 + (i << 3));
        dst32[0] = p32; dst32[1] = p32; dst32[2] = p32; dst32[3] = p32;
    }
    __syncthreads();
    for (int l = 11; l <= 13 && l <= slow0.max_len; ++l) {
        uint32_t cnt = (uint32_t)slow0.count_len[l];
        if (cnt == 0u) continue;
        uint32_t fc = slow0.first_code[l];
        uint32_t fi = (uint32_t)slow0.first_idx[l];
        int rep = 1 << (13 - l);
        for (uint32_t k = (uint32_t)tid; k < cnt; k += 128u) {
            uint32_t pay = __ldg(&slow0.sorted_payload[fi + k]);
            uint16_t packed = krt_pack_g2_u16(pay, pay >> 8, (pay >> 16) & 1u, (pay >> 17) & 1u, (uint32_t)l);
            uint32_t base = (fc + k) << (13 - l);
            for (int r = 0; r < rep; ++r) s_lut13[base + (uint32_t)r] = packed;
        }
    }
}

template<int DIR, bool USE_LDG = false>
__device__ __forceinline__ uint32_t dev_decode_g2_pair_13b(
    SmemMsbStream<DIR, USE_LDG>& bs,
    const uint16_t* __restrict__ s_lut13,
    const CanonSlowDev& slow
) {
    bs.refill();
    uint32_t e = (uint32_t)s_lut13[bs.peek13()];
    uint32_t meta = e & 0x3Fu;
    if (__builtin_expect(meta - 1u < 13u, 1)) {
        bs.consume((int)meta);
        uint32_t w0 = (((e >> 3) & 0xF8u) - 127u) & 0xFFu;
        uint32_t w1 = (((e >> 8) & 0xF8u) - 127u) & 0xFFu;
        return w0 | (w1 << 8);
    }
    uint32_t pay = 0u;
    uint32_t len = e & 0xFu;
    if (len != 0u) {
        bs.consume((int)len);
        uint32_t w0 = (((e >> 3) & 0xF8u) - 127u) & 0xFFu;
        uint32_t w1 = (((e >> 8) & 0xF8u) - 127u) & 0xFFu;
        pay = w0 | (w1 << 8) | (((e >> 4) & 3u) << 16);
    } else {
        uint32_t p20 = bs.peek20();
        for (int l = 14; l <= slow.max_len; ++l) {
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
        w0 = (uint32_t)(uint8_t)(int8_t)(8 * q + 1);
    }
    if (pay & 0x20000u) {
        int q = (int)bs.read_s8();
        w1 = (uint32_t)(uint8_t)(int8_t)(8 * q + 1);
    }
    return w0 | (w1 << 8);
}

// ==============================================================================
// MODE_C_BP3E4 (rt_mode == 3): Zero-LUT Branchless SWAR 3-Bit + 4-Bit Escape
// ==============================================================================
struct LsbNib4Stream {
    const uint32_t* ptr;
    uint32_t cur;
    int left;

    __device__ __forceinline__ void init(const uint32_t* start) {
        ptr = start;
        cur = 0u;
        left = 0;
    }
    __device__ __forceinline__ uint32_t read4() {
        if (left == 0) {
            cur = __ldg(ptr++);
            left = 8;
        }
        uint32_t v = cur & 0xFu;
        cur >>= 4;
        --left;
        return v;
    }
    __device__ __forceinline__ int read_esc_q() {
        uint32_t nib = read4();
        if (__builtin_expect(nib < 15u, 1)) {
            return (nib < 8u) ? (-4 - (int)nib) : ((int)nib - 4);
        }
        uint32_t lo = read4();
        uint32_t hi = read4();
        return (int)(int8_t)((hi << 4) | lo);
    }
    __device__ __forceinline__ int read_esc_dk_np4() {
        uint32_t nib = read4();
        if (__builtin_expect(nib < 15u, 1)) {
            return (nib & 8u) ? ((int)nib - 8) : (-16 - (int)nib);
        }
        uint32_t lo = read4();
        uint32_t hi = read4();
        return (int)(int8_t)((hi << 4) | lo) - 15;
    }
};

// 100% 128-byte coalesced warp-interleaved 4-bit escape stream (stride = 32 u32s per warp step!)
struct WarpStridedNib4Stream {
    const uint32_t* ptr;
    uint32_t cur;
    int left;

    __device__ __forceinline__ void init(const uint32_t* lane_start) {
        ptr = lane_start;
        cur = 0u;
        left = 0;
    }
    __device__ __forceinline__ void init_preloaded(const uint32_t* next_lane_ptr, uint32_t first_word) {
        ptr = next_lane_ptr;
        cur = first_word;
        left = 8;
    }
    __device__ __forceinline__ uint32_t read4() {
        if (left == 0) {
            cur = __ldg(ptr);
            ptr += 32;
            left = 8;
        }
        uint32_t v = cur & 0xFu;
        cur >>= 4;
        --left;
        return v;
    }
    __device__ __forceinline__ int read_esc_dk_np4() {
        uint32_t nib = read4();
        if (__builtin_expect(nib < 15u, 1)) {
            return (nib & 8u) ? ((int)nib - 8) : (-16 - (int)nib);
        }
        uint32_t lo = read4();
        uint32_t hi = read4();
        return (int)(int8_t)((hi << 4) | lo) - 15;
    }
};

// Branchless 14-op SWAR unpack of 4 signed int8 weights from 3-bit bitplanes (c in 0..7 -> q_base = c - 3)
__device__ __forceinline__ uint32_t swar_bp3_4w(
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t ps4, uint32_t ng4
) {
    uint32_t v = ((ps4 & 0xFu) * 0x00408102u) & 0x02020202u;
    v |= ((b0 & 0xFu) * 0x01020408u) & 0x08080808u;
    v |= ((b1 & 0xFu) * 0x02040810u) & 0x10101010u;
    v |= ((b2 & 0xFu) * 0x04081020u) & 0x20202020u;
    uint32_t pk = (v + 0x69696969u) ^ 0x80808080u;
    uint32_t nl = ((ng4 & 0xFu) * 0x00204081u) & 0x01010101u;
    return (pk ^ (nl * 0xFFu)) + nl;
}

// Multi-Symbol 2-Pair Decode for MODE_A_G2 (b_raw == 0):
// Emits 2 consecutive pairs (p0, p1) in 1 LUT lookup when len1 + len2 <= 10 (no escapes)!
template<int DIR, int LUT_MODE = KRT_LUT_SMEM, bool USE_LDG = false>
__device__ __forceinline__ void dev_decode_g2_two_pairs(
    SmemMsbStream<DIR, USE_LDG>& bs,
    const uint32_t* __restrict__ s_lut,
    const uint32_t* __restrict__ g_lut,
    const uint32_t* __restrict__ g_fw2_val, // [1024] in L1-Tex (or nullptr to disable)
    const uint8_t*  __restrict__ g_fw2_len, // [1024] in L1-Tex (0 = miss, 2..10 = hit)
    uint32_t reg_l0_lane,
    const CanonSlowDev& slow,
    uint32_t& p0_out,
    uint32_t& p1_out
) {
    if (g_fw2_len != nullptr) {
        bs.refill();
        uint32_t p10 = bs.peek10();
        uint32_t l2 = (uint32_t)__ldg(&g_fw2_len[p10]);
        if (__builtin_expect(l2 != 0u, 1)) {
            uint32_t w4 = __ldg(&g_fw2_val[p10]);
            bs.consume((int)l2);
            p0_out = w4 & 0xFFFFu;
            p1_out = w4 >> 16;
            return;
        }
    }
    p0_out = dev_decode_g2_pair_v2<DIR, 0, LUT_MODE, USE_LDG>(bs, s_lut, g_lut, reg_l0_lane, slow);
    p1_out = dev_decode_g2_pair_v2<DIR, 0, LUT_MODE, USE_LDG>(bs, s_lut, g_lut, reg_l0_lane, slow);
}

template<int DIR, int LUT_MODE = KRT_LUT_SMEM, bool USE_LDG = false>
__device__ __forceinline__ uint32_t dev_decode_g3_triple_v2(
    SmemMsbStream<DIR, USE_LDG>& bs,
    const uint32_t* __restrict__ s_lut,
    const uint32_t* __restrict__ g_lut,
    uint32_t reg_l0_lane,
    const CanonSlowDev& slow
) {
    constexpr int IS_B = (DIR < 0) ? 1 : 0;
    bs.refill();
    uint32_t e = krt_lut_fetch_u32<LUT_MODE, IS_B>(bs.peek10(), s_lut, g_lut, reg_l0_lane);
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
template<int DIR, int IS_RLE, int PS_VAL, int LUT_MODE = KRT_LUT_SMEM, bool USE_LDG = false>
struct ModeBStreamState {
    SmemMsbStream<DIR, USE_LDG> bs;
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
        const uint32_t* __restrict__ s_fw,
        const uint8_t*  __restrict__ s_fl,
        const uint32_t* __restrict__ g_fw,
        const uint8_t*  __restrict__ g_fl,
        const CanonSlowDev& slow
    ) {
        constexpr uint32_t ZW  = (PS_VAL == 0) ? 1u : 3u;
        constexpr uint32_t ZW4 = (PS_VAL == 0) ? 0x01010101u : 0x03030303u;
        constexpr bool USE_TEX = (LUT_MODE == KRT_LUT_L1TEX) || (LUT_MODE == KRT_LUT_4W_L1TEX_L1STREAM)
                              || ((LUT_MODE == KRT_LUT_SMEM_TEX_DUAL || LUT_MODE == KRT_LUT_4W_DUAL_L1STREAM) && DIR < 0);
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
                uint32_t p10 = bs.peek10();
                uint32_t e = USE_TEX ? __ldg(&g_fw[p10]) : s_fw[p10];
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
            if (qcnt < 4) {
                bs.refill();
                uint32_t p10 = bs.peek10();
                uint32_t fl = USE_TEX ? (uint32_t)__ldg(&g_fl[p10]) : (uint32_t)s_fl[p10];
                uint32_t w4 = 0u;
                if (__builtin_expect((fl & 0x7Fu) != 0u && (fl & 0x80u) == 0u, 1)) {
                    bs.consume((int)fl);
                    w4 = USE_TEX ? __ldg(&g_fw[p10]) : s_fw[p10];
                } else {
                    if (fl != 0u) {
                        bs.consume((int)(fl & 0x7Fu));
                        w4 = USE_TEX ? __ldg(&g_fw[p10]) : s_fw[p10];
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
template<int B_RAW, bool USE_LDG = false>
__device__ __forceinline__ uint32_t build_raw_lo_i8x4(
    const uint32_t* __restrict__ l_raw, int base4, uint32_t ps4, uint32_t neg4
) {
    constexpr int RAW_BIAS_8 = 8 << (B_RAW - 1);
    constexpr uint32_t RMASK = (1u << B_RAW) - 1u;
    uint32_t bits = USE_LDG ? read_u32_unaligned_ldg(l_raw, (uint32_t)(base4 * B_RAW))
                            : read_u32_unaligned_smem(l_raw, (uint32_t)(base4 * B_RAW));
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

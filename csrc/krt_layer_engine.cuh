// ==============================================================================
// krt_layer_engine.cuh — Kumiko Runtime (krt) v2 Pure C++/CUDA Layer Engine
// ==============================================================================
// Drives ALL decoder layers + final_norm + quantized lm_head + GPU argmax inside
// ONE C++ call (zero PyTorch ops, zero Python GIL, zero dense attention mask,
// 100% CUDA Graph capturable for M=1 decode and M=2..16 speculative verification).
// ==============================================================================
#pragma once

#include <vector>

struct KrtProjDesc {
    const uint8_t*  rt_buf;
    const uint32_t* tile_off_16b;
    const uint32_t* info_mask_T;
    const uint32_t* dither_T;
    const uint16_t* prefix_popc_T;
    const uint32_t* fast_w0;
    const uint8_t*  fast_l0;
    const uint32_t* fast_w1;
    const uint8_t*  fast_l1;
    const uint32_t* reg_lut32;
    const uint32_t* fast_w2_val;
    const uint8_t*  fast_w2_len;
    CanonSlowDev    slow0;
    CanonSlowDev    slow1;
    const float*    su;
    const float*    sv;
    const float*    s2;
    const int32_t*  ol_n;
    const int32_t*  ol_k;
    const float*    ol_dv;
    int             n_outliers;
    int             N;
    int             K;
    int             blk_k;
    int             n_kblk;
    int             n_nblk;
    int             rt_mode;
    int             b_raw;
    int             is_rle0;
    int             is_rle1;
    int             k0;
    int             max_tile_bytes;
};

struct KrtLayerDesc {
    // 8 projections: 0=q, 1=k, 2=v, 3=attn_gate, 4=o_proj, 5=mlp_gate, 6=mlp_up, 7=mlp_down
    KrtProjDesc projs[8];
    const __nv_bfloat16* input_ln_w;
    const __nv_bfloat16* post_attn_ln_w;
    const __nv_bfloat16* pre_ffn_ln_w;
    const __nv_bfloat16* post_ffn_ln_w;
    KrtLayerKvDesc       kv;
    float                rope_theta;     // 0.0f for NoPE layers
    int                  sliding_window; // 0 for full attention layers
    int                  has_attn_gate;  // 1 for gated attention (MuseGlimmer), 0 for standard Llama/Qwen
    int                  has_qk_norm;    // 1 for QK-RMSNorm
};

struct KrtLmHeadDesc {
    int            mode;       // 0 = INT8, 1 = Q4_0 group-64
    const void*    w_pack;     // int32_t* [V, K/4] (INT8) or uint32_t* [V, K/8] (Q4)
    const void*    w_sc;       // float* [V] (INT8) or __half* [V, K/64] (Q4)
    float          out_mult;
    float          softcap;
    int            vocab_size;
};

struct KrtEngineConfig {
    int   n_layers;
    int   hidden_size;
    int   intermediate_size;
    int   n_q_heads;
    int   n_kv_heads;
    int   head_dim;
    int   vocab_size;
    int   max_batch_direct;    // e.g. 16 (R2) or 64 (R3)
    int   kv_n_splits;         // Split-KV parallelism for M=1 decode (e.g. 8 or 16)
    int   lut_mode;            // KrtLutBackend
    int   ctas_per_sm;
    int   sparse_topk_pages;   // 0 = disabled (full O(T)), >0 = sparse pruning when pages > topk
    int   sparse_sink_pages;   // e.g. 2
    int   sparse_recent_pages; // e.g. 64
    float rms_norm_eps;
    float post_norm_eps;
    float norm_w_offset;       // 1.0f for CenteredRMSNorm, 0.0f for standard RMSNorm
    float final_norm_w_offset; // 0.0f for MuseGlimmer final_norm
    float qk_scale_factor;
    float attn_scale;          // 1.0f / sqrt(head_dim)
    int   has_embed_norm;      // 1 if scale-free embed RMSNorm is applied before L0
};

struct KrtEngine {
    KrtEngineConfig            cfg;
    KrtDeviceProfile           prof;
    std::vector<KrtLayerDesc>  layers;
    const __nv_bfloat16*       final_norm_w = nullptr;
    KrtLmHeadDesc              lm_head{};

    // Dedicated GPU scratch arena (zero dynamic allocs inside decode / verify / prefill!)
    __nv_bfloat16* d_res        = nullptr; // [max_m, hidden_size]
    __nv_bfloat16* d_res_alt    = nullptr; // [max_m, hidden_size] ping-pong residual for race-free fused PostNorm+PreNorm!
    __nv_bfloat16* d_q          = nullptr; // [max_m, n_q_heads * head_dim]
    __nv_bfloat16* d_k          = nullptr; // [max_m, n_kv_heads * head_dim]
    __nv_bfloat16* d_v          = nullptr; // [max_m, n_kv_heads * head_dim]
    __nv_bfloat16* d_agate      = nullptr; // [max_m, n_q_heads * head_dim]
    __nv_bfloat16* d_attn_out   = nullptr; // [max_m, n_q_heads * head_dim]
    __nv_bfloat16* d_proj_out   = nullptr; // [max_m, hidden_size]
    __nv_bfloat16* d_mlp_gate   = nullptr; // [max_m, intermediate_size]
    __nv_bfloat16* d_mlp_up     = nullptr; // [max_m, intermediate_size]
    __nv_bfloat16* d_final_h    = nullptr; // [max_m, hidden_size]
    int8_t*        d_xq_multi   = nullptr; // [4, max_m, hidden_size]
    float*         d_sc_multi   = nullptr; // [4, max_m, hidden_size / 64]
    int8_t*        d_xq_bat     = nullptr; // [max_m, max(intermediate_size, n_q_heads * head_dim)]
    float*         d_sc_bat     = nullptr; // [max_m, max_k / 64]
    float*         d_sk_partials= nullptr; // Stream-K partials
    int32_t*       d_sk_done    = nullptr; // Stream-K self-resetting barrier counters
    int8_t*        d_w_unpack   = nullptr; // R4 prefill scratch [intermediate_size * hidden_size]
    float*         d_tile_sc    = nullptr; // R4 tile_scales scratch
    float*         d_part_o     = nullptr; // [n_q_heads, kv_n_splits, head_dim]
    float*         d_part_m     = nullptr; // [n_q_heads, kv_n_splits]
    float*         d_part_l     = nullptr; // [n_q_heads, kv_n_splits]
    int8_t*        d_lm_xq      = nullptr; // [max_m, hidden_size]
    float*         d_lm_xsc     = nullptr; // [max_m]
    int32_t*       d_lm_gsum    = nullptr; // [max_m, hidden_size / 64]
    float*         d_page_sc    = nullptr; // sparse KV page scores
    int32_t*       d_act_pages  = nullptr; // sparse KV active page IDs
    int32_t*       d_n_act      = nullptr; // sparse KV active page counts
    int            max_m        = 512;
    int            max_pages_sp = 8192;

    // v3 Noesis-Halo & Topology extensions (zero overhead when inactive)
    int            tap_layer_idx         = -1; // e.g. int(0.7 * n_layers) for Noesis-Halo semantic hidden tap
    int            last_global_layer_idx = -1; // captures GQA-mean query [M, n_kv_heads, head_dim] FP32
    int            swa_ring_cap          = 0;  // >0 enables O(1) circular ring for SWA layers (multiple of KRT_PAGE_SIZE)
    __nv_bfloat16* d_tap_hidden          = nullptr; // [max_m, hidden_size]
    float*         d_tap_query_q         = nullptr; // [max_m, n_kv_heads, head_dim]
    std::vector<int> layer_kv_mode;                 // 0=FULL_OT, 1=NOESIS_HALO_O1, 2=SWA_RING_O1
    std::vector<int> layer_loop_group;              // >=0 identifies shared-weight Looped Transformer group

    // v4 NP4P1 fast precomputed Polar ps tables (16 KB each) & Speculative Split-KV budget
    const uint32_t* ps_fast_tbl_k128     = nullptr;
    const uint32_t* ps_fast_tbl_k64      = nullptr;
    int             spec_n_splits        = 16;

    // v5 L2-Resident N-Strip Unpack & Double-Buffered Async Ping-Pong Overlap
    size_t          w_unpack_cap_elems   = 0u;      // 28 MiB L2-resident strip buffer (saves ~99 MiB VRAM!)
    int8_t*         d_w_unpack_alt       = nullptr; // ping-pong slot 1 [w_unpack_cap_elems]
    float*          d_tile_sc_alt        = nullptr; // ping-pong slot 1 tile_scales
    cudaStream_t    unpack_stream        = nullptr;
    cudaEvent_t     ev_unpack_done[2]    = {nullptr, nullptr};
    cudaEvent_t     ev_igemm_done[2]     = {nullptr, nullptr};
    bool            pf_slot_has_event[2] = {false, false};
    size_t          sk_partials_elems    = 0u;
};

static inline const uint32_t* krt_engine_get_ps_fast_tbl(const KrtEngine* eng, int blk_k) {
    return (blk_k == 128) ? eng->ps_fast_tbl_k128 : eng->ps_fast_tbl_k64;
}

static inline bool krt_is_fitq2_rowsc(const KrtProjDesc& p) {
    return (p.rt_mode == 6) && (p.b_raw != 0);
}

static inline bool krt_group_shared_rowsc(int n_proj, const KrtProjDesc* const* ps) {
    if (n_proj <= 0 || !krt_is_fitq2_rowsc(*ps[0])) return false;
    const float* su0 = ps[0]->su;
    for (int i = 1; i < n_proj; ++i) {
        if (!krt_is_fitq2_rowsc(*ps[i]) || ps[i]->su != su0) return false;
    }
    return true;
}

static inline void krt_launch_multi_outlier_fixup(
    int n_proj, const KrtProjDesc* const* ps,
    const int8_t* xq_multi, const float* sc_multi, __nv_bfloat16* const* y_outs,
    int M, cudaStream_t st
) {
    const KrtProjDesc& p0 = *ps[0];
    const bool shared_r = krt_group_shared_rowsc(n_proj, ps);
    KrtOutlierMultiDesc odesc;
    memset(&odesc, 0, sizeof(odesc));
    int active = 0;
    int tot_ol = 0;
    const size_t xq_stride = (size_t)M * (size_t)p0.K;
    const size_t sc_stride = (size_t)M * (size_t)p0.n_kblk;
    for (int i = 0; i < n_proj; ++i) {
        const KrtProjDesc& p = *ps[i];
        if (p.n_outliers <= 0) continue;
        const int src_i = shared_r ? 0 : i;
        odesc.ol_n[active]   = p.ol_n;
        odesc.ol_k[active]   = p.ol_k;
        odesc.ol_dv[active]  = p.ol_dv;
        odesc.x_i8[active]   = xq_multi + (size_t)src_i * xq_stride;
        odesc.x_sc[active]   = sc_multi + (size_t)src_i * sc_stride;
        odesc.sv[active]     = p.sv;
        odesc.y_out[active]  = y_outs[i];
        odesc.N[active]      = p.N;
        odesc.ol_cum[active] = tot_ol;
        tot_ol += p.n_outliers;
        ++active;
    }
    if (tot_ol <= 0 || M <= 0) return;
    odesc.ol_cum[active] = tot_ol;
    odesc.n_proj = active;
    odesc.K      = p0.K;
    odesc.blk_k  = p0.blk_k;
    dim3 grid((tot_ol + 255) / 256, (M + KRT_OUTLIER_M_TILE - 1) / KRT_OUTLIER_M_TILE, 1);
    k_krt_outlier_fixup_multi<<<grid, 256, 0, st>>>(odesc, M);
}

static inline void krt_proj_run_single_m1(
    KrtEngine* eng, const KrtProjDesc& p,
    const int8_t* xq, const float* xsc, __nv_bfloat16* y_out, cudaStream_t st
) {
    KrtMultiProjDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.n_proj          = 1;
    desc.rt_buf[0]       = p.rt_buf;
    desc.tile_off_16b[0] = p.tile_off_16b;
    desc.fast_w0[0]      = p.fast_w0; desc.fast_l0[0] = p.fast_l0;
    desc.fast_w1[0]      = p.fast_w1; desc.fast_l1[0] = p.fast_l1;
    desc.reg_lut32[0]    = p.reg_lut32;
    desc.fast_w2_val[0]  = p.fast_w2_val;
    desc.fast_w2_len[0]  = p.fast_w2_len;
    desc.slow0[0]        = p.slow0;
    desc.slow1[0]        = p.slow1;
    desc.x_i8[0]         = (const int32_t*)xq;
    desc.x_sc[0]         = xsc;
    desc.sv[0]           = p.sv;
    desc.y_out[0]        = y_out;
    desc.N[0]            = p.N;
    desc.nb_cum[0]       = 0;
    desc.nb_cum[1]       = p.n_nblk;
    dispatch_streamk_multi_m1_impl(
        desc, p.info_mask_T, p.dither_T, p.prefix_popc_T, eng->d_sk_partials, eng->d_sk_done,
        p.rt_mode, p.blk_k, p.b_raw, p.is_rle0, p.is_rle1, p.n_kblk, p.k0, p.max_tile_bytes,
        eng->cfg.lut_mode, eng->prof.num_sms, eng->cfg.ctas_per_sm, st,
        krt_engine_get_ps_fast_tbl(eng, p.blk_k));
    if (p.n_outliers > 0) {
        launch_krt_outlier_fixup_2d(
            p.ol_n, p.ol_k, p.ol_dv, xq, xsc, p.sv, y_out, p.n_outliers, 1, p.N, p.K, p.blk_k, st);
    }
}

static inline void krt_launch_prep_multi_rowsc(
    const __nv_bfloat16* x, const __nv_bfloat16* norm_w,
    float rms_eps, float norm_w_offset, const float* su0,
    int8_t* xq_out, float* sc_out, int M, int K, cudaStream_t st
) {
    const size_t sm = (size_t)K * sizeof(__half);
    ensure_l1_carveout(k_krt_prep_multi_i8_rowsc_h128<1>, sm, 50);
    k_krt_prep_multi_i8_rowsc_h128<1><<<M, 256, sm, st>>>(x, norm_w, rms_eps, norm_w_offset, su0, xq_out, sc_out, M, K);
}

static inline void krt_launch_postnorm_res_and_prep_rowsc(
    __nv_bfloat16* res, const __nv_bfloat16* proj_out,
    const __nv_bfloat16* post_ln_w, float post_eps, float norm_w_offset,
    const __nv_bfloat16* pre_ln_w, float pre_eps, const float* su0,
    int8_t* xq_out, float* sc_out, int M, int K, cudaStream_t st
) {
    const size_t sm = (size_t)K * sizeof(__half);
    ensure_l1_carveout(k_krt_postnorm_res_and_prep_rowsc_h128, sm, 50);
    k_krt_postnorm_res_and_prep_rowsc_h128<<<M, 256, sm, st>>>(
        res, proj_out, post_ln_w, post_eps, norm_w_offset, pre_ln_w, pre_eps, su0, xq_out, sc_out, M, K);
}

static inline void krt_prep_single_dispatch(
    const KrtProjDesc& p, int act_mode,
    const __nv_bfloat16* x0, const __nv_bfloat16* x1,
    int8_t* xq, float* xsc, int M, cudaStream_t st
) {
    if (krt_is_fitq2_rowsc(p)) {
        const size_t sm = (size_t)p.K * sizeof(__half);
        if (act_mode == 1) {
            ensure_l1_carveout(k_krt_prep_i8_rowsc_h128<1>, sm, 50);
            k_krt_prep_i8_rowsc_h128<1><<<M, 256, sm, st>>>(x0, x1, p.su, xq, xsc, M, p.K);
        } else if (act_mode == 2) {
            ensure_l1_carveout(k_krt_prep_i8_rowsc_h128<2>, sm, 50);
            k_krt_prep_i8_rowsc_h128<2><<<M, 256, sm, st>>>(x0, x1, p.su, xq, xsc, M, p.K);
        } else {
            ensure_l1_carveout(k_krt_prep_i8_rowsc_h128<0>, sm, 50);
            k_krt_prep_i8_rowsc_h128<0><<<M, 256, sm, st>>>(x0, x1, p.su, xq, xsc, M, p.K);
        }
        return;
    }
    if (act_mode == 1) {
        if (p.blk_k == 128) dispatch_prep_adaptive<1, 128>(x0, x1, p.su, p.s2, xq, xsc, nullptr, M, p.K, st);
        else                dispatch_prep_adaptive<1,  64>(x0, x1, p.su, p.s2, xq, xsc, nullptr, M, p.K, st);
    } else if (act_mode == 2) {
        if (p.blk_k == 128) dispatch_prep_adaptive<2, 128>(x0, x1, p.su, p.s2, xq, xsc, nullptr, M, p.K, st);
        else                dispatch_prep_adaptive<2,  64>(x0, x1, p.su, p.s2, xq, xsc, nullptr, M, p.K, st);
    } else {
        if (p.blk_k == 128) dispatch_prep_adaptive<0, 128>(x0, nullptr, p.su, p.s2, xq, xsc, nullptr, M, p.K, st);
        else                dispatch_prep_adaptive<0,  64>(x0, nullptr, p.su, p.s2, xq, xsc, nullptr, M, p.K, st);
    }
}

static inline void krt_proj_run_multi_m1(
    KrtEngine* eng, int n_proj, const KrtProjDesc* const* ps,
    const int8_t* xq_multi, const float* sc_multi, __nv_bfloat16* const* y_outs, cudaStream_t st
) {
    // Mixed-rt_mode grouped dispatch: single fused launch when homogeneous,
    // partitioned by (rt_mode, blk_k) when heterogeneous (0 CUDA-Graph recaptures!).
    const bool shared_r = krt_group_shared_rowsc(n_proj, ps);
    bool handled[4] = {false, false, false, false};
    for (int g = 0; g < n_proj; ++g) {
        if (handled[g]) continue;
        const KrtProjDesc& p0 = *ps[g];
        KrtMultiProjDesc desc;
        memset(&desc, 0, sizeof(desc));
        int cnt = 0, tot_nb = 0, max_tb = 0;
        for (int i = g; i < n_proj; ++i) {
            if (handled[i]) continue;
            const KrtProjDesc& p = *ps[i];
            if (p.rt_mode != p0.rt_mode || p.blk_k != p0.blk_k || p.b_raw != p0.b_raw
                || p.is_rle0 != p0.is_rle0 || p.is_rle1 != p0.is_rle1) continue;
            handled[i] = true;
            const int src_i = shared_r ? 0 : i;
            desc.rt_buf[cnt]       = p.rt_buf;
            desc.tile_off_16b[cnt] = p.tile_off_16b;
            desc.fast_w0[cnt]      = p.fast_w0; desc.fast_l0[cnt] = p.fast_l0;
            desc.fast_w1[cnt]      = p.fast_w1; desc.fast_l1[cnt] = p.fast_l1;
            desc.reg_lut32[cnt]    = p.reg_lut32;
            desc.fast_w2_val[cnt]  = p.fast_w2_val;
            desc.fast_w2_len[cnt]  = p.fast_w2_len;
            desc.slow0[cnt]        = p.slow0;
            desc.slow1[cnt]        = p.slow1;
            desc.x_i8[cnt]         = (const int32_t*)(xq_multi + (size_t)src_i * p.K);
            desc.x_sc[cnt]         = sc_multi + (size_t)src_i * p.n_kblk;
            desc.sv[cnt]           = p.sv;
            desc.y_out[cnt]        = y_outs[i];
            desc.N[cnt]            = p.N;
            desc.nb_cum[cnt]       = tot_nb;
            tot_nb += p.n_nblk;
            if (p.max_tile_bytes > max_tb) max_tb = p.max_tile_bytes;
            ++cnt;
        }
        desc.n_proj      = cnt;
        desc.nb_cum[cnt] = tot_nb;
        dispatch_streamk_multi_m1_impl(
            desc, p0.info_mask_T, p0.dither_T, p0.prefix_popc_T, eng->d_sk_partials, eng->d_sk_done,
            p0.rt_mode, p0.blk_k, p0.b_raw, p0.is_rle0, p0.is_rle1, p0.n_kblk, p0.k0, max_tb,
            eng->cfg.lut_mode, eng->prof.num_sms, eng->cfg.ctas_per_sm, st,
            krt_engine_get_ps_fast_tbl(eng, p0.blk_k));
    }
    krt_launch_multi_outlier_fixup(n_proj, ps, xq_multi, sc_multi, y_outs, 1, st);
}

static inline void krt_proj_run_multi_fast_mbatch(
    KrtEngine* eng, int n_proj, const KrtProjDesc* const* ps,
    const int8_t* xq_multi, const float* sc_multi, __nv_bfloat16* const* y_outs,
    int M, cudaStream_t st
) {
    const bool shared_r = krt_group_shared_rowsc(n_proj, ps);
    bool handled[4] = {false, false, false, false};
    for (int g = 0; g < n_proj; ++g) {
        if (handled[g]) continue;
        const KrtProjDesc& p0 = *ps[g];
        KrtBp3MultiDesc bdesc;
        memset(&bdesc, 0, sizeof(bdesc));
        int cnt = 0, tot_nb = 0;
        const size_t xq_stride = (size_t)M * (size_t)p0.K;
        const size_t sc_stride = (size_t)M * (size_t)p0.n_kblk;
        for (int i = g; i < n_proj; ++i) {
            if (handled[i]) continue;
            const KrtProjDesc& p = *ps[i];
            if (p.rt_mode != p0.rt_mode || p.blk_k != p0.blk_k || p.b_raw != p0.b_raw) continue;
            handled[i] = true;
            const int src_i = shared_r ? 0 : i;
            bdesc.rt_buf[cnt]       = p.rt_buf;
            bdesc.tile_off_16b[cnt] = p.tile_off_16b;
            bdesc.x_i8[cnt]         = (const int32_t*)(xq_multi + (size_t)src_i * xq_stride);
            bdesc.x_sc[cnt]         = sc_multi + (size_t)src_i * sc_stride;
            bdesc.sv[cnt]           = p.sv;
            bdesc.y_out[cnt]        = y_outs[i];
            bdesc.N[cnt]            = p.N;
            bdesc.nb_cum[cnt]       = tot_nb;
            tot_nb += p.n_nblk;
            ++cnt;
        }
        bdesc.n_proj      = cnt;
        bdesc.nb_cum[cnt] = tot_nb;
        if (p0.rt_mode == 6) {
            dispatch_streamk_fitq2_mbatch_impl(
                bdesc, eng->d_sk_partials, eng->d_sk_done,
                M, p0.n_kblk, eng->prof.num_sms, p0.b_raw, st, eng->sk_partials_elems);
        } else if (p0.rt_mode == 5) {
            dispatch_streamk_zp4_mbatch_impl(
                bdesc, eng->d_sk_partials, eng->d_sk_done,
                M, p0.blk_k, p0.n_kblk, eng->prof.num_sms, eng->cfg.ctas_per_sm, st, eng->sk_partials_elems);
        } else {
            dispatch_streamk_np4p1_mbatch_impl(
                bdesc, krt_engine_get_ps_fast_tbl(eng, p0.blk_k),
                p0.info_mask_T, p0.dither_T, p0.prefix_popc_T,
                eng->d_sk_partials, eng->d_sk_done,
                M, p0.blk_k, p0.n_kblk, eng->prof.num_sms, eng->cfg.ctas_per_sm, st, eng->sk_partials_elems);
        }
    }
    krt_launch_multi_outlier_fixup(n_proj, ps, xq_multi, sc_multi, y_outs, M, st);
}

static inline int krt_calc_strip_nb(const KrtEngine* eng, const KrtProjDesc& p) {
    const int blk_n = 16384 / p.blk_k;
    const size_t bytes_per_elem = (p.rt_mode == 0 && p.b_raw > 0) ? 2u : 1u;
    const size_t blk_bytes = (size_t)blk_n * (size_t)p.K * bytes_per_elem;
    const size_t cap = (eng->w_unpack_cap_elems > 0u) ? eng->w_unpack_cap_elems : ((size_t)p.n_nblk * blk_bytes);
    int snb = (int)(cap / max((size_t)1u, blk_bytes));
    if (snb < 1) snb = 1;
    return min(snb, p.n_nblk);
}

static inline void krt_proj_unpack_strip_to_buf(
    KrtEngine* eng, const KrtProjDesc& p, int nb_start, int nb_cnt, int n_strip,
    void* w_out, float* tile_scales, cudaStream_t st
) {
    int tile_stride_b = ((p.max_tile_bytes + 15) & ~15) + 16;
    size_t smem_b = calc_unpack_smem(p.rt_mode, p.blk_k, p.b_raw, p.is_rle0, p.is_rle1, tile_stride_b);
    int n_nblk = nb_cnt, N = n_strip, n_kblk = p.n_kblk, k0 = p.k0;
    const uint8_t* rt_buf = p.rt_buf; const uint32_t* tile_off_16b = p.tile_off_16b;
    const uint32_t* info_mask_T = p.info_mask_T; const uint32_t* dither_T = p.dither_T; const uint16_t* prefix_popc_T = p.prefix_popc_T;
    const uint32_t* fast_w0 = p.fast_w0; const uint8_t* fast_l0 = p.fast_l0;
    const uint32_t* fast_w1 = p.fast_w1; const uint8_t* fast_l1 = p.fast_l1;
    CanonSlowDev s0 = p.slow0, s1 = p.slow1;
    if (p.rt_mode == 5) {
        if (p.blk_k == 128) KRT_DISPATCH_UNPACK_ZP4_STRIP(128, nb_start);
        else                KRT_DISPATCH_UNPACK_ZP4_STRIP(64,  nb_start);
    } else if (p.rt_mode == 4) {
        const uint32_t* ps_tbl = krt_engine_get_ps_fast_tbl(eng, p.blk_k);
        if (p.blk_k == 128) KRT_DISPATCH_UNPACK_NP4_STRIP(128, ps_tbl, nb_start);
        else                KRT_DISPATCH_UNPACK_NP4_STRIP(64,  ps_tbl, nb_start);
    } else if (p.rt_mode == 3) {
        if (p.blk_k == 128) KRT_DISPATCH_UNPACK_BP3_STRIP(128, nb_start);
        else                KRT_DISPATCH_UNPACK_BP3_STRIP(64,  nb_start);
    } else if (p.rt_mode == 0 && p.b_raw == 0) {
        if (p.blk_k == 128) KRT_DISPATCH_UNPACK_STRIP(0, 128, 0, 0, 0, nb_start);
        else                KRT_DISPATCH_UNPACK_STRIP(0,  64, 0, 0, 0, nb_start);
    } else if (p.rt_mode == 0 && p.b_raw == 1) {
        if (p.blk_k == 128) KRT_DISPATCH_UNPACK_BRAW_HILO_STRIP(128, 1, nb_start);
        else                KRT_DISPATCH_UNPACK_BRAW_HILO_STRIP(64,  1, nb_start);
    } else if (p.rt_mode == 0 && p.b_raw == 3) {
        if (p.blk_k == 128) KRT_DISPATCH_UNPACK_BRAW_HILO_STRIP(128, 3, nb_start);
        else                KRT_DISPATCH_UNPACK_BRAW_HILO_STRIP(64,  3, nb_start);
    } else if (p.rt_mode == 1) {
        if (p.blk_k == 128) KRT_DISPATCH_UNPACK_STRIP(1, 128, 0, 0, 0, nb_start);
        else                KRT_DISPATCH_UNPACK_STRIP(1,  64, 0, 0, 0, nb_start);
    } else if (p.is_rle0 && p.is_rle1) {
        if (p.blk_k == 128) KRT_DISPATCH_UNPACK_STRIP(2, 128, 0, 1, 1, nb_start);
        else                KRT_DISPATCH_UNPACK_STRIP(2,  64, 0, 1, 1, nb_start);
    } else {
        if (p.blk_k == 128) KRT_DISPATCH_UNPACK_STRIP(2, 128, 0, 1, 0, nb_start);
        else                KRT_DISPATCH_UNPACK_STRIP(2,  64, 0, 1, 0, nb_start);
    }
}

static inline void krt_proj_igemm_strip_from_buf(
    KrtEngine* eng, const KrtProjDesc& p, int n_start, int n_strip,
    const int8_t* xq, const float* xsc,
    const void* w_in, const float* tile_scales, __nv_bfloat16* y_out, int M, cudaStream_t st
) {
    (void)eng;
    const float* sv_s = p.sv + n_start;
    __nv_bfloat16* y_s = y_out + n_start;
    if (p.rt_mode == 0 && p.b_raw > 0) {
        const int32_t* w_hi = (const int32_t*)w_in;
        const int32_t* w_lo = (const int32_t*)((const int8_t*)w_in + (size_t)n_strip * (size_t)p.K);
        const int hi_shift  = 8 << p.b_raw;
        dim3 grid((n_strip + 63) / 64, (M + 127) / 128, 1);
        if (p.blk_k == 128) {
            k_krt_igemm_v4_hilo_128x64_k64<128><<<grid, 256, 0, st>>>(
                (const int32_t*)xq, w_hi, w_lo, xsc, tile_scales, sv_s, y_s, hi_shift, M, n_strip, p.K, p.N);
        } else {
            k_krt_igemm_v4_hilo_128x64_k64<64><<<grid, 256, 0, st>>>(
                (const int32_t*)xq, w_hi, w_lo, xsc, tile_scales, sv_s, y_s, hi_shift, M, n_strip, p.K, p.N);
        }
        return;
    }
    if (M <= 1536) {
        dim3 grid((n_strip + 63) / 64, (M + 127) / 128, 1);
        if (p.blk_k == 128) {
            k_krt_igemm_v4_128x64_k64<128><<<grid, 256, 0, st>>>(
                (const int32_t*)xq, (const int32_t*)w_in, xsc, tile_scales, sv_s, y_s, M, n_strip, p.K, p.N);
        } else {
            k_krt_igemm_v4_128x64_k64<64><<<grid, 256, 0, st>>>(
                (const int32_t*)xq, (const int32_t*)w_in, xsc, tile_scales, sv_s, y_s, M, n_strip, p.K, p.N);
        }
    } else {
        dim3 grid((n_strip + 127) / 128, (M + 127) / 128, 1);
        if (p.blk_k == 128) {
            k_krt_igemm_v2_128x128<128><<<grid, 256, 0, st>>>(
                (const int32_t*)xq, (const int32_t*)w_in, xsc, tile_scales, sv_s, y_s, M, n_strip, p.K, p.N);
        } else {
            k_krt_igemm_v2_128x128<64><<<grid, 256, 0, st>>>(
                (const int32_t*)xq, (const int32_t*)w_in, xsc, tile_scales, sv_s, y_s, M, n_strip, p.K, p.N);
        }
    }
}

static inline bool krt_proj_is_fused_prefill(const KrtProjDesc& p, int M) {
    return (p.rt_mode == 6) || (p.rt_mode == 5 && M >= 128);
}

static inline void krt_proj_run_fused_fitq2_rowsc_multi(
    int n_proj, const KrtProjDesc* const* ps,
    const int8_t* xq_multi, const float* sc_multi, __nv_bfloat16* const* y_outs,
    int M, cudaStream_t st
) {
    const KrtProjDesc& p0 = *ps[0];
    const bool shared_r = krt_group_shared_rowsc(n_proj, ps);
    const size_t xq_stride = (size_t)M * (size_t)p0.K;
    const size_t sc_stride = (size_t)M * (size_t)p0.n_kblk;
    KrtBp3MultiDesc bdesc;
    memset(&bdesc, 0, sizeof(bdesc));
    bdesc.n_proj = n_proj;
    int tot_nb = 0;
    for (int i = 0; i < n_proj; ++i) {
        const KrtProjDesc& p = *ps[i];
        const int src_i = shared_r ? 0 : i;
        bdesc.rt_buf[i]       = p.rt_buf;
        bdesc.tile_off_16b[i] = p.tile_off_16b;
        bdesc.x_i8[i]         = (const int32_t*)(xq_multi + (size_t)src_i * xq_stride);
        bdesc.x_sc[i]         = sc_multi + (size_t)src_i * sc_stride;
        bdesc.sv[i]           = p.sv;
        bdesc.y_out[i]        = y_outs[i];
        bdesc.N[i]            = p.N;
        bdesc.nb_cum[i]       = tot_nb;
        tot_nb += (p.N + 127) / 128;
    }
    bdesc.nb_cum[n_proj] = tot_nb;
    dim3 grid(tot_nb, (M + 127) / 128, 1);
    ensure_l1_carveout(k_krt_igemm_v5_fused_fitq2_rowsc_multi_128x128_k64, 0u, 100);
    k_krt_igemm_v5_fused_fitq2_rowsc_multi_128x128_k64<<<grid, 256, 0, st>>>(bdesc, M, p0.K);
    krt_launch_multi_outlier_fixup(n_proj, ps, xq_multi, sc_multi, y_outs, M, st);
}

static inline void krt_proj_run_fused_prefill(
    const KrtProjDesc& p, const int8_t* xq, const float* xsc, __nv_bfloat16* y_out, int M, cudaStream_t st
) {
    if (p.rt_mode == 6) {
        if (p.b_raw != 0) {
            const KrtProjDesc* ps1[1] = {&p};
            __nv_bfloat16* ys1[1] = {y_out};
            krt_proj_run_fused_fitq2_rowsc_multi(1, ps1, xq, xsc, ys1, M, st);
            return;
        } else {
            dim3 grid((p.N + 63) / 64, (M + 127) / 128, 1);
            k_krt_igemm_v5_fused_fitq2_128x64_k64<<<grid, 256, 0, st>>>(
                (const int32_t*)xq, p.rt_buf, p.tile_off_16b, xsc, p.sv, y_out, M, p.N, p.K, p.N);
        }
    } else if (p.blk_k == 128) {
        dim3 grid((p.N + 63) / 64, (M + 127) / 128, 1);
        k_krt_igemm_v5_fused_zp4_128x64_k64<128><<<grid, 256, 0, st>>>(
            (const int32_t*)xq, p.rt_buf, p.tile_off_16b, xsc, p.sv, y_out, M, p.N, p.K, p.N);
    } else {
        dim3 grid((p.N + 63) / 64, (M + 127) / 128, 1);
        k_krt_igemm_v5_fused_zp4_128x64_k64<64><<<grid, 256, 0, st>>>(
            (const int32_t*)xq, p.rt_buf, p.tile_off_16b, xsc, p.sv, y_out, M, p.N, p.K, p.N);
    }
    if (p.n_outliers > 0) {
        launch_krt_outlier_fixup_2d(
            p.ol_n, p.ol_k, p.ol_dv, xq, xsc, p.sv, y_out, p.n_outliers, M, p.N, p.K, p.blk_k, st);
    }
}

static inline void krt_proj_run_prefill_stripped(
    KrtEngine* eng, const KrtProjDesc& p,
    const int8_t* xq, const float* xsc, __nv_bfloat16* y_out, int M, cudaStream_t st
) {
    if (krt_proj_is_fused_prefill(p, M)) {
        krt_proj_run_fused_prefill(p, xq, xsc, y_out, M, st);
        return;
    }
    const int blk_n = 16384 / p.blk_k;
    const int strip_nb = krt_calc_strip_nb(eng, p);
    for (int nb0 = 0; nb0 < p.n_nblk; nb0 += strip_nb) {
        const int nb_cnt  = min(strip_nb, p.n_nblk - nb0);
        const int n_start = nb0 * blk_n;
        const int n_strip = min(p.N - n_start, nb_cnt * blk_n);
        krt_proj_unpack_strip_to_buf(eng, p, nb0, nb_cnt, n_strip, eng->d_w_unpack, eng->d_tile_sc, st);
        krt_proj_igemm_strip_from_buf(eng, p, n_start, n_strip, xq, xsc, eng->d_w_unpack, eng->d_tile_sc, y_out, M, st);
    }
    if (p.n_outliers > 0) {
        launch_krt_outlier_fixup_2d(
            p.ol_n, p.ol_k, p.ol_dv, xq, xsc, p.sv, y_out, p.n_outliers, M, p.N, p.K, p.blk_k, st);
    }
}

struct KrtPrefillAsyncPipe {
    KrtEngine* eng;
    bool enabled;
    int  cur_slot;
    bool has_prefetched;

    KrtPrefillAsyncPipe(KrtEngine* e, int M)
        : eng(e),
          enabled(M > 16 && e->d_w_unpack_alt != nullptr && e->unpack_stream != nullptr),
          cur_slot(0), has_prefetched(false) {}

    inline void*  w_buf(int s)  const { return (s == 0) ? (void*)eng->d_w_unpack : (void*)eng->d_w_unpack_alt; }
    inline float* sc_buf(int s) const { return (s == 0) ? eng->d_tile_sc : eng->d_tile_sc_alt; }

    inline void run(
        const KrtProjDesc& p_cur, const KrtProjDesc* p_next,
        const int8_t* xq, const float* xsc, __nv_bfloat16* y_out, int M, cudaStream_t st
    ) {
        if (krt_proj_is_fused_prefill(p_cur, M)) {
            has_prefetched = false;
            krt_proj_run_fused_prefill(p_cur, xq, xsc, y_out, M, st);
            return;
        }
        if (!enabled) {
            krt_proj_run_prefill_stripped(eng, p_cur, xq, xsc, y_out, M, st);
            return;
        }
        const int blk_n = 16384 / p_cur.blk_k;
        const int strip_nb = krt_calc_strip_nb(eng, p_cur);
        int s = cur_slot;
        for (int nb0 = 0; nb0 < p_cur.n_nblk; nb0 += strip_nb) {
            const int nb_cnt  = min(strip_nb, p_cur.n_nblk - nb0);
            const int n_start = nb0 * blk_n;
            const int n_strip = min(p_cur.N - n_start, nb_cnt * blk_n);
            const bool ready_on_stream = (nb0 > 0) || has_prefetched;
            if (ready_on_stream) {
                cudaStreamWaitEvent(st, eng->ev_unpack_done[s], 0);
            } else {
                if (eng->pf_slot_has_event[s]) {
                    cudaStreamWaitEvent(st, eng->ev_igemm_done[s], 0);
                }
                krt_proj_unpack_strip_to_buf(eng, p_cur, nb0, nb_cnt, n_strip, w_buf(s), sc_buf(s), st);
            }
            const int next_nb = nb0 + strip_nb;
            if (next_nb < p_cur.n_nblk) {
                int ns = s ^ 1;
                if (eng->pf_slot_has_event[ns]) {
                    cudaStreamWaitEvent(eng->unpack_stream, eng->ev_igemm_done[ns], 0);
                }
                const int n_nb_cnt  = min(strip_nb, p_cur.n_nblk - next_nb);
                const int n_n_strip = min(p_cur.N - next_nb * blk_n, n_nb_cnt * blk_n);
                krt_proj_unpack_strip_to_buf(eng, p_cur, next_nb, n_nb_cnt, n_n_strip, w_buf(ns), sc_buf(ns), eng->unpack_stream);
                cudaEventRecord(eng->ev_unpack_done[ns], eng->unpack_stream);
            } else if (p_next != nullptr && !krt_proj_is_fused_prefill(*p_next, M)) {
                int ns = s ^ 1;
                if (eng->pf_slot_has_event[ns]) {
                    cudaStreamWaitEvent(eng->unpack_stream, eng->ev_igemm_done[ns], 0);
                }
                const int nxt_blk_n   = 16384 / p_next->blk_k;
                const int nxt_snb     = krt_calc_strip_nb(eng, *p_next);
                const int nxt_n_strip = min(p_next->N, nxt_snb * nxt_blk_n);
                krt_proj_unpack_strip_to_buf(eng, *p_next, 0, nxt_snb, nxt_n_strip, w_buf(ns), sc_buf(ns), eng->unpack_stream);
                cudaEventRecord(eng->ev_unpack_done[ns], eng->unpack_stream);
                has_prefetched = true;
            } else {
                has_prefetched = false;
            }
            krt_proj_igemm_strip_from_buf(eng, p_cur, n_start, n_strip, xq, xsc, w_buf(s), sc_buf(s), y_out, M, st);
            cudaEventRecord(eng->ev_igemm_done[s], st);
            eng->pf_slot_has_event[s] = true;
            s ^= 1;
        }
        cur_slot = s;
        if (p_cur.n_outliers > 0) {
            launch_krt_outlier_fixup_2d(
                p_cur.ol_n, p_cur.ol_k, p_cur.ol_dv, xq, xsc, p_cur.sv, y_out, p_cur.n_outliers, M, p_cur.N, p_cur.K, p_cur.blk_k, st);
        }
    }
};

static inline void krt_proj_run_batch(
    KrtEngine* eng, const KrtProjDesc& p,
    const int8_t* xq, const float* xsc, __nv_bfloat16* y_out, int M, cudaStream_t st
) {
    if (M == 1) {
        krt_proj_run_single_m1(eng, p, xq, xsc, y_out, st);
        return;
    }
    if ((p.rt_mode == 4 || p.rt_mode == 5 || p.rt_mode == 6) && M <= 16) {
        const KrtProjDesc* ps1[1] = {&p};
        __nv_bfloat16* ys1[1] = {y_out};
        krt_proj_run_multi_fast_mbatch(eng, 1, ps1, xq, xsc, ys1, M, st);
        return;
    }
    if (p.rt_mode == 3 && M <= 3) {
        for (int m = 0; m < M; ++m) {
            krt_proj_run_single_m1(
                eng, p,
                xq + (size_t)m * (size_t)p.K,
                xsc + (size_t)m * (size_t)p.n_kblk,
                y_out + (size_t)m * (size_t)p.N,
                st);
        }
        return;
    }
    int tile_stride_b = ((p.max_tile_bytes + 15) & ~15) + 16;
    if (p.rt_mode != 3 && p.rt_mode != 4 && p.rt_mode != 5 && p.rt_mode != 6 && M <= 8 && p.b_raw == 0) {
        int want_sk = (eng->prof.num_sms * 4 + p.n_nblk - 1) / max(1, p.n_nblk);
        int outer_sk = max(1, min(8, min(p.n_kblk, want_sk)));
        size_t smem_b = calc_m16_smem(p.rt_mode, p.is_rle0, p.is_rle1, p.blk_k, tile_stride_b);
        int n_nblk = p.n_nblk, N = p.N, n_kblk = p.n_kblk, k0 = p.k0;
        const uint8_t* rt_buf = p.rt_buf; const uint32_t* tile_off_16b = p.tile_off_16b;
        const uint32_t* info_mask_T = p.info_mask_T; const uint32_t* dither_T = p.dither_T; const uint16_t* prefix_popc_T = p.prefix_popc_T;
        const uint32_t* fast_w0 = p.fast_w0; const uint8_t* fast_l0 = p.fast_l0;
        const uint32_t* fast_w1 = p.fast_w1; const uint8_t* fast_l1 = p.fast_l1;
        CanonSlowDev s0 = p.slow0, s1 = p.slow1;
        const int32_t* x_i8_pack = (const int32_t*)xq; const float* x_blk_sc = xsc; const float* sv = p.sv;
        float* sk_buf = eng->d_sk_partials;
        if (p.rt_mode == 0) {
            if (p.blk_k == 128) KRT_DISPATCH_M16(0, 128, 0, 0);
            else                KRT_DISPATCH_M16(0,  64, 0, 0);
        } else if (p.rt_mode == 1) {
            if (p.blk_k == 128) KRT_DISPATCH_M16(1, 128, 0, 0);
            else                KRT_DISPATCH_M16(1,  64, 0, 0);
        } else if (p.is_rle0 && p.is_rle1) {
            if (p.blk_k == 128) KRT_DISPATCH_M16(2, 128, 1, 1);
            else                KRT_DISPATCH_M16(2,  64, 1, 1);
        } else {
            if (p.blk_k == 128) KRT_DISPATCH_M16(2, 128, 1, 0);
            else                KRT_DISPATCH_M16(2,  64, 1, 0);
        }
        if (p.n_outliers > 0) {
            launch_krt_outlier_fixup_2d(
                p.ol_n, p.ol_k, p.ol_dv, xq, xsc, p.sv, y_out, p.n_outliers, M, p.N, p.K, p.blk_k, st);
        }
    } else {
        krt_proj_run_prefill_stripped(eng, p, xq, xsc, y_out, M, st);
    }
}

static inline void krt_run_lmhead(
    KrtEngine* eng, const __nv_bfloat16* h_norm, float* out_logits, int M, cudaStream_t st
) {
    const KrtLmHeadDesc& lm = eng->lm_head;
    if (lm.w_pack == nullptr) return;
    int bx = (lm.vocab_size + 7) / 8;
    int K  = eng->cfg.hidden_size;
    if (lm.mode == 1) {
        k_krt_quant_row_i8_grp64<<<M, 256, 0, st>>>(h_norm, eng->d_lm_xq, eng->d_lm_xsc, eng->d_lm_gsum, M, K);
        if (M == 1) {
            size_t smem_x = ((size_t)(K >> 2) + (size_t)(K >> 6)) * sizeof(int32_t);
            ensure_smem(k_krt_q4_lmhead_softcap<1>, smem_x);
            k_krt_q4_lmhead_softcap<1><<<dim3(bx, 1, 1), 256, smem_x, st>>>(
                (const uint32_t*)lm.w_pack, (const __half*)lm.w_sc,
                (const int32_t*)eng->d_lm_xq, eng->d_lm_xsc, eng->d_lm_gsum,
                out_logits, lm.out_mult, lm.softcap, M, lm.vocab_size, K);
        } else if (M <= 4) {
            k_krt_q4_lmhead_softcap<4><<<dim3(bx, 1, 1), 256, 0, st>>>(
                (const uint32_t*)lm.w_pack, (const __half*)lm.w_sc,
                (const int32_t*)eng->d_lm_xq, eng->d_lm_xsc, eng->d_lm_gsum,
                out_logits, lm.out_mult, lm.softcap, M, lm.vocab_size, K);
        } else if (M <= 8) {
            k_krt_q4_lmhead_softcap<8><<<dim3(bx, 1, 1), 256, 0, st>>>(
                (const uint32_t*)lm.w_pack, (const __half*)lm.w_sc,
                (const int32_t*)eng->d_lm_xq, eng->d_lm_xsc, eng->d_lm_gsum,
                out_logits, lm.out_mult, lm.softcap, M, lm.vocab_size, K);
        } else {
            k_krt_q4_lmhead_softcap<16><<<dim3(bx, (M + 15) / 16, 1), 256, 0, st>>>(
                (const uint32_t*)lm.w_pack, (const __half*)lm.w_sc,
                (const int32_t*)eng->d_lm_xq, eng->d_lm_xsc, eng->d_lm_gsum,
                out_logits, lm.out_mult, lm.softcap, M, lm.vocab_size, K);
        }
    } else {
        k_krt_quant_row_i8_grp64<<<M, 256, 0, st>>>(h_norm, eng->d_lm_xq, eng->d_lm_xsc, nullptr, M, K);
        int K4 = K >> 2;
        if (M == 1) {
            k_krt_int8_lmhead_softcap<1><<<dim3(bx, 1, 1), 256, 0, st>>>(
                (const int32_t*)lm.w_pack, (const float*)lm.w_sc,
                (const int32_t*)eng->d_lm_xq, eng->d_lm_xsc,
                out_logits, lm.out_mult, lm.softcap, M, lm.vocab_size, K4);
        } else if (M <= 4) {
            k_krt_int8_lmhead_softcap<4><<<dim3(bx, 1, 1), 256, 0, st>>>(
                (const int32_t*)lm.w_pack, (const float*)lm.w_sc,
                (const int32_t*)eng->d_lm_xq, eng->d_lm_xsc,
                out_logits, lm.out_mult, lm.softcap, M, lm.vocab_size, K4);
        } else if (M <= 8) {
            k_krt_int8_lmhead_softcap<8><<<dim3(bx, 1, 1), 256, 0, st>>>(
                (const int32_t*)lm.w_pack, (const float*)lm.w_sc,
                (const int32_t*)eng->d_lm_xq, eng->d_lm_xsc,
                out_logits, lm.out_mult, lm.softcap, M, lm.vocab_size, K4);
        } else {
            k_krt_int8_lmhead_softcap<16><<<dim3(bx, (M + 15) / 16, 1), 256, 0, st>>>(
                (const int32_t*)lm.w_pack, (const float*)lm.w_sc,
                (const int32_t*)eng->d_lm_xq, eng->d_lm_xsc,
                out_logits, lm.out_mult, lm.softcap, M, lm.vocab_size, K4);
        }
    }
}

// ==============================================================================
// Pure C++ Layer Engine C API Exports
// ==============================================================================
KRT_EXPORT void* krt_engine_create(const KrtEngineConfig* cfg_in, int max_m) {
    if (!cfg_in) return nullptr;
    KrtEngine* eng = new KrtEngine();
    eng->cfg = *cfg_in;
    eng->max_m = max(max_m, 16);
    int dev = 0;
    cudaGetDevice(&dev);
    krt_probe_device_profile_impl(dev, &eng->prof);
    if (eng->cfg.ctas_per_sm <= 0) eng->cfg.ctas_per_sm = eng->prof.m1_ctas_per_sm;
    if (eng->cfg.kv_n_splits <= 0) {
        eng->cfg.kv_n_splits = (eng->prof.num_sms >= 60) ? 32 : ((eng->prof.num_sms >= 32) ? 16 : 8);
    }
    eng->layers.resize((size_t)eng->cfg.n_layers);
    eng->layer_kv_mode.assign((size_t)eng->cfg.n_layers, 0);
    eng->layer_loop_group.assign((size_t)eng->cfg.n_layers, -1);

    const size_t M = (size_t)eng->max_m;
    const size_t H = (size_t)eng->cfg.hidden_size;
    const size_t I = (size_t)eng->cfg.intermediate_size;
    const size_t QD = (size_t)eng->cfg.n_q_heads * (size_t)eng->cfg.head_dim;
    const size_t KD = (size_t)eng->cfg.n_kv_heads * (size_t)eng->cfg.head_dim;
    const size_t max_k = (I > QD) ? ((I > H) ? I : H) : ((QD > H) ? QD : H);
    const size_t max_nb = ((4 * I + QD + H) / 128) + 64;

    cudaMalloc(&eng->d_res,        M * H  * sizeof(__nv_bfloat16));
    cudaMalloc(&eng->d_res_alt,    M * H  * sizeof(__nv_bfloat16));
    cudaMalloc(&eng->d_q,          M * QD * sizeof(__nv_bfloat16));
    cudaMalloc(&eng->d_k,          M * KD * sizeof(__nv_bfloat16));
    cudaMalloc(&eng->d_v,          M * KD * sizeof(__nv_bfloat16));
    cudaMalloc(&eng->d_agate,      M * QD * sizeof(__nv_bfloat16));
    cudaMalloc(&eng->d_attn_out,   M * QD * sizeof(__nv_bfloat16));
    cudaMalloc(&eng->d_proj_out,   M * H  * sizeof(__nv_bfloat16));
    cudaMalloc(&eng->d_mlp_gate,   M * I  * sizeof(__nv_bfloat16));
    cudaMalloc(&eng->d_mlp_up,     M * I  * sizeof(__nv_bfloat16));
    cudaMalloc(&eng->d_final_h,    M * H  * sizeof(__nv_bfloat16));
    cudaMalloc(&eng->d_xq_multi,   4 * M * H * sizeof(int8_t));
    cudaMalloc(&eng->d_sc_multi,   4 * M * (H / 64) * sizeof(float));
    cudaMalloc(&eng->d_xq_bat,     M * max_k * sizeof(int8_t));
    cudaMalloc(&eng->d_sc_bat,     M * (max_k / 64) * sizeof(float));
    // Analytical Stream-K partial buffer sizing (Lean 4 Theorem 22): guaranteed in-bounds for M=1..16 across all SM counts
    const size_t max_fused_nb = max((size_t)2 * ((I + 127) / 128), (size_t)2 * ((QD + 127) / 128) + (size_t)2 * ((KD + 127) / 128)) + 8u;
    const size_t sk_m16_need  = ((size_t)eng->prof.num_sms * 16u + 3u * max_fused_nb) * 16u * 128u;
    const size_t sk_m8_need   = ((size_t)eng->prof.num_sms * 24u + 3u * max_fused_nb) * 8u * 128u;
    size_t sk_elems = max(
        max(max_nb * KRT_MAX_STREAMK_SPLITS * 256u, max((size_t)16 * 16 * max(I, H), (size_t)5242880u)),
        max(sk_m16_need, sk_m8_need) + 65536u);
    eng->sk_partials_elems = sk_elems;
    const size_t max_w_elems = max(I, QD) * H;
    // Adaptive N-Strip unpack buffer: full projection when VRAM has headroom (>2.5 GiB free or >=24 GB GPU)
    // to eliminate multi-strip A-reload overhead; 32 MiB L2-resident strip on tight 16 GB WDDM GPUs (~101 MiB saved!).
    size_t free_vram = 0u, total_vram = 0u;
    const bool got_mem = (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess);
    const size_t min_strip_elems = (size_t)512u * max_k;
    const bool tight_wddm = (eng->prof.vram_tier == 1) && got_mem && (free_vram <= (size_t)2560u * 1024u * 1024u);
    const size_t l2_strip_target = tight_wddm ? ((size_t)32u * 1024u * 1024u) : max_w_elems;
    const size_t w_unpack_elems  = max(min_strip_elems, min(max_w_elems, l2_strip_target));
    eng->w_unpack_cap_elems = w_unpack_elems;
    cudaMalloc(&eng->d_sk_partials, sk_elems * sizeof(float));
    cudaMalloc(&eng->d_sk_done,     (size_t)2 * max_nb * sizeof(int32_t));
    cudaMemset(eng->d_sk_done, 0,   (size_t)2 * max_nb * sizeof(int32_t));
    cudaMalloc(&eng->d_w_unpack,    w_unpack_elems * sizeof(int8_t));
    cudaMalloc(&eng->d_tile_sc,     (max_w_elems / 16384 + 64) * sizeof(float));
    bool allow_pingpong = (eng->prof.vram_tier == 0);
    if (eng->prof.vram_tier == 1 && got_mem) {
        allow_pingpong = (free_vram > (size_t)1200u * 1024u * 1024u);
    }
    if (allow_pingpong) {
        if (cudaMalloc(&eng->d_w_unpack_alt, w_unpack_elems * sizeof(int8_t)) == cudaSuccess &&
            cudaMalloc(&eng->d_tile_sc_alt, (max_w_elems / 16384 + 64) * sizeof(float)) == cudaSuccess &&
            cudaStreamCreateWithFlags(&eng->unpack_stream, cudaStreamNonBlocking) == cudaSuccess) {
            cudaEventCreateWithFlags(&eng->ev_unpack_done[0], cudaEventDisableTiming);
            cudaEventCreateWithFlags(&eng->ev_unpack_done[1], cudaEventDisableTiming);
            cudaEventCreateWithFlags(&eng->ev_igemm_done[0],  cudaEventDisableTiming);
            cudaEventCreateWithFlags(&eng->ev_igemm_done[1],  cudaEventDisableTiming);
        } else {
            if (eng->d_w_unpack_alt) { cudaFree(eng->d_w_unpack_alt); eng->d_w_unpack_alt = nullptr; }
            if (eng->d_tile_sc_alt)  { cudaFree(eng->d_tile_sc_alt);  eng->d_tile_sc_alt  = nullptr; }
            if (eng->unpack_stream)  { cudaStreamDestroy(eng->unpack_stream); eng->unpack_stream = nullptr; }
        }
    }
    eng->spec_n_splits = min(eng->cfg.kv_n_splits, 16);
    size_t part_slots = max((size_t)eng->cfg.kv_n_splits, (size_t)16 * (size_t)eng->spec_n_splits);
    cudaMalloc(&eng->d_part_o,     (size_t)eng->cfg.n_q_heads * part_slots * eng->cfg.head_dim * sizeof(float));
    cudaMalloc(&eng->d_part_m,     (size_t)eng->cfg.n_q_heads * part_slots * sizeof(float));
    cudaMalloc(&eng->d_part_l,     (size_t)eng->cfg.n_q_heads * part_slots * sizeof(float));
    cudaMalloc(&eng->d_lm_xq,      M * H * sizeof(int8_t));
    cudaMalloc(&eng->d_lm_xsc,     M * sizeof(float));
    cudaMalloc(&eng->d_lm_gsum,    M * (H / 64) * sizeof(int32_t));
    cudaMalloc(&eng->d_tap_hidden,  M * H  * sizeof(__nv_bfloat16));
    cudaMalloc(&eng->d_tap_query_q, M * KD * sizeof(float));
    if (eng->cfg.sparse_topk_pages > 0) {
        cudaMalloc(&eng->d_page_sc,   (size_t)eng->cfg.n_kv_heads * eng->max_pages_sp * sizeof(float));
        cudaMalloc(&eng->d_act_pages, (size_t)eng->cfg.n_kv_heads * eng->cfg.sparse_topk_pages * sizeof(int32_t));
        cudaMalloc(&eng->d_n_act,     (size_t)eng->cfg.n_kv_heads * sizeof(int32_t));
    }
    return (void*)eng;
}

KRT_EXPORT void krt_engine_destroy(void* handle) {
    if (!handle) return;
    KrtEngine* eng = (KrtEngine*)handle;
    cudaFree(eng->d_res); cudaFree(eng->d_res_alt); cudaFree(eng->d_q); cudaFree(eng->d_k); cudaFree(eng->d_v);
    cudaFree(eng->d_agate); cudaFree(eng->d_attn_out); cudaFree(eng->d_proj_out);
    cudaFree(eng->d_mlp_gate); cudaFree(eng->d_mlp_up); cudaFree(eng->d_final_h);
    cudaFree(eng->d_xq_multi); cudaFree(eng->d_sc_multi); cudaFree(eng->d_xq_bat); cudaFree(eng->d_sc_bat);
    cudaFree(eng->d_sk_partials); cudaFree(eng->d_sk_done); cudaFree(eng->d_w_unpack); cudaFree(eng->d_tile_sc);
    if (eng->d_w_unpack_alt) cudaFree(eng->d_w_unpack_alt);
    if (eng->d_tile_sc_alt)  cudaFree(eng->d_tile_sc_alt);
    if (eng->ev_unpack_done[0]) cudaEventDestroy(eng->ev_unpack_done[0]);
    if (eng->ev_unpack_done[1]) cudaEventDestroy(eng->ev_unpack_done[1]);
    if (eng->ev_igemm_done[0])  cudaEventDestroy(eng->ev_igemm_done[0]);
    if (eng->ev_igemm_done[1])  cudaEventDestroy(eng->ev_igemm_done[1]);
    if (eng->unpack_stream)     cudaStreamDestroy(eng->unpack_stream);
    cudaFree(eng->d_part_o); cudaFree(eng->d_part_m); cudaFree(eng->d_part_l);
    cudaFree(eng->d_lm_xq); cudaFree(eng->d_lm_xsc); cudaFree(eng->d_lm_gsum);
    if (eng->d_tap_hidden) cudaFree(eng->d_tap_hidden);
    if (eng->d_tap_query_q) cudaFree(eng->d_tap_query_q);
    if (eng->d_page_sc) cudaFree(eng->d_page_sc);
    if (eng->d_act_pages) cudaFree(eng->d_act_pages);
    if (eng->d_n_act) cudaFree(eng->d_n_act);
    delete eng;
}

KRT_EXPORT int krt_engine_set_layer(void* handle, int layer_idx, const KrtLayerDesc* layer_desc) {
    if (!handle || !layer_desc) return -1;
    KrtEngine* eng = (KrtEngine*)handle;
    if (layer_idx < 0 || layer_idx >= eng->cfg.n_layers) return -2;
    eng->layers[(size_t)layer_idx] = *layer_desc;
    return 0;
}

KRT_EXPORT int krt_engine_set_final_and_lmhead(
    void* handle, const void* final_norm_w_bf16, const KrtLmHeadDesc* lm_desc
) {
    if (!handle) return -1;
    KrtEngine* eng = (KrtEngine*)handle;
    eng->final_norm_w = (const __nv_bfloat16*)final_norm_w_bf16;
    if (lm_desc) eng->lm_head = *lm_desc;
    return 0;
}

KRT_EXPORT void krt_engine_set_lut_mode(void* handle, int lut_mode, int ctas_per_sm) {
    if (!handle) return;
    KrtEngine* eng = (KrtEngine*)handle;
    eng->cfg.lut_mode = lut_mode;
    if (ctas_per_sm > 0) eng->cfg.ctas_per_sm = ctas_per_sm;
}

KRT_EXPORT int krt_engine_set_v3_taps(void* handle, int tap_layer_idx, int last_global_layer_idx) {
    if (!handle) return -1;
    KrtEngine* eng = (KrtEngine*)handle;
    eng->tap_layer_idx = tap_layer_idx;
    eng->last_global_layer_idx = last_global_layer_idx;
    return 0;
}

KRT_EXPORT int krt_engine_get_tap_ptrs(void* handle, void** out_tap_hidden_bf16, void** out_tap_query_q_f32) {
    if (!handle) return -1;
    KrtEngine* eng = (KrtEngine*)handle;
    if (out_tap_hidden_bf16) *out_tap_hidden_bf16 = (void*)eng->d_tap_hidden;
    if (out_tap_query_q_f32) *out_tap_query_q_f32 = (void*)eng->d_tap_query_q;
    return 0;
}

KRT_EXPORT int krt_engine_set_layer_v3_meta(void* handle, int layer_idx, int kv_mode, int loop_group_id) {
    if (!handle) return -1;
    KrtEngine* eng = (KrtEngine*)handle;
    if (layer_idx < 0 || layer_idx >= eng->cfg.n_layers) return -2;
    eng->layer_kv_mode[(size_t)layer_idx] = kv_mode;
    eng->layer_loop_group[(size_t)layer_idx] = loop_group_id;
    return 0;
}

KRT_EXPORT int krt_engine_set_swa_ring_cap(void* handle, int swa_ring_cap) {
    if (!handle) return -1;
    KrtEngine* eng = (KrtEngine*)handle;
    eng->swa_ring_cap = swa_ring_cap;
    return 0;
}

KRT_EXPORT int krt_engine_set_ps_fast_table(void* handle, int blk_k, const void* ps_fast_tbl_u32) {
    if (!handle) return -1;
    KrtEngine* eng = (KrtEngine*)handle;
    if (blk_k == 128) eng->ps_fast_tbl_k128 = (const uint32_t*)ps_fast_tbl_u32;
    else              eng->ps_fast_tbl_k64  = (const uint32_t*)ps_fast_tbl_u32;
    return 0;
}

// Internal unified M=1 decode implementation supporting both v2 and v3 (Halo ring slot + async double-buffered candidates + semantic taps)
static inline void krt_engine_decode_step_impl(
    KrtEngine*     eng,
    const void*    emb_in_bf16,        // [1, hidden_size]
    const int32_t* block_table,        // [max_pages]
    const int32_t* pos_gpu,            // [1] monotonic RoPE position (0-based)
    const int32_t* cur_len_gpu,        // [1] valid KV span (Option 1: pos+1; Halo: desk_len)
    const int32_t* kv_write_slot_gpu,  // optional [1] explicit KV write slot (Halo circular ring; nullptr = pos_gpu)
    const int32_t* ext_cand_pages_dbl, // optional [2, n_kv_heads, ext_cand_stride] async double-buffered active pages
    const int32_t* ext_cand_n_dbl,     // optional [2, n_kv_heads]
    const int32_t* ext_cand_buf_idx,   // optional [1] active buffer selector (0 or 1, swapped atomically on side stream!)
    int            ext_cand_stride,
    float*         out_logits_f32,
    int32_t*       out_tok_i32,
    cudaStream_t   st
) {
    const KrtEngineConfig& c = eng->cfg;
    const int H = c.hidden_size;

    __nv_bfloat16* res_cur = eng->d_res;
    __nv_bfloat16* res_nxt = eng->d_res_alt;

    // 0. Embed RMSNorm (or direct copy into residual buffer)
    if (c.has_embed_norm) {
        k_krt_rmsnorm_bf16<<<1, 256, 0, st>>>((const __nv_bfloat16*)emb_in_bf16, nullptr, res_cur, c.rms_norm_eps, 0.0f, 1, H);
    } else {
        cudaMemcpyAsync(res_cur, emb_in_bf16, (size_t)H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
    }

    if (c.n_layers > 0) {
        const KrtLayerDesc& ly0 = eng->layers[0];
        const int n_qkv0 = ly0.has_attn_gate ? 4 : 3;
        const KrtProjDesc &pq0 = ly0.projs[0], &pk0 = ly0.projs[1], &pv0 = ly0.projs[2], &pg0 = ly0.projs[3];
        const KrtProjDesc* qkv0_ps[4] = {&pq0, &pk0, &pv0, &pg0};
        if (krt_group_shared_rowsc(n_qkv0, qkv0_ps)) {
            krt_launch_prep_multi_rowsc(res_cur, ly0.input_ln_w, c.rms_norm_eps, c.norm_w_offset, pq0.su, eng->d_xq_multi, eng->d_sc_multi, 1, H, st);
        } else if (pq0.blk_k == 128) {
            dispatch_prep_multi_adaptive<1, 128>(
                res_cur, ly0.input_ln_w, c.rms_norm_eps, c.norm_w_offset,
                pq0.su, pk0.su, pv0.su, ly0.has_attn_gate ? pg0.su : nullptr,
                pq0.s2, pk0.s2, pv0.s2, ly0.has_attn_gate ? pg0.s2 : nullptr,
                eng->d_xq_multi, eng->d_sc_multi, nullptr, n_qkv0, 1, H, st);
        } else {
            dispatch_prep_multi_adaptive<1, 64>(
                res_cur, ly0.input_ln_w, c.rms_norm_eps, c.norm_w_offset,
                pq0.su, pk0.su, pv0.su, ly0.has_attn_gate ? pg0.su : nullptr,
                pq0.s2, pk0.s2, pv0.s2, ly0.has_attn_gate ? pg0.s2 : nullptr,
                eng->d_xq_multi, eng->d_sc_multi, nullptr, n_qkv0, 1, H, st);
        }
    }

    for (int li = 0; li < c.n_layers; ++li) {
        const KrtLayerDesc& ly = eng->layers[(size_t)li];
        const int n_qkv = ly.has_attn_gate ? 4 : 3;
        const KrtProjDesc& pq = ly.projs[0];
        const KrtProjDesc& pk = ly.projs[1];
        const KrtProjDesc& pv = ly.projs[2];
        const KrtProjDesc& pg = ly.projs[3];
        const KrtProjDesc& po = ly.projs[4];
        const KrtProjDesc& pmg = ly.projs[5];
        const KrtProjDesc& pmu = ly.projs[6];
        const KrtProjDesc& pmd = ly.projs[7];

        // 1. Q+K+V+(AttnGate) Fused Stream-K M=1 PCLQ
        const KrtProjDesc* qkv_ps[4] = {&pq, &pk, &pv, &pg};
        __nv_bfloat16* qkv_ys[4] = {eng->d_q, eng->d_k, eng->d_v, eng->d_agate};
        krt_proj_run_multi_m1(eng, n_qkv, qkv_ps, eng->d_xq_multi, eng->d_sc_multi, qkv_ys, st);

        // 2. Fused QK-Norm + qk_scale + RoPE + Paged KV Write (kv_mode=1: Halo ring slot; kv_mode=2: SWA circular ring!)
        const int kv_mode = eng->layer_kv_mode[(size_t)li];
        const int32_t* kv_slot_ptr = (kv_mode == 1) ? kv_write_slot_gpu : nullptr;
        const int swa_rcap   = (kv_mode == 2) ? eng->swa_ring_cap : 0;
        const int swa_rpages = (swa_rcap > 0) ? (swa_rcap / KRT_PAGE_SIZE) : 0;
        const int32_t* dec_len_ptr = (kv_mode == 2) ? pos_gpu : cur_len_gpu;
        const int dec_len_bias     = (kv_mode == 2) ? 1 : 0;
        const int dec_sw           = (kv_mode == 1) ? 0 : ly.sliding_window;
        krt_dispatch_qknorm_rope_kv_write(
            eng->d_q, eng->d_k, eng->d_v, ly.kv, block_table, nullptr, pos_gpu, kv_slot_ptr,
            1, c.n_q_heads, c.n_kv_heads, c.head_dim,
            c.rms_norm_eps, ly.has_qk_norm ? c.qk_scale_factor : 1.0f, ly.rope_theta, ly.has_qk_norm, st, swa_rcap);

        // Optional v3 zero-copy query tap on last global attention layer for Noesis-Halo TBCR
        if (li == eng->last_global_layer_idx && eng->d_tap_query_q != nullptr) {
            k_krt_gqa_query_mean_f32<<<dim3(1, c.n_kv_heads, 1), 128, 0, st>>>(
                eng->d_q, eng->d_tap_query_q, 1, c.n_q_heads, c.n_kv_heads, c.head_dim);
        }

        // 3. Optional Long-Context Sparse KV Page Pruner (Option 1 full O(T) mode, global layers only)
        const int32_t* act_pages_ptr = nullptr;
        const int32_t* n_act_ptr = nullptr;
        const int32_t* buf_idx_ptr = nullptr;
        int act_stride = c.sparse_topk_pages;
        if (ext_cand_pages_dbl != nullptr && ext_cand_n_dbl != nullptr && ly.sliding_window == 0 && kv_mode == 0) {
            act_pages_ptr = ext_cand_pages_dbl;
            n_act_ptr     = ext_cand_n_dbl;
            buf_idx_ptr   = ext_cand_buf_idx;
            act_stride    = ext_cand_stride;
        } else if (c.sparse_topk_pages > 0 && ly.kv.page_centroids != nullptr && ly.sliding_window == 0 && kv_mode == 0) {
            k_krt_sparse_kv_prune_pages<<<c.n_kv_heads, 256, 0, st>>>(
                eng->d_q, ly.kv.page_centroids, ly.kv.page_aabbs, block_table, cur_len_gpu,
                eng->d_page_sc, eng->d_act_pages, eng->d_n_act,
                c.n_q_heads, c.n_kv_heads, c.head_dim,
                0, c.sparse_sink_pages, c.sparse_recent_pages, c.sparse_topk_pages);
            act_pages_ptr = eng->d_act_pages;
            n_act_ptr = eng->d_n_act;
        }

        // 4. 16:1 GQA-Grouped Split-KV Paged Flash Decode + Fused Combine & Sigmoid(AttnGate) & Q_L(o_proj)!
        if (!krt_is_fitq2_rowsc(po) && (size_t)po.K * sizeof(float) <= (size_t)eng->prof.max_smem_optin) {
            #define KRT_LAUNCH_DEC_SPLIT(KVD, HD) \
                k_krt_gqa_paged_flash_decode_split<KVD, HD><<<dim3(c.n_kv_heads, c.kv_n_splits, 1), 128, 0, st>>>( \
                    eng->d_q, ly.kv, block_table, dec_len_ptr, act_pages_ptr, n_act_ptr, \
                    eng->d_part_o, eng->d_part_m, eng->d_part_l, c.n_q_heads, c.n_kv_heads, c.kv_n_splits, \
                    dec_sw, c.attn_scale, act_stride, buf_idx_ptr, swa_rpages, dec_len_bias)
            if (c.head_dim == 128) {
                if      (ly.kv.kv_dtype == KRT_KV_BF16)     KRT_LAUNCH_DEC_SPLIT(KRT_KV_BF16, 128);
                else if (ly.kv.kv_dtype == KRT_KV_FP8_E4M3) KRT_LAUNCH_DEC_SPLIT(KRT_KV_FP8_E4M3, 128);
                else if (ly.kv.kv_dtype == KRT_KV_INT8)     KRT_LAUNCH_DEC_SPLIT(KRT_KV_INT8, 128);
                else                                        KRT_LAUNCH_DEC_SPLIT(KRT_KV_Q4, 128);
            } else if (c.head_dim == 64) {
                if      (ly.kv.kv_dtype == KRT_KV_BF16)     KRT_LAUNCH_DEC_SPLIT(KRT_KV_BF16, 64);
                else if (ly.kv.kv_dtype == KRT_KV_FP8_E4M3) KRT_LAUNCH_DEC_SPLIT(KRT_KV_FP8_E4M3, 64);
                else if (ly.kv.kv_dtype == KRT_KV_INT8)     KRT_LAUNCH_DEC_SPLIT(KRT_KV_INT8, 64);
                else                                        KRT_LAUNCH_DEC_SPLIT(KRT_KV_Q4, 64);
            } else {
                if      (ly.kv.kv_dtype == KRT_KV_BF16)     KRT_LAUNCH_DEC_SPLIT(KRT_KV_BF16, 256);
                else if (ly.kv.kv_dtype == KRT_KV_FP8_E4M3) KRT_LAUNCH_DEC_SPLIT(KRT_KV_FP8_E4M3, 256);
                else if (ly.kv.kv_dtype == KRT_KV_INT8)     KRT_LAUNCH_DEC_SPLIT(KRT_KV_INT8, 256);
                else                                        KRT_LAUNCH_DEC_SPLIT(KRT_KV_Q4, 256);
            }
            #undef KRT_LAUNCH_DEC_SPLIT
            if (ly.has_attn_gate) {
                if (po.blk_k == 128) dispatch_gqa_combine_and_prep_o<1, 128>(eng->d_part_o, eng->d_part_m, eng->d_part_l, eng->d_agate, po.su, po.s2, eng->d_xq_bat, eng->d_sc_bat, c.n_q_heads, c.kv_n_splits, c.head_dim, po.K, st);
                else                 dispatch_gqa_combine_and_prep_o<1,  64>(eng->d_part_o, eng->d_part_m, eng->d_part_l, eng->d_agate, po.su, po.s2, eng->d_xq_bat, eng->d_sc_bat, c.n_q_heads, c.kv_n_splits, c.head_dim, po.K, st);
            } else {
                if (po.blk_k == 128) dispatch_gqa_combine_and_prep_o<0, 128>(eng->d_part_o, eng->d_part_m, eng->d_part_l, nullptr, po.su, po.s2, eng->d_xq_bat, eng->d_sc_bat, c.n_q_heads, c.kv_n_splits, c.head_dim, po.K, st);
                else                 dispatch_gqa_combine_and_prep_o<0,  64>(eng->d_part_o, eng->d_part_m, eng->d_part_l, nullptr, po.su, po.s2, eng->d_xq_bat, eng->d_sc_bat, c.n_q_heads, c.kv_n_splits, c.head_dim, po.K, st);
            }
        } else {
            krt_dispatch_gqa_paged_decode(
                eng->d_q, ly.kv, block_table, dec_len_ptr, act_pages_ptr, n_act_ptr,
                eng->d_part_o, eng->d_part_m, eng->d_part_l, eng->d_attn_out,
                c.n_q_heads, c.n_kv_heads, c.head_dim, c.kv_n_splits,
                dec_sw, c.attn_scale, act_stride, st, buf_idx_ptr, swa_rpages, dec_len_bias);
            krt_prep_single_dispatch(po, ly.has_attn_gate ? 2 : 0, eng->d_attn_out, ly.has_attn_gate ? eng->d_agate : nullptr, eng->d_xq_bat, eng->d_sc_bat, 1, st);
        }

        // 5. o_proj Stream-K M=1 PCLQ + Fused 4-in-1 (PostAttnNorm + ResAdd + PreFFNNorm + Gate/Up Multi Q_L)!
        krt_proj_run_single_m1(eng, po, eng->d_xq_bat, eng->d_sc_bat, eng->d_proj_out, st);
        const KrtProjDesc* mlp_ps[2] = {&pmg, &pmu};
        if (krt_group_shared_rowsc(2, mlp_ps)) {
            krt_launch_postnorm_res_and_prep_rowsc(
                res_cur, eng->d_proj_out, ly.post_attn_ln_w, c.post_norm_eps, c.norm_w_offset,
                ly.pre_ffn_ln_w, c.rms_norm_eps, pmg.su, eng->d_xq_multi, eng->d_sc_multi, 1, H, st);
        } else {
            if (pmg.blk_k == 128) {
                dispatch_postnorm_res_and_prep_multi<128>(
                    res_cur, res_nxt, eng->d_proj_out, ly.post_attn_ln_w, c.post_norm_eps, c.norm_w_offset,
                    ly.pre_ffn_ln_w, c.rms_norm_eps, c.norm_w_offset,
                    pmg.su, pmu.su, nullptr, nullptr, pmg.s2, pmu.s2, nullptr, nullptr,
                    eng->d_xq_multi, eng->d_sc_multi, 2, 1, H, st);
            } else {
                dispatch_postnorm_res_and_prep_multi<64>(
                    res_cur, res_nxt, eng->d_proj_out, ly.post_attn_ln_w, c.post_norm_eps, c.norm_w_offset,
                    ly.pre_ffn_ln_w, c.rms_norm_eps, c.norm_w_offset,
                    pmg.su, pmu.su, nullptr, nullptr, pmg.s2, pmu.s2, nullptr, nullptr,
                    eng->d_xq_multi, eng->d_sc_multi, 2, 1, H, st);
            }
            { __nv_bfloat16* tmp = res_cur; res_cur = res_nxt; res_nxt = tmp; }
        }

        // 6. Gate+Up Fused Stream-K M=1 PCLQ
        __nv_bfloat16* mlp_ys[2] = {eng->d_mlp_gate, eng->d_mlp_up};
        krt_proj_run_multi_m1(eng, 2, mlp_ps, eng->d_xq_multi, eng->d_sc_multi, mlp_ys, st);

        // 7. Fused SiLU(Gate)*Up + Q_L for down_proj
        krt_prep_single_dispatch(pmd, 1, eng->d_mlp_gate, eng->d_mlp_up, eng->d_xq_bat, eng->d_sc_bat, 1, st);

        // 8. down_proj Stream-K M=1 PCLQ + Fused 4-in-1 with NEXT layer Pre-Attn (or Final Norm at L-1)!
        krt_proj_run_single_m1(eng, pmd, eng->d_xq_bat, eng->d_sc_bat, eng->d_proj_out, st);
        if (li + 1 < c.n_layers) {
            const KrtLayerDesc& lyn = eng->layers[(size_t)(li + 1)];
            const int n_qkvn = lyn.has_attn_gate ? 4 : 3;
            const KrtProjDesc &pqn = lyn.projs[0], &pkn = lyn.projs[1], &pvn = lyn.projs[2], &pgn = lyn.projs[3];
            const KrtProjDesc* qkvn_ps[4] = {&pqn, &pkn, &pvn, &pgn};
            if (krt_group_shared_rowsc(n_qkvn, qkvn_ps)) {
                krt_launch_postnorm_res_and_prep_rowsc(
                    res_cur, eng->d_proj_out, ly.post_ffn_ln_w, c.post_norm_eps, c.norm_w_offset,
                    lyn.input_ln_w, c.rms_norm_eps, pqn.su, eng->d_xq_multi, eng->d_sc_multi, 1, H, st);
            } else {
                if (pqn.blk_k == 128) {
                    dispatch_postnorm_res_and_prep_multi<128>(
                        res_cur, res_nxt, eng->d_proj_out, ly.post_ffn_ln_w, c.post_norm_eps, c.norm_w_offset,
                        lyn.input_ln_w, c.rms_norm_eps, c.norm_w_offset,
                        pqn.su, pkn.su, pvn.su, lyn.has_attn_gate ? pgn.su : nullptr,
                        pqn.s2, pkn.s2, pvn.s2, lyn.has_attn_gate ? pgn.s2 : nullptr,
                        eng->d_xq_multi, eng->d_sc_multi, n_qkvn, 1, H, st);
                } else {
                    dispatch_postnorm_res_and_prep_multi<64>(
                        res_cur, res_nxt, eng->d_proj_out, ly.post_ffn_ln_w, c.post_norm_eps, c.norm_w_offset,
                        lyn.input_ln_w, c.rms_norm_eps, c.norm_w_offset,
                        pqn.su, pkn.su, pvn.su, lyn.has_attn_gate ? pgn.su : nullptr,
                        pqn.s2, pkn.s2, pvn.s2, lyn.has_attn_gate ? pgn.s2 : nullptr,
                        eng->d_xq_multi, eng->d_sc_multi, n_qkvn, 1, H, st);
                }
                { __nv_bfloat16* tmp = res_cur; res_cur = res_nxt; res_nxt = tmp; }
            }
            // Zero-copy 70%-depth semantic hidden tap for Noesis-Halo v2 (100% CUDA Graph safe!)
            if (li == eng->tap_layer_idx && eng->d_tap_hidden != nullptr) {
                cudaMemcpyAsync(eng->d_tap_hidden, res_cur, (size_t)H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
            }
        } else {
            k_krt_postnorm_res_finalnorm_bf16<<<1, 256, 0, st>>>(
                res_cur, eng->d_proj_out, ly.post_ffn_ln_w, c.post_norm_eps, c.norm_w_offset,
                eng->final_norm_w, c.rms_norm_eps, c.final_norm_w_offset, eng->d_final_h, 1, H);
            if (li == eng->tap_layer_idx && eng->d_tap_hidden != nullptr) {
                cudaMemcpyAsync(eng->d_tap_hidden, eng->d_final_h, (size_t)H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
            }
        }
    }

    if (c.n_layers == 0) {
        k_krt_rmsnorm_bf16<<<1, 256, 0, st>>>(res_cur, eng->final_norm_w, eng->d_final_h, c.rms_norm_eps, c.final_norm_w_offset, 1, H);
    }
    if (out_logits_f32 != nullptr && eng->lm_head.w_pack != nullptr) {
        krt_run_lmhead(eng, eng->d_final_h, out_logits_f32, 1, st);
        if (out_tok_i32 != nullptr) {
            k_krt_argmax_f32<<<1, 256, 0, st>>>(out_logits_f32, out_tok_i32, 1, eng->lm_head.vocab_size);
        }
    }
}

// Pure C++/CUDA M=1 Decode Step (v2 backward-compatible entry point)
KRT_EXPORT void krt_engine_decode_step(
    void*          handle,
    const void*    emb_in_bf16,
    const int32_t* block_table,
    const int32_t* pos_gpu,
    const int32_t* cur_len_gpu,
    float*         out_logits_f32,
    int32_t*       out_tok_i32,
    void*          stream
) {
    krt_engine_decode_step_impl(
        (KrtEngine*)handle, emb_in_bf16, block_table, pos_gpu, cur_len_gpu,
        nullptr, nullptr, nullptr, nullptr, 0, out_logits_f32, out_tok_i32, (cudaStream_t)stream);
}

// Pure C++/CUDA M=1 Decode Step v3 (Noesis-Halo Ring Slot + Async Double-Buffered Candidates + Taps)
KRT_EXPORT void krt_engine_decode_step_v3(
    void*          handle,
    const void*    emb_in_bf16,
    const int32_t* block_table,
    const int32_t* pos_gpu,
    const int32_t* cur_len_gpu,
    const int32_t* kv_write_slot_gpu,
    const int32_t* ext_cand_pages_dbl,
    const int32_t* ext_cand_n_dbl,
    const int32_t* ext_cand_buf_idx,
    int            ext_cand_stride,
    float*         out_logits_f32,
    int32_t*       out_tok_i32,
    void*          stream
) {
    krt_engine_decode_step_impl(
        (KrtEngine*)handle, emb_in_bf16, block_table, pos_gpu, cur_len_gpu,
        kv_write_slot_gpu, ext_cand_pages_dbl, ext_cand_n_dbl, ext_cand_buf_idx, ext_cand_stride,
        out_logits_f32, out_tok_i32, (cudaStream_t)stream);
}

// Internal unified batch forward supporting v2 Full O(T) AND v3 Noesis-Halo Working Desk + SWA Circular Ring
static inline void krt_engine_forward_batch_impl(
    KrtEngine*     eng,
    const void*    emb_in_bf16,      // [M, hidden_size]
    int            M,
    const int32_t* block_table,      // [max_pages]
    const int32_t* pos_ids,          // [M] RoPE positions (optional when tree_mask == nullptr)
    const int32_t* kv_slots,         // [M] explicit KV logical slots (for Halo global layers or branching trees)
    const uint32_t* tree_mask,       // [M] bitmask for speculative tree verify (nullptr = causal prefill)
    int            prefix_len,       // prefix KV len for tree_mask != nullptr
    int            start_pos,        // start_pos for causal prefill (used when pos_ids == nullptr)
    int            halo_desk_len,    // >0 activates Halo circular ring prefill on layer_kv_mode==1
    int            halo_window_base, // Halo circular window start slot
    int            halo_window_size, // Halo circular window length
    int            halo_ring_start,  // chunk start offset in [0..window_size), or <0 for initial sink chunk
    float*         out_logits_f32,   // [M, V] if logits_last_only==0 else [1, V]
    int            logits_last_only, // 1 for prefill (only compute last token logits), 0 for spec verify
    cudaStream_t   st
) {
    const KrtEngineConfig& c = eng->cfg;
    const int H = c.hidden_size;

    __nv_bfloat16* res_cur = eng->d_res;
    __nv_bfloat16* res_nxt = eng->d_res_alt;

    if (c.has_embed_norm) {
        k_krt_rmsnorm_bf16<<<M, 256, 0, st>>>((const __nv_bfloat16*)emb_in_bf16, nullptr, res_cur, c.rms_norm_eps, 0.0f, M, H);
    } else {
        cudaMemcpyAsync(res_cur, emb_in_bf16, (size_t)M * H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
    }

    KrtPrefillAsyncPipe pf_pipe(eng, M);
    if (c.n_layers > 0) {
        const KrtLayerDesc& ly0 = eng->layers[0];
        const int n_qkv0 = ly0.has_attn_gate ? 4 : 3;
        const KrtProjDesc &pq0 = ly0.projs[0], &pk0 = ly0.projs[1], &pv0 = ly0.projs[2], &pg0 = ly0.projs[3];
        const KrtProjDesc* qkv0_ps[4] = {&pq0, &pk0, &pv0, &pg0};
        if (krt_group_shared_rowsc(n_qkv0, qkv0_ps)) {
            krt_launch_prep_multi_rowsc(res_cur, ly0.input_ln_w, c.rms_norm_eps, c.norm_w_offset, pq0.su, eng->d_xq_multi, eng->d_sc_multi, M, H, st);
        } else if (pq0.blk_k == 128) {
            dispatch_prep_multi_adaptive<1, 128>(
                res_cur, ly0.input_ln_w, c.rms_norm_eps, c.norm_w_offset,
                pq0.su, pk0.su, pv0.su, ly0.has_attn_gate ? pg0.su : nullptr,
                pq0.s2, pk0.s2, pv0.s2, ly0.has_attn_gate ? pg0.s2 : nullptr,
                eng->d_xq_multi, eng->d_sc_multi, nullptr, n_qkv0, M, H, st);
        } else {
            dispatch_prep_multi_adaptive<1, 64>(
                res_cur, ly0.input_ln_w, c.rms_norm_eps, c.norm_w_offset,
                pq0.su, pk0.su, pv0.su, ly0.has_attn_gate ? pg0.su : nullptr,
                pq0.s2, pk0.s2, pv0.s2, ly0.has_attn_gate ? pg0.s2 : nullptr,
                eng->d_xq_multi, eng->d_sc_multi, nullptr, n_qkv0, M, H, st);
        }
    }
    for (int li = 0; li < c.n_layers; ++li) {
        const KrtLayerDesc& ly = eng->layers[(size_t)li];
        const int kv_mode = eng->layer_kv_mode[(size_t)li];
        const int n_qkv = ly.has_attn_gate ? 4 : 3;
        const KrtProjDesc& pq = ly.projs[0];
        const KrtProjDesc& pk = ly.projs[1];
        const KrtProjDesc& pv = ly.projs[2];
        const KrtProjDesc& pg = ly.projs[3];
        const KrtProjDesc& po = ly.projs[4];
        const KrtProjDesc& pmg = ly.projs[5];
        const KrtProjDesc& pmu = ly.projs[6];
        const KrtProjDesc& pmd = ly.projs[7];

        const size_t xq_stride = (size_t)M * (size_t)H;
        const size_t sc_stride = (size_t)M * (size_t)pq.n_kblk;
        const KrtProjDesc* qkv_ps_fb[4] = {&pq, &pk, &pv, &pg};
        const bool qkv_sh = krt_group_shared_rowsc(n_qkv, qkv_ps_fb);
        const size_t qkv_xq_step = qkv_sh ? 0u : xq_stride;
        const size_t qkv_sc_step = qkv_sh ? 0u : sc_stride;
        if (M == 1) {
            __nv_bfloat16* qkv_ys[4] = {eng->d_q, eng->d_k, eng->d_v, eng->d_agate};
            krt_proj_run_multi_m1(eng, n_qkv, qkv_ps_fb, eng->d_xq_multi, eng->d_sc_multi, qkv_ys, st);
        } else if ((pq.rt_mode == 4 || pq.rt_mode == 5 || pq.rt_mode == 6) && M <= 16
                   && (pk.rt_mode == 4 || pk.rt_mode == 5 || pk.rt_mode == 6) && (pv.rt_mode == 4 || pv.rt_mode == 5 || pv.rt_mode == 6)
                   && (!ly.has_attn_gate || pg.rt_mode == 4 || pg.rt_mode == 5 || pg.rt_mode == 6)) {
            __nv_bfloat16* qkv_ys[4] = {eng->d_q, eng->d_k, eng->d_v, eng->d_agate};
            krt_proj_run_multi_fast_mbatch(eng, n_qkv, qkv_ps_fb, eng->d_xq_multi, eng->d_sc_multi, qkv_ys, M, st);
        } else if (qkv_sh) {
            __nv_bfloat16* qkv_ys[4] = {eng->d_q, eng->d_k, eng->d_v, eng->d_agate};
            pf_pipe.has_prefetched = false;
            krt_proj_run_fused_fitq2_rowsc_multi(n_qkv, qkv_ps_fb, eng->d_xq_multi, eng->d_sc_multi, qkv_ys, M, st);
        } else if (pf_pipe.enabled) {
            pf_pipe.run(pq, &pk, eng->d_xq_multi + 0 * qkv_xq_step, eng->d_sc_multi + 0 * qkv_sc_step, eng->d_q, M, st);
            pf_pipe.run(pk, &pv, eng->d_xq_multi + 1 * qkv_xq_step, eng->d_sc_multi + 1 * qkv_sc_step, eng->d_k, M, st);
            pf_pipe.run(pv, ly.has_attn_gate ? &pg : &po, eng->d_xq_multi + 2 * qkv_xq_step, eng->d_sc_multi + 2 * qkv_sc_step, eng->d_v, M, st);
            if (ly.has_attn_gate) {
                pf_pipe.run(pg, &po, eng->d_xq_multi + 3 * qkv_xq_step, eng->d_sc_multi + 3 * qkv_sc_step, eng->d_agate, M, st);
            }
        } else {
            krt_proj_run_batch(eng, pq, eng->d_xq_multi + 0 * qkv_xq_step, eng->d_sc_multi + 0 * qkv_sc_step, eng->d_q, M, st);
            krt_proj_run_batch(eng, pk, eng->d_xq_multi + 1 * qkv_xq_step, eng->d_sc_multi + 1 * qkv_sc_step, eng->d_k, M, st);
            krt_proj_run_batch(eng, pv, eng->d_xq_multi + 2 * qkv_xq_step, eng->d_sc_multi + 2 * qkv_sc_step, eng->d_v, M, st);
            if (ly.has_attn_gate) {
                krt_proj_run_batch(eng, pg, eng->d_xq_multi + 3 * qkv_xq_step, eng->d_sc_multi + 3 * qkv_sc_step, eng->d_agate, M, st);
            }
        }

        const int32_t* layer_kv_slots = (kv_mode == 2) ? nullptr : kv_slots;
        const int swa_rcap   = (kv_mode == 2) ? eng->swa_ring_cap : 0;
        const int swa_rpages = (swa_rcap > 0) ? (swa_rcap / KRT_PAGE_SIZE) : 0;

        krt_dispatch_qknorm_rope_kv_write(
            eng->d_q, eng->d_k, eng->d_v, ly.kv, block_table, pos_ids, nullptr, layer_kv_slots,
            M, c.n_q_heads, c.n_kv_heads, c.head_dim,
            c.rms_norm_eps, ly.has_qk_norm ? c.qk_scale_factor : 1.0f, ly.rope_theta, ly.has_qk_norm, st, swa_rcap);

        if (li == eng->last_global_layer_idx && eng->d_tap_query_q != nullptr) {
            k_krt_gqa_query_mean_f32<<<dim3(M, c.n_kv_heads, 1), 128, 0, st>>>(
                eng->d_q, eng->d_tap_query_q, M, c.n_q_heads, c.n_kv_heads, c.head_dim);
        }

        if (kv_mode == 1 && halo_desk_len > 0 && halo_ring_start >= 0 && tree_mask == nullptr) {
            krt_dispatch_gqa_halo_desk_prefill(
                eng->d_q, ly.kv, block_table, eng->d_attn_out,
                M, c.n_q_heads, c.n_kv_heads, c.head_dim,
                halo_desk_len, halo_window_base, halo_window_size, halo_ring_start, c.attn_scale, st);
        } else {
            krt_dispatch_gqa_paged_prefill_or_tree(
                eng->d_q, ly.kv, block_table, pos_ids, tree_mask, eng->d_attn_out,
                M, c.n_q_heads, c.n_kv_heads, c.head_dim,
                prefix_len, start_pos, ly.sliding_window, c.attn_scale, st, swa_rpages);
        }

        krt_prep_single_dispatch(po, ly.has_attn_gate ? 2 : 0, eng->d_attn_out, ly.has_attn_gate ? eng->d_agate : nullptr, eng->d_xq_bat, eng->d_sc_bat, M, st);

        if (pf_pipe.enabled) {
            pf_pipe.run(po, &pmg, eng->d_xq_bat, eng->d_sc_bat, eng->d_proj_out, M, st);
        } else {
            krt_proj_run_batch(eng, po, eng->d_xq_bat, eng->d_sc_bat, eng->d_proj_out, M, st);
        }
        const KrtProjDesc* mlp_ps_fb[2] = {&pmg, &pmu};
        const bool mlp_sh = krt_group_shared_rowsc(2, mlp_ps_fb);
        if (mlp_sh) {
            krt_launch_postnorm_res_and_prep_rowsc(
                res_cur, eng->d_proj_out, ly.post_attn_ln_w, c.post_norm_eps, c.norm_w_offset,
                ly.pre_ffn_ln_w, c.rms_norm_eps, pmg.su, eng->d_xq_multi, eng->d_sc_multi, M, H, st);
        } else {
            if (pmg.blk_k == 128) {
                dispatch_postnorm_res_and_prep_multi<128>(
                    res_cur, res_nxt, eng->d_proj_out, ly.post_attn_ln_w, c.post_norm_eps, c.norm_w_offset,
                    ly.pre_ffn_ln_w, c.rms_norm_eps, c.norm_w_offset,
                    pmg.su, pmu.su, nullptr, nullptr, pmg.s2, pmu.s2, nullptr, nullptr,
                    eng->d_xq_multi, eng->d_sc_multi, 2, M, H, st);
            } else {
                dispatch_postnorm_res_and_prep_multi<64>(
                    res_cur, res_nxt, eng->d_proj_out, ly.post_attn_ln_w, c.post_norm_eps, c.norm_w_offset,
                    ly.pre_ffn_ln_w, c.rms_norm_eps, c.norm_w_offset,
                    pmg.su, pmu.su, nullptr, nullptr, pmg.s2, pmu.s2, nullptr, nullptr,
                    eng->d_xq_multi, eng->d_sc_multi, 2, M, H, st);
            }
            { __nv_bfloat16* tmp = res_cur; res_cur = res_nxt; res_nxt = tmp; }
        }

        const size_t sc_mlp = (size_t)M * (size_t)pmg.n_kblk;
        const size_t mlp_xq_step = mlp_sh ? 0u : xq_stride;
        const size_t mlp_sc_step = mlp_sh ? 0u : sc_mlp;
        if (M == 1) {
            __nv_bfloat16* mlp_ys[2] = {eng->d_mlp_gate, eng->d_mlp_up};
            krt_proj_run_multi_m1(eng, 2, mlp_ps_fb, eng->d_xq_multi, eng->d_sc_multi, mlp_ys, st);
        } else if ((pmg.rt_mode == 4 || pmg.rt_mode == 5 || pmg.rt_mode == 6) && M <= 16 && (pmu.rt_mode == 4 || pmu.rt_mode == 5 || pmu.rt_mode == 6)) {
            __nv_bfloat16* mlp_ys[2] = {eng->d_mlp_gate, eng->d_mlp_up};
            krt_proj_run_multi_fast_mbatch(eng, 2, mlp_ps_fb, eng->d_xq_multi, eng->d_sc_multi, mlp_ys, M, st);
        } else if (mlp_sh) {
            __nv_bfloat16* mlp_ys[2] = {eng->d_mlp_gate, eng->d_mlp_up};
            pf_pipe.has_prefetched = false;
            krt_proj_run_fused_fitq2_rowsc_multi(2, mlp_ps_fb, eng->d_xq_multi, eng->d_sc_multi, mlp_ys, M, st);
        } else if (pf_pipe.enabled) {
            pf_pipe.run(pmg, &pmu, eng->d_xq_multi + 0 * mlp_xq_step, eng->d_sc_multi + 0 * mlp_sc_step, eng->d_mlp_gate, M, st);
            pf_pipe.run(pmu, &pmd, eng->d_xq_multi + 1 * mlp_xq_step, eng->d_sc_multi + 1 * mlp_sc_step, eng->d_mlp_up, M, st);
        } else {
            krt_proj_run_batch(eng, pmg, eng->d_xq_multi + 0 * mlp_xq_step, eng->d_sc_multi + 0 * mlp_sc_step, eng->d_mlp_gate, M, st);
            krt_proj_run_batch(eng, pmu, eng->d_xq_multi + 1 * mlp_xq_step, eng->d_sc_multi + 1 * mlp_sc_step, eng->d_mlp_up, M, st);
        }

        krt_prep_single_dispatch(pmd, 1, eng->d_mlp_gate, eng->d_mlp_up, eng->d_xq_bat, eng->d_sc_bat, M, st);

        if (pf_pipe.enabled) {
            const KrtProjDesc* next_q = (li + 1 < c.n_layers) ? &eng->layers[(size_t)(li + 1)].projs[0] : nullptr;
            pf_pipe.run(pmd, next_q, eng->d_xq_bat, eng->d_sc_bat, eng->d_proj_out, M, st);
        } else {
            krt_proj_run_batch(eng, pmd, eng->d_xq_bat, eng->d_sc_bat, eng->d_proj_out, M, st);
        }
        if (li + 1 < c.n_layers) {
            const KrtLayerDesc& lyn = eng->layers[(size_t)(li + 1)];
            const int n_qkvn = lyn.has_attn_gate ? 4 : 3;
            const KrtProjDesc &pqn = lyn.projs[0], &pkn = lyn.projs[1], &pvn = lyn.projs[2], &pgn = lyn.projs[3];
            const KrtProjDesc* qkvn_ps[4] = {&pqn, &pkn, &pvn, &pgn};
            if (krt_group_shared_rowsc(n_qkvn, qkvn_ps)) {
                krt_launch_postnorm_res_and_prep_rowsc(
                    res_cur, eng->d_proj_out, ly.post_ffn_ln_w, c.post_norm_eps, c.norm_w_offset,
                    lyn.input_ln_w, c.rms_norm_eps, pqn.su, eng->d_xq_multi, eng->d_sc_multi, M, H, st);
            } else {
                if (pqn.blk_k == 128) {
                    dispatch_postnorm_res_and_prep_multi<128>(
                        res_cur, res_nxt, eng->d_proj_out, ly.post_ffn_ln_w, c.post_norm_eps, c.norm_w_offset,
                        lyn.input_ln_w, c.rms_norm_eps, c.norm_w_offset,
                        pqn.su, pkn.su, pvn.su, lyn.has_attn_gate ? pgn.su : nullptr,
                        pqn.s2, pkn.s2, pvn.s2, lyn.has_attn_gate ? pgn.s2 : nullptr,
                        eng->d_xq_multi, eng->d_sc_multi, n_qkvn, M, H, st);
                } else {
                    dispatch_postnorm_res_and_prep_multi<64>(
                        res_cur, res_nxt, eng->d_proj_out, ly.post_ffn_ln_w, c.post_norm_eps, c.norm_w_offset,
                        lyn.input_ln_w, c.rms_norm_eps, c.norm_w_offset,
                        pqn.su, pkn.su, pvn.su, lyn.has_attn_gate ? pgn.su : nullptr,
                        pqn.s2, pkn.s2, pvn.s2, lyn.has_attn_gate ? pgn.s2 : nullptr,
                        eng->d_xq_multi, eng->d_sc_multi, n_qkvn, M, H, st);
                }
                { __nv_bfloat16* tmp = res_cur; res_cur = res_nxt; res_nxt = tmp; }
            }
        } else {
            k_krt_postnorm_res_add<<<M, 256, 0, st>>>(res_cur, eng->d_proj_out, ly.post_ffn_ln_w, c.post_norm_eps, c.norm_w_offset, M, H);
        }
        if (li == eng->tap_layer_idx && eng->d_tap_hidden != nullptr) {
            cudaMemcpyAsync(eng->d_tap_hidden, res_cur, (size_t)M * H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
        }
    }

    if (out_logits_f32 != nullptr && eng->lm_head.w_pack != nullptr) {
        if (logits_last_only) {
            const __nv_bfloat16* last_h = res_cur + (size_t)(M - 1) * H;
            k_krt_rmsnorm_bf16<<<1, 256, 0, st>>>(last_h, eng->final_norm_w, eng->d_final_h, c.rms_norm_eps, c.final_norm_w_offset, 1, H);
            krt_run_lmhead(eng, eng->d_final_h, out_logits_f32, 1, st);
        } else {
            k_krt_rmsnorm_bf16<<<M, 256, 0, st>>>(res_cur, eng->final_norm_w, eng->d_final_h, c.rms_norm_eps, c.final_norm_w_offset, M, H);
            krt_run_lmhead(eng, eng->d_final_h, out_logits_f32, M, st);
        }
    }
}

// Pure C++/CUDA Graph-Safe Speculative Verify Step (M = 2..8):
// All dynamic state (`pos_ids_gpu`, `prefix_len_gpu`, `tree_mask_gpu`) is GPU-pointer driven ->
// 100% CUDA-Graph capturable with 0 recaptures, fused QKV 4-in-1 / Gate+Up 2-in-1 Stream-K,
// Split-KV Tree Attention, Q4 LM-Head, and optional GPU-side Argmax!
KRT_EXPORT void krt_engine_spec_step(
    void*           handle,
    const void*     emb_in_bf16,    // [M, hidden_size]
    int             M,              // 2..8
    const int32_t*  block_table,    // [max_pages]
    const int32_t*  pos_ids_gpu,    // [M] RoPE positions (or nullptr -> prefix_len_gpu[0] + m)
    const int32_t*  prefix_len_gpu, // [1] prefix KV length on GPU
    const uint32_t* tree_mask_gpu,  // [M] causal/tree bitmask over draft tokens 0..M-1
    float*          out_logits_f32, // [M, vocab_size]
    int32_t*        out_toks_i32,   // optional [M] greedy argmax tokens on GPU
    void*           stream
) {
    KrtEngine* eng = (KrtEngine*)handle;
    cudaStream_t st = (cudaStream_t)stream;
    const KrtEngineConfig& c = eng->cfg;
    const int H = c.hidden_size;

    __nv_bfloat16* res_cur = eng->d_res;
    __nv_bfloat16* res_nxt = eng->d_res_alt;

    if (c.has_embed_norm) {
        k_krt_rmsnorm_bf16<<<M, 256, 0, st>>>((const __nv_bfloat16*)emb_in_bf16, nullptr, res_cur, c.rms_norm_eps, 0.0f, M, H);
    } else {
        cudaMemcpyAsync(res_cur, emb_in_bf16, (size_t)M * H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
    }

    if (c.n_layers > 0) {
        const KrtLayerDesc& ly0 = eng->layers[0];
        const int n_qkv0 = ly0.has_attn_gate ? 4 : 3;
        const KrtProjDesc &pq0 = ly0.projs[0], &pk0 = ly0.projs[1], &pv0 = ly0.projs[2], &pg0 = ly0.projs[3];
        const KrtProjDesc* qkv0_ps[4] = {&pq0, &pk0, &pv0, &pg0};
        if (krt_group_shared_rowsc(n_qkv0, qkv0_ps)) {
            krt_launch_prep_multi_rowsc(res_cur, ly0.input_ln_w, c.rms_norm_eps, c.norm_w_offset, pq0.su, eng->d_xq_multi, eng->d_sc_multi, M, H, st);
        } else if (pq0.blk_k == 128) {
            dispatch_prep_multi_adaptive<1, 128>(
                res_cur, ly0.input_ln_w, c.rms_norm_eps, c.norm_w_offset,
                pq0.su, pk0.su, pv0.su, ly0.has_attn_gate ? pg0.su : nullptr,
                pq0.s2, pk0.s2, pv0.s2, ly0.has_attn_gate ? pg0.s2 : nullptr,
                eng->d_xq_multi, eng->d_sc_multi, nullptr, n_qkv0, M, H, st);
        } else {
            dispatch_prep_multi_adaptive<1, 64>(
                res_cur, ly0.input_ln_w, c.rms_norm_eps, c.norm_w_offset,
                pq0.su, pk0.su, pv0.su, ly0.has_attn_gate ? pg0.su : nullptr,
                pq0.s2, pk0.s2, pv0.s2, ly0.has_attn_gate ? pg0.s2 : nullptr,
                eng->d_xq_multi, eng->d_sc_multi, nullptr, n_qkv0, M, H, st);
        }
    }

    const int n_sp = eng->spec_n_splits;
    for (int li = 0; li < c.n_layers; ++li) {
        const KrtLayerDesc& ly = eng->layers[(size_t)li];
        const int kv_mode = eng->layer_kv_mode[(size_t)li];
        const int n_qkv = ly.has_attn_gate ? 4 : 3;
        const KrtProjDesc& pq = ly.projs[0];
        const KrtProjDesc& pk = ly.projs[1];
        const KrtProjDesc& pv = ly.projs[2];
        const KrtProjDesc& pg = ly.projs[3];
        const KrtProjDesc& po = ly.projs[4];
        const KrtProjDesc& pmg = ly.projs[5];
        const KrtProjDesc& pmu = ly.projs[6];
        const KrtProjDesc& pmd = ly.projs[7];

        const size_t xq_stride = (size_t)M * (size_t)H;
        const size_t sc_stride = (size_t)M * (size_t)pq.n_kblk;
        if ((pq.rt_mode == 4 || pq.rt_mode == 5 || pq.rt_mode == 6) && M <= 16
            && (pk.rt_mode == 4 || pk.rt_mode == 5 || pk.rt_mode == 6) && (pv.rt_mode == 4 || pv.rt_mode == 5 || pv.rt_mode == 6)
            && (!ly.has_attn_gate || pg.rt_mode == 4 || pg.rt_mode == 5 || pg.rt_mode == 6)) {
            const KrtProjDesc* qkv_ps[4] = {&pq, &pk, &pv, &pg};
            __nv_bfloat16* qkv_ys[4] = {eng->d_q, eng->d_k, eng->d_v, eng->d_agate};
            krt_proj_run_multi_fast_mbatch(eng, n_qkv, qkv_ps, eng->d_xq_multi, eng->d_sc_multi, qkv_ys, M, st);
        } else {
            krt_proj_run_batch(eng, pq, eng->d_xq_multi + 0 * xq_stride, eng->d_sc_multi + 0 * sc_stride, eng->d_q, M, st);
            krt_proj_run_batch(eng, pk, eng->d_xq_multi + 1 * xq_stride, eng->d_sc_multi + 1 * sc_stride, eng->d_k, M, st);
            krt_proj_run_batch(eng, pv, eng->d_xq_multi + 2 * xq_stride, eng->d_sc_multi + 2 * sc_stride, eng->d_v, M, st);
            if (ly.has_attn_gate) {
                krt_proj_run_batch(eng, pg, eng->d_xq_multi + 3 * xq_stride, eng->d_sc_multi + 3 * sc_stride, eng->d_agate, M, st);
            }
        }

        const int swa_rcap   = (kv_mode == 2) ? eng->swa_ring_cap : 0;
        const int swa_rpages = (swa_rcap > 0) ? (swa_rcap / KRT_PAGE_SIZE) : 0;
        krt_dispatch_qknorm_rope_kv_write(
            eng->d_q, eng->d_k, eng->d_v, ly.kv, block_table, pos_ids_gpu, prefix_len_gpu, nullptr,
            M, c.n_q_heads, c.n_kv_heads, c.head_dim,
            c.rms_norm_eps, ly.has_qk_norm ? c.qk_scale_factor : 1.0f, ly.rope_theta, ly.has_qk_norm, st, swa_rcap);

        krt_dispatch_gqa_paged_tree_split(
            eng->d_q, ly.kv, block_table, pos_ids_gpu, prefix_len_gpu, tree_mask_gpu,
            eng->d_part_o, eng->d_part_m, eng->d_part_l, eng->d_attn_out,
            M, c.n_q_heads, c.n_kv_heads, c.head_dim, n_sp, ly.sliding_window, c.attn_scale, st, swa_rpages);

        krt_prep_single_dispatch(po, ly.has_attn_gate ? 2 : 0, eng->d_attn_out, ly.has_attn_gate ? eng->d_agate : nullptr, eng->d_xq_bat, eng->d_sc_bat, M, st);

        krt_proj_run_batch(eng, po, eng->d_xq_bat, eng->d_sc_bat, eng->d_proj_out, M, st);
        const KrtProjDesc* mlp_ps_sp[2] = {&pmg, &pmu};
        if (krt_group_shared_rowsc(2, mlp_ps_sp)) {
            krt_launch_postnorm_res_and_prep_rowsc(
                res_cur, eng->d_proj_out, ly.post_attn_ln_w, c.post_norm_eps, c.norm_w_offset,
                ly.pre_ffn_ln_w, c.rms_norm_eps, pmg.su, eng->d_xq_multi, eng->d_sc_multi, M, H, st);
        } else {
            if (pmg.blk_k == 128) {
                dispatch_postnorm_res_and_prep_multi<128>(
                    res_cur, res_nxt, eng->d_proj_out, ly.post_attn_ln_w, c.post_norm_eps, c.norm_w_offset,
                    ly.pre_ffn_ln_w, c.rms_norm_eps, c.norm_w_offset,
                    pmg.su, pmu.su, nullptr, nullptr, pmg.s2, pmu.s2, nullptr, nullptr,
                    eng->d_xq_multi, eng->d_sc_multi, 2, M, H, st);
            } else {
                dispatch_postnorm_res_and_prep_multi<64>(
                    res_cur, res_nxt, eng->d_proj_out, ly.post_attn_ln_w, c.post_norm_eps, c.norm_w_offset,
                    ly.pre_ffn_ln_w, c.rms_norm_eps, c.norm_w_offset,
                    pmg.su, pmu.su, nullptr, nullptr, pmg.s2, pmu.s2, nullptr, nullptr,
                    eng->d_xq_multi, eng->d_sc_multi, 2, M, H, st);
            }
            { __nv_bfloat16* tmp = res_cur; res_cur = res_nxt; res_nxt = tmp; }
        }

        const size_t sc_mlp = (size_t)M * (size_t)pmg.n_kblk;
        if ((pmg.rt_mode == 4 || pmg.rt_mode == 5 || pmg.rt_mode == 6) && M <= 16 && (pmu.rt_mode == 4 || pmu.rt_mode == 5 || pmu.rt_mode == 6)) {
            __nv_bfloat16* mlp_ys[2] = {eng->d_mlp_gate, eng->d_mlp_up};
            krt_proj_run_multi_fast_mbatch(eng, 2, mlp_ps_sp, eng->d_xq_multi, eng->d_sc_multi, mlp_ys, M, st);
        } else {
            krt_proj_run_batch(eng, pmg, eng->d_xq_multi + 0 * xq_stride, eng->d_sc_multi + 0 * sc_mlp, eng->d_mlp_gate, M, st);
            krt_proj_run_batch(eng, pmu, eng->d_xq_multi + 1 * xq_stride, eng->d_sc_multi + 1 * sc_mlp, eng->d_mlp_up, M, st);
        }

        krt_prep_single_dispatch(pmd, 1, eng->d_mlp_gate, eng->d_mlp_up, eng->d_xq_bat, eng->d_sc_bat, M, st);

        krt_proj_run_batch(eng, pmd, eng->d_xq_bat, eng->d_sc_bat, eng->d_proj_out, M, st);
        if (li + 1 < c.n_layers) {
            const KrtLayerDesc& lyn = eng->layers[(size_t)(li + 1)];
            const int n_qkvn = lyn.has_attn_gate ? 4 : 3;
            const KrtProjDesc &pqn = lyn.projs[0], &pkn = lyn.projs[1], &pvn = lyn.projs[2], &pgn = lyn.projs[3];
            const KrtProjDesc* qkvn_ps[4] = {&pqn, &pkn, &pvn, &pgn};
            if (krt_group_shared_rowsc(n_qkvn, qkvn_ps)) {
                krt_launch_postnorm_res_and_prep_rowsc(
                    res_cur, eng->d_proj_out, ly.post_ffn_ln_w, c.post_norm_eps, c.norm_w_offset,
                    lyn.input_ln_w, c.rms_norm_eps, pqn.su, eng->d_xq_multi, eng->d_sc_multi, M, H, st);
            } else {
                if (pqn.blk_k == 128) {
                    dispatch_postnorm_res_and_prep_multi<128>(
                        res_cur, res_nxt, eng->d_proj_out, ly.post_ffn_ln_w, c.post_norm_eps, c.norm_w_offset,
                        lyn.input_ln_w, c.rms_norm_eps, c.norm_w_offset,
                        pqn.su, pkn.su, pvn.su, lyn.has_attn_gate ? pgn.su : nullptr,
                        pqn.s2, pkn.s2, pvn.s2, lyn.has_attn_gate ? pgn.s2 : nullptr,
                        eng->d_xq_multi, eng->d_sc_multi, n_qkvn, M, H, st);
                } else {
                    dispatch_postnorm_res_and_prep_multi<64>(
                        res_cur, res_nxt, eng->d_proj_out, ly.post_ffn_ln_w, c.post_norm_eps, c.norm_w_offset,
                        lyn.input_ln_w, c.rms_norm_eps, c.norm_w_offset,
                        pqn.su, pkn.su, pvn.su, lyn.has_attn_gate ? pgn.su : nullptr,
                        pqn.s2, pkn.s2, pvn.s2, lyn.has_attn_gate ? pgn.s2 : nullptr,
                        eng->d_xq_multi, eng->d_sc_multi, n_qkvn, M, H, st);
                }
                { __nv_bfloat16* tmp = res_cur; res_cur = res_nxt; res_nxt = tmp; }
            }
        } else {
            k_krt_postnorm_res_finalnorm_bf16<<<M, 256, 0, st>>>(
                res_cur, eng->d_proj_out, ly.post_ffn_ln_w, c.post_norm_eps, c.norm_w_offset,
                eng->final_norm_w, c.rms_norm_eps, c.final_norm_w_offset, eng->d_final_h, M, H);
        }
    }

    if (out_logits_f32 != nullptr && eng->lm_head.w_pack != nullptr) {
        krt_run_lmhead(eng, eng->d_final_h, out_logits_f32, M, st);
        if (out_toks_i32 != nullptr) {
            k_krt_argmax_f32<<<M, 256, 0, st>>>(out_logits_f32, out_toks_i32, M, eng->lm_head.vocab_size);
        }
    }
}

// Pure C++/CUDA Batch Forward (v2 backward-compatible entry point)
KRT_EXPORT void krt_engine_forward_batch(
    void*          handle,
    const void*    emb_in_bf16,
    int            M,
    const int32_t* block_table,
    const int32_t* pos_ids,
    const int32_t* kv_slots,
    const uint32_t* tree_mask,
    int            prefix_len,
    int            start_pos,
    float*         out_logits_f32,
    int            logits_last_only,
    void*          stream
) {
    krt_engine_forward_batch_impl(
        (KrtEngine*)handle, emb_in_bf16, M, block_table, pos_ids, kv_slots, tree_mask,
        prefix_len, start_pos, 0, 0, 0, -1, out_logits_f32, logits_last_only, (cudaStream_t)stream);
}

KRT_EXPORT void krt_engine_compact_kv_slots(
    void*          handle,
    const int32_t* block_table,
    int            prefix_len,
    const int32_t* src_nodes_gpu, // [n_acc] ascending accepted node indices (src_nodes[k] >= k)
    int            n_acc,
    void*          stream
) {
    if (!handle || !block_table || !src_nodes_gpu || n_acc <= 1) return;
    KrtEngine* eng = (KrtEngine*)handle;
    cudaStream_t st = (cudaStream_t)stream;
    const KrtEngineConfig& c = eng->cfg;
    for (int li = 0; li < c.n_layers; ++li) {
        const KrtLayerDesc& ly = eng->layers[(size_t)li];
        const int kv_mode = eng->layer_kv_mode[(size_t)li];
        const int ring_cap = (kv_mode == 2) ? eng->swa_ring_cap : 0;
        krt_dispatch_kv_compact_accepted_slots(
            ly.kv, block_table, prefix_len,
            src_nodes_gpu, n_acc, c.n_kv_heads, c.head_dim, ring_cap, st);
    }
}

// Pure C++/CUDA Batch Forward v3 (Noesis-Halo Circular Working Desk + SWA Circular Ring + Taps)
KRT_EXPORT void krt_engine_forward_batch_v3(
    void*          handle,
    const void*    emb_in_bf16,
    int            M,
    const int32_t* block_table,
    const int32_t* pos_ids,
    const int32_t* kv_slots,
    const uint32_t* tree_mask,
    int            prefix_len,
    int            start_pos,
    int            halo_desk_len,
    int            halo_window_base,
    int            halo_window_size,
    int            halo_ring_start,
    float*         out_logits_f32,
    int            logits_last_only,
    void*          stream
) {
    krt_engine_forward_batch_impl(
        (KrtEngine*)handle, emb_in_bf16, M, block_table, pos_ids, kv_slots, tree_mask,
        prefix_len, start_pos, halo_desk_len, halo_window_base, halo_window_size, halo_ring_start,
        out_logits_f32, logits_last_only, (cudaStream_t)stream);
}

"""
Kumiko Runtime (krt) v2 — Cross-GPU Hardware Abstraction, Native Library Loader & Autotuner
===========================================================================================
Loads `krt_cuda` (with fallback to v1 `pclq_sm120`), probes runtime GPU attributes
(`KrtDeviceProfile`), manages Persisting L2 cache windows, and caches micro-autotuner
winners per GPU in `~/.cache/kumiko_runtime/<gpu>_sm<cc>.json`.
"""
from __future__ import annotations

import ctypes
import json
import os
import re
from pathlib import Path
from typing import Any

try:
    from .pclq_rt_format import _resolve_native_lib
except ImportError:
    from pclq_rt_format import _resolve_native_lib

LUT_SMEM = 0
LUT_REGL0_SMEM = 1
LUT_L1TEX = 2
LUT_SMEM_TEX_DUAL = 3
LUT_4W_SMEM_L1STREAM = 4
LUT_4W_L1TEX_L1STREAM = 5
LUT_4W_DUAL_L1STREAM = 6

LUT_NAME_TO_ID = {
    "smem": LUT_SMEM,
    "regl0": LUT_REGL0_SMEM,
    "l1tex": LUT_L1TEX,
    "dual": LUT_SMEM_TEX_DUAL,
    "4w_smem": LUT_4W_SMEM_L1STREAM,
    "4w_l1tex": LUT_4W_L1TEX_L1STREAM,
    "4w_dual": LUT_4W_DUAL_L1STREAM,
}
LUT_ID_TO_NAME = {v: k for k, v in LUT_NAME_TO_ID.items()}


class KrtDeviceProfileC(ctypes.Structure):
    _fields_ = [
        ("sm_major", ctypes.c_int),
        ("sm_minor", ctypes.c_int),
        ("cc", ctypes.c_int),
        ("num_sms", ctypes.c_int),
        ("max_threads_per_sm", ctypes.c_int),
        ("smem_per_sm", ctypes.c_int),
        ("max_smem_optin", ctypes.c_int),
        ("l2_bytes", ctypes.c_int),
        ("max_persisting_l2", ctypes.c_int),
        ("async_engines", ctypes.c_int),
        ("has_tma", ctypes.c_int),
        ("has_pdl", ctypes.c_int),
        ("has_cluster_dsmem", ctypes.c_int),
        ("has_wgmma", ctypes.c_int),
        ("has_tcgen05", ctypes.c_int),
        ("has_fp8_tc", ctypes.c_int),
        ("has_nvfp4_tc", ctypes.c_int),
        ("has_rt_cores", ctypes.c_int),
        ("vram_total_bytes", ctypes.c_uint64),
        ("m1_ctas_per_sm", ctypes.c_int),
        ("default_lut_backend", ctypes.c_int),
        ("ql_prep_mode", ctypes.c_int),
        ("vram_tier", ctypes.c_int),
        ("gpu_name", ctypes.c_char * 128),
    ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu_name": self.gpu_name.decode("utf-8", errors="replace"),
            "cc": int(self.cc),
            "sm_major": int(self.sm_major),
            "sm_minor": int(self.sm_minor),
            "num_sms": int(self.num_sms),
            "max_threads_per_sm": int(self.max_threads_per_sm),
            "smem_per_sm": int(self.smem_per_sm),
            "max_smem_optin": int(self.max_smem_optin),
            "l2_bytes": int(self.l2_bytes),
            "max_persisting_l2": int(self.max_persisting_l2),
            "async_engines": int(self.async_engines),
            "has_tma": bool(self.has_tma),
            "has_pdl": bool(self.has_pdl),
            "has_cluster_dsmem": bool(self.has_cluster_dsmem),
            "has_wgmma": bool(self.has_wgmma),
            "has_tcgen05": bool(self.has_tcgen05),
            "has_fp8_tc": bool(self.has_fp8_tc),
            "has_nvfp4_tc": bool(self.has_nvfp4_tc),
            "has_rt_cores": bool(self.has_rt_cores),
            "vram_total_gb": round(float(self.vram_total_bytes) / (1024.0**3), 2),
            "m1_ctas_per_sm": int(self.m1_ctas_per_sm),
            "default_lut_backend": int(self.default_lut_backend),
            "vram_tier": int(self.vram_tier),
        }


class CanonSlowDevC(ctypes.Structure):
    _fields_ = [
        ("first_code", ctypes.c_uint32 * 22),
        ("first_idx", ctypes.c_uint16 * 22),
        ("count_len", ctypes.c_uint16 * 22),
        ("max_len", ctypes.c_int),
        ("sorted_payload", ctypes.c_void_p),
    ]


class KrtLayerKvDescC(ctypes.Structure):
    _fields_ = [
        ("k_pool", ctypes.c_void_p),
        ("v_pool", ctypes.c_void_p),
        ("k_scales", ctypes.c_void_p),
        ("v_scales", ctypes.c_void_p),
        ("page_centroids", ctypes.c_void_p),
        ("page_aabbs", ctypes.c_void_p),
        ("kv_dtype", ctypes.c_int),
        ("max_pages", ctypes.c_int),
        ("slot_log_mult", ctypes.c_void_p),
    ]


class KrtProjDescC(ctypes.Structure):
    _fields_ = [
        ("rt_buf", ctypes.c_void_p),
        ("tile_off_16b", ctypes.c_void_p),
        ("info_mask_T", ctypes.c_void_p),
        ("dither_T", ctypes.c_void_p),
        ("prefix_popc_T", ctypes.c_void_p),
        ("fast_w0", ctypes.c_void_p),
        ("fast_l0", ctypes.c_void_p),
        ("fast_w1", ctypes.c_void_p),
        ("fast_l1", ctypes.c_void_p),
        ("reg_lut32", ctypes.c_void_p),
        ("fast_w2_val", ctypes.c_void_p),
        ("fast_w2_len", ctypes.c_void_p),
        ("slow0", CanonSlowDevC),
        ("slow1", CanonSlowDevC),
        ("su", ctypes.c_void_p),
        ("sv", ctypes.c_void_p),
        ("s2", ctypes.c_void_p),
        ("ol_n", ctypes.c_void_p),
        ("ol_k", ctypes.c_void_p),
        ("ol_dv", ctypes.c_void_p),
        ("n_outliers", ctypes.c_int),
        ("N", ctypes.c_int),
        ("K", ctypes.c_int),
        ("blk_k", ctypes.c_int),
        ("n_kblk", ctypes.c_int),
        ("n_nblk", ctypes.c_int),
        ("rt_mode", ctypes.c_int),
        ("b_raw", ctypes.c_int),
        ("is_rle0", ctypes.c_int),
        ("is_rle1", ctypes.c_int),
        ("k0", ctypes.c_int),
        ("max_tile_bytes", ctypes.c_int),
    ]


class KrtLayerDescC(ctypes.Structure):
    _fields_ = [
        ("projs", KrtProjDescC * 8),
        ("input_ln_w", ctypes.c_void_p),
        ("post_attn_ln_w", ctypes.c_void_p),
        ("pre_ffn_ln_w", ctypes.c_void_p),
        ("post_ffn_ln_w", ctypes.c_void_p),
        ("kv", KrtLayerKvDescC),
        ("rope_theta", ctypes.c_float),
        ("sliding_window", ctypes.c_int),
        ("has_attn_gate", ctypes.c_int),
        ("has_qk_norm", ctypes.c_int),
    ]


class KrtLmHeadDescC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("w_pack", ctypes.c_void_p),
        ("w_sc", ctypes.c_void_p),
        ("out_mult", ctypes.c_float),
        ("softcap", ctypes.c_float),
        ("vocab_size", ctypes.c_int),
    ]


class KrtEngineConfigC(ctypes.Structure):
    _fields_ = [
        ("n_layers", ctypes.c_int),
        ("hidden_size", ctypes.c_int),
        ("intermediate_size", ctypes.c_int),
        ("n_q_heads", ctypes.c_int),
        ("n_kv_heads", ctypes.c_int),
        ("head_dim", ctypes.c_int),
        ("vocab_size", ctypes.c_int),
        ("max_batch_direct", ctypes.c_int),
        ("kv_n_splits", ctypes.c_int),
        ("lut_mode", ctypes.c_int),
        ("ctas_per_sm", ctypes.c_int),
        ("sparse_topk_pages", ctypes.c_int),
        ("sparse_sink_pages", ctypes.c_int),
        ("sparse_recent_pages", ctypes.c_int),
        ("rms_norm_eps", ctypes.c_float),
        ("post_norm_eps", ctypes.c_float),
        ("norm_w_offset", ctypes.c_float),
        ("final_norm_w_offset", ctypes.c_float),
        ("qk_scale_factor", ctypes.c_float),
        ("attn_scale", ctypes.c_float),
        ("has_embed_norm", ctypes.c_int),
    ]


_KRT_CUDA_LIB: ctypes.CDLL | None = None


def load_krt_cuda_lib() -> ctypes.CDLL:
    """Load Kumiko Runtime v2 `krt_cuda` native library (with fallback to v1 `pclq_sm120`)."""
    global _KRT_CUDA_LIB
    if _KRT_CUDA_LIB is not None:
        return _KRT_CUDA_LIB

    try:
        lib_p = _resolve_native_lib("krt_cuda", "KRT_CUDA_LIB")
    except FileNotFoundError:
        lib_p = _resolve_native_lib("pclq_sm120", "PCLQ_SM120_LIB")

    lib = ctypes.CDLL(str(lib_p))
    vp, ci, cf, cu64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_uint64

    # v1-compatible exports
    lib.launch_pclq_prep_i8_blk_bf16.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, vp]
    lib.launch_pclq_silu_mul_prep_i8_blk_bf16.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, vp]
    lib.launch_pclq_sigmoid_mul_prep_i8_blk_bf16.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, vp]
    lib.launch_pclq_prep_multi_i8_blk_bf16.argtypes = [
        vp, vp, cf, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp,
    ]
    lib.launch_pclq_gemv_m1.argtypes = [vp] * 9 + [vp, vp, vp, ci, vp] * 2 + [vp] * 5 + [ci] * 10 + [vp]
    lib.launch_pclq_multi_m1.argtypes = [ci] + [vp] * 22 + [vp] * 3 + [ci] * 9 + [vp]
    lib.launch_pclq_mma_m16.argtypes = [vp] * 9 + [vp, vp, vp, ci, vp] * 2 + [vp] * 5 + [ci] * 10 + [vp]
    lib.launch_pclq_unpack_nk.argtypes = [vp] * 9 + [vp, vp, vp, ci, vp] * 2 + [vp, vp] + [ci] * 9 + [vp]
    lib.launch_pclq_igemm_tilescaled_bf16.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib.launch_pclq_int8_lmhead_softcap.argtypes = [vp, vp, vp, vp, vp, vp, cf, cf, ci, ci, ci, vp]
    lib.launch_pclq_outlier_fixup.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp]

    # v2 exports
    if hasattr(lib, "krt_probe_device_profile"):
        lib.krt_probe_device_profile.argtypes = [ci, ctypes.POINTER(KrtDeviceProfileC)]
        lib.krt_probe_device_profile.restype = ci
        lib.krt_configure_persisting_l2.argtypes = [vp, vp, cu64, cf]
        lib.krt_configure_persisting_l2.restype = ci
        lib.krt_reset_persisting_l2.argtypes = [vp]
        lib.krt_reset_persisting_l2.restype = ci

        lib.launch_krt_prep_i8_blk_adaptive.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
        lib.launch_krt_prep_multi_i8_blk_v2.argtypes = [
            vp, vp, cf, cf, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp,
        ]
        lib.launch_krt_streamk_multi_m1.argtypes = [ci] + [vp] * 26 + [vp] * 3 + [ci] * 11 + [vp]
        lib.launch_krt_fused_mma_m64.argtypes = [vp] * 9 + [vp, vp, vp, ci, vp] * 2 + [vp] * 4 + [ci] * 9 + [vp]
        lib.launch_krt_fused_mma_m64.restype = ci
        lib.launch_krt_q4_lmhead_softcap.argtypes = [vp, vp, vp, vp, vp, vp, vp, cf, cf, ci, ci, ci, vp]
        lib.launch_krt_argmax_f32.argtypes = [vp, vp, ci, ci, vp]
        lib.launch_krt_postnorm_res_add.argtypes = [vp, vp, vp, cf, cf, ci, ci, vp]
        lib.launch_krt_rmsnorm_bf16.argtypes = [vp, vp, vp, cf, cf, ci, ci, vp]

        lib.launch_krt_qknorm_rope_paged_kv_write.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, vp, vp, vp, vp, ci, ci, ci, ci, cf, cf, cf, ci, vp,
        ]
        lib.launch_krt_gqa_paged_decode.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, ci, ci, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, cf, ci, vp,
        ]
        lib.launch_krt_gqa_paged_prefill_or_tree.argtypes = [
            vp, vp, vp, vp, vp, ci, ci, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, ci, cf, vp,
        ]
        lib.launch_krt_sparse_kv_prune_pages.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, ci, vp,
        ]

        # Pure C++ Layer Engine
        lib.krt_engine_create.argtypes = [ctypes.POINTER(KrtEngineConfigC), ci]
        lib.krt_engine_create.restype = vp
        lib.krt_engine_destroy.argtypes = [vp]
        lib.krt_engine_set_layer.argtypes = [vp, ci, ctypes.POINTER(KrtLayerDescC)]
        lib.krt_engine_set_layer.restype = ci
        lib.krt_engine_set_final_and_lmhead.argtypes = [vp, vp, ctypes.POINTER(KrtLmHeadDescC)]
        lib.krt_engine_set_final_and_lmhead.restype = ci
        lib.krt_engine_set_lut_mode.argtypes = [vp, ci, ci]
        lib.krt_engine_decode_step.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp]
        lib.krt_engine_forward_batch.argtypes = [vp, vp, ci, vp, vp, vp, vp, ci, ci, vp, ci, vp]

    # v3 exports (Noesis-Halo, Unified Spatial Index Engine, MoE & Looped Topology)
    if hasattr(lib, "krt_engine_decode_step_v3"):
        lib.krt_engine_set_v3_taps.argtypes = [vp, ci, ci]
        lib.krt_engine_set_v3_taps.restype = ci
        lib.krt_engine_get_tap_ptrs.argtypes = [vp, ctypes.POINTER(vp), ctypes.POINTER(vp)]
        lib.krt_engine_get_tap_ptrs.restype = ci
        lib.krt_engine_set_layer_v3_meta.argtypes = [vp, ci, ci, ci]
        lib.krt_engine_set_layer_v3_meta.restype = ci
        if hasattr(lib, "krt_engine_set_swa_ring_cap"):
            lib.krt_engine_set_swa_ring_cap.argtypes = [vp, ci]
            lib.krt_engine_set_swa_ring_cap.restype = ci
        if hasattr(lib, "krt_engine_set_ps_fast_table"):
            lib.krt_engine_set_ps_fast_table.argtypes = [vp, ci, vp]
            lib.krt_engine_set_ps_fast_table.restype = ci
        if hasattr(lib, "krt_engine_spec_step"):
            lib.krt_engine_spec_step.argtypes = [vp, vp, ci, vp, vp, vp, vp, vp, vp, vp]
        if hasattr(lib, "krt_engine_compact_kv_slots"):
            lib.krt_engine_compact_kv_slots.argtypes = [vp, vp, ci, vp, ci, vp]
        if hasattr(lib, "launch_krt_quant_bf16_to_mxfp4_e2m1"):
            lib.launch_krt_quant_bf16_to_mxfp4_e2m1.argtypes = [vp, vp, vp, ci, ci, ci, vp]
        if hasattr(lib, "launch_krt_mxfp4_gemm_bf16"):
            lib.launch_krt_mxfp4_gemm_bf16.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
            lib.launch_krt_mxfp4_gemm_bf16.restype = ci
        if hasattr(lib, "launch_krt_igemm_v5_fused_zp4"):
            lib.launch_krt_igemm_v5_fused_zp4.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
        if hasattr(lib, "launch_krt_igemm_v5_fused_fitq2"):
            lib.launch_krt_igemm_v5_fused_fitq2.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
        if hasattr(lib, "krt_engine_forward_batch_v3"):
            lib.krt_engine_forward_batch_v3.argtypes = [
                vp, vp, ci, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp, ci, vp,
            ]
        lib.krt_engine_decode_step_v3.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, vp, vp, vp]

        lib.launch_krt_gqa_paged_decode_v3.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, cf, ci, vp,
        ]
        lib.launch_krt_gqa_paged_prefill_v3.argtypes = [
            vp, vp, vp, vp, vp, vp, ci, ci, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, ci, cf, vp,
        ]
        lib.launch_krt_gqa_halo_desk_prefill.argtypes = [
            vp, vp, vp, vp, vp, vp, ci, ci, vp, vp, ci, ci, ci, ci, ci, ci, ci, ci, cf, vp,
        ]
        lib.launch_krt_paged_kv_extract_f32.argtypes = [
            vp, vp, vp, vp, ci, ci, vp, vp, vp, vp, ci, ci, ci, vp,
        ]
        lib.launch_krt_paged_kv_inject_f32.argtypes = [
            vp, vp, vp, vp, vp, vp, ci, ci, vp, vp, ci, ci, ci, vp,
        ]
        lib.launch_krt_gqa_query_mean_f32.argtypes = [vp, vp, ci, ci, ci, ci, vp]

        lib.launch_krt_idx_project_4x3d_f16.argtypes = [vp, vp, ci, ci, vp]
        lib.launch_krt_idx_ivf_query.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp,
        ]
        lib.launch_krt_idx_prefix_interval_match.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, vp,
        ]
        lib.launch_krt_build_macro_centroids.argtypes = [vp, vp, vp, ci, ci, ci, vp]
        lib.launch_krt_sparse_kv_prune_2stage_128d.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, ci, ci, vp,
        ]
        lib.launch_krt_double_buf_swap.argtypes = [vp, vp]
        lib.launch_krt_spatial_3d_radius_query.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, vp]
        lib.launch_krt_moe_router_topk_f32.argtypes = [vp, vp, vp, ci, ci, ci, ci, ci, vp]
        lib.launch_krt_moe_weighted_combine_bf16.argtypes = [vp, vp, vp, vp, ci, ci, ci, vp]

    _KRT_CUDA_LIB = lib
    return lib


def probe_device_profile(device_id: int = 0) -> dict[str, Any]:
    lib = load_krt_cuda_lib()
    prof = KrtDeviceProfileC()
    rc = lib.krt_probe_device_profile(int(device_id), ctypes.byref(prof))
    if rc != 0:
        raise RuntimeError(f"krt_probe_device_profile failed rc={rc}")
    return prof.to_dict()


def configure_persisting_l2(stream: int, base_ptr: int, num_bytes: int, hit_ratio: float = 1.0) -> int:
    lib = load_krt_cuda_lib()
    return int(lib.krt_configure_persisting_l2(stream, base_ptr, int(num_bytes), float(hit_ratio)))


def reset_persisting_l2(stream: int) -> int:
    lib = load_krt_cuda_lib()
    return int(lib.krt_reset_persisting_l2(stream))


def _autotune_cache_path(prof: dict[str, Any]) -> Path:
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", prof["gpu_name"]).strip("_").lower()
    cache_dir = Path(os.environ.get("KRT_CACHE_DIR", str(Path.home() / ".cache" / "kumiko_runtime")))
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{slug}_sm{prof['cc']}.json"


def load_cached_tuning(prof: dict[str, Any], key: str) -> dict[str, Any] | None:
    p = _autotune_cache_path(prof)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data.get(key)
    except Exception:
        return None


def save_cached_tuning(prof: dict[str, Any], key: str, value: dict[str, Any]) -> None:
    p = _autotune_cache_path(prof)
    data: dict[str, Any] = {}
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data[key] = value
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")

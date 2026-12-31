"""
Kumiko Runtime (krt) v3 — Native Noesis-Halo v2 / v3 (Strict Total-O(1)) Integration
====================================================================================
Optional memory backend for `kumiko-runtime`:
  - Standalone PCLQ models default to Full O(T) Paged KV (zero Noesis-Halo dependency).
  - `PCLQ x Noesis-Halo` models (or explicit `--memory-mode noesis_halo|noesis_halo_v2|noesis_halo_v3`)
    activate Strict Total-O(1) Tier-0 GPU Working Desk + Native C++17 Host Pyramid (v2/v3)
    + optional v3 Pillar 1 (2nd-Order Antipodal Quadrature + Tier-XL 64x + ACT-R Decay)
    + optional v3 Pillar 2/3 (`EpistemicCrystalLattice` + `ChronoGrounder` reusing `krt`'s
      zero-copy 70%-depth hidden tap & `noesis_halo_gist` SafeTensors with 0.0M external model)
    + optional GPU Tier-4 `FilteredAnnIndex` sidecar.

Key guarantees:
  - Strict O(1) GPU VRAM & Host RAM from 4K -> 500M+ tokens (zero dynamic growth)
  - 100% CUDA Graph compatible M=1 Decode via circular ring `kv_write_slot_gpu` + SWA ring
  - Exact `+log(m_r)` multiplicity conservation across all 4 KV dtypes (BF16/FP8/INT8/Q4)
  - Safe ABI auto-detection across `v2_legacy`, `v2_500m`, and `v3` native shared libraries
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import importlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
from typing import Any

import numpy as np
import torch

try:
    from .krt_device import KrtLayerKvDescC, load_krt_cuda_lib
    from .krt_kv_cache import KRT_PAGE_SIZE, PagedKvCache
except ImportError:
    from krt_device import KrtLayerKvDescC, load_krt_cuda_lib
    from krt_kv_cache import KRT_PAGE_SIZE, PagedKvCache

NEG_INF_MASK = -1.0e30

# Priority class constants matching `llama_noesis_priority_class`
PRIO_P0_USER = 0
PRIO_P1_TERM = 1
PRIO_P2_NORMAL = 2
PRIO_P3_CASUAL = 3
PRIO_AUTO = 255

# Routing regime constants matching `llama_noesis_routing_regime`
REGIME_CSR = 0
REGIME_PEAKED = 1
REGIME_FLAT_HYBRID = 2
REGIME_ABSTAINED = 3

REGIME_NAMES = {
    0: "CSR",
    1: "PEAKED",
    2: "FLAT_HYBRID",
    3: "ABSTAINED",
}

GIST_TENSOR_PREFIX = "noesis_halo_gist."

# ==============================================================================
# ABI-Exact C Struct Definitions (v2_legacy / v2_500m / v3)
# ==============================================================================
_CONFIG_BASE_FIELDS = [
    ("window_size", ctypes.c_int32),
    ("sink_size", ctypes.c_int32),
    ("system_prefix_slots", ctypes.c_int32),
    ("recall_slots", ctypes.c_int32),
    ("page_size", ctypes.c_int32),
    ("n_recent_blocks", ctypes.c_int32),
    ("n_mid_blocks", ctypes.c_int32),
    ("n_long_blocks", ctypes.c_int32),
    ("n_dict_blocks", ctypes.c_int32),
    ("mid_anchors", ctypes.c_int32),
    ("long_anchors", ctypes.c_int32),
    ("dict_max_keys", ctypes.c_int32),
    ("dict_max_postings", ctypes.c_int32),
    ("pin_salience_thresh", ctypes.c_float),
    ("n_episodes", ctypes.c_int32),
    ("enable_episode_gist", ctypes.c_bool),
    ("episode_max_pages", ctypes.c_int32),
    ("episode_shift_cos", ctypes.c_float),
    ("gamma_prev", ctypes.c_float),
    ("gamma_next", ctypes.c_float),
    ("alpha_soft_id", ctypes.c_float),
    ("beta_superseded", ctypes.c_float),
    ("tau_rel", ctypes.c_float),
    ("tau_swap", ctypes.c_float),
    ("tau_alt", ctypes.c_float),
    ("tau_peak_delta5", ctypes.c_float),
    ("tau_peak_conf", ctypes.c_float),
    ("k_blk_peaked", ctypes.c_int32),
    ("k_blk_flat", ctypes.c_int32),
    ("eta_time_flat", ctypes.c_float),
    ("enable_log_mult_bias", ctypes.c_bool),
    ("enable_phase_aligned_coarsening", ctypes.c_bool),
]

_CONFIG_500M_FIELDS = [
    ("rope_interleaved", ctypes.c_bool),
    ("rephase_recall_beyond", ctypes.c_int32),
    ("n_xl_blocks", ctypes.c_int32),
    ("xl_anchors", ctypes.c_int32),
    ("idf_window_pages", ctypes.c_int32),
    ("dk_reset_pages", ctypes.c_int32),
    ("ema_warmup_tokens", ctypes.c_int32),
    ("decay_tau_pages", ctypes.c_float),
    ("beta_decay_p0", ctypes.c_float),
    ("beta_decay_p1", ctypes.c_float),
    ("beta_decay_p2", ctypes.c_float),
    ("beta_decay_p3", ctypes.c_float),
    ("hit_decay_pages", ctypes.c_float),
    ("enable_priority_decay", ctypes.c_bool),
]

_CONFIG_V3_FIELDS = [
    ("enable_quadrature_coarsening", ctypes.c_bool),
    ("quadrature_pairs", ctypes.c_int32),
]


class LlamaNoesisHaloConfigV2LegacyC(ctypes.Structure):
    _fields_ = _CONFIG_BASE_FIELDS + [("rephase_recall_beyond", ctypes.c_int32)]


class LlamaNoesisHaloConfigV2500MC(ctypes.Structure):
    _fields_ = _CONFIG_BASE_FIELDS + _CONFIG_500M_FIELDS


class LlamaNoesisHaloConfigV3C(ctypes.Structure):
    _fields_ = _CONFIG_BASE_FIELDS + _CONFIG_500M_FIELDS + _CONFIG_V3_FIELDS


# Default alias points to latest v3 struct
LlamaNoesisHaloConfigC = LlamaNoesisHaloConfigV3C


_METRICS_BASE_FIELDS = [
    ("host_bytes", ctypes.c_size_t),
    ("gpu_kv_est_bytes", ctypes.c_size_t),
    ("committed_evicted_tokens", ctypes.c_int64),
    ("sealed_pages_total", ctypes.c_int64),
    ("r_cnt", ctypes.c_int32),
    ("m_cnt", ctypes.c_int32),
    ("l_cnt", ctypes.c_int32),
    ("d_cnt", ctypes.c_int32),
    ("turn_idx", ctypes.c_int32),
    ("last_route_ms", ctypes.c_double),
    ("last_regime", ctypes.c_int32),
    ("last_abstained", ctypes.c_bool),
    ("last_used_continuity", ctypes.c_bool),
    ("gist_encoder_attached", ctypes.c_bool),
    ("gist_d_vec", ctypes.c_int32),
]

_METRICS_EXT_FIELDS = [
    ("xl_cnt", ctypes.c_int32),
    ("d_p0_cnt", ctypes.c_int32),
    ("d_p1_cnt", ctypes.c_int32),
    ("p0_pages_total", ctypes.c_int64),
    ("p1_pages_total", ctypes.c_int64),
    ("p3_pages_total", ctypes.c_int64),
]


def _metrics_to_dict(obj: ctypes.Structure) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fname, _ in obj._fields_:
        val = getattr(obj, fname)
        if fname == "last_regime":
            out[fname] = REGIME_NAMES.get(int(val), str(val))
        elif isinstance(val, bool):
            out[fname] = bool(val)
        elif isinstance(val, float):
            out[fname] = float(val)
        else:
            out[fname] = int(val)
    return out


class LlamaNoesisHaloMetricsV2LegacyC(ctypes.Structure):
    _fields_ = _METRICS_BASE_FIELDS

    def to_dict(self) -> dict[str, Any]:
        return _metrics_to_dict(self)


class LlamaNoesisHaloMetricsV3C(ctypes.Structure):
    _fields_ = _METRICS_BASE_FIELDS + _METRICS_EXT_FIELDS

    def to_dict(self) -> dict[str, Any]:
        return _metrics_to_dict(self)


LlamaNoesisHaloMetricsC = LlamaNoesisHaloMetricsV3C


class LlamaNoesisHaloRouteResultC(ctypes.Structure):
    _fields_ = [
        ("regime", ctypes.c_int32),
        ("abstained", ctypes.c_bool),
        ("used_turn_continuity", ctypes.c_bool),
        ("k_slots_cap", ctypes.c_int32),
        ("forced_max_frac", ctypes.c_float),
        ("max_raw", ctypes.c_float),
        ("top_adj", ctypes.c_float),
        ("delta5", ctypes.c_float),
        ("n_blocks", ctypes.c_int32),
        ("blocks", ctypes.c_int32 * 64),
        ("tiers", ctypes.c_int32 * 64),
        ("reason", ctypes.c_char * 128),
    ]

    def to_dict(self) -> dict[str, Any]:
        n = max(0, min(64, int(self.n_blocks)))
        return {
            "regime": REGIME_NAMES.get(int(self.regime), str(self.regime)),
            "abstained": bool(self.abstained),
            "used_turn_continuity": bool(self.used_turn_continuity),
            "k_slots_cap": int(self.k_slots_cap),
            "forced_max_frac": float(self.forced_max_frac),
            "max_raw": float(self.max_raw),
            "top_adj": float(self.top_adj),
            "delta5": float(self.delta5),
            "n_blocks": n,
            "blocks": [int(self.blocks[i]) for i in range(n)],
            "tiers": [int(self.tiers[i]) for i in range(n)],
            "reason": bytes(self.reason).split(b"\x00", 1)[0].decode("utf-8", errors="replace"),
        }


# ==============================================================================
# Safe ABI-Probing Dynamic Library Loader (v2_legacy / v2_500m / v3)
# ==============================================================================
_NOESIS_HALO_LIB: ctypes.CDLL | None = None
_NOESIS_HALO_ABI: str | None = None
_NOESIS_HALO_PATH: Path | None = None


def _detect_lib_abi(lib: ctypes.CDLL) -> str:
    if hasattr(lib, "llama_noesis_halo_antipodal_quadrature_f32"):
        return "v3"
    if hasattr(lib, "llama_noesis_halo_gather_blocks_kv_epoch"):
        return "v2_500m"
    return "v2_legacy"


def _bind_noesis_halo_lib(lib: ctypes.CDLL) -> str:
    abi = _detect_lib_abi(lib)
    if abi == "v3":
        cfg_cls = LlamaNoesisHaloConfigV3C
        met_cls = LlamaNoesisHaloMetricsV3C
    elif abi == "v2_500m":
        cfg_cls = LlamaNoesisHaloConfigV2500MC
        met_cls = LlamaNoesisHaloMetricsV3C
    else:
        cfg_cls = LlamaNoesisHaloConfigV2LegacyC
        met_cls = LlamaNoesisHaloMetricsV2LegacyC

    vp = ctypes.c_void_p
    ci = ctypes.c_int32
    cf = ctypes.c_float
    cd = ctypes.c_double
    cb = ctypes.c_bool
    cu8 = ctypes.c_uint8
    c64 = ctypes.c_int64
    cp = ctypes.c_char_p

    lib.llama_noesis_halo_default_config.argtypes = []
    lib.llama_noesis_halo_default_config.restype = cfg_cls

    if hasattr(lib, "llama_noesis_halo_effective_sink_size"):
        lib.llama_noesis_halo_effective_sink_size.argtypes = [ctypes.POINTER(cfg_cls)]
        lib.llama_noesis_halo_effective_sink_size.restype = ci

    lib.llama_noesis_halo_init.argtypes = [ctypes.POINTER(cfg_cls), ci, ci, ci, ci, vp, ci]
    lib.llama_noesis_halo_init.restype = vp

    lib.llama_noesis_halo_free.argtypes = [vp]
    lib.llama_noesis_halo_reset.argtypes = [vp]
    lib.llama_noesis_halo_reset_turn_state.argtypes = [vp]

    if hasattr(lib, "llama_noesis_halo_set_rope_freq_base"):
        lib.llama_noesis_halo_set_rope_freq_base.argtypes = [vp, cd]
        lib.llama_noesis_halo_set_rope_freq_base.restype = None

    if hasattr(lib, "llama_noesis_halo_rotate_k_f32"):
        lib.llama_noesis_halo_rotate_k_f32.argtypes = [vp, vp, ci, c64]
        lib.llama_noesis_halo_rotate_k_f32.restype = None

    if hasattr(lib, "llama_noesis_halo_ingest_evicted_ex"):
        lib.llama_noesis_halo_ingest_evicted_ex.argtypes = [vp, vp, vp, vp, vp, ci, c64, cp, cu8]
        lib.llama_noesis_halo_ingest_evicted_ex.restype = None

    lib.llama_noesis_halo_ingest_evicted.argtypes = [vp, vp, vp, vp, vp, ci, c64, cp]
    lib.llama_noesis_halo_ingest_evicted.restype = None

    lib.llama_noesis_halo_route_turn.argtypes = [
        vp, vp, ci, c64, cp, vp, vp, cb, ctypes.POINTER(LlamaNoesisHaloRouteResultC)
    ]
    lib.llama_noesis_halo_route_turn.restype = None

    if hasattr(lib, "llama_noesis_halo_gather_blocks_kv_epoch"):
        lib.llama_noesis_halo_gather_blocks_kv_epoch.argtypes = [
            vp, ci, ci, vp, ci, c64, c64, ci, vp, vp, vp, vp
        ]
        lib.llama_noesis_halo_gather_blocks_kv_epoch.restype = ci

    lib.llama_noesis_halo_gather_blocks_kv.argtypes = [vp, ci, ci, vp, ci, c64, ci, vp, vp, vp, vp]
    lib.llama_noesis_halo_gather_blocks_kv.restype = ci

    if hasattr(lib, "llama_noesis_halo_set_gist_encoder"):
        lib.llama_noesis_halo_set_gist_encoder.argtypes = [vp, ci, ci, vp, vp, vp, vp]
        lib.llama_noesis_halo_set_gist_encoder.restype = cb

    lib.llama_noesis_halo_load_gist_safetensors.argtypes = [vp, cp]
    lib.llama_noesis_halo_load_gist_safetensors.restype = cb

    if hasattr(lib, "llama_noesis_halo_project_gist"):
        lib.llama_noesis_halo_project_gist.argtypes = [vp, vp, vp, ci]
        lib.llama_noesis_halo_project_gist.restype = ci

    lib.llama_noesis_halo_revoke.argtypes = [vp, cp]
    lib.llama_noesis_halo_revoke.restype = ci

    lib.llama_noesis_halo_get_metrics.argtypes = [vp]
    lib.llama_noesis_halo_get_metrics.restype = met_cls

    lib.llama_noesis_halo_verify_invariants.argtypes = [vp]
    lib.llama_noesis_halo_verify_invariants.restype = cb

    if hasattr(lib, "llama_noesis_halo_antipodal_quadrature_f32"):
        lib.llama_noesis_halo_antipodal_quadrature_f32.argtypes = [
            vp, vp, vp, ci, ci, ci, ci, cf, vp, vp, vp, vp
        ]
        lib.llama_noesis_halo_antipodal_quadrature_f32.restype = cb

    setattr(lib, "_krt_halo_abi", abi)
    setattr(lib, "_krt_halo_cfg_cls", cfg_cls)
    setattr(lib, "_krt_halo_met_cls", met_cls)
    return abi


def _discover_noesis_halo_lib_candidates(explicit_path: str | Path | None = None) -> list[Path]:
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    env_p = os.environ.get("KRT_NOESIS_HALO_LIB")
    if env_p:
        candidates.append(Path(env_p))

    root = Path(__file__).resolve().parent.parent
    ext = ".dll" if os.name == "nt" else (".dylib" if sys.platform == "darwin" else ".so")
    prefix = "" if os.name == "nt" else "lib"

    # 1. Local kumiko-runtime/build/ (prefer v3/core if present alongside noesis_halo)
    candidates.append(root / "build" / f"{prefix}noesis_halo{ext}")
    candidates.append(root / "build" / f"{prefix}noesis_halo_core{ext}")

    # 2. NOESIS_HALO_DIR / NOESIS_HALO_REPO env hints
    for env_key in ("NOESIS_HALO_DIR", "NOESIS_HALO_REPO"):
        d = os.environ.get(env_key)
        if d:
            dp = Path(d)
            candidates.append(dp / "o1_engram_retrofit" / "native" / "bin" / f"{prefix}noesis_halo_core{ext}")
            candidates.append(dp / "native" / "bin" / f"{prefix}noesis_halo_core{ext}")
            candidates.append(dp / "build" / f"{prefix}noesis_halo{ext}")

    # 3. Installed `o1_engram_retrofit` package (optional)
    try:
        spec = importlib.util.find_spec("o1_engram_retrofit")
        if spec and spec.origin:
            pkg_root = Path(spec.origin).resolve().parent
            candidates.append(pkg_root / "native" / "bin" / f"{prefix}noesis_halo_core{ext}")
    except Exception:
        pass

    return candidates


def load_noesis_halo_lib(explicit_path: str | Path | None = None) -> ctypes.CDLL:
    """Dynamically load native `noesis_halo` / `noesis_halo_core` library with ABI auto-detection."""
    global _NOESIS_HALO_LIB, _NOESIS_HALO_ABI, _NOESIS_HALO_PATH
    if _NOESIS_HALO_LIB is not None and explicit_path is None:
        return _NOESIS_HALO_LIB

    candidates = _discover_noesis_halo_lib_candidates(explicit_path)
    lib_path = next((p for p in candidates if p.is_file()), None)
    if lib_path is None:
        raise FileNotFoundError(
            f"Native noesis_halo library not found (searched: {[str(c) for c in candidates]}). "
            "Set NOESIS_HALO_DIR when running build scripts, or set KRT_NOESIS_HALO_LIB."
        )

    lib = ctypes.CDLL(str(lib_path))
    abi = _bind_noesis_halo_lib(lib)
    setattr(lib, "_krt_halo_path", str(lib_path))
    if explicit_path is None:
        _NOESIS_HALO_LIB = lib
        _NOESIS_HALO_ABI = abi
        _NOESIS_HALO_PATH = lib_path
    return lib


def probe_noesis_halo_native(explicit_path: str | Path | None = None) -> dict[str, Any]:
    """Non-throwing probe reporting availability, ABI version (`v2_legacy`/`v2_500m`/`v3`), and path."""
    try:
        lib = load_noesis_halo_lib(explicit_path)
        return {
            "available": True,
            "abi_version": getattr(lib, "_krt_halo_abi", "unknown"),
            "path": getattr(lib, "_krt_halo_path", ""),
            "supports_v3_quadrature": hasattr(lib, "llama_noesis_halo_antipodal_quadrature_f32"),
            "supports_500m_epoch": hasattr(lib, "llama_noesis_halo_gather_blocks_kv_epoch"),
        }
    except Exception as e:
        return {
            "available": False,
            "abi_version": "none",
            "path": "",
            "supports_v3_quadrature": False,
            "supports_500m_epoch": False,
            "reason": str(e),
        }


# ==============================================================================
# PCLQ x Noesis-Halo Model Bundle Detection & Attachment (Zero-Touch Standalone)
# ==============================================================================
def _safetensors_has_gist_keys(st_path: Path) -> bool:
    """O(1) header-only inspection of a `.safetensors` file (reads only JSON header, 0 weights)."""
    try:
        if not st_path.is_file() or st_path.stat().st_size < 16:
            return False
        with st_path.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if hdr_len == 0 or hdr_len > 64 * 1024 * 1024:
                return False
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        for k in hdr.keys():
            if k.startswith(GIST_TENSOR_PREFIX) or k in ("mu_bg", "whiten_proj.weight"):
                return True
        return False
    except Exception:
        return False


def _index_json_has_gist_keys(idx_path: Path) -> bool:
    try:
        if not idx_path.is_file():
            return False
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        wmap = data.get("weight_map") or {}
        return any(k.startswith(GIST_TENSOR_PREFIX) for k in wmap.keys())
    except Exception:
        return False


def _find_gist_safetensors_in_dir(root: Path) -> Path | None:
    """O(1) seek priority matching Noesis-Halo spec (`noesis_halo_gist` / `noesis_halo` / `model`)."""
    if not root.is_dir():
        return None
    for name in ("noesis_halo_gist.safetensors", "noesis_halo.safetensors"):
        p = root / name
        if _safetensors_has_gist_keys(p):
            return p
    idx = root / "model.safetensors.index.json"
    if _index_json_has_gist_keys(idx):
        return idx
    single = root / "model.safetensors"
    if _safetensors_has_gist_keys(single):
        return single
    return None


@dataclass
class NoesisHaloBundleInfo:
    """Detected Noesis-Halo v2/v3 metadata attached to a PCLQ model or base model bundle."""

    detected: bool = True
    version: str = "v3"  # "v2" | "v3"
    strict_o1_config: dict[str, Any] = field(default_factory=dict)
    gist_safetensors_path: Path | None = None
    epistemic_lattice_config: dict[str, Any] | None = None
    enable_v3_lattice: bool = False
    format_version: str = ""
    source_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected": self.detected,
            "version": self.version,
            "strict_o1_config": dict(self.strict_o1_config),
            "gist_safetensors_path": str(self.gist_safetensors_path) if self.gist_safetensors_path else None,
            "epistemic_lattice_config": self.epistemic_lattice_config,
            "enable_v3_lattice": self.enable_v3_lattice,
            "format_version": self.format_version,
            "source_files": list(self.source_files),
        }


def detect_noesis_halo_bundle(
    model_dir: str | Path,
    base_dir: str | Path | None = None,
) -> NoesisHaloBundleInfo | None:
    """
    Detect whether `model_dir` (or its companion `base_dir`) is a `PCLQ x Noesis-Halo` bundle.

    Returns `None` for pure standalone PCLQ models so the runtime defaults cleanly to
    standard Full O(T) Paged KV with zero Noesis-Halo overhead or dependency.
    """
    search_dirs: list[Path] = [Path(model_dir)]
    if base_dir is not None and Path(base_dir).resolve() != Path(model_dir).resolve():
        search_dirs.append(Path(base_dir))

    meta_block: dict[str, Any] = {}
    source_files: list[str] = []
    gist_path: Path | None = None

    for d in search_dirs:
        if not d.is_dir():
            continue
        # 1. Dedicated adapter config JSON
        for cname in ("noesis_halo_adapter_config.json", "noesis_halo_config.json"):
            cp = d / cname
            if cp.is_file():
                try:
                    data = json.loads(cp.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        meta_block = {**data, **meta_block}
                        source_files.append(str(cp))
                except Exception:
                    pass
        # 2. Embedded `"noesis_halo"` key in `config.json`
        cfg_p = d / "config.json"
        if cfg_p.is_file():
            try:
                cfg_data = json.loads(cfg_p.read_text(encoding="utf-8"))
                nh = cfg_data.get("noesis_halo")
                if isinstance(nh, dict) and nh:
                    meta_block = {**nh, **meta_block}
                    source_files.append(str(cfg_p))
            except Exception:
                pass
        # 3. SafeTensors containing `noesis_halo_gist.*`
        if gist_path is None:
            gp = _find_gist_safetensors_in_dir(d)
            if gp is not None:
                gist_path = gp
                source_files.append(str(gp))

    if not meta_block and gist_path is None:
        return None

    # Resolve explicit gist file declared in metadata if not yet located
    if gist_path is None:
        for key in ("gist_shard_file", "gist_file"):
            rel = meta_block.get(key)
            if isinstance(rel, str) and rel:
                for d in search_dirs:
                    cand = d / rel
                    if cand.is_file():
                        gist_path = cand
                        source_files.append(str(cand))
                        break
            if gist_path is not None:
                break

    strict_cfg = dict(meta_block.get("strict_o1_pyramid") or {})
    fmt_ver = str(meta_block.get("format_version") or "")
    ep_cfg = meta_block.get("epistemic_lattice")
    explicit_ver = str(meta_block.get("halo_version") or meta_block.get("version") or "").lower()

    if explicit_ver in ("v3", "3", "noesis-halo-v3"):
        version = "v3"
    elif explicit_ver in ("v2", "2", "noesis-halo-v2"):
        version = "v2"
    elif (
        "v3" in fmt_ver.lower()
        or bool(strict_cfg.get("enable_quadrature_coarsening", False))
        or isinstance(ep_cfg, dict)
    ):
        version = "v3"
    else:
        version = "v2"

    enable_lattice = bool(
        meta_block.get("enable_v3_lattice", version == "v3" and isinstance(ep_cfg, dict))
    )
    return NoesisHaloBundleInfo(
        detected=True,
        version=version,
        strict_o1_config=strict_cfg,
        gist_safetensors_path=gist_path,
        epistemic_lattice_config=ep_cfg if isinstance(ep_cfg, dict) else None,
        enable_v3_lattice=enable_lattice,
        format_version=fmt_ver or (f"noesis-halo-{version}-pclq"),
        source_files=source_files,
    )


def attach_noesis_halo_to_pclq_bundle(
    pclq_model_dir: str | Path,
    *,
    halo_version: str = "v3",
    gist_safetensors: str | Path | None = None,
    strict_o1_overrides: dict[str, Any] | None = None,
    enable_v3_lattice: bool | None = None,
    epistemic_lattice_config: dict[str, Any] | None = None,
) -> Path:
    """
    Create/update `noesis_halo_adapter_config.json` inside a PCLQ model directory so it
    auto-boots as a `PCLQ x Noesis-Halo` model with 0-bit untouched PCLQ weight files.
    """
    root = Path(pclq_model_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"PCLQ model directory not found: {root}")
    ver = "v3" if str(halo_version).lower() in ("v3", "3", "noesis_halo_v3") else "v2"
    strict_cfg: dict[str, Any] = {
        "window_size": 1024,
        "sink_size": 4,
        "recall_slots": 512,
        "enable_quadrature_coarsening": (ver == "v3"),
        "quadrature_pairs": 4,
        "enable_priority_decay": True,
    }
    if strict_o1_overrides:
        strict_cfg.update(strict_o1_overrides)

    gist_name: str | None = None
    if gist_safetensors is not None:
        src = Path(gist_safetensors)
        if not src.is_file():
            raise FileNotFoundError(f"Gist safetensors not found: {src}")
        dst = root / "noesis_halo_gist.safetensors"
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        gist_name = dst.name

    adapter: dict[str, Any] = {
        "format_version": f"noesis-halo-{ver}-pclq-v3",
        "halo_version": ver,
        "memory_backend": "strict_o1_pyramid_tbcr",
        "strict_o1_pyramid": strict_cfg,
        "enable_v3_lattice": bool(ver == "v3" if enable_v3_lattice is None else enable_v3_lattice),
    }
    if gist_name is not None:
        adapter["gist_file"] = gist_name
        adapter["gist_shard_file"] = gist_name
        adapter["gist_tensor_prefix"] = GIST_TENSOR_PREFIX
    if epistemic_lattice_config is not None:
        adapter["epistemic_lattice"] = dict(epistemic_lattice_config)
    elif ver == "v3" and adapter["enable_v3_lattice"]:
        adapter["epistemic_lattice"] = {"preset": "compact", "d_emb": 256}

    out_path = root / "noesis_halo_adapter_config.json"
    out_path.write_text(json.dumps(adapter, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


# ==============================================================================
# Native C++17 Noesis-Halo v2 / v3 Engine Wrapper
# ==============================================================================
class NoesisHaloNativeEngine:
    """Thin RAII Python wrapper around `llama_noesis_halo_ctx` (strict O(1) v2/v3 host pyramid + TBCR)."""

    def __init__(
        self,
        n_global_layers: int,
        n_kv_heads: int,
        head_dim: int,
        hidden_size: int,
        inv_freq: np.ndarray | None = None,
        rotary_dim: int = 0,
        config_overrides: dict[str, Any] | None = None,
        lib_path: str | Path | None = None,
        halo_version: str = "auto",
        gist_safetensors_path: str | Path | None = None,
        rope_freq_base: float | None = None,
    ):
        self.lib = load_noesis_halo_lib(lib_path)
        self.abi_version: str = getattr(self.lib, "_krt_halo_abi", "v2_legacy")
        self.cfg = self.lib.llama_noesis_halo_default_config()

        # Apply version preset first (`v3` enables Pillar 1 2nd-Order Antipodal Quadrature)
        ver_norm = str(halo_version).lower()
        if ver_norm in ("auto", "noesis_halo"):
            self.halo_version = "v3" if self.abi_version == "v3" else "v2"
        elif ver_norm in ("v3", "3", "noesis_halo_v3"):
            self.halo_version = "v3"
        else:
            self.halo_version = "v2"

        if hasattr(self.cfg, "enable_quadrature_coarsening"):
            self.cfg.enable_quadrature_coarsening = (self.halo_version == "v3")
            if self.halo_version == "v3" and int(self.cfg.quadrature_pairs) <= 0:
                self.cfg.quadrature_pairs = 4

        # Apply caller config overrides safely (skip fields unsupported by older DLL ABI)
        valid_fields = {f[0] for f in self.cfg._fields_}
        if config_overrides:
            for k, v in config_overrides.items():
                if k in valid_fields and v is not None:
                    setattr(self.cfg, k, v)

        self.n_global_layers = int(n_global_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.hidden_size = int(hidden_size)

        inv_ptr = 0
        self._inv_freq_keep = None
        if inv_freq is not None and rotary_dim > 0:
            arr = np.ascontiguousarray(inv_freq, dtype=np.float32)
            self._inv_freq_keep = arr
            inv_ptr = arr.ctypes.data

        self.ctx = self.lib.llama_noesis_halo_init(
            ctypes.byref(self.cfg),
            self.n_global_layers,
            self.n_kv_heads,
            self.head_dim,
            self.hidden_size,
            inv_ptr,
            int(rotary_dim),
        )
        if not self.ctx:
            raise RuntimeError("llama_noesis_halo_init returned NULL")

        if rope_freq_base is not None and rope_freq_base > 0.0:
            self.set_rope_freq_base(float(rope_freq_base))

        self.gist_loaded = False
        self.gist_path: str | None = None
        if gist_safetensors_path is not None:
            self.gist_loaded = self.load_gist_safetensors(gist_safetensors_path)
            if self.gist_loaded:
                self.gist_path = str(gist_safetensors_path)

    def close(self) -> None:
        if getattr(self, "ctx", None):
            self.lib.llama_noesis_halo_free(self.ctx)
            self.ctx = None

    def __del__(self) -> None:
        self.close()

    def reset(self) -> None:
        self.lib.llama_noesis_halo_reset(self.ctx)

    def reset_turn_state(self) -> None:
        self.lib.llama_noesis_halo_reset_turn_state(self.ctx)

    def set_rope_freq_base(self, freq_base: float) -> bool:
        if hasattr(self.lib, "llama_noesis_halo_set_rope_freq_base"):
            self.lib.llama_noesis_halo_set_rope_freq_base(self.ctx, float(freq_base))
            return True
        return False

    def load_gist_safetensors(self, path: str | Path) -> bool:
        p = str(Path(path))
        ok = bool(self.lib.llama_noesis_halo_load_gist_safetensors(self.ctx, p.encode("utf-8")))
        if ok:
            self.gist_loaded = True
            self.gist_path = p
        return ok

    def project_gist(self, h_raw: np.ndarray) -> np.ndarray | None:
        """Project a `[hidden_size]` FP32 hidden state into normalized topic-gist space (0.0M external model)."""
        if not hasattr(self.lib, "llama_noesis_halo_project_gist"):
            return None
        h_c = np.ascontiguousarray(h_raw, dtype=np.float32).reshape(-1)
        if h_c.shape[0] != self.hidden_size:
            raise ValueError(f"Expected hidden vector of length {self.hidden_size}, got {h_c.shape[0]}")
        m = self.get_metrics()
        out_dim = int(m.get("gist_d_vec", 0)) or self.hidden_size
        out = np.empty((out_dim,), dtype=np.float32)
        got = int(self.lib.llama_noesis_halo_project_gist(self.ctx, h_c.ctypes.data, out.ctypes.data, out_dim))
        if got <= 0:
            return None
        return out[:got]

    def antipodal_quadrature_f32(
        self,
        k_c: np.ndarray,
        v_c: np.ndarray,
        weights: np.ndarray,
        *,
        n_power_iters: int = 3,
        max_dk_norm_ratio: float = 0.75,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """Direct C++17 Noesis-Halo v3 Pillar 1 2nd-order antipodal quadrature over `[Hkv, n, Dh]`."""
        if not hasattr(self.lib, "llama_noesis_halo_antipodal_quadrature_f32"):
            return None
        kc = np.ascontiguousarray(k_c, dtype=np.float32)
        vc = np.ascontiguousarray(v_c, dtype=np.float32)
        wc = np.ascontiguousarray(weights, dtype=np.float32)
        hkv, n, dh = kc.shape
        kp = np.empty((hkv, dh), dtype=np.float32)
        km = np.empty((hkv, dh), dtype=np.float32)
        vp = np.empty((hkv, dh), dtype=np.float32)
        vm = np.empty((hkv, dh), dtype=np.float32)
        ok = bool(
            self.lib.llama_noesis_halo_antipodal_quadrature_f32(
                kc.ctypes.data, vc.ctypes.data, wc.ctypes.data,
                int(hkv), int(n), int(dh), int(n_power_iters), float(max_dk_norm_ratio),
                kp.ctypes.data, km.ctypes.data, vp.ctypes.data, vm.ctypes.data,
            )
        )
        return (kp, km, vp, vm) if ok else None

    def ingest_evicted_ex(
        self,
        k_ev: np.ndarray,
        v_ev: np.ndarray,
        h_ev: np.ndarray,
        tok_ids: np.ndarray,
        start_pos: int,
        utf8_text: str | None = None,
        priority_hint: int = PRIO_AUTO,
    ) -> None:
        k_c = np.ascontiguousarray(k_ev, dtype=np.float32)
        v_c = np.ascontiguousarray(v_ev, dtype=np.float32)
        h_c = np.ascontiguousarray(h_ev, dtype=np.float32)
        t_c = np.ascontiguousarray(tok_ids, dtype=np.int32)
        n_ev = int(t_c.shape[0])
        assert k_c.shape == (self.n_global_layers, self.n_kv_heads, n_ev, self.head_dim)
        assert v_c.shape == k_c.shape
        assert h_c.shape == (n_ev, self.hidden_size)
        txt_b = utf8_text.encode("utf-8") if utf8_text is not None else None
        if hasattr(self.lib, "llama_noesis_halo_ingest_evicted_ex"):
            self.lib.llama_noesis_halo_ingest_evicted_ex(
                self.ctx, k_c.ctypes.data, v_c.ctypes.data, h_c.ctypes.data, t_c.ctypes.data,
                n_ev, int(start_pos), txt_b, int(priority_hint) & 0xFF,
            )
        else:
            self.lib.llama_noesis_halo_ingest_evicted(
                self.ctx, k_c.ctypes.data, v_c.ctypes.data, h_c.ctypes.data, t_c.ctypes.data,
                n_ev, int(start_pos), txt_b,
            )

    def ingest_evicted(
        self,
        k_ev: np.ndarray,
        v_ev: np.ndarray,
        h_ev: np.ndarray,
        tok_ids: np.ndarray,
        start_pos: int,
        utf8_text: str | None = None,
    ) -> None:
        self.ingest_evicted_ex(k_ev, v_ev, h_ev, tok_ids, start_pos, utf8_text=utf8_text, priority_hint=PRIO_AUTO)

    def route_turn(
        self,
        query_tokens: np.ndarray,
        t0: int,
        query_text: str | None = None,
        query_hidden: np.ndarray | None = None,
        query_q: np.ndarray | None = None,
        commit_turn_state: bool = True,
    ) -> dict[str, Any]:
        qt = np.ascontiguousarray(query_tokens, dtype=np.int32)
        qh_keep = None
        qh_ptr = 0
        if query_hidden is not None:
            qh_keep = np.ascontiguousarray(query_hidden, dtype=np.float32)
            qh_ptr = qh_keep.ctypes.data
        qq_keep = None
        qq_ptr = 0
        if query_q is not None:
            qq_keep = np.ascontiguousarray(query_q, dtype=np.float32)
            qq_ptr = qq_keep.ctypes.data
        txt_b = query_text.encode("utf-8") if query_text is not None else None
        res = LlamaNoesisHaloRouteResultC()
        self.lib.llama_noesis_halo_route_turn(
            self.ctx, qt.ctypes.data, int(qt.shape[0]), int(t0), txt_b,
            qh_ptr, qq_ptr, bool(commit_turn_state), ctypes.byref(res),
        )
        return res.to_dict()

    def gather_blocks_all_layers(
        self,
        block_ids: list[int],
        t0: int,
        max_slots: int,
        *,
        pos_epoch_offset: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Gather & RoPE-rephase selected recall blocks across all global layers and KV heads."""
        n_blk = len(block_ids)
        if n_blk == 0 or max_slots <= 0:
            empty_kv = np.zeros((self.n_global_layers, self.n_kv_heads, 0, self.head_dim), dtype=np.float32)
            return empty_kv, empty_kv, np.zeros((0,), dtype=np.float32), 0

        blk_arr = np.ascontiguousarray(block_ids, dtype=np.int32)
        out_k = np.zeros((self.n_global_layers, self.n_kv_heads, max_slots, self.head_dim), dtype=np.float32)
        out_v = np.zeros((self.n_global_layers, self.n_kv_heads, max_slots, self.head_dim), dtype=np.float32)
        out_log_m = np.zeros((max_slots,), dtype=np.float32)
        out_pos = np.zeros((max_slots,), dtype=np.int64)

        use_epoch = hasattr(self.lib, "llama_noesis_halo_gather_blocks_kv_epoch")
        n_gathered = 0
        for li in range(self.n_global_layers):
            for hi in range(self.n_kv_heads):
                lm_ptr = out_log_m.ctypes.data if (li == 0 and hi == 0) else 0
                pos_ptr = out_pos.ctypes.data if (li == 0 and hi == 0) else 0
                if use_epoch:
                    got = int(self.lib.llama_noesis_halo_gather_blocks_kv_epoch(
                        self.ctx, li, hi, blk_arr.ctypes.data, n_blk, int(t0), int(pos_epoch_offset), int(max_slots),
                        out_k[li, hi].ctypes.data, out_v[li, hi].ctypes.data, lm_ptr, pos_ptr,
                    ))
                else:
                    got = int(self.lib.llama_noesis_halo_gather_blocks_kv(
                        self.ctx, li, hi, blk_arr.ctypes.data, n_blk, int(t0), int(max_slots),
                        out_k[li, hi].ctypes.data, out_v[li, hi].ctypes.data, lm_ptr, pos_ptr,
                    ))
                if li == 0 and hi == 0:
                    n_gathered = got
        return out_k[:, :, :n_gathered, :], out_v[:, :, :n_gathered, :], out_log_m[:n_gathered], n_gathered

    def revoke(self, entity_utf8: str) -> int:
        return int(self.lib.llama_noesis_halo_revoke(self.ctx, entity_utf8.encode("utf-8")))

    def get_metrics(self) -> dict[str, Any]:
        d = self.lib.llama_noesis_halo_get_metrics(self.ctx).to_dict()
        d["halo_version"] = self.halo_version
        d["abi_version"] = self.abi_version
        d["quadrature_enabled"] = bool(getattr(self.cfg, "enable_quadrature_coarsening", False))
        return d

    def verify_invariants(self) -> bool:
        return bool(self.lib.llama_noesis_halo_verify_invariants(self.ctx))


# ==============================================================================
# Optional Noesis-Halo v3 Pillar 2/3 Bridge (`EpistemicCrystalLattice` + `ChronoGrounder`)
# ==============================================================================
class NoesisHaloV3LatticeBridge:
    """
    Optional zero-external-model Noesis-Halo v3 Pillar 2/3 bridge connecting `krt`'s
    zero-copy 70%-depth hidden tap & `noesis_halo_gist` projection to `EpistemicCrystalLattice`
    and `ChronoGrounder` (loaded lazily from `o1_engram_retrofit.v3` when installed).
    """

    def __init__(
        self,
        halo_engine: NoesisHaloNativeEngine | None = None,
        *,
        preset: str = "compact",
        d_emb: int = 256,
        config_overrides: dict[str, Any] | None = None,
        noesis_halo_repo: str | Path | None = None,
    ):
        self.halo_engine = halo_engine
        self.available = False
        self.lattice = None
        self.reason = ""
        self._role_map: dict[str, int] = {}
        self._stratum_episodic = 0
        self._stratum_knowledge = 1

        # Allow optional discovery via NOESIS_HALO_REPO env var if not pip-installed
        repo_hint = noesis_halo_repo or os.environ.get("NOESIS_HALO_REPO")
        if repo_hint:
            rp = str(Path(repo_hint).resolve())
            if rp not in sys.path and (Path(rp) / "o1_engram_retrofit").is_dir():
                sys.path.insert(0, rp)

        try:
            from o1_engram_retrofit.v3 import (
                EpistemicCrystalLattice,
                EpistemicLatticeConfig,
                ROLE_ASSISTANT,
                ROLE_DOCUMENT,
                ROLE_NAMED_SPEAKER,
                ROLE_SYSTEM,
                ROLE_USER,
                STRATUM_EPISODIC,
                STRATUM_KNOWLEDGE,
            )
            ov = dict(config_overrides or {})
            ov.pop("preset", None)
            ov.setdefault("d_emb", int(d_emb))
            cfg = EpistemicLatticeConfig.compact(**ov) if preset == "compact" else EpistemicLatticeConfig(**ov)
            self.lattice = EpistemicCrystalLattice(cfg)
            self._role_map = {
                "system": ROLE_SYSTEM,
                "user": ROLE_USER,
                "assistant": ROLE_ASSISTANT,
                "speaker": ROLE_NAMED_SPEAKER,
                "document": ROLE_DOCUMENT,
            }
            self._stratum_episodic = STRATUM_EPISODIC
            self._stratum_knowledge = STRATUM_KNOWLEDGE
            self.d_emb = int(cfg.d_emb)
            self.available = True
        except Exception as e:
            self.d_emb = 0
            self.reason = str(e)

    def _project_embedding(self, hidden_tap_f32: np.ndarray | None) -> np.ndarray | None:
        if hidden_tap_f32 is None or self.d_emb <= 0:
            return None
        vec = None
        if self.halo_engine is not None:
            vec = self.halo_engine.project_gist(hidden_tap_f32)
        if vec is None:
            vec = np.ascontiguousarray(hidden_tap_f32, dtype=np.float32).reshape(-1)
        if vec.shape[0] > self.d_emb:
            vec = vec[: self.d_emb]
        elif vec.shape[0] < self.d_emb:
            pad = np.zeros((self.d_emb,), dtype=np.float32)
            pad[: vec.shape[0]] = vec
            vec = pad
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-6:
            vec = (vec / nrm).astype(np.float32, copy=False)
        return vec

    def reset(self) -> None:
        if self.available and self.lattice is not None and hasattr(self.lattice, "reset"):
            self.lattice.reset()

    def ingest_turn(
        self,
        text: str,
        *,
        role: str = "user",
        speaker: str = "",
        session_id: int = 0,
        session_date: str = "",
        hidden_tap_f32: np.ndarray | None = None,
        stratum: str = "episodic",
    ) -> int:
        if not self.available or self.lattice is None or not text.strip():
            return -1
        emb = self._project_embedding(hidden_tap_f32)
        role_id = self._role_map.get(role.lower(), self._role_map.get("user", 1))
        st_id = self._stratum_knowledge if stratum == "knowledge" else self._stratum_episodic
        return int(
            self.lattice.ingest_turn(
                text,
                role=role_id,
                speaker=speaker,
                session_id=int(session_id),
                session_date_str=session_date,
                stratum_override=st_id,
                dense_vec=emb,
            )
        )

    def query(
        self,
        query_text: str,
        *,
        hidden_tap_f32: np.ndarray | None = None,
        query_date: str = "",
    ) -> dict[str, Any] | None:
        if not self.available or self.lattice is None or not query_text.strip():
            return None
        emb = self._project_embedding(hidden_tap_f32)
        res = self.lattice.retrieve(query_text, query_dense_vec=emb, query_date_str=query_date)
        return {
            "selected_cids": list(res.selected_cids),
            "working_desk_text": res.working_desk_text,
            "timeline_notes": list(res.timeline_notes),
            "abstain_hint": bool(res.abstain_hint),
            "abstain_reason": str(res.abstain_reason),
            "route_ms": float(res.route_ms),
        }

    def revoke(self, entity_utf8: str) -> int:
        if not self.available or self.lattice is None:
            return 0
        if hasattr(self.lattice, "revoke_entity"):
            return int(self.lattice.revoke_entity(entity_utf8))
        if hasattr(self.lattice, "revoke"):
            return int(self.lattice.revoke(entity_utf8))
        return 0

    def memory_bytes(self) -> int:
        if not self.available or self.lattice is None:
            return 0
        if hasattr(self.lattice, "host_bytes"):
            return int(self.lattice.host_bytes())
        return 0


# ==============================================================================
# Fixed Strict O(1) Tier-0 GPU Working Desk (Global Halo + SWA Circular Ring)
# ==============================================================================
class HaloWorkingDeskKvCache:
    """
    Strict O(1) Tier-0 GPU Working Desk built directly on `PagedKvCache` + `slot_log_mult`.

    Global layers (`kv_mode = 1`, `slot_log_mult != nullptr`):
      [0 .. sink_slots)                            : Pinned Sink (+ optional system prefix)
      [recall_base .. recall_base + recall_slots)  : Tier-0 Recall Bank (rephased + log(m_r))
      [window_base .. window_base + window_size)   : Circular Ring Working Window

    Sliding-Window layers (`kv_mode = 2`, `slot_log_mult == nullptr`, `swa_ring_cap > 0`):
      [0 .. swa_ring_cap)                          : Exact O(1) circular ring (`pos % swa_ring_cap`)
      with `swa_ring_cap >= sliding_window + max_prefill_chunk` (Theorem 15: zero collision!).
    """

    def __init__(
        self,
        n_layers: int,
        global_layer_indices: list[int],
        n_kv_heads: int,
        head_dim: int,
        dev: torch.device,
        kv_dtype: str = "fp8",
        sink_size: int = 4,
        system_prefix_slots: int = 0,
        recall_slots: int = 512,
        window_size: int = 1024,
        sliding_window: int = 0,
        max_prefill_chunk: int = 512,
    ):
        self.n_layers = int(n_layers)
        self.global_layer_indices = list(global_layer_indices)
        self.global_layer_set = set(self.global_layer_indices)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.dev = dev
        self.sliding_window = int(sliding_window)

        self.sink_len = int(sink_size) + int(system_prefix_slots)
        # Page-align region boundaries for clean page-level coalescing & invariants
        self.recall_base = ((self.sink_len + KRT_PAGE_SIZE - 1) // KRT_PAGE_SIZE) * KRT_PAGE_SIZE
        self.recall_slots = ((int(recall_slots) + KRT_PAGE_SIZE - 1) // KRT_PAGE_SIZE) * KRT_PAGE_SIZE
        self.window_base = self.recall_base + self.recall_slots
        self.window_size = ((int(window_size) + KRT_PAGE_SIZE - 1) // KRT_PAGE_SIZE) * KRT_PAGE_SIZE
        self.desk_cap = self.window_base + self.window_size

        # Exact collision-free circular ring capacity for Hybrid SWA layers
        if self.sliding_window > 0:
            min_swa = self.sliding_window + max(int(max_prefill_chunk), KRT_PAGE_SIZE)
            self.swa_ring_cap = max(
                self.desk_cap,
                ((min_swa + KRT_PAGE_SIZE - 1) // KRT_PAGE_SIZE) * KRT_PAGE_SIZE,
            )
        else:
            self.swa_ring_cap = 0

        pool_slots = max(self.desk_cap, self.swa_ring_cap)

        # Fixed O(1) PagedKvCache regardless of total token stream length (4K -> 500M+!)
        self.kv = PagedKvCache(
            n_layers=self.n_layers,
            n_kv_heads=self.n_kv_heads,
            max_seq=pool_slots,
            head_dim=self.head_dim,
            dev=dev,
            kv_dtype=kv_dtype,
            enable_sparse_meta=False,
        )
        # Shared FP32 +log(m_r) multiplicity & mask vector across all global layers!
        self.slot_log_mult = torch.full((self.desk_cap,), NEG_INF_MASK, device=dev, dtype=torch.float32)
        self.kv_write_slot_gpu = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._slot_ring = torch.zeros((32, 1), dtype=torch.int32).pin_memory()
        self._slot_ring_idx = 0

        self.total_tokens_seen = 0
        self.window_filled = 0
        self.window_head = 0  # next ring offset in [0 .. window_size)
        self.active_recall_len = 0

        # Host ring metadata for exact eviction accounting (strict O(1) size = window_size)
        self._ring_tok_ids = np.zeros((self.window_size,), dtype=np.int32)
        self._ring_pos = np.full((self.window_size,), -1, dtype=np.int64)
        self._ring_hidden: np.ndarray | None = None

    def reset(self) -> None:
        self.kv.reset()
        self.slot_log_mult.fill_(NEG_INF_MASK)
        self.total_tokens_seen = 0
        self.window_filled = 0
        self.window_head = 0
        self.active_recall_len = 0
        self._ring_pos.fill(-1)

    def vram_bytes(self) -> int:
        return self.kv.vram_bytes() + self.slot_log_mult.numel() * 4

    def allocate_write_slot(self, token_pos: int) -> tuple[int, int | None]:
        """
        Deterministically maps monotonic `token_pos` to its O(1) desk slot.
        Returns `(write_slot, evicted_slot_or_none)`:
          - `token_pos < sink_len` -> pinned sink slot `token_pos` (never evicted)
          - `token_pos >= sink_len` -> circular ring slot `window_base + ((token_pos - sink_len) % window_size)`
            (evicts previous occupant once `token_pos - sink_len >= window_size`)
        """
        if token_pos < self.sink_len:
            return token_pos, None
        ring_idx = (token_pos - self.sink_len) % self.window_size
        slot = self.window_base + ring_idx
        evicted = slot if (token_pos - self.sink_len) >= self.window_size else None
        return slot, evicted

    def set_step_meta_async(self, token_pos: int, write_slot: int) -> None:
        """Update RoPE pos, desk span, and write slot asynchronously (100% CUDA Graph safe!)."""
        desk_len = min(self.desk_cap, max(write_slot + 1, self.window_base + self.window_filled))
        self.kv.set_pos_len_async(token_pos, desk_len)
        idx = self._slot_ring_idx
        self._slot_ring_idx = (idx + 1) & 31
        self._slot_ring[idx, 0] = write_slot
        self.kv_write_slot_gpu.copy_(self._slot_ring[idx], non_blocking=True)
        # Mark newly written slot active (log_m = 0.0)
        self.slot_log_mult[write_slot] = 0.0

    def extract_slots_f32(self, slot_indices: list[int] | torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """GPU-extract `[n_global_layers, n_kv_heads, n_ev, head_dim]` FP32 K/V from Paged KV."""
        lib = load_krt_cuda_lib()
        slots_t = (
            slot_indices.to(self.dev, dtype=torch.int32).contiguous()
            if isinstance(slot_indices, torch.Tensor)
            else torch.tensor(slot_indices, device=self.dev, dtype=torch.int32)
        )
        n_ev = int(slots_t.numel())
        n_gl = len(self.global_layer_indices)
        k_gpu = torch.empty((n_gl, self.n_kv_heads, n_ev, self.head_dim), device=self.dev, dtype=torch.float32)
        v_gpu = torch.empty((n_gl, self.n_kv_heads, n_ev, self.head_dim), device=self.dev, dtype=torch.float32)
        stream = torch.cuda.current_stream(self.dev).cuda_stream

        for gi, li in enumerate(self.global_layer_indices):
            ks = self.kv.k_scales[li]
            vs = self.kv.v_scales[li]
            lib.launch_krt_paged_kv_extract_f32(
                self.kv.k_pools[li].data_ptr(),
                self.kv.v_pools[li].data_ptr(),
                ks.data_ptr() if ks is not None else 0,
                vs.data_ptr() if vs is not None else 0,
                self.kv.kv_dtype_id,
                self.kv.max_pages,
                self.kv.block_table.data_ptr(),
                slots_t.data_ptr(),
                k_gpu[gi].data_ptr(),
                v_gpu[gi].data_ptr(),
                n_ev,
                self.n_kv_heads,
                self.head_dim,
                stream,
            )
        torch.cuda.synchronize(self.dev)
        return k_gpu.cpu().numpy(), v_gpu.cpu().numpy()

    def inject_recall_from_halo(
        self,
        k_rec: np.ndarray,
        v_rec: np.ndarray,
        log_m: np.ndarray,
    ) -> int:
        """Quantize & inject RoPE-rephased FP32 recall KV + exact `+log(m_r)` into Tier-0 Recall Bank."""
        lib = load_krt_cuda_lib()
        n_inj = min(int(log_m.shape[0]), self.recall_slots)
        # Mask entire recall bank first, then activate [recall_base .. recall_base + n_inj)
        self.slot_log_mult[self.recall_base : self.recall_base + self.recall_slots] = NEG_INF_MASK
        self.active_recall_len = n_inj
        if n_inj <= 0:
            return 0

        slots_t = torch.arange(self.recall_base, self.recall_base + n_inj, device=self.dev, dtype=torch.int32)
        k_gpu = torch.from_numpy(np.ascontiguousarray(k_rec[:, :, :n_inj, :], dtype=np.float32)).to(self.dev, non_blocking=True)
        v_gpu = torch.from_numpy(np.ascontiguousarray(v_rec[:, :, :n_inj, :], dtype=np.float32)).to(self.dev, non_blocking=True)
        lm_gpu = torch.from_numpy(np.ascontiguousarray(log_m[:n_inj], dtype=np.float32)).to(self.dev, non_blocking=True)
        self.slot_log_mult[self.recall_base : self.recall_base + n_inj].copy_(lm_gpu, non_blocking=True)

        stream = torch.cuda.current_stream(self.dev).cuda_stream
        for gi, li in enumerate(self.global_layer_indices):
            ks = self.kv.k_scales[li]
            vs = self.kv.v_scales[li]
            lib.launch_krt_paged_kv_inject_f32(
                k_gpu[gi].data_ptr(),
                v_gpu[gi].data_ptr(),
                self.kv.k_pools[li].data_ptr(),
                self.kv.v_pools[li].data_ptr(),
                ks.data_ptr() if ks is not None else 0,
                vs.data_ptr() if vs is not None else 0,
                self.kv.kv_dtype_id,
                self.kv.max_pages,
                self.kv.block_table.data_ptr(),
                slots_t.data_ptr(),
                n_inj,
                self.n_kv_heads,
                self.head_dim,
                stream,
            )
        return n_inj

    def make_layer_desc(self, layer_idx: int) -> KrtLayerKvDescC:
        desc = self.kv.make_layer_desc(layer_idx)
        if layer_idx in self.global_layer_set:
            desc.slot_log_mult = self.slot_log_mult.data_ptr()
        else:
            desc.slot_log_mult = 0
        return desc

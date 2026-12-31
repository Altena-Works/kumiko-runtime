"""Kumiko Runtime (krt) v4 — High-Throughput Cross-GPU Hardware-Adaptive PCLQ Inference Runtime with Zero-Loss MODE_D_NP4P1, CUDA-Graph Speculative Verification, Optional Noesis-Halo v2/v3 O(1) Memory, Unified Spatial Index & MoE/Looped Topology."""

__version__ = "4.0.0"

from .krt_noesis_halo import (
    HaloWorkingDeskKvCache,
    NoesisHaloBundleInfo,
    NoesisHaloNativeEngine,
    NoesisHaloV3LatticeBridge,
    attach_noesis_halo_to_pclq_bundle,
    detect_noesis_halo_bundle,
    probe_noesis_halo_native,
)

__all__ = [
    "__version__",
    "HaloWorkingDeskKvCache",
    "NoesisHaloBundleInfo",
    "NoesisHaloNativeEngine",
    "NoesisHaloV3LatticeBridge",
    "attach_noesis_halo_to_pclq_bundle",
    "detect_noesis_halo_bundle",
    "probe_noesis_halo_native",
]

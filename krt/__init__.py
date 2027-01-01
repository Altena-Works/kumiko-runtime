"""Kumiko Runtime (krt) v5 — High-Throughput Cross-GPU Hardware-Adaptive PCLQ Inference Runtime with Zero-Polar MODE_E_ZP4, Pure-Bit MODE_F_FITQ2, Zero-Stack MODE_D_NP4P1, Fused Tensor Core M=2..16 Tree Speculative Verification, Async-Overlapped K_STAGE=64 & Zero-Unpack Prefill, Universal Multi-Protocol Agent Gateway + PagedPrefixPool, sm_120a Native MXFP4, Noesis-Halo v2/v3 O(1) Memory, and 30 Lean 4 Proofs."""

__version__ = "5.0.0"

from .krt_noesis_halo import (
    HaloWorkingDeskKvCache,
    NoesisHaloBundleInfo,
    NoesisHaloNativeEngine,
    NoesisHaloV3LatticeBridge,
    attach_noesis_halo_to_pclq_bundle,
    detect_noesis_halo_bundle,
    probe_noesis_halo_native,
)
from .krt_prefix_pool import PagedPrefixPool, PrefixLease

__all__ = [
    "__version__",
    "HaloWorkingDeskKvCache",
    "NoesisHaloBundleInfo",
    "NoesisHaloNativeEngine",
    "NoesisHaloV3LatticeBridge",
    "PagedPrefixPool",
    "PrefixLease",
    "attach_noesis_halo_to_pclq_bundle",
    "detect_noesis_halo_bundle",
    "probe_noesis_halo_native",
]

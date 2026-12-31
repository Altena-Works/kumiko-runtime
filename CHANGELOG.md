# Changelog

All notable changes to **Kumiko Runtime (`krt`)** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- OSS governance and community documentation (`CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `CHANGELOG.md`, `CITATION.cff`).
- Structured GitHub Issue Forms (`.github/ISSUE_TEMPLATE/`), `.editorconfig`, `.gitattributes`, and GitHub Actions CPU/Rust/hygiene CI (`.github/workflows/ci.yml`).
- Links and citation metadata for the published [PCLQ v1.0 Preprint](https://github.com/Altena-Works/research/tree/main/pclq).

## [3.0.0] - 2026-12-31

### Added
- **MIT + NO CLAUDE License (`MITNC-1.0`)**: Added verbatim `LICENSE`, `NOTICE`, and `SPDX-License-Identifier: LicenseRef-MITNC-1.0` metadata in `pyproject.toml` and `rust/Cargo.toml`.
- **Optional Noesis-Halo v2 / v3 Integration**: Automatic bundle detection (`--memory-mode auto`) preserving standalone Full $O(T)$ Paged KV as default while enabling Strict Total-$O(1)$ Tier-0 Working Desk + `+\log(m_r)` multiplicity-corrected attention on Halo bundles or explicit `--memory-mode noesis_halo[_v2|_v3]`.
- **Unified Spatial Index Engine (`csrc/krt_spatial_index.cuh`)**: Portable CUDA 2-Stage 128D IVF + 4x3D Filtered ANN / Prefix / Macro-Block / VLA index with optional dynamic OptiX 8/9 RT-Core plugin ABI (`csrc/krt_rt_plugin_abi.h`, `csrc/optix_plugin/`).
- **Hybrid SWA + Global & Sparse MoE / Looped Primitives**: Collision-free SWA circular ring (`C >= W + M`), FP32 MoE Top-K router & weighted combine (`csrc/krt_moe.cuh`), and multi-pass looped layer execution.
- **Formal Verification**: Expanded `formal/PclqRtInvariants.lean` to **15 axiom-clean Lean 4.36.0 theorems** (0 warnings, 0 `sorry`, standard axioms only).
- **Zero-Spill 5-Arch Fatbin**: Default build targeting `sm_80, sm_86, sm_89, sm_90a, sm_120 + compute_80` PTX with 0 register spills across all kernel instances.

## [2.0.0] - 2026-12-29

### Added
- Cross-GPU hardware abstraction (`csrc/krt_arch_hal.cuh`, `krt/krt_device.py`) with 3-tier VRAM policy, Persisting L2 pinning, and cached 20-ms per-GPU LUT micro-autotuner.
- Pure C++/CUDA full-model layer engine (`csrc/krt_layer_engine.cuh`) with CUDA Graph M=1 decode and Option 1 Full $O(T)$ Paged KV (`BF16`, `FP8 E4M3`, `INT8`, `Q4_0` group-32) + optional sparse page pruning.
- Persistent Stream-K decode (`R1`) with 4 LUT backends and 0-bitstream-change Multi-Symbol 2-Pair 10-bit LUT, plus `R2` (`M=2..16`) speculative TC verification, `R3` (`M=17..64`) fused MMA, and `R4` (`M>64`) 128x128 IGEMM.
- Zero-borrow `Q4_0` group-64 DP4A LM-Head and zero-VRAM N-gram / Prompt-Lookup speculative drafter (`krt/krt_speculative.py`).
- OpenAI-compatible HTTP server (`krt-serve` / `krt/serve_pclq_openai.py`), vector architecture diagrams (`docs/figures/`), brand assets (`docs/assets/logo/`), and 10 Lean 4 proofs.

## [1.0.0] - 2026-12-28

### Added
- Initial single-GPU Blackwell (`sm_120`) on-the-fly inference runtime for Polar-Coded Lattice Quantization (`PCLQ`, $N = 16{,}384$) with `0.000000 dB` archive parity.
- Multi-threaded C++17/OpenMP PCLQ-RT v1 transcoder (`csrc/pclq_rt_transcode_cpu.cpp`) and AVX-512 VNNI Rust CPU companion benchmark (`rust/src/bin/pclq_cpu_gemv.rs`).

# Changelog

All notable changes to **Kumiko Runtime (`krt`)** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [4.0.1] - 2027-01-01

### Fixed
- **Speculative CUDA-Graph Stale KV Cache & Determinism (`krt/pclq_runtime.py`, `csrc/krt_paged_kv_attn.cuh`, `krt/serve_pclq_openai.py`)**:
  - Invalidated `KumikoRuntime._spec_graphs` (and bumped `_kv_bind_gen`) on every `bind_kv_cache()` / `bind_halo_desk()` call and on `generate_greedy()` exit, and verified the bound KV pool pointer signature before replaying captured `krt_engine_spec_step` graphs. Prevents replaying graphs with stale KV pool addresses when PyTorch's caching allocator reuses `block_table` / `spec_logits` across consecutive runs or prompts.
  - Replaced per-step pageable CPU tensor allocations in `verify_spec_chain_graph()` with race-free pinned host ring buffers (`_spec_meta_ring`, `_spec_emb_host`) and an invariant static `_spec_mask_gpu`; reset `NgramPromptDrafter` on new `generate_greedy()` calls, `/v1/reset_cache`, and `lcp == 0` requests.
  - Matched `k_krt_gqa_paged_tree_split` active draft token KV dequantization to `k_krt_gqa_paged_flash_decode_split`'s `__half` SMEM rounding, eliminating FP8/INT8 Token-0 drift between speculative verify and `M=1` decode.
- **16 GB Windows WDDM VRAM Spillover Guard (`krt/krt_kv_cache.py`, `krt/pclq_runtime.py`, `scripts/bench_krt_v2.py`, `krt/serve_pclq_openai.py`)**:
  - Added exact `PagedKvCache.estimate_vram_bytes()` / `max_seq_for_vram_budget()` and `KumikoRuntime.recommended_max_seq()` with OS-aware WDDM headroom checks.
  - Changed CLI default `--max-seq` to `0` (auto-sizing up to `32768` within safe free VRAM headroom) and added explicit spillover warnings when a user-specified `--max-seq` exceeds safe GPU headroom.
- **Cross-SM GPU Test Assertions (`tests/test_krt_v2_gpu.py`, `tests/test_krt_v4_gpu.py`)**:
  - Aligned `test_krt_v4_gpu.py` random LM-head near-tie verification with `test_krt_v2_gpu.py` (`top1_match or top1_gap < 0.05`) and added a multi-run KV-rebind speculative CUDA-Graph determinism regression test (`[3/3 SPEC_GRAPH REBIND & DETERMINISM]`).
  - Aligned `test_krt_v2_gpu.py` `[5/8 MULTI-4 STREAM-K]` BF16 split-reduction tolerance (`5e-4`, matching 4W-vs-1W) and quantized KV prefill-vs-decode tolerance (`1e-2` for `fp8`/`int8`/`q4`) across 36-SM and 76-SM GPUs.

### License — Full Open-Source Release (Standard MIT License)
- **Relicensed v4 to the Standard MIT License (`SPDX-License-Identifier: MIT`)**: Removed the `MITNC-1.0` (`MIT + NO CLAUDE`) restriction completely on `v4.0.0` and returned `kumiko-runtime` (CUDA/C++17/Rust/Python source code, Lean 4 formal proofs, lookup tables, figures, and documentation) to the standard OSI-approved **MIT License**.

## [4.0.0] - 2027-01-01

### Added
- **Zero-Loss `MODE_D_NP4P1` (`rt_mode = 4`, default) & `MODE_C_BP3E4` (`rt_mode = 3`)**: OpenMP in-memory repacking (`pclq_rt_repack_g2_to_np4p1_cpu` / `pclq_rt_repack_g2_to_bp3e4_cpu`) absorbs the `neg` Polar plane and eliminates Huffman serial bitstream dependencies and LUT warp divergence with `0.000000` archive parity (`--weight-mode auto|np4p1|bp3e4|g2`).
- **Precomputed 16 KB `ps_fast_tbl` (`build_fast_ps_polar_table`, `krt_engine_set_ps_fast_table`)**: Skips 74.4% zero-mask Polar words and replaces dynamic PDEP with a branchless 15-op shift-only table in `decode_polar_ps_only_warp_ldg<FAST_PS>`.
- **CUDA-Graph `M = 2..8` Speculative Verification (`krt_engine_spec_step`)**: Fused `k_krt_streamk_np4p1_mbatch` (`MB ∈ {4, 8}`) + `k_krt_gqa_tree_split_combine` + GPU argmax (`32 B` H2D) paired with an **$O(1)$ incremental suffix `NgramPromptDrafter`** (`max_n=6`, `max_search_window=65536`, `< 0.02 ms/step`, `--speculative auto|ngram|none`, `--spec-max-draft 7`).
- **Bundled PCLQ Lookup Tables (`tables/pclq_n16k_*.bin`) & `model_dir` Fallback**: Ships all 5 `DP160001` tables (`1.50`, `2.00`, `3.00`, `4.00`, `8.00` bpw; `2.35 MiB` total) via `.gitignore` exception `!tables/pclq_n16k_*.bin`, with `resolve_table_path()` falling back to `model_dir` and `model_dir/tables`.
- **OpenAI Server Telemetry & Controls (`krt/serve_pclq_openai.py`)**: Added `--reasoning-effort`, `--audit-jsonl`, `POST /v1/reset_cache`, `speed_stats` in `/v1/health`, `stop` sequence handling, and `prompt_tokens_details.cached_tokens`.
- **Formal Verification & Tests**: Expanded `formal/PclqRtInvariants.lean` to **18 axiom-clean Lean 4.36.0 theorems** (adding Theorems 16–18 for `MODE_D_NP4P1` sign absorption, carry-free `-31` SWAR bias, and speculative chain bounds), plus `tests/test_krt_v4_cpu.py`, `tests/test_krt_v4_gpu.py`, and `docs/architecture_v4.md`.
- OSS governance, issue forms, citation metadata, and CI workflow (`.github/workflows/ci.yml` now verifying v2/v3/v4 CPU suites and bundled lookup tables).

### Changed
- **Prefill & Long-Context Kernels**: Upgraded `k_krt_igemm_v2_128x128` to a 4-stage `cp.async.cg` + 1-bit XOR-swizzled `ldmatrix.x4/x2` pipeline; raised unpack `Carveout` to `100` (4–6× higher occupancy); bypassed single-warp `R3 (M64)` tails; bumped default `prefill_chunk` to `1024`; scaled `kv_n_splits` to `32` on `>= 60` SM GPUs; and upgraded legacy `MODE_A_G2` to a 13-bit SMEM LUT with `USE_FW2` template separation and branchless 5-stage PDEP `expand_info_word`.
- **Persisting L2 Policy (`csrc/krt_arch_hal.cuh`)**: Capped persisting L2 set-aside at `50%` of `max_persisting_l2` with `missProp = cudaAccessPropertyNormal` so active weight streams and unpacked INT8 tiles are never evicted as streaming accesses.
- **Measured 30B Performance (RTX 5070 Ti, `Muse-Glimmer-1.5-30B-PCLQ` 4.00 bpw, FP8 KV, Q4 LM-Head, `14.19 GB` alloc)**: Pure `M=1` Decode `5.06 → 16.11 tok/s` (`@128`, `3.18×`) and `4.74 → 15.17 tok/s` (`@12K`, `3.20×`); Speculative Code-Edit Decode **`61.40 tok/s`** (`100%` exact greedy parity over 192 tokens); Prefill `M=1024` **`1,898 tok/s`** and `M=20` tail `~2,700 → 178.4 ms` (`~15.1×`).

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

<div align="center">
  <br>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo/logo-horizontal/kumiko-horizontal-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo/logo-horizontal/kumiko-horizontal-light.svg">
    <img alt="KUMIKO — Kumiko Runtime (krt) v3" src="docs/assets/logo/logo-horizontal/kumiko-horizontal-light.svg" width="440">
  </picture>
  <br><br>
  <strong>Cross-GPU, Hardware-Adaptive Single-GPU Inference Runtime for Polar-Coded Lattice Quantization (<code>N = 16,384</code>)</strong>
  <br>
  <sub>Ampere (<code>sm_80</code> / <code>sm_86</code>) &middot; Ada (<code>sm_89</code>) &middot; Hopper (<code>sm_90a</code>) &middot; Blackwell (<code>sm_100a</code> / <code>sm_120</code>) &middot; AVX-512 VNNI Companion</sub>
  <br><br>
  <a href="https://github.com/Altena-Works/kumiko-runtime/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Altena-Works/kumiko-runtime/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MITNC-1.0" src="https://img.shields.io/badge/License-MITNC--1.0-0E2230.svg"></a>
  <a href="formal/PclqRtInvariants.lean"><img alt="Lean 4.36.0: 15 Theorems" src="https://img.shields.io/badge/Lean%204.36.0-15%20Theorems-2B8A6E.svg"></a>
  <a href="https://github.com/Altena-Works/research/tree/main/pclq"><img alt="Preprint: PCLQ v1.0" src="https://img.shields.io/badge/Preprint-PCLQ%20v1.0-3B73B9.svg"></a>
  <a href="https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-PCLQ"><img alt="Hugging Face: Muse-Glimmer-1.5-30B-PCLQ" src="https://img.shields.io/badge/Hugging%20Face-30B--PCLQ-E8A900.svg"></a>
  <br><br>
  <a href="#overall-architecture">Architecture</a> &nbsp;&middot;&nbsp;
  <a href="#execution-regimes">Execution Regimes</a> &nbsp;&middot;&nbsp;
  <a href="#core-theory--algorithms">Core Theory</a> &nbsp;&middot;&nbsp;
  <a href="#formal-verification">Lean 4 Proofs</a> &nbsp;&middot;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&middot;&nbsp;
  <a href="#repository-layout">Layout</a> &nbsp;&middot;&nbsp;
  <a href="#paper--citation">Paper</a> &nbsp;&middot;&nbsp;
  <a href="#contributing--security">Contributing</a> &nbsp;&middot;&nbsp;
  <a href="#license">License</a>
  <br><br>
</div>

---

**Kumiko Runtime (`krt`) v3** executes **Polar-Coded Lattice Quantization (PCLQ, $N = 16{,}384$)** checkpoints on a single GPU with **0.000000 dB archive parity**, zero PyTorch eager layer overhead, and zero hardcoded GPU parameters. **By default, standalone PCLQ models run in pure Option 1 Full $O(T)$ Paged KV mode** with zero external memory dependencies; **`PCLQ × Noesis-Halo` (v2 & v3)** models and explicit `--memory-mode noesis_halo[_v2|_v3]` opt-ins seamlessly activate Strict Total-$O(1)$ memory alongside the **Unified Spatial Index Engine** (CUDA 2-Stage 128D IVF + optional OptiX RT-Core plugin), **Looped / Sparse MoE** topology primitives, and **15 axiom-clean Lean 4 formal proofs**.

| Codec & Parity | Cross-GPU Portability | Long-Context Memory (Selectable) | Formal Guarantees |
| :--- | :--- | :--- | :--- |
| **PCLQ ($N = 16{,}384$)**<br>$G_4 \otimes G_{4096}$, 0-ANS / 0-Mul<br>`0.000000 dB` exact decode | **5-Arch Fatbin + PTX**<br>`sm_80 / 86 / 89 / 90a / 120`<br>`+ compute_80`, 0 spills | **Default: Full $O(T)$ Paged KV**<br>`BF16 / FP8 / INT8 / Q4_0` + 2-Stage 128D Pruner<br>**Optional: Noesis-Halo v2 / v3** ($O(1)$) | **15 Lean 4 Theorems**<br>0 warnings, 0 `sorry`<br>standard axioms only |

---

## Overall Architecture

![Kumiko Runtime (krt) v2 Cross-GPU Hardware-Adaptive Architecture](docs/figures/fig1_overall_architecture.png)

> **Figure 1 | Kumiko Runtime (`krt`) v2 end-to-end architecture and cross-GPU hardware mapping.** **(01)** `KrtDeviceProfile` dynamically probes SM count, SMEM, L2 / Persisting L2, Cluster DSMEM, RT-Core availability, and VRAM tier at startup, pinning hot activations and KV in Persisting L2 while streaming 1-use compressed PCLQ tiles via `cp.async.cg.L2::128B` (evict-first). **(02)** SMEM-adaptive 2-pass Hadamard $Q_L$ prep routes batches across four Speed-of-Light compute regimes (`R1`–`R4`). **(03)** The pure C++/CUDA layer engine executes all decoder layers with zero PyTorch eager ops and zero dense masks over Full $O(T)$ Paged KV and an optional `ctx >= 32K` sparse page pruner. **(04)** Output projection uses a zero-borrow `Q4_0` group-64 DP4A LM-Head and deterministic GPU Argmax, backed by 10 Lean 4 proofs, a zero-spill 5-arch fatbin, and an AVX-512 VNNI Rust companion. *(Vector source: [fig1_overall_architecture.svg](docs/figures/fig1_overall_architecture.svg))*

### Cross-GPU Hardware Abstraction & 3-Tier VRAM Policy

At initialization, `krt_probe_device_profile` (`csrc/krt_arch_hal.cuh`) inspects the active GPU and caches a 20-ms first-run LUT micro-autotuner profile per device. Compressed weight reads bypass L1 (`cp.async.cg` + `L2::evict_first`) while hot activations and KV windows reside in Persisting L2, with PDL overlap enabled automatically on `sm_90+`.

| VRAM Tier | Target Capacity | `embed_tokens` Placement | Default Paged KV | Default LM-Head |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0** | `>= 22 GiB` | GPU-resident | `FP8 E4M3` (`2.0×` smaller) | `Q4_0` or `INT8` |
| **Tier 1** | `14–21 GiB` (e.g., 16 GB consumer GPUs) | Pinned Host RAM (Async DMA) | `FP8 E4M3` / `Q4_0` | `Q4_0` (`0.68 GiB` @ 202K vocab) |
| **Tier 2** | `< 14 GiB` | Pinned Host RAM (Async DMA) | `Q4_0` group-32 (`3.6×` smaller) | `Q4_0` group-64 DP4A |

---

## Execution Regimes

`csrc/krt_kernels.cu` dispatches every matmul and projection onto the optimal Speed-of-Light regime for batch size `M`:

| Regime | Batch `M` | Primary Kernels | Key v2 Capabilities |
| :--- | :---: | :--- | :--- |
| **Input Prep** | Any `M` | `k_krt_prep_i8_blk`, `k_krt_prep_multi_i8_blk`, `k_krt_postnorm_res_add` | SMEM-adaptive 2-pass Hadamard $Q_L$ (`FP32` SMEM → `FP16` SMEM up to `K = 49,152` → L2-tiled fallback); centered (`1+w`) & standard RMSNorm |
| **R1: Decode** | `M = 1` | `k_krt_streamk_multi_m1` | 1-warp/CTA Persistent Stream-K (0% wave quantization, single-kernel deterministic barrier reduction, 0 float `atomicAdd`, 0 extra reduce kernel) + 4 auto-tuned LUT backends (`SMEM`, `Reg-L0+SMEM`, `L1Tex`, `SMEM+TMU Dual-Port`) + 0-bitstream-change **Multi-Symbol 2-Pair 10-bit LUT** |
| **R2: Speculative** | `M = 2..16` | `k_krt_mma_m16` | On-the-fly Tensor Core `mma.m16n8k32.s8` verifying 2–16 draft tokens in ~1× weight bandwidth with zero-VRAM N-gram / Prompt-Lookup drafting |
| **R3: Medium Batch** | `M = 17..64` | `k_krt_fused_mma_m64` | Fused on-the-fly SMEM-panel TC MMA (zero global DRAM unpack write/read round-trip) |
| **R4: Prefill** | `M > 64` | `k_krt_unpack_nk` + `k_krt_igemm_v2_128x128` | `128×128` 3-stage `cp.async.cg` software pipeline + zero-bank-conflict 48B-stride SMEM + L2 Z-order CTA swizzling (`GROUP_M = 8`) + per-tile scaling |
| **LM-Head & Argmax** | Any `M` | `k_krt_q4_lmhead_softcap`, `k_krt_int8_lmhead_softcap`, `k_krt_argmax_f32` | Zero-borrow `Q4_0` group-64 DP4A (`0.68 GiB` vs `1.25 GiB` INT8) + fused `output_multiplier` / `softcap * tanh` + deterministic GPU Argmax |

---

## Core Theory & Algorithms

### 1. PCLQ Rotation, Exact Polar Kronecker Transpose & Carry-Free SWAR

![Core Theory I: PCLQ Rotation, Polar Kronecker Transpose and 7-Op Carry-Free SWAR](docs/figures/fig2_pclq_polar_swar_theory.png)

> **Figure 2 | Mathematical foundations of lossless on-the-fly PCLQ reconstruction (`formal/PclqRtInvariants.lean`, Theorems 1–5).** **(a)** Activations undergo an orthonormal 2-pass strided Hadamard rotation $Q_L = H_{128}\operatorname{diag}(s_2)P_{\text{stride}}H_{128}$; weights reconstruct as $w = (-1)^{\text{neg}}(8q + 2\cdot ps + 1)\Delta_{\text{tile}}$ from canonical-prefix base symbols $q$ and $G_2^{\otimes 14}$ Polar coset bits with `0.000000 dB` archive parity. **(b)** Theorem 1 proves that transposing any $2^a \times 2^b$ tile before 1D row-major Polar transform equals transposing afterward via Fubini commutativity over $\mathrm{GF}(2)$, eliminating runtime SMEM transposes. **(c)** Theorems 2–5 prove that pre-baking $b_0 = 8q+1 \pmod{256}$ leaves bit 1 clear for carry-free `+2·ps` OR and keeps every byte odd so branchless 2's-complement negation `(pk ^ mask) + nl` yields zero inter-lane carry across all 4 packed bytes, while dual-ended lane slices (`p_fwd++` vs `--p_bwd`) stay strictly disjoint for 2-way ILP. *(Vector source: [fig2_pclq_polar_swar_theory.svg](docs/figures/fig2_pclq_polar_swar_theory.svg))*

### 2. Persistent Stream-K Scheduling & 3-Tier Multi-Symbol LUT Hierarchy

![Core Theory II: Persistent Stream-K Scheduling and 3-Tier Multi-Symbol LUT](docs/figures/fig3_streamk_lut_theory.png)

> **Figure 3 | Zero-wave-quantization scheduling and multi-tier LUT acceleration (`csrc/krt_kernels.cu`, Theorems 6–8).** **(a)** Standard grid launches waste SM capacity during partial tail waves; Persistent Stream-K assigns contiguous work-tile intervals $[w_{\text{begin}}(c), w_{\text{end}}(c))$ across $G$ resident 1-warp CTAs with closed-form tile ownership (Theorems 6–7) and Barrett FastDiv (Theorem 8), finishing split-$K$ tiles inside a single kernel via a self-resetting deterministic barrier with zero float `atomicAdd` and zero second reduce kernel. **(b)** A 20-ms per-GPU micro-autotuner chooses among four LUT backends spanning Register L0 (`__shfl_sync`), 4 KB SMEM L1, and TMU read-only cache (`__ldg`) dual-porting (`bsA` on SMEM, `bsB` on TMU). **(c)** The 0-bitstream-change Multi-Symbol 2-Pair 10-bit LUT emits four packed INT8 weights per lookup whenever $\ell_1 + \ell_2 \le 10$, verified bit-exact across all 8 `(4 LUT backends × Multi-Symbol {0, 1})` combinations. *(Vector source: [fig3_streamk_lut_theory.svg](docs/figures/fig3_streamk_lut_theory.svg))*

### 3. Option 1 Full $O(T)$ Paged KV, 3D-AABB Pruning & Zero-Borrow `Q4_0` LM-Head

![Core Theory III: Option 1 Full O(T) Paged KV, 3D AABB Pruning and Zero-Borrow Q4_0 LM-Head](docs/figures/fig4_paged_kv_spec_q4_theory.png)

> **Figure 4 | Long-context KV memory hierarchy, sparse page pruning, and quantized output/speculative decoding (`csrc/krt_paged_kv_attn.cuh`, `csrc/krt_rt_kv_pruner.cuh`, Theorems 9–10).** **(a)** Option 1 preserves the full $O(T)$ KV history in 16-token physical pages via `block_table` with register-enforced sliding-window bounds (Theorem 9, zero dense attention mask), supporting `BF16`, `FP8 E4M3`/`INT8` (`2.0×` smaller), and `Q4_0` group-32 (`3.6×` smaller) with 16:1 GQA collaborative SMEM page reuse and Split-KV Flash Decode. **(b)** At `ctx >= 32K`, each closed page tracks an FP16 Key centroid and 3D Hadamard-sign AABB; a unified pruner ABI (portable CUDA default + optional OptiX RT-Core BVH hook with automatic fallback) selects pinned Sink + Recent + Top-$K$ active pages without evicting KV from VRAM. **(c)** Theorem 10 proves the zero-borrow offset-nibble identity $\sum q_i x_i = \sum (q_i+8)x_i - 8\sum x_i$ with $u_i \in [1, 15]$, enabling unsigned `dp4a.u32.s32` LM-Head projection (`0.68 GiB` vs `1.25 GiB` INT8 at 202K vocab), paired with zero-VRAM N-gram speculative tree verification (`R2 M = 2..16`). *(Vector source: [fig4_paged_kv_spec_q4_theory.svg](docs/figures/fig4_paged_kv_spec_q4_theory.svg))*

---

## Formal Verification

All 15 invariants in [formal/PclqRtInvariants.lean](formal/PclqRtInvariants.lean) compile with **0 warnings**, **0 `sorry` / `admit` / `native_decide`**, and standard Lean 4 kernel axioms only (`propext`, `Classical.choice`, `Quot.sound`):

| # | Theorem | Proven Guarantee |
| :-: | :--- | :--- |
| 1 | `polar_kronecker_transpose` | Transpose-before-Polar equals Polar-then-transpose over $\mathrm{GF}(2)$ for all $2^a \times 2^b$ tiles |
| 2–3 | `swar_spread_ps4_exact`, `swar_spread_neg4_exact` | Exact 4-bit to 4-byte lane broadcast masks for Polar coset (`ps`) and sign (`neg`) bits |
| 4 | `swar_odd_byte_add2ps_neg_no_carry` | Bitwise `+2·ps` OR and branchless 2's-complement negation produce zero inter-lane carry |
| 5 | `dual_ended_word_slice_disjoint` | Forward (`p_fwd++`) and backward (`--p_bwd`) 32-bit lane streams never collide |
| 6–7 | `streamk_partition_exact_cover`, `streamk_tile_owner_exact` | Contiguous Stream-K work intervals partition `[0, W)` with closed-form tile owner `c < G` |
| 8 | `barrett_fastdiv_exact` | Barrett reciprocal multiplication `(u * magic) / 2^E = u / d` exactness |
| 9 | `paged_kv_swa_window_bounds` | Register-enforced Paged KV sliding-window start/end bounds and monotonic page ordering |
| 10 | `q4_offset_dot_identity` | Zero-borrow `Q4_0` offset-nibble identity `(q + 8) * x - 8 * x = q * x` for `q ∈ [-7, 7]` |
| 11–13 | `halo_working_desk_o1_bound`, `halo_ring_write_slot_exact`, `halo_multiplicity_conservation` | Strict $O(1)$ Working Desk disjointness, circular ring write bounds, and exact `+\log(m_r)` conservation |
| 14 | `spatial_index_double_buffer_race_free` | Race-free async double-buffer active/write slot disjointness (`active ≠ write`) |
| 15 | `swa_ring_no_collision` | Collision-free SWA circular ring (`C >= W + M`) for Hybrid SWA+Global models in Strict $O(1)$ mode |

---

## Quick Start

### 1. Build Native Libraries

By default, builds a portable 5-architecture zero-spill fatbin (`sm_80, sm_86, sm_89, sm_90a, sm_120` + `compute_80` PTX) into `build/krt_cuda.{dll,so}` and `build/pclq_rt_cpu.{dll,so}`. For fast single-GPU local builds, set `CUDA_ARCH=sm_120` (or `sm_89`, `sm_86`, etc.).

```bat
:: Windows (MSVC x64 + CUDA Toolkit; set NOESIS_HALO_DIR to optionally build noesis_halo.dll v2/v3)
scripts\build_windows.bat
```

```bash
# Linux (GCC + CUDA Toolkit; set NOESIS_HALO_DIR to optionally build libnoesis_halo.so v2/v3)
bash scripts/build_linux.sh
```

### 2. Verify (CPU, Lean 4 & GPU Parity)

```bash
# 1. CPU-only unit, bundle detection & invariant suites (0 bytes VRAM)
python tests/test_krt_v2_cpu.py
python tests/test_krt_v3_cpu.py
python -m krt.serve_pclq_openai --selftest

# 2. Lean 4 formal proofs (15 theorems, 0 warnings, standard axioms only)
cd formal && lake env lean PclqRtInvariants.lean

# 3. GPU kernel, Pure C++ Engine v3 & Gate RT-0 parity suites
python tests/test_krt_v2_gpu.py
python tests/test_krt_v3_gpu.py
```

### 3. Launch OpenAI-Compatible Server (`krt-serve`)

Standalone PCLQ models default automatically to Full $O(T)$ Paged KV (`--memory-mode auto` → `full`). `PCLQ × Noesis-Halo` bundles auto-activate Noesis-Halo v2/v3, or pass `--memory-mode noesis_halo_v3` explicitly to run any PCLQ model in Strict Total-$O(1)$ mode:

```bash
# Default: Standalone PCLQ model (Full O(T) Paged KV, zero Noesis-Halo dependency)
krt-serve \
  --model-dir /path/to/pclq-ckpt \
  --base-dir  /path/to/base-model \
  --kv-dtype fp8 \
  --lm-head-dtype q4 \
  --lut-backend auto \
  --speculative ngram \
  --max-seq 32768

# Optional: PCLQ x Noesis-Halo v3 (auto-detected on Halo bundles, or explicit opt-in)
krt-serve \
  --model-dir /path/to/pclq-noesis-halo-ckpt \
  --base-dir  /path/to/base-model \
  --memory-mode noesis_halo_v3 \
  --kv-dtype fp8 \
  --lm-head-dtype q4
```

| Flag | Default | Options / Description |
| :--- | :---: | :--- |
| `--memory-mode` | `auto` | `auto` (`full` for standalone PCLQ; `noesis_halo_v2`/`v3` on Halo bundles), `full`, `noesis_halo`, `noesis_halo_v2`, `noesis_halo_v3` |
| `--kv-dtype` | `fp8` | `bf16`, `fp8`, `int8`, `q4` — Paged KV element format (both Full $O(T)$ and Halo Tier-0 Desk) |
| `--lm-head-dtype` | `q4` | `q4` (zero-borrow group-64 DP4A, `0.68 GiB`) or `int8` (`1.25 GiB`) |
| `--lut-backend` | `auto` | `auto` (20-ms cached micro-autotuner), `smem`, `regl0`, `l1tex`, `dual`, `4w_smem`, `4w_l1tex`, `4w_dual` |
| `--speculative` | `none` | `none` or `ngram` (zero-VRAM Prompt-Lookup / N-gram drafter, `--spec-max-draft 5`, Full $O(T)$ mode) |
| `--sparse-kv-topk` | `0` | `0` = full dense $O(T)$ attention; `> 0` enables Option 1 Key-Centroid + 2-Stage 128D page pruning |
| `--noesis-halo-gist` / `--halo-v3-lattice` / `--tier4-index` | `auto` / `off` | Optional `noesis_halo_gist` SafeTensors path, v3 `EpistemicCrystalLattice` bridge, and GPU Tier-4 `FilteredAnnIndex` sidecar |
| `--max-seq` / `--prefill-chunk` | `32768` / `512` | Maximum sequence context (Full $O(T)$ mode) and chunked prefill block size |

---

## Repository Layout

```text
kumiko-runtime/
├── csrc/
│   ├── krt_arch_hal.cuh            # Cross-GPU HAL, Persisting L2, PTX & 3-tier LUT primitives
│   ├── krt_rt_kv_pruner.cuh        # Option 1 long-context AABB/Centroid (+ optional OptiX) KV pruner
│   ├── krt_rt_plugin_abi.h         # Optional OptiX 8/9 RT-Core dynamic plugin C ABI
│   ├── krt_spatial_index.cuh       # Unified CUDA 2-Stage 128D IVF + 4x3D Filtered ANN / Prefix / VLA
│   ├── krt_moe.cuh                 # Sparse MoE FP32 Router Top-K & Weighted Combine kernels
│   ├── krt_paged_kv_attn.cuh       # Full O(T) & Halo Desk/SWA Ring Paged KV (+log(m_r)) & GQA Flash
│   ├── krt_layer_engine.cuh        # Pure C++/CUDA v2/v3 full-model decode/verify/prefill engine
│   ├── krt_kernels.cu              # Cross-GPU CUDA kernel suite (R1..R4, LM-Head, v1/v2/v3 C API)
│   ├── noesis_halo.def             # Optional Windows DLL export definition for Noesis-Halo v2/v3
│   ├── optix_plugin/               # Optional OptiX 8/9 RT-Core reference plugin source
│   ├── pclq_sm120.cu               # Legacy v1 Blackwell reference source
│   └── pclq_rt_transcode_cpu.cpp   # Multi-threaded C++17/OpenMP PCLQ-RT transcoder
├── krt/
│   ├── krt_device.py               # Native loader, DeviceProfile, Persisting L2 & autotuner cache
│   ├── krt_kv_cache.py             # Option 1 Full O(T) PagedKvCache (bf16/fp8/int8/q4)
│   ├── krt_noesis_halo.py          # Optional Noesis-Halo v2/v3 Strict Total-O(1) bridge & bundle loader
│   ├── krt_spatial_index.py        # Python wrappers for Filtered ANN, Prefix/Interval, Macro-Block & VLA
│   ├── krt_moe.py                  # Sparse MoE router & combine Python wrapper
│   ├── krt_speculative.py          # Zero-VRAM N-gram drafter & exact lossless speculative verifier
│   ├── pclq_tables.py              # Binary PCLQ table loader & canonical LUT builder
│   ├── pclq_math.py                # 2-pass strided Hadamard Q_L & quantization math
│   ├── pclq_rt_format.py           # Zero-loss PCLQ-RT transcoder + Reg-L0 & Multi-Symbol LUTs
│   ├── pclq_muse_io.py             # Sharded safetensors streaming I/O
│   ├── pclq_runtime.py             # KumikoRuntime v3 (Standalone Full O(T) default + optional Halo v2/v3)
│   └── serve_pclq_openai.py        # OpenAI-compatible HTTP server (`krt-serve`)
├── formal/
│   ├── PclqRtInvariants.lean       # 15 axiom-clean Lean 4 formal proofs (v1 + v2 + v3)
│   └── lean-toolchain              # Pinned Lean 4 toolchain
├── rust/
│   ├── Cargo.toml                  # AVX-512 VNNI CPU companion crate
│   └── src/bin/pclq_cpu_gemv.rs    # Cold-L3 parity & throughput benchmark
├── tests/
│   ├── test_krt_v2_cpu.py          # v2 CPU-only unit & invariant verification suite
│   ├── test_krt_v2_gpu.py          # v2 GPU kernel & C++ engine parity suite
│   ├── test_krt_v3_cpu.py          # v3 CPU-only Halo v2/v3 bundle, ABI & invariance suite
│   └── test_krt_v3_gpu.py          # v3 GPU Halo, SWA ring, MoE & Gate RT-0 parity suite
├── docs/
│   ├── architecture_v1.md          # v1 architecture specification
│   ├── architecture_v2.md          # v2 cross-GPU architecture specification
│   ├── architecture_v3.md          # v3 unified architecture (Halo v2/v3, Spatial Index, Looped/MoE)
│   ├── architecture_memory_rt_and_noesis.md # Orthogonal 4-layer memory, RT Core & quantization design
│   ├── assets/logo/                # Official Kumiko vector brand assets (20 SVGs, light/dark/mono)
│   └── figures/                    # Vector SVG + 2x PNG architecture & theory diagrams
├── scripts/
│   ├── build_windows.bat           # MSVC + NVCC multi-arch fatbin build script
│   ├── build_linux.sh              # GCC + NVCC multi-arch fatbin build script
│   ├── bench_krt_v2.py             # End-to-end throughput & parity benchmark
│   ├── profile_krt_v2_kernels.py   # Per-kernel micro-profiler (latency, GB/s, TOPS)
│   └── generate_figures.py         # CPU-only vector SVG + 2x PNG diagram generator
├── .github/
│   ├── ISSUE_TEMPLATE/             # Structured Bug Report & Feature Request issue forms
│   └── workflows/ci.yml            # CPU unit/selftest, Rust companion check & repo hygiene CI
├── CHANGELOG.md                    # Release history (Keep a Changelog)
├── CITATION.cff                    # Machine-readable citation metadata
├── CODE_OF_CONDUCT.md              # Contributor Covenant v2.1
├── CONTRIBUTING.md                 # Issue-only contribution policy (external PRs disabled)
├── LICENSE                         # MIT + NO CLAUDE License (MITNC-1.0)
├── NOTICE                          # Third-party model, SDK & ecosystem notices
├── SECURITY.md                     # Private vulnerability reporting & threat model
└── pyproject.toml                  # Python package metadata (LicenseRef-MITNC-1.0)
```

---

## Brand Assets

Official Kumiko Runtime vector logos are bundled under [`docs/assets/logo/`](docs/assets/logo/) in **Light** (`#0E2230` indigo + `#E8A900` amber), **Dark** (`#F3F3F2` off-white + `#FEF263` gold), and monochrome (**Black** / **White**) variants.

<table>
  <thead>
    <tr>
      <th align="center">Horizontal Lockup</th>
      <th align="center">Stacked Lockup</th>
      <th align="center">Symbol Mark</th>
      <th align="center">App Icons &amp; Favicons</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" valign="middle" width="34%">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo/logo-horizontal/kumiko-horizontal-dark.svg">
          <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo/logo-horizontal/kumiko-horizontal-light.svg">
          <img alt="Kumiko Horizontal Logo" src="docs/assets/logo/logo-horizontal/kumiko-horizontal-light.svg" width="230">
        </picture>
        <br><sub><code>logo-horizontal/</code> (light, dark, black, white)</sub>
      </td>
      <td align="center" valign="middle" width="22%">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo/logo-stacked/kumiko-stacked-dark.svg">
          <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo/logo-stacked/kumiko-stacked-light.svg">
          <img alt="Kumiko Stacked Logo" src="docs/assets/logo/logo-stacked/kumiko-stacked-light.svg" width="84">
        </picture>
        <br><sub><code>logo-stacked/</code> (light, dark, black, white)</sub>
      </td>
      <td align="center" valign="middle" width="22%">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo/symbol/kumiko-symbol-dark.svg">
          <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo/symbol/kumiko-symbol-light.svg">
          <img alt="Kumiko Symbol Mark" src="docs/assets/logo/symbol/kumiko-symbol-light.svg" width="82">
        </picture>
        <br><sub><code>symbol/</code> (standard &amp; small, 4 tones)</sub>
      </td>
      <td align="center" valign="middle" width="22%">
        <img alt="Kumiko Square Icon" src="docs/assets/logo/icon/kumiko-icon-square.svg" width="64">&nbsp;&nbsp;<img alt="Kumiko Rounded Icon" src="docs/assets/logo/icon/kumiko-icon-rounded.svg" width="64">
        <br><sub><code>icon/</code> (square, rounded, 16px &amp; 32px)</sub>
      </td>
    </tr>
  </tbody>
</table>

---

## Paper & Citation

- **PCLQ v1.0 Preprint (EN / JA + Lean 4 proofs & evaluation artifacts):** [Altena-Works/research — `pclq/`](https://github.com/Altena-Works/research/tree/main/pclq)
- **Quantized 30B Reference Checkpoint (4.00 bpw, $L=16$):** [4ltena/Muse-Glimmer-1.5-30B-PCLQ](https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-PCLQ)
- **Citation Metadata:** See [`CITATION.cff`](CITATION.cff) or use GitHub's **Cite this repository** button.

---

## Contributing & Security

- **Pull Requests:** External pull requests are disabled on this repository (`collaborators_only`). Bug reports, hardware parity evidence, and feature proposals are welcome via [GitHub Issues](https://github.com/Altena-Works/kumiko-runtime/issues). See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).
- **Security:** Please report vulnerabilities privately through [GitHub Private Vulnerability Reporting](https://github.com/Altena-Works/kumiko-runtime/security/advisories/new). See [`SECURITY.md`](SECURITY.md).
- **Release History:** See [`CHANGELOG.md`](CHANGELOG.md).

---

## License

**MIT + NO CLAUDE License (`MITNC-1.0`)** — `SPDX-License-Identifier: LicenseRef-MITNC-1.0` (source-available, not OSI Open Source).

- Copyright (c) 2026 Altena Works. Full verbatim terms in [`LICENSE`](LICENSE); third-party model, SDK, and ecosystem notices in [`NOTICE`](NOTICE).
- Commercial use, modification, redistribution, and sublicensing are permitted free of charge for all non-Excluded parties; all rights (including text-and-data-mining rights under EU Directive 2019/790 Art. 4(3) and equivalent laws worldwide) are reserved against Excluded Parties as defined in Section 2 of [`LICENSE`](LICENSE).
- Quantized checkpoints derived from third-party pretrained models preserve all upstream backbone licenses intact.

---

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo/symbol/kumiko-symbol-small-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo/symbol/kumiko-symbol-small-light.svg">
    <img alt="Kumiko Mark" src="docs/assets/logo/symbol/kumiko-symbol-small-light.svg" width="30">
  </picture>
  <br>
  <sub>
    <a href="docs/architecture_v3.md">Architecture v3</a> &nbsp;&middot;&nbsp;
    <a href="docs/architecture_memory_rt_and_noesis.md">Memory / RT / Noesis Design</a> &nbsp;&middot;&nbsp;
    <a href="https://github.com/Altena-Works/research/tree/main/pclq">PCLQ Preprint</a> &nbsp;&middot;&nbsp;
    <a href="formal/PclqRtInvariants.lean">Lean 4 Proofs (15)</a> &nbsp;&middot;&nbsp;
    <a href="CONTRIBUTING.md">Contributing</a> &nbsp;&middot;&nbsp;
    <a href="SECURITY.md">Security</a> &nbsp;&middot;&nbsp;
    <a href="CHANGELOG.md">Changelog</a> &nbsp;&middot;&nbsp;
    <a href="LICENSE">License (MITNC-1.0)</a>
  </sub>
</div>

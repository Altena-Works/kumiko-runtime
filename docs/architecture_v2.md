# Kumiko Runtime (`krt`) v2 — Cross-GPU Hardware-Adaptive Speed-of-Light Architecture

- **Target Codec**: Polar-Coded Lattice Quantization (`N = 16,384`, $G_4 \otimes G_{4096}$, 0-ANS / 0-Mul, `PCLQ-RT v1/v2`, 100% lossless `0.000000 dB`)
- **Cross-GPU Portability**: Single compiled fatbin covering NVIDIA Ampere (`sm_80`, `sm_86`), Ada (`sm_89`), Hopper (`sm_90a`), and Blackwell (`sm_100a`, `sm_120`) plus `compute_80` PTX forward compatibility. Zero hardcoded SM counts, SMEM sizes, or L2 sizes.
- **Long-Context KV Strategy (Option 1)**: Full $O(T)$ Paged KV Cache (`PAGE_SIZE = 16`) in `FP8 E4M3`, `INT8`, `Q4_0` (group-32), or `BF16` with zero dense attention mask, plus capability-gated per-page Key Centroid / 3D AABB Sparse KV Page Pruning (`ctx >= 32K`) and optional OptiX RT-Core BVH hook.

![Kumiko Runtime (krt) v2 Overall Architecture](figures/fig1_overall_architecture.png)

> **Figure 1 | Kumiko Runtime (`krt`) v2 cross-GPU architecture overview.** Dynamic hardware probing (`01`), 4-regime on-the-fly PCLQ compute (`02`), pure C++/CUDA layer engine with Option 1 Full $O(T)$ Paged KV (`03`), and `Q4_0` LM-Head / serving / verification pillars (`04`).

---

## 1. Hardware Abstraction Layer & Cache Architecture (`csrc/krt_arch_hal.cuh`)

At startup, `krt_probe_device_profile(device_id)` dynamically queries `cudaDeviceGetAttribute` / `cudaGetDeviceProperties` (`num_sms`, `smem_per_sm`, `max_smem_optin`, `l2_bytes`, `max_persisting_l2`, `async_engines`, `clusterLaunch`, RT-core availability, VRAM capacity) and derives optimal policies automatically:

- **L1/L2 Cache Pollution Elimination**: All compressed PCLQ tile streams use `cp.async.cg.shared.global.L2::128B` (`L1` bypass) paired with stream-wide `cudaAccessPolicyWindow.missProp = cudaAccessPropertyStreaming` (L2 evict-first for non-pinned addresses), preventing 1-use weights from evicting hot activations, Polar tables, LUTs, or KV cache.
- **Persisting L2 Cache Pinning**: `krt_configure_persisting_l2` pins the active KV window and hot scratch arena into hardware Persisting L2 (`30–96 MiB` depending on GPU).
- **PDL Overlap (`sm_90+`, opt-in via `-DKRT_USE_PDL_LAUNCH_EX`)**: `griddepcontrol.wait` / `griddepcontrol.launch_dependents` hooks are provided for `cudaLaunchKernelEx` programmatic dependent launches on Hopper/Blackwell.
- **3-Tier Adaptive VRAM Policy**:
  - **Tier 0 (`>= 22 GiB`)**: GPU-resident `embed_tokens`, `FP8` Paged KV, `Q4_0` or `INT8` LM-Head.
  - **Tier 1 (`14–21 GiB`, e.g. 16 GB consumer GPUs)**: Pinned host-RAM `embed_tokens` streamed via Async Copy Engine, `FP8`/`Q4` Paged KV, `Q4_0` group-64 LM-Head (`0.68 GiB` for 202K vocab -> `32K–64K` ctx on 16 GB with 0 WDDM spill).
  - **Tier 2 (`< 14 GiB`)**: Pinned host-RAM `embed_tokens`, `Q4_0` Paged KV, `Q4_0` LM-Head.

---

## 2. Four Execution Regimes & LUT Hierarchy (`csrc/krt_kernels.cu`)

| Regime | Batch `M` | Kernel(s) | Key v2 Upgrades |
| :--- | :---: | :--- | :--- |
| **Input Prep** | Any `M` | `k_krt_prep_i8_blk`, `k_krt_prep_multi_i8_blk`, `k_krt_postnorm_res_add`, `k_krt_rmsnorm_bf16` | **SMEM-Adaptive $Q_L$** (`FP32` SMEM -> `FP16` SMEM up to `K=49,152` -> L2-tiled fallback for arbitrary `K`); configurable Centered (`1+w`) & standard RMSNorm |
| **R1: Decode** | `M = 1` | `k_krt_streamk_multi_m1` | **1-Warp/CTA Persistent Stream-K** (0% wave quantization on any SM count, 0 `__syncthreads()`, **single-kernel deterministic barrier reduction** with zero float `atomicAdd` and zero 2nd reduce kernel) + **4 Auto-Tuned LUT Backends** (`SMEM`, `Reg-L0+SMEM`, `L1Tex/__ldg`, `SMEM+TMU Dual-Port`) + **Multi-Symbol 2-Pair 10-bit LUT** (0-bitstream-change, emits 2 pairs/lookup when `l1+l2 <= 10`) |
| **R2: Speculative / Small Batch** | `M = 2..16` | `k_krt_mma_m16` | `cp.async.cg` + `L2::evict_first`, on-the-fly `mma.m16n8k32.s8` verifying 2–16 draft tokens in ~1× weight read (`NgramPromptDrafter` + exact lossless greedy/sampled verifier) |
| **R3: Medium Batch** *(NEW)* | `M = 17..64` | `k_krt_fused_mma_m64` | **Zero Global DRAM Unpack**: decodes PCLQ-RT tiles on-the-fly into SMEM weight panels shared across 2–4 Tensor Core warps simultaneously |
| **R4: Prefill** | `M > 64` | `k_krt_unpack_nk` + `k_krt_igemm_v2_128x128` | **`128×128` 3-Stage `cp.async.cg` Software Pipeline** + **Zero-Bank-Conflict 48B-Stride SMEM** + **L2 Z-Order CTA Swizzling (`GROUP_M=8`)** + exact per-`(nb, kb)` tile scaling |
| **LM-Head & Argmax** | Any `M` | `k_krt_q4_lmhead_softcap`, `k_krt_int8_lmhead_softcap`, `k_krt_argmax_f32` | **Q4_0 Group-64 Zero-Borrow DP4A** (`dot(q+8, x) - 8*sum(x)`, 2× smaller & faster than INT8) + fused `output_multiplier` & `softcap * tanh` + deterministic GPU Argmax |

![Core Theory II: Persistent Stream-K Scheduling and 3-Tier Multi-Symbol LUT](figures/fig3_streamk_lut_theory.png)

> **Figure 2 | Persistent Stream-K scheduling, deterministic single-kernel barrier reduction, 3-tier LUT hierarchy, and 0-bitstream-change Multi-Symbol 2-Pair 10-bit LUT.**

---

## 3. Pure C++/CUDA Layer Engine & Option 1 Full $O(T)$ Paged KV (`csrc/krt_layer_engine.cuh`, `csrc/krt_paged_kv_attn.cuh`)

Eliminates ALL PyTorch eager layer ops and dense `max_seq` attention masks from decode, speculative verification, and chunked prefill:

- **Fused QK-Norm + RoPE + Paged KV Write (`k_krt_qknorm_rope_paged_kv_write`)**: Inline QK-RMSNorm, `qk_scale_factor`, optional NeoX RoPE (0.0 for NoPE layers), quantized write to 16-token pages (`BF16` / `FP8 E4M3` / `INT8` / `Q4_0`), and incremental per-page Key Centroid + 3D Hadamard AABB update when a page closes.
- **GQA-Grouped Split-KV Paged Flash Decode (`k_krt_gqa_paged_flash_decode_split` + `k_krt_gqa_split_combine`)**: Collaboratively loads each 16-token K/V page into SMEM once and reuses it across all GQA Q-heads (e.g., 16:1 reuse), enforcing exact sliding-window/full-attention bounds in registers with zero dense mask.
- **Option 1 Long-Context Sparse KV Page Pruner (`csrc/krt_rt_kv_pruner.cuh`)**: Retains 100% of KV pages ($O(T)$); when `sparse_topk_pages > 0`, prunes non-sink/non-recent pages via Key Centroid + 3D AABB scoring (with optional `#ifdef KRT_ENABLE_OPTIX` RT-Core BVH hook and automatic CUDA fallback on non-RT GPUs).
- **Single-Call C++ Execution (`krt_engine_decode_step`, `krt_engine_forward_batch`)**: Executes all decoder layers + `final_norm` + quantized `lm_head` + GPU `argmax` in one C++ call, 100% CUDA Graph capturable.

![Core Theory III: Option 1 Full O(T) Paged KV, Sparse Pruning and Zero-Borrow Q4_0 LM-Head](figures/fig4_paged_kv_spec_q4_theory.png)

> **Figure 3 | Option 1 Full $O(T)$ Paged KV memory footprints, 16:1 GQA Split-KV Flash Decode, long-context Key-Centroid + 3D AABB sparse pruning (CUDA / OptiX), zero-borrow `Q4_0` LM-Head, and N-gram speculative tree verification.**

---

## 4. Axiom-Clean Lean 4 Formal Verification (`formal/PclqRtInvariants.lean`)

![Core Theory I: PCLQ Rotation, Exact Polar Kronecker Transpose and Carry-Free SWAR](figures/fig2_pclq_polar_swar_theory.png)

> **Figure 4 | PCLQ mathematical core: 2-pass Hadamard $Q_L$ rotation, Exact Polar Kronecker Transpose commutativity (Theorem 1), and 7-op carry-free 4-lane SWAR with dual-ended lane slice disjointness (Theorems 2–5).**

All 10 core v1 + v2 invariants compile with **zero warnings**, **zero `sorry`/`admit`/`native_decide`**, and standard Lean kernel axioms only (`propext`, `Classical.choice`, `Quot.sound`):

1–5. v1 invariants: `polar_kronecker_transpose`, `swar_spread_ps4_exact`, `swar_spread_neg4_exact`, `swar_odd_byte_add2ps_neg_no_carry`, `dual_ended_word_slice_disjoint`.
6. `streamk_partition_exact_cover`: Persistent Stream-K contiguous work-tile partitioning covers `[0, W)` seamlessly with zero gaps, zero overlaps, and $\ge 1$ tile per CTA.
7. `streamk_tile_owner_exact`: Closed-form tile owner `c = ((t + 1) * G - 1) / W` strictly satisfies `c < G` and `wBegin c <= t < wEnd c`.
8. `barrett_fastdiv_exact`: General Barrett reciprocal `(u * magic) / 2^E = u / d` exactness.
9. `paged_kv_swa_window_bounds`: Exact Paged KV sliding-window start/end bounds and page ordering.
10. `q4_offset_dot_identity`: Zero-borrow Q4_0 offset-nibble identity `(q + 8) * x - 8 * x = q * x` with `q + 8 in [1..15]` for all `q in [-7, 7]`.

# Kumiko Runtime (`krt`) v3 — Unified Architecture Specification
## Standalone PCLQ Default · Optional Noesis-Halo v2/v3 Strict $O(1)$ · Dual-Backend RT Core / 2-Stage CUDA Spatial Index · Looped & MoE Topology

- **Version**: `3.0.0` (builds cleanly on `krt` v2 `b24a2bd`, 100% backward-compatible with v1/v2 C API & `PCLQ-RT` checkpoints)
- **Core Design Principle**: **4-Layer Orthogonal Separation & Zero-Touch Standalone PCLQ Default** — pure PCLQ standalone models run out-of-the-box in **Option 1 Full $O(T)$ Paged KV mode** with zero Noesis-Halo dependency or overhead (`memory_mode="auto"` → `"full"`). `PCLQ × Noesis-Halo` (v2 & v3) models auto-activate Strict Total-$O(1)$ memory via bundle metadata/SafeTensors detection, or any standalone PCLQ model can opt in at runtime via `--memory-mode noesis_halo|noesis_halo_v2|noesis_halo_v3`. **`M=1` Decode CUDA Graphs remain 100% unbroken (0 recaptures) across all modes.**

---

## 1. End-to-End 4-Layer Architecture

```mermaid
flowchart TD
    subgraph L4["Layer 4: Memory & Spatial Index Layer (Standalone Default + Optional Halo v2/v3)"]
        M1["Default: Option 1 Full O(T) Paged KV\nStandalone PCLQ (BF16 / FP8 / INT8 / Q4, 0 Halo dep)"]
        M2["Optional: Noesis-Halo v2 / v3 Strict Total-O(1)\nTier-0 GPU Desk [Sink | Recall | Ring] + Exact SWA Ring\n+ Exact +log(m_r) Multiplicity Conservation\n+ Native C++17 R/M/L/XL/D + v3 Antipodal Quadrature + TBCR\n+ Optional v3 EpistemicCrystalLattice + ChronoGrounder (0.0M)"]
        IDX["Unified Spatial Index Engine (Async Side Stream)\nCUDA 2-Stage 128D IVF + 4x3D Filtered ANN\n+ Optional OptiX 8/9 RT-Core Plugin (krt_rt_index.dll)\nDouble-Buffered Device Table (Zero-Sync Swap)"]
        M1 <--> IDX
        M2 <--> |"Tier-4 External Memory Sidecar"| IDX
    end

    subgraph L3["Layer 3: Model Topology Control (krt_layer_engine.cuh)"]
        T1["Dense Decoder (8 Projs/Layer)"]
        T2["Looped Transformer\n(Shared PCLQ Weights + Persisting L2 + Per-Loop KV/Norm)"]
        T3["Sparse MoE\n(FP16/BF16 Router Top-K + 16-Proj Fused Stream-K + Combine)"]
        TAP["Zero-Copy Semantic Taps\n70%-Depth d_tap_hidden + Last Global d_tap_query_q"]
    end

    subgraph L2["Layer 2: Quantization-Agnostic Runtime Core (krt_kernels.cu)"]
        E1["HAL & Cache Control (sm_80..sm_120)\nL1 Bypass + L2::evict_first + Persisting L2"]
        E2["R1 Stream-K (1W/4W, up to 16 Projs) / R2 M16 / R3 Fused M64 / R4 IGEMM-128"]
        E3["CUDA-Graph Decode Engine + Tensor Core BF16 Flash Prefill + Q4_0 LM-Head"]
    end

    subgraph L1["Layer 1: Weight Codec & Post-Polish"]
        C1["PCLQ N=16,384 (G4 x G4096, 0-ANS, 7-op SWAR, 0.000000 dB)"]
        C2["Extensible Codec Slot (Q4_0 / NVFP4 / EXL3 / GGUF-IQ)"]
    end

    L4 <--> L3
    L3 --> L2
    L2 --> L1
```

---

## 2. Optional Noesis-Halo v2 & v3 Integration (`PCLQ` Standalone Default + `PCLQ × Noesis-Halo` Models)

### 2.0 Mode Resolution Matrix (`--memory-mode`)

| Model Bundle Type | `--memory-mode auto` (Default) | `--memory-mode full` | `--memory-mode noesis_halo[_v2\|_v3]` |
| :--- | :--- | :--- | :--- |
| **Pure Standalone PCLQ** *(e.g. `Muse-Glimmer-30B-PCLQ`)* | **`full` (Option 1 Full $O(T)$)** — 0 Halo DLL, 0 tap/mask overhead | `full` | Opt-in Strict Total-$O(1)$ on the fly (mechanical + salience gist fallback) |
| **`PCLQ × Noesis-Halo v2/v3` Bundle** *(has `noesis_halo_adapter_config.json`, `config.json["noesis_halo"]`, or `noesis_halo_gist.safetensors`)* | **Auto-activates `noesis_halo_v2` or `noesis_halo_v3`** + O(1) seek-loads `noesis_halo_gist.*` | Forces pure standalone PCLQ `full` | Forces requested v2 or v3 mode |

Use `attach_noesis_halo_to_pclq_bundle(pclq_dir, halo_version="v3", gist_safetensors=...)` in [`krt/krt_noesis_halo.py`](../krt/krt_noesis_halo.py) to package a `PCLQ × Noesis-Halo` bundle without touching a single byte of any `.pt`/`.pclq_rt` weight file.

### 2.1 Fixed $O(1)$ Tier-0 GPU Working Desk + Exact SWA Circular Ring (Hybrid Models)

In Halo mode, global attention layers (`kv_mode = 1`) allocate a **strictly constant-size** `PagedKvCache` of `desk_cap` logical slots (aligned to `KRT_PAGE_SIZE = 16`):

```text
Global Layer Logical Slot Index [0 .. desk_cap):
┌─────────────────────────┬──────────────────────────────────┬───────────────────────────────────────┐
│  Sink (+ Sys Prefix)    │   Tier-0 Recall Bank (O(1))      │   Circular Window Ring (O(1))         │
│  [0 .. recall_base)     │   [recall_base .. window_base)   │   [window_base .. window_base + W)    │
│  log_m = 0.0            │   log_m = ln(m_r) or -1e30       │   log_m = 0.0 (valid) or -1e30        │
└─────────────────────────┴──────────────────────────────────┴───────────────────────────────────────┘
  e.g. 16 slots (4 sink)     e.g. 512 slots (32 pages)          e.g. 1024 slots (64 pages)
  Total desk_cap = 1552 slots = 97 pages -> CONSTANT VRAM from 4K to 500M+ tokens!

Hybrid SWA Layer Logical Slot Index [0 .. swa_ring_cap) (kv_mode = 2, swa_ring_cap >= W_swa + max_chunk):
  slot(t) = t % swa_ring_cap  ->  0.00e+00 bit-exact equivalence to infinite O(T) SWA (Theorem 15)!
```

### 2.4 ABI-Safe Dynamic Plugin Boundary (`v2_legacy` / `v2_500m` / `v3`) & v3 Pillars

- **ABI-Safe Dynamic Loader**: `krt/krt_noesis_halo.py` dynamically loads `noesis_halo.{dll,so}` or `noesis_halo_core.{dll,so}` and probes exported symbols (`llama_noesis_halo_antipodal_quadrature_f32` → `v3`, `llama_noesis_halo_gather_blocks_kv_epoch` → `v2_500m`, else `v2_legacy`) to select exact matching ctypes config/metrics structs with zero ABI mismatch risk.
- **Noesis-Halo v3 Pillar 1**: Enables 2nd-Order Antipodal Moment-Matched Quadrature (`enable_quadrature_coarsening=True`, `quadrature_pairs=4`), Tier-XL 64× macro pyramid, FP64 Cody-Waite RoPE, Epoch Rebase, and ACT-R Priority Decay (`P0..P3`).
- **Noesis-Halo v3 Pillar 2/3 (`NoesisHaloV3LatticeBridge`)**: Optionally connects `krt`'s zero-copy 70%-depth hidden tap (`d_tap_hidden`) + `llama_noesis_halo_project_gist` (`noesis_halo_gist.*`, **0.0M external model**) to `EpistemicCrystalLattice` + `ChronoGrounder` when `o1_engram_retrofit` is available, plus optional GPU Tier-4 `FilteredAnnIndex` sidecar.

### 2.2 Exact `+\log(m_r)` Multiplicity Conservation & Zero-Branch Slot Masking

`KrtLayerKvDesc` gains one optional device pointer:
- `const float* slot_log_mult` (`[desk_cap]`, shared across global layers, `nullptr` in Option 1 Full $O(T)$ mode).

Inside `k_krt_gqa_paged_flash_decode_split`, `k_krt_gqa_paged_prefill_or_tree`, and `k_krt_gqa_paged_flash_prefill_tc`:
- When `kv.slot_log_mult == nullptr`: **zero loads, zero overhead** (100% identical to v2).
- When `kv.slot_log_mult != nullptr`: each logical KV token `tok` adds `kv.slot_log_mult[tok]` to the pre-softmax attention logit `dot`:
  - `0.0f` for 1× raw Sink / Window / Tier-D verbatim tokens.
  - `ln(4)` / `ln(16)` for Tier-M / Tier-L phase-aligned coarsened tokens (proven exact by Lean 4 Theorem 13: repeating a KV vector $m$ times equals storing 1 representative with `+\log(m)` bias).
  - `-1e30f` for unused Recall slots or not-yet-filled Window slots (clean NaN-free masking).

### 2.3 Zero-Copy Engine Taps & GPU ↔ Host Eviction/Recall Kernels

1. **Zero-Copy Semantic Hidden Tap (`d_tap_hidden`)**: Configured via `krt_engine_set_v3_taps(tap_layer_idx, last_global_layer_idx)` (active ONLY in Halo mode; disabled in standalone PCLQ). Captured asynchronously during `krt_engine_decode_step_v3` / `krt_engine_forward_batch_v3` with `< 1 μs` D2D copy, 100% CUDA Graph compatible.
2. **Last Global Layer Query Tap (`d_tap_query_q`)**: Captures the GQA-mean query `[n_kv_heads, head_dim]` at the last global attention layer for Tier-3 TBCR query routing.
3. **Explicit Ring Write Slot (`kv_write_slot_gpu`) & Batch Prefill v3 (`krt_engine_forward_batch_v3`)**: In `krt_engine_decode_step_v3`, RoPE uses the true monotonic token position `pos_gpu[0]` while global KV writes to `kv_write_slot_gpu[0]` and SWA layers wrap modulo `swa_ring_cap`. **Result: 100% CUDA Graph stability even across infinite ring wrap-around!**
4. **Fast Paged-KV Extract & Inject Kernels**:
   - `k_krt_paged_kv_extract_f32`: Dequantizes evicted ring slots from any KV dtype (`BF16/FP8/INT8/Q4`) into `[n_kv_heads, n_ev, head_dim]` FP32 for `llama_noesis_halo_ingest_evicted_ex`.
   - `k_krt_paged_kv_inject_f32`: Quantizes RoPE-rephased FP32 K/V from `llama_noesis_halo_gather_blocks_kv_epoch` into the Tier-0 Recall Bank `[recall_base .. recall_base + recall_len)` in any KV dtype (`BF16/FP8/INT8/Q4`) and writes `slot_log_mult` in parallel.

---

## 3. Unified Spatial Index Engine (`KrtIndexEngine`) — RT Core & 2-Stage CUDA IVF

RT Core (Ada 3rd-gen / Blackwell 4th-gen) ONLY outperforms CUDA/Tensor Cores when all **5 Hardware Necessary Conditions** hold:
1. **High Read/Write Ratio** (static or macro-block updates; never per-token BVH rebuild).
2. **Outside `M=1` Decode CUDA Graph** (runs on an **Async Side Stream**, writing to a **Double-Buffered Device Table** swapped atomically without synchronizing the decode stream).
3. **Batched Multi-Ray Launch** (amortizing `optixLaunch` overhead over hundreds/thousands of rays).
4. **No Single-3D Information Collapse**: Either native low-dim/interval domains (0% loss) OR **Multi-Subspace `4×3D = 12D` + Metadata Range Filter** coarse pruning followed by **Exact Full-Dim CUDA Rerank** (`Recall@64 >= 99.5%`).
5. **No Bandwidth Contention with Weight Decode** (dispatched at Turn boundaries, Prefill prep, or async macro-block cadence every 16–32 tokens).

### 3.1 Four Validated Workloads Behind One C ABI (`csrc/krt_spatial_index.cuh` + `csrc/krt_rt_plugin_abi.h`)

| Workload | Primary Consumer | Coarse Stage | Exact Stage | Accuracy Guarantee |
| :--- | :--- | :--- | :--- | :--- |
| **A. Filtered External Memory / Engram ANN** | Noesis-Halo **Tier-4** sidecar ($10^5$–$10^7$ entries) | 2-Stage Cluster IVF + Metadata Range (`[t_min, t_max]`, `topic_mask`, `active_only`) + `4×3D` AABB / optional OptiX BVH | Full-dim CUDA dot/cosine rerank | **`Recall@64 >= 99.5%`** |
| **B. Multi-Tenant Prefix / Interval KV Index** | Serving prefix sharing & range lookup | Exact 64-bit hash/interval match (CUDA or OptiX `RTIndeX`) | Exact | **100% Exact (0% error)** |
| **C. Ultra-Long Context Macro-Block KV Pruner** | Option 1 Full $O(T)$ at `ctx >= 128K–1M+` | **2-Stage Full-128D Hierarchical Macro-Block Pruner** (parent clusters of 16 pages → top macro-blocks → warp-parallel Top-K) + Async Double Buffer | Full-128D page centroid score | High recall + **orders of magnitude faster** than v2 thread-0 serial loop |
| **D. Native 3D / VLA Spatial Token Selection** | 3D point-cloud / robotics models | Native 3D `(x, y, z)` radius / AABB intersection (CUDA or OptiX LSS/AABB) | Exact geometry | **100% Exact (0% projection loss)** |

### 3.2 Plugin Architecture & Kill-First Gates (`Gate RT-0/1/2`)

- **Default Portable Backend**: `krt_cuda.{dll,so}` always ships the high-performance **CUDA 2-Stage 128D IVF + 4×3D Filtered Index** (works identically on RTX, A100, H100, B200 with zero OptiX SDK dependency).
- **Optional OptiX 8/9 Plugin (`krt_rt_index.{dll,so}`)**: Clean C ABI in `csrc/krt_rt_plugin_abi.h` and reference plugin source in `csrc/optix_plugin/krt_optix_index.cu`. Loaded dynamically ONLY when `KrtDeviceProfile.has_rt_cores == 1` and `krt_rt_index` is installed.
- **Kill-First Admission Gate (`Gate RT-0`)**: Any OptiX backend path is promoted only if it achieves **`>= 2.0×` speedup** over the CUDA 2-Stage IVF baseline at **`Recall@64 >= 99.0%`**; otherwise that regime remains permanently routed to the CUDA backend.

---

## 4. Model Topology Extensions (Looped Transformer & MoE)

1. **Looped Transformer**:
   - `KrtLayerDesc` adds `loop_group_id` and `kv_mode`. Multiple logical layers share identical `KrtProjDesc` compressed weight pointers while maintaining independent per-iteration `KrtLayerKvDesc` and Norm weights, with Persisting L2 pinning for shared weight blocks.
2. **Sparse MoE (`csrc/krt_moe.cuh`)**:
   - `KRT_MAX_MULTI_PROJ` expanded from `4` to `16` so up to 16 active expert projections can execute inside a single zero-wave-quantization Persistent Stream-K `M=1` kernel.
   - Dedicated `k_krt_moe_router_topk_bf16` (FP16/BF16 router logits → normalized Top-K weights & expert IDs) and `k_krt_moe_weighted_combine_bf16` kernels.

---

## 5. Axiom-Clean Formal Verification (`formal/PclqRtInvariants.lean`, Theorems 1–15)

v3 extends the 10 v1/v2 Lean 4 proofs with 5 new theorems (0 warnings, 0 `sorry`/`admit`/`native_decide`, standard axioms only):
- **Theorem 11 (`halo_working_desk_o1_bound`)**: Disjointness and constant upper bound of `[Sink | Recall | Window]` slots for all context lengths $T \in \mathbb{N}$.
- **Theorem 12 (`halo_ring_write_slot_exact`)**: Circular ring write index stays strictly inside `[window_base, window_base + window_size)` for all $t \ge \text{sink}$.
- **Theorem 13 (`halo_multiplicity_conservation`)**: Repeating a key/value $m > 0$ times in unnormalized attention equals storing 1 representative weighted by $m$ (exact `+\log(m)` logit shift invariance).
- **Theorem 14 (`spatial_index_double_buffer_race_free`)**: Double-buffered async candidate table (`active = idx % 2`, `write = (idx + 1) % 2`) guarantees strictly disjoint reader/writer slots (`active != write`) on every swap.
- **Theorem 15 (`swa_ring_no_collision`)**: For Hybrid models with SWA circular ring capacity $C \ge W + M$, any two distinct live tokens $t_1 < t_2$ with $t_2 - t_1 < C$ satisfy $t_1 \bmod C \ne t_2 \bmod C$ (bit-exact equivalence to infinite $O(T)$ SWA KV).

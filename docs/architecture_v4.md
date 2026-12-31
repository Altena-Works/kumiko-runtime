# Kumiko Runtime (`krt`) v4 — High-Throughput Inference Architecture Specification
## Zero-Loss `MODE_D_NP4P1` · Precomputed 16 KB `ps_fast_tbl` · 4-Stage XOR-Swizzled `ldmatrix` IGEMM · CUDA-Graph `M=2..8` Speculative Verify · Bundled Lookup Tables

- **Version**: `4.0.0` (100% backward-compatible with v1/v2/v3 C API, `PCLQ-RT` archives, Option 1 Full $O(T)$ Paged KV, and optional Noesis-Halo v2/v3 Strict Total-$O(1)$ memory)
- **Core Design Principle**: Eliminate compute-bound Huffman bitstream serial chains, LUT warp divergence, dual Polar decodes, L1 I-Cache thrashing, and small-batch tail bottlenecks with **zero quality loss (`0.000000` archive parity)** while keeping `PCLQ` checkpoints completely self-contained via bundled lookup tables (`tables/pclq_n16k_*.bin` + `model_dir` fallback).

---

## 1. Why v4: Eliminating the Compute/Latency Bottleneck

Profiling `krt v3` (`MODE_A_G2`, 10-bit Fast LUT) on `Muse-Glimmer-1.5-30B-PCLQ-4p0b-L16` (52 layers, RTX 5070 Ti `sm_120`, 896 GB/s GDDR7) revealed that inference was **compute- and divergence-bound**, not bandwidth-bound (`SM = 100%`, `DRAM = 11–12%`, `~75 GB/s` effective):

1. **Decode (`R1`)**: A `1.76%` 10-bit LUT miss rate across 32 lanes × 2 streams triggered slow-path warp divergence on `67.9%` of iterations, compounded by a `303 KiB` SASS footprint (`2.4×` L1 I-Cache), register spills, and serial `expand_info_word` loops.
2. **Prefill (`R3` / `R4`)**: `k_krt_unpack_nk` was clamped to `Carveout = 25%` (`1–2 CTAs/SM`, `465 ms/chunk`), Persisting L2 evicted weight/INT8 streams via `cudaAccessPropertyStreaming`, and tail batches `M ∈ [17..64]` hit single-warp `R3 (k_krt_fused_mma_m64)`.
3. **Long-Context KV Decode**: `kv_n_splits = 8` utilized only `16 / 70 SMs` on `n_kv_heads = 2` models.

---

## 2. Zero-Loss `MODE_D_NP4P1` (`rt_mode = 4`) & Precomputed `ps_fast_tbl`

At load time, `repack_pclq_rt_g2_to_np4p1` (`csrc/pclq_rt_transcode_cpu.cpp`, OpenMP multi-threaded) performs a **zero-loss (`max_diff = 0.000000`)** in-memory repack of `MODE_A_G2 (b_raw == 0)` tiles:

### 2.1 Exact Sign-Plane Absorption (Lean 4 Theorem 16)
In PCLQ ($N = 16{,}384$), each weight integer is $w = (-1)^{ng}(8q + 2\cdot ps + 1)$ with raw Polar plane $ps_{\text{pol}} = ps \oplus ng$. Absorbing the sign plane $ng$ once on CPU into
$$k' = \begin{cases} 2q + 8 & (ng = 0), \\ -2q + 7 & (ng = 1), \end{cases}$$
yields the exact single-plane identity:
$$w = 4k' + 2\cdot ps_{\text{pol}} - 31 = (4c_4 + 2\cdot ps_{\text{pol}} - 31) + 4\,dk_{\text{esc}},$$
where $c_4 \in \{0,\dots,14\}$ encodes the high-probability base nibble, $c_4 = 15$ marks a sparse escape with residual $dk_{\text{esc}} = k' - 15$, and **only the single Polar plane $ps_{\text{pol}}$ (`k0 = 2,064` bits) is decoded on GPU** (eliminating the `neg` Polar plane, `neg_w[16]` registers, and 6× SWAR multiplies).

### 2.2 Tile Layout & Coalesced Streams
```text
MODE_D_NP4P1 Tile (16B-aligned):
┌─────────────────┬──────────────────────┬──────────────────────────┬───────────────────────────────┐
│ Header (16 B)   │ Polar ps_pol (272 B) │ 4-bit Nibbles (8,192 B)  │ Warp-Strided Escapes (4B*32)  │
│ scale, flags,   │ 68 uint32 (k0<=2176) │ uint4[16][32] coalesced  │ g_esc_t[w * 32 + lane]        │
│ esc_stride      │                      │ 128B/warp transactions   │ 100% 128B coalesced, 0 prefix │
└─────────────────┴──────────────────────┴──────────────────────────┴───────────────────────────────┘
```

### 2.3 Precomputed 16 KB `ps_fast_tbl` (`decode_polar_ps_only_warp_ldg<true>`)
`build_fast_ps_polar_table` precomputes a 16 KB per-geometry table (`uint32[512, 8]`) containing `{mask, mv0..mv4, Polar_16384(dither & ~mask), popc}`:
- **74.4% zero-mask words** skip memory loads and PDEP completely (`ps_w[i] = 0`).
- Remaining partial words execute a branchless **15-op shift-only 5-stage PDEP** followed by a single `polar_warp_16384` and constant XOR with `Polar_16384(dither & ~mask)`.

### 2.4 Compact Zero-Spill Decode & Unpack Kernels
- **`k_krt_streamk_np4p1_m1`**: `< 14 KiB` SASS (`#pragma unroll 1` preventing L1I thrashing), SMEM-staged `x_tile`, warp-shuffle `-31 * sum(x)` bias term, and dynamic `sk_stride` enabling full `24–32 warps/SM` even on narrow `o_proj`/`down_proj`/`qkv_proj` shapes.
- **`k_krt_unpack_np4p1_nk`**: Uses the carry-free signed-bias `-31` trick (`(lo + 0x61616161u) ^ 0x80808080u`, proven carry-free in Lean 4 Theorem 17) with `Carveout = 100` for maximum SMEM occupancy.
- **`MODE_C_BP3E4` (`rt_mode = 3`) & Legacy `MODE_A_G2` (`rt_mode = 0`)**: Available via `--weight-mode bp3e4` or `--weight-mode g2` (`KRT_WEIGHT_MODE`), with `MODE_A_G2` upgraded to a 13-bit u16 SMEM LUT, `USE_FW2` template separation, register-packed `lut_slots_pk` (0 spills), and branchless 5-stage PDEP `expand_info_word`.

---

## 3. Prefill & Long-Context Upgrades

1. **Upgraded 4-Stage XOR-Swizzled `ldmatrix` TC IGEMM (`k_krt_igemm_v2_128x128`)**: 4-stage `cp.async.cg` software pipeline, 1-bit XOR SMEM swizzle, `ldmatrix.x4/x2`, 1 sync per K-step, and L2 Z-order CTA swizzling (`GROUP_M = 8`).
2. **Unpack `Carveout = 100` + `R3 (M64)` Bypass + `prefill_chunk = 1024`**: Eliminates the `M ∈ [17..64]` single-warp tail cliff and halves unpack launches per 1K prompt.
3. **Persisting L2 Policy Fix**: Caps persisting set-aside at `50%` of `max_persisting_l2` with `missProp = cudaAccessPropertyNormal` (never evicting active weight/INT8 streams).
4. **32-Split Long-Context Decode (`kv_n_splits = 32`)**: Scales `n_kv_heads = 2` KV attention from `16` to `64` CTAs across 70+ SM GPUs, cutting 12K-context attention overhead by ~3.8×.

---

## 4. CUDA-Graph `M = 2..8` Speculative Verification & $O(1)$ Incremental N-gram Drafter

- **`NgramPromptDrafter` (`krt/krt_speculative.py`)**: Upgraded from $O(N)$ suffix scanning to an **$O(1)$ incremental suffix hash table** (`min_n=2..max_n=6`, `max_search_window=65536`, `< 0.02 ms/step`, automatic prefix-change invalidation).
- **Fused Speculative Verify Engine (`krt_engine_spec_step`, `k_krt_streamk_np4p1_mbatch`, `k_krt_gqa_tree_split_combine`)**:
  - Reads and decodes `MODE_D_NP4P1` weights **once** across `M = 2..8` tokens (`MB ∈ {4, 8}`), executes Split-KV tree-masked attention across all `M` queries, and computes GPU argmax IDs directly (`32 B` H2D vs `4.8 MB` full logits transfer).
  - Captured per `M` inside CUDA Graphs (`verify_spec_chain_graph`) with zero recaptures and exact token-for-token equivalence to sequential `M = 1` decoding (enabled automatically via `--speculative auto` in `NP4P1` Full $O(T)$ mode; `--speculative none` disables it).

---

## 5. Self-Contained Bundled Lookup Tables & Formal Proofs

- **Bundled Tables (`tables/pclq_n16k_*.bin`)**: All five canonical `DP160001` tables (`1.50`, `2.00`, `3.00`, `4.00`, `8.00` bpw; `2.35 MiB` total) ship directly inside the repository (`.gitignore` exception `!tables/pclq_n16k_*.bin`), and `resolve_table_path()` falls back to `model_dir` / `model_dir/tables` so standalone Hugging Face checkpoints work with zero external downloads.
- **18 Axiom-Clean Lean 4.36.0 Theorems (`formal/PclqRtInvariants.lean`)**:
  - **Theorem 16 (`np4p1_neg_absorption_exact`)**: Proves exact sign-plane absorption and base/escape splitting for all $q \in \mathbb{Z}$, $ps, ng \in \mathbb{B}$.
  - **Theorem 17 (`np4p1_swar_bias31_no_carry`)**: Exhaustively proves zero inter-byte carry (`u + 97 < 256`) and exact signed int8 equivalence `((u + 97) ^ 128) = u - 31`.
  - **Theorem 18 (`spec_chain_greedy_bounds`)**: Proves strict forward progress and bounded KV writes ($1 \le n_{\text{acc}} + 1 \le K + 1$) on every speculative step.

---

## 6. Verified 30B End-to-End Benchmarks (RTX 5070 Ti `sm_120`)

Measured on `Muse-Glimmer-1.5-30B-PCLQ-4p0b-L16` (52 layers, `4.00 bpw`, `FP8` Paged KV `max_seq = 24,576`, `Q4_0` LM-Head, bundled `tables/pclq_n16k_4p00b.bin`, `MODE_D_NP4P1`, `cps = 32`, `prefill_chunk = 1024`, `14.19 GB` alloc / `14.41 GB` reserved, cold load `29.2 s`):

| Metric | `krt` v3 (`MODE_A_G2`) | **`krt` v4 (`MODE_D_NP4P1`)** | Improvement |
| :--- | :---: | :---: | :---: |
| Pure `M=1` Decode `@ctx=128` (CUDA Graph) | `5.06 tok/s` (`197.5 ms`) | **`16.11 tok/s` (`62.08 ms`)** | **`3.18×`** |
| Pure `M=1` Decode `@ctx=12,288` (CUDA Graph) | `4.74 tok/s` (`211.1 ms`) | **`15.17 tok/s` (`65.90 ms`)** | **`3.20×`** |
| 12K KV Attention Delta | `+13.6 ms/tok` | **`+3.82 ms/tok`** | **`3.56×` lower** |
| Speculative Decode (Code Refactor, 192 tok, 100% exact) | `5.06 tok/s` | **`61.40 tok/s`** (`165` acc / `24` steps) | **`12.1×`** (`3.83×` vs v4 `M=1`) |
| Prefill `M=20` (tail) | `~2,700 ms` (`~7.4 tok/s`) | **`178.44 ms` (`112.08 tok/s`)** | **`~15.1×`** |
| Prefill `M=512` / `1,024` / `2,048` / `12,288` | `~660–785 tok/s` | **`1,646` / `1,898` / `1,739` / `1,321 tok/s`** | **`2.0–2.9×`** |

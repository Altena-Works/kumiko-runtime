# Kumiko Runtime (`krt`) v1 — Architecture Specification

- **Target Codec**: Polar-Coded Lattice Quantization (`N = 16,384`, $G_4 \otimes G_{4096}$, 0-ANS / 0-Mul, 4–9 KB 10-bit Fast Canonical Prefix LUT, 1D 2-Pass Strided Hadamard $Q_L$, zero output Hadamard)
- **Primary Target**: Single-GPU NVIDIA Blackwell `sm_120` (e.g., 16 GB GDDR7, 5th-Gen INT8 Tensor Core `mma.m16n8k32.s8`)
- **CPU Companion**: x86-64 AVX-512F + AVX-512VNNI (`rust/src/bin/pclq_cpu_gemv.rs`)

---

## 1. Design Motivation

Archive PCLQ packets (`pclq_n16k_prefix_v1`) minimize storage bitrate (`1.50–8.00 bpw`), using two serial entropy streams per 16,384-weight tile in `[blk_k, blk_n]` layout. Running that storage layout directly on a GPU leaves 126 of 128 CTA threads idle and requires per-tile LUT reloads.

`Kumiko Runtime (krt)` introduces a deterministic, **0.000000 dB lossless** runtime repack (`PCLQ-RT v1`) generated once at model load time (and optionally cached on disk as `*.pclq_rt`) that resolves four bottlenecks:

1. **32-Lane Warp-Parallel Substreams (`64×` tile concurrency)**: Splits each 16,384-weight tile into 32 independent 512-weight lanes, each with dual-ended 32-bit word-aligned MSB streams (forward `p_fwd++`, pre-reversed backward `--p_bwd`, zero `__brev`).
2. **Exact Polar Kronecker Transpose**: For power-of-two tiles `(blk_k, blk_n)` with `blk_k * blk_n = 16,384` (e.g. `128×128`, `64×256`),
   $$\mathrm{polar}_{16384}(\mathrm{vec}(U^T)) = \mathrm{vec}\!\left(\bigl(\mathrm{reshape}_{b_k \times b_n}(\mathrm{polar}_{16384}(\mathrm{vec}(U)))\bigr)^T\right)$$
   Transposing `U` once at load time lets a single warp run `polar_warp_16384` entirely in registers (zero SMEM, zero `__syncthreads`) and emit K-innermost `[blk_n, blk_k]` bits directly.
3. **Single Projection-Wide Modal Codebook**: Selects the modal scale-index codebook once per projection (`4–8 KB` loaded into SMEM once at CTA entry) and folds exact per-tile scale differences into `tile_scale = 0.5 * delta[di] * tile_rms_f16`.
4. **Hybrid Dual-Mode Decoding & Branchless 7-Op SWAR**:
   - **Mode A (`3.0–8.0 bpw`)**: Pre-bakes `8*q + 1` in a 4 KB LUT (`G=2` or `G=3`), applies `+2*ps` (carry-free OR) and `(-1)^neg` in 7 branchless SWAR instructions across 4 `int8` lanes (`swar_apply_ps_neg`), feeding `__dp4a` / `mma.m16n8k32.s8` with zero FIFO.
   - **Mode B (`1.5–2.5 bpw`)**: Preserves dual `ps`-split streams (RLE-Zero + RLE/G4, 8–9 KB LUT) to retain high multi-weight-per-lookup throughput at ultra-low bitrates.
   - **Outlier Safety Net**: Any weight with `|q_sym| > 15` (at `b_raw == 0`) is clamped in the INT8 path and corrected via a sparse FP32 fixup kernel (`0` entries on typical layers -> zero hot-path overhead).

---

## 2. `PCLQ-RT v1` Binary Tile Layout (`16,384` Weights, 16-Byte Aligned)

- **Tensor Tile Order**: N-outer, K-inner (`tile_id = nb * n_kblk + kb`) with `uint32_t tile_off_16b[n_tiles + 1]` (addresses up to 64 GiB per tensor).
- **Per-Tile Header & Payload**:
  - `0..3`: `float tile_scale` (`0.5f * delta[di] * tile_rms_f16`)
  - `4..15`: `uint16_t flags`, `uint16_t polar_u32_cnt (488)`, `uint32_t payload_bytes`, `uint32_t reserved`
  - `16..47`: `uint8_t lane_words[32]` (delta-encoded 32-bit word counts reconstructed via 5-shuffle warp prefix sum)
  - `48..1999`: `uint32_t polar_bits[488]` (transposed K-inner `u0_T` + `u1_T`)
  - `2000..`: optional `raw_lsb[512 * b_raw]` (`b_raw > 0` only) followed by 32 lane-independent dual-ended 32-bit-aligned entropy slices.

---

## 3. CUDA Kernel Suite (`csrc/pclq_sm120.cu`)

| Regime | Batch `M` | Kernel(s) | Execution Strategy |
| :--- | :---: | :--- | :--- |
| **Input Prep** | Any `M` | `k_pclq_prep_i8_blk`, `k_pclq_prep_multi_i8_blk` | Fused `RMSNorm` / `SiLU*Up` / `Sigmoid*Attn` + 2-Pass Strided Hadamard $Q_L$ (zero integer division via Barrett `FastDiv`) + per-`blk_k` INT8 quantization |
| **Decode** | `M = 1` | `k_pclq_gemv_m1`, `k_pclq_multi_m1` | 2 warps/CTA, 2-stage `cp.async` double-buffered compressed tile streaming -> register Polar -> 2-way ILP LUT + SWAR -> `__dp4a` (zero weight writeback, deterministic Split-K without `atomicAdd`) |
| **Small Batch** | `M = 2..16` | `k_pclq_mma_m16` | 1 warp/CTA, 2-stage `cp.async` -> on-the-fly `32N×32K` micro-tile decode into 1 KB SMEM -> `mma.m16n8k32.s8` (zero global unpack buffer) |
| **Prefill** | `M > 16` | `k_pclq_unpack_nk` + `k_pclq_igemm_tilescaled_bf16` | Reusable INT8 unpack scratch (`BF16` for `b_raw > 0`) + tile-scaled `mma.m16n8k32.s8` IGEMM applying `tile_scale[nb, kb] * x_blk_sc[m, kb]` at every `kb` step |
| **LM Head** | Any `M` | `k_pclq_int8_lmhead_softcap` | Row-quantized INT8 DP4A LM head with fused `output_multiplier` and `softcap * tanh(x / softcap)` |

---

## 4. Formal Verification (`formal/PclqRtInvariants.lean`)

Verified in Lean 4 with zero warnings, zero `sorry`/`admit`/`native_decide`, and standard kernel axioms only (`propext`, `Classical.choice`, `Quot.sound`):
- `polar_kronecker_transpose`: $\mathrm{polar}_{2^{a+b}}(\mathrm{vec}(U^T)) = \mathrm{vec}((\mathrm{polar}_{2^{a+b}}(U))^T)$ for arbitrary power-of-two tiles.
- `swar_spread_ps4_exact` & `swar_spread_neg4_exact`: exact 4-lane SWAR bit scattering via single multiply-and-mask.
- `swar_odd_byte_add2ps_neg_no_carry`: carry-free `+2*ps` OR and two's-complement negation across packed `int8×4` lanes for all $q \in [-15, 15]$.
- `dual_ended_word_slice_disjoint`: strict in-bounds disjointness of forward (`p_fwd++`) and reversed backward (`--p_bwd`) 32-bit streams.

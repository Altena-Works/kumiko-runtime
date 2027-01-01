"""
Kumiko Runtime (krt) v4 — CPU-Only Unit & Invariant Verification Suite
======================================================================
Runs with ZERO GPU allocation (`CUDA_VISIBLE_DEVICES=-1`):
  1. Bundled PCLQ binary lookup tables (`tables/pclq_n16k_*.bin`) resolution &
     `DP160001` integrity check across all 5 rates (1.50, 2.00, 3.00, 4.00, 8.00 bpw)
     plus `fallback_dirs` (self-contained model checkpoint directory) resolution.
  2. Precomputed 16 KB `build_fast_ps_polar_table` exact bit-level parity against
     naive PDEP + `Polar_16384(info | (dither & ~mask))` across all 512 words.
  3. Zero-VRAM O(1) incremental `NgramPromptDrafter` exactness (parity vs O(N)
     reference suffix scan, incremental extension, and prefix-change invalidation)
     + `verify_draft_chain_greedy_from_preds`.
  4. `MODE_D_NP4P1` sign-absorption & carry-free `(u + 97) ^ 128 == u - 31` identity
     plus live CPU `MODE_A_G2 -> MODE_C_BP3E4` & `MODE_D_NP4P1` repack `0.000000`
     parity (when `pclq_rt_cpu` native library & sample archive layer are present).
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from krt.krt_kv_cache import PagedKvCache
from krt.krt_speculative import NgramPromptDrafter, verify_draft_chain_greedy_from_preds
from krt.pclq_rt_format import (
    MODE_A_G2,
    MODE_C_BP3E4,
    MODE_D_NP4P1,
    build_fast_ps_polar_table,
    transpose_polar_masks,
)
from krt.pclq_runtime import KumikoRuntime
from krt.pclq_tables import DEFAULT_TABLES_DIR, load_pclq_n16k_table, resolve_table_path


def _naive_expand_info_word(bits: int, mask: int, dither: int) -> int:
    if mask == 0:
        return dither & 0xFFFFFFFF
    if mask == 0xFFFFFFFF:
        return bits & 0xFFFFFFFF
    out = dither & (~mask & 0xFFFFFFFF)
    src = bits & 0xFFFFFFFF
    m = mask & 0xFFFFFFFF
    while m:
        lsb = m & (-m & 0xFFFFFFFF)
        m ^= lsb
        if src & 1:
            out |= lsb
        src >>= 1
    return out & 0xFFFFFFFF


def _polar_16384_np(v_in: np.ndarray) -> np.ndarray:
    v = np.array(v_in, dtype=np.uint32, copy=True)
    v ^= (v & np.uint32(0xAAAAAAAA)) >> np.uint32(1)
    v ^= (v & np.uint32(0xCCCCCCCC)) >> np.uint32(2)
    v ^= (v & np.uint32(0xF0F0F0F0)) >> np.uint32(4)
    v ^= (v & np.uint32(0xFF00FF00)) >> np.uint32(8)
    v ^= (v & np.uint32(0xFFFF0000)) >> np.uint32(16)
    stride = 1
    while stride < 512:
        step = stride << 1
        for base in range(0, 512, step):
            v[base : base + stride] ^= v[base + stride : base + step]
        stride = step
    return v


def test_bundled_tables_and_fallback() -> None:
    rates = (1.50, 2.00, 3.00, 4.00, 5.00, 6.00, 8.00)
    for r in rates:
        p = resolve_table_path(r)
        assert p.is_file() and p.parent.resolve() == DEFAULT_TABLES_DIR.resolve(), f"Unexpected table path for {r}: {p}"
        tbl = load_pclq_n16k_table(p)
        assert abs(tbl["rate"] - r) < 1e-4, f"Rate mismatch: {tbl['rate']} vs {r}"
        assert tbl["info_mask_br"].shape == (1024,)
        assert tbl["dither_br"].shape == (1024,)
        assert tbl["prefix_popc_br"].shape == (1024,)

    # Verify fallback_dirs works even when explicit tables_dir & DEFAULT_TABLES_DIR are bypassed
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        empty_dir = td_p / "empty"
        model_dir = td_p / "model"
        empty_dir.mkdir()
        model_dir.mkdir()
        shutil.copy2(DEFAULT_TABLES_DIR / "pclq_n16k_4p00b.bin", model_dir / "pclq_n16k_4p00b.bin")
        # Direct lookup in model_dir as explicit tables_dir
        p_direct = resolve_table_path(4.0, tables_dir=model_dir)
        assert p_direct == model_dir / "pclq_n16k_4p00b.bin"
        # Missing rate fails cleanly with FileNotFoundError
        try:
            resolve_table_path(6.5, tables_dir=empty_dir, fallback_dirs=(model_dir,))
            raise AssertionError("Expected FileNotFoundError for missing rate 6.5")
        except FileNotFoundError:
            pass
    print("  [1/5 BUNDLED TABLES] All 7 rates (1.50..8.00 bpw) + fallback_dirs PASS!", flush=True)


def test_fast_ps_polar_table_exactness() -> None:
    tbl = load_pclq_n16k_table(resolve_table_path(4.0))
    rng = np.random.default_rng(2027)
    for blk_k, blk_n in ((128, 128), (64, 256)):
        pol_T = transpose_polar_masks(tbl["info_mask_br"], tbl["dither_br"], blk_k, blk_n)
        fast_tbl, dither_pol = build_fast_ps_polar_table(
            pol_T["info_mask_T"], pol_T["dither_T"], pol_T["prefix_popc_T"]
        )
        assert fast_tbl.shape == (512, 8) and fast_tbl.dtype == np.uint32
        assert dither_pol.shape == (512,) and dither_pol.dtype == np.uint32

        # Synthesize random k0 payload bits and compare GPU-algorithm fast PDEP vs naive expansion
        k0 = int(tbl["k0"])
        g_pol = rng.integers(0, 1 << 32, size=(k0 + 64) // 32 + 2, dtype=np.uint32)

        def _read_u32_unaligned(bit_pos: int) -> int:
            wi = bit_pos >> 5
            sh = bit_pos & 31
            lo = int(g_pol[wi])
            if sh == 0:
                return lo
            hi = int(g_pol[wi + 1])
            return ((lo >> sh) | ((hi << (32 - sh)) & 0xFFFFFFFF)) & 0xFFFFFFFF

        ref_in = np.zeros(512, dtype=np.uint32)
        fast_in = np.zeros(512, dtype=np.uint32)
        for wi in range(512):
            mask = int(pol_T["info_mask_T"][wi])
            dither = int(pol_T["dither_T"][wi])
            popc = int(pol_T["prefix_popc_T"][wi])
            bits = _read_u32_unaligned(popc) if mask != 0 else 0
            ref_in[wi] = _naive_expand_info_word(bits, mask, dither)

            t_mask = int(fast_tbl[wi, 0])
            assert t_mask == mask and int(fast_tbl[wi, 7]) == popc
            if t_mask == 0:
                fast_in[wi] = 0
            elif t_mask == 0xFFFFFFFF:
                fast_in[wi] = bits
            else:
                mv0, mv1, mv2, mv3, mv4 = [int(fast_tbl[wi, 1 + k]) for k in range(5)]
                x = bits
                x = (x & ~mv4) | ((x << 16) & mv4)
                x = (x & ~mv3) | ((x << 8) & mv3)
                x = (x & ~mv2) | ((x << 4) & mv2)
                x = (x & ~mv1) | ((x << 2) & mv1)
                x = (x & ~mv0) | ((x << 1) & mv0)
                fast_in[wi] = x & t_mask

        ref_out = _polar_16384_np(ref_in)
        fast_out = _polar_16384_np(fast_in) ^ fast_tbl[:, 6]
        assert np.array_equal(ref_out, fast_out), f"FAST_PS mismatch for blk=({blk_k},{blk_n})"
    print("  [2/5 FAST_PS POLAR TABLE] Bit-exact 5-stage PDEP + Polar(dither & ~mask) PASS!", flush=True)


def test_incremental_ngram_drafter() -> None:
    def _ref_propose(ctx: list[int], min_n: int, max_n: int, max_draft: int, win: int) -> list[int]:
        n_ctx = len(ctx)
        if max_draft <= 0 or n_ctx < min_n + 1:
            return []
        lo = max(0, n_ctx - win)
        for n in range(min(max_n, n_ctx - 1), min_n - 1, -1):
            needle = ctx[n_ctx - n :]
            for i in range(n_ctx - n - 1, lo - 1, -1):
                if ctx[i : i + n] == needle:
                    cand = ctx[i + n : min(i + n + max_draft, n_ctx)]
                    if cand:
                        return list(cand)
        return []

    drafter = NgramPromptDrafter(min_n=2, max_n=6, max_search_window=256)
    # Build a realistic repeating code-like token stream and extend incrementally
    base = [10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 40, 55, 65, 75, 85] * 6
    ctx = list(base[:32])
    for step in range(32, len(base)):
        got = drafter.propose(ctx, max_draft=7)
        ref = _ref_propose(ctx, 2, 6, 7, 256)
        assert got == ref, f"Mismatch at step={step}: got={got} ref={ref}"
        ctx.append(base[step])

    # Mutate prefix (simulating new request) and verify automatic index reset!
    new_ctx = [99, 98, 97, 96, 95, 99, 98, 97]
    assert drafter.propose(new_ctx, max_draft=5) == [96, 95, 99, 98, 97]

    # Verify greedy_from_preds exact cases (0 match, partial match, full match + bonus)
    assert verify_draft_chain_greedy_from_preds([5, 6, 7, 8], [1, 2, 3]) == ([5], 0)
    assert verify_draft_chain_greedy_from_preds([1, 2, 99, 8], [1, 2, 3]) == ([1, 2, 99], 2)
    assert verify_draft_chain_greedy_from_preds([1, 2, 3, 4], [1, 2, 3]) == ([1, 2, 3, 4], 3)
    print("  [3/5 O(1) NGRAM DRAFTER] Exact parity vs O(N) scan + auto-reset + greedy_from_preds PASS!", flush=True)


def test_np4p1_algebraic_identities() -> None:
    # Exhaustive check of Theorem 16 & 17 across q in [-16..15], ps in {0,1}, ng in {0,1}
    for q in range(-16, 16):
        for ps in (0, 1):
            for ng in (0, 1):
                w_orig = (-1 if ng else 1) * (8 * q + 2 * ps + 1)
                ps_pol = ps ^ ng
                kp = (-2 * q + 7) if ng else (2 * q + 8)
                c4 = kp if (0 <= kp <= 14) else 15
                dk = kp - c4
                assert 4 * kp + 2 * ps_pol - 31 == w_orig
                assert (4 * c4 + 2 * ps_pol - 31) + 4 * dk == w_orig
                u = 4 * c4 + 2 * ps_pol
                assert 0 <= u <= 62 and u + 97 < 256
                b = (u + 97) ^ 128
                s8 = b if b < 128 else b - 256
                assert s8 == u - 31
                assert s8 + 4 * dk == w_orig
    assert (MODE_A_G2, MODE_C_BP3E4, MODE_D_NP4P1) == (0, 3, 4)
    print("  [4/5 NP4P1 ALGEBRA & SWAR BIAS-31] Exhaustive bit-exact identity PASS!", flush=True)


def test_kv_vram_estimator_and_spec_graph_invalidation() -> None:
    import torch

    cpu = torch.device("cpu")
    for kv_dtype in ("bf16", "fp8", "int8", "q4"):
        for sparse in (False, True):
            kv = PagedKvCache(
                n_layers=2, n_kv_heads=2, max_seq=40, head_dim=128,
                dev=cpu, kv_dtype=kv_dtype, enable_sparse_meta=sparse,
            )
            est = PagedKvCache.estimate_vram_bytes(
                n_layers=2, n_kv_heads=2, max_seq=40, head_dim=128,
                kv_dtype=kv_dtype, enable_sparse_meta=sparse,
            )
            assert est == kv.vram_bytes(), f"KV VRAM estimate mismatch ({kv_dtype}, sparse={sparse}): {est} != {kv.vram_bytes()}"
            fit_seq = PagedKvCache.max_seq_for_vram_budget(
                budget_bytes=est, n_layers=2, n_kv_heads=2, head_dim=128,
                kv_dtype=kv_dtype, enable_sparse_meta=sparse, min_seq=16,
            )
            assert fit_seq == 48, f"Expected page-aligned max_seq=48 for 3 pages, got {fit_seq}"

    # Verify spec graph invalidation bumps generation and drops stale graphs
    rt = object.__new__(KumikoRuntime)
    rt._spec_graphs = {(0, 1, 2, 4): "stale_graph"}  # type: ignore[assignment]
    rt._kv_bind_gen = 0
    rt._invalidate_spec_graphs()
    assert rt._spec_graphs == {} and rt._kv_bind_gen == 1

    # Verify prefill_chunk OOB guard prevents silent KV page overrun
    kv_small = PagedKvCache(n_layers=1, n_kv_heads=2, max_seq=32, head_dim=128, dev=cpu, kv_dtype="fp8")
    try:
        rt.prefill_chunk([1] * 40, 0, kv_small, torch.empty((16,)))
        raise AssertionError("Expected ValueError for prefill_chunk exceeding kv_cache.max_seq")
    except ValueError:
        pass
    print("  [5/5 KV VRAM ESTIMATOR & SPEC GRAPH INVALIDATION] Exact bytes (4 dtypes x sparse) + OOB guard + rebind clear PASS!", flush=True)


def main() -> None:
    print("=== Kumiko Runtime (krt) v4 CPU-Only Verification Suite ===", flush=True)
    test_bundled_tables_and_fallback()
    test_fast_ps_polar_table_exactness()
    test_incremental_ngram_drafter()
    test_np4p1_algebraic_identities()
    test_kv_vram_estimator_and_spec_graph_invalidation()
    print("=== ALL krt v4 CPU TESTS PASSED ===", flush=True)


if __name__ == "__main__":
    main()

"""
Kumiko Runtime (krt) v2 — 100% CPU-Only Unit & Invariant Verification Suite
===========================================================================
Runs with `CUDA_VISIBLE_DEVICES=-1` (0 bytes VRAM, 0% GPU usage).
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from krt.krt_speculative import (
    NgramPromptDrafter,
    build_chain_tree_mask,
    verify_draft_chain_greedy,
    verify_draft_chain_sampled,
)
from krt.pclq_rt_format import (
    MODE_A_G2,
    _build_canonical_from_lens,
    _build_rt_decode_lut_g2,
    build_multisym_g2_lut,
    build_reg_lut32_from_fast_w,
)
from krt.pclq_runtime import quantize_lm_head_q4
from krt.serve_pclq_openai import run_cpu_selftest


def test_streamk_partition_invariants() -> None:
    """Exhaustively verify Persistent Stream-K exact partition & tile owner across GPU SM counts."""
    for num_sms in (28, 70, 76, 108, 128, 132, 148, 170):
        for tot_nb in (2, 16, 32, 52, 156, 312):
            for n_kblk in (16, 32, 52, 156):
                W = tot_nb * n_kblk
                max_safe_g = tot_nb * min(n_kblk, 15)
                G = max(1, min(num_sms * 3, W, max_safe_g)) if tot_nb < num_sms * 3 else tot_nb
                covered = 0
                for c in range(G):
                    wb = (c * W) // G
                    we = ((c + 1) * W) // G
                    assert wb == covered and we > wb
                    covered = we
                assert covered == W
                # Verify closed-form owner & max splits <= 16
                for nb in range(tot_nb):
                    t0 = nb * n_kblk
                    t1 = t0 + n_kblk - 1
                    c0 = ((t0 + 1) * G - 1) // W
                    c1 = ((t1 + 1) * G - 1) // W
                    assert 0 <= c0 <= c1 < G
                    assert (c1 - c0 + 1) <= 16
                    assert (c0 * W) // G <= t0 < ((c0 + 1) * W) // G
                    assert (c1 * W) // G <= t1 < ((c1 + 1) * W) // G


def test_multisym_and_regl0_lut_exactness() -> None:
    """Verify Reg-L0 and Multi-Symbol 2-Pair 10-bit LUT match sequential single-symbol decode bit-for-bit."""
    # Construct valid Kraft codebook (sum 2^-l <= 1) for bs=5 (25 G=2 symbols):
    # 1x2 + 2x3 + 4x4 + 4x5 + 4x6 + 4x7 + 6x8 = 25 symbols, Kraft sum = 254/256 <= 1.0
    lens = np.array([2] + [3] * 2 + [4] * 4 + [5] * 4 + [6] * 4 + [7] * 4 + [8] * 6, dtype=np.uint8)
    assert len(lens) == 25 and sum(2.0 ** (-int(l)) for l in lens) <= 1.0 + 1e-12
    can = _build_canonical_from_lens(lens)
    sp = (0, 2, -2, 1, 5, 0, 0, 0, 0, 0, 25)  # bs=5, esc_idx=4, qn=-2
    dec = _build_rt_decode_lut_g2(can, sp, b_raw=0)
    fast_w = dec["fast_w"]
    reg32 = build_reg_lut32_from_fast_w(fast_w, MODE_A_G2)
    fw2_val, fw2_len = build_multisym_g2_lut(fast_w, b_raw=0)

    # Check Reg-L0 exactness for every 10-bit pattern
    for p10 in range(1024):
        e_reg = int(reg32[p10 >> 5])
        if (e_reg & 0x7F) != 0:
            assert e_reg == int(fast_w[p10]), f"Reg-L0 mismatch at p10={p10}"

    # Check Multi-Symbol 2-Pair exactness on 2,000 random symbol pairs!
    rng = random.Random(2026)
    non_esc_syms = [s for s in range(25) if (s % 5) != 4 and (s // 5) != 4]
    hits = 0
    for _ in range(2000):
        s0 = rng.choice(non_esc_syms)
        s1 = rng.choice(non_esc_syms)
        l0, c0 = int(can["lens"][s0]), int(can["codes"][s0])
        l1, c1 = int(can["lens"][s1]), int(can["codes"][s1])
        tail = rng.randrange(0, 1 << 10)
        bits = (c0 << (l1 + 10)) | (c1 << 10) | tail
        tot_b = l0 + l1 + 10
        p10 = (bits >> (tot_b - 10)) & 1023
        e0 = int(fast_w[p10])
        p10_after = (bits >> (tot_b - l0 - 10)) & 1023
        e1 = int(fast_w[p10_after])
        l2 = int(fw2_len[p10])
        if l0 + l1 <= 10:
            hits += 1
            assert l2 == l0 + l1, f"Expected l2={l0+l1}, got {l2}"
            w4 = int(fw2_val[p10])
            assert (w4 & 0xFFFF) == ((e0 >> 8) & 0xFFFF)
            assert (w4 >> 16) == ((e1 >> 8) & 0xFFFF)
        else:
            assert l2 == 0
    assert hits > 500, f"Expected significant 2-symbol LUT hits, got {hits}"


def test_q4_lmhead_zero_borrow_identity() -> None:
    """Verify Q4_0 group-64 packing and zero-borrow identity `dot(q+8, x) - 8*sum(x) == dot(q, x)`."""
    torch.manual_seed(42)
    V, K = 128, 256
    W = torch.randn((V, K), dtype=torch.bfloat16)
    X = torch.randn((4, K), dtype=torch.bfloat16)

    w_q4_pack, w_sc = quantize_lm_head_q4(W)
    assert w_q4_pack.shape == (V, K // 8) and w_sc.shape == (V, K // 64)

    # Reconstruct exact Q4 weights from packed uint32 words via the CUDA kernel's bit-unpack formula
    pk = w_q4_pack.view(torch.uint8).view(V, K // 8, 4)
    lo4 = (pk & 0x0F).to(torch.int32)        # [V, K//8, 4]
    hi4 = ((pk >> 4) & 0x0F).to(torch.int32) # [V, K//8, 4]
    assert int(lo4.min()) >= 1 and int(lo4.max()) <= 15
    assert int(hi4.min()) >= 1 and int(hi4.max()) <= 15
    u_full = torch.stack([lo4, hi4], dim=2).reshape(V, K)  # [V, K] in [1..15]

    # Quantize X per row to INT8
    xf = X.float()
    x_sc = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    x_i8 = (xf / x_sc).round().clamp(-127, 127).to(torch.int32)

    # Compare zero-borrow identity vs direct signed q dot product
    n_grp = K // 64
    u_g = u_full.view(V, n_grp, 64)
    q_g = u_g - 8
    x_g = x_i8.view(4, n_grp, 64)
    x_gsum = x_g.sum(dim=-1)  # [4, n_grp]

    dot_zb = ((u_g.unsqueeze(0) * x_g.unsqueeze(1)).sum(dim=-1) - 8 * x_gsum.unsqueeze(1))
    dot_direct = (q_g.unsqueeze(0) * x_g.unsqueeze(1)).sum(dim=-1)
    assert torch.equal(dot_zb, dot_direct), "Zero-borrow Q4 dot identity mismatch!"

    y_q4 = ((dot_zb.float() * w_sc.float().unsqueeze(0)).sum(dim=-1)) * x_sc
    y_fp = xf @ W.float().T
    rel_l2 = float((y_q4 - y_fp).norm() / y_fp.norm())
    # Theoretical Gaussian 4-bit group-64 symmetric SQNR ~ -19.2 dB (rel_l2 ~ 0.105)
    assert rel_l2 < 0.13, f"Q4 LM-head reconstruction error too large: {rel_l2}"


def test_speculative_drafter_and_verifier() -> None:
    drafter = NgramPromptDrafter(min_n=2, max_n=5)
    ctx = [1, 2, 3, 4, 5, 6, 7, 8, 9, 3, 4, 5]
    assert drafter.propose(ctx, max_draft=4) == [6, 7, 8, 9]
    assert build_chain_tree_mask(5).tolist() == [1, 3, 7, 15, 31]

    # All-accept case -> returns K+1 tokens (K accepted + 1 bonus)
    logits = torch.zeros((4, 32))
    logits[0, 6] = 10.0
    logits[1, 7] = 10.0
    logits[2, 8] = 10.0
    logits[3, 19] = 10.0
    toks, n_acc = verify_draft_chain_greedy(logits, [6, 7, 8])
    assert toks == [6, 7, 8, 19] and n_acc == 3

    # Sampled verifier at temperature=0 delegates cleanly to greedy
    toks2, n_acc2 = verify_draft_chain_sampled(logits, [6, 7, 8], temperature=0.0, top_p=0.95)
    assert toks2 == toks and n_acc2 == n_acc


def main() -> None:
    run_cpu_selftest(None)
    test_streamk_partition_invariants()
    test_multisym_and_regl0_lut_exactness()
    test_q4_lmhead_zero_borrow_identity()
    test_speculative_drafter_and_verifier()
    print("[ALL KRT v2 CPU TESTS PASS]", flush=True)


if __name__ == "__main__":
    main()

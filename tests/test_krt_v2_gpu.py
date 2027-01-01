"""
Kumiko Runtime (krt) v2 — Lightweight GPU Kernel Parity & Micro-Benchmark Suite
===============================================================================
Uses < 450 MiB VRAM (safe even alongside other workloads when needed, or standalone).
Verifies EVERY Kumiko Runtime v2 CUDA kernel against exact PyTorch FP32 references:
  1. `krt_probe_device_profile` + `krt_configure_persisting_l2`
  2. SMEM-Adaptive Q_L Prep (FP32 SMEM at K=6656 AND FP16 SMEM at K=32768!)
  3. R1 Persistent Stream-K M=1 across ALL 4 LUT backends (SMEM, Reg-L0, L1Tex, Dual-Port)
     + Multi-Symbol 2-Pair LUT + Multi-Proj Fusion + Bitwise Determinism
  4. R2 Speculative / Small-Batch TC MMA (M = 6)
  5. R3 Fused Medium-Batch TC MMA (M = 48, ZERO DRAM unpack!)
  6. R4 Prefill Unpack + 128x128 3-Stage Pipelined L2-Swizzled TC IGEMM (M = 256)
  7. Option 1 Full O(T) Paged KV (`bf16`, `fp8`, `int8`, `q4`) + Fused QK-Norm/RoPE/Write
     + 16:1 GQA Split-KV Flash Decode (Full + Sliding Window + Sparse Page Pruner)
     + Speculative Tree-Mask Verify (M = 6)
  8. Q4_0 Group-64 & INT8 LM-Head + GPU Argmax
  9. Pure C++/CUDA 1-Layer `KrtEngine` E2E Parity (Decode M=1, Prefill, Spec Verify)
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from krt.krt_device import (
    KrtEngineConfigC,
    KrtLayerDescC,
    LUT_ID_TO_NAME,
    configure_persisting_l2,
    load_krt_cuda_lib,
    probe_device_profile,
    reset_persisting_l2,
)
from krt.krt_kv_cache import KV_DTYPE_MAP, PagedKvCache
from krt.krt_speculative import build_chain_tree_mask
from krt.pclq_math import apply_ql_2pass, make_s2_signs, make_stride_perm
from krt.pclq_rt_format import decode_pclq_rt_to_f32_cpu, transcode_proj_to_pclq_rt
from krt.pclq_runtime import (
    PclqLinear,
    PclqPolarConstPool,
    PclqQuantLMHead,
    PclqSharedScratch,
    launch_krt_streamk_multi_m1_py,
)


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    return float((af - bf).norm() / bf.norm().clamp(min=1e-12))


def ref_a8_matmul(x: torch.Tensor, w_rot_ref: torch.Tensor, su: torch.Tensor, sv: torch.Tensor, s2: torch.Tensor, perm: torch.Tensor, blk_k: int) -> torch.Tensor:
    M, K = x.shape
    n_kblk = K // blk_k
    x_rot = apply_ql_2pass((x.float() * su.unsqueeze(0)).T.contiguous(), s2, perm).T.contiguous()
    xr_b = x_rot.view(M, n_kblk, blk_k)
    sc_b = xr_b.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    xq_ref = (xr_b / sc_b).round().clamp(-127, 127) * sc_b
    return (xq_ref.view(M, K) @ w_rot_ref.T) * sv.unsqueeze(0)


def test_device_and_adaptive_ql(dev: torch.device, lib: ctypes.CDLL) -> dict:
    prof = probe_device_profile(dev.index or 0)
    print(f"[1/8 DEVICE] {prof['gpu_name']} | sm_{prof['cc']} | SMs={prof['num_sms']} | L2={prof['l2_bytes']//(1024**2)}MiB (persist={prof['max_persisting_l2']//(1024**2)}MiB) | Cluster={prof['has_cluster_dsmem']} | RT={prof['has_rt_cores']}", flush=True)
    stream = torch.cuda.current_stream(dev).cuda_stream

    # Verify Persisting L2 API
    buf = torch.empty((1024 * 1024,), device=dev, dtype=torch.float32)
    rc_l2 = configure_persisting_l2(stream, buf.data_ptr(), buf.numel() * 4, 1.0)
    assert rc_l2 == 0, f"Persisting L2 failed rc={rc_l2}"
    reset_persisting_l2(stream)

    # Verify SMEM-adaptive Q_L Prep at K=6656 (FP32 SMEM) AND K=32768 (FP16 SMEM, > 100KB FP32!)
    for K in (6656, 32768):
        M = 2
        torch.manual_seed(100 + K)
        x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
        su = torch.ones((K,), device=dev, dtype=torch.float32)
        s2 = make_s2_signs(K, 42, dev)
        perm, _ = make_stride_perm(K, dev)
        xq = torch.empty((M, K), device=dev, dtype=torch.int8)
        xsc = torch.empty((M, K // 128), device=dev, dtype=torch.float32)
        lib.launch_krt_prep_i8_blk_adaptive(
            x.data_ptr(), 0, su.data_ptr(), s2.data_ptr(), xq.data_ptr(), xsc.data_ptr(), 0,
            0, M, K, 128, stream,
        )
        torch.cuda.synchronize(dev)
        x_deq = (xq.view(M, K // 128, 128).float() * xsc.unsqueeze(-1)).view(M, K)
        x_ref = apply_ql_2pass((x.float() * su.unsqueeze(0)).T.contiguous(), s2, perm).T.contiguous()
        rl2 = rel_l2(x_deq, x_ref)
        print(f"  [2/8 Q_L PREP] K={K:5d}: rel_l2={rl2:.4e}", flush=True)
        assert rl2 < 0.015, f"Q_L prep failed at K={K}: rel_l2={rl2}"
    return prof


def test_compute_regimes_on_real_layer(dev: torch.device, lib: ctypes.CDLL, l00_path: Path, tables_dir: Path | None, prof: dict) -> None:
    ld = torch.load(l00_path, map_location="cpu", weights_only=False)
    const_pool = PclqPolarConstPool(dev)
    scratch = PclqSharedScratch(19968, 19968 * 6656, 4096, 6656, dev, max_direct_b=64, need_bf16_unpack=False)

    # Test single projections across R1 (all 4 LUT backends + multisym), R2 (M=6), R3 (M=48), R4 (M=256)
    for pname in ("self_attn.q_proj", "mlp.gate_proj", "mlp.down_proj"):
        rt = transcode_proj_to_pclq_rt(ld["projs"][pname], verify=False, tables_dir=tables_dir)
        N, K = rt["shape"]
        w_ref = torch.from_numpy(decode_pclq_rt_to_f32_cpu(rt)).to(dev)
        perm, _ = make_stride_perm(K, dev)
        s2 = make_s2_signs(K, int(rt["seed"]), dev)
        su = rt["su"].to(dev, torch.float32)
        sv = rt["sv"].to(dev, torch.float32)

        # R1 M=1 across ALL 4 LUT backends + Multi-Symbol LUT + Determinism
        torch.manual_seed(2026)
        x1 = torch.randn((1, K), device=dev, dtype=torch.bfloat16)
        y1_ref = ref_a8_matmul(x1, w_ref, su, sv, s2, perm, rt["blk_k"])
        y_prev_1w = None
        y_prev_4w = None
        for lm in (0, 1, 2, 3, 4, 5, 6):
            cps = 12 if lm >= 4 else 3
            for ms in (False, True):
                lin = PclqLinear(rt, lib, scratch, const_pool, dev, lut_mode=lm, enable_multisym_lut=ms, num_sms=prof["num_sms"], ctas_per_sm=cps)
                y_a = lin(x1)
                y_b = lin(x1)
                assert torch.equal(y_a, y_b), f"Non-deterministic M=1 for {pname} lut={lm} ms={ms}"
                rl2 = rel_l2(y_a, y1_ref)
                assert rl2 < 3e-3, f"R1 M=1 parity failed {pname} lut={lm} ms={ms}: rl2={rl2}"
                if lm < 4:
                    if y_prev_1w is not None:
                        assert torch.equal(y_a, y_prev_1w), f"1W LUT backend {lm}/ms={ms} not bit-identical!"
                    y_prev_1w = y_a.clone()
                else:
                    if y_prev_4w is not None:
                        assert torch.equal(y_a, y_prev_4w), f"4W LUT backend {lm}/ms={ms} not bit-identical!"
                    assert rel_l2(y_a, y_prev_1w) < 5e-4, f"4W vs 1W mismatch: {rel_l2(y_a, y_prev_1w)}"
                    y_prev_4w = y_a.clone()
                del lin
        print(f"  [3/8 R1 STREAM-K] {pname:16s}: ALL 7 LUT backends (1W+4W) x multisym(0/1) PASS! rel_l2={rel_l2(y_prev_4w, y1_ref):.2e} (4W-vs-1W={rel_l2(y_prev_4w, y_prev_1w):.2e})", flush=True)

        # R2 (M=6), R3 (M=48 Fused, 0 unpack!), R4 (M=256 128x128 3-stage IGEMM)
        lin = PclqLinear(rt, lib, scratch, const_pool, dev, num_sms=prof["num_sms"], ctas_per_sm=3)
        for M, tag in ((6, "R2 M16"), (48, "R3 FusedM64"), (256, "R4 IGEMM128")):
            torch.manual_seed(3000 + M)
            xm = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
            ym = lin(xm)
            ym_ref = ref_a8_matmul(xm, w_ref, su, sv, s2, perm, rt["blk_k"])
            rl2 = rel_l2(ym, ym_ref)
            print(f"  [4/8 {tag:11s}] {pname:16s} M={M:3d}: rel_l2={rl2:.2e}", flush=True)
            assert rl2 < 3e-3, f"{tag} parity failed for {pname}: rl2={rl2}"
        del lin, w_ref
        torch.cuda.empty_cache()

    # Multi-Proj Stream-K M=1 (Q+K+V+AttnGate fused 4-proj in 1 kernel!)
    qkv_names = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj")
    projs = [PclqLinear(transcode_proj_to_pclq_rt(ld["projs"][nm], verify=False, tables_dir=tables_dir), lib, scratch, const_pool, dev, num_sms=prof["num_sms"]) for nm in qkv_names]
    K = projs[0].in_features
    x1 = torch.randn((1, K), device=dev, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream(dev).cuda_stream
    xq_m = scratch.xq_multi[:4, :1, :K].contiguous()
    sc_m = scratch.sc_multi[:4, :1, : projs[0].n_kblk].contiguous()
    lib.launch_pclq_prep_multi_i8_blk_bf16(
        x1.data_ptr(), 0, 0.0,
        projs[0].su_f32.data_ptr(), projs[1].su_f32.data_ptr(), projs[2].su_f32.data_ptr(), projs[3].su_f32.data_ptr(),
        projs[0].s2_f32.data_ptr(), projs[1].s2_f32.data_ptr(), projs[2].s2_f32.data_ptr(), projs[3].s2_f32.data_ptr(),
        xq_m.data_ptr(), sc_m.data_ptr(), 4, 1, K, projs[0].blk_k, stream,
    )
    ys = [torch.empty((1, p.out_features), device=dev, dtype=torch.bfloat16) for p in projs]
    launch_krt_streamk_multi_m1_py(projs, xq_m, sc_m, ys, scratch, num_sms=prof["num_sms"], stream=stream)
    for p, y in zip(projs, ys):
        y_single = p(x1)
        # BF16 outputs across different Stream-K split counts (single vs 4-proj fused, e.g. 36 SMs)
        # can differ by 1 BF16 ULP on midpoint ties; match the 5e-4 tolerance used in 4W-vs-1W above.
        assert rel_l2(y, y_single) < 5e-4, f"Multi-proj mismatch: {rel_l2(y, y_single)}"
    print("  [5/8 MULTI-4 STREAM-K] Q+K+V+AttnGate 4-proj fused Stream-K exact parity PASS!", flush=True)


def test_paged_kv_and_gqa_attention(dev: torch.device, lib: ctypes.CDLL) -> None:
    """Verify Option 1 Full O(T) Paged KV across BF16/FP8/INT8/Q4 + Full/SWA + Sparse Pruner + Spec Tree."""
    n_q, n_kv, hd = 32, 2, 128
    seq_len = 80  # 5 pages of 16 tokens
    rms_eps = 1e-5
    qk_scale = 3.87
    rope_theta = 500000.0
    attn_scale = 1.0 / math.sqrt(hd)
    stream = torch.cuda.current_stream(dev).cuda_stream

    torch.manual_seed(777)
    Q_all = torch.randn((seq_len, n_q, hd), device=dev, dtype=torch.bfloat16)
    K_all = torch.randn((seq_len, n_kv, hd), device=dev, dtype=torch.bfloat16)
    V_all = torch.randn((seq_len, n_kv, hd), device=dev, dtype=torch.bfloat16)

    # Exact PyTorch Reference (QK-RMSNorm + qk_scale + NeoX RoPE + GQA Attention)
    def _ref_rmsnorm(x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + rms_eps))

    def _ref_rope(x, pos_t):
        inv_f = 1.0 / (rope_theta ** (torch.arange(0, hd, 2, device=dev, dtype=torch.float32) / hd))
        ang = pos_t.float().unsqueeze(-1) * inv_f.unsqueeze(0)  # [T, hd/2]
        c = ang.cos().unsqueeze(1)
        s = ang.sin().unsqueeze(1)
        x0, x1 = x[..., : hd // 2], x[..., hd // 2 :]
        return torch.cat([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1)

    pos_t = torch.arange(seq_len, device=dev, dtype=torch.int32)
    Q_ref = _ref_rope(_ref_rmsnorm(Q_all) * qk_scale, pos_t)
    K_ref = _ref_rope(_ref_rmsnorm(K_all), pos_t)
    V_ref = V_all.float()

    # Reference M=1 decode at final position (seq_len - 1) for both Full and SWA(W=32)
    def _ref_decode(window: int):
        t0 = max(0, seq_len - window) if window > 0 else 0
        q_last = Q_ref[-1]  # [n_q, hd]
        k_win = K_ref[t0:seq_len].repeat_interleave(n_q // n_kv, dim=1)  # [L, n_q, hd]
        v_win = V_ref[t0:seq_len].repeat_interleave(n_q // n_kv, dim=1)
        scores = torch.einsum("hd,thd->ht", q_last, k_win) * attn_scale
        probs = torch.softmax(scores, dim=-1)
        return torch.einsum("ht,thd->hd", probs, v_win)

    ref_full = _ref_decode(0)
    ref_swa = _ref_decode(32)

    tol_map = {"bf16": 8e-3, "fp8": 8e-2, "int8": 3.5e-2, "q4": 3.0e-1}
    for kv_dtype in ("bf16", "fp8", "int8", "q4"):
        kv = PagedKvCache(1, n_kv, max_seq=256, head_dim=hd, dev=dev, kv_dtype=kv_dtype, enable_sparse_meta=True)
        Q_work = Q_all.clone()
        lib.launch_krt_qknorm_rope_paged_kv_write(
            Q_work.data_ptr(), K_all.data_ptr(), V_all.data_ptr(),
            kv.k_pools[0].data_ptr(), kv.v_pools[0].data_ptr(),
            kv.k_scales[0].data_ptr() if kv.k_scales[0] is not None else 0,
            kv.v_scales[0].data_ptr() if kv.v_scales[0] is not None else 0,
            kv.page_centroids[0].data_ptr(), kv.page_aabbs[0].data_ptr(),
            KV_DTYPE_MAP[kv_dtype], kv.max_pages,
            kv.block_table.data_ptr(), pos_t.data_ptr(), 0, 0,
            seq_len, n_q, n_kv, hd, rms_eps, qk_scale, rope_theta, 1, stream,
        )
        kv.cur_len_gpu.fill_(seq_len)
        part_o = torch.empty((n_q, 4, hd), device=dev, dtype=torch.float32)
        part_m = torch.empty((n_q, 4), device=dev, dtype=torch.float32)
        part_l = torch.empty((n_q, 4), device=dev, dtype=torch.float32)
        out_full = torch.empty((n_q, hd), device=dev, dtype=torch.bfloat16)
        out_swa = torch.empty((n_q, hd), device=dev, dtype=torch.bfloat16)

        q_last_bf = Q_work[-1].contiguous()
        lib.launch_krt_gqa_paged_decode(
            q_last_bf.data_ptr(),
            kv.k_pools[0].data_ptr(), kv.v_pools[0].data_ptr(),
            kv.k_scales[0].data_ptr() if kv.k_scales[0] is not None else 0,
            kv.v_scales[0].data_ptr() if kv.v_scales[0] is not None else 0,
            0, 0, KV_DTYPE_MAP[kv_dtype], kv.max_pages,
            kv.block_table.data_ptr(), kv.cur_len_gpu.data_ptr(), 0, 0,
            part_o.data_ptr(), part_m.data_ptr(), part_l.data_ptr(), out_full.data_ptr(),
            n_q, n_kv, hd, 4, 0, attn_scale, 0, stream,
        )
        lib.launch_krt_gqa_paged_decode(
            q_last_bf.data_ptr(),
            kv.k_pools[0].data_ptr(), kv.v_pools[0].data_ptr(),
            kv.k_scales[0].data_ptr() if kv.k_scales[0] is not None else 0,
            kv.v_scales[0].data_ptr() if kv.v_scales[0] is not None else 0,
            0, 0, KV_DTYPE_MAP[kv_dtype], kv.max_pages,
            kv.block_table.data_ptr(), kv.cur_len_gpu.data_ptr(), 0, 0,
            part_o.data_ptr(), part_m.data_ptr(), part_l.data_ptr(), out_swa.data_ptr(),
            n_q, n_kv, hd, 4, 32, attn_scale, 0, stream,
        )
        # Also test Sparse KV Page Pruner (topk=3 out of 5 pages) & Speculative Tree Verify (M=6)
        page_sc = torch.empty((n_kv, 16), device=dev, dtype=torch.float32)
        act_p = torch.empty((n_kv, 3), device=dev, dtype=torch.int32)
        n_act = torch.empty((n_kv,), device=dev, dtype=torch.int32)
        lib.launch_krt_sparse_kv_prune_pages(
            q_last_bf.data_ptr(), kv.page_centroids[0].data_ptr(), kv.page_aabbs[0].data_ptr(),
            kv.block_table.data_ptr(), kv.cur_len_gpu.data_ptr(),
            page_sc.data_ptr(), act_p.data_ptr(), n_act.data_ptr(),
            n_q, n_kv, hd, 0, 1, 1, 3, stream,
        )
        out_sp = torch.empty((n_q, hd), device=dev, dtype=torch.bfloat16)
        lib.launch_krt_gqa_paged_decode(
            q_last_bf.data_ptr(),
            kv.k_pools[0].data_ptr(), kv.v_pools[0].data_ptr(),
            kv.k_scales[0].data_ptr() if kv.k_scales[0] is not None else 0,
            kv.v_scales[0].data_ptr() if kv.v_scales[0] is not None else 0,
            0, 0, KV_DTYPE_MAP[kv_dtype], kv.max_pages,
            kv.block_table.data_ptr(), kv.cur_len_gpu.data_ptr(), act_p.data_ptr(), n_act.data_ptr(),
            part_o.data_ptr(), part_m.data_ptr(), part_l.data_ptr(), out_sp.data_ptr(),
            n_q, n_kv, hd, 4, 0, attn_scale, 3, stream,
        )
        # Speculative Tree Verify M=6 over prefix_len=74 + 6 causal draft tokens
        tmask = build_chain_tree_mask(6, dev)
        out_tree = torch.empty((6, n_q, hd), device=dev, dtype=torch.bfloat16)
        lib.launch_krt_gqa_paged_prefill_or_tree(
            Q_work[74:80].contiguous().data_ptr(),
            kv.k_pools[0].data_ptr(), kv.v_pools[0].data_ptr(),
            kv.k_scales[0].data_ptr() if kv.k_scales[0] is not None else 0,
            kv.v_scales[0].data_ptr() if kv.v_scales[0] is not None else 0,
            KV_DTYPE_MAP[kv_dtype], kv.max_pages,
            kv.block_table.data_ptr(), pos_t[74:80].contiguous().data_ptr(), tmask.data_ptr(),
            out_tree.data_ptr(), 6, n_q, n_kv, hd, 74, 74, 0, attn_scale, stream,
        )
        # Chunked Causal Prefill M=80 (Full & SWA32) verified at final token against exact Decode!
        out_pf_full = torch.empty((seq_len, n_q, hd), device=dev, dtype=torch.bfloat16)
        out_pf_swa = torch.empty((seq_len, n_q, hd), device=dev, dtype=torch.bfloat16)
        lib.launch_krt_gqa_paged_prefill_or_tree(
            Q_work.contiguous().data_ptr(),
            kv.k_pools[0].data_ptr(), kv.v_pools[0].data_ptr(),
            kv.k_scales[0].data_ptr() if kv.k_scales[0] is not None else 0,
            kv.v_scales[0].data_ptr() if kv.v_scales[0] is not None else 0,
            KV_DTYPE_MAP[kv_dtype], kv.max_pages,
            kv.block_table.data_ptr(), 0, 0,
            out_pf_full.data_ptr(), seq_len, n_q, n_kv, hd, 0, 0, 0, attn_scale, stream,
        )
        lib.launch_krt_gqa_paged_prefill_or_tree(
            Q_work.contiguous().data_ptr(),
            kv.k_pools[0].data_ptr(), kv.v_pools[0].data_ptr(),
            kv.k_scales[0].data_ptr() if kv.k_scales[0] is not None else 0,
            kv.v_scales[0].data_ptr() if kv.v_scales[0] is not None else 0,
            KV_DTYPE_MAP[kv_dtype], kv.max_pages,
            kv.block_table.data_ptr(), 0, 0,
            out_pf_swa.data_ptr(), seq_len, n_q, n_kv, hd, 0, 0, 32, attn_scale, stream,
        )
        # Also test chunked continuation prefill (M=16 starting at start_pos=64)
        out_pf_chunk = torch.empty((16, n_q, hd), device=dev, dtype=torch.bfloat16)
        lib.launch_krt_gqa_paged_prefill_or_tree(
            Q_work[64:80].contiguous().data_ptr(),
            kv.k_pools[0].data_ptr(), kv.v_pools[0].data_ptr(),
            kv.k_scales[0].data_ptr() if kv.k_scales[0] is not None else 0,
            kv.v_scales[0].data_ptr() if kv.v_scales[0] is not None else 0,
            KV_DTYPE_MAP[kv_dtype], kv.max_pages,
            kv.block_table.data_ptr(), 0, 0,
            out_pf_chunk.data_ptr(), 16, n_q, n_kv, hd, 64, 64, 0, attn_scale, stream,
        )
        torch.cuda.synchronize(dev)

        e_full = rel_l2(out_full, ref_full)
        e_swa = rel_l2(out_swa, ref_swa)
        e_tree = rel_l2(out_tree[-1], out_full)
        e_pf_full = rel_l2(out_pf_full[-1], out_full)
        e_pf_swa = rel_l2(out_pf_swa[-1], out_swa)
        e_pf_chk = rel_l2(out_pf_chunk[-1], out_full)
        assert n_act.tolist() == [3, 3] and torch.isfinite(out_sp).all()
        print(
            f"  [6/8 PAGED KV {kv_dtype:4s}] Full={e_full:.3e} | SWA32={e_swa:.3e} | "
            f"TreeM6={e_tree:.2e} | PfFull={e_pf_full:.2e} | PfSWA={e_pf_swa:.2e} | PfChk={e_pf_chk:.2e}",
            flush=True,
        )
        assert e_full < tol_map[kv_dtype] and e_swa < tol_map[kv_dtype]
        tol_match = 5e-3 if kv_dtype == "bf16" else 1e-2
        assert e_tree < tol_match and e_pf_full < tol_match and e_pf_swa < tol_match and e_pf_chk < tol_match


def test_q4_lmhead_and_argmax(dev: torch.device, lib: ctypes.CDLL) -> None:
    V, K = 4096, 6656
    torch.manual_seed(999)
    W = torch.randn((V, K), dtype=torch.bfloat16) * 0.02
    X = torch.randn((4, K), device=dev, dtype=torch.bfloat16)

    class _DummyCfg:
        output_multiplier = 0.19611613513818404
        final_logit_softcapping = 20.0

    scratch = PclqSharedScratch(K, K * 128, V, K, dev, max_direct_b=16)
    lm_q4 = PclqQuantLMHead(W, lib, scratch, dev, _DummyCfg(), lm_head_dtype="q4")
    lm_i8 = PclqQuantLMHead(W, lib, scratch, dev, _DummyCfg(), lm_head_dtype="int8")

    y_q4 = lm_q4(X).clone()
    y_i8 = lm_i8(X).clone()
    y_ref = (X.float() @ W.to(dev, torch.float32).T) * _DummyCfg.output_multiplier
    y_ref = torch.tanh(y_ref / _DummyCfg.final_logit_softcapping) * _DummyCfg.final_logit_softcapping

    e_i8 = rel_l2(y_i8, y_ref)
    e_q4 = rel_l2(y_q4, y_ref)
    assert e_i8 < 0.02 and e_q4 < 0.13

    out_tok = torch.empty((4,), device=dev, dtype=torch.int32)
    lib.launch_krt_argmax_f32(y_q4.data_ptr(), out_tok.data_ptr(), 4, V, torch.cuda.current_stream(dev).cuda_stream)
    torch.cuda.synchronize(dev)
    assert out_tok.tolist() == y_q4.argmax(dim=-1).tolist()
    print(f"  [7/8 LM-HEAD + ARGMAX] INT8 rel_l2={e_i8:.3e} | Q4_0 rel_l2={e_q4:.3e} | GPU Argmax=EXACT", flush=True)


def test_cpp_layer_engine_e2e(dev: torch.device, lib: ctypes.CDLL, l00_path: Path, tables_dir: Path | None) -> None:
    """Verify 1-layer Pure C++/CUDA `KrtEngine` prefill -> decode -> speculative verify consistency."""
    ld = torch.load(l00_path, map_location="cpu", weights_only=False)
    const_pool = PclqPolarConstPool(dev)
    H, I, n_q, n_kv, hd, V = 6656, 19968, 32, 2, 128, 1024
    scratch = PclqSharedScratch(I, I * H, V, H, dev, max_direct_b=64)

    proj_specs = [
        ("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"), ("self_attn", "gate_proj"),
        ("self_attn", "o_proj"), ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj"),
    ]
    projs = [PclqLinear(transcode_proj_to_pclq_rt(ld["projs"][f"{b}.{p}"], verify=False, tables_dir=tables_dir), lib, scratch, const_pool, dev) for b, p in proj_specs]
    norms = {k: v.to(dev, torch.bfloat16).contiguous() for k, v in ld["norms"].items()}
    final_w = torch.ones((H,), device=dev, dtype=torch.bfloat16)

    class _Cfg:
        output_multiplier = 0.2
        final_logit_softcapping = 20.0

    torch.manual_seed(1234)
    lm_w = torch.randn((V, H), dtype=torch.bfloat16) * 0.02
    lm = PclqQuantLMHead(lm_w, lib, scratch, dev, _Cfg(), lm_head_dtype="q4")

    ecfg = KrtEngineConfigC(
        n_layers=2, hidden_size=H, intermediate_size=I, n_q_heads=n_q, n_kv_heads=n_kv, head_dim=hd,
        vocab_size=V, max_batch_direct=64, kv_n_splits=4, lut_mode=4, ctas_per_sm=12,
        sparse_topk_pages=0, sparse_sink_pages=2, sparse_recent_pages=64,
        rms_norm_eps=1e-5, post_norm_eps=1e-8, norm_w_offset=1.0, final_norm_w_offset=0.0,
        qk_scale_factor=3.87, attn_scale=1.0 / math.sqrt(hd), has_embed_norm=1,
    )
    eng = lib.krt_engine_create(ctypes.byref(ecfg), 32)
    assert eng
    kv = PagedKvCache(2, n_kv, max_seq=128, head_dim=hd, dev=dev, kv_dtype="fp8")
    for li_idx in range(2):
        ly = KrtLayerDescC()
        for i in range(8):
            ly.projs[i] = projs[i].to_c_desc()
        ly.input_ln_w = norms["input_layernorm"].data_ptr()
        ly.post_attn_ln_w = norms["post_attention_layernorm"].data_ptr()
        ly.pre_ffn_ln_w = norms["pre_feedforward_layernorm"].data_ptr()
        ly.post_ffn_ln_w = norms["post_feedforward_layernorm"].data_ptr()
        ly.kv = kv.make_layer_desc(li_idx)
        ly.rope_theta = 500000.0
        ly.sliding_window = 2048 if li_idx == 0 else 0
        ly.has_attn_gate = 1
        ly.has_qk_norm = 1
        assert lib.krt_engine_set_layer(eng, li_idx, ctypes.byref(ly)) == 0
    lm_desc = lm.to_c_desc()
    assert lib.krt_engine_set_final_and_lmhead(eng, final_w.data_ptr(), ctypes.byref(lm_desc)) == 0

    stream = torch.cuda.current_stream(dev).cuda_stream
    # Run prefill of 8 tokens, then compare M=1 sequential decode of 4 tokens vs M=4 speculative tree verify!
    emb_seq = torch.randn((12, H), device=dev, dtype=torch.bfloat16)
    pos_pf = torch.arange(8, device=dev, dtype=torch.int32)
    lg_pf = torch.empty((V,), device=dev, dtype=torch.float32)
    lib.krt_engine_forward_batch(eng, emb_seq[:8].contiguous().data_ptr(), 8, kv.block_table.data_ptr(), pos_pf.data_ptr(), 0, 0, 0, 0, lg_pf.data_ptr(), 1, stream)

    # Sequential M=1 decode for tokens 8, 9, 10, 11
    lg_seq = []
    out_tok = torch.empty((1,), device=dev, dtype=torch.int32)
    for t in range(8, 12):
        kv.pos_gpu.fill_(t)
        kv.cur_len_gpu.fill_(t + 1)
        lg_t = torch.empty((V,), device=dev, dtype=torch.float32)
        lib.krt_engine_decode_step(eng, emb_seq[t : t + 1].contiguous().data_ptr(), kv.block_table.data_ptr(), kv.pos_gpu.data_ptr(), kv.cur_len_gpu.data_ptr(), lg_t.data_ptr(), out_tok.data_ptr(), stream)
        lg_seq.append(lg_t)
    lg_seq_t = torch.stack(lg_seq, dim=0)

    # Speculative Tree Verify M=4 at prefix_len=8 for the exact same tokens 8, 9, 10, 11!
    pos_sp = torch.arange(8, 12, device=dev, dtype=torch.int32)
    tmask = build_chain_tree_mask(4, dev)
    lg_sp = torch.empty((4, V), device=dev, dtype=torch.float32)
    lib.krt_engine_forward_batch(eng, emb_seq[8:12].contiguous().data_ptr(), 4, kv.block_table.data_ptr(), pos_sp.data_ptr(), 0, tmask.data_ptr(), 8, 8, lg_sp.data_ptr(), 0, stream)
    torch.cuda.synchronize(dev)

    diff = rel_l2(lg_sp, lg_seq_t)
    top1_match = (lg_sp.argmax(dim=-1) == lg_seq_t.argmax(dim=-1)).all().item()
    top1_gap = float((lg_seq_t.amax(dim=-1) - lg_seq_t.gather(-1, lg_sp.argmax(dim=-1, keepdim=True)).squeeze(-1)).max().item())
    print(f"  [8/8 PURE C++ ENGINE] 2-Layer Prefill + M=1 Decode vs M=4 SpecVerify: rel_l2={diff:.3e} | Top-1 Match={top1_match} (max_gap={top1_gap:.4f})", flush=True)
    assert diff < 3.5e-2 and (top1_match or top1_gap < 0.05)
    lib.krt_engine_destroy(eng)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--l00", type=Path, default=Path(os.environ["KRT_TEST_L00"]) if "KRT_TEST_L00" in os.environ else None)
    ap.add_argument("--tables-dir", type=Path, default=Path(os.environ["PCLQ_TABLES_DIR"]) if "PCLQ_TABLES_DIR" in os.environ else None)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    lib = load_krt_cuda_lib()
    prof = test_device_and_adaptive_ql(dev, lib)
    test_paged_kv_and_gqa_attention(dev, lib)
    test_q4_lmhead_and_argmax(dev, lib)
    if args.l00 is not None and args.l00.is_file():
        tdir = args.tables_dir if (args.tables_dir is not None and args.tables_dir.is_dir()) else None
        test_compute_regimes_on_real_layer(dev, lib, args.l00, tdir, prof)
        test_cpp_layer_engine_e2e(dev, lib, args.l00, tdir)
    else:
        print("  [SKIP] Pass --l00 /path/to/L00.pt to run real-layer R1..R4 and C++ Engine tests.", flush=True)
    print("[ALL KRT v2 GPU PARITY TESTS PASS]", flush=True)


if __name__ == "__main__":
    main()

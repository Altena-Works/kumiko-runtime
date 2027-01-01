"""
Kumiko Runtime (krt) v5 — Single-GPU Benchmark & Parity Suite
=============================================================
Matches the v3/v4/v5 benchmark protocol (`build/v5_bench_summary.json`):
  1. Blackwell `sm_120a` Native MXFP4 (`e2m1 x e2m1`) GEMM parity & TFLOP/s
     (including projected 30B `2.00 bpw` Prefill throughput).
  2. `4.00 bpw` (`MODE_D_NP4P1`, `FP8` Paged KV `max_seq=24576`, `Q4_0` LM-Head):
     - Prefill: `M = 20, 512, 1024, 2048, 12288`
     - Pure `M=1` Decode (CUDA Graph): `@ctx=128` & `@ctx=12,288` + `12K KV delta`
     - Speculative Code Refactor (192 tok, 100% exact greedy parity): `M=1`, `M=8` chain, `M=16` multi-branch tree
  3. `2.00 bpw` (`MODE_E_ZP4`, `FP8` Paged KV `max_seq=24576`, `Q4_0` LM-Head):
     - Prefill: `M = 20, 512, 1024, 2048, 12288`
     - Pure `M=1` Decode (CUDA Graph): `@ctx=128` & `@ctx=12,288` + `12K KV delta`
     - Speculative Code Refactor (192 tok, 100% exact greedy parity): `M=1`, `M=8` chain, `M=16` multi-branch tree
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from krt.krt_device import load_krt_cuda_lib, probe_device_profile
from krt.krt_speculative import MultiBranchTreeDrafter, NgramPromptDrafter
from krt.pclq_rt_format import decode_mxfp4_e2m1_cpu, encode_mxfp4_e2m1_cpu
from krt.pclq_runtime import KumikoRuntime


CODE_EDIT_PROMPT = (
    "Refactor the following Python function to add type hints and preserve all edge cases, "
    "returning the complete updated function verbatim with minimal edits:\n\n"
    "```python\n"
    "def compute_running_metrics(records, window=16, eps=1e-8):\n"
    "    out = []\n"
    "    total_sum = 0.0\n"
    "    total_sq = 0.0\n"
    "    for idx, rec in enumerate(records):\n"
    "        val = float(rec.get('value', 0.0))\n"
    "        total_sum += val\n"
    "        total_sq += val * val\n"
    "        if idx >= window:\n"
    "            old = float(records[idx - window].get('value', 0.0))\n"
    "            total_sum -= old\n"
    "            total_sq -= old * old\n"
    "            count = window\n"
    "        else:\n"
    "            count = idx + 1\n"
    "        mean = total_sum / count\n"
    "        var = max(0.0, total_sq / count - mean * mean)\n"
    "        out.append({'idx': idx, 'mean': mean, 'std': (var + eps) ** 0.5})\n"
    "    return out\n"
    "```\n"
)


def bench_mxfp4_sm120a(dev: torch.device) -> dict:
    lib = load_krt_cuda_lib()
    prof = probe_device_profile(dev.index or 0)
    if prof["cc"] < 120 or not hasattr(lib, "launch_krt_mxfp4_gemm_bf16"):
        return {"skipped": True, "reason": f"cc={prof['cc']} < 120"}

    rng = np.random.default_rng(2027)
    m_p, n_p, k_p, bk = 256, 512, 512, 128
    a_np = rng.normal(0.0, 1.0, size=(m_p, k_p)).astype(np.float32)
    b_np = rng.normal(0.0, 1.0, size=(n_p, k_p)).astype(np.float32)
    a_pk, a_sc = encode_mxfp4_e2m1_cpu(a_np, blk_k=bk)
    b_pk, b_sc = encode_mxfp4_e2m1_cpu(b_np, blk_k=bk)
    a_dq = decode_mxfp4_e2m1_cpu(a_pk, a_sc, blk_k=bk)
    ts_np = np.ones((n_p // (16384 // bk), k_p // bk), dtype=np.float32)
    sv_np = np.ones((n_p,), dtype=np.float32)
    b_unit = decode_mxfp4_e2m1_cpu(b_pk, np.ones_like(b_sc), blk_k=bk)
    ref_c = a_dq @ b_unit.T

    a_pk_g = torch.from_numpy(a_pk.view(np.int32)).to(dev)
    b_pk_g = torch.from_numpy(b_pk.view(np.int32)).to(dev)
    a_sc_g = torch.from_numpy(a_sc).to(dev)
    ts_g = torch.from_numpy(ts_np).to(dev)
    sv_g = torch.from_numpy(sv_np).to(dev)
    c_out = torch.empty((m_p, n_p), device=dev, dtype=torch.bfloat16)
    st = torch.cuda.current_stream(dev).cuda_stream
    rc = lib.launch_krt_mxfp4_gemm_bf16(
        a_pk_g.data_ptr(), b_pk_g.data_ptr(), a_sc_g.data_ptr(), ts_g.data_ptr(), sv_g.data_ptr(),
        c_out.data_ptr(), m_p, n_p, k_p, bk, st,
    )
    torch.cuda.synchronize(dev)
    c_np = c_out.float().cpu().numpy()
    rel_l2 = float(np.linalg.norm(c_np - ref_c) / max(np.linalg.norm(ref_c), 1e-8))

    M, N, K = 1024, 19968, 6656
    A_g = torch.randint(-2**31, 2**31 - 1, (M, K // 8), device=dev, dtype=torch.int32)
    B_g = torch.randint(-2**31, 2**31 - 1, (N, K // 8), device=dev, dtype=torch.int32)
    xsc_g = torch.ones((M, K // bk), device=dev, dtype=torch.float32)
    tsc_g = torch.ones((N // (16384 // bk), K // bk), device=dev, dtype=torch.float32)
    sv_big = torch.ones((N,), device=dev, dtype=torch.float32)
    C_g = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
    for _ in range(5):
        lib.launch_krt_mxfp4_gemm_bf16(
            A_g.data_ptr(), B_g.data_ptr(), xsc_g.data_ptr(), tsc_g.data_ptr(), sv_big.data_ptr(),
            C_g.data_ptr(), M, N, K, bk, st,
        )
    torch.cuda.synchronize(dev)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    iters = 30
    e0.record()
    for _ in range(iters):
        lib.launch_krt_mxfp4_gemm_bf16(
            A_g.data_ptr(), B_g.data_ptr(), xsc_g.data_ptr(), tsc_g.data_ptr(), sv_big.data_ptr(),
            C_g.data_ptr(), M, N, K, bk, st,
        )
    e1.record()
    e1.synchronize()
    ms = e0.elapsed_time(e1) / iters
    tops = (2.0 * M * N * K) / (ms * 1e-3) / 1e12
    proj_30b_pf_tps = (tops * 1e12) / (50.33e9)
    return {
        "rc": int(rc),
        "parity_rel_l2": round(rel_l2, 6),
        "shape": [M, N, K],
        "ms": round(ms, 4),
        "achieved_tops": round(tops, 1),
        "projected_30b_prefill_tok_s": round(proj_30b_pf_tps, 0),
    }


def bench_model(model_dir: Path, base_bf16_dir: Path, dev: torch.device, weight_mode: str, max_seq: int, max_new: int) -> dict:
    rt = KumikoRuntime(
        model_dir,
        base_bf16_dir,
        dev,
        kv_dtype="fp8",
        lm_head_dtype="q4",
        weight_mode=weight_mode,
        max_prefill_chunk=1024,
        use_cuda_graph=True,
    )
    try:
        kv_cache = rt.create_kv_cache(max_seq=max_seq)
        rt.bind_kv_cache(kv_cache)
        vram_alloc_gb = round(torch.cuda.memory_allocated(rt.dev) / (1024**3), 3)
        vram_res_gb = round(torch.cuda.memory_reserved(rt.dev) / (1024**3), 3)

        out_logits = torch.empty((rt.text_cfg.vocab_size,), device=rt.dev, dtype=torch.float32)
        emb_buf = torch.zeros((1, rt.text_cfg.hidden_size), device=rt.dev, dtype=torch.bfloat16)
        out_tok_gpu = torch.zeros((1,), device=rt.dev, dtype=torch.int32)

        res: dict = {
            "model": str(model_dir),
            "weight_mode": rt.weight_mode,
            "ctas_per_sm": int(rt.ctas_per_sm),
            "load_s": float(rt.load_s),
            "vram_alloc_gb": vram_alloc_gb,
            "vram_reserved_gb": vram_res_gb,
            "prefill": {},
            "prefill_top1": {},
            "decode_m1": {},
            "decode_toks8": {},
        }

        # 1. Exact Prefill sweep matching v4_bench_summary.json (M = 20, 512, 1024, 2048, 12288)
        for plen in (20, 512, 1024, 2048, 12288):
            if plen + 32 >= max_seq:
                continue
            pids = [100 + (i % 4000) for i in range(plen)]
            # Warmup once on M=20
            if plen == 20:
                rt.prefill_chunk(pids, 0, kv_cache, out_logits)
                torch.cuda.synchronize(rt.dev)
            t0 = time.perf_counter()
            pos = 0
            while pos < plen:
                end = min(pos + rt.max_prefill_chunk, plen)
                rt.prefill_chunk(pids[pos:end], pos, kv_cache, out_logits)
                pos = end
            torch.cuda.synchronize(rt.dev)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            res["prefill"][str(plen)] = {
                "ms": round(dt_ms, 2),
                "tok_s": round(plen / max(dt_ms * 1e-3, 1e-9), 2),
            }
            res["prefill_top1"][str(plen)] = int(out_logits.argmax().item())

        # 2. Pure M=1 CUDA Graph Decode at ctx=128 and ctx=12288 (matching v4_bench_summary.json)
        def _dec_step():
            st = torch.cuda.current_stream(rt.dev).cuda_stream
            rt.lib.krt_engine_decode_step(
                rt._engine_handle, emb_buf.data_ptr(),
                kv_cache.block_table.data_ptr(), kv_cache.pos_gpu.data_ptr(), kv_cache.cur_len_gpu.data_ptr(),
                out_logits.data_ptr(), out_tok_gpu.data_ptr(), st,
            )

        kv_cache.set_pos_len_async(128, 129)
        rt.fetch_embed_async(100, emb_buf)
        s = torch.cuda.Stream(device=rt.dev)
        s.wait_stream(torch.cuda.current_stream(rt.dev))
        with torch.cuda.stream(s):
            _dec_step()
            _dec_step()
        torch.cuda.current_stream(rt.dev).wait_stream(s)
        torch.cuda.synchronize(rt.dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _dec_step()
        torch.cuda.synchronize(rt.dev)

        for ctx_len in (128, 12288):
            if ctx_len + 48 >= max_seq:
                continue
            pids = [100 + (i % 4000) for i in range(ctx_len)]
            pos = 0
            while pos < ctx_len:
                end = min(pos + rt.max_prefill_chunk, ctx_len)
                rt.prefill_chunk(pids[pos:end], pos, kv_cache, out_logits)
                pos = end
            torch.cuda.synchronize(rt.dev)
            next_tok = int(out_logits.argmax().item())
            toks8 = [next_tok]
            # Warmup 2 steps, then time 32 steps
            t_d0 = time.perf_counter()
            n_meas = 32
            for step in range(n_meas):
                rt.fetch_embed_async(next_tok, emb_buf)
                kv_cache.set_pos_len_async(ctx_len + step, ctx_len + step + 1)
                g.replay()
                next_tok = int(out_tok_gpu.item())
                if len(toks8) < 8:
                    toks8.append(next_tok)
            torch.cuda.synchronize(rt.dev)
            dt_ms = (time.perf_counter() - t_d0) * 1000.0 / n_meas
            res["decode_m1"][str(ctx_len)] = {
                "ms_per_tok": round(dt_ms, 2),
                "tok_s": round(1000.0 / dt_ms, 2),
            }
            res["decode_toks8"][str(ctx_len)] = toks8
        if "128" in res["decode_m1"] and "12288" in res["decode_m1"]:
            res["kv_12k_delta_ms"] = round(
                res["decode_m1"]["12288"]["ms_per_tok"] - res["decode_m1"]["128"]["ms_per_tok"], 2
            )

        del kv_cache
        torch.cuda.empty_cache()

        # 3. Code Refactor Speculative Decode: M=1 vs Chain M<=8 vs Multi-Branch Tree M<=16 + exact parity
        chat = rt.tok.apply_chat_template(
            [{"role": "user", "content": CODE_EDIT_PROMPT}],
            tokenize=False,
            add_generation_prompt=True,
        )
        pids = rt.tok.encode(chat, add_special_tokens=False)
        gen_m1, m_m1 = rt.generate_greedy(pids, max_new_tokens=max_new, max_seq=min(max_seq, 4096), drafter=None)
        gen_ch, m_ch = rt.generate_greedy(pids, max_new_tokens=max_new, max_seq=min(max_seq, 4096), drafter=NgramPromptDrafter(), max_draft=7)
        gen_tr, m_tr = rt.generate_greedy(pids, max_new_tokens=max_new, max_seq=min(max_seq, 4096), drafter=MultiBranchTreeDrafter(), max_draft=11)

        res["spec_code_edit"] = {
            "m1_tok_s": m_m1["decode_tok_s"],
            "chain_tok_s": m_ch["decode_tok_s"],
            "chain_steps": m_ch["spec_steps"],
            "chain_accepted": m_ch["spec_accepted"],
            "chain_exact_match": (gen_ch == gen_m1),
            "tree16_tok_s": m_tr["decode_tok_s"],
            "tree16_steps": m_tr["spec_steps"],
            "tree16_accepted": m_tr["spec_accepted"],
            "tree16_exact_match": (gen_tr == gen_m1),
            "gen_tokens": len(gen_m1),
        }
        assert gen_ch == gen_m1, "Speculative chain parity MISMATCH vs M=1!"
        assert gen_tr == gen_m1, "Speculative tree16 parity MISMATCH vs M=1!"
        return res
    finally:
        rt.close()
        torch.cuda.empty_cache()


def _env_path(name: str) -> Path | None:
    val = os.environ.get(name)
    return Path(val) if val else None


def main() -> None:
    ap = argparse.ArgumentParser(description="Kumiko Runtime v5 Single-GPU Benchmark & Parity Suite")
    ap.add_argument("--base-bf16", type=Path, default=_env_path("KRT_BASE_BF16_DIR"))
    ap.add_argument("--model-4b", type=Path, default=_env_path("KRT_MODEL_4B_DIR"))
    ap.add_argument("--model-2b", type=Path, default=_env_path("KRT_MODEL_2B_DIR"))
    ap.add_argument("--max-seq", type=int, default=24576)
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--out-json", type=Path, default=ROOT / "build" / "v5_bench_summary.json")
    ap.add_argument("--skip-mxfp4", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    out: dict = {"device": probe_device_profile(0)}
    if not args.skip_mxfp4:
        out["mxfp4_sm120a"] = bench_mxfp4_sm120a(dev)
        print("[MXFP4 sm_120a]", json.dumps(out["mxfp4_sm120a"]), flush=True)
    if args.model_4b is not None and args.model_4b.is_dir():
        assert args.base_bf16 is not None and args.base_bf16.is_dir(), "--base-bf16 is required with --model-4b"
        out["4p0b_np4p1"] = bench_model(args.model_4b, args.base_bf16, dev, "np4p1", args.max_seq, args.max_new)
        print("[4.00b NP4P1]", json.dumps(out["4p0b_np4p1"]), flush=True)
    if args.model_2b is not None and args.model_2b.is_dir():
        assert args.base_bf16 is not None and args.base_bf16.is_dir(), "--base-bf16 is required with --model-2b"
        out["2p0b_zp4"] = bench_model(args.model_2b, args.base_bf16, dev, "zp4", args.max_seq, args.max_new)
        print("[2.00b ZP4]", json.dumps(out["2p0b_zp4"]), flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

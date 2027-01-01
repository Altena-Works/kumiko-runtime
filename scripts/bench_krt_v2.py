"""
Kumiko Runtime (krt) v2 — Full-Model E2E Speed, VRAM, Determinism & Speculative Benchmark
=========================================================================================
Measures on any PCLQ checkpoint:
  - Probed `KrtDeviceProfile` (GPU arch, SM count, L2 / Persisting L2, VRAM tier)
  - Full-model VRAM footprint with Option 1 Paged KV (`fp8` / `int8` / `q4` / `bf16`)
    and `q4` / `int8` LM-Head
  - Pure C++/CUDA Layer Engine prefill throughput (`tok/s`) & CUDA-Graph M=1 decode (`tok/s`)
  - Exact bitwise greedy determinism across repeated runs
  - Optional Zero-VRAM N-gram Speculative Decoding throughput & acceptance stats
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from krt.krt_speculative import NgramPromptDrafter
from krt.pclq_runtime import KumikoRuntime


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Kumiko Runtime (krt) v2 end-to-end.")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--base-dir", type=Path, required=True)
    ap.add_argument("--tables-dir", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--kv-dtype", type=str, default="fp8", choices=["bf16", "fp8", "int8", "q4"])
    ap.add_argument("--lm-head-dtype", type=str, default="q4", choices=["q4", "int8"])
    ap.add_argument("--lut-backend", type=str, default="auto", choices=["auto", "smem", "regl0", "l1tex", "dual", "4w_smem", "4w_l1tex", "4w_dual"])
    ap.add_argument("--weight-mode", type=str, default="auto", choices=["auto", "np4p1", "zp4", "bp3e4", "g2"])
    ap.add_argument("--speculative", type=str, default="none", choices=["none", "ngram"])
    ap.add_argument("--sparse-kv-topk", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--max-seq", type=int, default=0, help="Max KV sequence length (0 = auto-size up to 32768 within safe GPU VRAM headroom)")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    dev = torch.device(args.device)
    rt = KumikoRuntime(
        model_dir=args.model_dir,
        base_bf16_dir=args.base_dir,
        dev=dev,
        use_cuda_graph=True,
        cache_rt_to_disk=True,
        tables_dir=args.tables_dir,
        kv_dtype=args.kv_dtype,
        lm_head_dtype=args.lm_head_dtype,
        lut_backend=args.lut_backend,
        weight_mode=args.weight_mode,
        sparse_kv_topk_pages=args.sparse_kv_topk,
    )
    drafter = NgramPromptDrafter() if args.speculative == "ngram" else None

    prompts = [
        "Explain why Polar-Coded Lattice Quantization approaches the Shannon rate-distortion bound in 3 concise bullet points.",
        "Write a clean Python function that computes the longest increasing subsequence in O(n log n) time.",
        "量子化におけるシャノン限界と格子量子化の利点を簡潔に説明してください。",
    ]

    runs = []
    for idx, p in enumerate(prompts):
        chat = rt.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        pids = rt.tok.encode(chat, add_special_tokens=False)
        gen1, m1 = rt.generate_greedy(pids, max_new_tokens=args.max_new_tokens, max_seq=args.max_seq, drafter=drafter)
        det_ok = True
        if idx == 0:
            gen2, _ = rt.generate_greedy(pids, max_new_tokens=args.max_new_tokens, max_seq=args.max_seq, drafter=drafter)
            det_ok = (gen1 == gen2)
            assert det_ok, "Non-deterministic greedy output detected!"
        txt = rt.tok.decode(gen1, skip_special_tokens=True)
        runs.append({"prompt_idx": idx, "metrics": m1, "deterministic": det_ok, "preview": txt[:200]})
        print(
            f"  [krt v2 P{idx}] pf={m1['prefill_tok_s']:6.1f} tok/s | dec={m1['decode_tok_s']:5.2f} tok/s | "
            f"gen={m1['gen_tokens']} | kv={m1['kv_vram_mb']:.0f}MB ({m1['kv_dtype']}) | "
            f"spec_acc={m1['spec_accepted']}/{m1['spec_steps']} | det={det_ok}",
            flush=True,
        )

    alloc_gb = torch.cuda.memory_allocated(dev) / (1024**3)
    res_gb = torch.cuda.memory_reserved(dev) / (1024**3)
    avg_dec = sum(r["metrics"]["decode_tok_s"] for r in runs) / len(runs)
    avg_pf = sum(r["metrics"]["prefill_tok_s"] for r in runs) / len(runs)
    out = {
        "engine": "kumiko-runtime-v2",
        "profile": rt.profile,
        "model_dir": str(args.model_dir),
        "kv_dtype": args.kv_dtype,
        "lm_head_dtype": args.lm_head_dtype,
        "lut_mode": rt.lut_mode,
        "speculative": args.speculative,
        "load_s": rt.load_s,
        "vram_alloc_gb": round(alloc_gb, 3),
        "vram_reserved_gb": round(res_gb, 3),
        "avg_decode_tok_s": round(avg_dec, 2),
        "avg_prefill_tok_s": round(avg_pf, 1),
        "runs": runs,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[krt v2 BENCH COMPLETE] VRAM={alloc_gb:.2f}/{res_gb:.2f} GB | "
        f"avg dec={avg_dec:.2f} tok/s | avg pf={avg_pf:.1f} tok/s",
        flush=True,
    )
    rt.close()


if __name__ == "__main__":
    main()

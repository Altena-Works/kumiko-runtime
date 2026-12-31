"""
Kumiko Runtime (krt) v3 — Sparse MoE Router/Combine & Looped Transformer Helpers
================================================================================
Provides GPU-accelerated FP32/BF16 MoE Top-K routing (never quantized!) + weighted
expert combine, plus Looped Transformer shared-weight layer descriptor binding.
"""
from __future__ import annotations

import torch

try:
    from .krt_device import load_krt_cuda_lib
except ImportError:
    from krt_device import load_krt_cuda_lib


class KrtMoeRouter:
    """FP32/BF16 Sparse MoE Top-K router + weighted output combine."""

    def __init__(self, top_k: int, mode: str = "softmax", renormalize: bool = True):
        if mode not in ("softmax", "sigmoid"):
            raise ValueError(f"Unsupported MoE router mode={mode!r}")
        self.top_k = int(top_k)
        self.mode_id = 0 if mode == "softmax" else 1
        self.renormalize = int(bool(renormalize))
        self.lib = load_krt_cuda_lib()

    @torch.no_grad()
    def route(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute deterministic `(topk_ids [M, K], topk_weights [M, K])` from `[M, E]` logits."""
        logits = router_logits.to(dtype=torch.float32).contiguous()
        M, E = logits.shape
        dev = logits.device
        topk_ids = torch.empty((M, self.top_k), device=dev, dtype=torch.int32)
        topk_weights = torch.empty((M, self.top_k), device=dev, dtype=torch.float32)
        stream = torch.cuda.current_stream(dev).cuda_stream
        self.lib.launch_krt_moe_router_topk_f32(
            logits.data_ptr(), topk_ids.data_ptr(), topk_weights.data_ptr(),
            int(M), int(E), self.top_k, self.mode_id, self.renormalize, stream,
        )
        return topk_ids, topk_weights

    @torch.no_grad()
    def combine(
        self,
        expert_outs_bf16: torch.Tensor,
        topk_weights: torch.Tensor,
        shared_out_bf16: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Combine `[M, K, H]` expert outputs with `topk_weights [M, K]` (+ optional shared expert)."""
        e_out = expert_outs_bf16.to(dtype=torch.bfloat16).contiguous()
        w = topk_weights.to(dtype=torch.float32).contiguous()
        M, K, H = e_out.shape
        dev = e_out.device
        y = torch.empty((M, H), device=dev, dtype=torch.bfloat16)
        sh_ptr = shared_out_bf16.to(dtype=torch.bfloat16).contiguous().data_ptr() if shared_out_bf16 is not None else 0
        stream = torch.cuda.current_stream(dev).cuda_stream
        self.lib.launch_krt_moe_weighted_combine_bf16(
            e_out.data_ptr(), w.data_ptr(), sh_ptr, y.data_ptr(), int(M), int(K), int(H), stream,
        )
        return y

"""
PCLQ Sharded Safetensors I/O & Logit Softcapping Helpers
========================================================
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextDecoderLayer

MUSE_PROJ_SPECS = [
    ("self_attn", "q_proj"),
    ("self_attn", "k_proj"),
    ("self_attn", "v_proj"),
    ("self_attn", "gate_proj"),
    ("self_attn", "o_proj"),
    ("mlp", "gate_proj"),
    ("mlp", "up_proj"),
    ("mlp", "down_proj"),
]


class ShardWeightLoader:
    """Streams tensors directly from sharded BF16 safetensors with minimal open file handles."""

    def __init__(self, model_dir: Path, max_open: int = 2):
        self.model_dir = Path(model_dir)
        idx_path = self.model_dir / "model.safetensors.index.json"
        with idx_path.open("r", encoding="utf-8") as f:
            self.weight_map: dict[str, str] = json.load(f)["weight_map"]
        self.max_open = max_open
        self._handles: dict[str, object] = {}
        self._order: list[str] = []

    def _get_handle(self, shard_name: str):
        if shard_name in self._handles:
            return self._handles[shard_name]
        while len(self._order) >= self.max_open:
            old = self._order.pop(0)
            self._handles.pop(old, None)
        h = safe_open(str(self.model_dir / shard_name), framework="pt", device="cpu")
        self._handles[shard_name] = h
        self._order.append(shard_name)
        return h

    def get_tensor(self, key: str) -> torch.Tensor:
        shard = self.weight_map[key]
        return self._get_handle(shard).get_tensor(key)

    def load_decoder_layer(self, text_cfg, layer_idx: int, dev: torch.device) -> MuseGlimmerTextDecoderLayer:
        layer = MuseGlimmerTextDecoderLayer(text_cfg, layer_idx)
        prefix = f"model.language_model.layers.{layer_idx}."
        sd = {k: self.get_tensor(prefix + k) for k in layer.state_dict().keys()}
        layer.load_state_dict(sd, strict=True)
        return layer.to(device=dev, dtype=torch.bfloat16).eval()

    def close(self) -> None:
        self._handles.clear()
        self._order.clear()


def apply_muse_logit_cap(logits: torch.Tensor, text_cfg) -> torch.Tensor:
    """Apply exact output_multiplier and final_logit_softcapping."""
    out_mult = getattr(text_cfg, "output_multiplier", None)
    if out_mult is not None and float(out_mult) != 1.0:
        logits = logits * float(out_mult)
    softcap = getattr(text_cfg, "final_logit_softcapping", None)
    if softcap is not None and float(softcap) > 0.0:
        cap = float(softcap)
        logits = torch.tanh(logits / cap) * cap
    return logits

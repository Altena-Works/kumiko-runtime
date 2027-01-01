"""Deterministic CPU/GPU sampling, penalties, min_p, and logprob computation."""
from __future__ import annotations

import math
from typing import Any

import torch

from .types import SamplingParams, TokenLogprob


def has_non_neutral_penalties(params: SamplingParams) -> bool:
    return (
        abs(float(params.presence_penalty)) > 1e-7
        or abs(float(params.frequency_penalty)) > 1e-7
        or abs(float(params.repetition_penalty) - 1.0) > 1e-7
    )


def make_generator(seed: int | None, device: torch.device) -> torch.Generator | None:
    if seed is None:
        return None
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    return gen


def apply_penalties_to_logits(
    logits: torch.Tensor,
    token_counts: dict[int, int],
    *,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
) -> torch.Tensor:
    """Returns a penalized copy of `logits` (1D float tensor) without mutating caller buffer."""
    if not token_counts or (
        abs(repetition_penalty - 1.0) <= 1e-7
        and abs(presence_penalty) <= 1e-7
        and abs(frequency_penalty) <= 1e-7
    ):
        return logits

    out = logits.float().clone()
    vocab = out.numel()
    ids_list = [tid for tid in token_counts.keys() if 0 <= tid < vocab]
    if not ids_list:
        return out

    idx = torch.tensor(ids_list, device=out.device, dtype=torch.long)
    vals = out.index_select(0, idx)
    if abs(repetition_penalty - 1.0) > 1e-7 and repetition_penalty > 0.0:
        rp = float(repetition_penalty)
        vals = torch.where(vals > 0, vals / rp, vals * rp)
    if abs(presence_penalty) > 1e-7:
        vals = vals - float(presence_penalty)
    if abs(frequency_penalty) > 1e-7:
        counts = torch.tensor([token_counts[tid] for tid in ids_list], device=out.device, dtype=torch.float32)
        vals = vals - float(frequency_penalty) * counts
    out.index_copy_(0, idx, vals)
    return out


def sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    generator: torch.Generator | None = None,
    token_counts: dict[int, int] | None = None,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
) -> int:
    """Sample a token ID from 1D logits supporting greedy, top_k, top_p, min_p, seed, and penalties."""
    work = logits.float()
    if token_counts:
        work = apply_penalties_to_logits(
            work,
            token_counts,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
        )

    if temperature <= 1e-5:
        return int(work.argmax().item())

    scaled = work / float(temperature)
    vocab = scaled.numel()

    if top_k > 0 and top_k < vocab:
        vals, indices = torch.topk(scaled, int(top_k))
    else:
        vals = scaled
        indices = None

    probs = torch.softmax(vals, dim=-1)

    if 0.0 < min_p < 1.0:
        max_prob = probs.max()
        threshold = max_prob * float(min_p)
        mask_mp = probs < threshold
        if not bool(mask_mp.all()):
            probs = probs.masked_fill(mask_mp, 0.0)
            probs = probs / probs.sum().clamp(min=1e-12)

    if 0.0 < top_p < 1.0:
        sp, si = torch.sort(probs, descending=True)
        cs = torch.cumsum(sp, dim=-1)
        mask = (cs - sp) > float(top_p)
        mask[0] = False
        sp = sp.masked_fill(mask, 0.0)
        sp = sp / sp.sum().clamp(min=1e-12)
        pick_sorted = int(torch.multinomial(sp, 1, generator=generator).item())
        pick_local = int(si[pick_sorted].item())
    else:
        pick_local = int(torch.multinomial(probs, 1, generator=generator).item())

    if indices is not None:
        return int(indices[pick_local].item())
    return pick_local


def compute_token_logprob(
    logits: torch.Tensor,
    token_id: int,
    tok: Any,
    top_logprobs: int = 0,
) -> TokenLogprob:
    """Compute OpenAI-compatible TokenLogprob from raw 1D logits."""
    lprobs = torch.log_softmax(logits.float(), dim=-1)
    lp = float(lprobs[token_id].item())
    if not math.isfinite(lp):
        lp = -1e9
    tok_str = tok.decode([token_id], skip_special_tokens=False)
    tok_bytes = list(tok_str.encode("utf-8"))

    tops: list[dict[str, Any]] = []
    k = max(0, min(int(top_logprobs), int(lprobs.numel()), 20))
    if k > 0:
        vals, idxs = torch.topk(lprobs, k)
        for v, i in zip(vals.tolist(), idxs.tolist()):
            s = tok.decode([int(i)], skip_special_tokens=False)
            tops.append({
                "token": s,
                "logprob": float(v) if math.isfinite(v) else -1e9,
                "bytes": list(s.encode("utf-8")),
            })
    return TokenLogprob(
        token=tok_str,
        token_id=int(token_id),
        logprob=lp,
        bytes=tok_bytes,
        top_logprobs=tops,
    )

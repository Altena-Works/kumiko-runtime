"""
Kumiko Runtime (krt) v2 — Zero-VRAM Speculative Decoding (N-gram / Prompt Lookup & Tree Verify)
===============================================================================================
Breaks past the M=1 single-token memory bandwidth ceiling by verifying K = 2..8
draft tokens in a single Tensor Core (`k_krt_mma_m16`) forward pass (~1x weight read),
with mathematically exact lossless acceptance (greedy and temperature/top-p rejection).
"""
from __future__ import annotations

from typing import Protocol
import torch


class SpecDrafter(Protocol):
    def propose(self, context_ids: list[int], max_draft: int) -> list[int]:
        ...


class NgramPromptDrafter:
    """
    Zero-VRAM Prompt-Lookup / Suffix N-gram Speculative Drafter.
    Finds the longest recent occurrence of the last `n`-gram (n = max_n..min_n)
    inside `context_ids` and proposes the following `max_draft` tokens.
    """

    def __init__(self, min_n: int = 2, max_n: int = 5, max_search_window: int = 8192):
        self.min_n = int(min_n)
        self.max_n = int(max_n)
        self.max_search_window = int(max_search_window)

    def propose(self, context_ids: list[int], max_draft: int = 5) -> list[int]:
        n_ctx = len(context_ids)
        if max_draft <= 0 or n_ctx < self.min_n + 1:
            return []
        lo = max(0, n_ctx - self.max_search_window)
        for n in range(min(self.max_n, n_ctx - 1), self.min_n - 1, -1):
            needle = context_ids[n_ctx - n :]
            # Search backwards from most recent occurrence for best locality
            end_i = n_ctx - n - 1
            for i in range(end_i, lo - 1, -1):
                if context_ids[i : i + n] == needle:
                    cand = context_ids[i + n : min(i + n + max_draft, n_ctx)]
                    if cand:
                        return list(cand)
        return []


def build_chain_tree_mask(m: int, dev: torch.device | None = None) -> torch.Tensor:
    """
    Build uint32 causal chain bitmask for M draft tokens (root + K draft tokens):
      tree_mask[i] has bits 0..i set (lower-triangular causal mask over draft slice).
    """
    assert 1 <= m <= 16, f"Speculative tree verify supports 1..16 tokens, got {m}"
    vals = [(1 << (i + 1)) - 1 for i in range(m)]
    t = torch.tensor(vals, dtype=torch.int64)
    # PyTorch uint32 interop via int32 bit-pattern (safe for bitmask <= 0xFFFF)
    out = t.to(torch.int32)
    return out.to(dev) if dev is not None else out


def verify_draft_chain_greedy(
    logits_m: torch.Tensor,  # [K + 1, V] logits for [cur_tok, draft_0, ..., draft_{K-1}]
    draft_ids: list[int],    # [K] proposed tokens following cur_tok
) -> tuple[list[int], int]:
    """
    Exact lossless greedy verification of a K-token speculative chain.
    Returns `(accepted_and_bonus_tokens, n_draft_accepted)`:
      - Always emits at least 1 token (and up to K + 1 tokens when all K drafts match!).
      - Bit-identical to running K + 1 sequential M=1 greedy decode steps!
    """
    preds = logits_m.argmax(dim=-1).tolist()
    k = len(draft_ids)
    assert len(preds) == k + 1
    out_toks: list[int] = []
    n_acc = 0
    for i in range(k):
        pred_i = int(preds[i])
        out_toks.append(pred_i)
        if pred_i == int(draft_ids[i]):
            n_acc += 1
        else:
            return out_toks, n_acc
    # All K draft tokens matched -> append bonus token from logits_m[K]!
    out_toks.append(int(preds[k]))
    return out_toks, n_acc


def verify_draft_chain_sampled(
    logits_m: torch.Tensor,  # [K + 1, V]
    draft_ids: list[int],    # [K]
    temperature: float,
    top_p: float,
    draft_probs: list[float] | None = None,
) -> tuple[list[int], int]:
    """
    Lossless Leviathan et al. speculative rejection sampling for a K-token draft chain.
    When `temperature <= 1e-5`, routes directly to exact greedy verification.
    """
    if temperature <= 1e-5:
        return verify_draft_chain_greedy(logits_m, draft_ids)

    def _filtered_probs(row_logits: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(row_logits.float() / float(temperature), dim=-1)
        if 0.0 < top_p < 1.0:
            sp, si = torch.sort(probs, descending=True)
            cs = torch.cumsum(sp, dim=-1)
            mask = (cs - sp) > top_p
            sp[mask] = 0.0
            sp.div_(sp.sum().clamp(min=1e-12))
            out = torch.zeros_like(probs)
            out.scatter_(0, si, sp)
            return out
        return probs

    k = len(draft_ids)
    out_toks: list[int] = []
    n_acc = 0
    for i in range(k):
        p_t = _filtered_probs(logits_m[i])
        d_tok = int(draft_ids[i])
        p_target_d = float(p_t[d_tok].item())
        q_draft_d = float(draft_probs[i]) if draft_probs is not None else 1.0
        accept_prob = min(1.0, p_target_d / max(q_draft_d, 1e-12))
        if float(torch.rand(1).item()) < accept_prob:
            out_toks.append(d_tok)
            n_acc += 1
        else:
            # Residual distribution (for deterministic prompt lookup q=1 at d_tok, zero out d_tok if residual empty)
            p_res = p_t.clone()
            p_res[d_tok] = max(0.0, p_target_d - q_draft_d)
            s = float(p_res.sum().item())
            if s > 1e-12:
                p_res.div_(s)
                tok = int(torch.multinomial(p_res, 1).item())
            else:
                tok = int(torch.multinomial(p_t, 1).item())
            out_toks.append(tok)
            return out_toks, n_acc

    # All K accepted -> sample bonus token from logits_m[K]
    p_bonus = _filtered_probs(logits_m[k])
    out_toks.append(int(torch.multinomial(p_bonus, 1).item()))
    return out_toks, n_acc

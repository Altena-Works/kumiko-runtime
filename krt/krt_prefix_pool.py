"""
Kumiko Runtime (krt) v5 — Zero-VRAM Paged Prefix-Tree KV Pool (`krt/krt_prefix_pool.py`)
==========================================================================================
Manages logical->physical 16-token page mappings over the existing pre-allocated
`PagedKvCache.block_table` with:
  - 0 bytes extra VRAM
  - 0 new CUDA kernels
  - 0 CUDA Graph recaptures (graphs capture `block_table.data_ptr()`, not its values)
  - Copy-on-Write tail immutability (committed prefix pages are never mutated in-place)
  - Ephemeral side-request bypass (short unrelated title/classifier calls never evict a
    hot multi-10K coding-agent prefix)
  - Formally verified page-disjointness invariant (Lean 4 Theorem 26)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

KRT_PAGE_SIZE = 16


@dataclass
class _RadixNode:
    node_id: int
    parent_id: int | None
    block_key: tuple[int, ...]
    phys_page: int | None  # None only for root (node_id=0)
    depth: int  # 0 for root, >=1 for real page nodes
    last_used_ts: int = 0
    pinned_refs: int = 0
    children: dict[tuple[int, ...], int] = field(default_factory=dict)


@dataclass
class PrefixLease:
    """Active per-request page lease over `PagedPrefixPool`."""

    lcp_pages: int
    lcp_tokens: int
    pinned_node_ids: list[int]
    block_table: list[int]  # logical page -> physical page for [0 .. len-1]
    writable_pages: list[int]  # physical pages exclusively owned by this lease (block_table[lcp_pages:])
    ephemeral: bool
    released: bool = False

    @property
    def capacity_pages(self) -> int:
        return len(self.block_table)

    @property
    def capacity_tokens(self) -> int:
        return len(self.block_table) * KRT_PAGE_SIZE


class PagedPrefixPool:
    """
    Block-aligned (16-token) Radix/LRU prefix pool operating strictly in Python over
    a pre-allocated `PagedKvCache` of `max_pages` physical pages.
    """

    def __init__(
        self,
        max_pages: int,
        *,
        page_size: int = KRT_PAGE_SIZE,
        ephemeral_side_threshold: int = 512,
        hot_session_threshold: int = 4096,
    ):
        if max_pages < 2:
            raise ValueError(f"max_pages must be >= 2, got {max_pages}")
        self.max_pages = int(max_pages)
        self.page_size = int(page_size)
        self.ephemeral_side_threshold = max(0, int(ephemeral_side_threshold))
        self.hot_session_threshold = max(self.page_size, int(hot_session_threshold))

        self._clock: int = 0
        self._next_node_id: int = 1
        self._nodes: dict[int, _RadixNode] = {
            0: _RadixNode(node_id=0, parent_id=None, block_key=(), phys_page=None, depth=0)
        }
        self._free_pages: deque[int] = deque(range(self.max_pages))
        self._active_leases: set[int] = set()
        self._active_writable: set[int] = set()

        # Telemetry
        self.total_acquires: int = 0
        self.total_ephemeral_bypasses: int = 0
        self.total_evictions: int = 0
        self.total_prefix_hits: int = 0

    def reset(self) -> None:
        self._clock = 0
        self._next_node_id = 1
        self._nodes = {
            0: _RadixNode(node_id=0, parent_id=None, block_key=(), phys_page=None, depth=0)
        }
        self._free_pages = deque(range(self.max_pages))
        self._active_leases.clear()
        self._active_writable.clear()

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def _max_cached_depth_pages(self) -> int:
        best = 0
        for nid, node in self._nodes.items():
            if nid != 0 and node.depth > best:
                best = node.depth
        return best

    def _evict_one_unpinned_leaf(self) -> int | None:
        """
        Evict one unpinned leaf node and return its physical page.
        Prefers evicting leaves on short branches (`depth * page_size < hot_session_threshold`)
        before touching hot multi-thousand-token coding sessions.
        """
        hot_pages = (self.hot_session_threshold + self.page_size - 1) // self.page_size
        best_short: tuple[int, int, int] | None = None  # (last_used_ts, -depth, node_id)
        best_hot: tuple[int, int, int] | None = None

        for nid, node in self._nodes.items():
            if nid == 0 or node.pinned_refs > 0 or node.children:
                continue
            key = (node.last_used_ts, -node.depth, nid)
            if node.depth < hot_pages:
                if best_short is None or key < best_short:
                    best_short = key
            else:
                if best_hot is None or key < best_hot:
                    best_hot = key

        victim_key = best_short if best_short is not None else best_hot
        if victim_key is None:
            return None

        victim_id = victim_key[2]
        victim = self._nodes.pop(victim_id)
        if victim.parent_id is not None and victim.parent_id in self._nodes:
            parent = self._nodes[victim.parent_id]
            parent.children.pop(victim.block_key, None)
        assert victim.phys_page is not None
        self.total_evictions += 1
        return victim.phys_page

    def _alloc_pages(self, count: int) -> list[int]:
        out: list[int] = []
        while len(out) < count:
            if self._free_pages:
                p = self._free_pages.popleft()
            else:
                ev = self._evict_one_unpinned_leaf()
                if ev is None:
                    # Rollback partial allocation cleanly
                    for prev in out:
                        self._active_writable.discard(prev)
                        self._free_pages.appendleft(prev)
                    raise RuntimeError(
                        f"PagedPrefixPool exhausted: needed {count} pages, "
                        f"free={len(self._free_pages)}, committed={len(self._nodes) - 1}, "
                        f"active_writable={len(self._active_writable)}, max_pages={self.max_pages}"
                    )
                p = ev
            self._active_writable.add(p)
            out.append(p)
        return out

    def acquire(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 0,
        *,
        ephemeral_reserve_tokens: int = 512,
    ) -> PrefixLease:
        """
        Match the longest committed 16-token page prefix of `prompt_ids` (strictly leaving
        at least 1 prompt token uncached so prefill always computes next-token logits without
        mutating any committed page in-place), pin matched pages, and allocate exclusive
        writable pages for the prompt tail + initial generation headroom.
        """
        ts = self._tick()
        self.total_acquires += 1
        n_prompt = len(prompt_ids)
        ps = self.page_size

        # Leave at least 1 token to prefill so committed prefix pages are NEVER mutated in-place
        max_match_pages = (n_prompt - 1) // ps if n_prompt > 0 else 0

        cur_id = 0
        pinned_node_ids: list[int] = []
        prefix_phys_pages: list[int] = []

        for lp in range(max_match_pages):
            blk = tuple(prompt_ids[lp * ps : (lp + 1) * ps])
            nxt = self._nodes[cur_id].children.get(blk)
            if nxt is None:
                break
            node = self._nodes[nxt]
            node.pinned_refs += 1
            node.last_used_ts = ts
            pinned_node_ids.append(nxt)
            assert node.phys_page is not None
            prefix_phys_pages.append(node.phys_page)
            cur_id = nxt

        lcp_pages = len(prefix_phys_pages)
        lcp_tokens = lcp_pages * ps
        if lcp_pages > 0:
            self.total_prefix_hits += 1

        # Detect unrelated short side-requests (title gen / safety check / summarizer)
        has_hot_session = (self._max_cached_depth_pages() * ps) >= self.hot_session_threshold
        is_ephemeral = (
            self.ephemeral_side_threshold > 0
            and has_hot_session
            and lcp_pages == 0
            and n_prompt <= self.ephemeral_side_threshold
        )

        # Compute initial reservation size:
        #   - Always cover the entire prompt + at least 1 full page of generation
        #   - For ephemeral side requests, reserve conservatively (`ephemeral_reserve_tokens`)
        #     so a default `max_tokens=4096..32768` never evicts hot session pages unnecessarily;
        #     `ensure_capacity()` grows on demand if the side request actually runs longer.
        prompt_pages = max(1, (n_prompt + ps - 1) // ps)
        if is_ephemeral:
            init_gen = min(max(ps, int(max_new_tokens)), max(ps, int(ephemeral_reserve_tokens)))
            target_tokens = min(self.max_pages * ps, n_prompt + init_gen)
            target_pages = max(prompt_pages, (target_tokens + ps - 1) // ps)
            # If even conservative reserve fits inside free_pages, zero evictions occur!
            if target_pages > len(self._free_pages) and len(self._free_pages) >= prompt_pages + 1:
                target_pages = len(self._free_pages)
            self.total_ephemeral_bypasses += 1
        else:
            # Reserve prompt + up to 512 tokens initially (or full max_new_tokens if plenty of free pages),
            # growing lazily via `ensure_capacity()` during decode to avoid evicting other sessions early.
            init_gen = min(max(ps, int(max_new_tokens)), max(512, len(self._free_pages) * ps))
            target_tokens = min(self.max_pages * ps, n_prompt + init_gen)
            target_pages = max(prompt_pages, (target_tokens + ps - 1) // ps)

        target_pages = min(self.max_pages, max(lcp_pages + 1, target_pages))
        n_write = target_pages - lcp_pages

        try:
            writable_pages = self._alloc_pages(n_write)
        except Exception:
            for nid in pinned_node_ids:
                self._nodes[nid].pinned_refs -= 1
            raise

        lease = PrefixLease(
            lcp_pages=lcp_pages,
            lcp_tokens=lcp_tokens,
            pinned_node_ids=pinned_node_ids,
            block_table=prefix_phys_pages + writable_pages,
            writable_pages=list(writable_pages),
            ephemeral=is_ephemeral,
        )
        self._active_leases.add(id(lease))
        return lease

    def ensure_capacity(self, lease: PrefixLease, required_tokens: int, *, grow_pages: int = 16) -> list[int]:
        """
        Ensure `lease.block_table` covers at least `required_tokens`.
        Returns the newly appended physical pages (empty list if already sufficient).
        """
        if lease.released:
            raise RuntimeError("Cannot grow a released PrefixLease.")
        ps = self.page_size
        needed_pages = (int(required_tokens) + ps - 1) // ps
        if needed_pages <= len(lease.block_table):
            return []
        if needed_pages > self.max_pages:
            raise ValueError(f"Requested {needed_pages} pages exceeds pool max_pages={self.max_pages}")
        extra = min(self.max_pages - len(lease.block_table), max(needed_pages - len(lease.block_table), int(grow_pages)))
        new_pages = self._alloc_pages(extra)
        lease.block_table.extend(new_pages)
        lease.writable_pages.extend(new_pages)
        return new_pages

    def apply_to_kv_cache(self, lease: PrefixLease, kv_cache: Any, *, start_page: int = 0) -> None:
        """Copy `lease.block_table[start_page:]` into `kv_cache.block_table` in-place (0 CUDA graph recaptures)."""
        import torch

        n = len(lease.block_table)
        s = max(0, int(start_page))
        if s >= n:
            return
        bt_cpu = torch.tensor(lease.block_table[s:n], dtype=torch.int32)
        kv_cache.block_table[s:n].copy_(bt_cpu, non_blocking=(kv_cache.dev.type == "cuda"))

    def commit(self, lease: PrefixLease, full_token_ids: list[int]) -> int:
        """
        Release `lease`. For non-ephemeral requests, commits every complete 16-token block
        from `full_token_ids` into the radix tree and returns partial/unused writable pages
        to `free_pages`. For ephemeral requests, returns all writable pages immediately.
        Returns the number of newly committed pages.
        """
        if lease.released:
            return 0
        lease.released = True
        self._active_leases.discard(id(lease))
        ts = self._tick()

        for nid in lease.pinned_node_ids:
            if nid in self._nodes:
                self._nodes[nid].pinned_refs = max(0, self._nodes[nid].pinned_refs - 1)
                self._nodes[nid].last_used_ts = ts

        if lease.ephemeral:
            for p in lease.writable_pages:
                self._active_writable.discard(p)
                self._free_pages.append(p)
            return 0

        ps = self.page_size
        n_full_pages = len(full_token_ids) // ps
        max_committable = min(n_full_pages, len(lease.block_table))
        cur_id = lease.pinned_node_ids[-1] if lease.pinned_node_ids else 0
        committed_new = 0
        used_writable: set[int] = set()

        for lp in range(lease.lcp_pages, max_committable):
            blk = tuple(full_token_ids[lp * ps : (lp + 1) * ps])
            phys = lease.block_table[lp]
            existing = self._nodes[cur_id].children.get(blk)
            if existing is not None:
                # Exact block already committed in tree; reuse existing node and free our duplicate page
                self._nodes[existing].last_used_ts = ts
                cur_id = existing
                continue
            nid = self._next_node_id
            self._next_node_id += 1
            node = _RadixNode(
                node_id=nid,
                parent_id=cur_id,
                block_key=blk,
                phys_page=phys,
                depth=self._nodes[cur_id].depth + 1,
                last_used_ts=ts,
                pinned_refs=0,
            )
            self._nodes[nid] = node
            self._nodes[cur_id].children[blk] = nid
            self._active_writable.discard(phys)
            used_writable.add(phys)
            cur_id = nid
            committed_new += 1

        # Return all uncommitted (partial tail or unused headroom) writable pages to free pool
        for p in lease.writable_pages:
            if p not in used_writable:
                self._active_writable.discard(p)
                self._free_pages.append(p)

        return committed_new

    def abort(self, lease: PrefixLease, valid_prefix_ids: list[int] | None = None) -> int:
        """Cleanly release a lease on client cancellation/error, optionally committing completed prefix pages."""
        if valid_prefix_ids:
            return self.commit(lease, valid_prefix_ids)
        if lease.released:
            return 0
        lease.released = True
        self._active_leases.discard(id(lease))
        for nid in lease.pinned_node_ids:
            if nid in self._nodes:
                self._nodes[nid].pinned_refs = max(0, self._nodes[nid].pinned_refs - 1)
        for p in lease.writable_pages:
            self._active_writable.discard(p)
            self._free_pages.append(p)
        return 0

    def verify_invariants(self) -> None:
        """Strict self-check asserting the Lean 4 Theorem 26 disjoint partition invariant."""
        free_list = list(self._free_pages)
        free_set = set(free_list)
        assert len(free_set) == len(free_list), "Duplicate page in free_pages!"

        committed_list = [n.phys_page for nid, n in self._nodes.items() if nid != 0]
        assert all(p is not None for p in committed_list)
        committed_set = set(committed_list)
        assert len(committed_set) == len(committed_list), "Duplicate physical page in radix tree!"

        active_set = set(self._active_writable)
        assert free_set.isdisjoint(committed_set), "free_pages overlaps committed radix nodes!"
        assert free_set.isdisjoint(active_set), "free_pages overlaps active writable pages!"
        assert committed_set.isdisjoint(active_set), "active writable pages overlaps committed radix nodes!"
        union = free_set | committed_set | active_set
        assert union == set(range(self.max_pages)), (
            f"Page conservation violated: accounted={len(union)}, expected={self.max_pages}"
        )

    def stats(self) -> dict[str, Any]:
        return {
            "max_pages": self.max_pages,
            "page_size": self.page_size,
            "free_pages": len(self._free_pages),
            "committed_pages": len(self._nodes) - 1,
            "active_writable_pages": len(self._active_writable),
            "max_cached_tokens": self._max_cached_depth_pages() * self.page_size,
            "total_acquires": self.total_acquires,
            "total_prefix_hits": self.total_prefix_hits,
            "total_ephemeral_bypasses": self.total_ephemeral_bypasses,
            "total_evictions": self.total_evictions,
        }

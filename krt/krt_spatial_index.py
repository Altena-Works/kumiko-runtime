"""
Kumiko Runtime (krt) v3 — Unified Spatial Index Engine (CUDA 2-Stage IVF + Optional OptiX RT Core)
==================================================================================================
Provides four validated spatial/filtered indexing workloads behind one clean API:
  A. `FilteredAnnIndex`     — Noesis-Halo Tier-4 external memory / Engram sidecar
                              (2-Stage IVF + 4x3D subspace + [t_min, t_max]/topic/belief filter + exact CUDA rerank)
  B. `PrefixIntervalIndex`  — Exact multi-tenant prefix/interval KV sharing (0% error)
  C. `MacroBlockKvPruner`   — Ultra-long context (ctx >= 128K-1M+) 2-stage full-128D hierarchical
                              KV page pruner with Double-Buffered Async Side-Stream swap
  D. `Spatial3DVlaIndex`    — Native 3D (x, y, z) radius query for point-cloud / VLA tokens (0% loss)

Optional OptiX 8/9 RT-Core Plugin (`krt_rt_index.{dll,so}`) is loaded dynamically ONLY when
`has_rt_cores == 1` and the plugin DLL is installed; otherwise everything runs seamlessly on the
portable CUDA backend across sm_80..sm_120 (including A100/H100/B200).
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from .krt_device import load_krt_cuda_lib, probe_device_profile
except ImportError:
    from krt_device import load_krt_cuda_lib, probe_device_profile

BELIEF_EMPTY = 0
BELIEF_ACTIVE = 1
BELIEF_SUPERSEDED = 2
BELIEF_REVOKED = 3

KRT_MACRO_PAGES = 16


class KrtItemMetaC(ctypes.Structure):
    _fields_ = [
        ("t_pos", ctypes.c_int64),
        ("topic_id", ctypes.c_uint32),
        ("belief_state", ctypes.c_uint32),
    ]


class KrtSpatialFilterC(ctypes.Structure):
    _fields_ = [
        ("t_min", ctypes.c_int64),
        ("t_max", ctypes.c_int64),
        ("topic_mask", ctypes.c_uint32),
        ("allow_superseded", ctypes.c_uint32),
        ("radius_sq", ctypes.c_float),
        ("reserved", ctypes.c_uint32),
    ]


def probe_rt_plugin_available(device_id: int = 0) -> dict[str, Any]:
    """Check whether GPU has RT Cores and whether optional `krt_rt_index.{dll,so}` plugin is installed."""
    prof = probe_device_profile(device_id)
    root = Path(__file__).resolve().parent.parent
    ext = ".dll" if os.name == "nt" else ".so"
    prefix = "" if os.name == "nt" else "lib"
    env_p = os.environ.get("KRT_RT_INDEX_PLUGIN")
    candidates = [Path(env_p)] if env_p else []
    candidates.append(root / "build" / f"{prefix}krt_rt_index{ext}")
    plugin_p = next((p for p in candidates if p.is_file()), None)
    return {
        "has_rt_cores": bool(prof["has_rt_cores"]),
        "plugin_path": str(plugin_p) if plugin_p else None,
        "active_backend": "optix_bvh" if (prof["has_rt_cores"] and plugin_p is not None) else "cuda_ivf_2stage",
    }


def make_item_meta_tensor(
    t_pos: np.ndarray,
    topic_id: np.ndarray,
    belief_state: np.ndarray,
    dev: torch.device,
) -> torch.Tensor:
    """Pack per-item metadata into a contiguous 16-byte-aligned GPU byte tensor matching `KrtItemMeta`."""
    n = int(t_pos.shape[0])
    dt = np.dtype([("t_pos", "<i8"), ("topic_id", "<u4"), ("belief_state", "<u4")], align=True)
    arr = np.empty((n,), dtype=dt)
    arr["t_pos"] = t_pos.astype(np.int64, copy=False)
    arr["topic_id"] = topic_id.astype(np.uint32, copy=False)
    arr["belief_state"] = belief_state.astype(np.uint32, copy=False)
    raw = np.frombuffer(arr.tobytes(), dtype=np.uint8).copy()
    return torch.from_numpy(raw).to(dev)


def make_spatial_filter_tensor(
    t_min: list[int] | np.ndarray,
    t_max: list[int] | np.ndarray,
    topic_mask: list[int] | np.ndarray | None = None,
    allow_superseded: list[int] | np.ndarray | None = None,
    radius_sq: list[float] | np.ndarray | None = None,
    dev: torch.device = torch.device("cuda:0"),
) -> torch.Tensor:
    """Pack query filters into a contiguous 32-byte-aligned GPU byte tensor matching `KrtSpatialFilter`."""
    q = len(t_min)
    dt = np.dtype(
        [
            ("t_min", "<i8"),
            ("t_max", "<i8"),
            ("topic_mask", "<u4"),
            ("allow_superseded", "<u4"),
            ("radius_sq", "<f4"),
            ("reserved", "<u4"),
        ],
        align=True,
    )
    arr = np.zeros((q,), dtype=dt)
    arr["t_min"] = np.asarray(t_min, dtype=np.int64)
    arr["t_max"] = np.asarray(t_max, dtype=np.int64)
    arr["topic_mask"] = np.asarray(topic_mask, dtype=np.uint32) if topic_mask is not None else np.uint32(0xFFFFFFFF)
    arr["allow_superseded"] = np.asarray(allow_superseded, dtype=np.uint32) if allow_superseded is not None else 0
    arr["radius_sq"] = np.asarray(radius_sq, dtype=np.float32) if radius_sq is not None else 0.0
    raw = np.frombuffer(arr.tobytes(), dtype=np.uint8).copy()
    return torch.from_numpy(raw).to(dev)


class FilteredAnnIndex:
    """
    Use Case A: Noesis-Halo Tier-4 External Memory / Engram Filtered ANN Sidecar.
    2-Stage GPU Cluster IVF + 4x3D multi-subspace + 1-pass metadata range filter + exact CUDA rerank.
    """

    def __init__(self, dev: torch.device, n_clusters: int = 256, k_means_iters: int = 6):
        self.dev = dev
        self.n_clusters = int(n_clusters)
        self.k_means_iters = int(k_means_iters)
        self.lib = load_krt_cuda_lib()
        self.side_stream = torch.cuda.Stream(device=dev)

        self.N = 0
        self.D = 0
        self.C = 0
        self.centroids_f16: torch.Tensor | None = None
        self.list_offsets: torch.Tensor | None = None
        self.list_item_ids: torch.Tensor | None = None
        self.list_vecs_f16: torch.Tensor | None = None
        self.list_meta: torch.Tensor | None = None
        self.subspaces_4x3d: torch.Tensor | None = None

    @torch.no_grad()
    def build(
        self,
        vecs_f16: torch.Tensor,
        meta_bytes: torch.Tensor | None = None,
        seed: int = 42,
    ) -> None:
        """Build spherical k-means IVF lists + 4x3D subspaces on GPU (amortized once on static bank)."""
        vecs = vecs_f16.to(self.dev, dtype=torch.float16).contiguous()
        N, D = vecs.shape
        C = min(self.n_clusters, max(1, N // 16))
        self.N, self.D, self.C = int(N), int(D), int(C)

        gen = torch.Generator(device=self.dev)
        gen.manual_seed(seed)
        init_idx = torch.randperm(N, generator=gen, device=self.dev)[:C]
        cents = vecs[init_idx].float()
        cents = torch.nn.functional.normalize(cents, dim=-1)

        # Fast mini-batch spherical k-means on GPU (strictly bounded memory)
        sample_n = min(N, max(C * 64, 32768))
        sample_idx = torch.randperm(N, generator=gen, device=self.dev)[:sample_n]
        samp = vecs[sample_idx].float()
        for _ in range(self.k_means_iters):
            assign = torch.matmul(samp, cents.t()).argmax(dim=-1)
            new_c = torch.zeros_like(cents)
            new_c.index_add_(0, assign, samp)
            counts = torch.bincount(assign, minlength=C).float().unsqueeze(-1)
            keep = counts.squeeze(-1) > 0
            new_c[keep] = torch.nn.functional.normalize(new_c[keep], dim=-1)
            new_c[~keep] = cents[~keep]
            cents = new_c

        self.centroids_f16 = cents.to(torch.float16).contiguous()

        # Assign all N items in chunks to bound peak VRAM
        assign_all = torch.empty((N,), device=self.dev, dtype=torch.int64)
        chunk = 32768
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            assign_all[s:e] = torch.matmul(vecs[s:e], self.centroids_f16.t()).argmax(dim=-1)

        order = torch.argsort(assign_all, stable=True)
        counts = torch.bincount(assign_all, minlength=C).to(torch.int32)
        offsets = torch.zeros((C + 1,), device=self.dev, dtype=torch.int32)
        offsets[1:] = torch.cumsum(counts, dim=0, dtype=torch.int32)

        self.list_offsets = offsets.contiguous()
        self.list_item_ids = order.to(torch.int32).contiguous()
        self.list_vecs_f16 = vecs[order].contiguous()
        if meta_bytes is not None:
            meta_u8 = meta_bytes.to(self.dev).view(N, 16)
            self.list_meta = meta_u8[order].contiguous().view(-1)
        else:
            self.list_meta = None

        # Precompute 4x3D (=12D) Hadamard subspaces (ready for optional OptiX plugin!)
        self.subspaces_4x3d = torch.empty((N, 4, 3), device=self.dev, dtype=torch.float32)
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        self.lib.launch_krt_idx_project_4x3d_f16(
            self.list_vecs_f16.data_ptr(), self.subspaces_4x3d.data_ptr(), N, D, stream,
        )

    @torch.no_grad()
    def query(
        self,
        queries_f16: torch.Tensor,
        top_k: int = 64,
        nprobe: int = 16,
        filters_bytes: torch.Tensor | None = None,
        use_side_stream: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched multi-query filtered ANN -> `(out_ids [Q, K], out_scores [Q, K], out_cnt [Q])`."""
        assert self.centroids_f16 is not None, "Call build() first"
        q_t = queries_f16.to(self.dev, dtype=torch.float16).contiguous()
        Q, D = q_t.shape
        assert D == self.D
        nprobe_eff = min(int(nprobe), self.C)
        k_eff = min(int(top_k), 64)

        probe_scratch = torch.empty((Q, nprobe_eff), device=self.dev, dtype=torch.int32)
        out_ids = torch.full((Q, k_eff), -1, device=self.dev, dtype=torch.int32)
        out_scores = torch.full((Q, k_eff), -1e30, device=self.dev, dtype=torch.float32)
        out_cnt = torch.zeros((Q,), device=self.dev, dtype=torch.int32)

        flt_ptr = 0
        if filters_bytes is not None:
            flt_t = filters_bytes.to(self.dev).contiguous()
            flt_ptr = flt_t.data_ptr()

        st_obj = self.side_stream if use_side_stream else torch.cuda.current_stream(self.dev)
        self.lib.launch_krt_idx_ivf_query(
            q_t.data_ptr(),
            flt_ptr,
            self.centroids_f16.data_ptr(),
            probe_scratch.data_ptr(),
            self.list_offsets.data_ptr(),
            self.list_item_ids.data_ptr(),
            self.list_vecs_f16.data_ptr(),
            self.list_meta.data_ptr() if self.list_meta is not None else 0,
            out_ids.data_ptr(),
            out_scores.data_ptr(),
            out_cnt.data_ptr(),
            Q, self.C, D, nprobe_eff, k_eff, st_obj.cuda_stream,
        )
        return out_ids, out_scores, out_cnt


class PrefixIntervalIndex:
    """Use Case B: Exact Multi-Tenant Prefix / Interval KV Sharing Index (0% approximation error)."""

    def __init__(self, dev: torch.device):
        self.dev = dev
        self.lib = load_krt_cuda_lib()
        self.sorted_hashes: torch.Tensor | None = None
        self.entry_lens: torch.Tensor | None = None
        self.entry_blocks: torch.Tensor | None = None
        self.entry_tenants: torch.Tensor | None = None
        self.N = 0

    def build(
        self,
        hashes_u64: np.ndarray,
        prefix_lens: np.ndarray,
        block_ids: np.ndarray,
        tenant_ids: np.ndarray,
    ) -> None:
        h = np.asarray(hashes_u64, dtype=np.uint64)
        order = np.argsort(h, kind="mergesort")
        self.N = int(h.shape[0])
        # Store raw uint64 bits in int64 tensor for CUDA uint64_t* pointer compatibility
        self.sorted_hashes = torch.from_numpy(h[order].view(np.int64).copy()).to(self.dev)
        self.entry_lens = torch.from_numpy(np.asarray(prefix_lens, dtype=np.int32)[order].copy()).to(self.dev)
        self.entry_blocks = torch.from_numpy(np.asarray(block_ids, dtype=np.int32)[order].copy()).to(self.dev)
        self.entry_tenants = torch.from_numpy(np.asarray(tenant_ids, dtype=np.int32)[order].copy()).to(self.dev)

    @torch.no_grad()
    def query(
        self,
        q_hashes_u64: np.ndarray,
        q_min_lens: np.ndarray,
        q_max_lens: np.ndarray,
        q_tenants: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.sorted_hashes is not None
        Q = int(q_hashes_u64.shape[0])
        qh = torch.from_numpy(np.asarray(q_hashes_u64, dtype=np.uint64).view(np.int64).copy()).to(self.dev)
        qlo = torch.from_numpy(np.asarray(q_min_lens, dtype=np.int32).copy()).to(self.dev)
        qhi = torch.from_numpy(np.asarray(q_max_lens, dtype=np.int32).copy()).to(self.dev)
        qten = torch.from_numpy(np.asarray(q_tenants, dtype=np.int32).copy()).to(self.dev)
        out_blk = torch.full((Q,), -1, device=self.dev, dtype=torch.int32)
        out_len = torch.zeros((Q,), device=self.dev, dtype=torch.int32)
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        self.lib.launch_krt_idx_prefix_interval_match(
            self.sorted_hashes.data_ptr(), self.entry_lens.data_ptr(),
            self.entry_blocks.data_ptr(), self.entry_tenants.data_ptr(),
            qh.data_ptr(), qlo.data_ptr(), qhi.data_ptr(), qten.data_ptr(),
            out_blk.data_ptr(), out_len.data_ptr(), self.N, Q, stream,
        )
        return out_blk, out_len


class MacroBlockKvPruner:
    """
    Use Case C: Ultra-Long Context (ctx >= 128K-1M+) 2-Stage Full-128D Hierarchical
    Macro-Block KV Page Pruner + Double-Buffered Async Side-Stream Swap (0 CUDA Graph recaptures!).
    """

    def __init__(
        self,
        max_pages: int,
        n_kv_heads: int,
        head_dim: int,
        topk_pages: int,
        dev: torch.device,
        top_macros: int = 32,
        sink_pages: int = 2,
        recent_pages: int = 64,
    ):
        self.max_pages = int(max_pages)
        self.max_macros = (self.max_pages + KRT_MACRO_PAGES - 1) // KRT_MACRO_PAGES
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.topk_pages = int(topk_pages)
        self.top_macros = int(top_macros)
        self.sink_pages = int(sink_pages)
        self.recent_pages = int(recent_pages)
        self.dev = dev
        self.lib = load_krt_cuda_lib()
        self.side_stream = torch.cuda.Stream(device=dev)

        self.macro_centroids = torch.zeros((self.max_macros, n_kv_heads, head_dim), device=dev, dtype=torch.float16)
        self.macro_scores = torch.empty((n_kv_heads, max(1, self.max_macros)), device=dev, dtype=torch.float32)
        self.sel_macros = torch.empty((n_kv_heads, top_macros), device=dev, dtype=torch.int32)
        self.cand_scores = torch.empty((n_kv_heads, top_macros * KRT_MACRO_PAGES), device=dev, dtype=torch.float32)
        self.cand_lps = torch.empty((n_kv_heads, top_macros * KRT_MACRO_PAGES), device=dev, dtype=torch.int32)

        # Double-buffered device candidate tables [2, n_kv_heads, topk_pages] + atomic active_buf_idx [1]
        self.cand_pages_dbl = torch.zeros((2, n_kv_heads, topk_pages), device=dev, dtype=torch.int32)
        self.cand_n_dbl = torch.zeros((2, n_kv_heads), device=dev, dtype=torch.int32)
        self.active_buf_idx = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._host_active_buf = 0

    @torch.no_grad()
    def rebuild_macro_centroids(
        self,
        page_centroids: torch.Tensor,
        block_table: torch.Tensor,
        n_pages: int,
        use_side_stream: bool = False,
    ) -> None:
        st = self.side_stream if use_side_stream else torch.cuda.current_stream(self.dev)
        self.lib.launch_krt_build_macro_centroids(
            page_centroids.data_ptr(), block_table.data_ptr(), self.macro_centroids.data_ptr(),
            int(n_pages), self.n_kv_heads, self.head_dim, st.cuda_stream,
        )

    @torch.no_grad()
    def prune_and_swap(
        self,
        q_bf16: torch.Tensor,
        page_centroids: torch.Tensor,
        page_aabbs: torch.Tensor | None,
        block_table: torch.Tensor,
        cur_len_gpu: torch.Tensor,
        n_q_heads: int,
        sliding_window: int = 0,
        use_side_stream: bool = False,
    ) -> int:
        """Write updated active page list into inactive buffer `(active ^ 1) & 1` and atomically swap."""
        write_buf = (self._host_active_buf ^ 1) & 1
        st = self.side_stream if use_side_stream else torch.cuda.current_stream(self.dev)
        self.lib.launch_krt_sparse_kv_prune_2stage_128d(
            q_bf16.data_ptr(),
            self.macro_centroids.data_ptr(),
            page_centroids.data_ptr(),
            page_aabbs.data_ptr() if page_aabbs is not None else 0,
            block_table.data_ptr(),
            cur_len_gpu.data_ptr(),
            self.macro_scores.data_ptr(),
            self.sel_macros.data_ptr(),
            self.cand_scores.data_ptr(),
            self.cand_lps.data_ptr(),
            self.cand_pages_dbl[write_buf].data_ptr(),
            self.cand_n_dbl[write_buf].data_ptr(),
            int(n_q_heads),
            self.n_kv_heads,
            self.head_dim,
            int(sliding_window),
            self.sink_pages,
            self.recent_pages,
            self.topk_pages,
            self.top_macros,
            st.cuda_stream,
        )
        self.lib.launch_krt_double_buf_swap(self.active_buf_idx.data_ptr(), st.cuda_stream)
        self._host_active_buf = write_buf
        return write_buf


class Spatial3DVlaIndex:
    """Use Case D: Native 3D / VLA Spatial Radius Token Selection (0% projection loss)."""

    def __init__(self, dev: torch.device):
        self.dev = dev
        self.lib = load_krt_cuda_lib()

    @torch.no_grad()
    def radius_query(
        self,
        points_xyz: torch.Tensor,
        queries_xyz: torch.Tensor,
        radii: torch.Tensor,
        max_hits: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pts = points_xyz.to(self.dev, dtype=torch.float32).contiguous()
        qs = queries_xyz.to(self.dev, dtype=torch.float32).contiguous()
        r2 = (radii.to(self.dev, dtype=torch.float32) ** 2).contiguous()
        N = int(pts.shape[0])
        Q = int(qs.shape[0])
        out_ids = torch.full((Q, int(max_hits)), -1, device=self.dev, dtype=torch.int32)
        out_cnt = torch.zeros((Q,), device=self.dev, dtype=torch.int32)
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        self.lib.launch_krt_spatial_3d_radius_query(
            pts.data_ptr(), qs.data_ptr(), r2.data_ptr(),
            out_ids.data_ptr(), out_cnt.data_ptr(), N, Q, int(max_hits), stream,
        )
        return out_ids, out_cnt

"""
Kumiko Runtime (krt) v2 — Option 1 Full O(T) Paged KV Cache (BF16 / FP8 / INT8 / Q4)
===================================================================================
Retains 100% of prompt & generated KV tokens (strict O(T), zero eviction) inside
fixed 16-token pages, with 2x-3.6x VRAM reduction via FP8 E4M3 / INT8 / Q4_0
quantization and optional per-page Key Centroid + 3D AABB metadata for ultra-long
context (ctx >= 32K) sparse KV page pruning.
"""
from __future__ import annotations

import torch

try:
    from .krt_device import KrtLayerKvDescC
except ImportError:
    from krt_device import KrtLayerKvDescC

KRT_PAGE_SIZE = 16

KV_BF16 = 0
KV_FP8 = 1
KV_INT8 = 2
KV_Q4 = 3

KV_DTYPE_MAP = {
    "bf16": KV_BF16,
    "fp8": KV_FP8,
    "fp8_e4m3": KV_FP8,
    "int8": KV_INT8,
    "q4": KV_Q4,
    "q4_0": KV_Q4,
}


class PagedKvCache:
    """Full O(T) Paged KV pool for Kumiko Runtime v2 (zero dense attention mask)."""

    def __init__(
        self,
        n_layers: int,
        n_kv_heads: int,
        max_seq: int,
        head_dim: int,
        dev: torch.device,
        kv_dtype: str = "fp8",
        enable_sparse_meta: bool = False,
    ):
        if kv_dtype not in KV_DTYPE_MAP:
            raise ValueError(f"Unsupported kv_dtype={kv_dtype!r}; expected one of {sorted(KV_DTYPE_MAP)}")
        self.n_layers = int(n_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.max_seq = int(max_seq)
        self.head_dim = int(head_dim)
        self.dev = dev
        self.kv_dtype_name = kv_dtype
        self.kv_dtype_id = KV_DTYPE_MAP[kv_dtype]
        self.max_pages = (self.max_seq + KRT_PAGE_SIZE - 1) // KRT_PAGE_SIZE
        self.enable_sparse_meta = bool(enable_sparse_meta)

        self.k_pools: list[torch.Tensor] = []
        self.v_pools: list[torch.Tensor] = []
        self.k_scales: list[torch.Tensor | None] = []
        self.v_scales: list[torch.Tensor | None] = []
        self.page_centroids: list[torch.Tensor | None] = []
        self.page_aabbs: list[torch.Tensor | None] = []

        for _ in range(self.n_layers):
            if self.kv_dtype_id == KV_BF16:
                self.k_pools.append(torch.zeros((self.max_pages, n_kv_heads, KRT_PAGE_SIZE, head_dim), device=dev, dtype=torch.bfloat16))
                self.v_pools.append(torch.zeros((self.max_pages, n_kv_heads, KRT_PAGE_SIZE, head_dim), device=dev, dtype=torch.bfloat16))
                self.k_scales.append(None)
                self.v_scales.append(None)
            elif self.kv_dtype_id == KV_FP8:
                self.k_pools.append(torch.zeros((self.max_pages, n_kv_heads, KRT_PAGE_SIZE, head_dim), device=dev, dtype=torch.uint8))
                self.v_pools.append(torch.zeros((self.max_pages, n_kv_heads, KRT_PAGE_SIZE, head_dim), device=dev, dtype=torch.uint8))
                self.k_scales.append(torch.ones((self.max_pages, n_kv_heads, KRT_PAGE_SIZE), device=dev, dtype=torch.float16))
                self.v_scales.append(torch.ones((self.max_pages, n_kv_heads, KRT_PAGE_SIZE), device=dev, dtype=torch.float16))
            elif self.kv_dtype_id == KV_INT8:
                self.k_pools.append(torch.zeros((self.max_pages, n_kv_heads, KRT_PAGE_SIZE, head_dim), device=dev, dtype=torch.int8))
                self.v_pools.append(torch.zeros((self.max_pages, n_kv_heads, KRT_PAGE_SIZE, head_dim), device=dev, dtype=torch.int8))
                self.k_scales.append(torch.ones((self.max_pages, n_kv_heads, KRT_PAGE_SIZE), device=dev, dtype=torch.float16))
                self.v_scales.append(torch.ones((self.max_pages, n_kv_heads, KRT_PAGE_SIZE), device=dev, dtype=torch.float16))
            else:
                # Q4_0 group-32: head_dim/2 bytes + (head_dim/32) x 2 FP16 (scale, min)
                assert head_dim % 32 == 0
                n_grp = head_dim // 32
                self.k_pools.append(torch.zeros((self.max_pages, n_kv_heads, KRT_PAGE_SIZE, head_dim // 2), device=dev, dtype=torch.uint8))
                self.v_pools.append(torch.zeros((self.max_pages, n_kv_heads, KRT_PAGE_SIZE, head_dim // 2), device=dev, dtype=torch.uint8))
                self.k_scales.append(torch.zeros((self.max_pages, n_kv_heads, KRT_PAGE_SIZE, n_grp, 2), device=dev, dtype=torch.float16))
                self.v_scales.append(torch.zeros((self.max_pages, n_kv_heads, KRT_PAGE_SIZE, n_grp, 2), device=dev, dtype=torch.float16))

            if self.enable_sparse_meta:
                self.page_centroids.append(torch.zeros((self.max_pages, n_kv_heads, head_dim), device=dev, dtype=torch.float16))
                self.page_aabbs.append(torch.zeros((self.max_pages, n_kv_heads, 6), device=dev, dtype=torch.float32))
            else:
                self.page_centroids.append(None)
                self.page_aabbs.append(None)

        # Identity logical->physical page table (supports zero-copy remapping / prefix sharing)
        self.block_table = torch.arange(self.max_pages, device=dev, dtype=torch.int32)
        # Single 2-int GPU buffer + 32-slot pinned host ring for race-free 8B async pos/len updates!
        self.pos_len_gpu = torch.tensor([0, 1], device=dev, dtype=torch.int32)
        pos_ring = torch.zeros((32, 2), dtype=torch.int32)
        self.pos_len_ring = pos_ring.pin_memory() if dev.type == "cuda" else pos_ring
        self._pos_ring_idx = 0
        self.pos_gpu = self.pos_len_gpu[0:1]
        self.cur_len_gpu = self.pos_len_gpu[1:2]
        self.seen_len = 0

    def set_pos_len_async(self, pos: int, cur_len: int) -> None:
        slot = self._pos_ring_idx
        self._pos_ring_idx = (slot + 1) & 31
        self.pos_len_ring[slot, 0] = pos
        self.pos_len_ring[slot, 1] = cur_len
        self.pos_len_gpu.copy_(self.pos_len_ring[slot], non_blocking=True)

    def reset(self) -> None:
        self.seen_len = 0
        self.set_pos_len_async(0, 1)

    def vram_bytes(self) -> int:
        tot = 0
        for lst in (self.k_pools, self.v_pools, self.k_scales, self.v_scales, self.page_centroids, self.page_aabbs):
            for t in lst:
                if t is not None:
                    tot += t.numel() * t.element_size()
        return tot

    @staticmethod
    def bytes_per_page(
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        kv_dtype: str = "fp8",
        enable_sparse_meta: bool = False,
    ) -> int:
        if kv_dtype not in KV_DTYPE_MAP:
            raise ValueError(f"Unsupported kv_dtype={kv_dtype!r}; expected one of {sorted(KV_DTYPE_MAP)}")
        dtype_id = KV_DTYPE_MAP[kv_dtype]
        per_layer = 0
        if dtype_id == KV_BF16:
            per_layer += 2 * n_kv_heads * KRT_PAGE_SIZE * head_dim * 2
        elif dtype_id in (KV_FP8, KV_INT8):
            per_layer += 2 * n_kv_heads * KRT_PAGE_SIZE * head_dim * 1
            per_layer += 2 * n_kv_heads * KRT_PAGE_SIZE * 2
        else:
            assert head_dim % 32 == 0
            n_grp = head_dim // 32
            per_layer += 2 * n_kv_heads * KRT_PAGE_SIZE * (head_dim // 2) * 1
            per_layer += 2 * n_kv_heads * KRT_PAGE_SIZE * n_grp * 2 * 2
        if enable_sparse_meta:
            per_layer += n_kv_heads * head_dim * 2
            per_layer += n_kv_heads * 6 * 4
        return int(n_layers) * per_layer

    @classmethod
    def estimate_vram_bytes(
        cls,
        n_layers: int,
        n_kv_heads: int,
        max_seq: int,
        head_dim: int,
        kv_dtype: str = "fp8",
        enable_sparse_meta: bool = False,
    ) -> int:
        max_pages = (int(max_seq) + KRT_PAGE_SIZE - 1) // KRT_PAGE_SIZE
        return max_pages * cls.bytes_per_page(
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            kv_dtype=kv_dtype,
            enable_sparse_meta=enable_sparse_meta,
        )

    @classmethod
    def max_seq_for_vram_budget(
        cls,
        budget_bytes: int,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        kv_dtype: str = "fp8",
        enable_sparse_meta: bool = False,
        min_seq: int = 128,
    ) -> int:
        bpp = cls.bytes_per_page(
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            kv_dtype=kv_dtype,
            enable_sparse_meta=enable_sparse_meta,
        )
        if bpp <= 0 or budget_bytes <= 0:
            return max(KRT_PAGE_SIZE, (int(min_seq) // KRT_PAGE_SIZE) * KRT_PAGE_SIZE)
        pages = int(budget_bytes) // bpp
        min_pages = max(1, (int(min_seq) + KRT_PAGE_SIZE - 1) // KRT_PAGE_SIZE)
        return max(min_pages, pages) * KRT_PAGE_SIZE

    def make_layer_desc(self, layer_idx: int) -> KrtLayerKvDescC:
        ks = self.k_scales[layer_idx]
        vs = self.v_scales[layer_idx]
        pc = self.page_centroids[layer_idx]
        pa = self.page_aabbs[layer_idx]
        return KrtLayerKvDescC(
            k_pool=self.k_pools[layer_idx].data_ptr(),
            v_pool=self.v_pools[layer_idx].data_ptr(),
            k_scales=ks.data_ptr() if ks is not None else 0,
            v_scales=vs.data_ptr() if vs is not None else 0,
            page_centroids=pc.data_ptr() if pc is not None else 0,
            page_aabbs=pa.data_ptr() if pa is not None else 0,
            kv_dtype=self.kv_dtype_id,
            max_pages=self.max_pages,
            slot_log_mult=0,
        )

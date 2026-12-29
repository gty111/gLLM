"""Encoded media rows in cache-arena pages.

An item of ``n`` rows occupies ``ceil(n / rows_per_page)`` pages in any order;
row ``j`` lives at row ``j % rows_per_page`` of page ``pages[j // rows_per_page]``.
The pages are those the KV cache uses too. The local vision tower or an encoder
service writes them, and prefill reads the rows in place.
"""

from __future__ import annotations

from typing import Tuple

import torch

from gllm.runtime.cache_arena import CacheLayout, CacheTensorLayout

MM_EMBED = "mm_embed"


def rows_per_page(page_bytes: int, feat_dim: int, dtype: torch.dtype) -> int:
    row_bytes = feat_dim * torch.empty((), dtype=dtype).element_size()
    return max(1, page_bytes // row_bytes)


def embed_layout(name: str, feat_dim: int, dtype: torch.dtype, rows: int) -> CacheLayout:
    return CacheLayout(
        name, (CacheTensorLayout("rows", dtype, (rows, feat_dim)),)
    )


class PagedRows:
    """A seq's visual rows read in place from arena pages.

    Slicing gathers just the requested rows (one indexing kernel); nothing is
    copied out of the pages ahead of time.
    """

    def __init__(self, pool: torch.Tensor, page: torch.Tensor, off: torch.Tensor):
        self.pool = pool  # [num_pages, rows_per_page, feat_dim]
        self.page = page
        self.off = off

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.page.numel(), self.pool.shape[-1])

    def __len__(self) -> int:
        return self.page.numel()

    def prefix(self, rows: int) -> "PagedRows":
        return PagedRows(self.pool, self.page[:rows], self.off[:rows])

    def __getitem__(self, key):
        rows, rest = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        out = self.pool[self.page[rows], self.off[rows]]
        return out[(slice(None),) + rest] if rest else out

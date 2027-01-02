"""Device-side derivation of per-token forward metadata.

The host stages only per-row facts -- cached context length, query length,
the row's first token offset, and the row of the persistent device page table
holding its pages. Ordinary and speculative (MTP / DSpark) inputs share this
row layout; the speculative paths also carry their anchor token, mrope delta
and SSM resume column in it. Everything per token (positions, KV slot ids) and the
batch's block table are derived here in one launch, so host preparation cost
is O(rows) instead of O(tokens + pages).
"""

from enum import IntEnum

import torch
import triton
import triton.language as tl

class RowField(IntEnum):
    """Columns of the staged per-row metadata (one int64 row per batch row)."""

    CTX = 0           # cached tokens before this step's query
    QLEN = 1          # this step's query tokens
    START = 2         # offset of the row's first token in the packed token arrays
    TABLE = 3         # row of the persistent device page table
    PAGES = 4         # valid entries of that row (the block table is zero past it)
    X1 = 5            # speculative rows: first query token (verify column 0 / draft input)
    DELTA = 6         # speculative rows: mrope position delta
    NUM_ACCEPTED = 7  # verify rows: tokens kept of the request's last window


ROW_W = len(RowField)

_BLOCK = 128


@triton.jit
def _derive_kernel(
    meta_ptr,
    pt_ptr,
    pt_stride,
    positions_ptr,
    slot_ptr,
    seq_lens_ptr,
    bt_ptr,
    bt_stride,
    cols,
    page_size,
    ctx_offset,
    uniform_qlen,
    W: tl.constexpr,
    CTX: tl.constexpr,
    QLEN: tl.constexpr,
    START: tl.constexpr,
    TABLE: tl.constexpr,
    PAGES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    meta = meta_ptr + row * W
    ctx = tl.load(meta + CTX) + ctx_offset
    uniform = uniform_qlen > 0
    qlen = tl.where(uniform, uniform_qlen, tl.load(meta + QLEN))
    start = tl.where(uniform, row.to(tl.int64) * uniform_qlen, tl.load(meta + START))
    table_row = tl.load(meta + TABLE)
    num_pages = tl.load(meta + PAGES)
    offs = chunk * BLOCK + tl.arange(0, BLOCK)

    tmask = offs < qlen
    pos = (ctx + offs).to(tl.int64)
    page = tl.load(pt_ptr + table_row * pt_stride + pos // page_size, mask=tmask, other=0)
    tl.store(positions_ptr + start + offs, pos, mask=tmask)
    tl.store(slot_ptr + start + offs, page.to(tl.int64) * page_size + pos % page_size, mask=tmask)

    cmask = offs < cols
    pages = tl.load(pt_ptr + table_row * pt_stride + offs, mask=cmask & (offs < num_pages), other=0)
    tl.store(bt_ptr + row * bt_stride + offs, pages, mask=cmask)

    if chunk == 0:
        tl.store(seq_lens_ptr + row, ctx + qlen)


def derive_token_metadata(
    meta: torch.Tensor,
    page_table: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    num_rows: int,
    max_query_len: int,
    cols: int,
    page_size: int,
    ctx_offset: int = 0,
    uniform_qlen: int = 0,
) -> None:
    """Write positions, slot mapping, seq lens and block table for ``num_rows``.

    ``meta`` is the device ``[num_rows, ROW_W]`` int64 row metadata
    (columns: :class:`RowField`). With
    ``uniform_qlen`` every row has that many query tokens packed at
    ``row * uniform_qlen`` (its QLEN / START columns are not read);
    ``ctx_offset`` is added to every row's context length.
    """
    if num_rows == 0:
        return
    if uniform_qlen:
        max_query_len = uniform_qlen
    chunks = max(triton.cdiv(max(max_query_len, 1), _BLOCK), triton.cdiv(max(cols, 1), _BLOCK))
    _derive_kernel[(num_rows, chunks)](
        meta,
        page_table,
        page_table.stride(0),
        positions,
        slot_mapping,
        seq_lens,
        block_table,
        block_table.stride(0),
        cols,
        page_size,
        ctx_offset,
        uniform_qlen,
        W=ROW_W,
        CTX=int(RowField.CTX),
        QLEN=int(RowField.QLEN),
        START=int(RowField.START),
        TABLE=int(RowField.TABLE),
        PAGES=int(RowField.PAGES),
        BLOCK=_BLOCK,
    )

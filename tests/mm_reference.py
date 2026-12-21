"""What a multimodal step's prefill rows embed, computed from the request
records: the reference for the media rows the engine core puts in a plan
(``BatchPlan::mm``), and how runner tests stage them."""
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from gllm.runtime.core_plan import (MASK_MEDIA, MASK_STRAY, MM_MISSING, MM_MTP, MM_STRAY,
                                     MM_WAITING, MmRows)


def mrope_segments(tokens, images, videos, **spec):
    """``(table, delta)``: the prompt's rotary segment table, ``[items,
    5]``, and offset, as the Rust front end computes them."""
    from gllm._offline_tokenizer import mrope_segments as native

    table, delta = native(list(tokens), [list(map(int, g)) for g in images],
                          [list(map(int, g)) for g in videos], **spec)
    return np.array(table, dtype=np.int64).reshape(-1, 5), delta


def span_positions(table: np.ndarray, start: int, end: int, *,
                   tokens_per_second: float = 1.0) -> np.ndarray:
    """``[3, end - start]`` rotary positions of tokens ``[start, end)`` from
    a prompt's segment table. Text after the last item, in the prompt or
    past it (output tokens computed again after a preemption), keeps that
    item's offset, which is the prompt's ``delta``."""
    idx = np.arange(start, end, dtype=np.int64)
    out = np.empty((3, end - start), dtype=np.int64)
    # Text: index plus the offset in force after the preceding item.
    shift = np.zeros(len(table) + 1, dtype=np.int64)
    bases = np.empty(len(table), dtype=np.int64)
    top, prev_end = -1, 0
    for k, (offset, t, h, w, video) in enumerate(table.tolist()):
        bases[k] = top + 1 + (offset - prev_end)
        t_top = int((t - 1) * tokens_per_second) if video else 0
        top = bases[k] + max(t_top, h - 1, w - 1)
        prev_end = offset + t * h * w
        shift[k + 1] = top + 1 - prev_end
    ends = table[:, 0] + table[:, 1] * table[:, 2] * table[:, 3]
    text = idx + shift[np.searchsorted(ends, idx, side="right")]
    out[:] = text
    # Media tokens: the item's base plus its grid indices.
    for k, (offset, t, h, w, video) in enumerate(table.tolist()):
        lo, hi = max(start, offset), min(end, offset + t * h * w)
        if lo >= hi:
            continue
        j = np.arange(lo - offset, hi - offset, dtype=np.int64)
        area = h * w
        ti = j // area
        if video:
            ti = (ti * tokens_per_second).astype(np.int64)
        else:
            ti = np.zeros_like(ti)
        cols = slice(lo - start, hi - start)
        out[0, cols] = bases[k] + ti
        out[1, cols] = bases[k] + (j % area) // w
        out[2, cols] = bases[k] + j % w
    return out


def paged(media, reads: Optional[Sequence[Sequence[int]]], first: int, count: int,
           per: int):
    """Slot (-1 when its item holds none) and row in the slot of
    placeholders ``[first, first + count)``."""
    slot = np.full(count, -1, dtype=np.int64)
    off = np.zeros(count, dtype=np.int64)
    for q in range(count):
        item, row = int(media.item_of[first + q]), int(media.row_of[first + q])
        slots = reads[item] if reads is not None and item < len(reads) else None
        if slots:
            slot[q], off[q] = slots[row // per], row % per
    return slot, off


def media_rows(seqs, rows, num_decodes: int, *, placeholders: List[int], mrope: bool,
               tokens_per_second: float, mtp: bool, reads: Dict[int, List[List[int]]],
               rows_per_slot: int, encodes: bool = False,
               ready: Optional[Dict[int, int]] = None):
    """``(MmRows, positions)`` of a step's ``rows`` (a ``StagedRows``) over
    ``seqs``; ``reads`` maps a request slot (``seq._core_req``) to the
    slots of each of its items, ``ready`` a disaggregated request's id to
    the prompt prefix its encoder supplied. ``(None, None)`` when the
    runner embeds every token from its id."""
    ready = ready or {}
    prefill = range(num_decodes, len(seqs))
    if not len(prefill) or (mrope and not encodes and all(
            getattr(seqs[i], "_media", None) is None for i in prefill)):
        return None, None
    positions = None
    if mrope:
        parts = []
        for i, seq in enumerate(seqs):
            start, end, _ = rows.span(i)
            table = getattr(seq, "mrope_table", None)
            if (i >= num_decodes and getattr(seq, "_media", None) is not None
                    and table is not None and len(table)):
                parts.append(span_positions(np.asarray(table), start, end,
                                            tokens_per_second=tokens_per_second))
            else:
                base = start + (int(rows.delta[i]) if i < num_decodes else 0)
                parts.append(np.broadcast_to(np.arange(base, base + end - start), (3, end - start)))
        positions = torch.from_numpy(np.ascontiguousarray(np.concatenate(parts, axis=1)))
    mask, visual, mtp_n = [], [], []
    slot, off, mtp_idx, mtp_slot, mtp_off = [], [], [], [], []
    for i in prefill:
        seq = seqs[i]
        start, end, ids = rows.span(i)
        media = getattr(seq, "_media", None)
        if media is None:
            mask.append(np.isin(np.asarray(ids), placeholders).astype(np.uint8) * MASK_STRAY)
            visual.append(0)
            mtp_n.append(-1)
            continue
        pmask = media.mask.numpy().astype(bool)
        n = pmask.shape[0]
        before = np.concatenate(([0], np.cumsum(pmask)))
        m = np.zeros(end - start, dtype=np.uint8)
        m[:max(0, min(end, n) - start)] = pmask[start:min(end, n)] * MASK_MEDIA
        mask.append(m)
        first = int(before[min(start, n)])
        count = int(before[min(end, n)]) - first
        visual.append(count)
        held = reads.get(getattr(seq, "_core_req", None))
        s, o = paged(media, held, first, count, rows_per_slot)
        slot.append(s)
        off.append(o)
        if not mtp:
            mtp_n.append(-1)
            continue
        lo, hi = min(start + 1, n), min(end + 1, n)
        if seq.seq_id in ready and hi > ready[seq.seq_id]:
            mtp_n.append(-2)
            continue
        first = int(before[lo])
        count = int(before[hi]) - first
        mtp_n.append(count)
        # Batch positions: the row's MTP input is its tokens one on.
        mtp_idx.append(int(rows.qsl[i]) + np.flatnonzero(pmask[lo:hi]))
        s, o = paged(media, held, first, count, rows_per_slot)
        mtp_slot.append(s)
        mtp_off.append(o)

    def cat(parts):
        return np.concatenate(parts).astype(np.int64) if parts else np.zeros(0, dtype=np.int64)

    mask = np.concatenate(mask) if mask else np.zeros(0, dtype=np.uint8)
    slot, mtp_slot, mtp_n = cat(slot), cat(mtp_slot), np.array(mtp_n, dtype=np.int64)
    flags = ((MM_WAITING if (mtp_n == -2).any() else 0)
             | (MM_MISSING if (slot < 0).any() or (mtp_slot < 0).any() else 0)
             | (MM_STRAY if (mask == MASK_STRAY).any() else 0)
             | (MM_MTP if (mtp_n != -1).any() else 0))
    mm = MmRows(mask, slot, cat(off), cat(mtp_idx), mtp_slot, cat(mtp_off),
                np.array(visual, dtype=np.int64), mtp_n, flags)
    return mm, positions


def runner_media_rows(runner, seqs, rows, num_decodes: int):
    """:func:`media_rows` as the engine core describes them for ``runner``
    (a stub multimodal runner whose plan reads are ``runner.plan_reads``)."""
    cfg = runner.mm_rows_config()
    ready = {sid: runner._disagg_ready_len(st) for sid, st in runner.disagg_embeds.items()}
    return media_rows(seqs, rows, num_decodes, placeholders=cfg[0], mrope=cfg[1],
                      tokens_per_second=cfg[2], mtp=cfg[3],
                      reads=getattr(runner, "plan_reads", {}),
                      rows_per_slot=runner._mm_rows_per_slot,
                      encodes=bool(runner._mm_encodes), ready=ready)


def assert_media_rows_equal(got: Optional[MmRows], want: Optional[MmRows]) -> None:
    assert (got is None) == (want is None), (got, want)
    if got is None:
        return
    for name in MmRows._fields:
        np.testing.assert_array_equal(np.asarray(getattr(got, name)),
                                      np.asarray(getattr(want, name)), err_msg=name)
    assert np.asarray(got.mask).dtype == np.uint8

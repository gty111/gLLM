"""Multimodal rotary positions of a prompt as a compact segment table.

A Qwen-VL prompt's ``[3, n]`` rotary positions are text runs, where all
three components equal ``token index + offset``, and media items, whose
components walk the item's ``(t, h, w)`` grid. Instead of materializing the
whole prompt's positions, a request keeps one row per media item:
``offset`` (first token), ``t``, ``h``, ``w`` (the merged grid) and
``video``; positions of any span follow from it. The front end computes
the same table for the prompts it expands.
"""

from typing import List, Sequence, Tuple

import numpy as np

SEGMENT_W = 5  # offset, t, h, w, video


def segments(
    tokens: Sequence[int],
    image_grids: Sequence[Sequence[int]],
    video_grids: Sequence[Sequence[int]],
    *,
    image_token_id: int,
    video_token_id: int,
    spatial_merge_size: int,
    tokens_per_second: float = 1.0,
    per_frame_video: bool = False,
) -> Tuple[np.ndarray, int]:
    """``(table, delta)`` for a prompt: the ``[items, SEGMENT_W]`` table and
    the rotary offset of the positions after the prompt.

    ``per_frame_video``: the prompt puts a timestamp before each temporal
    frame group of a video, so every group is an item of its own (``t`` 1)
    at its own placeholder run.

    Items are placed as the processor expands them: the next item is the
    earlier of the next image and the next video placeholder, and it spans
    ``t * h * w`` merged tokens from there.
    """
    tokens = list(tokens)
    if per_frame_video:
        video_grids = [[1, h, w] for t, h, w in video_grids for _ in range(int(t))]
    n = len(tokens)
    images = [p for p, tok in enumerate(tokens) if tok == image_token_id]
    videos = [p for p, tok in enumerate(tokens) if tok == video_token_id]
    rows: List[List[int]] = []
    image_index = video_index = 0
    st = 0
    top = -1  # the largest position so far
    for _ in range(len(image_grids) + len(video_grids)):
        ed_image = _next(images, st) if image_index < len(image_grids) else n + 1
        ed_video = _next(videos, st) if video_index < len(video_grids) else n + 1
        if ed_image < ed_video:
            t, h, w = image_grids[image_index]
            image_index += 1
            ed, video = ed_image, 0
        else:
            t, h, w = video_grids[video_index]
            video_index += 1
            ed, video = ed_video, 1
        t, h, w = int(t), int(h) // spatial_merge_size, int(w) // spatial_merge_size
        base = top + 1 + (ed - st)
        t_top = int((t - 1) * tokens_per_second) if video else 0
        top = base + max(t_top, h - 1, w - 1)
        rows.append([ed, t, h, w, video])
        st = ed + t * h * w
    if st < n:
        top += n - st
    table = np.array(rows, dtype=np.int64).reshape(-1, SEGMENT_W)
    return table, top + 1 - n


def _next(positions: List[int], start: int) -> int:
    """The first entry of the sorted ``positions`` at or after ``start``."""
    i = int(np.searchsorted(positions, start))
    if i == len(positions):
        raise ValueError(f"no media placeholder after token {start}")
    return positions[i]


def span_positions(
    table: np.ndarray, start: int, end: int, *, tokens_per_second: float = 1.0,
) -> np.ndarray:
    """``[3, end - start]`` positions of tokens ``[start, end)``.

    Text after the last item, in the prompt or past it (output tokens
    computed again after a preemption), keeps that item's offset, which is
    the prompt's ``delta``."""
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

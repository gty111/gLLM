"""A prompt's media items, as the engine core caches them.

Encoded media rows live in arena slots that the engine core claims per item
and shares between prompts showing the same item (keyed by its content
hash). A local encoder fills an item when a plan names it; a disaggregated
encoder fills it before admission. Either way, every prefill reads its rows
from the slots the plan names.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch


def media_key(digest) -> int:
    """The core's key for an item's content digest (``bytes``, or hex)."""
    if isinstance(digest, str):
        digest = bytes.fromhex(digest) if len(digest) % 2 == 0 else digest.encode()
    return int.from_bytes(bytes(digest)[:8], "big") & ((1 << 63) - 1)


@dataclass
class PromptMedia:
    """A prompt's media items in prompt order.

    ``mask`` marks the prompt's placeholder tokens; visual row ``k`` (the
    ``k``-th placeholder) is row ``row_of[k]`` of item ``item_of[k]``.
    ``encode[i]`` is how a local encoder produces item ``i``: an index into
    the prompt's media inputs in the model's embedding order, or ``None``
    for the whole prompt at once (a single item). Absent for items an
    outside encoder fills.
    """

    keys: List[int]
    rows: List[int]
    spans: List[Tuple[int, int]]
    mask: torch.Tensor
    item_of: np.ndarray
    row_of: np.ndarray
    # Placeholders before each prompt position: ``before[p]`` is the
    # ordinal of the first visual row at or after ``p``.
    before: np.ndarray
    encode: Optional[List[Optional[int]]] = None

    def core_items(self) -> List[Tuple[int, int, int, int]]:
        """``(key, rows, start, end)`` per item, for the engine core."""
        return [(k, r, s, e) for k, r, (s, e) in zip(self.keys, self.rows, self.spans)]

    def span_mask(self, start: int, end: int) -> torch.Tensor:
        """The placeholder mask of ``[start, end)``; past the prompt (outputs
        prefilled again) come text tokens."""
        mask = self.mask[start:end]
        if mask.numel() < end - start:
            mask = torch.cat((mask, torch.zeros(end - start - mask.numel(), dtype=mask.dtype)))
        return mask

    def visual_slice(self, start: int, end: int) -> Tuple[int, int]:
        """The visual rows ``[first, first + count)`` within ``[start, end)``."""
        n = self.mask.numel()
        first = int(self.before[min(start, n)])
        return first, int(self.before[min(end, n)]) - first

    def paged(self, reads: Sequence[Sequence[int]], first: int, count: int,
              rows_per_slot: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Slot and row-in-slot of visual rows ``[first, first + count)``
        from the slots each item holds (``reads``); ``None`` when one of them
        is not held."""
        items = self.item_of[first:first + count]
        rows = self.row_of[first:first + count]
        page = np.empty(count, dtype=np.int64)
        for i in np.unique(items):
            slots = reads[int(i)]
            if not slots:
                return None
            at = items == i
            page[at] = np.asarray(slots, dtype=np.int64)[rows[at] // rows_per_slot]
        return page, rows % rows_per_slot


def _layout(mask: torch.Tensor, positions_items: List[np.ndarray], keys: List[int],
            encode: Optional[List[Optional[int]]]) -> PromptMedia:
    """Build the layout from each item's placeholder positions."""
    order = sorted(range(len(positions_items)), key=lambda i: int(positions_items[i][0]))
    n_visual = int(mask.sum())
    item_of = np.empty(n_visual, dtype=np.int64)
    row_of = np.empty(n_visual, dtype=np.int64)
    before = np.zeros(mask.numel() + 1, dtype=np.int64)
    before[1:] = np.cumsum(mask.numpy())
    spans = []
    for new, old in enumerate(order):
        pos = positions_items[old]
        ordinals = before[pos]
        item_of[ordinals] = new
        row_of[ordinals] = np.arange(pos.size)
        spans.append((int(pos[0]), int(pos[-1]) + 1))
    return PromptMedia(
        keys=[keys[i] for i in order],
        rows=[int(positions_items[i].size) for i in order],
        spans=spans,
        mask=mask,
        item_of=item_of,
        row_of=row_of,
        before=before,
        encode=None if encode is None else [encode[i] for i in order],
    )


def local_media(token_ids: torch.Tensor, mask: torch.Tensor, modality_ids: dict,
                items: Optional[List[Tuple[str, int]]], digests: List[bytes],
                prompt_digest: bytes, *, prompt_order: bool = False) -> Optional[PromptMedia]:
    """Layout of a prompt a local encoder fills.

    ``items`` are the media inputs in the model's embedding order as
    ``(modality, cost)``; ``modality_ids`` maps a modality to its
    placeholder id. Within a modality, items take the placeholders in order,
    in proportion to their cost. ``digests`` are the items' content digests,
    in ``items`` order or, with ``prompt_order``, in prompt order. Without a
    per-item split (or when the costs do not divide the placeholders) the
    prompt's media are a single item keyed by ``prompt_digest``.
    """
    positions = np.flatnonzero(mask.numpy())
    if positions.size == 0:
        return None
    if items and len(digests) == len(items):
        ids = token_ids.numpy()[positions]
        per_item: List[Optional[np.ndarray]] = [None] * len(items)
        ok = True
        for modality, token in modality_ids.items():
            mine = [i for i, (m, _) in enumerate(items) if m == modality]
            pos = positions[ids == token]
            costs = [items[i][1] for i in mine]
            total = sum(costs)
            if not mine:
                ok = ok and pos.size == 0
                continue
            if pos.size == 0 or total % pos.size or any(c % (total // pos.size) for c in costs):
                ok = False
                break
            ratio = total // pos.size
            at = 0
            for i, cost in zip(mine, costs):
                per_item[i] = pos[at:at + cost // ratio]
                at += cost // ratio
        if ok and all(p is not None and p.size for p in per_item) and \
                sum(p.size for p in per_item) == positions.size:
            keys = [media_key(d) for d in digests]
            if prompt_order:
                order = sorted(range(len(items)), key=lambda i: int(per_item[i][0]))
                by_item = [0] * len(items)
                for k, i in enumerate(order):
                    by_item[i] = keys[k]
                keys = by_item
            return _layout(mask, per_item, keys, list(range(len(items))))
    return _layout(mask, [positions], [media_key(prompt_digest)], [None])


def remote_media(mask: torch.Tensor, spans: List[Tuple[int, int]],
                 digests: List) -> PromptMedia:
    """Layout of a prompt an outside encoder fills, item ``i`` spanning
    ``spans[i]`` (prompt order)."""
    m = mask.numpy()
    per_item = [start + np.flatnonzero(m[start:end]) for start, end in spans]
    return _layout(mask, per_item, [media_key(d) for d in digests], None)

"""A prompt's media items, as the engine core caches them.

Encoded media rows live in arena slots that the engine core claims per item
and shares between prompts showing the same item (keyed by its content
hash). A local encoder fills an item when a plan names it; a disaggregated
encoder fills it before admission. Either way, every prefill reads its rows
from the slots the plan names.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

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
    encode: Optional[List[Optional[int]]] = None

    @classmethod
    def from_core(cls, num_tokens: int, items, placeholders) -> "PromptMedia":
        """The layout the encoder-disaggregation control plane computed:
        ``items`` as :meth:`core_items` and ``placeholders`` as
        :meth:`core_placeholders` give them."""
        pos, item_of, row_of = placeholders
        mask = torch.zeros(num_tokens, dtype=torch.bool)
        mask[torch.as_tensor(pos, dtype=torch.long)] = True
        return cls(
            keys=[int(k) for k, _, _, _ in items],
            rows=[int(r) for _, r, _, _ in items],
            spans=[(int(s), int(e)) for _, _, s, e in items],
            mask=mask,
            item_of=np.asarray(item_of, dtype=np.int64),
            row_of=np.asarray(row_of, dtype=np.int64),
        )

    def core_items(self) -> List[Tuple[int, int, int, int]]:
        """``(key, rows, start, end)`` per item, for the engine core."""
        return [(k, r, s, e) for k, r, (s, e) in zip(self.keys, self.rows, self.spans)]

    def core_placeholders(self) -> Tuple[List[int], List[int], List[int]]:
        """Each placeholder's prompt position, item and row in the item,
        for the engine core."""
        return (np.flatnonzero(self.mask.numpy()).tolist(), self.item_of.tolist(),
                self.row_of.tolist())


def _layout(mask: torch.Tensor, positions_items: List[np.ndarray], keys: List[int],
            encode: Optional[List[Optional[int]]]) -> PromptMedia:
    """Build the layout from each item's placeholder positions."""
    order = sorted(range(len(positions_items)), key=lambda i: int(positions_items[i][0]))
    n_visual = int(mask.sum())
    item_of = np.empty(n_visual, dtype=np.int64)
    row_of = np.empty(n_visual, dtype=np.int64)
    # Ordinal of the first placeholder at or after each prompt position.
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

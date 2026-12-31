"""Media rows in arena slots, as a plan names them, for runner tests."""
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch


def media_key(digest: bytes) -> int:
    """The engine core's key for an item (``gllm_protocol::media``)."""
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


@dataclass
class PromptMedia:
    """A prompt's media items in prompt order: ``mask`` marks its
    placeholders, the ``k``-th of which is row ``row_of[k]`` of item
    ``item_of[k]``."""

    keys: List[int]
    rows: List[int]
    spans: List[Tuple[int, int]]
    mask: torch.Tensor
    item_of: np.ndarray
    row_of: np.ndarray

    def core_items(self):
        """``(key, rows, start, end)`` per item, for the engine core."""
        return [(k, r, s, e) for k, r, (s, e) in zip(self.keys, self.rows, self.spans)]

    def core_placeholders(self):
        """Each placeholder's prompt position, item and row in the item."""
        return (np.flatnonzero(self.mask.numpy()).tolist(), self.item_of.tolist(),
                self.row_of.tolist())


def remote_media(mask, spans, digests):
    """The layout an outside encoder fills, item ``i`` over ``spans[i]``
    (prompt order), as the disaggregation control plane computes it."""
    m = mask.numpy()
    items, pos, item_of, row_of = [], [], [], []
    for i, ((start, end), digest) in enumerate(zip(spans, digests)):
        at = (start + np.flatnonzero(m[start:end])).tolist()
        items.append((media_key(digest), len(at), at[0], at[-1] + 1))
        pos += at
        item_of += [i] * len(at)
        row_of += list(range(len(at)))
    return PromptMedia(
        keys=[k for k, _, _, _ in items], rows=[r for _, r, _, _ in items],
        spans=[(s, e) for _, _, s, e in items], mask=mask.bool(),
        item_of=np.asarray(item_of, dtype=np.int64), row_of=np.asarray(row_of, dtype=np.int64),
    )


def media_of(seq, spans):
    """Lay out ``seq``'s media as items over ``spans`` (prompt order)."""
    mask = torch.isin(torch.tensor(seq.token_ids), torch.tensor([126, 127]))
    seq._media = remote_media(mask, spans, [bytes([i + 1]) * 8 for i in range(len(spans))])
    seq.slot = seq.seq_id
    return seq._media


def place(runner, seq, features, slots=None):
    """Store each of ``seq``'s items' rows (``features``, in placeholder
    order) in slots and name them as the slots the plan reads
    (``runner.plan_reads``); ``slots`` per item, else consecutive from 0."""
    media = seq._media
    per = runner.media.rows_per_slot
    reads, at, nxt = [], 0, 0
    for i, rows in enumerate(media.rows):
        mine = slots[i] if slots is not None else list(range(nxt, nxt + -(-rows // per)))
        nxt = max(mine) + 1
        width = features.shape[1]
        padded = torch.zeros((rows, runner.media.pool.shape[-1]))
        padded[:, :width] = features[at:at + rows]
        runner.media._store_rows(padded, mine, rows)
        reads.append(mine)
        at += rows
    runner.plan_reads = {**getattr(runner, 'plan_reads', {}), seq.slot: reads}
    return reads

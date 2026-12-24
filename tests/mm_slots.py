"""Media rows in arena slots, as a plan names them, for runner tests."""
import torch

import numpy as np

from gllm.multimodal.media import PromptMedia, media_key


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
    per = runner._mm_rows_per_slot
    reads, at, nxt = [], 0, 0
    for i, rows in enumerate(media.rows):
        mine = slots[i] if slots is not None else list(range(nxt, nxt + -(-rows // per)))
        nxt = max(mine) + 1
        width = features.shape[1]
        padded = torch.zeros((rows, runner._mm_pool.shape[-1]))
        padded[:, :width] = features[at:at + rows]
        runner._mm_store_rows(padded, mine, rows)
        reads.append(mine)
        at += rows
    runner.plan_reads = {**getattr(runner, 'plan_reads', {}), seq.slot: reads}
    return reads

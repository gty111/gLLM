"""Media rows in arena slots, as a plan names them, for runner tests."""
import torch

from gllm.multimodal.media import remote_media


def media_of(seq, spans):
    """Lay out ``seq``'s media as items over ``spans`` (prompt order)."""
    mask = torch.isin(torch.tensor(seq.token_ids), torch.tensor([126, 127]))
    seq._media = remote_media(mask, spans, [bytes([i + 1]) * 8 for i in range(len(spans))])
    seq._core_req = seq.seq_id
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
    runner.plan_reads = {**getattr(runner, 'plan_reads', {}), seq._core_req: reads}
    return reads

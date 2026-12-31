"""Staged rows for tests that describe a step through request records."""
from types import SimpleNamespace

import numpy as np
import torch


def staged(seqs, num_decodes=0, runner=None):
    """``num_decodes`` and ``rows`` for the multimodal prep, as the engine
    core would stage each record's ``computed_token_num`` /
    ``to_compute_token_num`` span; the leading ``num_decodes`` rows decode.
    With a multimodal ``runner``, the rows carry the media rows the core
    would describe (``mm_reference.runner_media_rows``)."""
    from gllm.runtime.input_data import StagedRows

    ctx = np.array([s.computed_token_num for s in seqs], dtype=np.int64)
    qlen = np.array([s.to_compute_token_num for s in seqs], dtype=np.int64)
    ids, samples, nxt = [], [], []
    for i, (s, c, n) in enumerate(zip(seqs, ctx.tolist(), qlen.tolist())):
        end = c + n
        ids.extend(s.token_ids[c:end])
        finishes = i < num_decodes or end >= s.prompt_len
        samples.append(int(finishes))
        nxt.append(-1 if finishes else s.token_ids[end])
    qsl = torch.tensor([0, *np.cumsum(qlen).tolist()])
    delta = np.array([int(getattr(s, "mrope_delta", 0) or 0) for s in seqs], dtype=np.int64)
    rows = StagedRows(ctx, qlen, torch.tensor(ids, dtype=torch.long), qsl,
                      np.array(samples), np.array(nxt), delta)
    if runner is not None:
        from mm_reference import runner_media_rows

        mm, positions = runner_media_rows(runner, seqs, rows, num_decodes)
        # Encoded once, by the step whose plan names them.
        rows = rows._replace(mm=mm, positions=positions, encodes=runner.encodes)
        runner.encodes = ()
    return {"num_decodes": num_decodes, "rows": rows}


def embed(runner, seqs, num_decodes=0):
    """What the forward of the step embeds, and its rotary positions."""
    step = staged(seqs, num_decodes, runner)
    positions = runner.media.prepare(seqs, **step)
    runner.input_data.tokens = step["rows"].ids
    return runner.media.embeddings(), positions


def structured_rows(seqs):
    """Each row's input end and whether its sample counts, as the engine
    core would stage the records' current spans."""
    ends = [s.computed_token_num + s.to_compute_token_num for s in seqs]
    return ends, [end >= s.prompt_len for s, end in zip(seqs, ends)]


def structured_mask(backend, logits, seqs):
    """``StructuredSampler.mask`` over the records' current spans."""
    return backend.mask(logits, seqs, *structured_rows(seqs))


def commit(backend, seqs, active, consumed, bonuses):
    """Commit a verify: each row accepted ``consumed`` and emitted its bonus."""
    done = SimpleNamespace(
        read=lambda: (None, [c[1:] + [b] for c, b in zip(consumed, bonuses)]),
        consumed_inputs=lambda: [c[0] for c in consumed])
    backend.record_speculative(active, done)
    backend.finish_speculative(seqs, done)

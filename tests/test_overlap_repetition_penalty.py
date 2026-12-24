"""Overlap decode applies GPU-resolved tokens to repetition penalties without host waits."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gllm.layers.repetition_penalty import RepetitionPenaltyPool
from gllm._worker import Request

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _pool(vocab=64, capacity=4):
    return RepetitionPenaltyPool(vocab, torch.bfloat16, capacity)


@cuda
def test_resolved_tokens_update_pool_and_mask_without_host_sync():
    pool = _pool()
    a = Request(1, [3], [], output_len=16, repetition_penalty=1.05)
    neutral = Request(2, [5], [], output_len=16, repetition_penalty=1.0)
    b = Request(3, [9], [], output_len=16, repetition_penalty=0.8)
    seqs = [a, neutral, b]
    # Pool rows as the engine core hands them out: none without a penalty.
    rows = np.array([1, 0, 2])
    penalties = np.float32([1.05, 1.0, 0.8])
    mask = pool.gather(
        seqs, [s.seq_id for s in seqs], rows, penalties)
    # The CPU view holds FutureMap placeholders; the real tokens live on GPU.
    input_data = SimpleNamespace(
        repetition_penalty=mask,
        rep_rows=rows,
        rep_penalties=penalties,
        num_decodes=len(seqs),
        seqs=seqs,
        tokens=torch.tensor([13, 17, 19], device="cuda"),
    )
    torch.cuda.synchronize()
    # This runs right after the forward is enqueued; any blocking copy here
    # stalls the host for the whole forward and serializes the overlap pipeline.
    torch.cuda.set_sync_debug_mode("error")
    try:
        pool.apply_resolved_tokens(input_data)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    pen_a = torch.tensor(1.05, dtype=pool.dtype)
    pen_b = torch.tensor(0.8, dtype=pool.dtype)
    assert mask[0, 13].cpu() == pen_a and mask[0, 3].cpu() == pen_a
    assert mask[2, 19].cpu() == pen_b and mask[2, 9].cpu() == pen_b
    assert torch.all(mask[1] == 1)
    assert pool.rows[1, 13].cpu() == pen_a
    assert pool.rows[2, 19].cpu() == pen_b

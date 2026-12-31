from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gllm._worker import Request
from gllm.runtime.config import Speculation
from gllm.runtime.input_kernels import ROW_W, RowField
from gllm.speculative.in_step import InStepSpeculator
from gllm.speculative.relay import DraftSeeds


def _decode_seq(seq_id=1, output_len=32):
    seq = Request(
        seq_id,
        [10, 11, 12],
        [99],
        output_len=output_len,
        temperature=0,
        top_k=1,
    )
    seq.prompt_len = 2
    seq.computed_token_num = 2
    seq.to_compute_token_num = 1
    seq.slot = seq_id
    return seq


def _speculator(limit=32):
    runner = SimpleNamespace(
        config=SimpleNamespace(mtp_max_batch=0), max_num_batched_tokens=8192, model_max_length=limit)
    speculator = InStepSpeculator(runner, Speculation("mtp", 3))
    speculator._seeds, speculator._state = DraftSeeds(8, "cpu", 4), None
    return speculator


@pytest.mark.parametrize("limit,length,output_len,expected", [
    (32, 28, 64, True),
    (32, 29, 64, False),
    (240000, 239996, 240000, True),
    (240000, 239997, 240000, False),
    # Two prompt tokens plus thirty output tokens: a row near its output
    # budget still verifies (finalize cuts the commit), only context declines.
    (64, 31, 30, True),
])
def test_mtp_window_respects_context_but_not_output_budget(limit, length, output_len, expected):
    speculator = _speculator(limit)
    seq = _decode_seq(output_len=output_len)
    seq.token_ids = [10] * length
    speculator._seeds.record([seq.slot], [length - 1], torch.zeros(1, 4))
    assert speculator.can_speculate([seq.seq_id], [seq.slot], [length - 1]) is expected


def test_stale_draft_seed_is_never_a_relay_hit():
    speculator = _speculator(limit=4096)
    seq = _decode_seq(1)
    ctx = len(seq.token_ids) - 1
    assert not speculator._seeds_ready([seq.seq_id], [seq.slot], [ctx])
    speculator._seeds.record([seq.slot], [ctx], torch.zeros(1, 4))
    assert speculator._seeds_ready([seq.seq_id], [seq.slot], [ctx])
    # A later step (plain or speculative) moved the request on without
    # refreshing this seed: it now describes an already-consumed position.
    assert not speculator._seeds_ready([seq.seq_id], [seq.slot], [ctx + 1])
    assert not speculator.can_speculate([seq.seq_id], [seq.slot], [ctx + 1])
    rows = np.zeros((1, ROW_W), dtype=np.int64)
    rows[0, RowField.CTX] = ctx + 1
    # The staged plan names the row's request slot and context.
    plan = SimpleNamespace(meta=rows, view=lambda name: np.array([seq.slot]))
    step = SimpleNamespace(plan=plan, device=None, num_verify=1)
    with pytest.raises(RuntimeError, match="draft seeds"):
        speculator._begin_state(step)


def test_verify_graph_reserves_the_full_qsa_prefix_window():
    from types import SimpleNamespace

    from gllm.runtime.graph_capture import GraphBuckets

    sparse_graph, prefix_graph = object(), object()
    speculator = SimpleNamespace(
        num_drafts=3,
        verify_graphs=GraphBuckets({4: sparse_graph, 8: sparse_graph}),
        verify_prefix_graphs=GraphBuckets({4: prefix_graph}),
        _verify_prefix_budget=2048,
    )
    select = InStepSpeculator._select_verify_graph

    assert select(speculator, 2, 4, [17, 2044]) == (4, prefix_graph)
    assert select(speculator, 2, 4, [17, 2045]) == (4, sparse_graph)
    assert select(speculator, 5, 4, [17] * 5) == (8, sparse_graph)
    assert select(speculator, 2, 3, [17, 2044]) is None

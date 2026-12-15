from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gllm.runtime.sequence import GenerationSequence
from gllm.runtime.input_kernels import ROW_W, RowField
from gllm.speculative.mtp import MtpMixin
from gllm.speculative.relay import DraftSeeds


def _decode_seq(seq_id=1, output_len=32):
    seq = GenerationSequence(
        seq_id,
        [10, 11, 12],
        [99],
        output_len=output_len,
        temperature=0,
        top_k=1,
    )
    seq.raw_prompt_len = seq.prompt_len = 2
    seq.computed_token_num = 2
    seq.to_compute_token_num = 1
    seq._core_req = seq_id
    return seq


def _boundary_runner(limit=32):
    runner = MtpMixin()
    runner.mtp_enabled = True
    runner.speculative_num_draft_tokens = 3
    runner._mtp_max_batch = 0
    runner._mtp_spec_decision = None
    runner.max_num_batched_tokens = 8192
    runner.model_max_length = limit
    runner._mtp_seeds = DraftSeeds(8, "cpu", 4)
    runner._mtp_async_state = None
    return runner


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
    runner = _boundary_runner(limit)
    seq = _decode_seq(output_len=output_len)
    seq.token_ids = [10] * length
    runner._mtp_seeds.record([seq._core_req], [length - 1], torch.zeros(1, 4))
    assert runner.mtp_begin_iter(1, seq_ids=[seq.seq_id], reqs=[seq._core_req], ctx=[length - 1]) is expected
    # Execution must agree with the iteration decision.
    assert runner.mtp_speculate_batch(1) is expected


def _relay_runner():
    runner = _boundary_runner(limit=4096)
    runner.mtp_enabled = True
    return runner


def test_stale_draft_seed_is_never_a_relay_hit():
    runner = _relay_runner()
    seq = _decode_seq(1)
    ctx = len(seq.token_ids) - 1
    assert not runner.mtp_relay_ready([seq.seq_id], [seq._core_req], [ctx])
    runner._mtp_seeds.record([seq._core_req], [ctx], torch.zeros(1, 4))
    assert runner.mtp_relay_ready([seq.seq_id], [seq._core_req], [ctx])
    # A later step (plain or speculative) moved the request on without
    # refreshing this seed: it now describes an already-consumed position.
    assert not runner.mtp_relay_ready([seq.seq_id], [seq._core_req], [ctx + 1])
    assert not runner.mtp_begin_iter(1, seq_ids=[seq.seq_id], reqs=[seq._core_req], ctx=[ctx + 1])
    rows = np.zeros((1, ROW_W), dtype=np.int64)
    rows[0, RowField.CTX] = ctx + 1
    # The staged plan names the row's request slot and context.
    plan = SimpleNamespace(meta=rows, view=lambda name: np.array([seq._core_req]))
    runner._mtp_staged = lambda nd: (plan, None)
    with pytest.raises(RuntimeError, match="draft seeds"):
        runner._mtp_step_inputs([seq], async_publish=False)


def test_verify_graph_reserves_the_full_qsa_prefix_window():
    from types import SimpleNamespace

    sparse_graph, prefix_graph = object(), object()
    runner = SimpleNamespace(
        speculative_num_draft_tokens=3,
        _verify_size_to_graph={4: sparse_graph, 8: sparse_graph},
        _verify_prefix_size_to_graph={4: prefix_graph},
        _verify_prefix_budget=2048,
    )
    select = MtpMixin._select_verify_graph

    assert select(runner, 2, 4, [17, 2044]) == (4, prefix_graph)
    assert select(runner, 2, 4, [17, 2045]) == (4, sparse_graph)
    assert select(runner, 5, 4, [17] * 5) == (8, sparse_graph)
    assert select(runner, 2, 3, [17, 2044]) is None

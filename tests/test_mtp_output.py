import pytest
import torch

from gllm.runtime.sequence import GenerationSequence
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
    runner._mtp_seeds = DraftSeeds(8, "cpu")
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
    assert runner.mtp_begin_iter(1, seqs=[seq]) is expected
    # Execution must agree with the iteration decision.
    assert runner.mtp_speculate_batch(1) is expected


def _relay_runner():
    runner = _boundary_runner(limit=4096)
    runner.mtp_enabled = True
    return runner


def test_stale_draft_seed_is_never_a_relay_hit():
    runner = _relay_runner()
    seq = _decode_seq(1)
    assert not runner.mtp_relay_ready([seq])
    runner._mtp_seeds.record([seq._core_req], [len(seq.token_ids) - 1], torch.zeros(1, 4))
    assert runner.mtp_relay_ready([seq])
    # A later step (plain or speculative) appended tokens without refreshing
    # this entry: it now describes an already-consumed position.
    seq.token_ids.append(20)
    assert not runner.mtp_relay_ready([seq])
    assert not runner.mtp_begin_iter(1, seqs=[seq])
    with pytest.raises(RuntimeError, match="draft seeds"):
        runner._mtp_relay_inputs([seq])

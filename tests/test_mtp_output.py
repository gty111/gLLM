from types import SimpleNamespace

import pytest
import torch

from gllm.runtime.forward_metadata import ForwardMetadataPlan
from gllm.runtime.sequence import GenerationSequence
from gllm.speculative.mtp import MtpMixin
from gllm.speculative.output import append_output_row, output_prefix_length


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
    return seq


@pytest.mark.parametrize("tokens,remaining,finish_tokens,ignore_eos,expected", [
    ([20, 99, 98, 21], 4, [99, 98], False, 2),
    ([20, 99, 98, 21], 3, [99, 98], True, 3),
    ([20, 21, 99], 2, [99], False, 2),
    ([99, 20], 2, [99], False, 1),
    ([20, 99], 1, [99], False, 1),
    ([20, 21], 8, [], False, 2),
    ([], 5, [99], False, 0),
    ([99], 0, [99], False, 0),
    ([20, 99], -1, [99], False, 0),
], ids=[
    "first-of-multiple-eos", "ignore-eos", "eos-after-budget", "first-token-eos",
    "one-token-budget", "short-row", "empty-row", "zero-budget", "negative-budget",
])
def test_output_prefix_length_limits_visible_tokens(
    tokens, remaining, finish_tokens, ignore_eos, expected
):
    before = list(tokens), list(finish_tokens)
    assert output_prefix_length(
        tokens, remaining_tokens=remaining,
        finish_tokens=finish_tokens, ignore_eos=ignore_eos,
    ) == expected
    assert (tokens, finish_tokens) == before


@pytest.mark.parametrize("tokens", [20, [20, 21]])
def test_output_row_preserves_shape_and_sends_local_prompt_once(tokens):
    from gllm.distributed.comm import IPCPackage

    seq = _decode_seq()
    seq.prompt_logprobs_enabled = True
    seq.prompt_logprobs_data = [None, (11, -0.1, [], [])]
    before = list(seq.token_ids), seq.computed_token_num, seq._cache_epoch
    package = IPCPackage([])
    append_output_row(package, seq, tokens, logprobs=(-0.2, [], []))
    assert package.act_schedule_ids == [seq.seq_id]
    assert package.next_tokens == [tokens]
    assert package.logprobs == [(-0.2, [], [])]
    assert package.prompt_logprobs == {seq.seq_id: seq.prompt_logprobs_data}
    assert seq._prompt_logprobs_sent

    second = IPCPackage([])
    append_output_row(second, seq, tokens)
    assert not second.prompt_logprobs and second.logprobs == [None]
    assert before == (seq.token_ids, seq.computed_token_num, seq._cache_epoch)


@pytest.mark.parametrize("value", [None, [(11, -0.5, [], [])]])
def test_output_row_preserves_explicit_follower_prompt_entry(value):
    from gllm.distributed.comm import IPCPackage

    seq = _decode_seq()
    seq.prompt_logprobs_enabled = True
    seq.prompt_logprobs_data = [(11, -0.1, [], [])]
    package = IPCPackage([])
    append_output_row(package, seq, [20], prompt_logprobs={seq.seq_id: value})
    assert package.prompt_logprobs == {seq.seq_id: value}
    assert not seq._prompt_logprobs_sent


def test_mtp_verify_rows_form_a_contiguous_mixed_batch_prefix():
    seqs = [
        SimpleNamespace(
            _mtp_verify=True, to_compute_token_num=4, computed_prompt=True
        ),
        SimpleNamespace(
            _mtp_verify=True, to_compute_token_num=4, computed_prompt=True
        ),
        SimpleNamespace(
            _mtp_verify=False, to_compute_token_num=11, computed_prompt=False
        ),
    ]
    plan = ForwardMetadataPlan.from_sequences(seqs)
    assert plan.num_mtp_verify_rows == 2
    assert plan.num_decodes == 0

    pure = ForwardMetadataPlan.from_sequences(seqs[:2])
    assert pure.num_mtp_verify_rows == 2
    assert pure.num_mtp_verify_rows == pure.batch_size


def test_mtp_verify_rows_reject_noncontiguous_mixed_layout():
    seqs = [
        SimpleNamespace(
            _mtp_verify=True, to_compute_token_num=4, computed_prompt=True
        ),
        SimpleNamespace(
            _mtp_verify=False, to_compute_token_num=11, computed_prompt=False
        ),
        SimpleNamespace(
            _mtp_verify=True, to_compute_token_num=4, computed_prompt=True
        ),
    ]
    try:
        ForwardMetadataPlan.from_sequences(seqs)
    except ValueError as exc:
        assert "contiguous batch prefix" in str(exc)
    else:
        raise AssertionError("noncontiguous MTP rows were accepted")


def _boundary_runner(limit=32):
    runner = MtpMixin()
    runner.mtp_enabled = True
    runner.speculative_num_draft_tokens = 3
    runner._mtp_max_batch = 0
    runner._mtp_spec_decision = None
    runner.max_num_batched_tokens = 8192
    runner.model_max_length = limit
    runner._mtp_relay = {}
    runner._mtp_async_state = None
    return runner


@pytest.mark.parametrize("limit,length,output_len,expected", [
    (32, 28, 64, True),
    (32, 29, 64, False),
    (33, 29, 64, True),
    (33, 30, 64, False),
    (240000, 239996, 240000, True),
    (240000, 239997, 240000, False),
    # Two prompt tokens plus thirty output tokens: a row near its output
    # budget still verifies (finalize cuts the commit), only context declines.
    (64, 28, 30, True),
    (64, 29, 30, True),
    (64, 31, 30, True),
])
def test_mtp_window_respects_context_but_not_output_budget(limit, length, output_len, expected):
    runner = _boundary_runner(limit)
    seq = _decode_seq(output_len=output_len)
    seq.token_ids = [10] * length
    runner._mtp_relay[seq.seq_id] = (length - 1, None)
    assert runner.mtp_begin_iter(1, seqs=[seq]) is expected
    # Execution must agree with the iteration decision.
    assert runner.mtp_speculate_batch(1) is expected


def _relay_runner():
    runner = _boundary_runner(limit=4096)
    runner.mtp_enabled = True
    return runner


def test_plain_step_records_draft_seed_only_for_sampling_rows(monkeypatch):
    import gllm.speculative.mtp as mtp_module

    monkeypatch.setattr(mtp_module, "is_last_pp_rank", lambda: True)
    monkeypatch.setattr(
        mtp_module, "async_tensor_h2d",
        lambda data, dtype, device, pin: torch.tensor(data, dtype=dtype),
    )
    runner = _relay_runner()
    decode = _decode_seq(1)
    chunk = GenerationSequence(2, [50] * 8, [], output_len=8)
    chunk.computed_token_num, chunk.to_compute_token_num = 0, 4
    final = GenerationSequence(3, [60] * 6, [], output_len=8)
    final.computed_token_num, final.to_compute_token_num = 2, 4
    hidden = torch.arange(9, dtype=torch.float32).unsqueeze(1)
    input_data = SimpleNamespace(
        seqs=[decode, chunk, final],
        query_start_loc_cpu=torch.tensor([0, 1, 5, 9]),
    )
    runner._mtp_record_relay(input_data, hidden)
    assert set(runner._mtp_relay) == {1, 3}
    assert runner._mtp_relay[1][0] == 3 and runner._mtp_relay[1][1].item() == 0
    assert runner._mtp_relay[3][0] == 6 and runner._mtp_relay[3][1].item() == 8


def test_stale_draft_seed_is_never_a_relay_hit():
    runner = _relay_runner()
    seq = _decode_seq(1)
    assert not runner.mtp_relay_ready([seq])
    runner._mtp_relay[1] = (len(seq.token_ids) - 1, torch.zeros(1))
    assert runner.mtp_relay_ready([seq])
    # A later step (plain or speculative) appended tokens without refreshing
    # this entry: it now describes an already-consumed position.
    seq.token_ids.append(20)
    assert not runner.mtp_relay_ready([seq])
    assert not runner.mtp_begin_iter(1, seqs=[seq])
    with pytest.raises(RuntimeError, match="draft seeds"):
        runner._mtp_relay_inputs([seq])

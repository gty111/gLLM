from types import SimpleNamespace

import numpy as np
import pytest
import torch

import gllm.runtime.model_runner as model_runner_module
from gllm.runtime.model_runner import ModelRunner
from gllm.layers.sampler import Sampler
from staged_rows import staged

pytestmark = pytest.mark.core


class _Head:
    def __init__(self, weight):
        self.weight = weight
        self.rows = []

    def __call__(self, hidden):
        self.rows.append(hidden.shape[0])
        return hidden @ self.weight


def _seq(seq_id, token_ids, top):
    return SimpleNamespace(
        seq_id=seq_id,
        token_ids=list(token_ids),
        raw_prompt_len=len(token_ids),
        prompt_len=len(token_ids),
        computed_token_num=0,
        to_compute_token_num=len(token_ids),
        num_prompt_logprobs=top,
    )


def _input(seqs, rows, tops=None):
    """The staged rows, with the plan's request slots (the seq ids here)
    and prompt-logprobs counts."""
    tops = [s.num_prompt_logprobs for s in seqs] if tops is None else tops
    return SimpleNamespace(staged_rows=lambda: rows,
                           row_req_cpu=np.array([s.seq_id for s in seqs]),
                           row_prompt_logprobs_cpu=np.array(tops))


def _runner():
    runner = ModelRunner.__new__(ModelRunner)
    runner._prompt_logprobs, runner._prompt_logprobs_ready = {}, {}
    runner.mtp_enabled = runner.use_mm = False
    runner.sampler = Sampler()
    return runner


def test_prompt_logprobs_project_bounded_rows_and_match_one_shot(monkeypatch):
    torch.manual_seed(0)
    vocab, hidden_size = 32, 8
    head = _Head(torch.randn(hidden_size, vocab))
    # 4 rows x 32 vocab x 4 bytes per LM-head call.
    monkeypatch.setattr(model_runner_module, "_PROMPT_LOGPROBS_STEP_BYTES", 4 * vocab * 4)
    runner = _runner()
    runner.model = SimpleNamespace(logits_from_hidden=head)
    runner.model_loader = SimpleNamespace(vocab_size=vocab)
    seqs = [_seq(1, torch.randint(vocab, (11,)).tolist(), 3), _seq(2, torch.randint(vocab, (6,)).tolist(), 0)]
    runner.input_data = _input(seqs, staged(seqs)["rows"])
    hidden = torch.randn(17, hidden_size)

    runner._compute_prompt_logprobs(seqs, hidden)

    assert max(head.rows) <= 4
    assert sum(head.rows) == 10 + 5
    assert set(runner._prompt_logprobs_ready) == {1, 2}
    for seq, start in ((seqs[0], 0), (seqs[1], 11)):
        data = runner.take_prompt_logprobs(seq.seq_id)
        n = seq.raw_prompt_len - 1
        full = torch.log_softmax((hidden[start:start + n] @ head.weight).float(), dim=-1)
        assert data[0] is None
        for j in range(n):
            token, value, top_ids, top_vals = data[j + 1]
            assert token == seq.token_ids[j + 1]
            assert abs(value - full[j, token].item()) < 1e-6
            vals, ids = torch.topk(full[j], seq.num_prompt_logprobs) if seq.num_prompt_logprobs else ([], [])
            assert top_ids == list(map(int, ids))
            assert top_vals == [float(v) for v in vals]
    assert runner.take_prompt_logprobs() == {}




def test_chunked_prompt_takes_the_next_token_from_the_plan():
    """A chunk that stops short of the prompt end predicts the plan's next
    prompt token at its last position; the record's history is not read."""
    torch.manual_seed(1)
    vocab, hidden_size = 16, 4
    head = _Head(torch.randn(hidden_size, vocab))
    runner = _runner()
    runner.model = SimpleNamespace(logits_from_hidden=head)
    runner.model_loader = SimpleNamespace(vocab_size=vocab)
    prompt = torch.randint(vocab, (9,)).tolist()
    seq = _seq(3, prompt, 0)
    hidden = torch.randn(9, hidden_size)
    full = torch.log_softmax((hidden @ head.weight).float(), dim=-1)
    for start, end in ((0, 4), (4, 9)):
        seq.computed_token_num, seq.to_compute_token_num = start, end - start
        rows = staged([seq])["rows"]
        seq.token_ids = None  # the plan carries every target
        runner.input_data = _input([seq], rows)
        runner._compute_prompt_logprobs([seq], hidden[start:end])
        seq.token_ids = prompt
        assert (3 in runner._prompt_logprobs_ready) == (end == 9)
    data = runner.take_prompt_logprobs()[3]
    assert data[0] is None
    for pos in range(1, 9):
        token, value, _, _ = data[pos]
        assert token == prompt[pos]
        assert abs(value - full[pos - 1, token].item()) < 1e-6
    # A re-prefill after preemption, once the core has the logprobs, asks
    # for none: nothing is recomputed or resent.
    calls = len(head.rows)
    seq.computed_token_num, seq.to_compute_token_num = 0, 9
    rows = staged([seq])["rows"]
    runner.input_data = _input([seq], rows, [-1])
    runner._compute_prompt_logprobs([seq], hidden)
    assert len(head.rows) == calls and runner.take_prompt_logprobs() == {}
    # A partial list goes with its request slot.
    seq.computed_token_num, seq.to_compute_token_num = 0, 4
    rows = staged([seq])["rows"]
    runner.input_data = _input([seq], rows)
    runner._compute_prompt_logprobs([seq], hidden[:4])
    assert 3 in runner._prompt_logprobs
    runner.free_follower_state(99, 3)
    assert 3 not in runner._prompt_logprobs

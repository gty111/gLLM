"""Speculative penalties preserve causal history and rejected-tail isolation."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mtp_reference import proposal_probs
from gllm.layers.repetition_penalty import apply_scaling_penalties
from gllm.layers.repetition_penalty import RepetitionPenaltyPool
from gllm._worker import Request
from gllm.speculative.drafter import DraftRequest
from gllm.speculative.mtp_head import MtpHeadDrafter
from gllm.speculative.repetition_penalty import (
    SpeculativeRepetitionPenalty, apply_speculative_penalties,
)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _ids(*seqs):
    return np.array([s.seq_id for s in seqs], dtype=np.int64)


def _penalties(*seqs):
    return np.array([s.repetition_penalty for s in seqs], dtype=np.float32)


def test_neutral_penalties_do_not_touch_pool():
    assert SpeculativeRepetitionPenalty.prepare(
        object(), [SimpleNamespace(repetition_penalty=1.0)], np.zeros(1, dtype=np.int64),
        np.zeros(1, dtype=np.int64),
        np.ones(1, dtype=np.float32)) is None


@cuda
@pytest.mark.parametrize(
    ('dtype', 'width'),
    [(torch.float32, 1), (torch.bfloat16, 4), (torch.float16, 8)],
)
def test_verify_matches_ordinary_sampling_for_each_causal_prefix(dtype, width):
    batch, vocab = 4, 1301
    values = torch.tensor([1.05, 0.8, 1.0, 1.5], device='cuda', dtype=dtype)
    history = torch.ones(batch, vocab, device='cuda', dtype=dtype)
    history[:, [3, 7, 11]] = values[:, None]
    # Includes repeated and unseen tokens; a future token must not affect an
    # earlier row. Strided row layout also models a view into padded buffers.
    candidates = torch.tensor([[17, 17, 9, 23, 11, 23, 3, 29]] * batch, device='cuda')[:, :width]
    torch.manual_seed(17)
    storage = torch.randn(batch * width, vocab + 7, device='cuda', dtype=dtype)
    logits = storage[:, :vocab]
    logits[:, 0] = 0
    logits[:, 1] = -float('inf')
    original = logits.clone()
    expected = original.clone()
    for row in range(batch):
        mask = history[row:row+1].clone()
        for pos in range(width):
            mask[0, candidates[row, pos]] = values[row]
            apply_scaling_penalties(expected[row*width+pos:row*width+pos+1], mask)
    saved = history.clone()
    apply_speculative_penalties(logits, history, values, candidates)
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    torch.testing.assert_close(history, saved, rtol=0, atol=0)
    # Both argmax and sampling distributions must see the transformed logits.
    assert torch.equal(logits.argmax(-1), expected.argmax(-1))
    torch.testing.assert_close(logits.float().softmax(-1), expected.float().softmax(-1))


@cuda
@pytest.mark.parametrize("vocab", [1301, 2048])
def test_a_grammar_mask_joins_the_penalty_pass(vocab):
    batch, width = 3, 4
    generator = torch.Generator("cuda").manual_seed(5)
    logits = torch.randn(batch * width, vocab, device="cuda", generator=generator).bfloat16()
    history = torch.where(torch.rand(batch, vocab, device="cuda", generator=generator) < .1, 1.3, 1.
                          ).bfloat16()
    values = torch.full((batch,), 1.3, device="cuda", dtype=torch.bfloat16)
    candidates = torch.randint(0, vocab, (batch, width), device="cuda", generator=generator)
    keep = torch.rand(batch * width, vocab, device="cuda", generator=generator) < .5
    bits = torch.nn.functional.pad(keep, (0, -vocab % 32)).view(batch * width, -1, 32).long()
    words = (bits << torch.arange(32, device="cuda")).sum(-1)
    allowed = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    expected = logits.clone()
    apply_speculative_penalties(expected, history, values, candidates)
    apply_speculative_penalties(logits, history, values, candidates, allowed=allowed)
    assert torch.equal(logits, expected.masked_fill(~keep, float("-inf")))


def _pool(vocab=64, capacity=2):
    return RepetitionPenaltyPool(vocab, torch.bfloat16, capacity)


@cuda
@pytest.mark.parametrize('accepted', [0, 1, 3])
def test_only_accepted_prefix_survives_async_placeholders_and_slot_reuse(accepted):
    pool = _pool()
    seq = Request(1, [2, 7, 7], [], output_len=16, repetition_penalty=1.05)
    # The engine core's pool row for the request.
    row = np.array([3])
    state = SpeculativeRepetitionPenalty.prepare(pool, [seq], _ids(seq), row, _penalties(seq))
    candidates = torch.tensor([[13, 17, 17, 23]], device='cuda')
    count = torch.tensor([accepted], device='cuda')
    state.commit(candidates, count)
    # The successor can start before CPU finalization: the accepted tokens
    # are known only to the device.
    successor = SpeculativeRepetitionPenalty.prepare(pool, [seq], _ids(seq), row, _penalties(seq))
    expected = torch.ones_like(successor.history)
    ids = [2, 7] + [13, 17, 17, 23][:accepted+1]
    expected[0, ids] = state.values[0]
    torch.testing.assert_close(successor.history, expected, rtol=0, atol=0)
    # The core passes the row to a later request once this one is released.
    replacement = Request(2, [31], [], output_len=16, repetition_penalty=0.8)
    reused = SpeculativeRepetitionPenalty.prepare(pool, [replacement], _ids(replacement), row, _penalties(replacement))
    expected.fill_(1)
    expected[0, 31] = reused.values[0]
    torch.testing.assert_close(reused.history, expected, rtol=0, atol=0)


@cuda
def test_draft_graph_updates_private_history_and_resets_between_chains():
    history = torch.ones(2, 64, device='cuda')
    history[0, 3] = 1.5
    values = torch.tensor([1.5, 1.0], device='cuda')
    tokens = torch.tensor([[7], [9]], device='cuda')
    source = torch.linspace(-4, 4, 64, device='cuda').repeat(2, 1)
    logits = source.clone()
    scratch = history.clone()
    def step():
        logits.copy_(source)
        apply_speculative_penalties(logits, scratch, values, tokens, update_history=True)
    step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    scratch.copy_(history)
    graph.replay()
    tokens.copy_(torch.tensor([[11], [13]], device='cuda'))
    graph.replay()
    expected = source.clone()
    mask = history.clone()
    mask[0, [7, 11]] = 1.5
    apply_scaling_penalties(expected, mask)
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    assert history[0, 7] == 1  # Speculative draft tokens never enter committed pool.
    scratch.copy_(history)
    graph.replay()
    mask[0, 7] = 1
    expected.copy_(source)
    apply_scaling_penalties(expected, mask)
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)


@cuda
@pytest.mark.parametrize('sampled', [False, True])
def test_eager_draft_uses_penalized_causal_distribution(sampled):
    source = torch.tensor([[6., 5., 4., 3.5]], device='cuda')
    history = torch.tensor([[2., 1., 1., 1.]], device='cuda')
    state = SimpleNamespace(history=history, values=torch.tensor([2.], device='cuda'))
    mtp = SimpleNamespace(
        forward=lambda inputs, hidden, token: hidden,
        logits_from_hidden=lambda hidden: source.clone(),
    )
    runner = SimpleNamespace(
        model=SimpleNamespace(mtp=mtp),
        input_data=SimpleNamespace(stage_sequences=lambda seqs, rows, **kwargs: None), _mtp_penalties=state,
        prepare_input=lambda: None,
        _prepare_attention_metadata=lambda inputs: None,
        _mtp_staged=lambda nd: (SimpleNamespace(meta=np.zeros((nd, 8), dtype=np.int64), state=None), None),
        _mtp_bcast_tp=lambda token: token,
        memory_manager=SimpleNamespace(vocab_size=4),
        _mtp_sample_params=lambda nd: (
            torch.ones(nd, device='cuda'), torch.full((nd,), 4, dtype=torch.int32, device='cuda'),
            torch.ones(nd, device='cuda')),
    )
    # History [0, 1]: one cached token before the uncached x1 = 1.
    result = MtpHeadDrafter(runner)._chain_eager(DraftRequest(
        seqs=[SimpleNamespace()], ctx_lens=[1], x1=torch.tensor([1], device='cuda'),
        hidden=torch.zeros(1, 2, device='cuda'), k=3, sampled=sampled,
        gen=torch.Generator(device='cuda').manual_seed(7) if sampled else None,
    ))
    drafts, q = result.drafts.tolist(), result.q
    if sampled:
        mask = history.clone()
        for pos, token in enumerate([1] + drafts[0][:-1]):
            mask[0, token] = 2
            expected = source.clone()
            apply_scaling_penalties(expected, mask)
            torch.testing.assert_close(proposal_probs(q)[:, pos], expected.softmax(-1))
    else:
        assert drafts == [[2, 3, 0]]
    torch.testing.assert_close(history, torch.tensor([[2., 1., 1., 1.]], device='cuda'))

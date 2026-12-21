"""Output limits use actual prompt lengths."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gllm.distributed.comm import IPCPackage
from gllm.distributed.wire import decode_input, encode_input
from gllm.layers import sampler as sampler_module
from gllm.runtime.input_data import InputData
from gllm.runtime.sequence import GenerationSequence, resolve_output_len
from staged_steps import sample_rows

pytestmark = pytest.mark.core


def make_seq(tokens, requested=None, context=262144):
    seq = GenerationSequence(1, list(tokens), [99], resolve_output_len(len(tokens), requested, context))
    seq.requested_output_len = requested
    seq.model_max_length = context
    return seq


def received(tokens, requested=None, context=262144):
    """A request as the worker receives it from the front end."""
    return decode_input(encode_input(IPCPackage([make_seq(tokens, requested, context)]))).schedule_lists[0]


@pytest.mark.parametrize("prompt_len,requested,expected", [
    (180000, None, 82144),
    (262143, None, 1),
    (180000, 16384, 16384),
    (180000, 82144, 82144),
])
def test_budget_fills_the_context(prompt_len, requested, expected):
    assert resolve_output_len(prompt_len, requested, 262144) == expected


@pytest.mark.parametrize("prompt_len,requested", [
    (262144, None), (262145, None), (262144, 1),
    (180000, 82145), (1, 0), (1, -1),
])
def test_invalid_budget_is_rejected(prompt_len, requested):
    with pytest.raises(ValueError):
        resolve_output_len(prompt_len, requested, 262144)


def test_default_budget_survives_cache_progress_and_preemption():
    seq = make_seq([1, 2, 3, 4], context=8)
    seq.computed_token_num = 3  # Prefix hits must not enlarge the budget.
    assert seq.output_len == 4
    seq.append(10)
    # A preemption prefills the outputs again: the boundary moves, the
    # original prompt and the budget do not.
    seq.prompt_len, seq.computed_token_num = len(seq.token_ids), 0
    assert seq.raw_prompt_len == 4
    assert seq.output_len == 4


def _disagg_admit(seq, image_tokens):
    """Admit ``seq`` (skeleton ``[1, image, 2]``) as the coordinator does once
    its image's meta says ``image_tokens`` rows; the control plane
    (rust/frontend/src/encoder/coordinator.rs) expands the skeleton."""
    from gllm.disagg.lm_manager import admit_seq
    from mm_reference import mrope_segments

    mr = SimpleNamespace(uses_mrope=True, model=SimpleNamespace(
        config=SimpleNamespace(
            image_token_id=126, video_token_id=127,
            vision_config=SimpleNamespace(spatial_merge_size=1)),
        get_mm_placeholder_token_ids=lambda: [126, 127],
    ))
    expanded = [1] + [126] * image_tokens + [2]
    table, delta = mrope_segments(expanded, [[1, 2, 2]], [], image_token_id=126,
                                  video_token_id=127, spatial_merge_size=1)
    return admit_seq(
        mr, seq, expanded, [(1, 1 + image_tokens)], ["image"], [[1, 2, 2]], [b"image"],
        (table.ravel().tolist(), delta))


@pytest.mark.parametrize("requested,expected", [(None, 2), (1, 1), (2, 2)])
def test_disagg_budget_uses_expanded_image_prompt(monkeypatch, requested, expected):
    from gllm.runtime.model_runner import ModelRunner

    seq = received([1, 126, 2], requested, context=8)
    monkeypatch.setattr(ModelRunner, "_splice_mm_item_ids", lambda *args: args[0])
    admitted, state = _disagg_admit(seq, 4)
    assert admitted is seq
    assert seq.token_ids == [1, 126, 126, 126, 126, 2]
    assert seq.raw_prompt_len == 6
    assert seq.output_len == expected
    # The image is a 2x2 grid at offset 1; text after it resumes at 3.
    assert seq.mrope_table.tolist() == [[1, 1, 2, 2, 0]] and seq.mrope_delta == -2
    assert state.item_span == [(1, 5)] and state.prompt_len == 6


@pytest.mark.parametrize("requested,image_tokens", [(None, 6), (None, 7), (3, 4)])
def test_disagg_rejects_budget_that_no_longer_fits(requested, image_tokens):
    seq = received([1, 126, 2], requested, context=8)
    with pytest.raises(ValueError):
        _disagg_admit(seq, image_tokens)
    assert seq.token_ids == [1, 126, 2]


@pytest.mark.parametrize("device", ["cpu"])
def test_zero_temperature_uses_argmax_without_sampling(monkeypatch, device):
    seq = GenerationSequence(1, [1], [], output_len=4, temperature=0, top_k=20, top_p=0.95)
    assert seq.top_k == 1
    data = SimpleNamespace(seqs=[seq], **sample_rows([seq]))
    logits = torch.tensor([[2.0, 5.0, 1.0]], device=device)

    def unexpected_sampling(*args):
        pytest.fail("Zero temperature must bypass random sampling")

    monkeypatch.setattr(sampler_module, "_fused_top_k_top_p_sample", unexpected_sampling)
    result, logprobs = sampler_module.Sampler().forward_gpu(
        logits, data, return_logprobs=True, num_logprobs=2
    )
    assert result.tolist() == [1]
    torch.testing.assert_close(logprobs[0], logits.float().log_softmax(-1)[:, 1])


@pytest.mark.parametrize("device", ["cpu"])
def test_mixed_batch_keeps_zero_temperature_rows_greedy(monkeypatch, device):
    seqs = [
        GenerationSequence(1, [1], [], output_len=4, temperature=0, top_k=20, top_p=0),
        GenerationSequence(2, [1], [], output_len=4, temperature=0.5, top_k=3, top_p=0.7),
    ]
    data = SimpleNamespace(
        seqs=seqs, **sample_rows(seqs),
        temperature=torch.tensor([1.0, 0.5], device=device),
        top_k=torch.tensor([seq.top_k for seq in seqs], device=device),
        top_p=torch.tensor([seq.top_p for seq in seqs], device=device),
    )
    # A tie tests that greedy rows use argmax rather than a top-k sampler's
    # handling of equal probabilities. The sampled row must retain its draw.
    logits = torch.tensor([[5.0, 5.0, 1.0], [1.0, 3.0, 2.0]], device=device)
    expected = torch.stack([logits[0], logits[1] / 0.5]).softmax(-1)

    def sample(probs, top_k, top_p):
        assert torch.isfinite(probs).all()
        torch.testing.assert_close(probs, expected)
        assert top_k.tolist() == [1, 3]
        torch.testing.assert_close(top_p, torch.tensor([1.0, 0.7], device=device))
        return torch.tensor([1, 0], device=device)

    monkeypatch.setattr(sampler_module, "_fused_top_k_top_p_sample", sample)
    result = sampler_module.Sampler().forward_gpu(logits, data)
    assert result.tolist() == [0, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_sample_metadata_normalizes_zero_temperature_before_gpu_staging():
    from staged_steps import pack_sampling

    data = InputData.__new__(InputData)
    data.seqs = [
        SimpleNamespace(temperature=0, top_k=20, top_p=0.95),
        SimpleNamespace(temperature=0.5, top_k=20, top_p=0.95),
    ]
    data.memory_manager = SimpleNamespace(
        dtype=torch.float32, vocab_size=32, build_repetition_penalty_mask=lambda seqs, ids, rows, penalties: None
    )
    sampling = pack_sampling(data.seqs, 32)
    data.row_penalty_cpu, data.row_penalty_row_cpu = sampling[3].view(np.float32), sampling[4]
    data.row_sampling_cpu = sampling.reshape(-1)
    data.row_seq_cpu = np.zeros(len(data.seqs), dtype=np.int64)
    data.staged_dev = SimpleNamespace(sampling=torch.from_numpy(sampling.reshape(-1)).cuda())
    data.prepare_sample()
    assert data.top_k.tolist() == [1, 20]
    assert data.temperature.tolist() == [1.0, 0.5]


def test_disagg_requests_dropped_before_admission_are_answered(monkeypatch):
    """A request the coordinator refuses never reaches a scheduler, so its
    client is answered with an error (an expanded prompt over the context
    window is a bad request, as the server says up front)."""
    from gllm.disagg import lm_manager
    from gllm.disagg.lm_manager import DisaggCoordinator

    failed = []
    coordinator = DisaggCoordinator.__new__(DisaggCoordinator)
    coordinator.lm_id, coordinator._polls, coordinator._errors = "lm", 0, {}
    coordinator._seqs = {1: "long", 2: "dropped", 4: "ok"}
    coordinator._sync_encoders = lambda: None
    coordinator._open_gates = lambda: []
    coordinator.media_slots = lambda: 0
    coordinator.recv = SimpleNamespace(nixl=SimpleNamespace(poll_notifs=lambda: {}))
    coordinator.ctl = SimpleNamespace(
        # seq 3 was aborted by its client: it is no longer in ``_seqs``.
        poll=lambda *args: ([(1, None), (4, None)], [], [], [], [], [],
                            [(2, "invalid_request", "too large"), (3, "internal_error", "gone")]),
        admit_failed=failed.append,
    )

    def admit(mr, seq, _):
        if seq == "long":
            raise ValueError("Input length (9) leaves no output space")
        return seq, None

    monkeypatch.setattr(lm_manager, "admit_seq", admit)
    coordinator.mr = None
    events = coordinator.poll()
    assert events.admits == [("ok", None)] and failed == [1]
    # The other TP ranks admit seq 4 too and forget the requests TP0 dropped.
    assert events.admitted == [(4, None)] and events.dropped == [1, 2]
    errors = coordinator.take_errors()
    assert errors[1] == ("invalid_request", "Input length (9) leaves no output space")
    assert errors[2] == ("invalid_request", "too large") and set(errors) == {1, 2}
    assert coordinator.take_errors() == {}


def test_disagg_cache_ids_follow_each_items_span():
    """Placeholder ids for the prefix cache come from each item's own content
    hash, in prompt order, over all of its placeholder runs: a video before
    an image, and a video whose frame groups sit between timestamps."""
    from gllm.disagg.lm_manager import admit_seq
    from gllm.multimodal.mixin import _mm_pad_id_from_hash

    IMG, VID, TS = 126, 127, 7
    mr = SimpleNamespace(uses_mrope=False, model=SimpleNamespace(
        get_mm_placeholder_token_ids=lambda: [IMG, VID]))

    def cache_ids(video_hash):
        expanded = [1, TS, VID, VID, TS, VID, VID, 2, IMG, IMG, 3]
        seq = received([1, VID, 2, IMG, 3])
        admit_seq(mr, seq, expanded, [(1, 7), (8, 10)], ["video", "image"],
                  [[2, 2, 2], [1, 2, 2]], [video_hash, b"image"], None)
        return seq.hash_token_ids

    v, i = _mm_pad_id_from_hash(b"A-video"), _mm_pad_id_from_hash(b"image")
    assert cache_ids(b"A-video") == [1, TS, v, v, TS, v, v, 2, i, i, 3]
    # Another video next to the same image shares no video page.
    other = cache_ids(b"B-video")
    assert other[2] != v and other[5] != v and other[8:10] == [i, i]

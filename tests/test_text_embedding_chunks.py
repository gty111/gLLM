import pytest
import torch

from gllm.disagg.runner_mixin import DisaggSeqState
from gllm.multimodal.media import local_media
from gllm.runtime.sequence import GenerationSequence
from mm_reference import mrope_segments, span_positions
from mm_slots import media_of, place
from staged_rows import staged


@pytest.mark.parametrize(('uses_mrope', 'tuple_output'), [(False, False), (True, True)])
@torch.inference_mode()
def test_chunks_match_full_embedding_and_keep_no_prompt_tensor(make_mm_runner, uses_mrope, tuple_output):
    runner, weight, calls = make_mm_runner(uses_mrope, tuple_output)
    tokens = [10, 11, 126, 13, 14, 15, 16, 17, 18, 19]
    seq = GenerationSequence(1, tokens, [], output_len=8)
    if uses_mrope:
        # A Qwen-VL step without media embeds and positions on the device.
        seq.computed_token_num, seq.to_compute_token_num = 3, 4
        ctx = runner._mm_prepare_cpu([seq], **staged([seq], runner=runner))
        assert ctx['num_text_tokens'] == 4 and ctx['mrope_positions'] is None
        output = runner._mm_prepare_gpu(ctx)
        assert output.shape == (4, weight.shape[1]) and runner._vl_text_tokens == (4, 0)
        assert calls == []
        return
    reference_ids = torch.tensor(tokens).masked_fill(torch.tensor(tokens) >= 126, 0)
    reference = torch.nn.functional.embedding(reference_ids, weight)
    for start, end in [(0, 3), (3, 7), (7, 10)]:
        seq.computed_token_num = start
        seq.to_compute_token_num = end - start
        ctx = runner._mm_prepare_cpu([seq], **staged([seq], runner=runner))
        assert ctx['ids'].tolist() == tokens[start:end]
        output = runner._mm_prepare_gpu(ctx)
        torch.testing.assert_close(output, reference[start:end])
        # Plain positions are the forward's own.
        assert ctx['mrope_positions'] is None
    assert [len(x) for x in calls] == [3, 4, 3]

    # A fresh request can begin after a prefix-cache hit without embedding
    # the cached prefix. Preemption must also permit recomputing old spans.
    seq.computed_token_num = 7
    seq.to_compute_token_num = 3
    output, _ = runner.mm_prepare_inputs([seq], **staged([seq], runner=runner))
    torch.testing.assert_close(output, reference[7:])
    seq.token_ids.append(20)
    seq.computed_token_num = seq.prompt_len
    seq.to_compute_token_num = 1
    decode = runner._mm_prepare_cpu([seq], **staged([seq], 1, runner=runner))
    assert decode['ids'].numel() == 0
    assert decode['mrope_positions'] is None
    # Preempted: the whole history is prefilled again.
    seq.prompt_len, seq.computed_token_num = len(seq.token_ids), 0
    seq.to_compute_token_num = 2
    output, _ = runner.mm_prepare_inputs([seq], **staged([seq], runner=runner))
    torch.testing.assert_close(output, reference[:2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA pinned memory')
@torch.inference_mode()
def test_mixed_decode_text_and_cached_image_keep_positions_and_deepstack(make_mm_runner):
    runner, weight, calls = make_mm_runner(True, True)
    decode = GenerationSequence(1, [10, 11, 12], [], output_len=8)
    decode.prompt_len = 2
    decode.computed_token_num = 2
    decode.to_compute_token_num = 1
    decode.mrope_delta = 5
    text = GenerationSequence(2, [20, 21, 22, 23, 24], [], output_len=8)
    text.computed_token_num = 2
    text.to_compute_token_num = 2
    media = GenerationSequence(3, [30, 126, 126, 33], [], output_len=8, mm_contents={'image': ['unused'], 'video': []})
    media.mrope_table, media.mrope_delta = mrope_segments(
        media.token_ids, [[1, 1, 2]], [], image_token_id=126, video_token_id=127, spatial_merge_size=1)
    media.computed_token_num = 1
    media.to_compute_token_num = 2
    image_embeddings = weight[30:34].clone()
    deepstack = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)
    media_of(media, [(1, 3)])
    # The item's rows sit in a slot the plan names, encoded earlier.
    place(runner, media, torch.cat([image_embeddings[1:3], deepstack[0, 1:3]], dim=1), [[5]])
    cleared, written = [], []
    runner.model._clear_deepstack_input_embeds = lambda n: cleared.append(n)
    runner.model._set_deepstack_input_embeds = lambda chunk, offset: written.append((chunk.clone(), offset))
    output, positions = runner.mm_prepare_inputs([decode, text, media], **staged([decode, text, media], 1, runner=runner))
    assert output.shape == (5, 4)  # First row is the existing decode placeholder.
    torch.testing.assert_close(output[1:3], weight[22:24])
    torch.testing.assert_close(output[3:], image_embeddings[1:3])
    # The image is one row of two tokens at prompt offset 1.
    want = torch.tensor([[7, 2, 3, 1, 1], [7, 2, 3, 1, 1], [7, 2, 3, 1, 2]])
    torch.testing.assert_close(positions, want)
    # Every prefill token in one embed.
    assert [x.tolist() for x in calls] == [[22, 23, 126, 126]]
    assert cleared == [5]
    # The prefill tokens' residuals, after the decode row; text has none.
    assert len(written) == 1 and written[0][1] == 1
    want_deepstack = torch.zeros(1, 4, 4)
    want_deepstack[:, 2:] = deepstack[:, 1:3]
    torch.testing.assert_close(written[0][0], want_deepstack)


@torch.inference_mode()
def test_visual_chunks_cross_items_prefix_hits_and_preemption(make_mm_runner):
    """A prompt's media encoded as one item into the slots the plan names,
    then read by every chunk, after a prefix hit, and again after a
    recompute encodes it anew."""
    runner, weight, calls = make_mm_runner(False, True)
    tokens = [10, 126, 126, 126, 20, 127, 127, 30, 31, 32]
    mask = torch.tensor(tokens) >= 126
    features = torch.arange(5 * 8, dtype=torch.float32).reshape(5, 8) + 1000
    encode_calls = []

    def encode(**kwargs):
        encode_calls.append(True)
        return [features[:3], features[3:]]

    runner.model.embed_multimodal = encode
    cleared, written = [], []
    runner.model._clear_deepstack_input_embeds = lambda n: cleared.append(n)
    runner.model._set_deepstack_input_embeds = lambda chunk, offset: written.append(chunk.clone())
    seq = GenerationSequence(4, tokens, [], output_len=8, mm_contents={'image': ['first', 'second'], 'video': []})
    seq._media = local_media(torch.tensor(tokens), mask, {}, None, [], b'bundle')
    seq._mm_parts, seq._core_req = None, 0
    seq._mm_precomputed = {'mm_input': {'pixel_values': torch.empty(1)}}
    assert seq._media.rows == [5] and seq._media.encode == [None]
    slots = [7, 2, 4]
    expected = weight[torch.tensor(tokens).masked_fill(mask, 0)].clone()
    expected[mask] = features[:, :4]
    full_deepstack = torch.zeros(1, len(tokens), 4)
    full_deepstack[0, mask] = features[:, 4:]
    runner._mm_encodes = [(seq, 0, slots)]
    runner.plan_reads = {0: [slots]}
    for start, end in [(2, 5), (5, 8), (8, 10)]:
        seq.computed_token_num = start
        seq.to_compute_token_num = end - start
        written.clear()
        output, positions = runner.mm_prepare_inputs([seq], **staged([seq], runner=runner))
        torch.testing.assert_close(output, expected[start:end])
        assert positions is None
        if mask[start:end].any():
            torch.testing.assert_close(written[0], full_deepstack[:, start:end])
        else:
            assert written == []
        # Encoded once, by the step whose plan named it.
        assert runner._mm_encodes == []
    assert len(encode_calls) == 1
    assert [len(ids) for ids in calls] == [3, 3, 2]
    # Preempted, its rows reclaimed: the whole history is prefilled again.
    runner._mm_pool.zero_()
    runner._mm_encodes = [(seq, 0, [1, 3, 5])]
    runner.plan_reads = {0: [[1, 3, 5]]}
    seq.prompt_len, seq.computed_token_num = len(seq.token_ids), 0
    seq.to_compute_token_num = 3
    output, _ = runner.mm_prepare_inputs([seq], **staged([seq], runner=runner))
    torch.testing.assert_close(output, expected[:3])
    assert len(encode_calls) == 2
    # Rows without slots named for them are an error, not zeros.
    runner.plan_reads = {0: [[]]}
    with pytest.raises(RuntimeError, match='without slots'):
        runner.mm_prepare_inputs([seq], **staged([seq], runner=runner))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA pinned memory')
@torch.inference_mode()
def test_disaggregated_items_read_from_their_slots(make_mm_runner):
    runner, weight, calls = make_mm_runner(True, True)
    tokens = [10, 11, 126, 126, 20, 21, 127, 127, 30]
    mask = torch.tensor(tokens) >= 126
    features = torch.arange(4 * 4, dtype=torch.float32).reshape(4, 4) + 1000
    seq = GenerationSequence(5, tokens, [], output_len=8)
    media_of(seq, [(2, 4), (6, 8)])
    # Item 0 in slot 2, item 1 in slot 0 (slots need not be in order).
    place(runner, seq, features, [[2], [0]])
    state = DisaggSeqState(
        num_items=2, item_span=[(2, 4), (6, 8)], item_ready=[True, False],
        is_multimodal_cpu=mask, prompt_len=len(tokens), item_rows=[2, 0],
    )
    runner.disagg_register(seq.seq_id, state)
    seq.mrope_table, seq.mrope_delta = mrope_segments(
        tokens, [[1, 1, 2]], [[1, 1, 2]], image_token_id=126, video_token_id=127, spatial_merge_size=1)
    expected = weight[torch.tensor(tokens).masked_fill(mask, 0)].clone()
    expected[mask] = features
    for start, end in [(0, 3), (3, 6), (6, 9)]:
        assert runner.disagg_prefill_limit(seq) >= end or start == 6
        if start == 6:
            runner.disagg_mark_ready(seq.seq_id, 1, 2, True)
        seq.computed_token_num = start
        seq.to_compute_token_num = end - start
        output, positions = runner.mm_prepare_inputs([seq], **staged([seq], runner=runner))
        torch.testing.assert_close(output, expected[start:end])
        torch.testing.assert_close(positions, torch.from_numpy(span_positions(seq.mrope_table, start, end)))
    assert [len(x) for x in calls] == [3, 3, 3]
    # Encoded again: its rows land anew before a prefill may read them.
    runner.disagg_refetch(seq.seq_id, 0)
    assert runner.disagg_prefill_limit(seq) == 2

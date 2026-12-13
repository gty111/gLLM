"""MTP refresh must consume shifted visual features, including chunk tails."""
from types import SimpleNamespace

import pytest
import torch

from gllm.runtime.model_runner import EmbeddingInfo
from gllm.runtime.sequence import GenerationSequence
from staged_rows import staged


def image_seq(sid=2):
    seq = GenerationSequence(sid, [10, 126, 126, 126, 20, 127, 127, 30], [],
                             output_len=16, mm_contents={'image': ['unused']})
    return seq


def install_visual(runner, seq):
    mask = torch.tensor(seq.token_ids) >= 126
    # Extra columns simulate deepstack; only the base visual embedding belongs
    # in the MTP embedding input, while the target hidden already includes it.
    features = torch.arange(40, dtype=torch.float32).reshape(5, 8) + 1000
    runner.embedding_cache[seq.seq_id] = EmbeddingInfo(
        multimodal_embeddings=features, is_multimodal_cpu=mask,
        prompt_positions=torch.arange(8), mrope_position_delta=0,
    )
    return mask, features


@pytest.mark.parametrize('start,end', [(0, 1), (3, 5), (7, 8)])
@torch.inference_mode()
def test_shifted_visual_span_and_final_chunk_release(make_mm_runner, start, end):
    runner, weight, _ = make_mm_runner(False, True)
    runner.mtp_enabled = True
    runner.model.mtp = SimpleNamespace(supports_visual_inputs=True)
    seq = image_seq()
    mask, features = install_visual(runner, seq)
    seq.computed_token_num, seq.to_compute_token_num = start, end - start
    runner.mm_prepare_inputs([seq], **staged([seq]))
    chunk_start, chunk_end, indices, values = runner._mtp_prefill_visual[seq.seq_id]
    assert (chunk_start, chunk_end) == (start, end)
    full = weight[torch.tensor(seq.token_ids)].clone()
    full[mask] = features[:, :4]
    shifted_end = min(end + 1, seq.prompt_len)
    actual = weight[torch.tensor(seq.token_ids[start + 1:shifted_end], dtype=torch.long)].clone()
    if indices.numel():
        actual[indices] = values
    torch.testing.assert_close(actual, full[start + 1:shifted_end])
    if end == seq.prompt_len:
        assert runner.embedding_cache[seq.seq_id].multimodal_embeddings is None
        assert runner.embedding_cache[seq.seq_id].is_multimodal_cpu is None


@torch.inference_mode()
def test_visual_patch_uses_current_batch_offsets(make_mm_runner):
    runner, _, _ = make_mm_runner(False, True)
    media = image_seq()
    media.computed_token_num, media.to_compute_token_num = 2, 2
    _, features = install_visual(runner, media)
    chunk = runner._mtp_visual_chunk(media, runner.embedding_cache[media.seq_id], 1, 2, 4)
    runner._mtp_prefill_visual = {media.seq_id: chunk}
    decode = GenerationSequence(1, [1, 2], [], output_len=8)
    decode.computed_token_num = decode.prompt_len
    data = SimpleNamespace(seqs=[decode, media], query_start_loc_cpu=torch.tensor([0, 4, 6]),
                           tokens=torch.zeros(6, dtype=torch.long))
    # The rows as the step stages them.
    data.num_decode_rows = lambda: 1
    data.row_span = lambda i: (data.seqs[i].computed_token_num,
                               data.seqs[i].computed_token_num + data.seqs[i].to_compute_token_num)
    indices, values = runner._mtp_shifted_visual_inputs(data)
    assert indices.tolist() == [4]
    torch.testing.assert_close(values, features[2:3, :4])
    media.computed_token_num = 3
    with pytest.raises(RuntimeError, match='scheduled prefill span'):
        runner._mtp_shifted_visual_inputs(data)

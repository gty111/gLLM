"""MTP refresh must consume shifted visual features, including chunk tails."""
from types import SimpleNamespace

import pytest
import torch

from gllm.runtime.sequence import GenerationSequence
from mm_slots import media_of, place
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
    media_of(seq, [(1, 4), (5, 7)])
    place(runner, seq, features, [[6, 3], [1]])
    return mask, features


@pytest.mark.parametrize('start,end', [(0, 1), (3, 5), (7, 8)])
@torch.inference_mode()
def test_shifted_visual_span(make_mm_runner, start, end):
    runner, weight, _ = make_mm_runner(False, True)
    runner.mtp_enabled = True
    runner.model.mtp = SimpleNamespace(supports_visual_inputs=True)
    seq = image_seq()
    mask, features = install_visual(runner, seq)
    seq.computed_token_num, seq.to_compute_token_num = start, end - start
    runner.mm_prepare_inputs([seq], **staged([seq], runner=runner))
    chunk_start, chunk_end, indices, values = runner._mtp_prefill_visual[0]
    assert (chunk_start, chunk_end) == (start, end)
    full = weight[torch.tensor(seq.token_ids)].clone()
    full[mask] = features[:, :4]
    shifted_end = min(end + 1, seq.prompt_len)
    actual = weight[torch.tensor(seq.token_ids[start + 1:shifted_end], dtype=torch.long)].clone()
    if indices.numel():
        actual[indices] = values
    torch.testing.assert_close(actual, full[start + 1:shifted_end])


@torch.inference_mode()
def test_shifted_visual_waits_for_a_disaggregated_lookahead_row(make_mm_runner):
    from gllm.disagg.runner_mixin import DisaggSeqState

    runner, _, _ = make_mm_runner(False, True)
    runner.mtp_enabled = True
    runner.model.mtp = SimpleNamespace(supports_visual_inputs=True)
    seq = image_seq()
    mask, _ = install_visual(runner, seq)
    runner.disagg_register(seq.seq_id, DisaggSeqState(
        num_items=2, item_span=[(1, 4), (5, 7)], item_modality=['image', 'video'],
        item_ready=[True, False], image_grid_thw=None, video_grid_thw=None,
        input_ids_cpu=torch.tensor(seq.token_ids), is_multimodal_cpu=mask,
        prompt_len=len(seq.token_ids), item_rows=[3, 0]))
    seq.computed_token_num, seq.to_compute_token_num = 3, 2
    runner.mm_prepare_inputs([seq], **staged([seq], runner=runner))
    assert runner._mtp_prefill_visual.get(0) is None


@torch.inference_mode()
def test_visual_patch_uses_current_batch_offsets(make_mm_runner):
    runner, _, _ = make_mm_runner(False, True)
    runner.mtp_enabled = True
    runner.model.mtp = SimpleNamespace(supports_visual_inputs=True)
    media = image_seq()
    media.computed_token_num, media.to_compute_token_num = 2, 2
    _, features = install_visual(runner, media)
    decode = GenerationSequence(1, [1, 2, 3], [], output_len=8)
    decode.prompt_len = decode.computed_token_num = 2
    decode.to_compute_token_num = 1
    runner.mm_prepare_inputs([decode, media], **staged([decode, media], 1, runner=runner))
    # Keyed by the media row of the batch.
    assert set(runner._mtp_prefill_visual) == {1}
    data = SimpleNamespace(seqs=[decode, media], query_start_loc_cpu=torch.tensor([0, 1, 3]),
                           tokens=torch.zeros(3, dtype=torch.long))
    # The rows as the step stages them.
    data.num_decode_rows = lambda: 1
    data.row_span = lambda i: (data.seqs[i].computed_token_num,
                               data.seqs[i].computed_token_num + data.seqs[i].to_compute_token_num)
    indices, values = runner._mtp_shifted_visual_inputs(data)
    assert indices.tolist() == [1]
    torch.testing.assert_close(values, features[2:3, :4])
    media.computed_token_num = 3
    with pytest.raises(RuntimeError, match='scheduled prefill span'):
        runner._mtp_shifted_visual_inputs(data)

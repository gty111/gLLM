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
    visual = runner._mtp_prefill_visual
    assert visual.ready and visual.tokens == end - start
    full = weight[torch.tensor(seq.token_ids)].clone()
    full[mask] = features[:, :4]
    shifted_end = min(end + 1, seq.prompt_len)
    actual = weight[torch.tensor(seq.token_ids[start + 1:shifted_end], dtype=torch.long)].clone()
    if visual.rows is not None:
        actual[visual.indices] = visual.rows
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
    assert not runner._mtp_prefill_visual.ready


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
    # Batch positions: the media row starts after the decode token.
    data = SimpleNamespace(tokens_cpu=torch.zeros(3, dtype=torch.long))
    indices, values = runner._mtp_shifted_visual_inputs(data)
    assert indices.tolist() == [1]
    torch.testing.assert_close(values, features[2:3, :4])
    data.tokens_cpu = torch.zeros(4, dtype=torch.long)
    with pytest.raises(RuntimeError, match='do not match the batch'):
        runner._mtp_shifted_visual_inputs(data)


def test_kv_sync_reads_the_plans_media_rows(monkeypatch):
    """The MTP head keeps its KV in sync unless the step shows media it
    cannot embed: the plan counts media rows, decode rows included."""
    import gllm.speculative.mtp_head as mtp_head

    monkeypatch.setattr(mtp_head, "is_first_pp_rank", lambda: True)
    runner = SimpleNamespace(model=SimpleNamespace(mtp=SimpleNamespace(supports_visual_inputs=True)),
                             _mtp_prefill_visual=None, _mtp_kv_sync_mm_warned=True)
    drafter = mtp_head.MtpHeadDrafter.__new__(mtp_head.MtpHeadDrafter)
    drafter.runner = runner
    assert drafter.kv_sync_active(SimpleNamespace(media_rows=0))
    assert drafter.kv_sync_active(SimpleNamespace(media_rows=2))
    runner._mtp_prefill_visual = SimpleNamespace(ready=False)
    assert not drafter.kv_sync_active(SimpleNamespace(media_rows=1))
    assert drafter.kv_sync_active(SimpleNamespace(media_rows=0))
    runner._mtp_prefill_visual = None
    runner.model.mtp.supports_visual_inputs = False
    assert not drafter.kv_sync_active(SimpleNamespace(media_rows=1))

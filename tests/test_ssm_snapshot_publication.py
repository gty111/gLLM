from types import SimpleNamespace

import torch
import pytest

import gllm.runtime.input_data as input_data_module
from gllm.runtime.input_data import InputData
from gllm.runtime.sequence import GenerationSequence


class _SnapshotSegment:
    def __init__(self):
        self.calls = []
        self.page2ssm_snapshot = [None] * 32
        self.page2ssm_snapshot_valid = [False] * 32

    def reserve_ssm_snapshot(self, page_num, end_tokens):
        self.calls.append((page_num, end_tokens))
        self.page2ssm_snapshot[page_num] = 7
        return 7

    def publish_ssm_snapshot(self, page_num, slot):
        if self.page2ssm_snapshot[page_num] == slot:
            self.page2ssm_snapshot_valid[page_num] = True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned metadata requires CUDA")
@pytest.mark.parametrize("pp_size", [1, 2])
def test_overlap_snapshot_is_reserved_and_published_at_launch(monkeypatch, pp_size):
    monkeypatch.setattr(input_data_module, "get_pp_size", lambda: pp_size)
    segment = _SnapshotSegment()
    manager = SimpleNamespace(
        page_size=16,
        use_mla=False,
        use_recurrent_state=True,
        use_ssm_cache=True,
        segment=segment,
    )
    data = InputData(False, manager, max_seq_length=512)
    seq = GenerationSequence(1, [1] * 256, [], output_len=8)
    seq.recurrent_state_slot = 3
    seq.to_compute_token_num = 256
    seq.page_table = list(range(16))

    # Production order: the shared recurrent-slot array first (the snapshot
    # source slot is read from it), then GDN's own snapshot metadata.
    data._cal_recurrent_state_metadata([seq])
    data._cal_ssm_metadata([seq], [0], [256])

    # Merely prebuilding an overlap batch must not mutate snapshot ownership or
    # make zero-initialized storage visible to a later prefix-cache lookup.
    assert segment.calls == ([] if pp_size == 1 else [(15, 256)])
    assert data.ssm_snapshot_write_slot_per_seq_cpu.tolist() == ([-1] if pp_size == 1 else [7])
    assert not any(segment.page2ssm_snapshot_valid)

    data._materialize_ssm_snapshot_targets()
    assert segment.calls == [(15, 256)]
    assert data.ssm_snapshot_write_slot_per_seq_cpu.tolist() == [7]
    assert data._ssm_snapshot_valid_rows == (0,)
    assert data.ssm_snapshot_src_idx_cpu.tolist() == [3]
    assert data.ssm_snapshot_dst_idx_cpu.tolist() == [7]
    assert not any(segment.page2ssm_snapshot_valid)

    # Publication is a separate post-enqueue transition.
    data.mark_ssm_snapshot_writes_enqueued()
    assert segment.page2ssm_snapshot_valid[15]
    assert data._ssm_snapshot_writes_pending == ()

@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned metadata requires CUDA")
@pytest.mark.parametrize("pp_size", [1, 2])
def test_eager_draft_decode_partition_skips_prefill_snapshot(monkeypatch, pp_size):
    """A shifted last-prompt position is draft decode, not a snapshot boundary."""
    monkeypatch.setattr(input_data_module, "get_pp_size", lambda: pp_size)
    segment = _SnapshotSegment()
    manager = SimpleNamespace(page_size=16, use_mla=False, use_recurrent_state=True,
                              use_ssm_cache=True, segment=segment)
    data = InputData(False, manager, max_seq_length=512)
    seq = GenerationSequence(1, [1] * 16, [], output_len=8)
    seq.append(2)
    seq.computed_token_num, seq.to_compute_token_num = 15, 1
    seq.recurrent_state_slot = 3
    seq.page_table = [0]
    assert not seq.computed_prompt
    data._cal_recurrent_state_metadata([seq])
    data._cal_ssm_metadata([seq], [15], [1], num_decodes=1)
    data._materialize_ssm_snapshot_targets()
    assert segment.calls == []
    assert data.ssm_snapshot_write_slot_per_seq_cpu.tolist() == [-1]
    assert data._ssm_snapshot_candidates == ()

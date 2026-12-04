"""A later pipeline stage's mirror of preempted requests."""
import pytest

from gllm.runtime.sequence import GenerationSequence
from gllm.scheduling.distributed import DriverPayloadBuilder, FollowerSeqStore


@pytest.mark.parametrize("new_pages", [[8], [8, 9], [8, 9, 10]])
def test_follower_replaces_reallocated_page_table_after_preemption(new_pages):
    builder = DriverPayloadBuilder()
    follower = FollowerSeqStore()
    request = GenerationSequence(1, [1] * 64, [], output_len=3)
    request.page_table = [2, 3]
    request.to_compute_token_num = 16
    original = follower.apply_payload(builder.build([request], []))[0]
    request.preempt()
    request.page_table = list(new_pages)
    request.to_compute_token_num = 16
    payload = builder.build([request], [])
    assert not payload.frees and not payload.registers
    assert payload.updates[0].page_table_reset == []
    resumed = follower.apply_payload(payload)[0]
    assert resumed is original
    assert resumed.page_table == new_pages
    assert builder.build([request], []).updates[0].page_table_reset is None
    builder.forget(request.seq_id)
    assert request.seq_id not in builder._last_cache_epoch

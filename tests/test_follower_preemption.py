"""A later pipeline stage's record of a request."""
import pytest

from gllm.runtime.sequence import GenerationSequence
from gllm.scheduling.distributed import FollowerSeqStore, build_register

pytestmark = pytest.mark.core


def test_follower_keeps_the_prompt_only_for_the_penalty():
    """The plans move nothing on a later stage's record: it keeps the
    prompt for the repetition-penalty mask, whose outputs arrive on the
    device."""
    request = GenerationSequence(1, list(range(10, 74)), [], output_len=3,
                                 repetition_penalty=1.2)
    mirror = FollowerSeqStore().register(build_register(request))
    assert mirror.token_ids == list(range(10, 74))
    assert mirror.raw_prompt_len == 64


def test_follower_without_history():
    request = GenerationSequence(2, [5] * 16, [], output_len=3)
    store = FollowerSeqStore()
    mirror = store.register(build_register(request))
    assert mirror.token_ids is None
    assert store.evict(2) is mirror and store.active_count() == 0

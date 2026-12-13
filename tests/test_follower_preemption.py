"""A later pipeline stage's record of a request."""
import pytest

from gllm.runtime.sequence import GenerationSequence
from gllm.scheduling.distributed import FollowerSeqStore, build_register

pytestmark = pytest.mark.core


def test_follower_history_takes_only_new_tokens():
    request = GenerationSequence(1, list(range(10, 74)), [], output_len=3,
                                 repetition_penalty=1.2)
    mirror = FollowerSeqStore().register(build_register(request))
    assert mirror.token_ids == list(range(10, 74))
    # Prompt chunks it already holds add nothing; a decode row adds its input.
    mirror.advance(0, 32, list(range(10, 42)))
    mirror.advance(32, 32, list(range(42, 74)))
    mirror.advance(64, 1, [-1])
    assert mirror.token_ids == list(range(10, 74)) + [-1]
    assert mirror.seq_len == 65 and mirror.computed_prompt


def test_follower_without_history():
    request = GenerationSequence(2, [5] * 16, [], output_len=3)
    store = FollowerSeqStore()
    mirror = store.register(build_register(request))
    mirror.advance(0, 16, [5] * 16)
    assert mirror.token_ids is None and len(mirror) == 16
    assert store.evict(2) is mirror and store.active_count() == 0

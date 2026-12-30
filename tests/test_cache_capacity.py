"""The maximum context must fit together with one request's working states."""
from types import SimpleNamespace

import pytest

from gllm._worker import ArenaGrid
from gllm.runtime.memory_manager import MemoryManager

pytestmark = pytest.mark.core


def manager(*, pages=40, state=None, speculative_num_draft_tokens=0):
    # A state block takes three pages, padding included, and a window two.
    caches = [("kv_cache", 1024)] + ([("state", 2100)] if state else [])
    if state == "ssm" and speculative_num_draft_tokens:
        caches.append(("ssm_window", 1500))
    grid = ArenaGrid([caches], 0, 16)
    grid.pages = pages
    mm = MemoryManager.__new__(MemoryManager)
    mm.cache_arena = SimpleNamespace(grid=grid)
    mm.page_size = 16
    mm.speculative_num_draft_tokens = speculative_num_draft_tokens
    mm.ssm_cache_config = object() if state == "ssm" else None
    mm.dsv4_state_cache_config = object() if state == "dsv4" else None
    return mm


@pytest.mark.parametrize("state,speculative_num_draft_tokens,lookahead,expected", [
    (None, 0, 0, 39 * 16),
    ("ssm", 3, 3, (40 - 2 * (3 + 2) - 1) * 16 - 3),
    ("ssm", 0, 0, (40 - 2 * 3 - 1) * 16),
    ("dsv4", 0, 3, (40 - 3 - 3 - 1) * 16 - 3),
])
def test_capacity_includes_aligned_states_dummy_slots_and_lookahead(
    state, speculative_num_draft_tokens, lookahead, expected
):
    mm = manager(state=state, speculative_num_draft_tokens=speculative_num_draft_tokens)
    assert mm.validate_model_max_length(expected, mtp_lookahead=lookahead) == expected
    with pytest.raises(RuntimeError, match="exceeds single-request cache capacity"):
        mm.validate_model_max_length(expected + 1, mtp_lookahead=lookahead)


def test_recurrent_only_viability_does_not_guarantee_max_context():
    # The request's state fits; the naive KV-only budget also fits 128 tokens.
    mm = manager(pages=18, state="ssm", speculative_num_draft_tokens=3)
    with pytest.raises(RuntimeError, match="Reduce --model-max-length to <= 109"):
        mm.validate_model_max_length(128, mtp_lookahead=3)


def test_an_arena_too_small_for_the_working_states_is_refused():
    mm = manager(pages=9, state="ssm", speculative_num_draft_tokens=3)
    with pytest.raises(RuntimeError, match="cannot hold the recurrent working states"):
        mm.validate_model_max_length(16, mtp_lookahead=3)

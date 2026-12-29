"""The maximum context must fit together with one request's working states."""
from types import SimpleNamespace

import pytest
import torch

from gllm._worker import ArenaGrid
from gllm.runtime.memory_manager import MemoryManager

pytestmark = pytest.mark.core


def manager(*, pages=40, state=None, speculative_num_draft_tokens=0):
    # A state block takes three pages, padding included.
    caches = [("kv_cache", 1024)] + ([("state", 2100)] if state else [])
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
    ("ssm", 3, 3, (40 - 3 - 12 - 1) * 16 - 3),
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
    # Four working states fit; the naive KV-only budget also fits 128 tokens.
    mm = manager(pages=18, state="ssm", speculative_num_draft_tokens=3)
    with pytest.raises(RuntimeError, match="Reduce --model-max-length to <= 29"):
        mm.validate_model_max_length(128, mtp_lookahead=3)


def test_an_arena_too_small_for_the_working_states_is_refused():
    mm = manager(pages=9, state="ssm", speculative_num_draft_tokens=3)
    with pytest.raises(RuntimeError, match="cannot hold the recurrent working states"):
        mm.validate_model_max_length(16, mtp_lookahead=3)


@pytest.fixture
def fixed_manager(monkeypatch):
    mm = MemoryManager(0.9, num_layers=2, dtype=torch.float32, page_size=16,
                       kv_head_num=2, kv_head_dim=8, vocab_size=1000)
    empty = torch.empty

    def allocate(size, *, dtype, device):
        assert dtype == torch.uint8 and device == "cuda"
        return empty(size, dtype=dtype)

    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(mm, "usable_free", lambda: 4 << 30)
    return mm


@pytest.mark.parametrize("context,warmup,slots", [(16, 1, 2), (17, 1, 3), (32, 5, 5)])
def test_fixed_cache_keeps_warmup_views(fixed_manager, context, warmup, slots):
    mm = fixed_manager
    mm.init(warmup_kv_pages=warmup, fixed_context=context)
    arena = mm.cache_arena
    assert arena.backing.numel() == slots * arena.grid.slot_bytes("kv_cache")
    assert mm.num_pages == slots and mm.dummy_page == 0
    keys = mm.segment.k_cache[0]
    keys.fill_(42)
    address = keys.data_ptr()
    mm.finalize_auto_capacity(0, 0)
    assert mm.segment.k_cache[0].data_ptr() == address and torch.all(keys == 42)
    assert mm.validate_model_max_length(context) == (slots - 1) * mm.page_size


def test_fixed_cache_respects_initial_and_measured_budget(fixed_manager, monkeypatch):
    mm = fixed_manager
    slot = mm._page_grid(mm._cache_layouts()).slot_bytes("kv_cache")
    monkeypatch.setattr(mm, "usable_free", lambda: (1 << 30) + 2 * slot)
    with pytest.raises(RuntimeError, match="fixed KV pages"):
        mm.init(fixed_context=17)
    mm.init(fixed_context=16)
    monkeypatch.setattr(mm, "usable_free", lambda: 2 << 30)
    mm.finalize_auto_capacity(0, 1 << 30)
    with pytest.raises(RuntimeError, match="headroom"):
        mm.finalize_auto_capacity(0, (1 << 30) + 1)

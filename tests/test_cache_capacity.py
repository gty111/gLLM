"""The maximum context must fit together with one request's working states."""
import weakref
from types import SimpleNamespace

import pytest
import torch

from gllm._worker import ArenaGrid
from gllm.runtime.memory_manager import MemoryManager, fixed_cache_reserve
from gllm.runtime.sleep_mode import SleepAllocator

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


@pytest.fixture
def cache_manager(monkeypatch):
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


@pytest.mark.parametrize("decode,sizes,growth_mib,expected_mib", [
    (0, [], 256, 64),
    (6, [], 40, 106),
    (10, [], 256, 134),
    (0, [256], 40, 71),
    (0, [2048], 256, 263),
    (6, [2048], 40, 149),
    (6, [8192, 4096], 40, 456),
])
def test_fixed_cache_reserve(decode, sizes, growth_mib, expected_mib):
    reserve = fixed_cache_reserve(200 << 20, growth_mib << 20, 28, decode, sizes, 8192)
    assert reserve == expected_mib << 20


@pytest.mark.parametrize("context,warmup,minimum", [(16, 1, 2), (17, 1, 3), (32, 5, 5)])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_fixed_capacity(cache_manager, monkeypatch, context, warmup, minimum, delta):
    mm = cache_manager
    mm.init(warmup_kv_pages=warmup, fixed_slots=warmup)
    slot = mm.cache_arena.grid.slot_bytes("kv_cache")
    temporary = weakref.ref(mm.segment.k_cache[0])
    # One byte short, exact, or one extra slot (plus a partial slot).
    extra_bytes = 2 * slot - 1 if delta == 1 else delta
    budget = (1 << 30) + (96 << 20) + minimum * slot + extra_bytes
    monkeypatch.setattr(mm, "usable_free", lambda: budget)
    options = dict(decode_buckets=0, piecewise_sizes=[], max_tokens=32)
    if delta < 0:
        with pytest.raises(RuntimeError, match="Fixed KV cache needs"):
            mm.size_fixed_cache(context, 0, 0, **options)
        assert mm.cache_arena is mm.segment is None
        return
    mm.size_fixed_cache(context, 0, 0, **options)
    assert temporary() is None
    slots = minimum + delta
    assert mm.cache_arena.backing.numel() == slots * slot
    assert mm.num_pages == slots and mm.dummy_page == 0
    keys = mm.segment.k_cache[0]
    keys.fill_(42)
    address = keys.data_ptr()
    mm.finalize_auto_capacity(0, 0)
    assert mm.segment.k_cache[0].data_ptr() == address and torch.all(keys == 42)
    assert mm.validate_model_max_length(context) == (slots - 1) * mm.page_size


def test_fixed_cache_respects_initial_and_measured_budget(cache_manager, monkeypatch):
    mm = cache_manager
    slot = mm._page_grid(mm._cache_layouts()).slot_bytes("kv_cache")
    monkeypatch.setattr(mm, "usable_free", lambda: (1 << 30) + 2 * slot)
    with pytest.raises(RuntimeError, match="headroom"):
        mm.init(fixed_slots=3)
    mm.init(fixed_slots=2)
    monkeypatch.setattr(mm, "usable_free", lambda: 2 << 30)
    mm.finalize_auto_capacity(0, 1 << 30)
    with pytest.raises(RuntimeError, match="headroom"):
        mm.finalize_auto_capacity(0, (1 << 30) + 1)


def test_fixed_cache_refuses_non_gqa(cache_manager):
    cache_manager.use_mla = True
    with pytest.raises(ValueError, match="plain GQA"):
        cache_manager.init(fixed_slots=2)


def test_fixed_cache_checks_free_after_allocation(cache_manager, monkeypatch):
    mm = cache_manager
    mm.init(fixed_slots=1)
    slot = mm.cache_arena.grid.slot_bytes("kv_cache")
    budget = (1 << 30) + (96 << 20) + 2 * slot
    readings = iter([budget, budget, (1 << 30) + (64 << 20) - 1])
    monkeypatch.setattr(mm, "usable_free", lambda: next(readings))
    with pytest.raises(RuntimeError, match="left insufficient"):
        mm.size_fixed_cache(16, 0, 0, decode_buckets=0, piecewise_sizes=[], max_tokens=16)


def test_default_cache_extends_original_mapping(cache_manager, monkeypatch):
    mm = cache_manager
    slot = mm._page_grid(mm._cache_layouts()).slot_bytes("kv_cache")
    backing = torch.zeros(6 * slot, dtype=torch.uint8)
    extended = []
    allocator = SimpleNamespace(
        granularity=1, reserve_cache=lambda size, initial: backing,
        extend_cache=lambda storage, size: extended.append((storage.data_ptr(), size)),
    )
    monkeypatch.setattr(SleepAllocator, "get", lambda: allocator)
    readings = iter([6 * slot, (1 << 30) + 4 * slot])
    monkeypatch.setattr(mm, "usable_free", lambda: next(readings))
    mm.init(warmup_kv_pages=2)
    assert not mm.fixed_cache and mm.num_pages == 2
    mm.finalize_auto_capacity(0, 0)
    assert extended == [(backing.data_ptr(), 6 * slot)]
    assert mm.num_pages == 6

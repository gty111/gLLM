"""Retention order must preserve a completed prefix across other requests."""
import random
from types import SimpleNamespace

import pytest

from gllm.runtime.cache_arena import CacheArenaAllocator
from gllm.runtime.sequence import GenerationSequence


def allocator(pages=12):
    arena = CacheArenaAllocator(pages)
    arena.register_type("kv", 1, 1)
    arena.register_type("state", 3, 1, prefer_high=True)
    return arena


def cache_and_free(arena, pages):
    arena.mark_cached("kv", reversed(pages))
    arena.free("kv", pages)


def test_clean_pages_before_recent_prefix_and_tail_before_head():
    arena = allocator(12)
    pages = arena.allocate("kv", 4)
    cache_and_free(arena, pages)
    assert arena.allocate("kv", 8) == list(range(4, 12))
    assert arena.allocate("kv", 4) == [3, 2, 1, 0]


def test_older_request_before_newer_request():
    arena = allocator(6)
    older = arena.allocate("kv", 3)
    newer = arena.allocate("kv", 3)
    cache_and_free(arena, older)
    cache_and_free(arena, newer)
    assert arena.allocate("kv", 6) == [2, 1, 0, 5, 4, 3]


def test_prefix_hit_refreshes_age_without_invalidating_contents():
    arena = allocator(6)
    evictions = []
    arena.set_evictor("kv", evictions.append)
    older = arena.allocate("kv", 3)
    newer = arena.allocate("kv", 3)
    cache_and_free(arena, older)
    cache_and_free(arena, newer)
    evictions.clear()
    for page in older:
        assert arena.allocate("kv", slot=page, retain=True) == [page]
    assert evictions == []
    cache_and_free(arena, older)
    assert arena.allocate("kv", 6) == [5, 4, 3, 2, 1, 0]


def test_aligned_state_prefers_clean_extent_over_high_cached_extent():
    arena = allocator(12)
    for page in [9, 10, 11]:
        arena.allocate("kv", slot=page)
    cache_and_free(arena, [9, 10, 11])
    assert arena.allocate("state") == [2]
    assert arena.allocate("state") == [1]
    assert arena.allocate("state") == [0]
    assert arena.allocate("state") == [3]


def test_aligned_state_reclaims_oldest_extent_and_clears_stale_priorities():
    arena = allocator(12)
    pages = arena.allocate("kv", 12)
    # The oldest extent has a low address; this overrides prefer_high.
    for start in range(0, 12, 3):
        cache_and_free(arena, pages[start:start + 3])
    assert arena.allocate("state") == [0]
    arena.free("state", [0])
    assert arena.allocate("kv", 3) == [0, 1, 2]


def test_pinned_pages_are_not_reclaimed_and_failed_batch_is_atomic():
    arena = allocator(6)
    pages = arena.allocate("kv", 6)
    cache_and_free(arena, pages[1:])
    # Only the second aligned extent is free; do not partially allocate it.
    assert arena.allocate("state", 2) is None
    assert arena.allocate("state") == [1]
    assert arena.allocate("kv", 2) == [2, 1]
    assert arena.allocate("kv") is None
    assert arena.allocate("kv", slot=0, retain=True) == [0]


def test_late_registered_type_observes_retained_cache():
    arena = allocator(6)
    pages = arena.allocate("kv", 6)
    cache_and_free(arena, pages[3:])
    arena.free("kv", pages[:3])
    arena.register_type("late", 3, 1, prefer_high=True)
    assert arena.allocate("late") == [0]


def test_repeated_exact_slot_hits_bound_stale_heap_entries():
    arena = allocator(6)
    for _ in range(1000):
        arena.allocate("kv", slot=0, retain=True)
        cache_and_free(arena, [0])
    for typ in arena._types.values():
        assert len(typ.free_heap) <= 4 * typ.num_slots + 64
    assert arena.allocate("kv", 6) == [1, 2, 3, 4, 5, 0]


def test_batch_retention_is_atomic_on_conflict_or_invalid_slot():
    arena = allocator(12)
    arena.allocate("state", slot=2)
    before = (arena._owners[:], arena.num_used_physical_pages)
    assert arena.retain_many("kv", [0, 1, 6]) is None
    assert (arena._owners, arena.num_used_physical_pages) == before
    with pytest.raises(IndexError):
        arena.retain_many("kv", [0, 1, 12])
    assert (arena._owners, arena.num_used_physical_pages) == before
    assert arena.retain_many("kv", [0, 1, 0]) == [0, 1]
    assert arena.num_used_physical_pages == before[1] + 2


@pytest.mark.parametrize("seed", range(8))
def test_batch_retention_matches_scalar_with_fragmentation_and_live_pages(seed):
    rng = random.Random(seed)
    pages = list(range(24))
    rng.shuffle(pages)
    released = pages[:18]
    hits = pages[::2] + pages[1:4]
    scalar, batch = allocator(24), allocator(24)
    events = [[], []]
    for arena, recorded in zip((scalar, batch), events):
        arena.allocate("kv", 24)
        cache_and_free(arena, released)
        for name in ("kv", "state"):
            arena.set_evictor(name, lambda slot, n=name, out=recorded: out.append((n, slot)))
    for page in hits:
        scalar.allocate("kv", slot=page, retain=True)
    batch.retain_many("kv", hits)
    assert batch._owners == scalar._owners
    assert batch._cached_pages == scalar._cached_pages
    assert batch.num_used_physical_pages == scalar.num_used_physical_pages
    # Batch eviction calls each stale view once even if several KV pages overlap.
    assert set(events[0]) == set(events[1])
    assert not any(name == "kv" for name, _ in events[1])
    for name in scalar._types:
        a, b = scalar.cache_type(name), batch.cache_type(name)
        assert a.occupied_pages == b.occupied_pages
        assert a.free_slots == b.free_slots
        assert a.live_slots == b.live_slots
        assert a.retained_slots == b.retained_slots
    for arena in (scalar, batch):
        cache_and_free(arena, list(dict.fromkeys(hits)))
    count = len(scalar.cache_type("kv").free_slots)
    assert scalar.allocate("kv", count) == batch.allocate("kv", count)


def test_batch_retention_coalesces_contiguous_candidate_updates():
    arena = allocator(120)
    pages = arena.allocate("kv", 96)
    cache_and_free(arena, pages)
    updates = []
    original = arena._update_candidates

    def record(start, end, delta):
        updates.append((start, end, delta))
        original(start, end, delta)

    arena._update_candidates = record
    arena.retain_many("kv", reversed(pages))
    assert updates == [(0, 96, 1)]


def test_batch_retention_invalidates_other_retained_views_without_callback():
    arena = allocator(12)
    arena.allocate("state", slot=0)
    arena.mark_cached("state", [0])
    arena.free("state", [0])
    arena.retain_many("kv", [1])
    assert not arena.cache_type("state").retained_slots
    assert arena._cached_pages[:3] == [0, 0, 0]
    assert arena.cache_type("kv").cached_priority[0] == 0
    assert arena.cache_type("kv").cached_priority[2] == 0


def test_batch_retains_wide_slots_and_preserves_live_ownership():
    arena = allocator(12)
    arena.allocate("state", slot=1)
    arena.retain_many("state", [0, 1, 2, 0])
    assert arena.num_used_physical_pages == 9
    assert arena.cache_type("state").live_slots == {0, 1, 2}
    assert arena.cache_type("kv").free_slots == {9, 10, 11}


def test_mark_cached_rejects_unowned_slots():
    arena = allocator()
    with pytest.raises(RuntimeError, match="unowned"):
        arena.mark_cached("kv", [0])


def test_partial_overwrite_invalidates_entire_retained_wide_view():
    arena = allocator(6)
    arena.allocate("state", slot=0)
    arena.mark_cached("state", [0])
    arena.free("state", [0])
    arena.allocate("kv", slot=0)
    # Overwriting one physical page invalidates the whole old state view;
    # the remaining bytes must not keep a phantom cache priority.
    assert arena._cached_pages[:3] == [0, 0, 0]
    assert not arena.cache_type("state").retained_slots
    assert arena.allocate("kv", 2) == [1, 2]


def test_retain_hit_avoids_per_page_cache_priority_rebuild(monkeypatch):
    arena = allocator(12)
    pages = arena.allocate("kv", 12)
    cache_and_free(arena, pages)
    updates = []
    monkeypatch.setattr(arena, "_update_cached_priorities",
                        lambda *args: updates.append(args))
    for page in pages:
        arena.allocate("kv", slot=page, retain=True)
    assert updates == []

"""Physical arena grain selection must preserve logical cache geometry."""
import pytest
import torch

from gllm.runtime.cache_arena import (
    CacheArena,
    CacheLayout,
    CacheTensorLayout,
    common_page_grid,
    select_physical_page_bytes,
)


def byte_layout(name, size):
    return CacheLayout(name, (CacheTensorLayout("data", torch.uint8, (size,)),))


def test_single_group_and_non_power_of_two_gcd():
    assert select_physical_page_bytes([byte_layout("kv", 1048576)]) == 1048576
    layouts = [byte_layout("a", 3072), byte_layout("b", 4608)]
    assert select_physical_page_bytes(layouts) == 1536


@pytest.mark.parametrize("sizes", [(1536, 2560), (16, 48)])
def test_floor_padding_preserves_tensor_views_and_exact_slot_capacity(sizes):
    layouts = [byte_layout("a", sizes[0]), byte_layout("b", sizes[1])]
    grain = select_physical_page_bytes(layouts)
    assert grain == 1024
    arena = CacheArena(torch.zeros(12 * grain, dtype=torch.uint8), grain)
    for layout in layouts:
        cache = arena.register_cache(layout)
        pages = (layout.entry_bytes + grain - 1) // grain
        assert cache.cache_type.pages_per_slot == pages
        assert cache.slot_bytes == pages * grain
        assert cache.entry_bytes == layout.entry_bytes
        assert cache.num_slots == 12 // pages
        view = cache.tensor("data")
        assert view.shape == (12 // pages, layout.entry_bytes)
        assert view.stride(0) == pages * grain
        view[-1].fill_(37)
        assert torch.all(view[-1] == 37)
    a = arena.allocator.allocate("a")[0]
    arena.cache("a").tensor("data")[a].fill_(19)
    b = arena.allocator.allocate("b")[0]
    arena.cache("b").tensor("data")[b].fill_(23)
    assert torch.all(arena.cache("a").tensor("data")[a] == 19)
    arena.allocator.free("b", [b])
    arena.allocator.free("a", [a])
    assert arena.allocator.num_used_physical_pages == 0


def test_floor_keeps_mixed_scalar_banks_aligned():
    layout = CacheLayout("mixed", (
        CacheTensorLayout("tiny", torch.uint8, (1,)),
        CacheTensorLayout("wide", torch.float64, (3,)),
    ))
    grain = select_physical_page_bytes([layout], min_page_bytes=1025)
    assert grain == 1040
    arena = CacheArena(torch.zeros(4 * grain, dtype=torch.uint8), grain)
    cache = arena.register_cache(layout)
    view = cache.tensor("wide")
    assert view.stride(0) * view.element_size() == grain
    assert view.data_ptr() % 8 == 0
    view[3].fill_(42)
    assert torch.all(view[3] == 42)


@pytest.mark.parametrize("layouts,minimum", [([], 1024), ([byte_layout("a", 16)], 0)])
def test_invalid_grain_selection_is_rejected(layouts, minimum):
    with pytest.raises(ValueError):
        select_physical_page_bytes(layouts, min_page_bytes=minimum)


def _stage_entries(attn_layers, gdn_layers):
    # Per-layer sizes of a small hybrid model; stages own different layers.
    return {"kv_cache": attn_layers * 32768, "ssm_state": gdn_layers * 1056768,
            "ssm_snapshot": gdn_layers * 1056768}


@pytest.mark.parametrize("stages", [
    [(3, 9), (4, 8)],
    [(1, 11), (5, 7), (6, 0 + 6)],
])
def test_pipeline_stages_share_one_slot_grid(stages):
    """A slot id names the same physical pages on every stage: each cache
    spans the same number of pages, and every entry still fits."""
    entries = [_stage_entries(a, g) for a, g in stages]
    grids = [common_page_grid(entries, 16, rank) for rank in range(len(stages))]
    spans = [{name: padded[name] // page for name in padded} for page, padded in grids]
    assert all(s == spans[0] for s in spans)
    for (page, padded), own in zip(grids, entries):
        assert page % 16 == 0 and page >= 1024
        for name, size in own.items():
            assert padded[name] % page == 0 and padded[name] >= size
            # No more padding than the cache's largest relative size needs,
            # plus rounding: a page, and the alignment of each page.
            ratio = max(e[name] / e["kv_cache"] for e in entries)
            pages = padded[name] // page
            assert padded[name] <= ratio * own["kv_cache"] * (1 + 1e-9) + page + 16 * pages


def test_pipeline_slot_grid_registers_identical_spans():
    entries = [_stage_entries(3, 9), _stage_entries(4, 8)]
    types = []
    for rank in range(2):
        page, padded = common_page_grid(entries, 16, rank)
        arena = CacheArena(torch.empty(64 * padded["kv_cache"], dtype=torch.uint8), page)
        for name, size in entries[rank].items():
            arena.register_cache(byte_layout(name, size), entry_bytes=padded[name])
        types.append({name: arena.allocator.cache_type(name).pages_per_slot
                      for name in entries[rank]}
                     | {"pages": arena.allocator.num_physical_pages})
    assert types[0] == types[1]


def test_pipeline_slot_grid_refuses_different_caches():
    with pytest.raises(ValueError, match="different caches"):
        common_page_grid([{"kv_cache": 1024}, {"kv_cache": 1024, "ssm_state": 4096}], 16, 0)

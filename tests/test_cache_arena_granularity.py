"""Tensor views over the arena's slot grid (the grid itself is tested in Rust)."""
import pytest
import torch

from gllm.runtime.cache_arena import CacheArena, CacheLayout, CacheTensorLayout, page_grid


def byte_layout(name, size):
    return CacheLayout(name, (CacheTensorLayout("data", torch.uint8, (size,)),))


@pytest.mark.parametrize("sizes", [(1536, 2560), (16, 48), (3072, 4608)])
def test_padded_slots_keep_every_view_apart(sizes):
    layouts = [byte_layout("a", sizes[0]), byte_layout("b", sizes[1])]
    grid = page_grid(layouts)
    arena = CacheArena(torch.zeros(12 * grid.page_bytes, dtype=torch.uint8), grid)
    for layout in layouts:
        cache = arena.register_cache(layout)
        assert cache.slot_bytes == grid.span(layout.name) * grid.page_bytes
        assert cache.num_slots == cache.capacity_slots == 12 // grid.span(layout.name)
        view = cache.tensor("data")
        assert view.shape == (cache.num_slots, layout.entry_bytes)
        assert view.stride(0) == cache.slot_bytes
        # A slot is exactly the physical pages its id names.
        arena.backing.zero_()
        view[1].fill_(37)
        written = arena.backing.nonzero().flatten()
        assert written[0] == cache.slot_bytes and len(written) == layout.entry_bytes
    with pytest.raises(ValueError, match="already exists"):
        arena.register_cache(layouts[0])


def test_mixed_scalar_banks_are_aligned_and_do_not_overlap():
    layout = CacheLayout("mixed", (
        CacheTensorLayout("tiny", torch.uint8, (1,)),
        CacheTensorLayout("wide", torch.float64, (3, 2)),
    ))
    grid = page_grid([layout])
    arena = CacheArena(torch.zeros(4 * grid.page_bytes, dtype=torch.uint8), grid)
    cache = arena.register_cache(layout)
    wide, tiny = cache.tensor("wide"), cache.tensor("tiny")
    assert wide.shape == (4, 3, 2) and wide.stride()[1:] == (2, 1)
    assert wide.stride(0) * 8 == grid.page_bytes
    assert wide.storage_offset() == 1
    wide[3].copy_(torch.arange(6.0).reshape(3, 2))
    tiny[3].fill_(7)
    assert torch.equal(wide[3], torch.arange(6.0, dtype=torch.float64).reshape(3, 2))
    assert not wide[:3].any()


def test_only_the_committed_prefix_has_slots():
    layout = byte_layout("kv", 2048)
    grid = page_grid([layout])
    arena = CacheArena(torch.zeros(10 * 2048, dtype=torch.uint8), grid)
    arena.commit(4 * 2048)
    cache = arena.register_cache(layout)
    # The views cover the reserved range from the start, so growing the
    # arena moves nothing a CUDA graph captured.
    assert (cache.num_slots, cache.capacity_slots, arena.mapped.numel()) == (4, 10, 8192)
    arena.commit(9 * 2048)
    assert (cache.num_slots, cache.capacity_slots) == (9, 10)
    for bad in (0, 100, 11 * 2048):
        with pytest.raises(ValueError):
            arena.commit(bad)


def test_a_cache_the_grid_was_not_built_with_takes_whole_pages():
    grid = page_grid([byte_layout("kv", 4096)])
    arena = CacheArena(torch.zeros(12 * 4096, dtype=torch.uint8), grid)
    media = arena.register_cache(byte_layout("media", 5000))
    assert (grid.page_bytes, media.slot_bytes, media.num_slots) == (4096, 8192, 6)


def test_ranks_agree_on_a_grid_from_what_they_gather():
    """Pipeline stages of unequal layers: the same slots, their own sizes."""
    stages = [[byte_layout("kv", k * 32768), byte_layout("state", s * 1056768)]
              for k, s in ((3, 9), (4, 8))]
    sent = []
    for layouts in stages:
        page_grid(layouts, lambda local: sent.append(local) or [local])
    grids = [page_grid(layouts, lambda _: sent, rank) for rank, layouts in enumerate(stages)]
    for name in ("kv", "state"):
        assert grids[0].span(name) == grids[1].span(name)
    for grid, layouts in zip(grids, stages):
        arena = CacheArena(torch.empty(64 * grid.slot_bytes("kv"), dtype=torch.uint8), grid)
        assert [arena.register_cache(x).num_slots for x in layouts] == [
            grids[0].slots("kv"), grids[0].slots("state")]
    with pytest.raises(ValueError, match="different caches"):
        page_grid(stages[0], lambda local: [local, (local[0][:1], 16)])

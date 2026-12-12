"""Extensible GPU cache arena with typed, strided tensor views.

The arena owns one byte tensor and divides it into fixed-size physical pages.
Cache consumers register a *type* describing the number of physical pages in
one logical slot.  Types can have different slot sizes and can reuse the same
bytes at different times; KV and recurrent state are merely the first two
users of this mechanism.

Every type uses an aligned fixed-stride slot grid.  That gives kernels a stable
base pointer and stride (required by CUDA Graph) while the allocator decides
which slots are physically live.  An eviction callback lets a cache type drop
unpinned metadata when another type claims overlapping bytes.
"""

from dataclasses import dataclass
from math import ceil, gcd, lcm
from typing import Dict, Iterable, List, Optional, Tuple

import torch

from gllm.runtime.native_cache_arena import (
    NativeCacheArenaAllocator as CacheArenaAllocator,
    NativeCacheType as ArenaCacheType,
)
from gllm.utils import get_dtype_bytes


def _numel(shape) -> int:
    value = 1
    for dim in shape:
        value *= int(dim)
    return value


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class CacheTensorLayout:
    """One tensor bank stored inside every logical cache entry."""

    name: str
    dtype: torch.dtype
    shape: Tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(int(dim) for dim in self.shape))
        if not self.name or any(dim <= 0 for dim in self.shape):
            raise ValueError((self.name, self.shape))

    @property
    def nbytes(self) -> int:
        return _numel(self.shape) * get_dtype_bytes(self.dtype)


@dataclass(frozen=True)
class CacheLayout:
    """Complete layout of one registered logical cache slot.

    A cache can contain several banks that share one lifetime and page id. For
    example, explicit attention registers K and V banks, while DSA registers
    its MLA latent plus BF16 and FP8 index banks as one cache entry.
    """

    name: str
    tensors: Tuple[CacheTensorLayout, ...]
    prefer_high: bool = False

    def __post_init__(self):
        object.__setattr__(self, "tensors", tuple(self.tensors))
        names = [tensor.name for tensor in self.tensors]
        if not self.name or not names or len(names) != len(set(names)):
            raise ValueError((self.name, names))

    def packed_offsets(self) -> Dict[str, int]:
        offsets: Dict[str, int] = {}
        offset = 0
        for tensor in self.tensors:
            offset = _align_up(offset, get_dtype_bytes(tensor.dtype))
            offsets[tensor.name] = offset
            offset += tensor.nbytes
        return offsets

    @property
    def entry_bytes(self) -> int:
        offsets = self.packed_offsets()
        # Keep every physical entry suitable for a later registered cache with
        # wider scalar types. This also makes entry strides friendly to vector
        # loads without imposing alignment rules on individual consumers.
        alignment = max(16, *(get_dtype_bytes(tensor.dtype) for tensor in self.tensors))
        last = self.tensors[-1]
        return _align_up(offsets[last.name] + last.nbytes, alignment)


def select_physical_page_bytes(
    layouts: Iterable[CacheLayout], *, min_page_bytes: int = 1024
) -> int:
    """Choose one fixed accounting grain before allocating the arena.

    Use the GCD of logical entry sizes when it meets the metadata-budget
    floor. Below the floor, registration rounds each entry up to whole
    physical pages; the logical tensor shape and packed bank offsets remain
    unchanged. Include scalar alignment so every slot has valid typed views.
    """
    layouts = tuple(layouts)
    if not layouts or min_page_bytes <= 0:
        raise ValueError("cache layouts and a positive minimum page size are required")
    alignment = layout_alignment(layouts)
    common = gcd(*(layout.entry_bytes for layout in layouts))
    floor = _align_up(min_page_bytes, alignment)
    return common if common >= floor else floor


def layout_alignment(layouts: Iterable[CacheLayout]) -> int:
    """The scalar alignment every physical page must keep."""
    return lcm(16, *(
        get_dtype_bytes(tensor.dtype)
        for layout in layouts for tensor in layout.tensors
    ))


def common_page_grid(
    entries_by_rank: List[Dict[str, int]],
    alignment: int,
    rank: int,
    *,
    reference: str = "kv_cache",
    min_page_bytes: int = 1024,
) -> Tuple[int, Dict[str, int]]:
    """One slot grid for ranks whose caches differ in size.

    Cache ids are chosen once (by the scheduler on the first pipeline stage)
    and used on every stage, whose layers, and so cache entry sizes, differ.
    A slot id names the same physical pages on every rank only if each cache
    spans the same number of physical pages everywhere. Each cache takes the
    largest size relative to ``reference`` over the ranks, so a rank pads the
    caches that are relatively smaller on it; each rank then picks the
    smallest page that fits its own entries. Returns this rank's physical
    page size and padded entry size per cache.
    """
    names = list(entries_by_rank[0])
    if any(list(entries) != names for entries in entries_by_rank):
        raise ValueError(f"ranks register different caches: {entries_by_rank}")
    floor = _align_up(min_page_bytes, alignment)

    def natural_page(entries):
        common = gcd(*entries.values())
        common = _align_up(common, alignment) if common % alignment else common
        return common if common >= floor else floor

    # The finest grain any rank would use on its own for the reference cache.
    spans = {reference: max(
        ceil(entries[reference] / natural_page(entries)) for entries in entries_by_rank
    )}
    for name in names:
        if name == reference:
            continue
        # Exact rational maximum of entry / reference over the ranks.
        num, den = max(
            ((entries[name], entries[reference]) for entries in entries_by_rank),
            key=lambda pair: pair[0] / pair[1],
        )
        spans[name] = max(1, -(-spans[reference] * num // den))
    entries = entries_by_rank[rank]
    page = max(ceil(entries[name] / spans[name]) for name in names)
    page = max(_align_up(page, alignment), floor)
    return page, {name: spans[name] * page for name in names}


class RegisteredCache:
    """A registered cache layout and its stable tensor views."""

    def __init__(
        self,
        arena: "CacheArena",
        layout: CacheLayout,
        cache_type: ArenaCacheType,
    ):
        self.arena = arena
        self.layout = layout
        self.cache_type = cache_type
        offsets = layout.packed_offsets()
        self._tensors = {
            tensor.name: arena.entry_view(
                layout.name,
                tensor.dtype,
                tensor.shape,
                entry_offset_bytes=offsets[tensor.name],
            )
            for tensor in layout.tensors
        }

    @property
    def name(self) -> str:
        return self.layout.name

    @property
    def num_slots(self) -> int:
        return self.cache_type.num_slots

    @property
    def capacity_slots(self) -> int:
        return self.arena.backing.numel() // self.slot_bytes

    @property
    def entry_bytes(self) -> int:
        return self.layout.entry_bytes

    @property
    def slot_bytes(self) -> int:
        """Physical slot stride, including any page-grain padding."""
        return self.cache_type.pages_per_slot * self.arena.physical_page_bytes

    def tensor(self, name: str) -> torch.Tensor:
        try:
            return self._tensors[name]
        except KeyError as exc:
            raise KeyError(f"cache {self.name!r} has no tensor {name!r}") from exc

    def slot_allocator(self) -> "ArenaSlotAllocator":
        return ArenaSlotAllocator(self.arena, self.name)


class CacheArena:
    """One GPU storage allocation plus its generic physical-page allocator."""

    def __init__(
        self, backing: torch.Tensor, physical_page_bytes: int,
        *, committed_bytes: Optional[int] = None,
    ):
        if backing.dtype != torch.uint8 or not backing.is_contiguous():
            raise ValueError("cache arena backing must be contiguous uint8")
        if physical_page_bytes <= 0 or backing.numel() % physical_page_bytes:
            raise ValueError((backing.numel(), physical_page_bytes))
        self.backing = backing
        self.physical_page_bytes = int(physical_page_bytes)
        if committed_bytes is None:
            committed_bytes = backing.numel()
        if not 0 < committed_bytes <= backing.numel() or committed_bytes % physical_page_bytes:
            raise ValueError(committed_bytes)
        self.allocator = CacheArenaAllocator(committed_bytes // physical_page_bytes)
        self._registered_caches: Dict[str, RegisteredCache] = {}

    @property
    def mapped(self) -> torch.Tensor:
        """The backing's mapped prefix, which holds every page; the rest of
        the reserved range has no memory behind it."""
        return self.backing[: self.allocator.num_physical_pages * self.physical_page_bytes]

    def expand_startup_capacity(self, committed_bytes: int) -> None:
        """Publish a larger mapped prefix before requests can enter the arena."""
        pages = committed_bytes // self.physical_page_bytes
        if (
            committed_bytes % self.physical_page_bytes
            or committed_bytes > self.backing.numel()
            or pages < self.allocator.num_physical_pages
        ):
            raise ValueError(committed_bytes)
        if pages == self.allocator.num_physical_pages:
            return
        allocator = CacheArenaAllocator(pages)
        for name in self.allocator.cache_type_names:
            old = self.allocator.cache_type(name)
            allocator.register_type(
                name, old.entry_bytes, self.physical_page_bytes, prefer_high=old.prefer_high,
            )
        for name in self.allocator.cache_type_names:
            old = self.allocator.cache_type(name)
            if old.retained_slots:
                raise RuntimeError("Cannot resize an arena with retained prefixes")
            for slot in old.live_slots:
                if allocator.allocate(name, slot=slot) != [slot]:
                    raise RuntimeError(f"Could not preserve reserved {name} slot {slot}")
        for name in self.allocator.cache_type_names:
            old = self.allocator.cache_type(name)
            new = allocator.cache_type(name)
            new.evictor = old.evictor
            new.reclaimer = old.reclaimer
            new.reclaimable_count = old.reclaimable_count
        self.allocator = allocator
        for name, cache in self._registered_caches.items():
            cache.cache_type = allocator.cache_type(name)

    def register_cache(
        self, layout: CacheLayout, *, entry_bytes: Optional[int] = None
    ) -> RegisteredCache:
        """Register a multi-bank cache and materialize all of its views.

        ``entry_bytes`` pads each entry past the layout's own size.
        """
        if layout.name in self._registered_caches:
            raise ValueError(f"arena cache {layout.name!r} already exists")
        if entry_bytes is not None and entry_bytes < layout.entry_bytes:
            raise ValueError((layout.name, entry_bytes, layout.entry_bytes))
        cache_type = self.register_cache_type(
            layout.name,
            layout.entry_bytes if entry_bytes is None else entry_bytes,
            prefer_high=layout.prefer_high,
        )
        cache = RegisteredCache(self, layout, cache_type)
        self._registered_caches[layout.name] = cache
        return cache

    def cache(self, name: str) -> RegisteredCache:
        try:
            return self._registered_caches[name]
        except KeyError as exc:
            raise KeyError(f"unknown registered cache {name!r}") from exc

    def register_cache_type(
        self,
        name: str,
        entry_bytes: int,
        *,
        prefer_high: bool = False,
    ) -> ArenaCacheType:
        return self.allocator.register_type(
            name,
            entry_bytes,
            self.physical_page_bytes,
            prefer_high=prefer_high,
        )

    def entry_view(
        self,
        name: str,
        dtype: torch.dtype,
        trailing_shape,
        *,
        entry_offset_bytes: int = 0,
    ) -> torch.Tensor:
        """Return ``[num_slots, *trailing_shape]`` over a cache-type grid."""
        cache_type = self.allocator.cache_type(name)
        item_size = get_dtype_bytes(dtype)
        if entry_offset_bytes % item_size:
            raise ValueError((entry_offset_bytes, dtype))
        numel = 1
        for dim in trailing_shape:
            numel *= int(dim)
        if entry_offset_bytes + numel * item_size > cache_type.entry_bytes:
            raise ValueError(
                f"view exceeds {name} entry: offset={entry_offset_bytes}, "
                f"bytes={numel * item_size}, entry={cache_type.entry_bytes}"
            )
        inner_stride = []
        running = 1
        for dim in reversed(tuple(trailing_shape)):
            inner_stride.append(running)
            running *= int(dim)
        return self.strided_view(
            dtype,
            (
                self.backing.numel() // (cache_type.pages_per_slot * self.physical_page_bytes),
                *tuple(trailing_shape),
            ),
            (
                cache_type.pages_per_slot * self.physical_page_bytes // item_size,
                *reversed(inner_stride),
            ),
            storage_offset_bytes=entry_offset_bytes,
        )

    def strided_view(
        self,
        dtype: torch.dtype,
        shape,
        stride,
        *,
        storage_offset_bytes: int = 0,
    ) -> torch.Tensor:
        """Build an arbitrary stable tensor layout over the arena storage.

        ``entry_view`` covers the common slot-major layout. This lower-level
        primitive supports cache shapes with additional leading axes (for
        example layer-major recurrent state) without teaching the allocator
        about those axes.
        """
        item_size = get_dtype_bytes(dtype)
        if storage_offset_bytes % item_size:
            raise ValueError((storage_offset_bytes, dtype))
        return torch.as_strided(
            self.backing.view(dtype),
            size=tuple(shape),
            stride=tuple(stride),
            storage_offset=storage_offset_bytes // item_size,
        )


class ArenaSlotAllocator:
    """``IDAllocator``-compatible facade for one registered cache type."""

    def __init__(self, arena: CacheArena, cache_type: str):
        self.arena = arena
        self.cache_type = cache_type

    @property
    def size(self):
        return self.arena.allocator.cache_type(self.cache_type).num_slots

    def allocate(self, id: Optional[int] = None):
        slots = self.arena.allocator.allocate(
            self.cache_type, slot=id, retain=id is not None
        )
        if slots is None:
            raise RuntimeError(f"no free {self.cache_type} arena slot")
        return slots[0]

    def free(self, id: int):
        self.arena.allocator.free(self.cache_type, [id])

    def retain_many(self, ids: Iterable[int]) -> None:
        if self.arena.allocator.retain_many(self.cache_type, ids) is None:
            raise RuntimeError(f"cannot retain occupied {self.cache_type} arena slots")

    def free_many(self, ids: Iterable[int]) -> None:
        """Return a cohort in one allocator transaction.

        Sequence teardown commonly releases a contiguous KV page table.  The
        arena allocator can coalesce those physical extents before updating
        every registered cache-type grid, which is lost when callers invoke
        ``free`` once per page.
        """
        self.arena.allocator.free(self.cache_type, ids)

    def is_free(self, id: int) -> bool:
        return self.arena.allocator.is_free(self.cache_type, id)

    def get_num_used_ids(self):
        return self.arena.allocator.num_used_physical_pages

    def get_num_free_ids(self):
        return self.arena.allocator.num_available_slots(self.cache_type)

"""One GPU allocation shared by every persistent cache, as typed tensor views.

The KV cache, recurrent state and encoded media rows all live in one byte
tensor. Each registers a :class:`CacheLayout`, the tensors stored in one of its
slots, and gets views over an aligned fixed-stride slot grid: kernels see a
stable base pointer and stride (required by CUDA Graph) whichever slots are in
use. The same bytes serve different caches at different times.

Sizes only: how the bytes divide into physical pages and slots is Rust's
:class:`gllm._worker.ArenaGrid`, and who holds a slot is the engine core's.
"""

from dataclasses import dataclass
from math import lcm
from typing import Callable, Dict, Iterable, List, Tuple

import torch

from gllm._worker import ArenaGrid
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


def page_grid(
    layouts: Iterable[CacheLayout],
    all_gather: Callable[[object], List[object]] = lambda local: [local],
    rank: int = 0,
) -> ArenaGrid:
    """The slot grid of an arena holding ``layouts``: the KV cache, then the
    working recurrent state and its snapshots if the model has any. Ranks
    whose caches differ in size (pipeline stages) agree on one grid."""
    layouts = tuple(layouts)
    # Every physical page must keep the alignment of every scalar.
    alignment = lcm(16, *(
        get_dtype_bytes(tensor.dtype) for layout in layouts for tensor in layout.tensors
    ))
    entries = [(layout.name, layout.entry_bytes) for layout in layouts]
    ranks = all_gather((entries, alignment))
    return ArenaGrid([e for e, _ in ranks], rank, lcm(*(a for _, a in ranks)))


class RegisteredCache:
    """A registered cache layout and its stable tensor views."""

    def __init__(self, arena: "CacheArena", layout: CacheLayout):
        self.arena = arena
        self.layout = layout
        self.name = layout.name
        # Physical slot stride, including any padding to whole pages.
        self.slot_bytes = arena.grid.slot_bytes(layout.name)
        if self.slot_bytes < layout.entry_bytes:
            raise ValueError((layout.name, self.slot_bytes, layout.entry_bytes))
        # Rows of the views: slots of the reserved range, mapped or not.
        self.capacity_slots = arena.backing.numel() // self.slot_bytes
        offsets = layout.packed_offsets()
        self._tensors = {
            tensor.name: self._view(tensor, offsets[tensor.name])
            for tensor in layout.tensors
        }

    def _view(self, tensor: CacheTensorLayout, offset: int) -> torch.Tensor:
        """``[capacity_slots, *tensor.shape]``, ``offset`` bytes into each slot."""
        item = get_dtype_bytes(tensor.dtype)
        stride = [1]
        for dim in reversed(tensor.shape[1:]):
            stride.append(stride[-1] * dim)
        return torch.as_strided(
            self.arena.backing.view(tensor.dtype),
            size=(self.capacity_slots, *tensor.shape),
            stride=(self.slot_bytes // item, *reversed(stride[:len(tensor.shape)])),
            storage_offset=offset // item,
        )

    @property
    def entries(self) -> torch.Tensor:
        """Every slot's bytes, ``[capacity_slots, entry_bytes]``."""
        return self.arena.backing.as_strided(
            (self.capacity_slots, self.layout.entry_bytes), (self.slot_bytes, 1))

    @property
    def num_slots(self) -> int:
        """Slots backed by memory."""
        return self.arena.grid.slots(self.name)

    def tensor(self, name: str) -> torch.Tensor:
        try:
            return self._tensors[name]
        except KeyError as exc:
            raise KeyError(f"cache {self.name!r} has no tensor {name!r}") from exc


class CacheArena:
    """The GPU storage every cache's views share, divided by ``grid``."""

    def __init__(self, backing: torch.Tensor, grid: ArenaGrid):
        if backing.dtype != torch.uint8 or not backing.is_contiguous():
            raise ValueError("cache arena backing must be contiguous uint8")
        self.backing = backing
        self.grid = grid
        self._caches: Dict[str, RegisteredCache] = {}
        self.commit(backing.numel())

    def commit(self, size: int) -> None:
        """Only the first ``size`` bytes have memory behind them."""
        if not 0 < size <= self.backing.numel() or size % self.grid.page_bytes:
            raise ValueError((size, self.backing.numel(), self.grid.page_bytes))
        self.grid.pages = size // self.grid.page_bytes

    @property
    def mapped(self) -> torch.Tensor:
        """The backing's mapped prefix, which holds every page; the rest of
        the reserved range has no memory behind it."""
        return self.backing[: self.grid.pages * self.grid.page_bytes]

    def register_cache(self, layout: CacheLayout) -> RegisteredCache:
        """Materialize the views of a cache. One the grid was not built with
        takes slots of whole pages of the size already chosen."""
        if layout.name in self._caches:
            raise ValueError(f"arena cache {layout.name!r} already exists")
        if layout.name not in self.grid:
            self.grid.add(layout.name, layout.entry_bytes)
        cache = self._caches[layout.name] = RegisteredCache(self, layout)
        return cache

    def cache(self, name: str) -> RegisteredCache:
        try:
            return self._caches[name]
        except KeyError as exc:
            raise KeyError(f"unknown registered cache {name!r}") from exc

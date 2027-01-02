"""Checkpoint tensors served as views of large blocks read by the Rust core."""
import os
import threading
from collections import OrderedDict
from typing import Dict, Iterable, Optional, Tuple

import torch

from gllm._worker import Checkpoint

_WINDOW_BYTES = 256 << 20
# Windows kept on the device: a layer's tensors span a few, and loaders visit
# them in parameter order rather than file order.
_CACHE_BYTES = 4 << 30
_STAGING_BYTES = 128 << 20
_READ_THREADS = 16

_DTYPES = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "U16": torch.uint16,
    "I32": torch.int32,
    "U32": torch.uint32,
    "I64": torch.int64,
    "U64": torch.uint64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E8M0": torch.float8_e8m0fnu,
}


class LazySafetensors:
    """Read-only mapping from tensor name to checkpoint tensor.

    A lookup returns a view of a *window*: a few hundred MB of the checkpoint
    read in one go and copied to the device, so a loader's slicing and fusing
    run there and a checkpoint of many small tensors costs no more than its
    bytes. Recent windows are kept; an evicted one lives on while a view of it
    does, and is read again if needed later. Safe to use from several threads.
    """

    def __init__(
        self,
        index: Dict[str, Tuple[str, str]],
        *,
        layers: Optional[Tuple[int, int]] = None,
        experts: Optional[Tuple[int, int]] = None,
        device: Optional[str] = None,
    ):
        """``index`` maps a name to ``(shard path, checkpoint key)``. ``layers``
        (range) and ``experts`` (rank, size) are this rank's share of the
        model, so that what it never asks for is not read along."""
        shards = sorted({path for path, _ in index.values()})
        number = {path: i for i, path in enumerate(shards)}
        self._keys = {name: key for name, (_, key) in index.items()}
        self._files = {name: path for name, (path, _) in index.items()}
        self._open(shards, [(key, number[path]) for path, key in index.values()],
                   layers, experts, device)

    @classmethod
    def from_shards(cls, shards: Iterable[str], **kwargs) -> "LazySafetensors":
        """Every tensor of ``shards``; a name in two of them is an error."""
        self = cls.__new__(cls)
        self._open(list(shards), None, kwargs.get("layers"), kwargs.get("experts"),
                   kwargs.get("device"))
        self._keys = {name: name for name in self._checkpoint.names()}
        self._files = None
        return self

    @property
    def files(self) -> Dict[str, str]:
        """The file each tensor is in, for a reader of slices of one."""
        if self._files is None:
            from safetensors import safe_open

            self._files = {}
            for shard in self._shards:
                with safe_open(shard, framework="pt") as handle:
                    self._files.update(dict.fromkeys(handle.keys(), shard))
        return self._files

    def _open(self, shards, names, layers, experts, device) -> None:
        self._shards = shards
        self._checkpoint = Checkpoint(shards, _WINDOW_BYTES, names, layers, experts)
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._windows: "OrderedDict[int, torch.Tensor]" = OrderedDict()
        self._cached_bytes = 0
        self._staging = None
        # Blocks come and go in a pool of their own: in the caller's, weights
        # allocated later would settle in freed ones and pin them.
        self._pool = None
        self._lock = threading.Lock()
        self.bytes_read = 0

    def __contains__(self, name: str) -> bool:
        return name in self._keys

    def __iter__(self):
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)

    def keys(self):
        return self._keys.keys()

    def items(self):
        for name in self._keys:
            yield name, self[name]

    def __getitem__(self, name: str) -> torch.Tensor:
        window, offset, nbytes, dtype, shape = self._checkpoint.locate(self._keys[name])
        if dtype not in _DTYPES:
            raise ValueError(f"checkpoint tensor {name!r} has unsupported dtype {dtype}")
        if nbytes == 0:
            return torch.empty(shape, dtype=_DTYPES[dtype], device=self._device)
        with self._lock:
            data = self._windows.get(window)
            if data is None:
                data = self._load(window)
            else:
                self._windows.move_to_end(window)
        return data[offset:offset + nbytes].view(_DTYPES[dtype]).view(shape)

    def _load(self, window: int) -> torch.Tensor:
        nbytes = self._checkpoint.window_bytes(window)
        budget, device = _CACHE_BYTES, self._device
        if device != "cpu":
            # Free memory includes what evicted windows gave back to the pool.
            free = torch.cuda.mem_get_info()[0] + (
                torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
            budget = min(budget, free // 4)
            if nbytes > free // 2:
                device = "cpu"  # one huge tensor: its loader copies slices of it
        while self._windows and self._cached_bytes + nbytes > budget:
            _, old = self._windows.popitem(last=False)
            self._cached_bytes -= old.numel()
            del old
        if device == "cpu":
            data = torch.empty(nbytes, dtype=torch.uint8)
            self._checkpoint.read(window, 0, data.numpy(), _READ_THREADS)
        else:
            if self._pool is None:
                self._pool = torch.cuda.MemPool()
            with torch.cuda.use_mem_pool(self._pool):
                # Equal sizes let the pool reuse an evicted window's block.
                data = torch.empty(max(nbytes, _WINDOW_BYTES), dtype=torch.uint8, device=device)
            self._stream(window, data, nbytes)
        self._windows[window] = data
        self._cached_bytes += data.numel()
        self.bytes_read += nbytes
        return data

    def _stream(self, window: int, data: torch.Tensor, nbytes: int) -> None:
        """Read ``window`` into device memory through two pinned buffers, one
        filled while the other is copied."""
        if self._staging is None:
            self._staging = [
                (torch.empty(_STAGING_BYTES, dtype=torch.uint8, pin_memory=True), torch.cuda.Event())
                for _ in range(2)
            ]
        for i, start in enumerate(range(0, nbytes, _STAGING_BYTES)):
            buffer, copied = self._staging[i % 2]
            copied.synchronize()
            part = buffer[:min(_STAGING_BYTES, nbytes - start)]
            self._checkpoint.read(window, start, part.numpy(), _READ_THREADS)
            data[start:start + part.numel()].copy_(part, non_blocking=True)
            copied.record()

    def close(self) -> None:
        for _, copied in self._staging or ():
            copied.synchronize()
        self._windows.clear()
        self._cached_bytes = 0
        self._staging = None
        self._pool = None  # returns its memory to the device


def shard_paths(path: str) -> Optional[Dict[str, Tuple[str, str]]]:
    """The checkpoint's own index as ``name -> (shard path, name)``, or
    ``None`` without one."""
    import json

    index_path = os.path.join(path, "model.safetensors.index.json")
    if not os.path.isfile(index_path):
        return None
    with open(index_path, encoding="utf-8") as stream:
        weight_map = json.load(stream).get("weight_map", {})
    if not weight_map:
        raise ValueError(f"Safetensors index {index_path} has no non-empty weight_map")
    present = {}
    index = {}
    for key, shard_name in weight_map.items():
        shard = os.path.join(path, shard_name)
        if shard not in present:
            present[shard] = os.path.isfile(shard)
        if not present[shard]:
            raise FileNotFoundError(f"Safetensors index maps {key!r} to missing shard {shard!r}")
        index[key] = (shard, key)
    return index


def open_checkpoint(path: str, **share) -> Optional[LazySafetensors]:
    """The safetensors checkpoint in directory ``path``: its indexed shards,
    or every ``*.safetensors`` file. ``None`` when there are none."""
    import glob

    index = shard_paths(path)
    if index is not None:
        return LazySafetensors(index, **share)
    shards = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    return LazySafetensors.from_shards(shards, **share) if shards else None

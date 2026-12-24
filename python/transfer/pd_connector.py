"""NIXL writes for Rust-owned GQA pages."""

from dataclasses import dataclass
from hashlib import sha256
from uuid import uuid4

import torch

from gllm.disagg.pd_manager import HandoffRejected, HandoffUnknown
from gllm.runtime.memory_manager import Segment
from gllm.transfer.nixl_transfer import NixlEndpoint, RemoteRegion


def checkpoint_id(runner) -> str:
    """Fingerprint loaded state once per immutable offline worker, not the files on disk."""
    state = runner.model.state_dict()
    if not state:
        raise ValueError("PD requires loaded model weights")
    digest = sha256()
    digest.update(repr((str(runner.model_path), runner.memory_manager.dtype)).encode())
    for name, tensor in sorted(state.items()):
        digest.update(repr((name, tuple(tensor.shape), tensor.dtype)).encode())
        # Bound host staging even for a large BF16 embedding table.
        raw = tensor.reshape(-1).contiguous().view(torch.uint8)
        for chunk in raw.split(8 << 20):
            digest.update(chunk.cpu().numpy())
    return digest.hexdigest()


@dataclass
class Destination:
    region: RemoteRegion
    metadata: bytes
    layout: tuple
    pieces: list[tuple[int, int, int]]


class PDConnector:
    """Register the dedicated worker's arena lazily and keep it for its lifetime."""

    def __init__(self, segment: Segment):
        self.segment = segment
        slots = segment.id_allocator
        self.cache = slots.arena.cache(slots.cache_type)
        self.layout = self.cache.layout.tensors
        if tuple(bank.name for bank in self.layout) != ("key", "value"):
            raise ValueError("KV handoff requires plain GQA key and value banks")
        self.endpoint = None
        self.peer = None
        self.pending = None

    def _pieces(self, pages, n, size, capacity):
        if n <= 0 or size != self.segment.page_size:
            raise ValueError("invalid prompt length or page size")
        if (capacity > self.cache.num_slots or len(pages) != (n + size - 1) // size
                or len(set(pages)) != len(pages) or any(type(p) is not int or not 0 <= p < capacity for p in pages)):
            raise ValueError("invalid KV page grid or page table")

        backing = self.cache.arena.mapped
        if self.endpoint is None:
            endpoint = NixlEndpoint(f"pd-{uuid4().hex}")
            self.region = endpoint.region(endpoint.register(backing))
            self.endpoint = endpoint
        if backing.data_ptr() != self.region.base_addr or backing.nbytes != self.region.length:
            raise RuntimeError("KV arena changed during handoff")
        # Drain prior GPU work before reading P or exposing D to remote writes.
        if backing.is_cuda:
            torch.cuda.synchronize(backing.device)

        # Layers are strided across pages. Transfer only the dense, computed
        # rows in each page, never padding or the first decode row.
        pieces = []
        for bank in self.segment.k_cache + self.segment.v_cache:
            for i, page in enumerate(pages):
                rows = bank[page, :min(size, n - i * size)]
                if not rows.is_contiguous():
                    raise ValueError("non-contiguous KV page")
                pieces.append((rows.data_ptr(), rows.nbytes, self.region.dev_id))
        return pieces

    def reserve(self, pages, n, size, capacity):
        pieces = self._pieces(pages, n, size, capacity)
        return Destination(self.region, self.endpoint.local_meta(), self.layout, pieces)

    def _prepare(self, pages, n, size, target):
        local = self._pieces(pages, n, size, self.cache.num_slots)
        if not isinstance(target, Destination) or target.layout != self.layout or len(target.pieces) != len(local):
            raise ValueError("incompatible KV layout")
        region = target.region
        for (_, length, _), (addr, count, dev) in zip(local, target.pieces):
            if (length != count or dev != region.dev_id or addr < region.base_addr
                    or addr + count > region.base_addr + region.length):
                raise ValueError("invalid destination descriptor")
        if self.peer != region.agent_name:
            peer = self.endpoint.connect(target.metadata)
            if peer != region.agent_name:
                raise ValueError("unexpected NIXL peer")
            self.peer = peer
        return local

    def write(self, pages, n, size, target, timeout):
        if self.pending is not None:
            raise HandoffUnknown("previous NIXL write unresolved")
        try:
            local = self._prepare(pages, n, size, target)
        except ValueError as exc:
            raise HandoffRejected(str(exc)) from exc

        # A failed launch or timeout does not prove the remote writer stopped.
        try:
            self.pending = self.endpoint.write_descs(local, target.pieces, self.peer)
            self.endpoint.wait(self.pending, timeout_s=timeout)
        except Exception as exc:
            raise HandoffUnknown("NIXL write completion unknown") from exc
        self.endpoint.release(self.pending)
        self.pending = None

"""NIXL writes for Rust-owned GQA pages."""

import os
from dataclasses import dataclass
from hashlib import sha256
from uuid import uuid4

import torch

from gllm.disagg.pd_manager import HandoffRejected, HandoffUnknown
from gllm.runtime.cache_segments import Segment
from gllm.transfer.nixl_transfer import NixlEndpoint, RemoteRegion


def compatibility_id(runner) -> str:
    """Hash what decides whether a peer can use this worker's KV: the model,
    its dtype and the KV layout (layers, heads, page size, cache dtype).

    The weights are named, not read: hashing them would cost every start a
    pass over the checkpoint. Different weights under one name go unnoticed.
    """
    model = str(runner.model_path)
    if os.path.isdir(model):
        model = os.path.realpath(model)
    mm = runner.memory_manager
    factors = (model, str(mm.dtype), mm.segment.cache.layout.tensors)
    return sha256(repr(factors).encode()).hexdigest()


@dataclass
class Destination:
    region: RemoteRegion
    metadata: bytes
    layout: tuple
    pieces: list[tuple[int, int, int]]


class PDConnector:
    """The dedicated worker's arena, registered with NIXL for its lifetime."""

    def __init__(self, segment: Segment, *, staging_bytes: int = 0):
        if staging_bytes < 0:
            raise ValueError("negative staging capacity")
        self.segment = segment
        self.cache = segment.cache
        self.layout = self.cache.layout.tensors
        if tuple(bank.name for bank in self.layout) != ("key", "value"):
            raise ValueError("KV handoff requires plain GQA key and value banks")
        self.endpoint = NixlEndpoint(f"pd-{uuid4().hex}")
        self.region = self.endpoint.region(self.endpoint.register(self.cache.arena.mapped))
        # Register before publishing metadata: P caches the peer across requests.
        self.staging = None
        self.staging_region = None
        if staging_bytes:
            self.staging = torch.empty(staging_bytes, dtype=torch.uint8, device=self.cache.arena.mapped.device)
            self.staging_region = self.endpoint.region(self.endpoint.register(self.staging))
        self.peer = None
        self.pending = None

    def _pieces(self, pages, n, size, capacity):
        if n <= 0 or size != self.segment.page_size:
            raise ValueError("invalid prompt length or page size")
        if (capacity > self.cache.num_slots or len(pages) != (n + size - 1) // size
                or len(set(pages)) != len(pages) or any(type(p) is not int or not 0 <= p < capacity for p in pages)):
            raise ValueError("invalid KV page grid or page table")

        backing = self.cache.arena.mapped
        if backing.data_ptr() != self.region.base_addr or backing.nbytes != self.region.length:
            raise RuntimeError("KV arena changed during handoff")
        # Drain prior GPU work before reading P or exposing D to remote writes.
        if backing.is_cuda:
            torch.cuda.synchronize(backing.device)

        return [(row.data_ptr(), row.nbytes, self.region.dev_id) for row in self._rows(pages, n, size)]

    def _rows(self, pages, n, size):
        # Skip padding and the first decode row, including on the last page.
        for bank in self.segment.k_cache + self.segment.v_cache:
            for i, page in enumerate(pages):
                rows = bank[page, :min(size, n - i * size)]
                if not rows.is_contiguous():
                    raise ValueError("non-contiguous KV page")
                yield rows

    def reserve(self, pages, n, size, capacity):
        pieces = self._pieces(pages, n, size, capacity)
        region = self.region
        if self.staging_region is not None and sum(p[1] for p in pieces) <= self.staging_region.length:
            region = self.staging_region
            addr = region.base_addr
            for i, (_, length, dev) in enumerate(pieces):
                pieces[i] = (addr, length, dev)
                addr += length
        return Destination(region, self.endpoint.local_meta(), self.layout, pieces)

    def finish(self, target, pages, n, size):
        """Drain local copies before Rust can publish the reserved pages."""
        if target.region is self.region:
            return
        keys, values = self.cache.tensor("key"), self.cache.tensor("value")
        if keys.dtype == values.dtype == torch.bfloat16:
            self._write_bf16_pages(keys, values, pages, n, size)
        else:
            self._write_rows(pages, n, size)
        if self.staging.is_cuda:
            torch.cuda.synchronize(self.staging.device)

    def _write_bf16_pages(self, keys, values, pages, n, size):
        # _rows packs K then V, layer-major with no padding after the last token.
        _, layers, _, heads, width = keys.shape
        length = 2 * layers * n * heads * width * keys.element_size()
        packed = self.staging[:length].view(keys.dtype).view(2, layers, n, heads, width)
        full, tail = divmod(n, size)
        if full:
            indices = torch.tensor(pages[:full], device=keys.device, dtype=torch.long)
        for bank, src in zip((keys, values), packed):
            if full:
                # Keep the arena's page stride and share the staged storage.
                blocks = src[:, :full * size].view(layers, full, size, heads, width)
                bank.index_copy_(0, indices, blocks.transpose(0, 1))
            if tail:
                bank[pages[-1], :, :tail].copy_(src[:, full * size:], non_blocking=True)

    def _write_rows(self, pages, n, size):
        offset = 0
        for rows in self._rows(pages, n, size):
            end = offset + rows.nbytes
            data = self.staging[offset:end].view(rows.dtype).view_as(rows)
            rows.copy_(data, non_blocking=True)
            offset = end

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
        except Exception as exc:
            # Whatever failed, no write was launched: P may retry.
            raise HandoffRejected(f"could not prepare the KV write: {exc}") from exc

        # A failed launch or timeout does not prove the remote writer stopped.
        try:
            self.pending = self.endpoint.write_descs(local, target.pieces, self.peer)
            self.endpoint.wait(self.pending, timeout_s=timeout)
        except Exception as exc:
            raise HandoffUnknown("NIXL write completion unknown") from exc
        self.endpoint.release(self.pending)
        self.pending = None

"""Synchronous prompt KV snapshots for Rust-owned GQA pages."""

from dataclasses import dataclass
from hashlib import sha256
from math import prod
from typing import Optional, Sequence

import torch

from gllm.disagg.pd_manager import HandoffUnknown
from gllm.runtime.memory_manager import Segment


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
class PromptKV:
    """A private host snapshot. No tensor storage, strides or device ids on the wire."""

    model: tuple[str, torch.dtype]
    layout: tuple
    length: int
    data: bytearray


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        try:
            torch.cuda.synchronize(device)
        except RuntimeError as exc:
            # There is no proof the device stopped writing. Do not send a
            # retryable rejection or reuse this worker after a failed fence.
            raise HandoffUnknown("KV synchronization failed") from exc


def _host_rows(
    segment: Segment, pages: Sequence[int], n: int, size: int, model: tuple[str, torch.dtype],
    *, payload: Optional[PromptKV] = None, capacity: Optional[int] = None,
) -> PromptKV:
    slots = segment.id_allocator
    cache = slots.arena.cache(slots.cache_type)
    device = cache.arena.backing.device
    if device.type not in ("cpu", "cuda"):
        raise ValueError("unsupported KV handoff device")
    if tuple(bank.name for bank in cache.layout.tensors) != ("key", "value"):
        raise ValueError("KV handoff requires plain GQA key and value banks")
    if n <= 0 or size != segment.page_size:
        raise ValueError("invalid prompt length or page size")
    limit = cache.num_slots if capacity is None else capacity
    if (limit > cache.num_slots or len(pages) != (n + size - 1) // size
            or len(set(pages)) != len(pages) or any(type(p) is not int or not 0 <= p < limit for p in pages)):
        raise ValueError("invalid KV page grid or page table")

    # All K layers, then all V layers. A contiguous byte buffer preserves
    # BF16 bits and never pickles the arena backing a strided view.
    banks = segment.k_cache + segment.v_cache
    layout = cache.layout.tensors
    dtype = banks[0].dtype
    shape = (len(banks), n, segment.kv_head_num, segment.kv_head_dim)
    nbytes = prod(shape) * banks[0].element_size()
    exporting = payload is None
    if exporting:
        payload = PromptKV(model, layout, n, bytearray(nbytes))
    elif (payload.model != model or payload.layout != layout or payload.length != n
          or not isinstance(payload.data, bytearray) or len(payload.data) != nbytes):
        raise ValueError("incompatible model, KV layout or payload length")

    host = torch.frombuffer(payload.data, dtype=dtype).view(shape)
    # One dedicated worker per device. Drain prior writes (including work
    # on the forward stream) and make all imported rows visible before ACK.
    _synchronize(device)
    try:
        for bank, rows in zip(banks, host):
            for i, page in enumerate(pages):
                start = i * size
                part = rows[start:start + size]
                local = bank[page, :len(part)]
                if exporting:
                    part.copy_(local)
                else:
                    local.copy_(part)
    finally:
        _synchronize(device)
    return payload


def pack_prompt_kv(segment: Segment, model: tuple[str, torch.dtype],
                   pages: Sequence[int], n: int, size: int) -> PromptKV:
    """Read only the N completed rows. The first sampled token has no KV."""
    return _host_rows(segment, pages, n, size, model)


def unpack_prompt_kv(segment: Segment, model: tuple[str, torch.dtype], payload: PromptKV,
                     pages: Sequence[int], n: int, size: int, capacity: int) -> None:
    """Write a Rust-owned reservation, leaving the first decode position untouched."""
    if not isinstance(payload, PromptKV):
        raise ValueError("invalid prompt KV payload")
    _host_rows(segment, pages, n, size, model, payload=payload, capacity=capacity)

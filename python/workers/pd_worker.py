"""Dedicated workers for the offline prefill/decode handoff.

A prefill worker (P) computes one prompt and its first token, a decode worker
(D) takes over the prompt's KV and generates the rest. Each serves one request
at a time, without the online loop: the caller hands over requests and sockets,
and gets the front end's encoded messages through ``emit``.
"""

import os
from functools import partial
from hashlib import sha256
from typing import Callable, Optional
from uuid import uuid4

import torch
from logger import logger

from gllm._worker import Handoff, KvTransfer, Links
from gllm.distributed.parallel_state import get_world_size, is_dp_attn
from gllm.transfer.nixl_transfer import NixlEndpoint
from gllm.workers.launch import Launch
from gllm.workers.worker import Worker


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


def kv_transfer(runner) -> KvTransfer:
    """Register the worker's cache arena with NIXL and describe its KV pages."""
    segment = runner.memory_manager.segment
    if tuple(bank.name for bank in segment.cache.layout.tensors) != ("key", "value"):
        raise ValueError("KV handoff requires plain GQA key and value banks")
    arena = segment.cache.arena.mapped
    endpoint = NixlEndpoint(f"pd-{uuid4().hex}")
    region = endpoint.register(arena)
    # Layers are strided across pages; the rows of one page are dense.
    banks = segment.k_cache + segment.v_cache
    assert all(bank[0].is_contiguous() for bank in banks)
    return KvTransfer(
        endpoint,
        partial(torch.cuda.synchronize, arena.device) if arena.is_cuda else lambda: None,
        base=region.base_addr,
        length=region.length,
        device=region.dev_id,
        page_stride=banks[0].stride(0) * banks[0].element_size(),
        num_pages=segment.cache.num_slots,
        banks=[(bank.data_ptr() - region.base_addr, bank[0, 0].nbytes) for bank in banks],
        max_len=runner.model_max_length,
        compatibility=compatibility_id(runner),
    )


class PDWorker(Worker):
    """A single-rank worker driven by its caller, one handoff at a time."""

    def __init__(self, config, model_runner, emit: Callable[[bytes], None]):
        super().__init__(Launch(config), model_runner)
        self.emit = emit

    def _connect(self) -> Links:
        return Links()  # no front end, no other rank

    def _build_loop(self):
        """No loop: set up the transfer, so that a worker that cannot hand
        off fails here and the first request does not wait for it."""
        mr = self.model_runner
        mm = mr.memory_manager
        if (is_dp_attn() or self._pipelined or get_world_size() != 1 or mr.speculator.enabled
                or self.config.enable_prefix_caching or mr.use_mm or self._state_segment is not None
                or mm.use_mla or mm.segment.index_head_dim):
            raise ValueError("PD handoff requires a dedicated plain GQA worker")
        if mr.model_loader.load_format != "auto":
            raise ValueError("PD requires checkpoint weights, not dummy loading")
        self.kv = kv_transfer(mr)

    def _publish(self) -> None:
        """Hand out what the last tick left: releases, then the output."""
        gone = self.core.take_released()
        gone += [(seq_id, None) for seq_id in self.core.take_dropped()]
        if gone:
            self.release(gone)
        for message in self.core.take_output_packages():
            self.emit(message)

    def _step(self) -> None:
        self.core.tick(self)
        self._publish()

    def prefill(self, handoff: Handoff, req=None) -> Optional[bool]:
        """P: run a fresh request (``gllm._worker.Request``), or retry a
        definitive refusal without one.

        ``None`` when the request finished here, ``False`` when it was
        refused (see ``handoff.reason``) and ``True`` when D took over. An
        unknown outcome raises and leaves the core pinned.
        """
        if req is not None:
            # The budget is already resolved.
            if req.output_len <= 0 or len(req) + req.output_len > self.model_runner.model_max_length:
                raise ValueError("PD requires a positive output budget within the context window")
            if handoff.used:
                raise RuntimeError("a handoff takes a fresh socket pair per attempt")
            self.core.add_pd_prefill(req)
            while self.core.pd_ready() is None:
                self._step()
                if self.core.idle():
                    handoff.finish(self.kv)
                    return None
        committed = handoff.send(self.core, self.kv)
        self._publish()  # P's slot, released only by the ACK
        return committed

    def decode(self, handoff: Handoff) -> Optional[bool]:
        """D: take over a request and generate its output.

        ``True`` once D committed the handoff; generation errors are in the
        output. The ACK precedes the output, so a failure after the commit
        must not trigger a replay.
        """
        committed = handoff.receive(self.core, self.kv)
        if committed:
            self._publish()  # the first token, before any decode step
            while not self.core.idle():
                self._step()
        return committed


def _choose_fixed_cache(config) -> tuple[bool, str]:
    """Prefer CUDA IPC only when no RDMA device is visible before graph capture."""
    if config.sleep_mode:
        return False, "sleep mode enabled"
    if any(key in os.environ for key in (
        "UCX_NET_DEVICES", "PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF",
        "PYTORCH_NO_CUDA_MEMORY_CACHING",
    )):
        return False, "custom device or allocator settings"
    tls = os.environ.get("UCX_TLS")
    if tls is not None and sorted(tls.split(",")) != ["cuda_copy", "cuda_ipc", "sm", "tcp"]:
        return False, "custom UCX transports"
    # A missing or inaccessible sysfs directory gives no evidence about RDMA.
    try:
        if os.listdir("/sys/class/infiniband"):
            return False, "RDMA device visible"
    except OSError:
        return False, "RDMA visibility unknown"
    return True, "no visible RDMA device"


def build_pd_worker(config, emit: Callable[[bytes], None]) -> PDWorker:
    """Initialize one offline worker in a process with one visible GPU.

    Call on each side before starting the handoff timeout. The caller owns
    process lifetime and collects the encoded output messages via ``emit``.
    """
    fixed, reason = _choose_fixed_cache(config)
    logger.info("Offline PD KV cache: %s (%s)", "fixed CUDA" if fixed else "VMM", reason)
    return _build_pd_worker(config, emit, fixed_kv_cache=fixed)


def _build_pd_worker(config, emit: Callable[[bytes], None], *, fixed_kv_cache: bool) -> PDWorker:
    if fixed_kv_cache and config.sleep_mode:
        raise ValueError("A fixed KV cache requires sleep_mode=False")
    if config.load_format != "auto":
        raise ValueError("offline PD requires checkpoint weights, not dummy loading")
    if (config.tp_size, config.pp_size, config.dp_size) != (1, 1, 1) or (
        config.enable_prefix_caching or config.skip_visual
        or config.mtp_enabled or config.speculative_backend != "none"
    ):
        raise ValueError("offline PD requires single rank, no prefix cache or speculation")

    if torch.cuda.device_count() != 1:
        raise ValueError("expose exactly one CUDA device per offline PD worker")

    from gllm.runtime.overlap_runner import OverlapModelRunner

    runner = OverlapModelRunner(config, fixed_kv_cache=fixed_kv_cache)
    if fixed_kv_cache and runner.use_mm:
        raise ValueError("A fixed KV cache requires a text-only model")
    worker = PDWorker(config, runner, emit)
    worker.init()
    return worker

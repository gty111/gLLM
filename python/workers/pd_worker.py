"""Dedicated workers for the offline prefill/decode handoff.

A prefill worker (P) computes one prompt and its first token, a decode worker
(D) takes over the prompt's KV and generates the rest. Each serves one request
at a time, without the online loop: the caller hands over requests and pipes,
and gets the front end's encoded messages through ``emit``.
"""

from typing import Callable, Optional

from gllm.disagg.pd_manager import PDManager
from gllm.distributed.comm import Links
from gllm.distributed.parallel_state import get_world_size
from gllm.transfer.pd_connector import PDConnector, compatibility_id
from gllm.workers.core_worker import CoreWorker


class PDWorker(CoreWorker):
    """A single-rank worker driven by its caller, one handoff at a time."""

    def __init__(self, config, model_runner, emit: Callable[[bytes], None], *, staging_bytes: int = 0):
        super().__init__(config, model_runner, 0, 0, 0, None, None, [0], None)
        self.emit = emit
        self.staging_bytes = staging_bytes

    def _connect(self) -> Links:
        return Links()  # no front end, no other rank

    def _build_loop(self):
        """No loop: set up the transfer, so that a worker that cannot hand
        off fails here and the first request does not wait for it."""
        mr = self.model_runner
        mm = mr.memory_manager
        if (self._dp or self._pipelined or get_world_size() != 1 or mr.mtp_enabled
                or mr.enable_prefix_caching or mr.use_mm or self._state_segment is not None
                or mm.use_mla or mm.segment.index_head_dim or getattr(mr, "dspark_enabled", False)):
            raise ValueError("PD handoff requires a dedicated plain GQA worker")
        if mr.model_loader.load_format != "auto":
            raise ValueError("PD requires checkpoint weights, not dummy loading")
        self.connector = PDConnector(mm.segment, staging_bytes=self.staging_bytes)
        self.compatibility = compatibility_id(mr)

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

    def _check_budget(self, prompt_len: int, output_len: int) -> None:
        # The budget is already resolved, but each worker has its own limit.
        if output_len <= 0 or prompt_len + output_len > self.model_runner.model_max_length:
            raise ValueError("PD requires a positive output budget within the context window")

    def prefill(self, manager: PDManager, req=None) -> Optional[bool]:
        """P: run a fresh request (``gllm._worker.Request``), or retry a
        definitive refusal without one.

        ``None`` when the request finished here, ``False`` when D refused it
        and ``True`` when D took over. An unknown outcome raises and leaves
        the core pinned.
        """
        if req is not None:
            self._check_budget(len(req), req.output_len)
            manager.check_available()
            self.core.add_pd_prefill(req)
            while self.core.pd_ready() is None:
                self._step()
                if self.core.idle():
                    manager.finish_on_source()
                    return None
        ticket = self.core.pd_ready()
        if ticket is None:
            raise RuntimeError("no retryable prefill")
        committed = manager.transfer(self.core, ticket, self.connector.write, compatibility=self.compatibility)
        self._publish()  # P's slot, released only by the ACK
        return committed

    def decode(self, manager: PDManager) -> Optional[bool]:
        """D: take over a request and generate its output.

        ``True`` once D committed the handoff; generation errors are in the
        output. The ACK precedes the output, so a failure after the commit
        must not trigger a replay.
        """
        def validate(prompt):
            if prompt.compatibility != self.compatibility:
                raise ValueError("incompatible model or KV layout")
            self._check_budget(prompt.prompt_len, prompt.output_len)

        committed = manager.receive(self.core, self.connector.reserve, validate=validate,
                                    finish=self.connector.finish)
        if committed:
            self._publish()  # the first token, before any decode step
            while not self.core.idle():
                self._step()
        return committed


def build_pd_worker(config, emit: Callable[[bytes], None], *, staging_bytes: int = 0) -> PDWorker:
    """Initialize one offline worker in a process with one visible GPU.

    On decode, staging_bytes optionally reserves a GPU receive buffer.
    Larger prompts and the default zero capacity use direct arena writes.

    Call on each side before starting the handoff timeout. The caller owns
    process lifetime and collects the encoded output messages via ``emit``.
    """
    if config.load_format != "auto":
        raise ValueError("offline PD requires checkpoint weights, not dummy loading")
    if (config.tp_size, config.pp_size, config.dp_size) != (1, 1, 1) or (
        config.enable_prefix_caching or config.disagg_config is not None
        or config.mtp_enabled or config.speculative_backend != "none"
    ):
        raise ValueError("offline PD requires single rank, no prefix cache or speculation")

    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("expose exactly one CUDA device per offline PD worker")

    from gllm.runtime.model_runner import OverlapModelRunner

    worker = PDWorker(config, OverlapModelRunner(config), emit, staging_bytes=staging_bytes)
    worker.init()
    return worker

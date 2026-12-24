"""One synchronous plain-text handoff over a private local process pipe.

Each attempt owns a fresh pair of endpoints. Close unused copies after
spawning. Only trusted sibling processes may send Python objects here.
The pipe carries control messages and descriptors only. After D exposes its
pages, only an explicit pre-launch cancellation or a completed write is safe.
"""

from multiprocessing import Pipe
from multiprocessing.connection import Connection
from typing import NamedTuple, Optional
from uuid import uuid4

from gllm._engine_core import HandoffRejected, HandoffUnknown


class Prompt(NamedTuple):
    """Rust PdPrompt on the local pipe. Only the last token lacks KV."""

    history: list[int]
    finish_tokens: list[int]
    output_len: int
    ignore_eos: bool
    page_size: int
    checkpoint: Optional[str] = None

    @property
    def prompt_len(self) -> int:
        return len(self.history) - 1


class _CopyFailed(Exception):
    """The synchronous writer stopped. Rust must still undo the reservation."""


class PDManager:
    """One request per dedicated core and one pipe per attempt.

    The timeout bounds polling only. The caller must supervise both processes
    since sending a large frame or reading a partial frame can still block.
    On HandoffUnknown discard both workers and never replay the request.
    """

    def __init__(self, conn: Connection, timeout: float):
        self.conn = conn
        self.timeout = timeout
        self.copy_error = None
        self.rejection_reason = None
        self._used = False

    def check_available(self):
        if self._used or self.conn.closed:
            raise RuntimeError("handoff requires a fresh pipe per attempt")

    def _take_endpoint(self):
        self.check_available()
        self._used = True
        return self.conn

    @classmethod
    def pair(cls, timeout: float = 30.0):
        """Create the P and D endpoints before starting the peer."""
        source, target = Pipe()
        return cls(source, timeout), cls(target, timeout)

    def _recv(self):
        if not self.conn.poll(self.timeout):
            raise TimeoutError("handoff reply timed out")
        return self.conn.recv()

    def _send_prompt(self, key, prompt, pages, write) -> bool:
        self.conn.send((key, prompt))
        reply = self._recv()
        if reply == (key, "no_space"):
            return False
        if (isinstance(reply, tuple) and len(reply) == 3 and reply[:2] == (key, "rejected")
                and isinstance(reply[2], str) and reply[2]):
            self.rejection_reason = reply[2]
            return False
        if not isinstance(reply, tuple) or len(reply) != 3 or reply[:2] != (key, "reserved"):
            raise ValueError("unexpected reservation reply")

        try:
            if write(pages, prompt.prompt_len, prompt.page_size, reply[2], self.timeout) is not None:
                raise HandoffUnknown("write must complete synchronously")
        except HandoffRejected as exc:
            # Only an explicit pre-launch refusal authorizes cancellation.
            self.copy_error = exc
            self.conn.send((key, "cancel"))
        else:
            self.conn.send((key, "written"))

        reply = self._recv()
        if reply == (key, "rolled_back"):
            return False
        if self.copy_error is not None or reply != (key, "committed"):
            raise ValueError("unexpected handoff reply")
        return True

    def transfer(self, core, ticket, write, *, checkpoint: Optional[str] = None) -> bool:
        """True confirms ownership, not output delivery. False leaves P in charge.

        Inspect rejection_reason or copy_error before deciding on a fresh attempt.
        """
        with self._take_endpoint():
            attempt = uuid4().int
            pages, metadata = core.pd_export(ticket, attempt)
            try:
                committed = self._send_prompt((ticket, attempt), Prompt(*metadata, checkpoint), pages, write)
                core.pd_resolve(ticket, attempt, committed)
                return committed
            except Exception as exc:
                # No inferred NACK on disconnect, timeout or a stale message.
                # The core keeps the attempt pinned even across manager calls.
                raise HandoffUnknown("handoff unresolved; do not retry") from exc

    def finish_on_source(self) -> None:
        """A terminal first sample was already published by P."""
        with self._take_endpoint():
            self.conn.send((None, None))

    def receive(self, core, reserve, *, validate=None, register=None) -> Optional[bool]:
        """D: reserve first, commit only after P confirms write completion."""
        with self._take_endpoint():
            key, prompt = self._recv()
            if key is None and prompt is None:
                return None
            ticket, _ = key

            def copy(pages, n, size, capacity):
                # Rust has checked conflicts. A refusal here releases its private
                # reservation before the peer sees a reply. No writes can have started.
                if validate is not None:
                    try:
                        validate(prompt)
                    except ValueError as exc:
                        raise HandoffRejected(str(exc)) from exc
                try:
                    target = reserve(pages, n, size, capacity)
                except HandoffRejected:
                    raise
                except Exception as exc:
                    # No descriptors have been sent. Release the reservation
                    # and let Prefill retry with its existing prompt KV.
                    raise HandoffRejected(f"could not prepare destination KV: {exc}") from exc
                try:
                    self.conn.send((key, "reserved", target))
                    reply = self._recv()
                    if reply not in ((key, "cancel"), (key, "written")):
                        raise ValueError("unexpected write completion")
                except BaseException as exc:
                    # PyO3 rolls back any other exception, including interrupts.
                    # Even a failed send may have exposed the descriptors.
                    raise HandoffUnknown("destination may still be written") from exc
                if reply == (key, "cancel"):
                    raise _CopyFailed
                try:
                    # Last fallible step before Rust commits. A failed copy
                    # must never leave a phantom entry in the worker.
                    if register is not None and register(ticket[0], prompt) is not None:
                        raise HandoffUnknown("synchronous registration must return None")
                except HandoffUnknown:
                    raise
                except Exception as exc:
                    self.copy_error = exc
                    raise _CopyFailed from exc

            try:
                # Only the pipe carries the checkpoint identity.
                committed = core.pd_import(ticket[0], prompt[:-1], copy)
            except HandoffRejected as exc:
                self.rejection_reason = str(exc)
                self.conn.send((key, "rejected", self.rejection_reason))
                return False
            except _CopyFailed:
                # The binding re-raises the callback exception after kv.free.
                self.conn.send((key, "rolled_back"))
                return False
            self.conn.send((key, "committed" if committed else "no_space"))
            return committed


class _OfflineOutput:
    """Only the output side of the worker's normal wire protocol is needed."""

    def __init__(self, emit):
        self.send_output_bytes = emit

    def init(self):
        pass


def build_pd_worker(config, emit):
    """Initialize one offline worker in a process with one visible GPU.

    Call on each side before starting the handoff timeout. The caller owns
    process lifetime and collects ordinary encoded output packages via emit.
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
    from gllm.workers.core_worker import CoreWorker

    worker = CoreWorker(config, OverlapModelRunner(config), 0, 0, 0, _OfflineOutput(emit), [0], None)
    worker.init()
    return worker

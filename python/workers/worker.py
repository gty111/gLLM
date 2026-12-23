"""What every worker rank does besides scheduling.

The engine core (:mod:`gllm.workers.core_worker`) schedules; this base class
brings up the rank (distributed groups, the model runner, the frontend
sockets), receives frontend input and fans it out to the TP peers, runs
control commands (profiler, sleep mode) and hosts encoder disaggregation's
LM-side state. Every PP-0 TP rank runs the same loop on the same input, so
the ranks of a stage stay in lockstep; later pipeline stages follow the
plans their column's first-stage rank sends them.
"""

import logging
import os
import sys
import time
import traceback
from typing import List, Optional, Union

import torch
import torch.distributed as dist
from logger import logger

from gllm.distributed import wire
from gllm.distributed.comm import IPCPackage, zmqComm
from gllm.distributed.parallel_state import (
    dp_all_gather_meta,
    get_pp_group,
    get_pp_size,
    get_rank,
    get_tp_group,
    get_tp_rank,
    get_tp_size,
    init_dist,
    is_dp_attn,
    is_first_pp_rank,
    is_last_pp_rank,
    warmup_pp_communicators,
)
from gllm.runtime.config import EngineConfig
from gllm.runtime.input_data import InputData
from gllm.runtime.model_runner import ModelRunner, OverlapModelRunner
from gllm.runtime.profiler import TorchProfilerMixin
from gllm.runtime import sleep_mode


# Sleep mode, requested by the front end.
# Control codes for sleep mode, next to the profiler's 1 (start) / 2 (stop).
MEMORY_SLEEP_CMD = 3
MEMORY_WAKE_CMD = 4
_MEMORY_CMDS = (MEMORY_SLEEP_CMD, MEMORY_WAKE_CMD)
# Sent by a first-stage rank to its column's later stages: start compiling the
# grammar ``(schema, tag, stop tokens)`` of a request that will follow.
COMPILE_GRAMMAR_CMD = 5
# How long a request may wait for its grammar before the log says so.
_SLOW_GRAMMAR_SECONDS = 30.0
_MEMORY_CMD_NAMES = {"sleep": MEMORY_SLEEP_CMD, "wake_up": MEMORY_WAKE_CMD}


def _merge_inputs(packages, translate=None) -> IPCPackage:
    """One iteration's front-end packages as one. ``translate`` turns a
    control command into the ``(code, data)`` every TP rank applies."""
    cum = IPCPackage([])
    cum.log = None
    for pkg in packages:
        cum.schedule_lists.extend(pkg.schedule_lists)
        cum.abort_ids.extend(pkg.abort_ids)
        if pkg.log is not None:
            cum.log = pkg.log
        if translate is not None and pkg.control_cmd is not None:
            code, data = translate(pkg.control_cmd)
            if code != 0:
                cum.control_cmd_code = code
                cum.control_data = data
    return cum


# TP fan-out message kinds: nothing this iteration, or the front end's own
# frames plus the driver's decisions.
_TP_EMPTY, _TP_FRAMES = b"", b"F"


def _pack_tp_input(cum: Optional[IPCPackage], frames: List[bytes], media=()) -> List[bytes]:
    """The driver's input for its TP peers, as message parts.

    The front end's msgpack frames go unchanged, after a small header of what
    the driver decided: which requests it refused, holds back or lets go (see
    :meth:`Worker._hold_for_grammars`), the translated control command, the log flag and this iteration's
    disaggregation events. Peers decode the frames themselves; media tensors
    in the front end's arena are views a peer on the same node maps too. A
    peer on another node cannot, so ``media`` lists the ``(offset, nbytes)``
    arena ranges to send along (see :func:`wire.arena_ranges`).
    """
    if cum is None:
        return [_TP_EMPTY]
    data = cum.control_data
    events = cum.disagg_events.to_wire() if cum.disagg_events is not None else None
    header = [cum.refused, cum.held, cum.ready, cum.control_cmd_code,
              list(data) if isinstance(data, tuple) else data, cum.log, events,
              [offset for offset, _ in media]]
    parts = [_TP_FRAMES, wire.encode_raw(header), *frames]
    if media:
        arena = memoryview(wire.media_arena())
        parts.extend(arena[offset:offset + nbytes] for offset, nbytes in media)
    return parts


def _unpack_tp_input(parts) -> Optional[IPCPackage]:
    """Inverse of :func:`_pack_tp_input` on received zmq frames. The
    disaggregation events stay in their wire form (``cum.disagg_events``);
    the worker rebuilds them against its own records."""
    kind = parts[0].bytes
    if kind == _TP_EMPTY:
        return None
    refused, held, ready, code, data, log, events, offsets = wire.decode_raw(parts[1].buffer)
    frames = parts[2:len(parts) - len(offsets)]
    # Writable copies, like the arena the front end's views come from.
    arena = {
        offset: bytearray(part.buffer)
        for offset, part in zip(offsets, parts[len(parts) - len(offsets):])
    } if offsets else None
    cum = _merge_inputs([wire.decode_input(f.buffer, arena) for f in frames])
    cum.refused, cum.held, cum.ready = refused, held, ready
    cum.control_cmd_code = code
    cum.control_data = tuple(data) if code in _MEMORY_CMDS else data
    cum.log = log
    cum.disagg_events = events
    return cum


class Worker(TorchProfilerMixin):
    # Sleep/wake command received from the frontend, executed by
    # ``_maybe_run_memory_cmd`` once this column has no work in flight.
    _pending_memory_cmd = None
    # Requests held back until their grammar is compiled, by seq_id. The same
    # on every rank of the first stage.
    _compiling = None
    # Path of the front end's media arena (set by ``gllm.engine.llm.build_worker``).
    media_arena = None
    # Encoder-disaggregation coordinator (PP0 TP0 of an LM node only).
    _disagg_coord = None
    # A TP peer's disaggregated requests awaiting admission, by seq_id: the
    # records the coordinator's admissions are rebuilt from.
    _disagg_pending = None

    def __init__(
        self,
        config: EngineConfig,
        model_runner: Union[ModelRunner, OverlapModelRunner],
        local_rank,
        pp_rank,
        tp_rank,
        comm: zmqComm,
        mp_alive,
        mp_load_progress,
    ):
        self.config = config
        self.model_runner = model_runner
        self.local_rank = local_rank
        self.pp_rank = pp_rank
        self.tp_rank = tp_rank
        self.pp_size = config.pp_size
        self.tp_size = config.tp_size
        self.use_ep = config.use_ep
        self.master_addr = config.master_addr
        self.master_port = config.master_port
        self.comm = comm
        self.mp_alive = mp_alive
        self.mp_load_progress = mp_load_progress
        self.assigned_layers = config.assigned_layers
        self.schedule_method = config.schedule_method
        self.use_mla = model_runner.model_loader.use_mla
        # Encoder-disaggregation config (gllm.disagg.config.DisaggConfig),
        # pickled here from the parent across the spawn boundary; ``None`` on the
        # monolith path.
        self.disagg_config = config.disagg_config
        # Encoder-disaggregation LM-side state, built lazily in :meth:`init` when
        # ``disagg_config.is_lm`` is set. ``_disagg_recv`` (the per-rank NIXL
        # receiver over the cache arena) lives on *every* PP0 TP rank; ``_disagg_coord`` (the TP0
        # control plane) lives only on TP0 (== rank 0). ``_is_disagg_lm`` is the
        # cheap per-iter routing flag (true on every column). All ``None`` /
        # False on the monolith.
        self._disagg_recv = None
        self._disagg_coord = None
        self._is_disagg_lm = False
        self.init_profiler_state()

    def init_logger(self):
        from gllm.runtime.model_loader import quiet_hub_logging

        quiet_hub_logging()
        tp_ep_log = "TP" if not self.use_ep or self.tp_size == 1 else "TP/EP"
        dp_size = getattr(self, "dp_size", 1)
        dp_rank = getattr(self, "dp_rank", 0)
        if dp_size > 1:
            # DP replicas keep gLLM rank 0 (only EP uses the NCCL group), so
            # label them by DP rank to keep per-replica logs distinguishable.
            worker_id = f"DP{dp_rank}"
        else:
            worker_id = f"Worker{self.pp_rank*self.tp_size+self.tp_rank}"
        formatter = logging.Formatter(
            f"[%(asctime)s %(filename)s:%(lineno)d {worker_id} "
            f"PP{self.pp_rank} {tp_ep_log}{self.tp_rank}] %(levelname)s - %(message)s",
            datefmt="%H:%M:%S",
        )
        for handler in logger.handlers:
            handler.setFormatter(formatter)

    def init(self):
        # DP-attention bookkeeping (set as attributes by the engine's
        # build_worker; default to the single-replica case for any other
        # construction path).
        from gllm.distributed.parallel_state import init_dp_ep, set_dp_info

        self.dp_rank = getattr(self, "dp_rank", 0)
        self.dp_size = getattr(self, "dp_size", 1)
        if self.dp_size > 1:
            # (PP x) DP-attention + Expert-Parallel (EP = dp_size * tp_size).
            # Forms the world NCCL group with TP subgroups (attention within a
            # DP group at one stage), DP subgroups (MoE token gather across DP
            # groups within a stage), and per-stage EP groups. Each DP group's
            # tp_rank==0 (at PP=0) is its column driver / frontend poller.
            init_dp_ep(
                self.pp_size,
                self.dp_size,
                self.tp_size,
                self.pp_rank,
                self.dp_rank,
                self.tp_rank,
                self.use_ep,
                self.local_rank,
                self.master_addr,
                self.master_port,
                self.assigned_layers,
            )
            self.init_logger()
        else:
            # Record local_rank in parallel state: the pp=tp=1 path skips init_dist,
            # so without this every process reports get_local_rank()==0 and
            # collides on the weight-load progress slot.
            set_dp_info(self.dp_rank, self.dp_size, local_rank=self.local_rank)
            self.init_logger()
            if self.pp_size > 1 or self.tp_size > 1:
                init_dist(
                    self.pp_size,
                    self.tp_size,
                    self.use_ep,
                    self.local_rank,
                    self.pp_rank,
                    self.tp_rank,
                    self.master_addr,
                    self.master_port,
                    self.assigned_layers,
                )
        self.rank = get_rank()
        torch.cuda.set_device(f"cuda:{self.local_rank}")

        self.comm.init()

        # Bring up the custom NVLink-P2P all-reduce path before the model
        # runner builds CUDA graphs -- graph capture has to see the same
        # AR implementation that replay will use, otherwise the captured
        # NCCL kernel and the eager custom kernel disagree on streams /
        # buffers and we get gradual KV drift between TP ranks (we hit
        # this exact failure mode when overlap scheduling captured on the
        # wrong stream; see ``OverlapModelRunner.capture_graph``).
        # DP+EP note: the custom AR is a per-TP-subgroup NVLink optimization.
        # For DP the CUDA-graph capture that motivates the "init before capture"
        # ordering is disabled anyway, and the attention TP all-reduce falls
        # back to plain NCCL over the TP subgroup (correctness-identical), so we
        # skip custom AR under DP to keep the multi-group init simple.
        if self.tp_size > 1 and not is_dp_attn():
            from gllm.distributed import init_custom_allreduce
            from gllm.distributed.parallel_state import get_tp_group

            init_custom_allreduce(
                device=torch.device(f"cuda:{self.local_rank}"),
                group=get_tp_group(),
                rank=self.tp_rank,
                world_size=self.tp_size,
            )

        # Before the model runner sizes the cache from the free memory.
        warmup_pp_communicators()
        self.model_runner.init(self.mp_load_progress)
        self.hidden_size = self.model_runner.hidden_size
        self.ret_residual = self.model_runner.model.ret_residual

        self._init_role_state()

        self._maybe_init_disagg()

        if self.media_arena:
            wire.map_media_arena(self.media_arena)

        self.mp_alive[self.local_rank] = 1

        if is_last_pp_rank() or self._polls_frontend():
            # Only now: it holds the GIL about half of its 1-2 s, which would
            # delay the start by as much as it overlapped.
            self.model_runner.grammars.warm_up()

        logger.info(f"Initialization complete")

    def _maybe_init_disagg(self):
        """Bring up the LM-side disagg state on every PP0 TP rank.

        Gated by ``disagg_config.is_lm`` (the entrypoint builds the config; see
        ``gllm.disagg.config.DisaggConfig``). Each PP0 TP rank builds a
        :class:`DisaggReceiver` (its arena registered with NIXL); the per-rank NIXL
        handshakes are gathered to TP0, which additionally builds the
        :class:`DisaggCoordinator` (control plane). TP>1 is supported natively:
        the encoder multi-writes the full embedding into every rank's arena and
        the coordinator fans its decisions out as per-iter events (see
        :meth:`recv_ipc_package`).
        """
        cfg = self.disagg_config
        if cfg is None or not cfg.is_lm:
            return
        if not is_first_pp_rank():
            return
        from gllm.disagg.lm_manager import DisaggCoordinator, DisaggReceiver

        self._is_disagg_lm = True
        lm_id = cfg.lm_id if cfg.lm_id is not None else "lm0"

        if sleep_mode.sleep_mode_enabled():
            # UCX's registration cache keeps GPU-direct RDMA registrations --
            # and the GPU pages they pin -- alive after NIXL deregisters the
            # arena, so sleeping could not return the arena to the device.
            # The LM registers the arena once, explicitly, and is only ever a
            # write target, so the cache buys nothing here. Read at UCX init.
            os.environ.setdefault("UCX_RCACHE_ENABLE", "n")
            if os.environ["UCX_RCACHE_ENABLE"].lower() not in ("n", "no", "0", "off"):
                logger.warning(
                    "UCX_RCACHE_ENABLE=%s: sleeping kv_cache may not free the "
                    "arena's GPU memory under encoder disaggregation",
                    os.environ["UCX_RCACHE_ENABLE"],
                )

        recv = DisaggReceiver(
            self.model_runner,
            lm_id=lm_id,
            tp_rank=self.tp_rank,
            nixl_backend=cfg.nixl_backend,
        )
        recv.setup()
        self._disagg_recv = recv

        # Gather every PP0 TP rank's NIXL handshake (agent meta + arena
        # region) to TP0 so the coordinator can pack every rank's region
        # into each EncoderJob and publish all agent metas to discovery. This is
        # a one-time, non-hot-path all-gather over the TP group.
        handshake = recv.handshake()
        if self.tp_size > 1:
            from gllm.distributed.parallel_state import get_tp_group

            gathered: List[Optional[dict]] = [None] * self.tp_size
            dist.all_gather_object(gathered, handshake, group=get_tp_group())
            rank_handshakes = [gathered[r] for r in range(self.tp_size)]
        else:
            rank_handshakes = [handshake]

        if self.tp_rank == 0:
            self._disagg_coord = DisaggCoordinator(
                self.model_runner,
                recv,
                rank_handshakes=rank_handshakes,
                lm_id=lm_id,
                discovery_endpoint=cfg.discovery_endpoint,
                processor_config_hash=cfg.processor_config_hash,
                advertise_host=cfg.advertise_host,
                meta_bind=cfg.meta_bind,
                nixl_backend=cfg.nixl_backend,
                encoder_dp=cfg.encoder_dp,
            )
            self._disagg_coord.setup()

    def _admit_requests(self, seqs):
        """Route new front-end seqs: disagg mm seqs -> coordinator, else scheduler.

        A disaggregated multimodal request carries ``seq.mm_items`` (the raw
        per-item content the encoder needs) and a *skeleton* token-id list. It
        must not enter the scheduler until its visual embeddings have arrived.
        On TP0 it is handed to the coordinator; the other TP ranks keep the
        record until the coordinator's fanned-out admission expands it (see
        :meth:`_apply_disagg_events`). Everything else (text, and the monolith
        path) goes straight to the scheduler on every column.
        """
        if not self._is_disagg_lm:
            self.scheduler.add_new_requests(seqs)
            return
        direct = []
        for seq in seqs:
            if getattr(seq, "mm_items", None):
                if self._disagg_coord is not None:
                    self._disagg_coord.submit(seq)
                else:
                    # As the coordinator does with what it was handed.
                    seq.mm_items = None
                    seq.mm_contents = None
                    if self._disagg_pending is None:
                        self._disagg_pending = {}
                    self._disagg_pending[seq.seq_id] = seq
            else:
                direct.append(seq)
        if direct:
            self.scheduler.add_new_requests(direct)

    def _apply_disagg_events(self, events) -> None:
        """Apply one iteration's fanned-out disagg events on this column.

        Runs identically on every PP0 TP rank (TP0 applies the objects it
        built; peers theirs, rebuilt from the wire form). ``ADMIT`` adds the
        expanded seq to this column's scheduler; ``ALLOC`` / ``UNPIN`` claim
        and release media slots in *this rank's* engine core; ``EMB_READY``
        tells the core which rows landed, which bounds the seq's prefill
        (the rows are read in place later).
        Keeping all of them on the same fanned-out stream guarantees every
        column mutates its scheduler / model runner / arena in lockstep.
        """
        if not events:
            return
        if events.allocs:
            pages = self._disagg_claim(events.allocs)
            if self._disagg_coord is not None:
                self._disagg_coord.on_pages(events.allocs, pages)
        if events.admits:
            self.scheduler.add_new_requests(events.admits)
        self._disagg_landed(events.emb_ready)
        if events.aborts:
            # An admitted seq whose encode failed unrecoverably (coordinator
            # watchdog gave up). Drop it from every column's scheduler in this
            # same iteration; the core's abort -> ``model_runner.free``
            # reclaims its page / SSM slot on each rank.
            self.scheduler.add_abort_ids(events.aborts)
        # After the admits, which hand the requests their claimed slots.
        self._disagg_unpin(events.unpins)

    def _init_role_state(self):
        """A later pipeline stage keeps one record per request the first
        stage admitted, in the engine core's ``Followers`` table."""
        if is_first_pp_rank():
            return
        from gllm._engine_core import Followers

        self.followers = Followers()

    def _build_dummy_input(self, size: int = 1) -> InputData:
        """Build a throwaway ``size``-token decode batch for an idle DP group.

        Idle groups must still enter the forward (its MoE layers run a
        collective over the whole DP/EP world), so they ride along with a dummy
        batch whose sampled tokens are discarded. The dummy references the
        memory manager's dummy pages, so it never touches real KV state.
        """
        mm = self.model_runner.memory_manager
        seqs, rows = self.model_runner.create_dummy_seqs(size)
        # Host staging puts the rows on the page table's dummy row.
        dummy = InputData(
            use_buffer=False,
            memory_manager=mm,
            max_seq_length=self.model_runner.model_max_length,
        )
        dummy.stage_sequences(seqs, rows, num_decodes=size, stream=self.model_runner.forward_stream)
        return dummy

    def _polls_frontend(self) -> bool:
        """Whether this rank talks to the frontend (polls requests / sends output).

        Non-DP: only global rank 0 (unchanged). DP+EP: each DP group's
        ``tp_rank == 0`` is that group's column driver -- it polls its own
        request socket (bound at ``schedule_path_dp{dp_rank}``) and fans the
        input out to its TP peers via :meth:`zmqComm.send_input_to_tp`.
        """
        if is_dp_attn():
            return get_tp_rank() == 0
        return self.rank == 0

    def recv_ipc_package(self):
        """Drain frontend zmq on the driver, fan out to TP peers.

        Every PP=0 TP rank invokes this each iter; only rank 0
        actually polls the frontend socket. The aggregated
        :class:`IPCPackage` (or ``None`` if nothing was waiting) is
        shipped to peer column drivers over a CPU-side zmq fan-out
        (see :meth:`zmqComm.send_input_to_tp`) so every column
        driver adds the same requests / aborts / control commands to
        its local scheduler in lockstep, without consuming NVLink
        bandwidth that would otherwise contend with the model's
        per-layer all-reduce.
        """
        self._maybe_run_memory_cmd()
        cum: Optional[IPCPackage] = None
        frames: List[bytes] = []
        media = []
        if self._polls_frontend():
            while True:
                frame = self.comm.recv_input_frame()
                if frame is None:
                    break
                frames.append(frame)
            cum = _merge_inputs(
                [wire.decode_input(f) for f in frames], self._translate_control_cmd
            )
            if self.config.nnodes > 1 and get_tp_size() > 1:
                # Peers on other nodes decode every frame, refused ones too.
                media = wire.arena_ranges(cum.schedule_lists)
            self._decide_grammars(cum)

        # TP0 control plane: drive the disagg coordinator (discovery / meta /
        # notif / dispatch / watchdog) once per iter and attach the resulting
        # ADMIT / EMB_READY events to the package so they fan out with the input
        # and every column applies them in this same iteration. Must run before
        # the empty-elision (events alone are enough to keep ``cum`` alive) and
        # before the broadcast so peers receive them.
        if self.rank == 0 and self._disagg_coord is not None:
            events = self._disagg_coord.poll()
            errors = self._disagg_coord.take_errors()
            if errors:
                self._send_request_errors(errors)
            if events:
                if cum is None:
                    cum = IPCPackage([])
                    cum.log = None
                cum.disagg_events = events

        if self._polls_frontend():
            if (
                cum is not None
                and cum.is_input_empty()
                and cum.log is None
                and cum.disagg_events is None
            ):
                cum = None

        if get_tp_size() > 1:
            if get_tp_rank() == 0:
                self.comm.send_input_to_tp(_pack_tp_input(cum, frames, media))
            else:
                cum = _unpack_tp_input(self.comm.recv_input_from_tp())

        if cum is None:
            return

        self._hold_for_grammars(cum)
        if cum.schedule_lists:
            self._admit_requests(cum.schedule_lists)
        if cum.disagg_events is not None:
            events = cum.disagg_events
            if isinstance(events, list):  # a TP peer: the wire form
                from gllm.disagg.lm_manager import DisaggEvents

                if self._disagg_pending is None:
                    self._disagg_pending = {}
                events = DisaggEvents.from_wire(events, self.model_runner, self._disagg_pending)
            self._apply_disagg_events(events)
        if cum.abort_ids:
            self.scheduler.add_abort_ids(cum.abort_ids)
            # TP0 also releases the embedding pages of aborted seqs still
            # pending pre-admission (the scheduler-side
            # teardown above already covers admitted seqs on every column).
            if self._disagg_coord is not None:
                self._disagg_coord.abort(cum.abort_ids)
            elif self._disagg_pending:
                for seq_id in cum.abort_ids:
                    self._disagg_pending.pop(seq_id, None)
        if cum.log is not None:
            self.scheduler.set_log(cum.log)
        if cum.control_cmd_code in _MEMORY_CMDS:
            # Sleep/wake must not race in-flight batches: defer until idle.
            # PP followers receive it when it actually runs.
            self._pending_memory_cmd = (cum.control_cmd_code, cum.control_data)
        elif cum.control_cmd_code != 0:
            # Apply locally on this column driver, then forward to
            # PP-other followers on the stage-payload socket so
            # they enable / disable the profiler in the same iter.
            self._apply_control_cmd(cum.control_cmd_code, cum.control_data)
            if get_pp_size() > 1:
                self.comm.broadcast_control_cmd(
                    cum.control_cmd_code, cum.control_data
                )

    def _decide_grammars(self, cum) -> None:
        """Decide (driver only) which requests wait for their grammar.

        A constraint can take seconds to compile. The request waits outside
        the scheduler meanwhile, so the others keep running, and a bad schema
        is answered with an error and cannot fail inside the sampler.
        """
        errors = {}
        for seq_id, (seq, since) in (self._compiling or {}).items():
            grammar = self.model_runner.grammars.request(seq)
            if grammar.done():
                self._sort_grammar(seq_id, grammar, cum.ready, errors)
            elif time.monotonic() - since > _SLOW_GRAMMAR_SECONDS:
                logger.warning("Request %d still waits for its grammar to compile", seq_id)
                self._compiling[seq_id] = (seq, time.monotonic())
        for seq in cum.schedule_lists:
            if getattr(seq, "structured_output", None) is None:
                continue
            grammar = self.model_runner.grammars.request(seq)
            if grammar.done():
                self._sort_grammar(seq.seq_id, grammar, [], errors)
            else:
                cum.held.append(seq.seq_id)
        if errors:
            cum.refused.extend(errors)
            self._send_request_errors(
                {seq_id: ("invalid_request", msg) for seq_id, msg in errors.items()})

    @staticmethod
    def _sort_grammar(seq_id, grammar, ready, errors) -> None:
        exc = grammar.exception()
        if exc is None:
            ready.append(seq_id)
            return
        if not isinstance(exc, ValueError):
            logger.error("Compiling the grammar of request %d failed", seq_id, exc_info=exc)
        errors[seq_id] = str(exc)

    def _hold_for_grammars(self, cum) -> None:
        """Apply the driver's decisions, alike on every first-stage rank.

        ``cum.schedule_lists`` becomes the requests to admit now: those held
        earlier whose grammar is ready, then the new ones not held back.
        """
        if self._compiling is None:
            self._compiling = {}
        compiling = self._compiling
        admitted = [compiling.pop(seq_id)[0] for seq_id in cum.ready]
        refused, held = set(cum.refused), set(cum.held)
        for seq_id in refused:
            compiling.pop(seq_id, None)
        for seq in cum.schedule_lists:
            if seq.seq_id in refused:
                continue
            constrained = getattr(seq, "structured_output", None) is not None
            if constrained and is_last_pp_rank():
                # This rank samples too: its own copy, started now.
                self.model_runner.grammars.request(seq)
            if seq.seq_id not in held:
                admitted.append(seq)
                continue
            compiling[seq.seq_id] = (seq, time.monotonic())
            if get_pp_size() > 1:
                spec = seq.structured_output
                self.comm.broadcast_control_cmd(
                    COMPILE_GRAMMAR_CMD, [spec.schema, spec.tag, list(seq.finish_tokens)])
        cum.schedule_lists = admitted
        # The scheduler never saw a held request: answer its abort here.
        dropped = [seq_id for seq_id in cum.abort_ids if compiling.pop(seq_id, None) is not None]
        if dropped:
            cum.abort_ids = [seq_id for seq_id in cum.abort_ids if seq_id not in dropped]
            if self._polls_frontend():
                pkg = IPCPackage([])
                pkg.free_ids = dropped
                self.comm.send_output(pkg)

    def _send_request_errors(self, errors) -> None:
        """Answer requests no scheduler will see: ``seq_id -> (code, message)``."""
        pkg = IPCPackage([])
        pkg.free_ids = list(errors)
        pkg.request_errors = {seq_id: msg for seq_id, (_, msg) in errors.items()}
        pkg.request_error_codes = {seq_id: code for seq_id, (code, _) in errors.items()}
        self.comm.send_output(pkg)

    def _translate_control_cmd(self, control_cmd):
        """rank-0-only string -> (code, data) translation for broadcast."""
        if isinstance(control_cmd, tuple):
            # Sleep mode: ("sleep" | "wake_up", tags).
            name, tags = control_cmd
            return _MEMORY_CMD_NAMES.get(name, 0), tuple(tags)
        if control_cmd == "start_profile":
            import os
            start_ts = int(time.time())
            profile_session_dir = os.path.join(
                self.profile_output_dir,
                f"trace_session_{start_ts}",
            )
            return 1, profile_session_dir
        if control_cmd == "stop_profile":
            return 2, None
        return 0, None

    def _apply_control_cmd(self, cmd_code: int, data=None):
        if cmd_code in _MEMORY_CMDS:
            # PP followers: the column driver forwards the command only once
            # it is idle, and a follower runs batches in order, so it is idle
            # here too.
            ack = self._run_memory_cmd(cmd_code, data)
            self._sync_memory_cmd(ack)
            return
        super()._apply_control_cmd(cmd_code, data)

    def _disagg_restore_arena(self) -> None:
        """Re-register the woken arena with NIXL and republish (PP0 ranks).

        Collective over the TP group, like the setup handshake: every rank
        joins the gather, also when its own wake or registration failed.
        """
        handshake = None
        if not sleep_mode.SleepAllocator.get().is_sleeping(sleep_mode.KV_CACHE_TAG):
            try:
                handshake = self._disagg_recv.restore_arena()
            except Exception:
                logger.exception("Re-registering the cache arena with NIXL failed")
        if self.tp_size > 1:
            gathered: List[Optional[dict]] = [None] * self.tp_size
            dist.all_gather_object(gathered, handshake, group=get_tp_group())
        else:
            gathered = [handshake]
        if any(h is None for h in gathered):
            raise RuntimeError(
                "cache arena not restored on every TP rank; see worker logs"
            )
        if self._disagg_coord is not None:
            self._disagg_coord.republish(gathered)

    def _sleep_memory(self, allocator, tags) -> dict:
        """Release this rank's memory for ``tags``; returns bytes per tag."""
        # Fail on host memory before anything below changes state.
        allocator.prepare_sleep(tags)
        if (sleep_mode.KV_CACHE_TAG in tags and not allocator.is_sleeping(sleep_mode.KV_CACHE_TAG)
                and self._disagg_recv is not None):
            self._disagg_recv.release_arena()
        # The default pool's cached blocks (activations) stay reserved, so a
        # forward after wake cannot fail on memory taken while asleep.
        return allocator.sleep(tags)

    def _sync_memory_cmd(self, ack: dict) -> None:
        """Wait until every rank of this replica finished; fold into ``ack``.

        Each rank releases its own memory, but only the column driver acks,
        so the ack must not go out before PP followers and TP peers are done.
        PP ranks reduce over their PP column first, then the PP=0 ranks over
        their TP group; the driver then holds the replica-wide failure count
        and byte totals. No cross-replica collective: DP replicas ack
        independently.
        """
        nbytes = ack.get("bytes", {})
        stats = torch.tensor(
            [0 if ack["ok"] else 1] + [nbytes.get(t, 0) for t in sleep_mode.ALL_TAGS],
            dtype=torch.int64,
            device="cuda",
        )
        if get_pp_size() > 1:
            dist.all_reduce(stats, group=get_pp_group())
        if self.pp_rank == 0 and get_tp_size() > 1:
            dist.all_reduce(stats, group=get_tp_group())
        failures, *totals = stats.tolist()
        if failures and ack["ok"]:
            ack.update(ok=False, error=f"{failures} worker rank(s) failed; see worker logs")
        if ack["ok"]:
            ack["bytes"] = {
                t: b for t, b in zip(sleep_mode.ALL_TAGS, totals) if t in nbytes
            }

    def _ready_for_memory_cmd(self) -> bool:
        """True when no request state remains on this column driver."""
        raise NotImplementedError

    def _maybe_run_memory_cmd(self) -> None:
        pending = self._pending_memory_cmd
        if pending is None or not self._ready_for_memory_cmd():
            return
        self._pending_memory_cmd = None
        code, tags = pending
        if get_pp_size() > 1:
            self.comm.broadcast_control_cmd(code, tags)
        ack = self._run_memory_cmd(code, tags)
        self._sync_memory_cmd(ack)
        if self._polls_frontend():
            pkg = IPCPackage([])
            pkg.control_ack = ack
            self.comm.send_output(pkg)

    def _run_memory_cmd(self, code: int, tags) -> dict:
        """Release (sleep) or restore (wake) this rank's tagged GPU memory."""
        name = "sleep" if code == MEMORY_SLEEP_CMD else "wake_up"
        ack = {"cmd": name, "ok": True}
        if not sleep_mode.sleep_mode_enabled():
            return {"cmd": name, "ok": False, "error": "sleep mode is disabled (--no-sleep-mode)"}
        allocator = sleep_mode.SleepAllocator.get()
        start = time.perf_counter()
        free_before = torch.cuda.mem_get_info()[0]
        nbytes = {}
        try:
            if code == MEMORY_SLEEP_CMD:
                nbytes = self._sleep_memory(allocator, tags)
            else:
                nbytes = allocator.wake_up(tags)
        except Exception as e:  # reported to the HTTP caller
            logger.exception("Sleep mode %s failed", name)
            ack.update(ok=False, error=f"{type(e).__name__}: {e}")
        # Outside the try: a collective every PP0 rank must join, whether or
        # not its own wake succeeded. Keyed on the requested tags (the same on
        # every rank) and idempotent, so a retried wake also repairs a
        # registration that failed last time.
        if code == MEMORY_WAKE_CMD and sleep_mode.KV_CACHE_TAG in tags and self._disagg_recv is not None:
            try:
                self._disagg_restore_arena()
            except Exception as e:
                logger.exception("Sleep mode wake_up: NIXL re-registration failed")
                if ack["ok"]:
                    ack.update(ok=False, error=f"{type(e).__name__}: {e}")
        if ack["ok"]:
            elapsed = time.perf_counter() - start
            free, total = torch.cuda.mem_get_info()
            released = sum(nbytes.values())
            if code == MEMORY_SLEEP_CMD and free - free_before < 0.9 * released:
                logger.warning(
                    "Sleep mode released %.2f GiB but device free memory rose by "
                    "only %.2f GiB: something else still references it",
                    released / (1 << 30),
                    (free - free_before) / (1 << 30),
                )
            logger.info(
                "Sleep mode %s %s: %.2f GiB in %.2fs (device free %.2f / %.2f GiB)",
                name,
                ",".join(sorted(nbytes)) or "-",
                sum(nbytes.values()) / (1 << 30),
                elapsed,
                free / (1 << 30),
                total / (1 << 30),
            )
            ack.update(bytes=nbytes, seconds=elapsed)
        return ack

    # Set by the last DP barrier: every replica was idle at it.
    _dp_world_idle = False

    def _dp_forward_barrier(self, real_ntok: int, is_decode: bool, idle: bool = False):
        """Cross-DP lockstep barrier: agree on who runs + the graph decision.

        Every replica schedules its *own* shard independently, so the batches
        (and even whether a replica has any work) differ per replica. But the
        MoE layers run a collective (all-gather + all-reduce) over the whole DP
        group, so all replicas must enter -- and stay in -- the forward
        together. We enforce that with a single unconditional all-gather of the
        per-replica token count each iteration.

        ``is_decode`` must mark this group's step as pure decode; idle groups
        pass ``True`` so they don't veto the graph path (their 1-token dummy is
        a decode step).

        ``idle`` marks a group with nothing left to run (see
        ``dp_all_gather_meta``). Returns ``(counts_to_publish, padded_size)``,
        or ``None`` when *every* group is idle -- the caller then skips the
        forward in unison (a lone MoE collective would hang). ``counts_to_publish`` is what
        ``set_dp_forward_counts`` (and, under PP, the schedule payload) should
        carry. The published counts tell each MoE layer how to size / slice the
        gather, in two shapes:

        * **Pure decode across *all* groups** -> the CUDA-graph path: every
          group publishes one common bucket (the smallest captured bucket
          ``>= max`` over the groups) so the global MoE batch is a static
          ``dp_size * bucket`` (SGLang's MAX_LEN mode) that the captured
          gather/all-reduce can replay.
        * **Any prefill / mixed / bucket-miss** -> eager, variable-length
          gather (SGLang's SUM_LEN mode); no graph. Idle groups publish their
          1-token dummy size.
        """
        real_counts, decode_flags, all_idle = dp_all_gather_meta(real_ntok, is_decode, idle)
        self._dp_world_idle = all_idle
        if sum(real_counts) == 0:
            return None
        # Idle replicas pad to a 1-token dummy so all kernels see >=1 token.
        fwd_counts = [c if c > 0 else 1 for c in real_counts]
        # Graph only when *every* group is a pure-decode (or idle-dummy) step
        # and a common captured bucket covers the largest group.
        padded_size = None
        if all(bool(d) for d in decode_flags):
            padded_size = self.model_runner.dp_select_bucket(max(fwd_counts))
        counts_to_publish = (
            [padded_size] * self.dp_size if padded_size is not None else fwd_counts
        )
        return counts_to_publish, padded_size

    def run_pp0(self):
        """One iteration of a first-stage rank."""
        raise NotImplementedError

    def run_other(self):
        """One iteration of a later pipeline stage."""
        raise NotImplementedError

    def handle_keyboardInterrupt(self):
        # Same rationale as ``handle_exception``: on shutdown do not call the
        # collective ``dist.destroy_process_group()``. Ranks receive SIGINT at
        # slightly different points (some mid-collective), so a coordinated
        # destroy can block forever inside NCCL waiting on a rank that already
        # left. Signal the watchdog and hard-exit; the OS reclaims CUDA/NCCL.
        logger.info("Exit")
        self.mp_alive[self.local_rank] = -1
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    def handle_exception(self, e):
        logger.error(e)
        traceback.print_exc()
        # Signal the parent watchdog FIRST, then hard-exit. Do NOT call
        # ``dist.destroy_process_group()`` on the crash path: it is a COLLECTIVE
        # op that needs every rank to participate, but a crashed rank means the
        # group is already unhealthy -- the other ranks are still blocked in the
        # in-flight NCCL collective (e.g. forward's all-reduce) and will never
        # join the destroy, so ``destroy_process_group`` would block forever
        # inside NCCL. ``os._exit`` skips atexit/GC and lets the OS reclaim the
        # CUDA context / NCCL fds / memory immediately; the parent's
        # ``mp_alive == -1`` watchdog then tears down the rest of the group.
        self.mp_alive[self.local_rank] = -1
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


def run_worker(worker: Worker):
    try:
        worker.init()
        while True:
            if worker.pp_rank == 0:
                worker.run_pp0()
            else:
                worker.run_other()
    except KeyboardInterrupt as e:
        worker.handle_keyboardInterrupt()
    except Exception as e:
        worker.handle_exception(e)

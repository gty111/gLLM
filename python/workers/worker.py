"""Per-rank worker driver loops (non-overlap path).

Distributed scheduler design (v2)
=================================

Every PP=0 TP rank is now a *column driver*: it owns a real
:class:`Scheduler`, NCCL-broadcasts new front-end work to its peers
on the same PP stage, and only ships the resulting
:class:`SchedulePayload` over zmq to *its own column's* PP-other
followers (column ``k`` = ranks ``{k, tp_size+k, 2*tp_size+k, ...}``).

The motivation is the same as the overlap path's: the old design
had rank 0 as the sole scheduler and pushed a delta payload to every
TP follower over zmq each iteration. That broadcast was the dominant
source of inter-rank skew in TP=4 decode (~1.7 ms / iter on H100),
and even after the delta refactor still ate 50-200 us of wire
bookkeeping per iter. Moving the scheduler onto each column driver
keeps determinism (FIFO IDAllocator + identical broadcast input)
and removes both costs from the critical path.

PP>1 specifics
--------------

* Tokens still flow ``output_rank -> rank 0`` over the existing single
  PULL socket; rank 0 then NCCL-broadcasts the list to its PP=0 TP
  peers via :meth:`zmqComm.broadcast_tokens_to_tp` so each column's
  scheduler can ``add_next_tokens`` independently.
* PP-other ranks (``pp_rank > 0``) keep the :class:`FollowerSeqStore`
  mirror; they receive ``SchedulePayload`` deltas from their column's
  PP=0 TP=k driver.
* Sampling: every last-PP TP rank computes logits + samples in
  :meth:`ModelRunner.step_once`, but only the ``output_rank`` token
  list is shipped back. The other last-PP TP ranks do redundant
  sampling work that the design tolerates.
"""

import dataclasses
import logging
import os
import sys
import traceback
from collections import deque
from typing import List, Optional, Union

import torch
import torch.distributed as dist
from logger import logger

from gllm.distributed import wire
from gllm.distributed.comm import IPCPackage, zmqComm
from gllm.distributed.parallel_state import (
    dp_all_gather_meta,
    get_last_pp_rank,
    get_next_pp_rank,
    get_pp_group,
    get_pp_size,
    get_rank,
    get_tp_group,
    get_tp_rank,
    get_tp_size,
    get_world_size,
    init_dist,
    is_dp_attn,
    is_first_pp_rank,
    is_last_pp_rank,
    is_output_rank,
    recv_pp_data,
    send_pp_data,
    set_dp_forward_counts,
)
from gllm.runtime.config import EngineConfig
from gllm.runtime.input_data import InputData
from gllm.runtime.model_runner import ModelRunner, OverlapModelRunner
from gllm.runtime.profiler import TorchProfilerMixin
from gllm.runtime import sleep_mode
from gllm.scheduling.distributed import (
    DriverPayloadBuilder,
    FollowerSeqStore,
    SchedulePayload,
)
from gllm.scheduling.scheduler import Scheduler


# Sleep mode, requested by the front end.
# Control codes for sleep mode, next to the profiler's 1 (start) / 2 (stop).
MEMORY_SLEEP_CMD = 3
MEMORY_WAKE_CMD = 4
_MEMORY_CMDS = (MEMORY_SLEEP_CMD, MEMORY_WAKE_CMD)
_MEMORY_CMD_NAMES = {"sleep": MEMORY_SLEEP_CMD, "wake_up": MEMORY_WAKE_CMD}


class Worker(TorchProfilerMixin):
    # Sleep/wake command received from the frontend, executed by
    # ``_maybe_run_memory_cmd`` once this column has no work in flight.
    _pending_memory_cmd = None
    # Path of the front end's media arena (set by ``LLM.build_worker``).
    media_arena = None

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

        self.model_runner.init(self.mp_load_progress)
        self.hidden_size = self.model_runner.hidden_size
        self.ret_residual = self.model_runner.model.ret_residual

        self._init_role_state()

        self._maybe_init_disagg()

        if self.media_arena:
            wire.map_media_arena(self.media_arena)

        self.mp_alive[self.local_rank] = 1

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
        On TP0 it is handed to the coordinator; on the other TP ranks it is
        simply dropped -- the expanded, ready seq arrives later as a fanned-out
        ADMIT event (see :meth:`_apply_disagg_events`). Everything else (text,
        and the monolith path) goes straight to the scheduler on every column.
        """
        if not self._is_disagg_lm:
            self.scheduler.add_new_requests(seqs)
            return
        direct = []
        for seq in seqs:
            if getattr(seq, "mm_items", None):
                if self._disagg_coord is not None:
                    self._disagg_coord.submit(seq)
                # non-TP0: drop; the expanded seq returns via an ADMIT event.
            else:
                direct.append(seq)
        if direct:
            self.scheduler.add_new_requests(direct)

    def _apply_disagg_events(self, events) -> None:
        """Apply one iteration's fanned-out disagg events on this column.

        Runs identically on every PP0 TP rank (TP0 applies the authoritative
        objects it built; peers apply their freshly-pickled copies). ``ADMIT``
        registers the gate state + adds the expanded seq to this column's
        scheduler; ``ALLOC`` / ``FREE`` change *this rank's* cache arena;
        ``EMB_READY`` advances readiness (the rows are read in place later).
        Keeping all of them on the same fanned-out stream guarantees every
        column mutates its scheduler / model runner / arena in lockstep.
        """
        if not events:
            return
        mr = self.model_runner
        if events.frees:
            mr.disagg_free_pages(events.frees)
        if events.allocs:
            pages = mr.disagg_alloc_pages(events.allocs)
            if self._disagg_coord is not None:
                self._disagg_coord.on_pages(events.allocs, pages)
        for seq, state in events.admits:
            mr.disagg_register(seq.seq_id, state)
            self.scheduler.add_new_requests([seq])
        for seq_id, ordered_idx, _lo, hi, final in events.emb_ready:
            mr.disagg_mark_ready(seq_id, ordered_idx, hi, final)
        if events.aborts:
            # An admitted seq whose encode failed unrecoverably (coordinator
            # watchdog gave up). Drop it from every column's scheduler in this
            # same iteration; ``check_abort_seqs`` -> ``model_runner.free``
            # reclaims its page / SSM slot + disagg state on each rank.
            self.scheduler.add_abort_ids(events.aborts)

    def _init_role_state(self):
        """Build per-rank scheduler / follower-store state.

        Every PP=0 TP rank gets a :class:`Scheduler` + a
        :class:`DriverPayloadBuilder` (one builder per column; cursors
        are independent of other columns'). PP-other ranks get a
        :class:`FollowerSeqStore` mirroring their column's PP=0
        driver, plus a queue of pre-built :class:`InputData`. The
        old design constructed this only on rank 0 and relied on a
        rank-0-centric zmq broadcast; the new column-driver design
        means every PP=0 TP rank looks like rank 0 here, and PP-other
        ranks pull from their column's driver instead of from rank 0.
        """
        if is_first_pp_rank():
            self.scheduler = Scheduler(
                self.pp_size,
                self.model_runner,
                self.schedule_method,
            )
            # One DriverPayloadBuilder per column. We do NOT share a
            # single builder across columns -- each column has its own
            # zmq fanout and its own ``_pending_follower_frees``
            # accumulator, so the cursors must be per-rank.
            self.payload_builder = DriverPayloadBuilder()
        else:
            # Per-rank state mirror. Replaces the stateless "rebuild
            # InputData from a freshly-pickled GenerationSequence list every iter"
            # pattern with an incremental delta application.
            # VL models need ``seq.token_ids`` on the follower for *every*
            # prefill seq (even text-only ones) because ``_mm_prepare_cpu``'s
            # ``MRotaryEmbedding.get_input_positions`` + ``torch.isin`` paths
            # read it unconditionally; see :class:`FollowerSeq` docstring.
            self.follower_store = FollowerSeqStore(
                mm_needs_token_ids=self.model_runner.use_mm,
            )
            self.schedule_queue = deque()

    def _build_dummy_input(self, size: int = 1) -> InputData:
        """Build a throwaway ``size``-token decode batch for an idle DP group.

        Idle groups must still enter the forward (its MoE layers run a
        collective over the whole DP/EP world), so they ride along with a dummy
        batch whose sampled tokens are discarded. The dummy references the
        memory manager's dummy pages, so it never touches real KV state.
        """
        seqs = self.model_runner.create_dummy_seqs(size, runtime=True)
        dummy = InputData(
            use_buffer=False,
            memory_manager=self.model_runner.memory_manager,
            max_seq_length=self.model_runner.model_max_length,
        )
        dummy.cal_input(seqs)
        return dummy

    def recv_schedule_payload(self) -> None:
        """Poll for one :class:`SchedulePayload`, apply it, queue InputData.

        Non-blocking single recv. The follower-store apply is a few dict
        ops + a list comprehension; the heavy work (``cal_input``)
        happens here on the main thread, identical to the pre-refactor
        path. We deliberately apply frees *after* materializing the
        batch so a payload that frees a seq it also schedules (currently
        impossible, defensively handled) does the right thing.
        """
        payload = self.comm.recv_schedule_payload()
        if payload is None:
            return

        if payload.control_cmd != 0:
            self._apply_control_cmd(payload.control_cmd, payload.control_data)

        freed_seqs = [self.follower_store.get(sid) for sid in payload.frees]
        seqs = self.follower_store.apply_payload(payload)

        # Hybrid/SSM (GDN) under PP>1: mirror the driver's per-page snapshot-slot
        # assignments into this stage's ``page2ssm_snapshot`` so its local
        # ``_cal_ssm_metadata`` picks the same snapshot WRITE targets. Keyed by
        # physical page id; re-minted pages arrive again with a fresh slot.
        self._mirror_ssm_snapshot_slots(payload)

        # Clean up follower-local caches (VL ``embedding_cache``) for
        # seqs the driver just freed.  Important to do this *after*
        # ``apply_payload`` so we use the same eviction order rank-0
        # used (free-after-update => mirror is in the post-batch
        # state).
        if payload.frees:
            for sid, freed_seq in zip(payload.frees, freed_seqs):
                if freed_seq is not None:
                    self.model_runner.memory_manager.free_rep_slot(freed_seq)
                self.model_runner.free_follower_state(sid)

        # DP+PP: an idle DP group's filler microbatch carries no real seqs. Build
        # a dummy input of the agreed size so this stage still joins the MoE
        # collective; its sampled output is discarded (never sent to the driver).
        if payload.dp_dummy_size > 0:
            input_data = self._build_dummy_input(payload.dp_dummy_size)
            input_data.dp_counts = payload.dp_counts
            input_data.dp_padded_size = payload.dp_padded_size
            input_data.dp_dummy = True
            self.schedule_queue.append(input_data)
            return

        if not seqs:
            return

        input_data = InputData(
            use_buffer=False,
            memory_manager=self.model_runner.memory_manager,
            max_seq_length=self.model_runner.model_max_length,
        )
        input_data.cal_input(seqs)
        if payload.mrope_positions is not None:
            input_data.set_mrope_position(payload.mrope_positions)
        # DP+PP: replay the driver's agreed per-group counts + graph bucket so
        # this stage's MoE gather matches the rest of the world without a barrier.
        input_data.dp_counts = payload.dp_counts
        input_data.dp_padded_size = payload.dp_padded_size
        input_data.dp_dummy = False
        self.schedule_queue.append(input_data)

    def _mirror_ssm_snapshot_slots(self, payload) -> None:
        """Replicate the driver's page->snapshot-slot map on this PP follower.

        No-op unless the segment supports prefix snapshots. Mirror native slot
        assignments for ``_cal_ssm_metadata`` write targets. The follower does
        not infer snapshot validity; restore decisions arrive from the driver.
        """
        seg = getattr(self.model_runner.memory_manager, "segment", None)
        mirror = getattr(seg, "mirror_ssm_snapshot_slots", None)
        if mirror is None:
            return
        for upd in payload.updates:
            if upd.new_page_snap_slots:
                mirror(upd.new_page_ids, upd.new_page_snap_slots)

    def _apply_ssm_restores(self, seqs) -> None:
        """Replay driver prefix-cache-hit restores on this stage's GDN arena view.

        Each PP stage owns a different slice of the GDN layers, so the
        snapshot->working ``copy_state`` the driver ran on rank-0 must be redone
        here for this stage's local layers before the seq's forward reads its
        working slot. Same default stream as the forward => correctly ordered
        after the earlier prefill that wrote the snapshot.
        """
        ssm_segment = getattr(self.model_runner.memory_manager, "ssm_segment", None)
        if ssm_segment is None:
            return
        for seq in seqs:
            src = getattr(seq, "ssm_restore_src_slot", None)
            if src is not None and seq.recurrent_state_slot is not None:
                ssm_segment.copy_state(
                    "snapshot", src, "working", seq.recurrent_state_slot
                )

    def forward_pp(self):
        if len(self.schedule_queue) != 0:
            input_data: InputData = self.schedule_queue.popleft()
            recv_pp_data(
                get_last_pp_rank(),
                input_data.tokens_cpu.shape[0],
                self.model_runner.input_hidden_states,
                self.model_runner.input_residual,
                self.ret_residual,
            )
            self.model_runner.prepare_input(input_data=input_data)
            # Hybrid/SSM prefix-cache-hit restores for this stage's GDN layers,
            # issued before the forward reads the working slots.
            self._apply_ssm_restores(input_data.seqs)
            # DP+PP: this stage replays the driver's agreed per-group counts +
            # graph bucket (no local barrier); publish them so the MoE gather is
            # sized identically across the stage's DP groups.
            dp = is_dp_attn()
            dp_padded_size = None
            if dp:
                set_dp_forward_counts(getattr(input_data, "dp_counts", None))
                dp_padded_size = getattr(input_data, "dp_padded_size", None)
            try:
                output = self.model_runner.step_once(dp_padded_size=dp_padded_size)
            finally:
                if dp:
                    set_dp_forward_counts(None)
            if is_output_rank():
                # Idle-group dummies produce no real tokens: don't return them to
                # the driver (its scheduler only tracks real in-flight batches).
                if not (dp and getattr(input_data, "dp_dummy", False)):
                    self.comm.send_tokens(
                        (
                            output,
                            self.model_runner.last_logprobs,
                            self.model_runner.last_prompt_logprobs,
                        )
                    )
            elif not is_last_pp_rank():
                send_pp_data(output, get_next_pp_rank())

    def _polls_frontend(self) -> bool:
        """Whether this rank talks to the frontend (polls requests / sends output).

        Non-DP: only global rank 0 (unchanged). DP+EP: each DP group's
        ``tp_rank == 0`` is that group's column driver -- it polls its own
        request socket (bound at ``schedule_path_dp{dp_rank}``) and fans the
        input out to its TP peers via :meth:`zmqComm.broadcast_input_to_tp`.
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
        (see :meth:`zmqComm.broadcast_input_to_tp`) so every column
        driver adds the same requests / aborts / control commands to
        its local scheduler in lockstep, without consuming NVLink
        bandwidth that would otherwise contend with the model's
        per-layer all-reduce.
        """
        self._maybe_run_memory_cmd()
        if self._disagg_recv is not None:
            # Return embedding pages freed by earlier iterations before this
            # iteration's events, identically on every rank.
            self.model_runner.disagg_tick()
        cum: Optional[IPCPackage] = None
        if self._polls_frontend():
            cum = IPCPackage([])
            saw_log_override = False
            while True:
                ipc_package = self.comm.recv_ipc_package()
                if ipc_package is None:
                    break
                cum.schedule_lists.extend(ipc_package.schedule_lists)
                cum.abort_ids.extend(ipc_package.abort_ids)
                if ipc_package.log is not None:
                    cum.log = ipc_package.log
                    saw_log_override = True
                if ipc_package.control_cmd is not None:
                    code, data = self._translate_control_cmd(
                        ipc_package.control_cmd
                    )
                    if code != 0:
                        cum.control_cmd_code = code
                        cum.control_data = data
            if not saw_log_override:
                cum.log = None
            if cum.schedule_lists:
                cum.schedule_lists = self._refuse_invalid_requests(cum.schedule_lists)

        # TP0 control plane: drive the disagg coordinator (discovery / meta /
        # notif / dispatch / watchdog) once per iter and attach the resulting
        # ADMIT / EMB_READY events to the package so they fan out with the input
        # and every column applies them in this same iteration. Must run before
        # the empty-elision (events alone are enough to keep ``cum`` alive) and
        # before the broadcast so peers receive them.
        if self.rank == 0 and self._disagg_coord is not None:
            events = self._disagg_coord.poll()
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
            cum = self.comm.broadcast_input_to_tp(cum)

        if cum is None:
            return

        if cum.schedule_lists:
            self._admit_requests(cum.schedule_lists)
        if cum.disagg_events is not None:
            self._apply_disagg_events(cum.disagg_events)
        if cum.abort_ids:
            self.scheduler.add_abort_ids(cum.abort_ids)
            # TP0 also releases the embedding pages of aborted seqs still
            # pending pre-admission (the scheduler-side
            # teardown above already covers admitted seqs on every column).
            if self._disagg_coord is not None:
                self._disagg_coord.abort(cum.abort_ids)
        if cum.log is not None:
            self.scheduler.set_log(cum.log)
        if cum.control_cmd_code in _MEMORY_CMDS:
            # Sleep/wake must not race in-flight batches: defer until idle.
            # PP followers receive it when it actually runs.
            self._pending_memory_cmd = (cum.control_cmd_code, cum.control_data)
        elif cum.control_cmd_code != 0:
            # Apply locally on this column driver, then forward to
            # PP-other followers via the SchedulePayload mechanism so
            # they enable / disable the profiler in the same iter.
            self._apply_control_cmd(cum.control_cmd_code, cum.control_data)
            if get_pp_size() > 1:
                self.comm.broadcast_control_cmd(
                    cum.control_cmd_code, cum.control_data
                )

    def _refuse_invalid_requests(self, seqs):
        """Compile output constraints before admission (driver only).

        A rejected request is answered at once with an error and never reaches
        the scheduler, so a bad schema cannot fail inside the sampler.
        """
        from gllm.structured_output import validate_structured_output

        admitted, errors = [], {}
        for seq in seqs:
            spec = getattr(seq, "structured_output", None)
            if spec is not None:
                runner = self.model_runner
                try:
                    seq.structured_output = validate_structured_output(
                        spec, runner.tokenizer, runner.model_loader.vocab_size, seq.finish_tokens
                    )
                except ValueError as exc:
                    errors[seq.seq_id] = str(exc)
                    continue
            admitted.append(seq)
        if errors:
            pkg = IPCPackage([])
            pkg.free_ids = list(errors)
            pkg.request_errors = errors
            pkg.request_error_codes = {seq_id: "invalid_request" for seq_id in errors}
            self.comm.send_output(pkg)
        return admitted

    def _translate_control_cmd(self, control_cmd):
        """rank-0-only string -> (code, data) translation for broadcast."""
        if isinstance(control_cmd, tuple):
            # Sleep mode: ("sleep" | "wake_up", tags).
            name, tags = control_cmd
            return _MEMORY_CMD_NAMES.get(name, 0), tuple(tags)
        if control_cmd == "start_profile":
            import os
            import time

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
        if sleep_mode.KV_CACHE_TAG in tags and not allocator.is_sleeping(sleep_mode.KV_CACHE_TAG):
            # The arena contents are discarded: no prefix may hit them.
            dropped = self.model_runner.memory_manager.drop_cached_contents()
            if dropped:
                logger.info("Sleep mode: dropped %d cached prefix pages", dropped)
            if self._disagg_recv is not None:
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
        s = self.scheduler
        return not (
            s.seqs_to_prefill
            or s.seqs_to_decode
            or s.batch_running
            or s.next_tokens_queue
            or s._blocked_prefills
        )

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
        import time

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

    def recv_next_tokens(self):
        """Pull tokens off the output_rank => rank 0 socket and broadcast.

        For PP=1 the broadcast is a no-op: the sample tokens are
        already shared across the TP group inside ``run_batch_async``
        / ``step_once`` (every TP rank runs the sampler with the same
        all-reduced logits). For PP>1 only the ``output_rank`` (last
        PP, TP=0) samples and ships the int list back to rank 0; we
        then NCCL-fan it out to every PP=0 TP rank so each column
        driver's scheduler can ``add_next_tokens`` independently.
        """
        if get_pp_size() == 1:
            return

        next_tokens: Optional[List[int]] = None
        logprobs = None
        prompt_logprobs = None
        # The column driver that owns the token PULL socket. Non-DP: global
        # rank 0. DP+PP: each DP group's PP=0 TP=0 owns its own per-group token
        # leg (``token_path_dp{d}``); ``_polls_frontend`` is exactly that rank.
        if self._polls_frontend():
            recv = self.comm.recv_tokens()
            if recv is not None:
                # Output rank always ships ``(tokens, gen_logprobs,
                # prompt_logprobs)`` under PP>1.
                next_tokens, logprobs, prompt_logprobs = recv

        if get_tp_size() > 1:
            # Only the tokens need TP-fanout (every column driver runs its own
            # scheduler); logprobs live only on the poller, which is the sole
            # rank that forwards the IPC package to the frontend.
            next_tokens = self.comm.broadcast_tokens_to_tp(next_tokens)

        if next_tokens is not None:
            self.scheduler.add_next_tokens(next_tokens, logprobs, prompt_logprobs)

    def check_abort_seqs(self):
        """Process aborts on every column driver; only the driver replies."""
        ipc_package = self.scheduler.check_abort_seqs()
        if ipc_package is not None and self._polls_frontend():
            self.comm.send_output(ipc_package)

    def process_output(self):
        """Finalize this column's batch; only the driver replies to frontend."""
        pending = getattr(self.model_runner, "_dspark_confidence_sync_pending", None)
        if pending is None:
            ipc_package = self.scheduler.process_output()
            if ipc_package is not None and self._polls_frontend():
                self.comm.send_output(ipc_package)
            return
        # A synchronous TP=PP=DP=1 producer binds its finalized completion,
        # request objects and exact token-list object to this queue entry.
        # Clear first: failures/repeated calls must never publish it twice.
        self.model_runner._dspark_confidence_sync_pending = None
        completion, seqs, tokens = pending
        try:
            batches = self.scheduler.batch_running
            outputs = self.scheduler.next_tokens_queue
            if (
                not completion._confidence_finalize_finished or completion._confidence_settled
                or not batches or not outputs or outputs[0][0] is not tokens
                or len(batches[0]) != len(seqs)
                or any(a is not b for a, b in zip(batches[0], seqs))
            ):
                raise RuntimeError("confidence observation does not match the synchronous output queue")
            ipc_package = self.scheduler.process_output()
            if ipc_package is not None and self._polls_frontend():
                self.comm.send_output(ipc_package)
            committed_ids = set(ipc_package.act_schedule_ids) if ipc_package is not None else set()
            observed = {id(row.state.owner()) for row in completion.confidence_rows}
            abort_ids = getattr(self.scheduler, "abort_ids", ())
            completion.publish_confidence(committed_seqs=[
                seq for seq in seqs
                if id(seq) in observed and seq.seq_id in committed_ids and seq.seq_id not in abort_ids
                and not seq.is_finish and not getattr(seq, "_overlap_freed", False)
            ])
        except BaseException:
            completion.discard_confidence()
            raise

    def _build_schedule_payload(
        self,
        schedule_seqs: List,
    ) -> Optional[SchedulePayload]:
        """Build the per-column delta payload for this scheduling iteration.

        Each column driver maintains its own ``payload_builder``
        cursors (``_known``, ``_last_pages_len``) and its scheduler's
        ``_pending_follower_frees`` accumulator -- the column drivers
        run identical schedules, but the payloads are still local
        objects pickled by independent zmq sender threads. Returns
        ``None`` for ``world_size == 1`` (single-rank shortcut).
        """
        if get_world_size() <= 1:
            return None
        # Hybrid/SSM (GDN) models under PP>1: ship the driver's per-page SSM
        # snapshot-slot assignments (so followers pick the same snapshot WRITE
        # targets) and this iteration's prefix-cache-hit restores (so followers
        # replay the snapshot->working ``copy_state`` on their own GDN layers).
        # ``None`` / empty for non-hybrid or non-prefix-cache runs.
        ssm_page2snap = None
        ssm_restores = None
        mm = self.model_runner.memory_manager
        if getattr(mm, "ssm_segment", None) is not None and get_pp_size() > 1:
            seg = getattr(mm, "segment", None)
            ssm_page2snap = getattr(seg, "snapshot_slots", None)
            ssm_restores = mm.consume_pending_ssm_restores()
        return self.payload_builder.build(
            scheduled_seqs=schedule_seqs,
            frees=self.scheduler.consume_pending_follower_frees(),
            mrope_positions=None,
            use_mm=self.model_runner.use_mm,
            ssm_page2snap=ssm_page2snap,
            ssm_restores=ssm_restores,
        )

    def _dp_forward_barrier(self, real_ntok: int, is_decode: bool):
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

        Returns ``(counts_to_publish, padded_size)``, or ``None`` when *every*
        group is idle -- the caller then skips the forward in unison (a lone
        MoE collective would hang). ``counts_to_publish`` is what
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
        real_counts, decode_flags = dp_all_gather_meta(real_ntok, is_decode)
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

    def _dp_prepare_and_barrier(self, schedule_seqs):
        """Schedule-side half of the DP lockstep, shared by PP=1 and PP>1.

        Measures the local batch (idle groups report 0 tokens / decode so they
        don't veto the graph path), runs the cross-DP barrier, and pads an idle
        local group with a 1-token dummy so all kernels see >=1 token. Returns
        ``(real_ntok, counts_to_publish, padded_size)``, or ``None`` when every
        group is idle and the caller must skip the forward in unison.
        """
        real_ntok = 0
        # Idle groups have no batch; treat them as decode so they don't veto the
        # graph path (their 1-token dummy is a decode step).
        is_decode = True
        if schedule_seqs:
            self.model_runner.prepare_input(schedule_seqs)
            real_ntok = int(self.model_runner.input_data.tokens_cpu.shape[0])
            is_decode = self.model_runner.check_decode_batch()

        # Unconditional per-iter barrier: agree on who runs and whether the whole
        # world can take the graph path this step.
        barrier = self._dp_forward_barrier(real_ntok, is_decode)
        if barrier is None:
            return None
        counts_to_publish, padded_size = barrier

        # Idle replicas pad to a 1-token dummy so all kernels see >=1 token.
        if real_ntok == 0:
            dummy_seqs = self.model_runner.create_dummy_seqs(1, runtime=True)
            self.model_runner.prepare_input(dummy_seqs)
        return real_ntok, counts_to_publish, padded_size

    def _schedule_forward_dp(self):
        """DP-attention + EP scheduling step (lockstep across replicas).

        Runs the cross-DP barrier (:meth:`_dp_forward_barrier`), pads an idle
        local group with a 1-token dummy whose sampled token is discarded, and
        forwards. TP token fan-out within a DP group is unchanged.
        """
        schedule_seqs = self.scheduler.schedule_once()
        prepared = self._dp_prepare_and_barrier(schedule_seqs)
        if prepared is None:
            return
        real_ntok, counts_to_publish, padded_size = prepared

        set_dp_forward_counts(counts_to_publish)
        try:
            output = self.model_runner.step_once(dp_padded_size=padded_size)
        finally:
            set_dp_forward_counts(None)

        # Within a DP group (tp_size > 1) the sampled tokens must match across
        # TP ranks; random samplers aren't TP-identical, so broadcast from the
        # group's output rank (tp_rank == 0) -- exactly as the non-DP TP path
        # does. Every TP rank in the group runs an identical schedule, so they
        # all consume the tokens (or all skip, for an idle group).
        next_tokens = output
        # PP=1: the output rank (this group's tp0, == the frontend poller) holds
        # the logprobs locally; other TP ranks' scheduler output is discarded.
        logprobs = self.model_runner.last_logprobs if is_output_rank() else None
        if get_tp_size() > 1:
            next_tokens = self.comm.broadcast_tokens_to_tp(
                next_tokens if is_output_rank() else None
            )
        # Only a group with real work consumes the sampled tokens; the idle
        # dummy's output is discarded.
        if real_ntok > 0 and next_tokens is not None:
            self.scheduler.add_next_tokens(next_tokens, logprobs)

    def _schedule_forward_dp_pp(self):
        """PP=0 driver step for PP + DP-attention + EP.

        Same cross-DP barrier as :meth:`_schedule_forward_dp` (agree on who runs
        + whether the world can take the graph path), but this is PP=0 so the
        forward emits *hidden states* (not tokens). The agreed per-group counts +
        graph bucket ride the :class:`SchedulePayload` to this column's PP-other
        stages, which replay them without re-running the barrier. Sampled tokens
        come back later from the group's last stage via :meth:`recv_next_tokens`.
        """
        schedule_seqs = self.scheduler.schedule_once()
        prepared = self._dp_prepare_and_barrier(schedule_seqs)
        if prepared is None:
            return
        real_ntok, counts_to_publish, padded_size = prepared

        # Ship this column's schedule delta (real work) or a dummy marker to the
        # PP-other stages, piggybacking the agreed DP counts + graph bucket.
        if real_ntok > 0:
            payload = self._build_schedule_payload(schedule_seqs)
        else:
            payload = SchedulePayload()
        if payload is not None:
            payload = dataclasses.replace(
                payload,
                mrope_positions=self.model_runner.input_data.mrope_positions_cpu,
                dp_counts=counts_to_publish,
                dp_padded_size=padded_size,
                dp_dummy_size=(1 if real_ntok == 0 else 0),
            )
            self.comm.send_schedule_payload(payload)

        set_dp_forward_counts(counts_to_publish)
        try:
            output = self.model_runner.step_once(dp_padded_size=padded_size)
        finally:
            set_dp_forward_counts(None)
        # PP=0 is never the last stage: forward hidden states downstream.
        send_pp_data(output, get_next_pp_rank())

    def schedule_forward(self):
        if is_dp_attn():
            if get_pp_size() > 1:
                self._schedule_forward_dp_pp()
            else:
                self._schedule_forward_dp()
            return
        schedule_seqs = self.scheduler.schedule_once()
        if len(schedule_seqs) == 0:
            runner = getattr(self, "model_runner", None)
            if getattr(runner, "_dspark_verify_graph_config", None) is not None:
                runner._reset_dspark_verify_graph()
            elif getattr(runner, "_dspark_verify_eager_config", None) is not None:
                runner._reset_dspark_verify_eager()
            return
        verify_config = getattr(self.model_runner, "_dspark_verify_eager_config", None)
        graph_config = getattr(self.model_runner, "_dspark_verify_graph_config", None)
        if verify_config is not None and graph_config is not None:
            raise RuntimeError("synchronous verify policies must be mutually exclusive")
        # Each PP-0 column driver builds its own per-column delta payload
        # (cursors are per-rank). For ``pp_size > 1`` the payload also carries
        # ``mrope_positions`` for VL models, which only get computed inside
        # ``prepare_input``, so the send to PP-other followers must happen
        # *after* local input prep. For ``pp_size == 1``
        # ``send_schedule_payload`` is an inline no-op since this column has no
        # PP-other followers.
        payload = self._build_schedule_payload(schedule_seqs)
        # One authoritative call: decides whether this iteration speculates
        # (cached for the gate sites in prep / ``step_once``) and times the
        # previous decode iteration for the adaptive gate.
        _pure_decode = bool(schedule_seqs) and schedule_seqs[-1].computed_prompt
        self.model_runner.mtp_begin_iter(
            len(schedule_seqs) if _pure_decode else None,
            seqs=schedule_seqs if _pure_decode else None,
        )
        # See ``ModelRunner.mtp_prep_eligible``: an MTP step throws
        # this prep's per-token arrays away, so skip building them. The predicate
        # is False under PP>1 (fused needs the last PP rank), so the mrope
        # payload below is unaffected.
        if self.model_runner.mtp_prep_eligible(schedule_seqs):
            self.model_runner.prepare_input_mtp(schedule_seqs)
        else:
            self.model_runner.prepare_input(schedule_seqs)
        if payload is not None and get_pp_size() > 1:
            # Subsequent PP stages don't run ``_mm_prepare_cpu``,
            # so we ship the m-rope positions we just built.
            pp_payload = dataclasses.replace(
                payload,
                mrope_positions=(
                    self.model_runner.input_data.mrope_positions_cpu
                ),
            )
            self.comm.send_schedule_payload(pp_payload)
        if verify_config is not None or graph_config is not None:
            if (
                _pure_decode and self.model_runner.input_data.num_prefills == 0
                and self.model_runner.input_data.num_decodes == len(schedule_seqs)
            ):
                output = (
                    self.model_runner._dspark_run_dynamic_graph(schedule_seqs)
                    if graph_config is not None
                    else self.model_runner._dspark_run_dynamic_eager(schedule_seqs)
                )
            else:
                # Mixed/prefill steps keep the original path and its Batch;
                # no previous cohort's minimum-hold debt crosses this boundary.
                if graph_config is not None:
                    self.model_runner._reset_dspark_verify_graph()
                else:
                    self.model_runner._reset_dspark_verify_eager()
                plain_decodes = tuple(schedule_seqs[:self.model_runner.input_data.num_decodes])
                output = self.model_runner.step_once()
                if plain_decodes:
                    # Decode rows in a mixed ordinary step also age their old
                    # history. No Draft record or publication is synthesized.
                    self.model_runner._dspark_confidence_observer.advance_plain_decode(plain_decodes)
        else:
            output = self.model_runner.step_once()

        if is_last_pp_rank():
            # ``step_once`` returns a List[int] of sampled tokens on
            # every last-PP TP rank.
            next_tokens = output
            # Generation logprobs (if any) are computed on the output rank in
            # ``step_once`` and stashed on the runner as a per-batch-row list.
            logprobs = (
                self.model_runner.last_logprobs if is_output_rank() else None
            )
            if get_pp_size() == 1:
                # PP=1: every TP rank is also a column driver and
                # needs these tokens for ``add_next_tokens``. Random
                # samplers (top_k != 1, multinomial) are not
                # guaranteed to produce TP-identical tokens, so we
                # broadcast from output_rank within the TP group --
                # OverlapModelRunner does this on the GPU side, but
                # the eager non-overlap path doesn't, so we do it
                # explicitly here. For greedy decoding the broadcast
                # is harmless (~10us / iter).
                # MTP spec-decode returns per-seq token LISTS and runs
                # identically (greedy) on every TP rank, so the int-list
                # broadcast neither applies nor is needed -- skip it.
                is_mtp = bool(next_tokens) and isinstance(next_tokens[0], list)
                if get_tp_size() > 1 and not is_mtp:
                    next_tokens = self.comm.broadcast_tokens_to_tp(
                        next_tokens if is_output_rank() else None
                    )
                if next_tokens is not None:
                    self.scheduler.add_next_tokens(next_tokens, logprobs)
            elif is_output_rank():
                # PP>1: only output_rank's tokens flow back to
                # rank 0 via the existing token zmq pair; the other
                # column drivers pick them up in next iter's
                # ``recv_next_tokens`` (which NCCL-fans them out
                # across the PP-0 TP group). Generation + prompt logprobs ride
                # the same socket so rank 0 can attach them in
                # ``process_output``.
                self.comm.send_tokens(
                    (
                        next_tokens,
                        logprobs,
                        self.model_runner.last_prompt_logprobs,
                    )
                )
            # last-PP TP>0 ranks for PP>1: discard ``next_tokens``;
            # they don't drive a scheduler.
        else:
            send_pp_data(output, get_next_pp_rank())

    def run_pp0(self):
        """Per-iter loop run by every PP=0 TP rank."""
        self.check_abort_seqs()
        # ``recv_ipc_package`` also drives the disagg coordinator (TP0) and
        # applies its fanned-out ADMIT / EMB_READY events on every column.
        self.recv_ipc_package()
        self.recv_next_tokens()
        self.schedule_forward()
        self.process_output()

    def run_other(self):
        self.recv_schedule_payload()
        self.forward_pp()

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

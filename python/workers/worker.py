"""The model side of the worker loop.

The loop runs in Rust (``gllm._worker.FirstStage`` and ``LaterStage``):
receiving input and fanning it out to the TP peers, waiting for grammars, the
engine core's request queues, cache pages and launch/collect cadence, the
messages between pipeline stages, and the front end's tokens. It calls back
into this worker, its runner:

* ``launch(plan, ...)`` applies the plan's deltas (admitted and released
  requests, page-table growth) to the runner's per-slot state and enqueues the
  step on the forward stream; on a later stage ``follow`` does the same;
* ``collect(step)`` waits for a launched step's sampled tokens and returns
  them per row;
* ``speculate(seq_ids)`` and ``can_chain(seq_ids)`` answer the runner-side
  speculation gates (draft seeds, sampling, graph buckets);
* the rest prepares requests, forgets them, runs commands and joins the DP
  replicas' barrier.

A decode row's first input is the request's previous sample, which only the
device holds: it is staged as ``-(req + 1)`` and resolved from
:class:`~gllm.runtime.async_runtime.LastTokens`, which the sampler writes by
the step's ``req`` column. A speculative step keeps its acceptance on the
device for its successor, and scatters each row's last committed token into
``LastTokens`` on the device for a plain step that may follow.

Each request has one record (``gllm._worker.Request``), which the loop keeps
until its release; ``launch`` gets the records of the plan's rows. They stay
as admitted; everything that changes per step (staged input, prompt logprobs
targets, where a grammar or the repetition penalty stands) follows the plan or
the device.

Every first-stage TP rank runs its own core on the same inputs, so the ranks
of a stage stay in lockstep. Every pipeline stage keeps a ``LastTokens`` array:
the last stage samples into it, and earlier stages receive each step's tokens
and scatter them by request.
"""

import logging
from collections import deque
from dataclasses import dataclass
from itertools import groupby
from math import lcm
from typing import TYPE_CHECKING, Callable

import torch
from logger import logger

from gllm._worker import EngineCore, FirstStage, LaterStage, Links, connect, init_logging
from gllm.distributed import wire
from gllm.distributed.parallel_state import (
    dp_all_gather_rows,
    get_dp_rank,
    get_pp_size,
    get_rank,
    get_tp_rank,
    get_world_size,
    init_dist,
    is_dp_attn,
    is_dp_lockstep,
    is_first_pp_rank,
    is_last_pp_rank,
    is_output_rank,
    recv_object,
    send_object,
    warmup_pp_communicators,
)
from gllm.runtime.async_runtime import StepOutput
from gllm.runtime.core_plan import DeviceStep, PlanStaging
from gllm.runtime.dp_step import ReplicaStep
from gllm.runtime.profiler import TorchProfilerMixin
from gllm.speculative.drafter import SpecStep
from gllm.workers.launch import Launch
from gllm.workers.memory import MemoryCommands


if TYPE_CHECKING:
    from gllm.runtime.overlap_runner import OverlapModelRunner


def _op_kind(op) -> str:
    """What a plan's state op does, from its first word (see the engine
    core's ``StateOp::words``)."""
    if op[0] >= 0:
        return "restore"
    return "reset" if op[0] >= -2 else "commit"


@dataclass
class _Launched:
    """One step on the device, awaiting its sampled tokens."""

    step: int
    out: StepOutput
    seqs: list
    samples: list
    # Per row: request slot, and top-token counts of its logprobs and
    # prompt logprobs (-1: none), from the plan.
    reqs: list
    logprobs: list
    prompt_logprobs: list
    # Leading rows that decode, and every row's request id.
    num_decode: int
    seq_ids: tuple


class Worker(TorchProfilerMixin):
    """The worker loop's runner. The first pipeline stage runs the engine
    core; a later stage follows its plans."""

    # The first stage's engine core.
    core = None
    # Encoder disaggregation (``EmbeddingReceiver``) on the first stage.
    _receiver = None

    def __init__(self, launch: Launch, model_runner: "OverlapModelRunner",
                 on_ready: Callable[[], None] = lambda: None):
        config = launch.engine
        self.launch_info = launch
        self.config = config
        self.model_runner = model_runner
        self.on_ready = on_ready
        self.local_rank = launch.local_rank
        self.pp_rank = launch.pp_rank
        self.dp_rank = launch.dp_rank
        self.tp_rank = launch.tp_rank
        self.pp_size = config.pp_size
        self.dp_size = config.dp_size
        self.tp_size = config.tp_size
        self.init_profiler_state()

    def init_logger(self):
        from gllm.runtime.model_loader import quiet_hub_logging

        quiet_hub_logging()
        tp_ep_log = "TP" if not self.config.use_ep or self.tp_size == 1 else "TP/EP"
        if self.dp_size > 1:
            # DP replicas keep gLLM rank 0 (only EP uses the NCCL group), so
            # label them by DP rank to keep per-replica logs distinguishable.
            worker_id = f"DP{self.dp_rank}"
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
        init_logging("debug" if logger.isEnabledFor(logging.DEBUG) else "info")
        from gllm.distributed.parallel_state import (
            init_dp_ep,
            init_ragged_collectives,
            set_dp_info,
        )

        config = self.config
        rendezvous = (
            config.master_addr, config.master_port, config.assigned_layers, self.launch_info.master_fd)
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
                config.use_ep,
                self.local_rank,
                *rendezvous,
            )
            self.init_logger()
        else:
            # Record local_rank in parallel state: the pp=tp=1 path skips init_dist,
            # so without this every process reports get_local_rank()==0 and
            # draws the weight-load progress bar.
            set_dp_info(self.dp_rank, self.dp_size, local_rank=self.local_rank)
            self.init_logger()
            if self.pp_size > 1 or self.tp_size > 1:
                init_dist(
                    self.pp_size,
                    self.tp_size,
                    config.use_ep,
                    self.local_rank,
                    self.pp_rank,
                    self.tp_rank,
                    *rendezvous,
                )
        self.rank = get_rank()
        torch.cuda.set_device(f"cuda:{self.local_rank}")

        init_ragged_collectives()

        self.links = self._connect()

        # Bring up the custom NVLink-P2P all-reduce path before the model
        # runner builds CUDA graphs -- graph capture has to see the same
        # AR implementation that replay will use, otherwise the captured
        # NCCL kernel and the eager custom kernel disagree on streams /
        # buffers and we get gradual KV drift between TP ranks (we hit
        # this exact failure mode when overlap scheduling captured on the
        # wrong stream; see ``StepGraphs.capture``).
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
        self.model_runner.init()
        self._init_role_state()
        if config.receives_embeddings and is_first_pp_rank():
            from gllm.disagg.lm_manager import EmbeddingReceiver

            self._receiver = EmbeddingReceiver(self.model_runner, config.nixl_backend)
        self._memory = MemoryCommands(self.core, self._receiver)

        if self.launch_info.media_arena:
            wire.map_media_arena(self.launch_info.media_arena)

        self.on_ready()

        if is_last_pp_rank() or self._is_driver():
            # Only now: it holds the GIL about half of its 1-2 s, which would
            # delay the start by as much as it overlapped.
            self.model_runner.grammars.warm_up()

        logger.info("Initialization complete")
        self.loop = self._build_loop()
        if is_first_pp_rank():
            logger.info(
                "Rust engine core: %d pages of %d tokens, prefix cache %s",
                self._num_kv_pages, self.model_runner.memory_manager.page_size,
                "on" if self.config.enable_prefix_caching else "off",
            )

    def _connect(self) -> Links:
        exchange = (send_object, recv_object) if self.config.nnodes > 1 else None
        return connect(self.launch_info, exchange)

    def _is_driver(self) -> bool:
        """Whether this rank talks to the front end: TP rank 0 of the first
        stage, one per DP replica."""
        return is_first_pp_rank() and get_tp_rank() == 0

    # ---- construction ---------------------------------------------------

    def _build_loop(self):
        links = self.links
        if not is_first_pp_rank():
            return LaterStage(links.plans, logprobs=links.logprobs, last=is_last_pp_rank())
        self._init_media()
        return FirstStage(
            self.core,
            requests=links.requests, output=links.output, peers=links.peers,
            driver=links.driver, stages=links.stages, logprobs=links.logprobs,
            cross_node=self.config.nnodes > 1, lockstep=is_dp_lockstep(),
            disagg=self._receiver is not None, control_plane=self._receiver and self._receiver.control_plane,
        )

    def _init_media(self) -> None:
        """Encoded media rows live in arena slots the core claims per media
        item, shared by every prompt showing it, and keeps cached once no
        prompt reads them. A local encoder fills an item when a plan names
        it; a disaggregated one before the core admits its request."""
        mr = self.model_runner
        if not mr.use_mm:
            return
        cache = mr.media.attach_arena()
        self.core.register_mm(cache.arena.grid.span(cache.name),
                              mr.media.rows_per_slot, self._receiver is not None)
        self.core.set_mm_rows(*mr.media.rows_config())

    def _init_state(self, mm) -> dict:
        """Recurrent-state hooks; returns the core's hybrid arguments.

        Recurrent state shares the arena; its blocks are ids into the
        runner's state tensors, reset and restored as the plan says.
        """
        hybrid = {}
        self._state_segment = None
        ssm = mm.ssm_segment is not None
        mr = self.model_runner
        alignment = (
            getattr(mr.model, "ssm_prefill_checkpoint_alignment", 0)
            if ssm and self.config.enable_prefix_caching else 0
        )
        # A PP/TP plan is shared by all shards. All must be able to export
        # at the same boundary before the scheduler can merge prefill rows.
        if (self.config.enable_prefix_caching and get_world_size() > 1
                and torch.distributed.is_initialized()):
            alignments = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(alignments, alignment)
            alignment = lcm(*alignments) if all(alignments) else 0
        if ssm or mm.dsv4_state_segment is not None:
            self._state_segment = mm.ssm_segment if ssm else mm.dsv4_state_segment
            grid = mm.cache_arena.grid
            hybrid = dict(
                state_kind="ssm" if ssm else "compressor",
                state_span=grid.span("ssm_state" if ssm else "dsv4_state"),
                window_span=grid.span("ssm_window") if "ssm_window" in grid else 0,
                snapshot_stride=mm.ssm_snapshot_stride,
                snapshot_alignment=alignment,
            )
        # Snapshot blocks come from the plan; the runner only writes them.
        return hybrid

    def _init_role_state(self):
        # Idle DP filler steps on the device, oldest first.
        self._dummies: deque = deque()
        if not is_first_pp_rank():
            self._init_follower()
            return
        mr = self.model_runner
        mm = mr.memory_manager
        grid = mm.cache_arena.grid
        self._num_kv_pages = mm.num_pages
        reserved = [mm.dummy_page] if mm.dummy_page is not None else []
        hybrid = self._init_state(mm)
        pp = get_pp_size()
        # The core names each running request's device page-table row.
        tables = mr.input_data.page_tables
        self.core = EngineCore(
            vocab_size=mm.vocab_size,
            page_size=mm.page_size,
            num_pages=grid.pages,
            kv_span=grid.span("kv_cache"),
            reserved_pages=reserved,
            prefix_cache=self.config.enable_prefix_caching,
            maxd=self.config.maxd,
            maxp=self.config.maxp,
            max_num_batched_tokens=mr.max_num_batched_tokens,
            minp=self.config.minp,
            iterp=self.config.iterp,
            init_new_token_ratio=self.config.init_new_token_ratio,
            min_new_token_ratio=self.config.min_new_token_ratio,
            schedule_method=self.config.schedule_method,
            pp_size=pp,
            world_size=get_world_size(),
            collect_lag=mr.overlap_depth,
            spec_k=mr.speculator.num_drafts,
            spec_max_batch=mr.speculator.max_batch,
            table_rows=tables.capacity,
            # Bounds the pages reserved for a pipeline's drafts.
            max_len=mr.speculator.draft_page_limit,
            **hybrid,
        )
        self._page_tables = tables
        # Later stages follow the plans.
        self._pipelined = pp > 1
        self._launched: deque = deque()
        # Pinned and device copies of the plans in flight.
        self._staging = PlanStaging(mr.forward_stream.device)

    # ---- requests -------------------------------------------------------

    def prepare(self, req, arena) -> None:
        """Give a decoded request its output constraint and media inputs."""
        wire.prepare(req, arena)

    def media_bytes(self, reqs) -> list:
        """The media-arena bytes ``reqs`` view, for peers on other nodes."""
        return wire.arena_bytes(reqs)

    def grammar(self, req) -> tuple:
        """Compile a request's grammar; ``(done, error)`` so far."""
        future = self.model_runner.grammars.request(req)
        if not future.done():
            return False, None
        exc = future.exception()
        if exc is not None and not isinstance(exc, ValueError):
            logger.error("Compiling the grammar of request %d failed", req.seq_id, exc_info=exc)
        return True, None if exc is None else str(exc)

    def compile_grammar(self, schema, tag, stop_tokens) -> None:
        """Start on the grammar of a request that will follow."""
        self.model_runner.grammars.compile(schema, tag, stop_tokens)

    def release(self, released) -> None:
        """Forget requests: ``(seq_id, slot)``, no slot if they held none."""
        for _, slot in released:
            if slot is not None:
                self.model_runner.release(slot)

    def mm_zero_slots(self, slots) -> None:
        self.model_runner.media.zero_slots(slots)

    def settle(self) -> None:
        """Wait for every launched step the loop has let go of."""
        if is_first_pp_rank():
            self._retire_dummies(0)
        else:
            self._retire(0)

    def memory(self, name: str, tags) -> str:
        """Run a sleep-mode command (:meth:`MemoryCommands.run`)."""
        return self._memory.run(name, tags)

    # ---- DP attention ---------------------------------------------------
    #
    # Each DP replica runs its own core on its own requests, but the MoE
    # layers run collectives over every replica. Every tick therefore joins
    # one barrier that gathers each replica's rows: the replica that
    # launches a step joins it from ``launch``; one that does not joins after
    # the tick and, if any other replica has work, runs a filler step whose
    # output is discarded. From the same rows every rank decides which CUDA
    # graphs, if any, all of them replay (``gllm.runtime.dp_step``).

    def dp_join(self, step, idle: bool = False):
        """Cross-DP lockstep barrier: agree on who runs. Only for replicas that
        share experts (``is_dp_lockstep``).

        Every replica schedules its *own* shard independently, so the batches
        (and even whether a replica has any work) differ per replica. But the
        EP MoE layers gather inputs and reduce outputs across replicas,
        so all replicas must enter -- and stay in -- the forward
        together. We enforce that with a single unconditional all-gather of
        what each replica runs (a :class:`~gllm.runtime.dp_step.ReplicaStep`), once per iteration.

        ``idle`` marks a replica with nothing left to run (see
        ``dp_all_gather_rows``). Returns every replica's step and whether all
        of them are idle. From these the loop (``rust/worker``) picks what a
        replica without work runs next to the others, or that all skip the
        forward in unison (a lone MoE collective would hang), and every rank
        how they run (``DpSteps.plan``).
        """
        return dp_all_gather_rows(step, idle)

    def _retire_dummies(self, keep: int) -> None:
        """Filler steps share the runner's output buffers with real steps:
        settle the oldest so a launch never reuses a buffer in flight."""
        while self._dummies and len(self._dummies) + self._num_in_flight() > keep:
            copy_done = self._dummies.popleft()
            if copy_done is not None:
                copy_done.synchronize()

    def _num_in_flight(self) -> int:
        return len(self._launched) if is_first_pp_rank() else len(self._in_flight)

    def filler(self, dp) -> None:
        """Launch a one-row step on the dummy page, as ``dp`` counts this
        replica, whose output nobody reads."""
        mr = self.model_runner
        first = is_first_pp_rank()
        if first:
            self._retire_dummies(mr.overlap_depth)
        done = mr.dp.run_filler(mr.dp.plan(dp), ReplicaStep(*dp[get_dp_rank()]))
        if first:
            self._dummies.append(done)
        else:
            self._in_flight.append(done)
            self._retire(self._lag)

    def log_stats(self) -> None:
        core = self.core
        if core.idle():
            return
        total = self._num_kv_pages
        used = total - core.num_free_pages()
        looked_up, hit = core.cache_stats
        line = "#live: %4d memory_util: %5.2f %% #preempted: %d" % (
            core.num_live_requests(), 100.0 * used / max(total, 1), core.num_preempted(),
        )
        if self.config.enable_prefix_caching:
            line += " cache_hit_rate: %5.2f %%" % (100.0 * hit / max(looked_up, 1))
        if self.model_runner.speculator.enabled:
            launched, leaves, waited = core.spec_stats
            line += " spec_steps: %d spec_exits: %d exit_wait_ms: %.1f" % (
                launched, leaves, waited / 1000.0)
        logger.info(line)
        if self.model_runner.speculator.enabled:
            self._log_spec_accept()

    def _log_spec_accept(self) -> None:
        """Draft acceptance of the verify rows collected since the last log.

        Draft acceptance rate = accepted / (drafts * k); mean acceptance
        length = 1 + accepted / drafts (the 1 is the target's bonus token);
        per-position rate i = share of drafts accepting past position i.
        """
        drafts, accepted, per_pos = self.core.take_spec_accept()
        if drafts:
            k = self.model_runner.speculator.num_drafts
            logger.info(
                "MTP metrics: Mean acceptance length: %.2f, Accepted: %d tokens, "
                "Drafted: %d tokens, Per-position acceptance rate: %s, "
                "Draft acceptance rate: %.1f%%",
                1.0 + accepted / drafts, accepted, drafts * k,
                ", ".join(f"{n / drafts:.3f}" for n in per_pos),
                100.0 * accepted / (drafts * k),
            )

    # ---- steps ----------------------------------------------------------

    def _apply(self, plan, released, admitted, encodes) -> None:
        self.release(released)
        mr = self.model_runner
        for slot, seq in admitted:
            mr.admit(slot, seq)
        # In order before the forward: zero released media slots, apply the
        # state ops, then (in the multimodal prep) encode the named items
        # and read every prefill row's media from the slots the plan names.
        if plan.view("mm_zero").shape[0]:
            mr.media.zero_slots(plan.view("mm_zero").tolist())
        plan.encodes = encodes
        if plan.view("state_ops").shape[0]:
            self.run_state_ops(plan["state_ops"])

    def run_state_ops(self, ops) -> None:
        """In order, on the forward stream: after every earlier step, before
        this one's forward."""
        if not ops:
            return
        mr = self.model_runner
        seg = self._state_segment
        with torch.cuda.stream(mr.forward_stream):
            # Runs of one kind go together; the kinds stay in order, as a
            # restore may land on memory reset earlier in this step.
            for kind, run in groupby(ops, key=_op_kind):
                if kind == "reset":
                    run = list(run)
                    seg.reset_blocks([slot for op, slot in run if op == -1])
                    windows = [slot for op, slot in run if op == -2]
                    if windows:
                        seg.reset_windows(windows)
                elif kind == "restore":
                    for src, dst in run:
                        seg.copy_state("snapshot", src, "working", dst)
                else:
                    seg.commit_windows(
                        [(slots & 0xFFFFFFFF, slots >> 32, -2 - op) for op, slots in run])

    def launch(self, data, released, admitted, seqs, encodes, dp=None) -> None:
        """Run a plan: ``released`` requests as ``(seq_id, slot)``,
        ``admitted`` ones as ``(slot, record)``, each row's record, and the
        media items to encode as ``(record, item, slots)``. ``dp`` is what
        the DP replicas' barrier agreed on for the step, if there are any."""
        plan = self._staging.load(data)
        self._apply(plan, released, admitted, encodes)
        if not seqs:
            raise RuntimeError(f"engine core launched empty step {plan.step}")
        if dp is not None:
            self._retire_dummies(self.model_runner.overlap_depth)
            dp = self.model_runner.dp.plan(dp)
        out = self.model_runner.launch(seqs, SpecStep(plan, self._upload(plan), dp))
        self._launched.append(_Launched(
            plan.step, out, seqs, plan.view("samples").tolist(), plan.view("req").tolist(),
            plan.view("logprobs").tolist(), plan.view("prompt_logprobs").tolist(),
            num_decode=plan.num_decode, seq_ids=tuple(plan.view("seq").tolist())))

    def _upload(self, plan) -> DeviceStep:
        """Copy the step's device input on the forward stream, in one copy,
        and apply its page-table writes."""
        if not plan.staged:
            raise RuntimeError(f"step {plan.step} has no staged input")
        stream = self.model_runner.forward_stream
        step = self._staging.upload(plan, stream)
        if step.writes is not None:
            with torch.cuda.stream(stream):
                self._page_tables.apply_device_writes(step.writes)
        return step

    def collect(self, step: int):
        entry = self._launched.popleft()
        if entry.step != step:
            raise RuntimeError(f"collect of step {step}, oldest launched is {entry.step}")
        if entry.out.completion is None:
            return self._collect_plain(entry)
        rows = self._collect_speculative(entry)
        prompt = self._prompt_logprobs(entry)
        # Speculative rows carry no generation logprobs.
        return (rows, [], prompt) if prompt else rows

    def _collect_plain(self, entry: _Launched):
        entry.out.done.synchronize()
        tokens = self.model_runner.speculator.host_tokens(entry.out.buf_idx, len(entry.seqs))
        # A pipelined step's logprobs come from the last stage.
        if self._pipelined or not self._is_driver():
            return tokens
        logprobs = self._logprob_rows(entry)
        prompt = self._prompt_logprobs(entry)
        if logprobs is None and not prompt:
            return tokens
        return tokens, logprobs or [], prompt

    def _logprob_rows(self, entry: _Launched):
        """The step's logprob host buffers, which the core slices per row:
        ``(sampled, top ids, top logprobs, k, samples, counts)``."""
        n, (_, buf_idx, k, _) = len(entry.seqs), entry.out
        if k is None:
            return None
        mr = self.model_runner
        return (
            mr.lp_sampled_bufs[buf_idx][:n].numpy().tobytes(),
            mr.lp_topid_bufs[buf_idx][:n, :k].numpy().tobytes() if k else b"",
            mr.lp_topval_bufs[buf_idx][:n, :k].numpy().tobytes() if k else b"",
            k, entry.samples, entry.logprobs,
        )

    def _prompt_logprobs(self, entry: _Launched) -> list:
        """``(row, logprobs)`` of each prompt the step completed, once per
        request: the core sends them with the row's token."""
        out = []
        for i, (n, req) in enumerate(zip(entry.prompt_logprobs, entry.reqs)):
            if not (entry.samples[i] and n >= 0):
                continue
            data = self.model_runner.prompt_logprobs.take(req)
            if data is not None:
                out.append((i, data))
        return out

    def _collect_speculative(self, entry: _Launched):
        completion, decode = entry.out.completion, entry.seqs[:entry.num_decode]
        # A step collected while its successor runs no longer describes the
        # device state of the successor's requests.
        newer = any(e.out.completion is not None for e in self._launched)
        committed = self.model_runner.speculator.collect(
            completion, decode, entry.seq_ids[:len(decode)],
            materialize_state=not newer, materialize_seqs=entry.seqs,
        )
        if entry.seq_ids != tuple(completion.output_seq_ids):
            raise RuntimeError(f"speculative step {entry.step} completed other requests")
        # ``(grid, width, extra)`` host bytes; the core reads the rows that sample.
        return committed

    def speculate(self, seq_ids, reqs, ctx) -> bool:
        return self.model_runner.speculator.can_speculate(seq_ids, reqs, ctx)

    def can_chain(self, seq_ids, top_ks) -> bool:
        return self.model_runner.speculator.can_chain(top_ks)

    # ---- later pipeline stages ------------------------------------------

    def _init_follower(self) -> None:
        mr = self.model_runner
        self._init_state(mr.memory_manager)
        # Rows of the device page table are the first stage's core's.
        self._page_tables = mr.input_data.page_tables
        self._staging = PlanStaging(mr.forward_stream.device)
        # Launched steps, kept until the sampled tokens are copied out.
        self._in_flight: deque = deque()
        self._lag = mr.overlap_depth

    def follow(self, data, released, admitted, seqs, dp):
        """Run a plan of the first stage, as :meth:`launch` does there.
        Returns what the first stage waits for if this rank reports the
        logprobs that rows asked for: ``(rows, prompts by slot)``."""
        plan = self._staging.load(data)
        mr = self.model_runner
        self.release(released)
        for slot, seq in admitted:
            mr.admit(slot, seq)
        if plan.view("state_ops").shape[0]:
            self.run_state_ops(plan["state_ops"])
        step = self._upload(plan)
        if dp is not None:
            dp = mr.dp.plan(dp)
        out = mr.launch(seqs, SpecStep(plan, step, dp))
        self._in_flight.append(out.done)
        report = None
        tops, prompt_tops = plan.view("logprobs"), plan.view("prompt_logprobs")
        if is_output_rank() and ((tops >= 0).any() or (prompt_tops >= 0).any()):
            out.done.synchronize()
            report = self._step_logprobs(plan, len(seqs), out.buf_idx, out.lp_k)
        self._retire(self._lag)
        return report

    def _step_logprobs(self, plan, batch_size, buf_idx, lp_k) -> tuple:
        mr = self.model_runner
        rows = []
        if lp_k is not None:
            sampled = mr.lp_sampled_bufs[buf_idx][:batch_size].tolist()
            ids = vals = [[]] * batch_size
            if lp_k:
                ids = mr.lp_topid_bufs[buf_idx][:batch_size, :lp_k].tolist()
                vals = mr.lp_topval_bufs[buf_idx][:batch_size, :lp_k].tolist()
            rows = list(zip(sampled, ids, vals))
        # A prompt's logprobs go back with a row that samples, which the
        # first stage hands to the core.
        prompts = {}
        reqs = plan.view("req")
        done = (plan.view("prompt_logprobs") >= 0) & (plan.view("samples") != 0)
        for req in reqs[done].tolist():
            data = mr.prompt_logprobs.take(req)
            if data is not None:
                prompts[req] = data
        return rows, prompts

    def _retire(self, keep: int) -> None:
        """The last stage reuses an output buffer only after its copy."""
        while len(self._in_flight) > keep:
            copy_done = self._in_flight.popleft()
            if is_last_pp_rank():
                copy_done.synchronize()

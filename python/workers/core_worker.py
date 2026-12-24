"""Worker driven by the Rust engine core.

The core (``gllm._engine_core.EngineCore``) owns request queues, cache pages
and the launch/collect cadence of overlap scheduling. Each ``tick`` it calls
back into this worker, which acts as its runner:

* ``launch(plan)`` applies the plan's deltas (admitted requests, page-table
  growth, released slots) to per-request runner records and enqueues the step
  on the forward stream;
* ``collect(step)`` waits for a launched step's sampled tokens and returns
  them per row;
* ``speculate(seq_ids)`` and ``can_chain(seq_ids)`` answer the runner-side
  speculation gates (draft seeds, sampling, graph buckets).

A decode row's first input is the request's previous sample, which only the
device holds: it is staged as ``-(req + 1)`` and resolved from
:class:`~gllm.runtime.async_runtime.LastTokens`, which the sampler writes by
the step's ``req`` column. A speculative step keeps its acceptance on the
device for its successor, and scatters each row's last committed token into
``LastTokens`` on the device for a plain step that may follow.

Runner records are the decoded front-end requests
(``gllm._engine_core.WireRequest``), left as admitted: they hold what the model needs per request (prompt, sampling
parameters, structured-output and logprob settings). Everything that
changes per step (staged input, prompt logprobs targets, where a grammar
or the repetition penalty stands) follows the plan or the device.

Every PP-0 TP rank runs its own core on the same inputs, so the ranks of a
stage stay in lockstep; only the frontend poller sends output.

With pipeline parallelism the first stage forwards each plan to the same TP
rank of every later stage, as a msgpack ``StagePayload`` that also carries
the plan's request column, state commands and snapshot blocks. Every stage
keeps a ``LastTokens`` array: the last stage samples into it, and earlier
stages receive each step's tokens and scatter them by request.
"""

import time
from collections import deque
from dataclasses import dataclass, field
from functools import partial
from math import lcm
from typing import Dict, List, Optional

import numpy as np
import torch
from logger import logger

from gllm._engine_core import EngineCore, WireRequest
from gllm.distributed import wire
from gllm.distributed.parallel_state import (
    get_pp_size,
    get_world_size,
    is_dp_attn,
    is_first_pp_rank,
    is_last_pp_rank,
    is_output_rank,
    set_dp_forward_counts,
)
from gllm.runtime.async_runtime import LastTokens
from gllm.runtime.core_plan import DeviceStep, PlanStaging
from gllm.runtime.input_data import InputData
from gllm.runtime.sleep_mode import KV_CACHE_TAG
from gllm.workers.worker import Worker

# How long an idle worker blocks waiting for input before it looks again.
IDLE_WAIT_MS = 100


@dataclass
class _Launched:
    """One step on the device, awaiting its sampled tokens."""

    step: int
    copy_done: object
    batch_size: int
    buf_idx: int
    lp_k: Optional[int]
    seqs: list
    samples: list
    # Per row: request slot, and top-token counts of its logprobs and
    # prompt logprobs (-1: none), from the plan.
    reqs: list
    logprobs: list
    prompt_logprobs: list
    # Keeps the staged CPU input alive until the forward stream consumed it.
    input_data: object = None
    # A speculative step: its device completion and decode rows.
    completion: object = None
    decode: list = field(default_factory=list)
    # A speculative step's request ids, per row, from the plan.
    seq_ids: tuple = ()


class _Frontdoor:
    """What ``Worker.recv_ipc_package`` hands its scheduler, routed to the core."""

    def __init__(self, worker: "CoreWorker"):
        self._worker = worker

    def add_new_requests(self, seqs) -> None:
        self._worker.admit(seqs)

    def add_abort_ids(self, ids) -> None:
        self._worker.core.add_aborts([int(i) for i in ids])

    def set_log(self, log) -> None:
        self._worker.log = bool(log)


class CoreWorker(Worker):
    """Worker whose scheduling decisions come from the Rust engine core.

    The first pipeline stage runs the core; a later stage follows its plans.
    """

    def init(self):
        Worker.init(self)
        if not is_first_pp_rank():
            return
        self._init_media()
        logger.info(
            "Rust engine core: %d pages of %d tokens, prefix cache %s",
            self._num_kv_pages, self.model_runner.memory_manager.page_size,
            "on" if self.model_runner.enable_prefix_caching else "off",
        )

    # ---- construction ---------------------------------------------------

    def _init_media(self) -> None:
        """Encoded media rows live in arena slots the core claims per media
        item, shared by every prompt showing it, and keeps cached once no
        prompt reads them. A local encoder fills an item when a plan names
        it; a disaggregated one before the core admits its request."""
        mr = self.model_runner
        if not mr.use_mm:
            return
        arena = mr.memory_manager.cache_arena
        cache = mr.mm_attach_arena()
        self.core.register_mm(cache.slot_bytes // arena.physical_page_bytes,
                              mr._mm_rows_per_slot, self._disagg_recv is not None)
        self.core.set_mm_rows(*mr.mm_rows_config())
        if self._disagg_coord is not None:
            self._disagg_coord.media_slots = self.core.media_slots

    def _init_state(self, mm) -> dict:
        """Recurrent-state hooks; returns the core's hybrid arguments.

        Recurrent state shares the arena; its blocks are ids into the
        runner's state tensors, reset and restored as the plan says.
        """
        arena = mm.cache_arena
        hybrid = {}
        self._state_segment = None
        ssm = mm.ssm_segment is not None
        mr = self.model_runner
        alignment = (
            getattr(mr.model, "ssm_prefill_checkpoint_alignment", 0)
            if ssm and mr.enable_prefix_caching else 0
        )
        # A PP/TP plan is shared by all shards. All must be able to export
        # at the same boundary before the scheduler can merge prefill rows.
        if (mr.enable_prefix_caching and not self._dp and get_world_size() > 1
                and torch.distributed.is_initialized()):
            alignments = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(alignments, alignment)
            alignment = lcm(*alignments) if all(alignments) else 0
        if ssm or mm.dsv4_state_segment is not None:
            state_cache = arena.cache("ssm_state" if ssm else "dsv4_state")
            self._state_segment = mm.ssm_segment if ssm else mm.dsv4_state_segment
            hybrid = dict(
                state_kind="ssm" if ssm else "compressor",
                state_span=state_cache.slot_bytes // arena.physical_page_bytes,
                snapshot_stride=mm.ssm_snapshot_stride,
                snapshot_alignment=alignment,
            )
        # Snapshot blocks come from the plan; the runner only writes them.
        return hybrid

    def _init_role_state(self):
        self._dp = is_dp_attn()
        # Idle DP filler steps on the device, oldest first.
        self._dummies: deque = deque()
        if not is_first_pp_rank():
            self._init_follower()
            return
        mr = self.model_runner
        mm = mr.memory_manager
        arena = mm.cache_arena
        kv_cache = arena.cache("kv_cache")
        kv_span = kv_cache.slot_bytes // arena.physical_page_bytes
        self._num_kv_pages = mm.num_pages
        reserved = [mm.dummy_page] if mm.dummy_page is not None else []
        hybrid = self._init_state(mm)
        pp = get_pp_size()
        # The core names each running request's device page-table row.
        tables = mr.input_data.page_tables
        # Pipelines and DP attention never speculate.
        spec_k = (mr.speculative_num_draft_tokens
                  if mr.mtp_enabled and pp == 1 and not self._dp else 0)
        self.core = EngineCore(
            vocab_size=mm.vocab_size,
            page_size=mm.page_size,
            num_pages=arena.allocator.num_physical_pages,
            kv_span=kv_span,
            reserved_pages=reserved,
            prefix_cache=bool(mr.enable_prefix_caching),
            maxd=mr.maxd,
            maxp=mr.maxp,
            max_num_batched_tokens=mr.max_num_batched_tokens,
            minp=mr.minp,
            iterp=mr.iterp,
            init_new_token_ratio=mr.init_new_token_ratio,
            min_new_token_ratio=mr.min_new_token_ratio,
            schedule_method=self.schedule_method,
            pp_size=pp,
            world_size=get_world_size(),
            collect_lag=mr.overlap_depth,
            spec_k=spec_k,
            spec_max_batch=max(int(getattr(mr, "_mtp_max_batch", 0)), 0),
            table_rows=tables.capacity,
            **hybrid,
        )
        self._page_tables = tables
        # Later stages follow the plans.
        self._pipelined = pp > 1
        # Released between plans: the later stages learn of them by seq_id.
        self._follower_frees: List[int] = []
        # The scheduler-facing surface ``Worker.recv_ipc_package`` uses.
        self.scheduler = _Frontdoor(self)
        self.log = True
        # Sampled tokens by request slot; replaces the runner's future map.
        mr.future_map = LastTokens(
            mr.max_running_seqs, mr.forward_stream.device, getattr(mr, "feedback_stream", None)
        )
        self._waiting: Dict[int, WireRequest] = {}
        self._by_req: Dict[int, WireRequest] = {}
        # Released since the last publish.
        self._released: List[int] = []
        self._launched: deque = deque()
        # Pinned and device copies of the plans in flight.
        self._staging = PlanStaging(mr.forward_stream.device)
        self._log_time = 0.0

    # ---- encoder disaggregation -----------------------------------------

    def _disagg_claim(self, allocs) -> list:
        """Claim media slots for ``(seq_id, item_idx, key, count)`` in order:
        ``(cached, slots)`` each, ``None`` once one fails (the rest are
        skipped, so large items are not starved)."""
        out = []
        for seq_id, idx, key, count in allocs:
            got = None if out and out[-1] is None else self.core.claim_media(
                seq_id, idx, key, count)
            if got is None:
                out.append(None)
                continue
            cached, slots, zero, ops = got
            # What the next plan would run before its forward may cover the
            # slots: run it now, before the encoder may write.
            if zero:
                self.model_runner.mm_zero_slots(zero)
            self._run_state_ops(ops)
            out.append((cached, list(slots)))
        return out

    def _disagg_unpin(self, unpins) -> None:
        for seq_id, idx, ok in unpins:
            self.core.unpin(seq_id, idx, ok)

    def _disagg_landed(self, emb_ready) -> None:
        """Rows an outside encoder wrote: a request whose rows are still
        arriving prefills only up to its first missing one."""
        for seq_id, idx, _lo, hi, final in emb_ready:
            self.core.media_landed(seq_id, idx, hi, final)

    # ---- frontend -------------------------------------------------------

    def admit(self, reqs) -> None:
        """Admit decoded front-end requests (``WireRequest`` records)."""
        mr = self.model_runner
        for req in reqs:
            # Content-derived ids for the prefix cache, so prompts that differ
            # only in their images never share pages.
            mr._mm_precompute_hash(req)
            # The core reads the prompt and settings off the record itself.
            self.core.add_wire_request(
                req,
                mrope_delta=int(getattr(req, "mrope_delta", 0) or 0),
                media=self._media_items(req),
                **self._media_layout(req),
            )
            self._waiting[req.seq_id] = req

    # ---- dedicated single-request offline prefill/decode ----------------

    def _pd_cache(self):
        from gllm.transfer.pd_connector import checkpoint_id

        mr = self.model_runner
        mm = mr.memory_manager
        if (self._dp or self._pipelined or get_world_size() != 1 or mr.mtp_enabled or mr.enable_prefix_caching
                or mr.use_mm or self._state_segment is not None or mm.use_mla
                or mm.segment.index_head_dim or getattr(mr, "dspark_enabled", False)):
            raise ValueError("PD handoff requires a dedicated plain GQA worker")
        if mr.model_loader.load_format != "auto":
            raise ValueError("PD requires checkpoint weights, not dummy loading")
        if not hasattr(self, "_pd_checkpoint"):
            self._pd_checkpoint = checkpoint_id(mr)
        return mm.segment, (self._pd_checkpoint, mm.dtype)

    def _check_pd_budget(self, prompt_len: int, output_len: int) -> None:
        # The wire budget is already resolved, but each worker has its own limit.
        if output_len <= 0 or prompt_len + output_len > self.model_runner.model_max_length:
            raise ValueError("PD requires a positive output budget within the context window")

    def run_pd_prefill(self, manager, seq: Optional[WireRequest] = None) -> Optional[bool]:
        """P: run a fresh prompt, or retry a definitive refusal with seq=None.

        Return None on local termination, False on rejection and True on ACK.
        An unknown outcome raises and leaves the dedicated core pinned.
        """
        from gllm.transfer.pd_connector import pack_prompt_kv

        pack = partial(pack_prompt_kv, *self._pd_cache())
        if seq is not None:
            if (seq.temperature != 0 or seq.repetition_penalty != 1 or seq.has_media
                    or seq.mm_contents or seq.mm_items or self._media_items(seq)
                    or seq.logprobs_enabled or seq.prompt_logprobs_enabled
                    or seq.structured is not None or seq.structured_output is not None):
                raise ValueError("PD requires greedy text without logprobs or constraints")
            self._check_pd_budget(len(seq), seq.output_len)
            manager.check_available()
            self.core.add_pd_prefill(seq.seq_id, seq.token_ids, seq.finish_tokens,
                                     seq.output_len, seq.ignore_eos)
            self._waiting[seq.seq_id] = seq
            # Reuse launch, collect and publication without polling the online frontend.
            while self.core.pd_ready() is None:
                self.core.tick(self)
                self._publish()
                if self.core.idle():
                    manager.finish_on_source()
                    return None
        ticket = self.core.pd_ready()
        if ticket is None:
            raise RuntimeError("no retryable prefill")
        committed = manager.transfer(self.core, ticket, pack, checkpoint=self._pd_checkpoint)
        self._publish()  # drain the released P slot only after ACK
        return committed

    def run_pd_decode(self, manager) -> Optional[bool]:
        """True means D committed the handoff. Check output packages for generation errors.

        ACK precedes publication. A failure after commit must not trigger replay.
        """
        from gllm.distributed.wire import Request, encode_raw
        from gllm.transfer.pd_connector import unpack_prompt_kv

        unpack = partial(unpack_prompt_kv, *self._pd_cache())

        def validate(prompt):
            if prompt.checkpoint != self._pd_checkpoint:
                raise ValueError("incompatible model checkpoint")
            self._check_pd_budget(prompt.prompt_len, prompt.output_len)

        def register(seq_id, prompt):
            limit = self.model_runner.model_max_length
            # Rust stages y1 as the first decode input. The runner record
            # describes the original prompt, just as in ordinary admission.
            request = Request(
                seq_id=seq_id, token_ids=prompt.history[:-1], finish_tokens=prompt.finish_tokens,
                output_len=prompt.output_len, requested_output_len=prompt.output_len,
                model_max_length=limit, ignore_eos=prompt.ignore_eos, temperature=0.0,
                top_p=1.0, top_k=1, repetition_penalty=1.0,
            )
            self._waiting[seq_id] = WireRequest(encode_raw(request))

        committed = manager.receive(self.core, unpack, validate=validate, register=register)
        if committed:
            self._publish()  # publish y1 once, before any decode step
            while not self.core.idle():
                self.core.tick(self)
                self._publish()
        return committed

    @staticmethod
    def _media_items(seq) -> list:
        """The prompt's media items, for the core to cache by content."""
        media = getattr(seq, "_media", None)
        return media.core_items() if media is not None else []

    @staticmethod
    def _media_layout(seq) -> dict:
        """Where the prompt's placeholders read their media rows, and its
        rotary segment table, for the core to describe each prefill row."""
        media = getattr(seq, "_media", None)
        if media is None:
            return {}
        table = getattr(seq, "mrope_table", None)
        return {
            "placeholders": media.core_placeholders(),
            "segments": [] if table is None else np.asarray(table, dtype=np.int64).ravel().tolist(),
            # Items an outside encoder fills: prefill waits for their rows.
            "remote_spans": getattr(seq, "_remote_spans", None) or [],
        }

    def _ready_for_memory_cmd(self) -> bool:
        ready = (
            self.core.idle() and not self._launched and self.core.num_live_requests() == 0
        )
        if ready:
            self._retire_dummies(0)
        return ready

    def _sleep_memory(self, allocator, tags) -> dict:
        # The first stage's core owns the prefix index for every stage.
        if (is_first_pp_rank() and KV_CACHE_TAG in tags
                and not allocator.is_sleeping(KV_CACHE_TAG)):
            # The arena contents are discarded: no prefix or media may hit them.
            dropped = self.core.drop_cached_contents()
            if dropped:
                logger.info("Sleep mode: dropped %d cached prefix/media slots", dropped)
        return Worker._sleep_memory(self, allocator, tags)

    def run_pp0(self):
        if self._idle():
            # Nothing to run: block on the front end instead of spinning. The
            # TP peers block in the fan-out receive meanwhile.
            self.comm.wait_for_input(IDLE_WAIT_MS)
        self.recv_ipc_package()
        self._dp_joined = False
        self.core.tick(self)
        if self._disagg_recv is not None:
            # Media items a recompute needs that the core no longer caches:
            # every rank's core wants the same; the coordinator refetches.
            wants = self.core.take_media_wants()
            if wants and self._disagg_coord is not None:
                self._disagg_coord.refetch(wants)
        if self._dp and not self._dp_joined:
            self._dp_idle_step()
        self._publish()

    def _idle(self) -> bool:
        """Whether this rank may block until the front end sends something.

        Only the rank that polls the front end decides. DP replicas run every
        forward together, so they block only once the last barrier found all
        of them idle; the front end then wakes every replica with each new
        request. The disaggregation coordinator polls encoders every
        iteration, so it never blocks.
        """
        if not (self._polls_frontend() and self._nothing_to_run()):
            return False
        return not self._dp or self._dp_world_idle

    def _nothing_to_run(self) -> bool:
        return (
            self._disagg_coord is None
            and self._pending_memory_cmd is None
            and not self._launched
            and self.core.idle()
            and self.core.num_live_requests() == 0
        )

    # ---- DP attention ---------------------------------------------------
    #
    # Each DP replica runs its own core on its own requests, but the MoE
    # layers run collectives over every replica. Every tick therefore joins
    # one barrier that gathers each replica's token count: the replica that
    # launches a step joins it from ``launch``; one that does not joins after
    # the tick and, if any other replica has work, runs a one-token filler
    # step whose sample is discarded. The barrier also decides whether the
    # whole world replays a CUDA graph and at which bucket.

    def _dp_join(self, num_tokens: int, is_decode: bool, idle: bool = False):
        self._dp_joined = True
        return self._dp_forward_barrier(num_tokens, is_decode, idle)

    def _retire_dummies(self, keep: int) -> None:
        """Filler steps share the runner's output buffers with real steps:
        settle the oldest so a launch never reuses a buffer in flight."""
        while self._dummies and len(self._dummies) + self._num_in_flight() > keep:
            copy_done, _ = self._dummies.popleft()
            if copy_done is not None:
                copy_done.synchronize()

    def _num_in_flight(self) -> int:
        return len(self._launched) if is_first_pp_rank() else len(self._in_flight)

    def _dp_idle_step(self) -> None:
        barrier = self._dp_join(0, True, idle=self._nothing_to_run())
        if barrier is None:
            # Nobody has work: no forward anywhere.
            return
        counts, padded = barrier
        mr = self.model_runner
        self._retire_dummies(mr.overlap_depth)
        input_data = self._build_dummy_input(1)
        # Slot 0 of ``last_token`` is never read: the filler samples into it.
        mr.future_map.set_rows([-1], mr.forward_stream)
        mr.prepare_input_cpu(input_data)
        if self._pipelined:
            self.comm.send_schedule_payload(wire.StagePayload(
                dp_counts=counts, dp_padded_size=padded, dp_dummy_size=1,
            ))
        mr.prepare_input_gpu()
        copy_done = self._run_dp(mr, counts, padded)[0]
        self._dummies.append((copy_done, input_data))

    @staticmethod
    def _run_dp(mr, counts, padded):
        if counts is None:
            return mr.run_batch_async()
        set_dp_forward_counts(counts)
        try:
            return mr.run_batch_async(dp_padded_size=padded)
        finally:
            set_dp_forward_counts(None)

    def _publish(self) -> None:
        # Slots released after the last launch: no plan may carry them soon.
        self._release(self.core.take_released(), between_plans=True)
        self._send_frees()
        # One package per collected step, one entry per request in it: the
        # frontend retires a finished request at its first entry and drops any
        # later one in the same package.
        packages = []
        for data, _ in self.core.take_output_packages():
            packages.append(data)
        for seq_id in self._released:
            self._waiting.pop(seq_id, None)
        self._released.clear()
        # Requests the core forgot before any plan admitted them.
        for seq_id in self.core.take_dropped():
            del self._waiting[seq_id]
            # Embeddings received for it, if any.
            self.model_runner.free_follower_state(seq_id)
        if self._polls_frontend():
            for data in packages:
                self.comm.send_output_bytes(data)
        if self.log and self._polls_frontend() and time.time() - self._log_time > 1:
            self._log_stats()

    def _log_stats(self) -> None:
        self._log_time = time.time()
        core = self.core
        if core.idle():
            return
        total = self._num_kv_pages
        used = total - core.num_free_pages()
        looked_up, hit = core.cache_stats
        line = "#live: %4d memory_util: %5.2f %% #preempted: %d" % (
            core.num_live_requests(), 100.0 * used / max(total, 1), core.num_preempted(),
        )
        if self.model_runner.enable_prefix_caching:
            line += " cache_hit_rate: %5.2f %%" % (100.0 * hit / max(looked_up, 1))
        if self.model_runner.mtp_enabled:
            launched, leaves, waited = core.spec_stats
            line += " spec_steps: %d spec_exits: %d exit_wait_ms: %.1f" % (
                launched, leaves, waited / 1000.0)
        logger.info(line)
        if self.model_runner.mtp_enabled:
            self._log_spec_accept()

    def _log_spec_accept(self) -> None:
        """Draft acceptance of the verify rows collected since the last log.

        Draft acceptance rate = accepted / (drafts * k); mean acceptance
        length = 1 + accepted / drafts (the 1 is the target's bonus token);
        per-position rate i = share of drafts accepting past position i.
        """
        drafts, accepted, per_pos = self.core.take_spec_accept()
        if drafts:
            k = self.model_runner.speculative_num_draft_tokens
            logger.info(
                "MTP metrics: Mean acceptance length: %.2f, Accepted: %d tokens, "
                "Drafted: %d tokens, Per-position acceptance rate: %s, "
                "Draft acceptance rate: %.1f%%",
                1.0 + accepted / drafts, accepted, drafts * k,
                ", ".join(f"{n / drafts:.3f}" for n in per_pos),
                100.0 * accepted / (drafts * k),
            )
        self.model_runner.log_mtp_tie_overflow()

    # ---- runner protocol (called by EngineCore.tick) ---------------------

    def _release(self, reqs, between_plans: bool = False) -> None:
        mr = self.model_runner
        for req in reqs:
            seq = self._by_req.pop(req)
            # Outputs of the same tick may still name it; dropped on publish.
            self._released.append(seq.seq_id)
            if between_plans and self._pipelined:
                # A plan's own releases reach the later stages with it.
                self._follower_frees.append(seq.seq_id)
            mr.free_follower_state(seq.seq_id, req)
            if self._disagg_coord is not None:
                self._disagg_coord.forget(seq.seq_id)
            # A speculative completion materializes no state for it.
            seq._core_req = None

    def _apply(self, plan) -> None:
        self._release(plan["released"])
        mr = self.model_runner
        for req, seq_id in plan["admitted"]:
            seq = self._waiting[seq_id]
            seq._core_req = req
            self._by_req[req] = seq
            mr.sampler.bind(req, seq)
            if mr.mtp_enabled:
                mr._mtp_seeds.admit(req)
        # In order before the forward: zero released media slots, apply the
        # state ops, then (in the multimodal prep) encode the named items
        # and read every prefill row's media from the slots the plan names.
        if plan.view("mm_zero").shape[0]:
            mr.mm_zero_slots(plan.view("mm_zero").tolist())
        if plan.view("mm_alloc").shape[0]:
            by_req = self._by_req
            mr._mm_encodes = [(by_req[req], idx, slots) for req, idx, slots in plan.mm_alloc()]
        if plan.view("state_ops").shape[0]:
            self._run_state_ops(plan["state_ops"])

    def _run_state_ops(self, ops) -> None:
        """In order, on the forward stream: after every earlier step, before
        this one's forward."""
        if not ops:
            return
        mr = self.model_runner
        seg = self._state_segment
        with torch.cuda.stream(mr.forward_stream):
            resets = []
            for src, dst in ops:
                if src < 0:
                    resets.append(dst)
                    continue
                # A restore may land on a block reset earlier in this step.
                if resets:
                    seg.reset_blocks(resets)
                    resets = []
                seg.copy_state("snapshot", src, "working", dst)
            if resets:
                seg.reset_blocks(resets)

    def launch(self, data) -> None:
        plan = self._staging.load(data)
        self._apply(plan)
        reqs = plan.view("req").tolist()
        if not reqs:
            raise RuntimeError(f"engine core launched empty step {plan.step}")
        num_decode = plan.num_decode
        width = plan.decode_width
        speculative = width > 1
        by_req = self._by_req
        seqs = [by_req[req] for req in reqs]
        # The staged input carries every row; the records stay as admitted.
        if speculative:
            entry = self._launch_speculative(plan, seqs, num_decode)
        else:
            entry = self._launch_plain(plan, seqs, num_decode, reqs)
        self._launched.append(entry)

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

    def _launch_plain(self, plan, seqs, num_decode, reqs) -> _Launched:
        mr = self.model_runner
        if mr.mtp_enabled:
            # Clears the speculation decision the core may have asked for.
            mr.mtp_begin_iter(None)
        input_data = InputData(
            use_buffer=False,
            memory_manager=mr.memory_manager,
            max_seq_length=mr.model_max_length,
        )
        counts = padded = None
        if self._dp:
            counts, padded = self._dp_join(
                int(plan.view("qlen").sum()), num_decode == len(seqs))
            self._retire_dummies(mr.overlap_depth)
        step = self._upload(plan)
        input_data.cal_input_staged(seqs, plan, step, num_decodes=num_decode)
        mr.future_map.set_rows_device(reqs, step.slots, mr.forward_stream)
        mr.prepare_input_cpu(input_data)
        if self._pipelined:
            self._send_plan(plan, counts, padded)
        mr.prepare_input_gpu()
        copy_done, batch_size, _, buf_idx, lp_k = self._run_dp(mr, counts, padded)
        return _Launched(
            plan.step, copy_done, batch_size, buf_idx, lp_k, seqs,
            plan.view("samples").tolist(), *self._row_logprobs(plan), input_data,
        )

    def _send_plan(self, plan, dp_counts=None, dp_padded_size=None) -> None:
        """Forward the step to the later pipeline stages."""
        frees, self._follower_frees = self._follower_frees, []
        payload = wire.StagePayload(
            plan=plan.words.tobytes(),
            registers=wire.encode_registers(
                [self._waiting[seq_id] for _, seq_id in plan["admitted"]]),
            frees=frees,
            dp_counts=dp_counts,
            dp_padded_size=dp_padded_size,
        )
        self.comm.send_schedule_payload(payload)

    def _send_frees(self) -> None:
        """Releases between plans still reach the later stages."""
        if not self._follower_frees:
            return
        frees, self._follower_frees = self._follower_frees, []
        self.comm.send_schedule_payload(wire.StagePayload(frees=frees))

    def _launch_speculative(self, plan, seqs, num_decode) -> _Launched:
        """A verify step for the decode prefix, with any prefill rows fused."""
        mr = self.model_runner
        decode, prefill = seqs[:num_decode], seqs[num_decode:]
        default_stream = torch.cuda.current_stream()
        forward_stream = mr.forward_stream
        with torch.cuda.stream(forward_stream):
            forward_stream.wait_stream(default_stream)
            mr._mtp_staged_step = (plan, self._upload(plan))
            if plan["chain"]:
                mr.mtp_async_remap(num_decode)
            if prefill:
                completion = mr.step_once_mtp_mixed(decode, prefill)
            else:
                mr.prepare_input_mtp(decode)
                completion = mr.step_once_mtp_async()
            # A plain step that follows reads each row's last committed token.
            mr.mtp_publish_last_tokens()
            mr._mtp_staged_step = None
        return _Launched(
            plan["step"], None, len(seqs), None, None, seqs, list(plan["samples"]),
            *self._row_logprobs(plan), completion=completion, decode=decode,
            seq_ids=tuple(plan.view("seq").tolist()),
        )

    def collect(self, step: int):
        entry = self._launched.popleft()
        if entry.step != step:
            raise RuntimeError(f"collect of step {step}, oldest launched is {entry.step}")
        if entry.completion is None:
            return self._collect_plain(entry)
        rows = self._collect_speculative(entry)
        prompt = self._prompt_logprobs(entry)
        # Speculative rows carry no generation logprobs.
        return (rows, [], prompt) if prompt else rows

    def _collect_plain(self, entry: _Launched):
        entry.copy_done.synchronize()
        mr = self.model_runner
        # The core reads the host buffer's int64 bytes itself.
        tokens = mr.next_tokens_bufs[entry.buf_idx][: entry.batch_size].numpy().tobytes()
        if not self._polls_frontend():
            return tokens
        shipped = None
        if self._pipelined:
            logprobs, shipped = self._collect_sidecar(entry)
        else:
            logprobs = self._logprob_rows(entry)
        prompt = self._prompt_logprobs(entry, shipped)
        if logprobs is None and not prompt:
            return tokens
        return tokens, logprobs or [], prompt

    @staticmethod
    def _row_logprobs(plan):
        return (plan.view("req").tolist(), plan.view("logprobs").tolist(),
                plan.view("prompt_logprobs").tolist())

    def _logprob_rows(self, entry: _Launched):
        """The step's logprob host buffers, which the core slices per row:
        ``(sampled, top ids, top logprobs, k, samples, counts)``."""
        if entry.lp_k is None:
            return None
        mr = self.model_runner
        n, k = entry.batch_size, entry.lp_k
        return (
            mr.lp_sampled_bufs[entry.buf_idx][:n].numpy().tobytes(),
            mr.lp_topid_bufs[entry.buf_idx][:n, :k].numpy().tobytes() if k else b"",
            mr.lp_topval_bufs[entry.buf_idx][:n, :k].numpy().tobytes() if k else b"",
            k, entry.samples, entry.logprobs,
        )

    def _prompt_logprobs(self, entry: _Launched, shipped=None) -> list:
        """``(row, logprobs)`` of each prompt the step completed, once per
        request: the core sends them with the row's token. A pipelined step
        takes them from the last stage's sidecar (``shipped``)."""
        out = []
        for i, (n, req) in enumerate(zip(entry.prompt_logprobs, entry.reqs)):
            if not (entry.samples[i] and n >= 0):
                continue
            if self._pipelined:
                data = shipped.get(req) if shipped else None
            else:
                data = self.model_runner.take_prompt_logprobs(req)
            if data is not None:
                out.append((i, data))
        return out

    def _collect_sidecar(self, entry: _Launched):
        """Logprobs of a pipelined step, which the last stage sends: per row
        as ``_logprob_rows``, and the prompt logprobs it completed."""
        if max(entry.logprobs, default=-1) < 0 and max(entry.prompt_logprobs, default=-1) < 0:
            return None, None
        sidecar = self.comm.recv_logprobs()
        logprobs, prompt_logprobs = sidecar.rows, sidecar.prompt
        rows = [None] * len(entry.seqs)
        for i, n in enumerate(entry.logprobs):
            if logprobs is None or not (entry.samples[i] and n >= 0):
                continue
            sampled, ids, vals = logprobs[i]
            rows[i] = (sampled, ids[:n], vals[:n])
        return rows, prompt_logprobs

    def _collect_speculative(self, entry: _Launched):
        mr = self.model_runner
        # A step collected while its successor runs no longer describes the
        # device state of the successor's requests.
        newer = any(e.completion is not None for e in self._launched)
        committed = mr.finalize_mtp_async(
            entry.completion, entry.decode, entry.seq_ids[:len(entry.decode)],
            materialize_state=not newer, materialize_seqs=entry.seqs,
        )
        output_ids = getattr(entry.completion, "output_seq_ids", ())
        if output_ids and entry.seq_ids != tuple(output_ids):
            raise RuntimeError(f"speculative step {entry.step} completed other requests")
        # ``(grid, width, extra)`` host bytes; the core reads the rows that sample.
        return committed

    def speculate(self, seq_ids, reqs, ctx) -> bool:
        return bool(self.model_runner.mtp_begin_iter(
            len(seq_ids), seq_ids=seq_ids, reqs=reqs, ctx=ctx))

    def can_chain(self, seq_ids, top_ks) -> bool:
        return bool(self.model_runner.mtp_async_can_chain(top_ks))

    # ---- later pipeline stages ------------------------------------------

    def _init_follower(self) -> None:
        Worker._init_role_state(self)
        mr = self.model_runner
        self._init_state(mr.memory_manager)
        mr.future_map = LastTokens(
            mr.max_running_seqs, mr.forward_stream.device, getattr(mr, "feedback_stream", None)
        )
        # Rows of the device page table are the first stage's core's.
        self._page_tables = mr.input_data.page_tables
        self._staging = PlanStaging(mr.forward_stream.device)
        # Launched steps, kept until the sampled tokens are copied out.
        self._in_flight: deque = deque()
        self._lag = mr.overlap_depth

    def _recv_plan(self):
        """Apply one payload; return the step it carries as ``(seqs, plan,
        payload)`` (``seqs`` is the input of a DP filler step), if any."""
        payload = self.comm.recv_schedule_payload()
        if payload is None:
            return None
        if payload.control_cmd != 0:
            # Sleep and wake come once stage 0 is idle; settle this stage too.
            self._retire(0)
            data = payload.control_data
            # Sleep-mode tags arrive as a list.
            self._apply_control_cmd(
                payload.control_cmd, tuple(data) if isinstance(data, list) else data)
        for seq_id in payload.frees:
            self._drop(seq_id)
        if payload.dp_dummy_size > 0:
            # An idle DP replica's filler step.
            return self._build_dummy_input(payload.dp_dummy_size), None, payload
        if payload.plan is None:
            return None
        plan = self._staging.load(payload.plan)
        return self._follow(plan, payload), plan, payload

    def _drop(self, seq_id: int) -> None:
        _, req = self.followers.evict(seq_id)
        self.model_runner.free_follower_state(seq_id, req)

    def _follow(self, plan, payload) -> list:
        """The plan's deltas, applied to this stage's records as ``_apply``
        and ``launch`` apply them on the first stage."""
        mr = self.model_runner
        released, admitted, seqs = self.followers.follow(
            plan.view("released").tobytes(),
            payload.registers,
            plan.view("admitted").tobytes(),
            plan.view("req").tobytes(),
        )
        for seq_id, req in released:
            mr.free_follower_state(seq_id, req)
        for req, seq in admitted:
            spec = seq.structured
            if spec is not None and seq.structured_output is None:
                seq.structured_output = wire.structured_output(spec)
            mr.sampler.bind(req, seq)
        return seqs

    def _stage_follower(self, seqs, plan, payload) -> InputData:
        mr = self.model_runner
        if plan.view("state_ops").shape[0]:
            self._run_state_ops(plan["state_ops"])
        input_data = InputData(
            use_buffer=False,
            memory_manager=mr.memory_manager,
            max_seq_length=mr.model_max_length,
        )
        reqs = plan.view("req").tolist()
        step = self._upload(plan)
        input_data.cal_input_staged(seqs, plan, step, num_decodes=plan.num_decode)
        mr.future_map.set_rows_device(reqs, step.slots, mr.forward_stream)
        # A step with media rows carries its rotary positions; a later
        # stage does not run the multimodal prep.
        if step.mrope is not None:
            input_data.set_mrope_position(step.mrope)
        return input_data

    def run_other(self):
        if not self._in_flight:
            # Idle: block until the first stage sends the next payload.
            self.comm.wait_for_schedule_payload(IDLE_WAIT_MS)
        step = self._recv_plan()
        if step is None:
            # Nothing to launch: let the copies of earlier steps finish.
            self._retire(0)
            return
        seqs, plan, payload = step
        mr = self.model_runner
        if plan is None:
            input_data = seqs
            mr.future_map.set_rows([-1], mr.forward_stream)
        else:
            input_data = self._stage_follower(seqs, plan, payload)
        mr.prepare_input_cpu(input_data)
        mr.prepare_input_gpu()
        copy_done, batch_size, _, buf_idx, lp_k = self._run_dp(
            mr, payload.dp_counts if self._dp else None, payload.dp_padded_size)
        tops = input_data.row_logprobs_cpu
        prompt_tops = input_data.row_prompt_logprobs_cpu
        if is_output_rank() and ((tops >= 0).any() or (prompt_tops >= 0).any()):
            # The first stage waits for this per step that asked for them.
            copy_done.synchronize()
            logprobs = None
            if lp_k is not None:
                sampled = mr.lp_sampled_bufs[buf_idx][:batch_size].tolist()
                ids = mr.lp_topid_bufs[buf_idx][:batch_size, :lp_k].tolist() if lp_k else None
                vals = mr.lp_topval_bufs[buf_idx][:batch_size, :lp_k].tolist() if lp_k else None
                logprobs = [
                    (sampled[i], ids[i] if ids else [], vals[i] if vals else [])
                    for i in range(batch_size)
                ]
            # A prompt's logprobs go back with a row that samples, which the
            # first stage hands to the core.
            samples = input_data.row_samples_cpu
            reqs = input_data.row_req_cpu
            prompt = {}
            for i in np.flatnonzero((prompt_tops >= 0) & (samples != 0)).tolist():
                data = mr.take_prompt_logprobs(int(reqs[i]))
                if data is not None:
                    prompt[int(reqs[i])] = data
            self.comm.send_logprobs(wire.StageLogprobs(logprobs, prompt))
        self._in_flight.append((copy_done, input_data))
        self._retire(self._lag)

    def _retire(self, keep: int) -> None:
        """The last stage reuses an output buffer only after its copy."""
        while len(self._in_flight) > keep:
            copy_done, _ = self._in_flight.popleft()
            if is_last_pp_rank():
                copy_done.synchronize()

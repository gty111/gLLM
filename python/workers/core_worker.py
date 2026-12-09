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
device for its successor; when it is collected, each row's last committed
token is written back to ``LastTokens`` for a plain step that may follow.

Runner records are the frontend's ``GenerationSequence`` objects. They keep
what the model needs per request (sampling parameters, structured-output and
repetition-penalty state, prompt logprobs); their progress fields are
overwritten from each plan and never decide anything. The speculative
runner reads their ``token_ids``, which follow one discipline: launching a sampling row appends placeholders (the verify window for a
speculative row, else one), and collecting it replaces the oldest ones with
the committed tokens.

Every PP-0 TP rank runs its own core on the same inputs, so the ranks of a
stage stay in lockstep; only the frontend poller sends output.

With pipeline parallelism the first stage forwards each plan to the same TP
rank of every later stage, as a :class:`SchedulePayload` that also carries
the plan's request column, state commands and snapshot blocks. Every stage
keeps a ``LastTokens`` array: the last stage samples into it, and earlier
stages receive each step's tokens and scatter them by request.
"""

import time
from collections import deque
from dataclasses import dataclass, field
from math import lcm
from typing import Dict, List, Optional

import torch
from logger import logger

from gllm._engine_core import EngineCore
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
from gllm.runtime.core_plan import PlanStaging
from gllm.runtime.input_data import InputData
from gllm.runtime.sleep_mode import KV_CACHE_TAG
from gllm.runtime.sequence import GenerationSequence
from gllm.scheduling.distributed import (
    SchedulePayload,
    build_register,
    structured_output_history,
)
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
    # Keeps the staged CPU input alive until the forward stream consumed it.
    input_data: object = None
    # A speculative step: its device completion and decode rows.
    completion: object = None
    decode: list = field(default_factory=list)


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


class _CorePages:
    """Encoder-embedding pages claimed from the core's arena, which owns
    every page the KV cache could otherwise use."""

    def __init__(self, core, group: int):
        self._core = core
        self._group = group

    def allocate(self, name, count):
        return self._core.allocate_pages(self._group, int(count))

    def free(self, name, pages):
        self._core.free_pages(self._group, [int(p) for p in pages])


class CoreWorker(Worker):
    """Worker whose scheduling decisions come from the Rust engine core.

    The first pipeline stage runs the core; a later stage follows its plans.
    """

    def init(self):
        Worker.init(self)
        if not is_first_pp_rank():
            return
        logger.info(
            "Rust engine core: %d pages of %d tokens, prefix cache %s",
            self._num_kv_pages, self.model_runner.memory_manager.page_size,
            "on" if self.model_runner.enable_prefix_caching else "off",
        )

    # ---- construction ---------------------------------------------------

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
        self._in_chunk_snapshots = bool(alignment)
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
        self._snapshot_by_page: Optional[dict] = None
        if hybrid and self.model_runner.enable_prefix_caching:
            self._snapshot_by_page = {}
            mm.segment.reserve_ssm_snapshot = self._reserve_snapshot
            mm.segment.publish_ssm_snapshot = lambda page, slot: None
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
        tables = getattr(getattr(mr, "input_data", None), "page_tables", None)
        # Pipelines and DP attention never speculate.
        spec_k = (mr.speculative_num_draft_tokens
                  if mr.mtp_enabled and pp == 1 and not self._dp else 0)
        self.core = EngineCore(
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
            table_rows=tables.capacity if tables is not None else 0,
            **hybrid,
        )
        if tables is not None:
            tables.bind_core()
        self._page_tables = tables
        # The runner reads a request's record (progress, token history) only
        # through the paths below. Without them a plain step's input is staged
        # by the core, so most records are left alone between steps.
        self._records_on_demand = (
            tables is not None and spec_k == 0 and not mr.mtp_enabled and pp == 1
            and not self._dp and not hybrid and not mr.use_mm
            and self.disagg_config is None
        )
        self._seal_arena(mm)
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
        self._waiting: Dict[int, GenerationSequence] = {}
        self._by_req: Dict[int, GenerationSequence] = {}
        # Retired before the core named a slot for them.
        self._unplaced: List[int] = []
        # Released since the last publish.
        self._released: List[int] = []
        self._launched: deque = deque()
        # Pinned and device copies of the plans in flight.
        self._staging = PlanStaging(mr.forward_stream.device)
        self._log_time = 0.0

    @staticmethod
    def _seal_arena(mm) -> None:
        """From here on the core owns every arena page and state block.

        A runner-side allocation would hand out memory the core also owns, so
        it fails loudly instead (for example a verify window the core did not
        reserve).
        """
        def owned_by_core(*args, **kwargs):
            raise RuntimeError("the engine core owns the cache arena; the runner may not allocate")

        mm.segment.allocate = owned_by_core
        for seg in (mm.ssm_segment, mm.dsv4_state_segment):
            if seg is None:
                continue
            for name in ("allocate_block", "allocate_block_table", "allocate_snapshot"):
                if hasattr(seg, name):
                    setattr(seg, name, owned_by_core)

    # ---- encoder disaggregation -----------------------------------------

    def _maybe_init_disagg(self):
        Worker._maybe_init_disagg(self)
        if self._disagg_recv is None:
            return
        from gllm.disagg.paging import MM_EMBED

        mr = self.model_runner
        arena = mr.memory_manager.cache_arena
        span = arena.cache(MM_EMBED).slot_bytes // arena.physical_page_bytes
        mr.disagg_page_owner = _CorePages(self.core, self.core.register_pages(span))

    def _apply_disagg_events(self, events) -> None:
        Worker._apply_disagg_events(self, events)
        if not events:
            return
        # A request whose embeddings are still arriving prefills only up to
        # its first missing one.
        mr = self.model_runner
        seq_ids = [seq.seq_id for seq, _ in events.admits]
        seq_ids += [seq_id for seq_id, *_ in events.emb_ready]
        for seq_id in dict.fromkeys(seq_ids):
            seq = self._waiting.get(seq_id)
            if seq is not None:
                self.core.set_prefill_limit(seq_id, mr.disagg_prefill_limit(seq))

    # ---- frontend -------------------------------------------------------

    def admit(self, seqs) -> None:
        mr = self.model_runner
        for seq in seqs:
            self._waiting[seq.seq_id] = seq
            # Whether launch and collect keep the record's progress and token
            # history in step: the repetition penalty, grammars and prompt
            # logprobs read them.
            seq._tracked = not self._records_on_demand or bool(
                seq.structured_output is not None
                or seq.repetition_penalty != 1.0
                or seq.prompt_logprobs_enabled
            )
            # ``token_ids[:_committed]`` are real; placeholder runs follow,
            # one per uncollected sampling row, widths in launch order.
            seq._committed = len(seq.token_ids)
            seq._placeholders = deque()
            # Content-derived ids for the prefix cache, so prompts that differ
            # only in their images never share pages.
            mr._mm_precompute_hash(seq)
            hash_prompt = getattr(seq, "hash_token_ids", None)
            greedy = seq.temperature == 0
            sampling = (
                float(seq.temperature) if seq.temperature > 1e-5 else 1.0,
                float(seq.top_p),
                1 if greedy else (seq.top_k if seq.top_k != -1 else mr.memory_manager.vocab_size),
            )
            # The core converts the id sequences itself (any integer type);
            # a Python-level copy here cost ~40 us per 1k prompt tokens.
            self.core.add_request(
                seq.seq_id,
                seq.token_ids,
                seq.finish_tokens,
                int(seq.output_len),
                bool(seq.ignore_eos),
                hash_prompt=hash_prompt,
                prompt_logprobs=bool(seq.prompt_logprobs_enabled),
                sampling=sampling,
            )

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
            # The arena contents are discarded: no prefix may hit them.
            dropped = self.core.drop_cached_contents()
            if dropped:
                logger.info("Sleep mode: dropped %d cached prefix pages", dropped)
        return Worker._sleep_memory(self, allocator, tags)

    def check_abort_seqs(self):
        """Aborts are applied by the core inside ``tick``."""

    def run_pp0(self):
        if self._idle():
            # Nothing to run: block on the front end instead of spinning. The
            # TP peers block in the fan-out receive meanwhile.
            self.comm.wait_for_input(IDLE_WAIT_MS)
        self.recv_ipc_package()
        self._dp_joined = False
        self.core.tick(self)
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
            self.comm.send_schedule_payload(SchedulePayload(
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
        for data, free_ids in self.core.take_output_packages():
            packages.append(data)
            self._forget(free_ids)
        for seq_id in self._released:
            self._waiting.pop(seq_id, None)
        self._released.clear()
        # A request retired before it was ever scheduled has no slot to
        # release; drop its record once the core no longer knows it.
        if self._unplaced:
            kept = []
            for seq_id in self._unplaced:
                seq = self._waiting.get(seq_id)
                if seq is None or getattr(seq, "_core_req", None) is not None:
                    continue
                if self.core.request_state(seq_id) is None:
                    del self._waiting[seq_id]
                    # Embeddings received for it, if any.
                    self.model_runner.free_follower_state(seq_id)
                else:
                    kept.append(seq_id)
            self._unplaced = kept
        if self._polls_frontend():
            for data in packages:
                self.comm.send_output_bytes(data)
        if self.log and self._polls_frontend() and time.time() - self._log_time > 1:
            self._log_stats()

    def _forget(self, free_ids) -> None:
        """Requests the core retired before it placed them are dropped once
        the core no longer knows them."""
        for seq_id in free_ids:
            seq = self._waiting.get(seq_id)
            if seq is not None and getattr(seq, "_core_req", None) is None:
                self._unplaced.append(seq_id)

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
        logger.info(line)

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
            mr.free_follower_state(seq.seq_id)
            mr.memory_manager.free_rep_slot(seq)
            seq._core_req = None
            # Skipped when a speculative completion materializes its state.
            seq._overlap_freed = True
            seq.recurrent_state_slot = None
            seq.ssm_block_table = None

    def _apply(self, plan) -> None:
        self._release(plan["released"])
        for req, seq_id in plan["admitted"]:
            seq = self._waiting[seq_id]
            seq._core_req = req
            seq.page_table = []
            self._by_req[req] = seq
        for req in plan["page_reset"]:
            # A new list: device page-table rows are keyed on its identity.
            seq = self._by_req[req]
            seq.page_table = []
            # Later stages rebuild their page tables from scratch.
            seq._cache_epoch += 1
        at = 0
        pages = plan["pages"]
        for req, offset, count in zip(plan["page_req"], plan["page_offset"], plan["page_count"]):
            table = self._by_req[req].page_table
            if len(table) != offset:
                raise RuntimeError(f"page delta for req {req} at {offset}, table has {len(table)}")
            table.extend(pages[at:at + count])
            at += count
        reqs, blocks = plan["state_req"], plan["state_blocks"]
        if reqs:
            width = len(blocks) // len(reqs)
            for i, req in enumerate(reqs):
                seq = self._by_req[req]
                run = blocks[i * width:(i + 1) * width]
                seq.recurrent_state_slot = run[0]
                if width > 1:
                    seq.ssm_block_table = list(run)
                    seq.ssm_num_accepted = 1
        writes = plan.table_writes
        if writes is not None and not plan.staged:
            # A staged step uploads its writes with the rest of its input.
            self._page_tables.stage_core_writes(writes)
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

    def _reserve_snapshot(self, page: int, n_tokens: int):
        return self._snapshot_by_page.pop(page, None)

    def _expect_snapshots(self, seqs, snapshots) -> None:
        """The blocks the step's input staging will reserve, by page."""
        if self._snapshot_by_page is None:
            return
        mm = self.model_runner.memory_manager
        page_size = mm.page_size
        self._snapshot_by_page = {}
        for seq, block in zip(seqs, snapshots or ()):
            if self._in_chunk_snapshots:
                seq._ssm_snapshot_end = None
            if block >= 0:
                end = seq.seq_len
                if self._in_chunk_snapshots:
                    # The plan chose either the row end or its last grid point.
                    stride = mm.ssm_snapshot_stride * page_size
                    end = end // stride * stride
                    seq._ssm_snapshot_end = end
                self._snapshot_by_page[seq.page_table[end // page_size - 1]] = block

    def _check_snapshots_taken(self, step) -> None:
        if self._snapshot_by_page:
            raise RuntimeError(
                f"step {step} took no snapshot at pages {sorted(self._snapshot_by_page)}"
            )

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
        if self._records_on_demand and not any(seq._tracked for seq in seqs):
            # The staged input carries every row; the records stay as admitted.
            entry = self._launch_plain(plan, seqs, num_decode, reqs)
            self._launched.append(entry)
            return
        tokens = plan.view("tokens")
        page_size = self.model_runner.memory_manager.page_size
        at = 0
        rows = plan["row"] or [None] * len(reqs)
        for i, (seq, req, row, ctx, qlen, device_input, samples) in enumerate(zip(
            seqs, reqs, rows, plan.view("ctx").tolist(), plan.view("qlen").tolist(),
            plan.view("device_input").tolist(), plan.view("samples").tolist(),
        )):
            if not seq._tracked:
                # The staged input carries the row; the record stays as admitted.
                if not device_input:
                    at += qlen
                continue
            seq._table_row = row
            seq.computed_token_num = ctx
            if speculative and i < num_decode:
                # The runner reads the verify context from the placeholders:
                # everything before the one uncached token.
                if qlen != width or len(seq.token_ids) - 1 != ctx:
                    raise RuntimeError(
                        f"verify row of req {req} at {ctx}, width {qlen}: "
                        f"record holds {len(seq.token_ids)} tokens"
                    )
                if len(seq.page_table) * page_size < ctx + width:
                    raise RuntimeError(f"verify window of req {req} has no pages")
                seq.to_compute_token_num = 1
                seq.to_compute_tokens = None
            elif device_input:
                if qlen != 1:
                    raise RuntimeError(f"device row of req {req} with {qlen} tokens")
                seq.to_compute_token_num = 1
                seq.to_compute_tokens = [-(req + 1)]
            else:
                seq.to_compute_token_num = qlen
                seq.to_compute_tokens = tokens[at:at + qlen].tolist()
                at += qlen
            # ``computed_prompt`` before the step must say decode for exactly
            # the decode prefix.
            if i >= num_decode:
                end = ctx + qlen
                seq.prompt_len = end if samples else max(seq.prompt_len, end + 1)
        # Only prefill rows take snapshots: their ``seq_len`` is ctx + qlen.
        self._expect_snapshots(seqs, plan["snapshot"])
        if speculative:
            entry = self._launch_speculative(plan, seqs, num_decode)
        else:
            entry = self._launch_plain(plan, seqs, num_decode, reqs)
        self._check_snapshots_taken(plan.step)
        for i, seq in enumerate(seqs):
            if entry.samples[i] and seq._tracked:
                n = width if speculative and i < num_decode else 1
                seq.token_ids.extend([-1] * n)
                seq._placeholders.append(n)
        self._launched.append(entry)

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
        if plan.staged:
            # The step's whole device input in one copy.
            step = self._staging.upload(plan, mr.forward_stream)
            if step.writes is not None:
                with torch.cuda.stream(mr.forward_stream):
                    self._page_tables.apply_device_writes(step.writes)
            input_data.cal_input_staged(seqs, plan, step, num_decodes=num_decode)
            mr.future_map.set_rows_device(reqs, step.slots, mr.forward_stream)
        elif self._records_on_demand:
            raise RuntimeError(f"step {plan.step} has no staged input")
        else:
            input_data.cal_input(seqs, num_decodes=num_decode)
            mr.future_map.set_rows(reqs, mr.forward_stream)
        mr.prepare_input_cpu(input_data)
        if self._pipelined:
            self._send_plan(plan, seqs, counts, padded)
        mr.prepare_input_gpu()
        copy_done, batch_size, _, buf_idx, lp_k = self._run_dp(mr, counts, padded)
        return _Launched(
            plan.step, copy_done, batch_size, buf_idx, lp_k, seqs,
            plan.view("samples").tolist(), input_data,
        )

    def _send_plan(self, plan, seqs, dp_counts=None, dp_padded_size=None) -> None:
        """Forward the step to the later pipeline stages."""
        mr = self.model_runner
        histories = {}
        for seq in seqs:
            history = structured_output_history(seq)
            if history is not None:
                histories[seq.seq_id] = history
        frees, self._follower_frees = self._follower_frees, []
        payload = SchedulePayload(
            plan=plan.words.tobytes(),
            registers=[build_register(self._waiting[seq_id], mr.use_mm)
                       for _, seq_id in plan["admitted"]],
            histories=histories or None,
            frees=frees,
            dp_counts=dp_counts,
            dp_padded_size=dp_padded_size,
        )
        # Later stages do not run the multimodal CPU prep.
        ctx = mr.pending_mm_ctx
        if ctx is not None and mr.uses_mrope:
            payload.mrope_positions = ctx["mrope_positions"]
        self.comm.send_schedule_payload(payload)

    def _send_frees(self) -> None:
        """Releases between plans still reach the later stages."""
        if not self._follower_frees:
            return
        frees, self._follower_frees = self._follower_frees, []
        self.comm.send_schedule_payload(SchedulePayload(frees=frees))

    def _launch_speculative(self, plan, seqs, num_decode) -> _Launched:
        """A verify step for the decode prefix, with any prefill rows fused."""
        mr = self.model_runner
        decode, prefill = seqs[:num_decode], seqs[num_decode:]
        default_stream = torch.cuda.current_stream()
        forward_stream = mr.forward_stream
        with torch.cuda.stream(forward_stream):
            forward_stream.wait_stream(default_stream)
            if plan.staged:
                # A verify step with prefill rows: its input and page-table
                # writes come in the step's one copy (``_apply`` left the
                # writes to it).
                step = self._staging.upload(plan, forward_stream)
                if step.writes is not None:
                    self._page_tables.apply_device_writes(step.writes)
                mr._mtp_staged_step = (plan, step)
            if plan["chain"]:
                mr.mtp_async_remap(decode)
            if prefill:
                completion = mr.step_once_mtp_mixed(decode, prefill, async_publish=True)
            else:
                mr.prepare_input_mtp(decode)
                completion = mr.step_once_mtp_async()
            mr._mtp_staged_step = None
        return _Launched(
            plan["step"], None, len(seqs), None, None, seqs, list(plan["samples"]),
            completion=completion, decode=decode,
        )

    def collect(self, step: int):
        entry = self._launched.popleft()
        if entry.step != step:
            raise RuntimeError(f"collect of step {step}, oldest launched is {entry.step}")
        if entry.completion is None:
            return self._collect_plain(entry)
        rows = self._collect_speculative(entry)
        prompt = self._prompt_logprobs(entry)
        # The runner's token history (repetition penalty, grammar rebuild
        # after preemption, the verify context) follows every sample; the
        # core decides which ones reach the client.
        for seq, row, samples in zip(entry.seqs, rows, entry.samples):
            if not samples:
                continue
            if not row:
                raise RuntimeError(f"step {step} committed nothing for request {seq.seq_id}")
            n = seq._placeholders.popleft()
            at = seq._committed
            if seq.token_ids[at:at + n] != [-1] * n:
                raise RuntimeError(f"request {seq.seq_id}: placeholders moved before collect")
            seq.token_ids[at:at + n] = row
            seq._committed = at + len(row)
        # Speculative rows carry no generation logprobs.
        return (rows, [], prompt) if prompt else rows

    def _collect_plain(self, entry: _Launched):
        entry.copy_done.synchronize()
        mr = self.model_runner
        tokens = mr.next_tokens_bufs[entry.buf_idx][: entry.batch_size].tolist()
        # One token per sampling row; see ``collect``.
        for seq, token, samples in zip(entry.seqs, tokens, entry.samples):
            if not (samples and seq._tracked):
                continue
            seq._placeholders.popleft()
            at = seq._committed
            if seq.token_ids[at] != -1:
                raise RuntimeError(f"request {seq.seq_id}: placeholders moved before collect")
            seq.token_ids[at] = token
            seq._committed = at + 1
        if not self._polls_frontend():
            return tokens
        if self._pipelined:
            logprobs = self._collect_sidecar(entry)
        else:
            logprobs = self._logprob_rows(entry)
        prompt = self._prompt_logprobs(entry)
        if logprobs is None and not prompt:
            return tokens
        return tokens, logprobs or [], prompt

    def _logprob_rows(self, entry: _Launched):
        """Per row, the sampled token's logprobs for a request that asked."""
        if entry.lp_k is None:
            return None
        mr = self.model_runner
        sampled = mr.lp_sampled_bufs[entry.buf_idx][: entry.batch_size].tolist()
        k = entry.lp_k
        if k > 0:
            ids = mr.lp_topid_bufs[entry.buf_idx][: entry.batch_size, :k].tolist()
            vals = mr.lp_topval_bufs[entry.buf_idx][: entry.batch_size, :k].tolist()
        rows = [None] * len(entry.seqs)
        for i, seq in enumerate(entry.seqs):
            if not (entry.samples[i] and seq.logprobs_enabled):
                continue
            n = seq.num_top_logprobs
            rows[i] = (sampled[i], ids[i][:n], vals[i][:n]) if k > 0 else (sampled[i], [], [])
        return rows

    @staticmethod
    def _prompt_logprobs(entry: _Launched) -> list:
        """``(row, logprobs)`` of each prompt the step completed, once per
        request: the core sends them with the row's token."""
        out = []
        for i, seq in enumerate(entry.seqs):
            if (entry.samples[i] and seq.prompt_logprobs_enabled
                    and not seq._prompt_logprobs_sent and seq.prompt_logprobs_data is not None):
                out.append((i, seq.prompt_logprobs_data))
                seq._prompt_logprobs_sent = True
        return out

    def _collect_sidecar(self, entry: _Launched):
        """Logprobs of a pipelined step, which the last stage sends: per row
        as ``_logprob_rows``, after the prompt logprobs reach the records."""
        if not any(seq.logprobs_enabled or seq.prompt_logprobs_enabled for seq in entry.seqs):
            return None
        sidecar = self.comm.recv_tokens(block=True)
        if not (isinstance(sidecar, tuple) and len(sidecar) == 3
                and sidecar[0] == "overlap_logprobs"):
            raise RuntimeError(f"invalid PP logprobs sidecar: {sidecar!r}")
        _, logprobs, prompt_logprobs = sidecar
        rows = [None] * len(entry.seqs)
        for i, seq in enumerate(entry.seqs):
            if prompt_logprobs and seq.seq_id in prompt_logprobs:
                seq.prompt_logprobs_data = prompt_logprobs[seq.seq_id]
            if logprobs is None or not (entry.samples[i] and seq.logprobs_enabled):
                continue
            n = seq.num_top_logprobs
            sampled, ids, vals = logprobs[i]
            rows[i] = (sampled, ids[:n], vals[:n])
        return rows

    def _collect_speculative(self, entry: _Launched):
        mr = self.model_runner
        # A step collected while its successor runs no longer describes the
        # device state of the successor's requests.
        newer = {s.seq_id for e in self._launched if e.completion is not None for s in e.seqs}
        committed = mr.finalize_mtp_async(
            entry.completion, entry.decode,
            materialize_state=not newer, materialize_seqs=entry.seqs,
        )
        output_ids = getattr(entry.completion, "output_seq_ids", ())
        if output_ids and tuple(s.seq_id for s in entry.seqs) != tuple(output_ids):
            raise RuntimeError(f"speculative step {entry.step} completed other requests")
        rows = [[int(t) for t in committed[i]] if s else [] for i, s in enumerate(entry.samples)]
        # A plain step reads its device input from ``LastTokens``.
        reqs, last = [], []
        for seq, row in zip(entry.seqs, rows):
            if row and seq._core_req is not None and seq.seq_id not in newer:
                reqs.append(seq._core_req)
                last.append(row[-1])
        if reqs:
            mr.future_map.write(reqs, last, mr.forward_stream)
        return rows

    def speculate(self, seq_ids) -> bool:
        mr = self.model_runner
        seqs = [self._waiting[i] for i in seq_ids]
        return bool(
            mr.mtp_sampling_compatible(seqs) and mr.mtp_begin_iter(len(seqs), seqs=seqs)
        )

    def can_chain(self, seq_ids) -> bool:
        return bool(self.model_runner.mtp_async_can_chain([self._waiting[i] for i in seq_ids]))

    # ---- later pipeline stages ------------------------------------------

    def _init_follower(self) -> None:
        Worker._init_role_state(self)
        mr = self.model_runner
        self._init_state(mr.memory_manager)
        mr.future_map = LastTokens(
            mr.max_running_seqs, mr.forward_stream.device, getattr(mr, "feedback_stream", None)
        )
        # Rows of the device page table are the first stage's core's.
        tables = getattr(getattr(mr, "input_data", None), "page_tables", None)
        if tables is not None:
            tables.bind_core()
        self._page_tables = tables
        self._by_req: Dict[int, object] = {}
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
            self._apply_control_cmd(payload.control_cmd, payload.control_data)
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
        mr = self.model_runner
        seq = self.follower_store.evict(seq_id)
        if seq is not None:
            if self._by_req.get(seq._req) is seq:
                del self._by_req[seq._req]
            mr.memory_manager.free_rep_slot(seq)
        mr.free_follower_state(seq_id)

    def _follow(self, plan, payload) -> list:
        """The plan's deltas, applied to this stage's records as ``_apply``
        and ``launch`` apply them on the first stage."""
        by_req = self._by_req
        for req in plan.view("released").tolist():
            self._drop(by_req[req].seq_id)
        for reg in payload.registers:
            self.follower_store.register(reg)
        for req, seq_id in plan["admitted"]:
            seq = self.follower_store.get(seq_id)
            seq._req = req
            by_req[req] = seq
        for req in plan.view("page_reset").tolist():
            by_req[req].page_table = []
        at = 0
        pages = plan.view("pages").tolist()
        for req, offset, count in zip(plan.view("page_req").tolist(),
                                      plan.view("page_offset").tolist(),
                                      plan.view("page_count").tolist()):
            table = by_req[req].page_table
            if len(table) != offset:
                raise RuntimeError(f"page delta for req {req} at {offset}, table has {len(table)}")
            table.extend(pages[at:at + count])
            at += count
        reqs, blocks = plan["state_req"], plan["state_blocks"]
        if reqs:
            width = len(blocks) // len(reqs)
            for i, req in enumerate(reqs):
                seq = by_req[req]
                run = blocks[i * width:(i + 1) * width]
                seq.recurrent_state_slot = run[0]
                if width > 1:
                    seq.ssm_block_table = list(run)
                    seq.ssm_num_accepted = 1
        reqs = plan.view("req").tolist()
        seqs = [by_req[req] for req in reqs]
        histories = payload.histories or {}
        tokens = plan.view("tokens")
        num_decode = plan.num_decode
        rows = plan["row"] or [None] * len(reqs)
        at = 0
        for i, (seq, req, row, ctx, qlen, device_input, samples) in enumerate(zip(
            seqs, reqs, rows, plan.view("ctx").tolist(), plan.view("qlen").tolist(),
            plan.view("device_input").tolist(), plan.view("samples").tolist(),
        )):
            seq._table_row = row
            if device_input:
                inputs = [-(req + 1)]
            else:
                inputs = tokens[at:at + qlen].tolist()
                at += qlen
            seq.advance(ctx, qlen, inputs)
            if i >= num_decode:
                end = ctx + qlen
                seq.prompt_len = end if samples else max(seq.prompt_len, end + 1)
            seq.structured_output_history = histories.get(seq.seq_id)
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
        self._expect_snapshots(seqs, plan["snapshot"])
        reqs = plan.view("req").tolist()
        if plan.staged:
            step = self._staging.upload(plan, mr.forward_stream)
            if step.writes is not None:
                with torch.cuda.stream(mr.forward_stream):
                    self._page_tables.apply_device_writes(step.writes)
            input_data.cal_input_staged(seqs, plan, step, num_decodes=plan.num_decode)
            mr.future_map.set_rows_device(reqs, step.slots, mr.forward_stream)
        else:
            writes = plan.table_writes
            if writes is not None:
                self._page_tables.stage_core_writes(writes)
            input_data.cal_input(seqs, num_decodes=plan.num_decode)
            mr.future_map.set_rows(reqs, mr.forward_stream)
        self._check_snapshots_taken(plan.step)
        if payload.mrope_positions is not None:
            input_data.set_mrope_position(payload.mrope_positions)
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
        if is_output_rank() and any(
            seq.logprobs_enabled or seq.prompt_logprobs_enabled for seq in input_data.seqs
        ):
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
            self.comm.send_tokens(("overlap_logprobs", logprobs, mr.last_prompt_logprobs))
        self._in_flight.append((copy_done, input_data))
        self._retire(self._lag)

    def _retire(self, keep: int) -> None:
        """The last stage reuses an output buffer only after its copy."""
        while len(self._in_flight) > keep:
            copy_done, _ = self._in_flight.popleft()
            if is_last_pp_rank():
                copy_done.synchronize()

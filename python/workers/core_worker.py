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
from dataclasses import dataclass, field
from math import lcm
from typing import Optional

import torch
from logger import logger

from gllm._worker import EngineCore, FirstStage, LaterStage, init_logging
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


class CoreWorker(Worker):
    """The worker loop's runner. The first pipeline stage runs the engine
    core; a later stage follows its plans."""

    def init(self):
        init_logging("debug" if logger.isEnabledFor(logging.DEBUG) else "info")
        Worker.init(self)
        self.loop = self._build_loop()
        if not is_first_pp_rank():
            return
        logger.info(
            "Rust engine core: %d pages of %d tokens, prefix cache %s",
            self._num_kv_pages, self.model_runner.memory_manager.page_size,
            "on" if self.model_runner.enable_prefix_caching else "off",
        )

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
            cross_node=self.config.nnodes > 1, dp=self._dp,
            disagg=self._disagg_recv is not None, control_plane=self._control_plane,
        )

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
        # Sampled tokens by request slot; replaces the runner's future map.
        mr.future_map = LastTokens(
            mr.max_running_seqs, mr.forward_stream.device, getattr(mr, "feedback_stream", None)
        )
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

    def media_layout(self, req):
        """Run the processors' outputs of a prompt with media through the
        layout: ``(items, placeholders)`` for the engine core, which caches
        the items by content, or ``None``."""
        mr = self.model_runner
        # Content-derived ids for the prefix cache, so prompts that differ
        # only in their images never share pages.
        mr._mm_precompute_hash(req)
        media = getattr(req, "_media", None)
        return None if media is None else (media.core_items(), media.core_placeholders())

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
        for seq_id, slot in released:
            self.model_runner.free_follower_state(seq_id, slot)

    def mm_zero_slots(self, slots) -> None:
        self.model_runner.mm_zero_slots(slots)

    def settle(self) -> None:
        """Wait for every launched step the loop has let go of."""
        if is_first_pp_rank():
            self._retire_dummies(0)
        else:
            self._retire(0)

    def _sleep_memory(self, allocator, tags) -> dict:
        # The first stage's core owns the prefix index for every stage.
        if (is_first_pp_rank() and KV_CACHE_TAG in tags
                and not allocator.is_sleeping(KV_CACHE_TAG)):
            # The arena contents are discarded: no prefix or media may hit them.
            dropped = self.core.drop_cached_contents()
            if dropped:
                logger.info("Sleep mode: dropped %d cached prefix/media slots", dropped)
        return Worker._sleep_memory(self, allocator, tags)

    # ---- DP attention ---------------------------------------------------
    #
    # Each DP replica runs its own core on its own requests, but the MoE
    # layers run collectives over every replica. Every tick therefore joins
    # one barrier that gathers each replica's token count: the replica that
    # launches a step joins it from ``launch``; one that does not joins after
    # the tick and, if any other replica has work, runs a one-token filler
    # step whose sample is discarded. The barrier also decides whether the
    # whole world replays a CUDA graph and at which bucket.

    def _retire_dummies(self, keep: int) -> None:
        """Filler steps share the runner's output buffers with real steps:
        settle the oldest so a launch never reuses a buffer in flight."""
        while self._dummies and len(self._dummies) + self._num_in_flight() > keep:
            copy_done, _ = self._dummies.popleft()
            if copy_done is not None:
                copy_done.synchronize()

    def _num_in_flight(self) -> int:
        return len(self._launched) if is_first_pp_rank() else len(self._in_flight)

    def filler(self, counts, padded) -> None:
        """Launch a one-token step whose sample nobody reads."""
        mr = self.model_runner
        first = is_first_pp_rank()
        if first:
            self._retire_dummies(mr.overlap_depth)
        input_data = self._build_dummy_input(1)
        # Slot 0 of ``last_token`` is never read: the filler samples into it.
        mr.future_map.set_rows([-1], mr.forward_stream)
        mr.prepare_input_cpu(input_data)
        mr.prepare_input_gpu()
        copy_done = self._run_dp(mr, (counts, padded))[0]
        if first:
            self._dummies.append((copy_done, input_data))
        else:
            self._in_flight.append((copy_done, input_data))
            self._retire(self._lag)

    @staticmethod
    def _run_dp(mr, dp):
        if dp is None:
            return mr.run_batch_async()
        counts, padded = dp
        set_dp_forward_counts(counts)
        try:
            return mr.run_batch_async(dp_padded_size=padded)
        finally:
            set_dp_forward_counts(None)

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

    # ---- steps ----------------------------------------------------------

    def _apply(self, plan, released, admitted, encodes) -> None:
        self.release(released)
        mr = self.model_runner
        for slot, seq in admitted:
            mr.sampler.bind(slot, seq)
            if mr.mtp_enabled:
                mr._mtp_seeds.admit(slot)
        # In order before the forward: zero released media slots, apply the
        # state ops, then (in the multimodal prep) encode the named items
        # and read every prefill row's media from the slots the plan names.
        if plan.view("mm_zero").shape[0]:
            mr.mm_zero_slots(plan.view("mm_zero").tolist())
        if encodes:
            mr._mm_encodes = encodes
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

    def launch(self, data, released, admitted, seqs, encodes, dp=None) -> None:
        """Run a plan: ``released`` requests as ``(seq_id, slot)``,
        ``admitted`` ones as ``(slot, record)``, each row's record, and the
        media items to encode as ``(record, item, slots)``. ``dp`` is what
        the DP replicas' barrier agreed on for the step, if there are any."""
        plan = self._staging.load(data)
        self._apply(plan, released, admitted, encodes)
        if not seqs:
            raise RuntimeError(f"engine core launched empty step {plan.step}")
        num_decode = plan.num_decode
        if plan.decode_width > 1:
            entry = self._launch_speculative(plan, seqs, num_decode)
        else:
            entry = self._launch_plain(plan, seqs, num_decode, dp)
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

    def _launch_plain(self, plan, seqs, num_decode, dp) -> _Launched:
        mr = self.model_runner
        if mr.mtp_enabled:
            # Clears the speculation decision the core may have asked for.
            mr.mtp_begin_iter(None)
        input_data = InputData(
            use_buffer=False,
            memory_manager=mr.memory_manager,
            max_seq_length=mr.model_max_length,
        )
        if dp is not None:
            self._retire_dummies(mr.overlap_depth)
        step = self._upload(plan)
        input_data.cal_input_staged(seqs, plan, step, num_decodes=num_decode)
        mr.future_map.set_rows_device(plan.view("req").tolist(), step.slots, mr.forward_stream)
        mr.prepare_input_cpu(input_data)
        mr.prepare_input_gpu()
        copy_done, batch_size, _, buf_idx, lp_k = self._run_dp(mr, dp)
        return _Launched(
            plan.step, copy_done, batch_size, buf_idx, lp_k, seqs,
            plan.view("samples").tolist(), *self._row_logprobs(plan), input_data,
        )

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
        # A pipelined step's logprobs come from the last stage.
        if self._pipelined or not self._is_driver():
            return tokens
        logprobs = self._logprob_rows(entry)
        prompt = self._prompt_logprobs(entry)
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

    def _prompt_logprobs(self, entry: _Launched) -> list:
        """``(row, logprobs)`` of each prompt the step completed, once per
        request: the core sends them with the row's token."""
        out = []
        for i, (n, req) in enumerate(zip(entry.prompt_logprobs, entry.reqs)):
            if not (entry.samples[i] and n >= 0):
                continue
            data = self.model_runner.take_prompt_logprobs(req)
            if data is not None:
                out.append((i, data))
        return out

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

    def follow(self, data, released, admitted, seqs, dp):
        """Run a plan of the first stage, as :meth:`launch` does there.
        Returns what the first stage waits for if this rank reports the
        logprobs that rows asked for: ``(rows, prompts by slot)``."""
        plan = self._staging.load(data)
        mr = self.model_runner
        self.release(released)
        for slot, seq in admitted:
            mr.sampler.bind(slot, seq)
        input_data = self._stage_follower(seqs, plan)
        mr.prepare_input_cpu(input_data)
        mr.prepare_input_gpu()
        copy_done, batch_size, _, buf_idx, lp_k = self._run_dp(mr, dp)
        self._in_flight.append((copy_done, input_data))
        report = None
        tops, prompt_tops = plan.view("logprobs"), plan.view("prompt_logprobs")
        if is_output_rank() and ((tops >= 0).any() or (prompt_tops >= 0).any()):
            copy_done.synchronize()
            report = self._step_logprobs(plan, batch_size, buf_idx, lp_k)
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
            data = mr.take_prompt_logprobs(req)
            if data is not None:
                prompts[req] = data
        return rows, prompts

    def _stage_follower(self, seqs, plan) -> InputData:
        mr = self.model_runner
        if plan.view("state_ops").shape[0]:
            self.run_state_ops(plan["state_ops"])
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

    def _retire(self, keep: int) -> None:
        """The last stage reuses an output buffer only after its copy."""
        while len(self._in_flight) > keep:
            copy_done, _ = self._in_flight.popleft()
            if is_last_pp_rank():
                copy_done.synchronize()

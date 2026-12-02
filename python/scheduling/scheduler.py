import copy
import os
import time
from collections import deque
from dataclasses import dataclass
from typing import List, Optional

from logger import logger

from gllm.distributed.comm import IPCPackage
from gllm.distributed.parallel_state import (
    get_pp_rank,
    get_rank,
    get_tp_rank,
    get_world_size,
    is_dp_attn,
)
from gllm.runtime.memory_manager import MemoryManager, PrefixMemoryManager
from gllm.runtime.model_runner import ModelRunner
from gllm.runtime.sequence import GenerationSequence
from gllm.speculative.backend import select_speculative_backend
from gllm.speculative.output import append_output_row, output_prefix_length


@dataclass
class _MtpDeferredRow:
    """Host-side reservation for one async MTP output row."""

    batch_idx: int
    seq: GenerationSequence
    start: int
    placeholder_width: int
    # ``seq._launches`` when this row launched.
    launches: int = 0


def _runner_config_field(name):
    """Pass-through accessor for a scheduling-limit field owned by the runner.

    These used to be copied field-by-field from the model runner at
    construction time (a snapshot that could go stale, and one more hand-written
    mapping site). Delegating keeps the runner as the single source of truth
    while preserving the ``scheduler.maxd`` attribute spelling -- including the
    tests that override a limit after construction (``s.maxp = chunk`` writes
    through to the runner).
    """

    return property(
        lambda self: getattr(self.model_runner, name),
        lambda self, value: setattr(self.model_runner, name, value),
    )



def copy_for_next_prefill_chunk(seq):
    """Copy ``seq`` for its next prefill chunk, sharing prompt logprobs.

    The copy is made when this chunk is scheduled, before it runs; the runner
    fills this chunk's prompt logprobs afterwards. Both objects therefore hold
    the same list, so every chunk lands in the one the last chunk sends.
    """
    memo = {}
    if getattr(seq, "prompt_logprobs_enabled", False):
        if seq.prompt_logprobs_data is None:
            seq.prompt_logprobs_data = [None] * seq.raw_prompt_len
        memo[id(seq.prompt_logprobs_data)] = seq.prompt_logprobs_data
    return copy.deepcopy(seq, memo)

class Scheduler:
    maxd = _runner_config_field("maxd")
    maxp = _runner_config_field("maxp")
    max_num_batched_tokens = _runner_config_field("max_num_batched_tokens")
    minp = _runner_config_field("minp")
    iterp = _runner_config_field("iterp")
    page_size = _runner_config_field("page_size")
    init_new_token_ratio = _runner_config_field("init_new_token_ratio")
    min_new_token_ratio = _runner_config_field("min_new_token_ratio")

    def __init__(self, pp_size, model_runner: ModelRunner, schedule_method):
        self.pp_size = pp_size
        self.model_runner: ModelRunner = model_runner
        self.memory_manager: MemoryManager = model_runner.memory_manager
        self.schedule_method = schedule_method
        self.speculative_backend = select_speculative_backend(
            dspark_enabled=getattr(model_runner, "dspark_enabled", False),
            mtp_enabled=getattr(model_runner, "mtp_enabled", False),
        )

        # --- Adaptive KV-cache admission control (SGLang-style) ---
        # We no longer hold back a *static* page reserve (the old ``kvthresh``).
        # Instead, before admitting prefill we reserve enough pages for the
        # *projected growth* of the in-flight decode batch, and we adapt how
        # conservative that projection is from observed preemptions.
        #
        # ``new_token_ratio`` is the fraction of each running seq's *remaining*
        # output length we assume it will still generate before finishing. It
        # rises on a preemption event (be conservative -> admit less prefill)
        # and decays back every tick (relax -> admit more prefill when stable).
        self.new_token_ratio = model_runner.init_new_token_ratio
        self.new_token_ratio_step = 0.05  # bump up on a preemption event
        self.new_token_ratio_decay = 0.002  # relax per schedule tick
        # Hard floor so prefill never drains the free list to literally empty
        # (page allocation within a batch is slightly bursty).
        self.min_reserve_pages = max(1, self.pp_size)
        # How many independent decode cohorts the running set is split into --
        # i.e. how many microbatches the pipeline holds at once. More cohorts
        # lengthen the decode dependency chain but cost a weight pass per
        # token each: at 48 requests, two cohorts of 24 rows ran 2576 tok/s
        # against 2088 for three of 16.
        self.decode_cohorts = max(1, self.pp_size)

        self.seqs_to_prefill: deque[GenerationSequence] = deque()
        self.seqs_to_decode: deque[GenerationSequence] = deque()
        self.batch_running = deque()
        self.next_tokens_queue = deque()
        self.log_time = 0
        self.num_preempt_seqs = 0
        self.log_num_preempt_seqs = 0
        self.delta_log_num_preempt_seqs = 10
        self.num_wait_tokens = 0
        # Deterministic rotating jitter for the decode-token-budget split (see
        # ``get_balanced_decode_token_budget``). Replaces a ``random.randint``
        # that was safe only for ``pp_size == 1`` (randint(0,0)==0): with pp>1
        # each rank's RNG diverged, so TP peers -- which must run *identical*
        # column-driver schedules -- picked different budgets and scheduled
        # mismatched batch sizes, deadlocking the stage-wide MoE/EP all-reduce
        # (and PP hidden-state exchange). A rotating counter advanced in lockstep
        # by every rank keeps the split deterministic and TP-consistent.
        self._decode_budget_jitter = 0
        self.abort_ids = set()
        self._pending_request_errors = {}
        self._blocked_prefills = []
        # After a cache stall, drain resident work before admitting another
        # request. Keep this mode until the retracted requests finish/abort so
        # their cached prefixes cannot immediately recreate the same deadlock.
        self._prefill_recovery_ids = set()
        # Overlap workers must retire GPU readers and authoritative output
        # before a request's cache/progress can be reset. Called only under
        # cache pressure; synchronous workers have nothing to retire.
        self.preemption_barrier = None
        self._preemption_barrier_epoch = 0
        self.log = True
        # Seq-ids that finished / aborted since the last time we built a
        # schedule payload for the followers. The worker drains this on
        # every payload build (``Worker.consume_pending_follower_frees``)
        # so the followers can drop their per-seq mirror + VL
        # ``embedding_cache`` entry. We piggyback on the next schedule
        # payload instead of opening a dedicated free socket; the worst
        # case (no further schedules ever happen) leaks at most the
        # currently-tracked seqs at process exit, which is fine.
        self._pending_follower_frees: List[int] = []
        self.schedule = self.dispatch_schedule_method()

    def consume_pending_follower_frees(self) -> List[int]:
        """Drain seq_ids accumulated since the last schedule payload."""
        out = self._pending_follower_frees
        self._pending_follower_frees = []
        return out

    def _retire_seq(self, seq, ipc_package, defer_frees=None):
        """Retire a finished / aborted seq: notify both free listeners and
        release its pages.

        Two free notifications per retirement:

        * ``ipc_package.free_ids`` goes to the *frontend* (so it can stop
          tracking the seq and emit the final response);
        * ``_pending_follower_frees`` goes to the PP-other followers, which
          hold their own per-seq mirror (``FollowerSeqStore`` + VL
          ``embedding_cache`` row) and are told via the next schedule payload
          (see :meth:`consume_pending_follower_frees`).

        ``_overlap_freed`` latches the retirement so a later overlap finalize /
        abort pass skips the seq instead of double-freeing it.

        ``defer_frees`` (overlap only): when a successor batch was launched
        before this output was collected it may still be reading the seq's
        KV/SSM pages. Retirement is still logically immediate, but the seq is
        collected into ``defer_frees`` and the caller releases its pages at the
        successor's completion boundary instead of freeing right away.
        """
        ipc_package.free_ids.append(seq.seq_id)
        self._pending_follower_frees.append(seq.seq_id)
        seq._overlap_freed = True
        if defer_frees is None:
            self.model_runner.free(seq)
        else:
            defer_frees.append(seq)
        # A retired decode seq may still sit in the wait queue (overlap paths
        # requeue in-flight seqs); the sync path's seq comes from
        # ``batch_running``, hence the tolerant remove.
        try:
            self.seqs_to_decode.remove(seq)
        except ValueError:
            pass

    def _log_batch_stats(
        self,
        num_total_decode_seqs,
        prefill_batched_token_nums,
        decode_batch,
        num_wait_tokens=None,
    ):
        """Periodic ``#wait #run #prefill #decode memory_util`` status line.

        Every TP/PP rank runs an identical copy of the scheduler, so logging
        the batch stats on all of them floods the console with N duplicate
        lines per tick. Restrict to the driver of each DP replica (stage-0,
        TP-0), so every DP group reports its own batch stats exactly once.

        ``num_wait_tokens`` (token-throttling only) extends the ``#wait`` field
        with the waiting-token count.
        """
        if not (
            self.log
            and get_pp_rank() == 0
            and get_tp_rank() == 0
            and time.time() - self.log_time > 1
        ):
            return
        self.log_time = time.time()
        if num_wait_tokens is None:
            log_info = (
                "#wait: %4d #run: %4d #prefill: %4d #decode: %4d memory_util: %5s %%"
                % (
                    len(self.seqs_to_prefill),
                    num_total_decode_seqs,
                    prefill_batched_token_nums,
                    len(decode_batch),
                    "%.2f" % self.memory_manager.get_memory_util(),
                )
            )
        else:
            log_info = (
                "#wait: %4d/%8d #run: %4d #prefill: %4d #decode: %4d memory_util: %5s %%"
                % (
                    len(self.seqs_to_prefill),
                    num_wait_tokens,
                    num_total_decode_seqs,
                    prefill_batched_token_nums,
                    len(decode_batch),
                    "%.2f" % self.memory_manager.get_memory_util(),
                )
            )
        if isinstance(self.memory_manager, PrefixMemoryManager):
            log_info += " cache_hit_rate: %5s %%" % (
                "%.2f" % self.memory_manager.get_cache_hit_rate()
            )
        logger.info(log_info)

    def _decay_token_ratio(self):
        """Relax the adaptive prefill reserve a touch each tick.

        Preemptions push ``new_token_ratio`` back up; the decay keeps us from
        being permanently over-conservative.
        """
        self.new_token_ratio = max(
            self.min_new_token_ratio,
            self.new_token_ratio - self.new_token_ratio_decay,
        )

    def dispatch_schedule_method(self):
        return self.speculative_backend.schedule_method(self)

    def get_num_free_pages(self):
        return self.memory_manager.get_num_free_pages()

    def _ssm_snapshot_stride_tokens(self) -> int:
        """Token granularity of the recurrent-state cache, or 0 if inapplicable.

        Non-zero only for a hybrid model with prefix caching on, i.e. when a
        prefill chunk boundary landing on the grid buys a cacheable state.
        """
        seg = getattr(self.memory_manager, "segment", None)
        stride = getattr(seg, "ssm_snapshot_stride", None)
        if stride is None or getattr(seg, "ssm_segment", None) is None:
            return 0
        return stride * self.page_size

    def get_num_decode_seqs(self):
        num_decode_seqs = len(self.seqs_to_decode) + sum(
            len(i) for i in self.batch_running
        )
        return num_decode_seqs

    def _seq_reserve_pages(self, seq, ratio):
        """How many *more* KV pages a single decode seq will likely need.

        Estimated as ``ratio * remaining_output`` tokens (the adaptive
        ``new_token_ratio`` discounts the worst case), minus whatever still
        fits in the seq's current partially-filled tail page, rounded up to
        whole pages. Returns 0 for seqs that are still prefilling or already
        past their output budget.
        """
        if not seq.computed_prompt:
            return 0
        remaining = seq.output_len - (len(seq) - seq.raw_prompt_len)
        if remaining <= 0:
            return 0
        est_tokens = int(ratio * remaining)
        tail_slack = len(seq.page_table) * self.page_size - len(seq)
        extra = est_tokens - max(0, tail_slack)
        if extra <= 0:
            return 0
        return (extra + self.page_size - 1) // self.page_size

    def _decode_reserve_pages(self):
        """Pages to hold back from prefill for the in-flight decode batch.

        SGLang-style admission control: a running decode seq keeps emitting
        tokens until it finishes, crossing a new KV page every ``page_size``
        steps. If prefill is allowed to consume the whole free pool, those
        running seqs starve mid-generation and get preempted -- exactly the
        thrash we want to avoid. So we estimate, per running decode seq, how
        many *more* pages it will need (scaled by the adaptive
        ``new_token_ratio``) and keep that many free. A new prefill is only
        admitted into whatever headroom is left over.

        The running decode population is split across two places at schedule
        time: ``seqs_to_decode`` (waiting for the next decode step) and
        ``batch_running`` (already dispatched, in-flight on the PP pipeline /
        overlap stream). We count both -- deduping by ``seq_id`` since the two
        never legitimately overlap but timing edges shouldn't double-count --
        so the reserve reflects the full population even when PP > 1.
        """
        ratio = self.new_token_ratio
        reserve = 0
        seen = set()
        for seq in self.seqs_to_decode:
            if seq.seq_id in seen:
                continue
            seen.add(seq.seq_id)
            reserve += self._seq_reserve_pages(seq, ratio)
        for batch in self.batch_running:
            for seq in batch:
                if seq.seq_id in seen:
                    continue
                seen.add(seq.seq_id)
                reserve += self._seq_reserve_pages(seq, ratio)
        return max(self.min_reserve_pages, reserve) if seen else 0

    def update_num_wait_tokens(self):
        self.num_wait_tokens = sum(
            len(i) - i.computed_token_num for i in self.seqs_to_prefill
        )

    def add_abort_ids(self, abort_ids):
        self.abort_ids.update(abort_ids)

    def add_new_requests(self, seqs):
        self.seqs_to_prefill.extend(seqs)

    def add_next_tokens(self, next_tokens, logprobs=None, prompt_logprobs=None):
        # ``logprobs`` (when present) is a per-batch-row list aligned with
        # ``next_tokens`` -- ``None`` for seqs that didn't request logprobs,
        # else ``(sampled, top_ids, top_vals)``. ``prompt_logprobs`` (PP>1 only)
        # is a ``{seq_id: prompt_logprobs_data}`` dict for prompts that just
        # finished prefill, computed on the output-rank follower and shipped
        # over the token socket. Both are queued alongside the tokens so
        # ``process_output`` can attach them in batch order.
        self.next_tokens_queue.append((next_tokens, logprobs, prompt_logprobs))


    def set_log(self, log):
        self.log = log

    def note_launched(self, seqs) -> None:
        """Record that a step including ``seqs`` was launched.

        A row's first input is the request's newest committed token, so a page
        that token closes is now written and may enter the prefix index.
        """
        for seq in seqs:
            if getattr(seq, "_overlap_freed", False):
                continue
            seq._launches += 1
            pos = seq._pending_boundary
            if pos is not None:
                seq._pending_boundary = None
                if pos < len(seq.token_ids) and seq.token_ids[pos] >= 0:
                    self.model_runner.register_decode_page_hash(seq, pos)

    def _register_boundary(self, seq, pos: int, *, written: bool) -> None:
        """Index the page closed by the committed token at ``pos`` once a
        launched step has written that token; until then remember it."""
        memory_manager = getattr(self.model_runner, "memory_manager", None)
        if (pos + 1) % getattr(memory_manager, "page_size", 1):
            return
        if written:
            self.model_runner.register_decode_page_hash(seq, pos)
        else:
            seq._pending_boundary = pos

    def process_output(self):
        if len(self.next_tokens_queue) == 0:
            return None

        schedule_seqs: List[GenerationSequence] = self.batch_running.popleft()
        next_tokens, logprobs, prompt_logprobs = self.next_tokens_queue.popleft()

        ipc_package = IPCPackage([])

        for idx, seq in enumerate(schedule_seqs):
            seq.computed_token_num += seq.to_compute_token_num
            if seq.computed_prompt:
                tok = next_tokens[idx]
                row_logprobs = (
                    logprobs[idx] if logprobs is not None and seq.logprobs_enabled else None
                )
                # MTP: ``tok`` is ``accepted_drafts + [bonus]``; the consumed
                # x1 was emitted by an earlier step. The accepted drafts were
                # verify inputs, so they are cached; the bonus is the new
                # uncached last token, exactly like an ordinary sample.
                committed = tok if isinstance(tok, list) else [tok]
                # Preserve the old append-then-stop rule for a completed step,
                # including its first token when the budget is already spent.
                remaining = max(1, seq.output_len - (len(seq) - seq.raw_prompt_len))
                kept = output_prefix_length(
                    committed, remaining_tokens=remaining,
                    finish_tokens=seq.finish_tokens, ignore_eos=seq.ignore_eos,
                )
                for i, t in enumerate(committed[:kept]):
                    seq.append(t)
                    # Accepted drafts were inputs of this step; the last kept
                    # token reaches the KV cache only with the next step.
                    self._register_boundary(
                        seq, len(seq) - 1, written=i < len(committed) - 1
                    )
                # Cached beyond the base decode's +1 (which covers x1): the
                # accepted drafts.
                extra = kept - 1
                if extra > 0:
                    seq.computed_token_num += extra
                    self.model_runner.memory_manager.pre_allocate_page([seq])
                # Ship only the tokens we actually kept. The shared prefix
                # count places ``kept`` at the EOS / max_tokens boundary;
                # sending the untruncated ``committed`` made the frontend append
                # the whole speculative burst to its own copy of the sequence
                # (``LLM._apply_ipc_package``), overshooting ``max_tokens`` by up
                # to ``k`` tokens and emitting text past the stop token.
                append_output_row(
                    ipc_package, seq, committed[:kept] if isinstance(tok, list) else tok,
                    logprobs=row_logprobs, prompt_logprobs=prompt_logprobs,
                )
            if seq.is_finish:
                self._retire_seq(seq, ipc_package)
            elif seq.computed_prompt:
                self.seqs_to_decode.appendleft(seq)
            else:  # unfinished prefill seqs
                pass
        return ipc_package

    def check_preempt(self, num_tokens_to_allocate):
        """Reclaim decode owners; return True if admission must be recalculated."""
        if (
            self.get_num_free_pages() >= num_tokens_to_allocate
            or len(self.seqs_to_decode) == 0
        ):
            return

        barrier = getattr(self, "preemption_barrier", None)
        if barrier is not None and barrier():
            # EOS can remove a candidate and MTP can compact its optimistic
            # history. The caller must recompute page demand before choosing
            # victims; the old demand may no longer require any preemption.
            self._preemption_barrier_epoch += 1
            return True

        # Victim selection (SGLang-style retract): evict the largest-footprint
        # decode seqs first so each preemption reclaims the most pages -> fewer
        # preemptions -> less recompute churn. Only pay the O(n log n) sort on
        # the rare ticks where we actually have to preempt.
        victims = sorted(
            self.seqs_to_decode, key=lambda s: len(s.page_table), reverse=True
        )
        preempt_seqs = []
        for seq_to_preempt in victims:
            if self.get_num_free_pages() >= num_tokens_to_allocate:
                break
            self.seqs_to_decode.remove(seq_to_preempt)
            logger.info(
                "Preempting decode request %s (%s tokens, %s cache pages); queued for recompute",
                seq_to_preempt.seq_id, len(seq_to_preempt), len(seq_to_preempt.page_table),
            )
            self.model_runner.free(seq_to_preempt)
            seq_to_preempt.preempt()
            # Don't notify followers here: the seq is being re-queued as a
            # waiting prefill and will appear in a future schedule batch.
            # ``DriverPayloadBuilder`` detects the page_table shrink
            # (len < last_pages_len) on that next iteration and emits a
            # ``page_table_reset=[]`` in the SeqUpdate so the follower
            # drops the stale page ids without us having to send an
            # explicit free + re-register round trip.
            preempt_seqs.append(seq_to_preempt)

        # Re-queue preempted seqs at the FRONT of the wait queue so they resume
        # ahead of brand-new requests (they've already done work). The adaptive
        # reserve -- not queue position -- is what stops them from being
        # instantly re-admitted and preempted again.
        self.seqs_to_prefill.extendleft(preempt_seqs)

        if preempt_seqs:
            # A preemption means we under-reserved. Bump the ratio so the
            # next prefill admission backs off (decayed back when stable).
            self.new_token_ratio = min(
                1.0, self.new_token_ratio + self.new_token_ratio_step
            )

        self.num_preempt_seqs += len(preempt_seqs)
        if (
            self.num_preempt_seqs - self.log_num_preempt_seqs
            >= self.delta_log_num_preempt_seqs
        ):
            self.log_num_preempt_seqs = self.num_preempt_seqs
            self.delta_log_num_preempt_seqs *= 2
            # Every TP/PP rank runs an identical scheduler, so restrict the
            # warning to global rank 0 to avoid N duplicate lines per event.
            if get_rank() == 0:
                # Round down to the nearest 10 so the count reads as a clean
                # milestone (e.g. 150) instead of the raw value (e.g. 152) the
                # batch happened to overshoot the doubling threshold by.
                rounded = int(self.num_preempt_seqs) // 10 * 10
                logger.warning(
                    f"#Preempted seqs: >={rounded}; KV cache under pressure "
                    "(reduce --maxd or request output lengths if this persists)."
                )

    def check_abort_seqs_list(
        self, seqs: deque, ipc_package: IPCPackage, defer_ids=(), defer_frees=None
    ):
        for seq in list(seqs):
            if len(self.abort_ids) == 0:
                break
            id = seq.seq_id
            if id in self.abort_ids:
                # A worker must settle any in-flight readers before calling
                # this sweep. Latch retirement so prefetched rows are dropped.
                # See ``process_output``: followers need their own free
                # notification so they can drop the FollowerSeq mirror.
                seqs.remove(seq)
                if not getattr(seq, "_overlap_freed", False):
                    self._retire_seq(
                        seq, ipc_package, defer_frees if id in defer_ids else None
                    )
                self.abort_ids.remove(id)

    def check_abort_seqs(self, defer_ids=(), defer_frees=None):
        """Retire cancelled requests still waiting in a queue.

        Requests in ``defer_ids`` are still read by an already scheduled
        step; their pages go to ``defer_frees`` instead of being released.
        """
        ipc_package = IPCPackage([])
        ipc_package.request_errors = self._pending_request_errors
        self._pending_request_errors = {}
        ipc_package.free_ids.extend(ipc_package.request_errors)
        self.abort_ids.difference_update(ipc_package.request_errors)
        self.check_abort_seqs_list(
            self.seqs_to_prefill, ipc_package, defer_ids, defer_frees
        )
        self.check_abort_seqs_list(
            self.seqs_to_decode, ipc_package, defer_ids, defer_frees
        )
        if len(ipc_package.free_ids) != 0:
            return ipc_package
        else:
            return None

    @staticmethod
    def _owns_cache(seq):
        return bool(seq.page_table) or seq.recurrent_state_slot is not None

    def _recover_stalled_prefills(self):
        barrier = getattr(self, "preemption_barrier", None)
        if barrier is not None and barrier():
            # A partial prefill can still be executing even when no decode
            # owner is queued. Retire it before freeing its shared KV/SSM
            # pages, then retry admission on the next tick with fresh state.
            return
        owners = [seq for seq in self.seqs_to_prefill if self._owns_cache(seq)]
        blocked_owners = [seq for seq in self._blocked_prefills if self._owns_cache(seq)]
        if blocked_owners:
            victim = max(blocked_owners, key=lambda seq: len(seq.page_table))
            capacity = (len(victim.page_table) + self.get_num_free_pages()) * self.page_size
            # Only reject a resident request when even exclusive ownership
            # cannot cover its current context. Concurrent pressure is solved
            # by full retraction, preserving the frontend request and stream.
            impossible_alone = len(owners) == 1 and len(victim) > capacity
            if not impossible_alone:
                self.model_runner.free(victim)
                victim.preempt()
                getattr(self.memory_manager, "_pending_ssm_restores", {}).pop(victim.seq_id, None)
                self.seqs_to_prefill.remove(victim)
                self.seqs_to_prefill.append(victim)
                self._prefill_recovery_ids.add(victim.seq_id)
                self.num_preempt_seqs += 1
                logger.warning(
                    "Preempting request %s to recover stalled prefill; queued for recompute",
                    victim.seq_id,
                )
                return
        elif owners:
            # A resident request may be waiting for external image embeddings.
            # Its next chunk can release pressure once those arrive.
            return
        else:
            # All admissions rolled back and there is no cache owner left to
            # preempt. Allocating even one request failed in an otherwise idle
            # scheduler, so requeuing alone cannot restore progress.
            victim = self._blocked_prefills[0]

        self.seqs_to_prefill.remove(victim)
        self.model_runner.free(victim)
        self._pending_follower_frees.append(victim.seq_id)
        self._pending_request_errors[victim.seq_id] = (
            "Insufficient cache capacity for a single request even without "
            "concurrent cache owners; reduce input/output length or increase cache capacity."
        )
        logger.warning("Rejecting request %s: cannot fit alone in the cache", victim.seq_id)

    def schedule_once(self):
        """Pick a batch from the queues; return the live GenerationSequence objects.

        The worker snapshots whatever state the followers actually need into a
        :class:`SchedulePayload` (``python/scheduling/distributed.py``) at send
        time, so the seqs need no copy / token_ids stripping for pickling
        safety. The rank-0 consumers (``prepare_input``, the deferred-output
        processing in :class:`OverlapScheduler`) want the live objects anyway.
        """
        if self._prefill_recovery_ids:
            live_ids = {seq.seq_id for seq in self.seqs_to_prefill}
            live_ids.update(seq.seq_id for seq in self.seqs_to_decode)
            live_ids.update(seq.seq_id for batch in self.batch_running for seq in batch)
            self._prefill_recovery_ids.intersection_update(live_ids)
        if (
            len(self.seqs_to_decode) + len(self.seqs_to_prefill) != 0
            and len(self.batch_running) < self.pp_size
        ):
            self._blocked_prefills = []
            preemptions_before = self.num_preempt_seqs
            barrier_epoch = self._preemption_barrier_epoch
            schedule_seqs = self.schedule()
            if (not schedule_seqs and not self.batch_running
                    and not self.seqs_to_decode and self._blocked_prefills
                    and self.num_preempt_seqs == preemptions_before
                    and self._preemption_barrier_epoch == barrier_epoch):
                # A barrier may have completed the decode owners after this
                # tick calculated its prefill reserve. Retry with a fresh
                # reserve before diagnosing a capacity deadlock.
                self._recover_stalled_prefills()
            if len(schedule_seqs) != 0:
                self.batch_running.append(schedule_seqs)
                return schedule_seqs

        return []

    def get_balanced_decode_token_budget(self, num_total_decode_seqs):
        cohorts = self.decode_cohorts
        if num_total_decode_seqs < cohorts:
            decode_token_budget = 1
        else:
            # Add a rotating [0, cohorts-1] jitter before the floor-divide so the
            # split doesn't always round down (e.g. #seqs=5, cohorts=4). The
            # jitter must be *deterministic and identical across ranks* -- every
            # column-driver runs the same schedule, so a per-scheduler counter
            # advanced in lockstep keeps TP peers on the same budget (a prior
            # ``random.randint`` diverged them for pp_size>1 and deadlocked the
            # MoE/EP all-reduce; see ``__init__``).
            jitter = self._decode_budget_jitter % cohorts
            self._decode_budget_jitter += 1
            decode_token_budget = (num_total_decode_seqs + jitter) // cohorts

        decode_token_budget = min(self.maxd, decode_token_budget)
        return decode_token_budget

    def _decode_tokens_per_seq(self, num_decode_seqs, mtp_eligible=True):
        """Reserve target inputs before the runner decides whether to speculate."""
        return self.speculative_backend.reservation_width(
            self.model_runner, num_decode_seqs,
            eligible=mtp_eligible, dp_attention=is_dp_attn(),
        )

    def schedule_prefill_batch(
        self, prefill_token_budget, max_seqs=None, reserve_pages=0,
        has_scheduled_decode=False,
    ):
        prefill_batch: List[GenerationSequence] = []
        unfinish_prefill_seqs = deque()
        # Inspect each waiter at most once. A blocked head must not keep a
        # smaller request from using the remaining capacity.
        deferred_seqs = []
        attempts = len(self.seqs_to_prefill)
        recovering = bool(self._prefill_recovery_ids)
        resident_work = recovering and (
            has_scheduled_decode or bool(self.seqs_to_decode or self.batch_running)
            or any(self._owns_cache(seq) for seq in self.seqs_to_prefill)
        )
        # Encoder-disaggregation overlap: seqs whose next chunk is
        # entirely blocked behind a not-yet-ready image span are parked here and
        # re-queued after this round (no slot/page allocation, no ordering loss).
        deferred_disagg_seqs: List[GenerationSequence] = []
        prefill_batched_token_nums = 0
        # Models with per-request recurrent state (Qwen3.5 GDN, DeepSeek-V4)
        # claim working/checkpoint entries from the shared arena. ``None`` for
        # plain softmax-attention models, in which case the slot checks below
        # are no-ops.
        recurrent_seg = getattr(self.memory_manager, "recurrent_segment", None)
        # Cap the number of prefill seqs so the *combined* batch
        # (decode + prefill) never exceeds ``max_running_seqs`` rows, which
        # is what the device input buffers (block_table / seq_lens / ...) are
        # sized for. Without this, a tiny model with a huge KV cache admits
        # enough short prompts that ``decode + prefill`` overflows the buffer
        # and ``copy_to_input_buffer`` crashes on a row-count mismatch.
        while (
            attempts > 0
            and len(self.seqs_to_prefill) != 0
            and prefill_token_budget > 0
            and (max_seqs is None or len(prefill_batch) < max_seqs)
        ):
            attempts -= 1
            seq = self.seqs_to_prefill.popleft()
            if recovering and resident_work and not self._owns_cache(seq):
                # Do not repin a retracted prefix (or admit new work) while
                # resident requests still need the pages released for them.
                deferred_seqs.append(seq)
                continue
            fresh = seq.computed_token_num == 0 and not seq.page_table
            cache_counts = None
            if fresh and isinstance(self.memory_manager, PrefixMemoryManager):
                cache_counts = (self.memory_manager.num_allocated_pages,
                                self.memory_manager.num_hit_pages)

            def defer(resource_blocked=True):
                seq.to_compute_token_num = 0
                if fresh:
                    # Admission is transactional: an unscheduled prefix must
                    # remain evictable, including its private recurrent state.
                    self.memory_manager.free(seq)
                    seq.preempt()
                    if cache_counts is not None:
                        (self.memory_manager.num_allocated_pages,
                         self.memory_manager.num_hit_pages) = cache_counts
                    getattr(self.memory_manager, "_pending_ssm_restores", {}).pop(seq.seq_id, None)
                deferred_seqs.append(seq)
                if resource_blocked:
                    self._blocked_prefills.append(seq)

            # A new request atomically claims its whole per-seq recurrent-state
            # allocation (1 entry, or 1+k for hybrid MTP) from the shared
            # arena.  Claim it before prefix lookup pins KV slots: both cache
            # types share one physical arena, so the opposite order can consume
            # the last aligned state slots. The arena may reclaim evictable
            # snapshots here; there is intentionally no fixed reserve or
            # admission watermark.
            if recurrent_seg is not None and seq.recurrent_state_slot is None:
                if not self.memory_manager.allocate_recurrent_slot(seq):
                    defer()
                    continue
            if (
                isinstance(self.memory_manager, PrefixMemoryManager)
                and seq.computed_token_num == 0
            ):
                # For multimodal seqs the cache key MUST be built from
                # content-derived pad ids before the lookup, otherwise
                # two requests with different images but the same raw
                # ``<|image_pad|>`` placeholders collide and the second
                # request reuses the first's KV at the image span.
                # ``_mm_precompute_hash`` is a no-op for text-only seqs and
                # for non-VL models, and stashes the heavy image_processor
                # output on the seq so the later ``_mm_prepare_cpu`` pass
                # doesn't redo the work.
                self.model_runner._mm_precompute_hash(seq)
                # Prompt logprobs need a hidden state at every prompt position,
                # which a cached prefix skips; such requests compute the whole
                # prompt (their pages are still registered for later hits).
                if not getattr(seq, "prompt_logprobs_enabled", False):
                    self.memory_manager.pre_allocate_computed_page([seq])
                # Full/partial hit post-processing (rollback + hybrid SSM
                # snapshot restore) lives in PrefixMemoryManager.
            # Encoder-disaggregation overlap gate B: a disagg seq
            # may only prefill up to the first image span whose embedding hasn't
            # landed yet (positions are known -- gate A -- but the visual data
            # isn't visible). ``disagg_prefill_limit`` returns ``None`` for
            # monolith / non-disagg seqs (no cap) and is evaluated *after* the
            # prefix-cache pre-allocate above so cache-hit spans don't block.
            gate_limit = self.model_runner.disagg_prefill_limit(seq)
            if gate_limit is not None and gate_limit <= seq.computed_token_num:
                # Nothing prefillable this round; park and re-queue. No SSM slot
                # / page allocation so freeing stays simple if it never runs.
                if fresh:
                    defer(resource_blocked=False)
                else:
                    deferred_disagg_seqs.append(seq)
                continue
            prefill_avail = len(seq) - seq.computed_token_num
            if gate_limit is not None:
                prefill_avail = min(prefill_avail, gate_limit - seq.computed_token_num)
            # Every seq needs its per-request recurrent working slot for the
            # whole duration of the request (allocated lazily on the first
            # schedule, freed when ``model_runner.free(seq)`` is called from
            # ``process_output`` / ``check_abort_seqs`` / ``check_preempt``).
            # Idempotent: the claim above already covers a fresh request.
            if not self.memory_manager.allocate_recurrent_slot(seq):
                defer()
                continue
            # Compute may reuse already-owned pages even when no new page is
            # available. Bound only growth by the free capacity after reserve;
            # prefix pinning and recurrent allocation above can change it.
            new_pages = max(0, self.get_num_free_pages() - reserve_pages)
            capacity = (len(seq.page_table) + new_pages) * self.page_size
            prefill_avail = min(prefill_avail, max(0, capacity - seq.computed_token_num))
            if prefill_avail <= 0:
                defer()
                continue
            if prefill_avail <= prefill_token_budget:
                seq.to_compute_token_num = prefill_avail
            else:
                seq.to_compute_token_num = prefill_token_budget
            # Hybrid + prefix caching: a recurrent state can only be captured for
            # the boundary a chunk *ends* on, so land the cut on the state grid.
            # A chunk ending mid-grid caches nothing, which would make every
            # later prefix hit fail on its SSM half. Aligning down costs one
            # extra prefill step for such a prompt (same total tokens) and in
            # exchange makes its prefix reusable. It never grows a chunk and is
            # a no-op for prompts shorter than one stride.
            stride = self._ssm_snapshot_stride_tokens()
            if stride:
                end = seq.computed_token_num + seq.to_compute_token_num
                if end % stride:
                    aligned = (end // stride) * stride
                    if aligned > seq.computed_token_num:
                        seq.to_compute_token_num = aligned - seq.computed_token_num
            prefill_batched_token_nums += seq.to_compute_token_num
            prefill_token_budget -= seq.to_compute_token_num
            self.memory_manager.pre_allocate_page([seq])
            resident_work = True
            prefill_batch.append(seq)
            if seq.computed_token_num + seq.to_compute_token_num < seq.prompt_len:
                seq_new = copy_for_next_prefill_chunk(seq)
                seq_new.computed_token_num += seq_new.to_compute_token_num
                unfinish_prefill_seqs.appendleft(seq_new)

        self.seqs_to_prefill.extendleft(reversed(deferred_seqs))
        self.seqs_to_prefill.extendleft(unfinish_prefill_seqs)
        # Re-queue gate-B-blocked disagg seqs (preserving their relative order)
        # for a future round once their embeddings land.
        for seq in reversed(deferred_disagg_seqs):
            self.seqs_to_prefill.appendleft(seq)
        return prefill_batch, prefill_batched_token_nums

    def schedule_decode_batch(
        self, decode_token_budget, token_budget=None, mtp_eligible=True
    ):
        decode_batch: List[GenerationSequence] = []
        while True:
            candidates = list(self.seqs_to_decode)[:decode_token_budget]
            width = self._decode_tokens_per_seq(len(candidates), mtp_eligible=mtp_eligible)
            # Ordinary decode computes the final token already in token_ids.
            # MTP additionally writes its whole window, len(seq) + 1 + k.
            lookahead = width if width > 1 else 0
            pages_needed = sum(max(0, (len(seq) + lookahead + self.page_size - 1) // self.page_size
                                   - len(seq.page_table)) for seq in candidates)
            if self.get_num_free_pages() >= pages_needed or not self.seqs_to_decode:
                break
            # Preemption changes the candidates (a later request moves up), so
            # check the new set again.
            self.check_preempt(pages_needed)
        num_to_schedule = min(decode_token_budget, len(self.seqs_to_decode))
        if token_budget is not None and num_to_schedule > 0:
            tokens_per_seq = self._decode_tokens_per_seq(
                num_to_schedule, mtp_eligible=mtp_eligible
            )
            num_to_schedule = min(num_to_schedule, token_budget // tokens_per_seq)
        for _ in range(num_to_schedule):
            if len(self.seqs_to_decode) == 0:
                break
            seq = self.seqs_to_decode.popleft()
            seq.to_compute_token_num = 1
            decode_batch.append(seq)

        self.memory_manager.pre_allocate_page(decode_batch)
        if lookahead:
            # Claim the speculative window now, while the check above holds.
            # Left to the runner, prefill admitted later in this tick could
            # take them: re-pinning a just-preempted request's cached prefix
            # consumes pages that its preemption made free.
            self.memory_manager.pre_allocate_page_for_lengths(
                decode_batch, [len(seq) + lookahead for seq in decode_batch]
            )
        return decode_batch

    def _decode_batch_token_cost(self, decode_batch, mtp_eligible=True):
        num_decodes = len(decode_batch)
        return num_decodes * self._decode_tokens_per_seq(
            num_decodes, mtp_eligible=mtp_eligible
        )

    def chunked_prefill(self):
        num_tokens_budget = self.maxp

        # Pages to keep free for the in-flight decode batch's projected growth
        # (computed over the full running decode population before we pop any
        # of it into this tick's decode batch).
        reserve_pages = self._decode_reserve_pages()

        num_total_decode_seqs = self.get_num_decode_seqs()
        decode_token_budget = self.get_balanced_decode_token_budget(
            num_total_decode_seqs
        )
        decode_token_budget = min(decode_token_budget, num_tokens_budget)

        # split_pd prioritizes draining the prefill queue: when prefills are
        # waiting and we still hold the decode reserve, skip decode this tick.
        prefer_prefill = self.schedule_method == "split_pd" and (
            len(self.seqs_to_prefill) != 0
            and self.get_num_free_pages() >= reserve_pages
        )
        if prefer_prefill:
            decode_token_budget = 0

        decode_batch = self.schedule_decode_batch(
            decode_token_budget, token_budget=num_tokens_budget
        )
        num_tokens_budget -= self._decode_batch_token_cost(decode_batch)

        # Per-request admission accounts for pinned prefix pages as well as
        # new allocations. A global free-page cap can prevent even a full hit
        # from recomputing its tail, leaving every request waiting forever.
        prefill_row_budget = self.maxd - len(decode_batch)
        prefill_batch, prefill_batched_token_nums = self.schedule_prefill_batch(
            num_tokens_budget,
            max_seqs=prefill_row_budget,
            reserve_pages=reserve_pages,
            has_scheduled_decode=bool(decode_batch),
        )

        # Deadlock guard: in split_pd we zeroed the decode budget to favor
        # prefill, but the free headroom (free - reserve) may be too small to
        # actually admit the next waiting seq's pages. That leaves *both* halves
        # empty -> the engine emits no batch and stalls forever ("decode stuck
        # at 0" while prefill piles up). If that happens, run the decode pass we
        # skipped so running seqs keep generating (and freeing pages), which in
        # turn unblocks prefill on a later tick.
        if prefer_prefill and not prefill_batch and not decode_batch:
            fallback_budget = min(
                self.get_balanced_decode_token_budget(num_total_decode_seqs),
                self.maxp,
            )
            decode_batch = self.schedule_decode_batch(
                fallback_budget, token_budget=self.max_num_batched_tokens
            )

        self._log_batch_stats(
            num_total_decode_seqs, prefill_batched_token_nums, decode_batch
        )
        self._decay_token_ratio()
        # first decode, then prefill
        return decode_batch + prefill_batch

    def token_throttling(self):
        # Pages to keep free for the in-flight decode batch (anti-preemption).
        reserve_pages = self._decode_reserve_pages()
        prefill_token_budget = self.maxp
        if get_world_size() > 1:
            self.update_num_wait_tokens()
            free_ratio = self.memory_manager.get_memory_free()
            # Fraction of the cache held back for in-flight decode growth
            # (replaces the old static kvthresh in the ramp formula).
            reserve_ratio = min(
                0.99, reserve_pages / max(1, self.memory_manager.num_pages)
            )
            # free_ratio in [reserve_ratio,1] | prefill_ratio in [0,1]
            prefill_ratio = (free_ratio - reserve_ratio) / (1 - reserve_ratio)
            prefill_ratio = max(prefill_ratio, 0)
            prefill_token_budget = min(
                max(self.minp, round(prefill_ratio * self.maxp)), prefill_token_budget
            )
            # Use WT only when the number of waiting seqs is greater than 1
            if len(self.seqs_to_prefill) > 1:
                prefill_token_budget = min(
                    max(self.num_wait_tokens // self.iterp, self.minp),
                    prefill_token_budget,
                )
        else:
            prefill_token_budget = min(self.maxp, prefill_token_budget)

        prefill_batch, prefill_batched_token_nums = self.schedule_prefill_batch(
            prefill_token_budget,
            max_seqs=self.maxd,
            reserve_pages=reserve_pages,
        )

        num_total_decode_seqs = self.get_num_decode_seqs()
        decode_token_budget = self.get_balanced_decode_token_budget(
            num_total_decode_seqs
        )
        # Keep the combined batch within ``max_running_seqs`` rows (see
        # schedule_prefill_batch); prefill is scheduled first here, so the
        # decode half takes whatever row capacity is left.
        decode_token_budget = min(
            decode_token_budget, self.maxd - len(prefill_batch)
        )

        # Mixed MTP reserves ``1+k`` query tokens for each decode row, while the
        # prefill suffix consumes its actual chunk length.
        decode_token_capacity = max(
            self.max_num_batched_tokens - prefill_batched_token_nums, 0
        )
        decode_batch = self.schedule_decode_batch(
            decode_token_budget,
            token_budget=decode_token_capacity,
            mtp_eligible=True,
        )

        self._log_batch_stats(
            num_total_decode_seqs,
            prefill_batched_token_nums,
            decode_batch,
            num_wait_tokens=self.num_wait_tokens,
        )
        self._decay_token_ratio()
        # first decode, then prefill
        return decode_batch + prefill_batch


class OverlapScheduler(Scheduler):
    """Scheduler with deferred/finalize output processing for overlap scheduling."""

    # ``decode_cohorts`` deliberately stays at ``pp_size`` even though the
    # overlap driver keeps ``pp_size + 1`` microbatches live at the launch
    # boundary. Adding a cohort would make every dispatched batch's inputs
    # already resolved on the CPU, but decode cost is dominated by streaming
    # the stage's weights, so a microbatch of N/(pp_size+1) rows costs nearly
    # as much as one of N/pp_size: the extra cohort buys one fewer FutureMap
    # wait at the price of another full weight pass per generated token. The
    # in-flight token dependency is resolved on the GPU instead: the last
    # stage broadcasts its sampled tokens on ``feedback_stream``, and
    # ``FutureMap.wait_for_inputs`` makes the consumer's ``forward_stream``
    # wait on that slot's readiness event rather than on the CPU.

    @staticmethod
    def abort_owners(groups):
        """Index the scheduled request objects a cancellation must settle.

        ``groups`` are sequence lists ordered oldest to newest. A chunked
        prefill leaves one object per scheduled chunk
        (``copy_for_next_prefill_chunk``), so a request id can map to several
        objects; only the newest one, or a copy still waiting in a queue,
        carries its live progress. Returns ``(newest by seq_id, every object)``.
        """
        newest, objects = {}, []
        for seqs in groups:
            for seq in seqs:
                newest[seq.seq_id] = seq
                objects.append(seq)
        return newest, objects

    def requeue_abort_owners(self, newest) -> None:
        """Expose drained owners to the queue sweep that applies aborts.

        A request already waiting in a queue is swept from there; queueing an
        older chunk copy as well would retire that copy while the live one
        kept running and later released the same pages again.
        """
        queued = {seq.seq_id for seq in self.seqs_to_prefill}
        queued.update(seq.seq_id for seq in self.seqs_to_decode)
        for sid, seq in newest.items():
            if sid not in self.abort_ids:
                continue
            if getattr(seq, "_overlap_freed", False):
                # EOS/budget may have retired this owner during the drain.
                self.abort_ids.discard(sid)
                continue
            if sid in queued:
                continue
            queue = self.seqs_to_decode if seq.computed_prompt else self.seqs_to_prefill
            queue.append(seq)

    @staticmethod
    def mark_retired_copies(objects, retired_ids) -> None:
        """Latch retirement on every chunk copy, so stale rows are dropped."""
        for seq in objects:
            if seq.seq_id in retired_ids:
                seq._overlap_freed = True

    def process_output_deferred(self, future_slot_ids: list[int]):
        """Update seq state with placeholders; return metadata for later finalize."""
        if len(self.batch_running) == 0:
            return None

        schedule_seqs: List[GenerationSequence] = self.batch_running.popleft()
        self.note_launched(schedule_seqs)
        deferred_seqs = []

        for idx, seq in enumerate(schedule_seqs):
            if getattr(seq, "_overlap_freed", False):
                continue
            seq.computed_token_num += seq.to_compute_token_num
            if seq.computed_prompt:
                placeholder = -future_slot_ids[idx]
                placeholder_pos = len(seq.token_ids)
                seq.append(placeholder)
                deferred_seqs.append((idx, seq, placeholder_pos, seq._launches))
                # This pending token already exhausts the known output budget.
                # Finalize must still publish it, but no successor may consume
                # it and advance beyond the request/context limit meanwhile.
                if len(seq) - seq.raw_prompt_len >= seq.output_len:
                    continue
                if self.pp_size > 1:
                    # Fill the PP pipeline with independent microbatches before
                    # revisiting this batch. Pushing an in-flight batch back to
                    # the front makes batch N+1 immediately consume batch N's
                    # future tokens, serializing all PP stages. Rotating to
                    # the tail is sufficient here because decode is
                    # already partitioned into ``pp_size`` balanced cohorts.
                    self.seqs_to_decode.append(seq)
                else:
                    self.seqs_to_decode.appendleft(seq)

        return deferred_seqs

    def process_mtp_output_deferred(self, decode_rows: int, width: int):
        """Optimistically expose an in-flight variable-width MTP result.

        The batch layout is always ``[decode prefix | prefill suffix]``. Decode
        rows reserve ``width == 1+k`` placeholders for their accepted drafts
        plus bonus; a completed prefill reserves one for its sampled token.
        That token is emitted at finalize like any plain sample, and the GPU
        state also hands it to the successor verify as x1. Unfinished chunks
        only advance their computed count.
        """
        if not self.batch_running:
            return None
        schedule_seqs: List[GenerationSequence] = self.batch_running.popleft()
        deferred = []
        to_requeue = []
        decode_rows = int(decode_rows)
        width = int(width)
        if not 0 <= decode_rows <= len(schedule_seqs):
            raise ValueError(
                f"invalid MTP decode prefix {decode_rows}/{len(schedule_seqs)}"
            )
        if width <= 0:
            raise ValueError(f"invalid MTP decode width {width}")
        for batch_idx, seq in enumerate(schedule_seqs):
            if getattr(seq, "_overlap_freed", False):
                continue
            base_compute = seq.to_compute_token_num
            seq.computed_token_num += base_compute
            if not seq.computed_prompt:
                continue
            # A verify row emits up to ``width`` tokens (accepted drafts plus
            # the bonus); a completed prefill row emits its one sampled token.
            # Either way the last emitted token stays uncached.
            placeholder_width = width if batch_idx < decode_rows else 1
            start = len(seq.token_ids)
            seq.token_ids.extend([-1] * placeholder_width)
            seq.computed_token_num += placeholder_width - 1
            # Prefix-cache page allocation can run while these placeholders are
            # visible.  Suppress boundary registration until finalize installs
            # real accepted tokens; hashing ``-1`` would poison the cache.
            seq._mtp_async_pending = True
            deferred.append(
                _MtpDeferredRow(
                    batch_idx=batch_idx,
                    seq=seq,
                    start=start,
                    placeholder_width=placeholder_width,
                    launches=seq._launches,
                )
            )
            # Every row commits at least one token. A row whose first token
            # already exhausts the output budget retires at finalize, so it
            # must not feed an optimistic successor past its limit. A verify
            # row with more budget left may still finish early (EOS or a
            # budget cut at finalize); the successor then drops its stale row.
            if start + 1 - seq.raw_prompt_len >= seq.output_len:
                continue
            to_requeue.append(seq)
        # ``appendleft`` one-by-one would reverse the cohort every iteration,
        # turning stable async MTP into a drain/reinstall loop. Preserve the
        # scheduler's batch order so every TP column driver keeps the same GPU
        # row-to-request mapping without an extra reorder map.
        for seq in reversed(to_requeue):
            self.seqs_to_decode.appendleft(seq)
        return deferred

    def process_mtp_output_finalize(self, deferred, committed, defer_frees=None):
        """Compact optimistic MTP placeholders and emit the accepted tokens."""
        if deferred is None:
            return None
        ipc_package = IPCPackage([])
        for item in deferred:
            batch_idx = item.batch_idx
            seq = item.seq
            start = item.start
            width = item.placeholder_width
            if batch_idx >= len(committed):
                raise RuntimeError(
                    f"MTP async completion is missing batch row {batch_idx}"
                )
            row = committed[batch_idx]
            if getattr(seq, "_overlap_freed", False):
                continue
            if seq.token_ids[start : start + width] != [-1] * width:
                raise RuntimeError("MTP async placeholders were modified before finalize")
            del seq.token_ids[start : start + width]
            seq.computed_token_num -= width - 1
            seq._mtp_async_pending = False

            if not row:
                raise RuntimeError("MTP async completion committed an empty row")

            # Commit the accepted prefix in one list operation.  Calling
            # ``append``/``is_finish``/the page-boundary hook once per token is
            # disproportionately expensive at large decode batches, while the
            # stopping rule depends only on the first EOS and remaining output
            # budget.
            # An overlapped successor may already have launched when its
            # predecessor reaches the output limit. Preserve the old finalize
            # semantics in that case: commit exactly the first completed token
            # and retire the request immediately afterwards.
            remaining = max(
                1, seq.output_len - (len(seq) - seq.raw_prompt_len)
            )
            kept = output_prefix_length(
                row, remaining_tokens=remaining,
                finish_tokens=seq.finish_tokens, ignore_eos=seq.ignore_eos,
            )
            committed_tokens = [int(token) for token in row[:kept]]
            append_start = len(seq.token_ids)
            seq.token_ids.extend(committed_tokens)
            seq.computed_token_num += max(kept - 1, 0)

            # Prefix registration is a no-op away from page boundaries.  Jump
            # directly between the boundaries crossed by this accepted span.
            # Accepted drafts were verify inputs, so they are in the KV cache;
            # the bonus token is written by the next launched step.
            memory_manager = getattr(self.model_runner, "memory_manager", None)
            page_size = getattr(memory_manager, "page_size", 1)
            last = append_start + kept - 1
            successor = seq._launches > item.launches
            first_boundary = ((append_start // page_size) + 1) * page_size
            for n_tokens in range(
                first_boundary, append_start + kept + 1, page_size
            ):
                pos = n_tokens - 1
                self._register_boundary(
                    seq, pos, written=pos < last or kept < len(row) or successor
                )

            if seq.computed_prompt:
                append_output_row(ipc_package, seq, committed_tokens)

            if seq.is_finish:
                self._retire_seq(seq, ipc_package, defer_frees)
        return ipc_package if (
            ipc_package.act_schedule_ids or ipc_package.free_ids
        ) else None

    def process_output_finalize(
        self, deferred_seqs, next_tokens, logprobs=None, defer_frees=None
    ):
        """Replace placeholders with real tokens after D2H / PP token delivery.

        ``logprobs`` (when provided) is a per-batch-row list of
        ``(sampled_logprob, top_ids, top_vals)`` produced by the overlap
        worker; it is keyed by the same ``batch_idx`` as ``next_tokens`` and
        sliced per-seq to that seq's ``num_top_logprobs``.

        ``defer_frees``, when given, collects the sequences retired here whose
        pages a still-in-flight successor may be reading; the caller releases
        them at that successor's completion boundary.  Mirrors the MTP path's
        :meth:`process_mtp_output_finalize`.
        """
        if deferred_seqs is None:
            return None

        ipc_package = IPCPackage([])

        for batch_idx, seq, placeholder_pos, launches in deferred_seqs:
            if getattr(seq, "_overlap_freed", False):
                continue

            real_token = next_tokens[batch_idx]
            seq.token_ids[placeholder_pos] = real_token

            # Now that the placeholder holds the real sampled token, register
            # the prefix-cache hash for any page boundary it completed. Decode
            # boundary registration lives only here / in process_output (never
            # in pre_allocate_page) so it is always computed over real tokens.
            # The token is in the KV cache only if a later launched step
            # consumed it as input.
            self._register_boundary(
                seq, placeholder_pos, written=seq._launches > launches
            )

            if seq.computed_prompt:
                row_logprobs = None
                if logprobs is not None and seq.logprobs_enabled:
                    sampled, top_ids, top_vals = logprobs[batch_idx]
                    k = seq.num_top_logprobs
                    row_logprobs = (sampled, top_ids[:k], top_vals[:k])
                append_output_row(ipc_package, seq, real_token, logprobs=row_logprobs)

            is_eos = not seq.ignore_eos and real_token in seq.finish_tokens
            generated_len = placeholder_pos + 1 - seq.raw_prompt_len
            is_max_len = generated_len >= seq.output_len
            if seq.computed_prompt and (is_eos or is_max_len):
                self._retire_seq(seq, ipc_package, defer_frees)

        return ipc_package if (
            ipc_package.act_schedule_ids or ipc_package.free_ids
        ) else None

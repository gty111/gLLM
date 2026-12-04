"""Worker driver loops for overlap scheduling across TP and PP.

Distributed scheduler design (v2)
=================================

Pre-refactor, only rank 0 (PP=0, TP=0) ran a scheduler. Every iteration
it pickled a delta-style :class:`SchedulePayload` and pushed it over
zmq to each TP follower (and PP-other rank). Profiling showed two
expensive things on the critical path:

* ``send_pyobj`` + ``poll`` skew of ~1.7 ms between rank 0 and the TP
  followers, which inflated the *first* AR kernel of every forward to
  ~2 ms while rank 0 spun on the followers.
* ~50-200 us per-iter pickle + recv + ``apply_payload`` cost on the
  followers, even after the delta refactor.

The new design moves the scheduler onto **every PP-0 TP rank** (a
"column driver"). Each column driver:

1. Receives new front-end work (new requests, aborts, control commands)
   via :meth:`zmqComm.broadcast_input_to_tp` -- a single per-iter
   pyobj fan-out from rank 0 to its PP=0 TP peers over ipc:// zmq
   PUSH/PULL. Rank 0 sends ``None`` on the steady-state decode case
   (which the receiver pickles into ~5 bytes) so peers stay
   lock-stepped without any per-iter NCCL traffic. Steady-state cost
   is ~1-3 us / iter and stays entirely on the CPU side, freeing
   NVLink for the model's per-layer all-reduce.
2. Runs the scheduler locally with the same inputs. Determinism is the
   load-bearing invariant -- ``IDAllocator`` is FIFO-deque-backed and
   the only stochastic call (``random.randint(0, pp_size-1)``)
   collapses to ``0`` for ``pp_size == 1``, so all column drivers
   produce identical schedules / page tables / free orders.
3. Builds its own ``InputData`` and launches forward. Sampled tokens
   are still NCCL-broadcast on the TP group inside ``run_batch_async``
   (this part of the topology is unchanged), but every PP-0 TP rank
   now D2H-copies the result so its local scheduler can finalize
   independently.
4. Only rank 0 forwards the resulting ``IPCPackage`` back to the
   front-end via ``comm.send_output`` -- the others compute the same
   one and discard it.

For PP > 1 each column driver additionally pushes its delta
``SchedulePayload`` to the same-TP rank on every later stage. Activations flow
forward and sampled token tensors flow back to every stage on CUDA streams;
the worker thread never stages the dependency through CPU or ZMQ.
"""

import dataclasses
import os
import queue
import threading
from collections import deque
from dataclasses import dataclass, field

import torch

from gllm.distributed.parallel_state import (
    get_pp_size,
    is_dp_attn,
    is_first_pp_rank,
    is_last_pp_rank,
    is_output_rank,
    set_dp_forward_counts,
)
from gllm.runtime.input_data import InputData
from gllm.runtime.model_runner import OverlapModelRunner
from gllm.scheduling.scheduler import OverlapScheduler
from gllm.workers.worker import Worker, run_worker
from logger import logger



@dataclass
class _PendingMtpBatch:
    """One MTP item in gLLM's launch-current/collect-previous pipeline."""

    completion: object
    seqs: list
    decode_seqs: list = field(default_factory=list)
    deferred: object = None
    # Sequences logically retired while this batch was already in flight.
    # Their pages can be released only after this completion is ready.
    release_after: list = field(default_factory=list)
    # Logical width frozen before collecting the predecessor; physical K
    # remains the runner's capacity and is not the current placeholder count.
    verify_length: int | None = None


@dataclass
class _PendingBatch:
    """One ordinary overlap batch in flight, awaiting its sampled tokens."""

    copy_done: object
    batch_size: int
    buf_idx: int
    future_slot_ids: list
    deferred: object
    input_data: object
    is_dummy: bool
    lp_k: object
    # Sequences retired while this batch was already in flight. Their pages
    # can only be released once this batch's completion event is satisfied.
    release_after: list = field(default_factory=list)
    # Filled in by the retire helper: the sampled tokens, already
    # copied out of the pinned staging slot.
    tokens: object = None


@dataclass(frozen=True)
class _MtpBatchPlan:
    """One scheduler tick's MTP decision, independent of execution details.

    ``decode_ids`` is the only identity carried across a possible predecessor
    drain. The prefetched batch itself may be compacted after EOS/frees, so the
    launch path re-partitions surviving rows by these stable request ids.
    """

    speculate: bool = False
    decode_ids: tuple = ()

    @property
    def use_async(self) -> bool:
        return self.speculate


@dataclass(frozen=True)
class _MtpBatch:
    """A scheduled batch split once into its MTP decode/prefill regions."""

    seqs: list
    decode: list
    prefill: list


class OverlapWorker(Worker):
    """Overlap-scheduling worker with FutureMap-backed PP token feedback."""

    # Class-level defaults so a worker built directly by a test (no ``init``)
    # still walks the same code paths.
    _collect_lag = 1
    _pending_frees = ()
    _async_retire = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.model_runner, OverlapModelRunner):
            raise TypeError(
                "OverlapWorker requires OverlapModelRunner when overlap_scheduling is enabled"
            )

    def init(self):
        Worker.init(self)
        self._prefetched_input = None
        self._prefetched_payload = None
        self._gpu_pending = deque()
        self._mtp_pending = deque()
        self._async_retire = True
        self._wait_q: queue.Queue = queue.Queue()
        self._ready_q: queue.Queue = queue.Queue()
        if self._async_retire:
            self._retire_thread = threading.Thread(
                target=self._retire_loop, name="OverlapRetire", daemon=True
            )
            self._retire_thread.start()
        # Sequences retired logically but whose pages a batch already built or
        # already in flight may still read. They move to the next batch's
        # ``release_after`` when it is appended, so the release boundary is
        # always at or after the last batch that can reference them.
        self._pending_frees = []
        # How many launched batches may stay un-retired. A batch's sampled
        # tokens cannot exist until the last stage has forwarded it, i.e. one
        # full pipeline traversal after launch, so retiring at lag 1 always
        # lands on a batch that structurally cannot be ready yet. Deeper is
        # only safe because ``_collect_batch`` hands the pages of a sequence
        # retiring here to ``_pending_frees``, released at the completion
        # boundary of the next batch launched. Measured at PP=2: 1945 / 1982 /
        # 2014 / 2020 / 2023 tok/s at depth 1 / 2 / 3 / 4 / 6 -- flat from 4
        # on, and depth also delays output publication and EOS detection by
        # that many launches, so the runner settles on ``pp_size + 2``.
        self._collect_lag = self.model_runner.overlap_depth
        logger.info(
            f"overlap collect lag {self._collect_lag} "
            f"(pp {get_pp_size()}, output bufs "
            f"{self.model_runner.num_output_bufs})"
        )
        # Fixed after ``init``: DP-attention + EP needs the per-iter cross-DP
        # barrier + dummy-batch lockstep in ``run_pp0``; plain TP does not.
        self._dp = is_dp_attn()

    def _init_role_state(self):
        """Build an overlap scheduler on PP0 and mirrors on later stages."""
        Worker._init_role_state(self)
        if is_first_pp_rank():
            self.scheduler = OverlapScheduler(
                self.pp_size,
                self.model_runner,
                self.schedule_method,
            )
            self.scheduler.preemption_barrier = self._preemption_barrier

    def _preemption_barrier(self) -> bool:
        """Retire in-flight owners before cache-pressure retraction.

        Scheduling normally overlaps pending output. Resetting a victim in
        that window would turn FutureMap placeholders into prefill input or
        let MTP finalize subtract its reservation from already-reset progress.
        This boundary is used only on allocation pressure, never per batch.
        All launched readers must finish before physical cache release, even
        if the victim's own output has already been collected.
        """
        changed = bool(self._gpu_pending or self._mtp_pending or self._pending_frees)
        self._drain_pending()
        self._drain_mtp_pending()
        return changed

    def check_abort_seqs(self):
        """Settle cancelled owners before freeing or rebuilding a prefetched batch."""
        abort_ids = self.scheduler.abort_ids
        if not abort_ids:
            return Worker.check_abort_seqs(self)

        owners = {seq.seq_id: seq for seq in self._pending_frees}
        if self._prefetched_input is not None:
            owners.update((seq.seq_id, seq) for seq in self._prefetched_input.seqs)
        for batch in self._gpu_pending:
            owners.update((seq.seq_id, seq) for seq in batch.input_data.seqs)
        for batch in self._mtp_pending:
            owners.update((seq.seq_id, seq) for seq in batch.seqs)
            owners.update((seq.seq_id, seq) for seq in batch.release_after)

        settle = bool(abort_ids.intersection(owners))
        if settle:
            # Queue-only sweeps miss owners already selected for the next tick.
            # Finalize every launched reader before exposing those owners to the
            # ordinary cancellation/free path. Normal ticks never drain here.
            self._drain_pending()
            self._drain_mtp_pending()
            for sid, seq in owners.items():
                if sid not in abort_ids:
                    continue
                if getattr(seq, "_overlap_freed", False):
                    # EOS/budget may have retired this owner during the drain.
                    abort_ids.discard(sid)
                    continue
                queue = (self.scheduler.seqs_to_decode if seq.computed_prompt
                         else self.scheduler.seqs_to_prefill)
                if seq not in queue:
                    queue.append(seq)

        Worker.check_abort_seqs(self)
        if settle:
            self._refresh_prefetched_input()


    def _make_scheduled_input(self, seqs) -> InputData:
        """Build either a regular CPU view or minimal fused-MTP bookkeeping."""
        input_data = InputData(
            use_buffer=False,
            memory_manager=self.model_runner.memory_manager,
            max_seq_length=self.model_runner.model_max_length,
        )
        if self.model_runner.mtp_prep_eligible(seqs):
            # The GPU prep path owns all per-token arrays; retain only the batch
            # partition consumed by the next worker tick.
            input_data.seqs = seqs
            input_data.embedding_size = 0
            input_data.is_mtp_verify = False
            input_data.num_mtp_verify_rows = 0
            input_data.num_decodes = len(seqs)
            input_data.num_decode_tokens = len(seqs)
            input_data.num_prefills = 0
            input_data.max_query_len = 1
        else:
            input_data.cal_input(seqs)
        return input_data

    def _build_prefetched_input(self) -> None:
        """Schedule the next batch locally; no inter-TP zmq send.

        With the column-driver design every TP rank runs the same
        deterministic scheduler against the same state and builds its own
        ``InputData`` -- so there is nothing to send.
        """
        # Drain the scheduler's pending-follower-frees accumulator every
        # iter: under PP=1 there is no payload build to consume it, so the
        # list would otherwise grow unbounded as seqs hit max_len / EOS.
        # Cheap (a list = []) and keeps peak-memory predictable.
        with torch.profiler.record_function("gllm::schedule_and_cpu_prepare"):
            schedule_seqs = self.scheduler.schedule_once()
            if get_pp_size() > 1:
                payload = self._build_schedule_payload(schedule_seqs)
                if not schedule_seqs:
                    # A final free still has to reach follower stores even when
                    # no subsequent model batch exists to carry it.
                    if payload is not None and not payload.is_empty():
                        self.comm.send_schedule_payload(payload)
                    self._prefetched_payload = None
                else:
                    self._prefetched_payload = payload
            else:
                self.scheduler.consume_pending_follower_frees()
            if len(schedule_seqs) == 0:
                self._prefetched_input = None
                return
            self._prefetched_input = self._make_scheduled_input(schedule_seqs)

    def _launch_batch(self, input_data: InputData, dp_padded_size=None):
        # Pipelined input prep:
        #   * ``prepare_input_cpu`` is pure CPU work and overlaps with the
        #     previous batch's GPU forward.
        #   * ``prepare_input_gpu`` enqueues H2D + (VL) embed work behind the
        #     previous batch on ``forward_stream``. Shared input buffers require
        #     this ordering; using stream FIFO avoids redundant CUDA events.
        #   * ``run_batch_async`` appends forward+sample to the same stream.
        self.model_runner.prepare_input_cpu(input_data)
        if is_first_pp_rank() and get_pp_size() > 1:
            payload = self._prefetched_payload
            self._prefetched_payload = None
            if payload is None:
                raise RuntimeError("PP overlap batch is missing its schedule payload")
            # Multimodal m-rope positions are computed in the PP0 CPU phase and
            # piggyback on the same delta, matching the non-overlap PP path.
            ctx = self.model_runner.pending_mm_ctx
            if ctx is not None and self.model_runner.uses_mrope:
                payload = dataclasses.replace(
                    payload, mrope_positions=ctx["mrope_positions"]
                )
            self.comm.send_schedule_payload(payload)
        self.model_runner.prepare_input_gpu()
        return self.model_runner.run_batch_async(dp_padded_size=dp_padded_size)

    def _collect_batch(self, entry) -> None:
        """Wait for a batch's D2H copy and finalize its seq state.

        Every PP-0 TP rank reads its own ``_next_tokens_bufs`` slot after the
        sampled-token PP broadcast and updates local sequence state / frees pages;
        only the frontend poller (rank 0, or each DP group's ``tp_rank == 0``)
        forwards the resulting ``IPCPackage``. ``is_dummy`` batches (idle DP
        groups) and empty ``deferred`` carry no output and are skipped.
        """
        batch_size = entry.batch_size
        buf_idx = entry.buf_idx
        deferred = entry.deferred
        input_data = entry.input_data
        is_dummy = entry.is_dummy
        lp_k = entry.lp_k
        # Intermediate stages only need to join the collective and publish the
        # FutureMap readiness event. There is no CPU output to wait for, and a
        # later dependent input waits on that event itself. The last stage is
        # the producer and keeps its old completion wait before buffer reuse.
        if not is_first_pp_rank() and not is_last_pp_rank():
            return
        self._settle(entry)
        # This batch's completion is now satisfied, so pages held back for it
        # by an earlier retirement are safe to release before the allocator
        # builds the next batch.
        for seq in entry.release_after:
            self.model_runner.free(seq)
        entry.release_after.clear()
        if is_dummy or deferred is None:
            return
        tokens = entry.tokens
        # Logprobs were staged only on the output rank (== the frontend poller
        # for PP=1); other columns skip the read since their IPC is discarded.
        logprobs = None
        if lp_k is not None and self._polls_frontend():
            logprobs = self._read_logprobs(buf_idx, batch_size, lp_k)
        if get_pp_size() > 1 and self._polls_frontend():
            needs_sidecar = any(
                seq.logprobs_enabled or seq.prompt_logprobs_enabled
                for seq in input_data.seqs
            )
            if needs_sidecar:
                sidecar = self.comm.recv_tokens(block=True)
                if not (
                    isinstance(sidecar, tuple)
                    and len(sidecar) == 3
                    and sidecar[0] == "overlap_logprobs"
                ):
                    raise RuntimeError(f"invalid PP overlap logprobs sidecar: {sidecar!r}")
                logprobs = sidecar[1]
                prompt_logprobs = sidecar[2]
                if prompt_logprobs:
                    by_id = {seq.seq_id: seq for seq in input_data.seqs}
                    for seq_id, values in prompt_logprobs.items():
                        seq = by_id.get(seq_id)
                        if seq is not None:
                            seq.prompt_logprobs_data = values
        # A sequence retiring here may still occupy rows of batches that are
        # in flight -- or of the batch the driver has already scheduled but
        # not yet launched. Both keep reading its pages, and the already-built
        # batch cannot simply be compacted: its schedule payload has been
        # derived for the follower stages, and a shorter batch than the
        # payload describes deadlocks the PP collectives. So retire it
        # logically now (``process_output_deferred`` skips ``_overlap_freed``
        # rows, so no extra token is ever emitted for it) and hand the pages
        # to ``_pending_frees``, which the next launched batch adopts.
        ipc_package = self.scheduler.process_output_finalize(
            deferred, tokens, logprobs, defer_frees=self._pending_frees
        )
        if ipc_package is not None and self._polls_frontend():
            self.comm.send_output(ipc_package)

    def _read_logprobs(self, buf_idx: int, batch_size: int, lp_k: int):
        """Materialize this batch's staged logprobs as a per-row Python list.

        Returns a list of ``(sampled_logprob, top_ids, top_vals)`` indexed by
        the batch (== schedule) position, which ``process_output_finalize``
        keys into by ``batch_idx``.
        """
        mr = self.model_runner
        sampled = mr.lp_sampled_bufs[buf_idx][:batch_size].tolist()
        if lp_k > 0:
            ids = mr.lp_topid_bufs[buf_idx][:batch_size, :lp_k].tolist()
            vals = mr.lp_topval_bufs[buf_idx][:batch_size, :lp_k].tolist()
        else:
            ids = [[] for _ in range(batch_size)]
            vals = [[] for _ in range(batch_size)]
        return [(sampled[i], ids[i], vals[i]) for i in range(batch_size)]

    def _settle(self, entry: "_PendingBatch") -> None:
        """Block until ``entry``'s tokens are on the CPU, then hand them over.

        Ordinarily the retire helper has already done this concurrently with
        the driver's launch work, and this is a no-op.
        """
        if entry.tokens is not None or entry.is_dummy:
            return
        entry.copy_done.synchronize()
        if entry.deferred is not None:
            entry.tokens = self.model_runner.next_tokens_bufs[entry.buf_idx][
                : entry.batch_size
            ].tolist()

    def _retire_loop(self) -> None:
        """Drain launched batches' completion events off the driver thread.

        Blocking on the driver looks harmless (milliseconds of slack per
        iteration on average) but the block is not spread evenly. Only the
        wait and the D2H read move; the scheduler finalize stays on the
        driver, because every column driver must run it in the same order.
        """
        armed = False
        while True:
            entry = self._wait_q.get()
            if entry is None:
                return
            if not armed:
                # A new thread does not inherit the main thread's CUDA context,
                # so it needs the device set -- but only once real work shows
                # up. Doing it at thread start races the main thread's CUDA
                # graph capture and fails it with ``cudaErrorIllegalState``;
                # the first batch cannot arrive until capture is long done.
                torch.cuda.set_device(self.model_runner.forward_stream.device)
                armed = True
            try:
                self._settle(entry)
            except Exception:  # pragma: no cover - surfaced on the driver
                logger.exception("overlap retire helper failed")
            self._ready_q.put(entry)

    def _adopt_pending_frees(self, batch: "_PendingBatch") -> None:
        """Make ``batch``'s completion the release boundary for pending frees."""
        if self._pending_frees:
            batch.release_after.extend(self._pending_frees)
            self._pending_frees.clear()

    def _take_oldest(self) -> "_PendingBatch":
        """Pop the oldest in-flight batch, settled by the helper if enabled.

        The helper is a single thread draining a FIFO, so what comes back is
        always the head of ``_gpu_pending``.
        """
        if not self._async_retire:
            return self._gpu_pending.popleft()
        entry = self._ready_q.get()
        if entry is not self._gpu_pending[0]:
            raise RuntimeError("overlap retire helper returned out of order")
        return self._gpu_pending.popleft()

    def _retire_pending(self) -> None:
        """Retire batches beyond the collect lag, oldest first.

        Blocking here does gate the launch rate -- the driver waits on batch k
        before it may issue k + depth. Removing the gate was measured to make
        throughput *worse* (2036.7 -> 2012.7 tok/s): the GPU is not starved
        during those stalls, so letting the driver run further ahead only
        costs more in-flight input staging. The gate stays.
        """
        while len(self._gpu_pending) > self._collect_lag:
            self._collect_batch(self._take_oldest())

    def _ready_for_memory_cmd(self) -> bool:
        """Idle scheduler *and* no batch still in flight on the GPU."""
        if not super()._ready_for_memory_cmd():
            return False
        if self._mtp_pending:
            self._drain_mtp_pending()
        self._drain_pending()
        return self._prefetched_input is None and not self._gpu_pending

    def _drain_pending(self) -> None:
        while self._gpu_pending:
            self._collect_batch(self._take_oldest())
        # Nothing is in flight and nothing is scheduled, so no row can still
        # be reading these pages; releasing them here keeps a drained pipeline
        # from stranding capacity until the next launch.
        for seq in self._pending_frees:
            self.model_runner.free(seq)
        self._pending_frees.clear()

    def _collect_mtp_batch(
        self,
        pending: _PendingMtpBatch,
        *,
        materialize_state: bool,
        defer_frees_to=None,
    ) -> None:
        """Collect an MTP item after its successor has optionally launched."""
        completion = pending.completion
        observed = bool(getattr(completion, "confidence_rows", ()))
        try:
            committed = self.model_runner.finalize_mtp_async(
                completion,
                pending.decode_seqs,
                materialize_state=materialize_state,
                materialize_seqs=pending.seqs,
            )
            output_ids = getattr(completion, "output_seq_ids", ())
            if output_ids and tuple(s.seq_id for s in pending.seqs) != output_ids:
                raise RuntimeError("MTP async completion no longer matches mixed batch")

            # These pages were protected because this just-completed batch still
            # referenced them. Its completion event is now satisfied, so physical
            # release is safe before the allocator builds another batch.
            for seq in pending.release_after:
                self.model_runner.free(seq)
            pending.release_after.clear()

            ipc_package = self.scheduler.process_mtp_output_finalize(
                pending.deferred,
                committed,
                defer_frees=defer_frees_to,
            )
            if ipc_package is not None and self._polls_frontend():
                self.comm.send_output(ipc_package)
            if observed:
                # A normal return from runner finalize is not an output commit.
                # Use the actual deferred rows after Scheduler retirement, and
                # exclude an abort already received while its drain is running.
                abort_ids = getattr(self.scheduler, "abort_ids", ())
                decode = pending.decode_seqs
                committed_seqs = [
                    item.seq for item in pending.deferred or ()
                    if 0 <= item.batch_idx < len(decode)
                    and decode[item.batch_idx] is item.seq
                    and not getattr(item.seq, "_overlap_freed", False)
                    and item.seq.seq_id not in abort_ids
                ]
                completion.publish_confidence(committed_seqs=committed_seqs)
        except BaseException:
            if observed:
                completion.discard_confidence()
            raise

    def _drain_mtp_pending(self) -> None:
        """Drain MTP and materialize only the newest GPU state to the CPU."""
        while self._mtp_pending:
            pending = self._mtp_pending.popleft()
            self._collect_mtp_batch(
                pending,
                materialize_state=not self._mtp_pending,
            )

    def _filter_prefetched_freed(self, schedule_seqs):
        """Drop rows retired by the predecessor after this batch was scheduled."""
        if not any(getattr(s, "_overlap_freed", False) for s in schedule_seqs):
            return schedule_seqs
        kept = [s for s in schedule_seqs if not getattr(s, "_overlap_freed", False)]
        if self.scheduler.batch_running and self.scheduler.batch_running[-1] is schedule_seqs:
            if kept:
                self.scheduler.batch_running[-1] = kept
            else:
                # ``schedule_once`` uses the number of in-flight batches as a
                # hard PP-capacity gate. Leaving ``[]`` behind consumes that
                # slot forever (especially visible at pp_size=1), so later
                # requests can be admitted but never scheduled.
                self.scheduler.batch_running.pop()
        return kept

    def _refresh_prefetched_input(self) -> None:
        """Rebuild prefetched inputs after completion or cancellation."""
        if self._prefetched_input is None:
            return
        seqs = self._filter_prefetched_freed(self._prefetched_input.seqs)
        self._prefetched_input = self._make_scheduled_input(seqs) if seqs else None
        if get_pp_size() > 1:
            # The builder has already consumed the unsent registration/page
            # deltas. Preserve them while removing retired rows and replacing
            # token placeholders materialized by the drain.
            payload = self._prefetched_payload
            by_id = {seq.seq_id: seq for seq in seqs}
            frees = payload.frees + self.scheduler.consume_pending_follower_frees()
            for sid in frees:
                self.payload_builder.forget(sid)
            payload = dataclasses.replace(
                payload,
                registers=[reg for reg in payload.registers if reg.seq_id in by_id],
                updates=[
                    dataclasses.replace(
                        update,
                        computed_token_num=by_id[update.seq_id].computed_token_num,
                        to_compute_token_num=by_id[update.seq_id].to_compute_token_num,
                        to_compute_tokens=list(by_id[update.seq_id][
                            by_id[update.seq_id].computed_token_num:
                            by_id[update.seq_id].seq_len
                        ]),
                    )
                    for update in payload.updates if update.seq_id in by_id
                ],
                frees=frees,
            )
            self._prefetched_payload = payload if seqs else None
            if not seqs and not payload.is_empty():
                self.comm.send_schedule_payload(payload)

    def _mtp_decode_prefix(self, input_data) -> list:
        """Return the legal leading decode partition, or an empty list.

        This is the single structural gate for pure and mixed MTP. Performance
        policy (batch-size crossover) remains in ``mtp_begin_iter``; execution
        policy (sync vs async) remains in :class:`_MtpBatchPlan`.
        """
        if (
            not self.model_runner.mtp_enabled
            or self._dp
            or get_pp_size() > 1
            or input_data is None
            or not input_data.seqs
            or not OverlapModelRunner.mtp_sampling_compatible(input_data.seqs)
        ):
            return []
        num_prefills = int(getattr(input_data, "num_prefills", 0))
        if num_prefills == 0:
            return (
                list(input_data.seqs)
                if input_data.seqs[-1].computed_prompt
                else []
            )
        nd = int(getattr(input_data, "num_decodes", 0))
        decode = list(input_data.seqs[:nd])
        return decode if decode and all(s.computed_prompt for s in decode) else []

    def _plan_mtp_batch(self) -> _MtpBatchPlan:
        """Classify the prefetched tick and cache one speculation decision."""
        decode = self._mtp_decode_prefix(self._prefetched_input)
        speculate = self.model_runner.mtp_begin_iter(
            len(decode) if decode else None, seqs=decode,
        )
        if not speculate:
            return _MtpBatchPlan()
        return _MtpBatchPlan(
            speculate=True,
            decode_ids=tuple(s.seq_id for s in decode),
        )

    def _partition_mtp_batch(self, seqs, decode_ids) -> _MtpBatch:
        """Apply the plan's stable request identities to a surviving batch."""
        decode_ids = set(decode_ids)
        decode = [seq for seq in seqs if seq.seq_id in decode_ids]
        prefill = [seq for seq in seqs if seq.seq_id not in decode_ids]
        # Keep the scheduler-owned list identity: if a predecessor retires a
        # row, _filter_prefetched_freed must compact batch_running in place with
        # the same row layout used by deferred completion indices.
        return _MtpBatch(seqs=seqs, decode=decode, prefill=prefill)

    def _take_mtp_batch(self, plan: _MtpBatchPlan) -> _MtpBatch:
        """Consume and compact the current prefetched MTP batch."""
        prefetched = self._prefetched_input
        if prefetched is None:
            return _MtpBatch([], [], [])
        schedule_seqs = prefetched.seqs
        self._prefetched_input = None
        schedule_seqs = self._filter_prefetched_freed(schedule_seqs)
        return self._partition_mtp_batch(schedule_seqs, plan.decode_ids)

    def _launch_mtp_step(self, batch: _MtpBatch, *, asynchronous, verify_length=None):
        """Enqueue one step; explicit positive L is pure asynchronous DSpark."""
        if verify_length is not None and (
            not asynchronous or batch.prefill or not batch.decode
            or len(batch.seqs) != len(batch.decode)
            or type(verify_length) is not int
            or verify_length not in {1, min(3, self.model_runner.speculative_num_draft_tokens),
                                     self.model_runner.speculative_num_draft_tokens}
        ):
            raise ValueError("explicit Verify length requires a pure asynchronous decode batch")
        default_stream = torch.cuda.current_stream()
        forward_stream = self.model_runner.forward_stream
        with torch.cuda.stream(forward_stream):
            forward_stream.wait_stream(default_stream)
            if batch.prefill:
                result = self.model_runner.step_once_mtp_mixed(
                    batch.decode,
                    batch.prefill,
                    async_publish=asynchronous,
                )
            elif asynchronous:
                if verify_length is None:
                    self.model_runner.prepare_input_mtp(batch.decode)
                    result = self.model_runner.step_once_mtp_async()
                else:
                    result = self.model_runner._dspark_step_async_prefix(
                        batch.decode, verify_length=verify_length)
            else:
                if self.model_runner.mtp_prep_eligible(batch.decode):
                    self.model_runner.prepare_input_mtp(batch.decode)
                else:
                    self.model_runner.prepare_input(batch.decode)
                result = self.model_runner.step_once()
        return result, default_stream, forward_stream

    def _run_mtp(self, plan: _MtpBatchPlan) -> None:
        """Execute one planned MTP state transition.

        Common lifecycle lives here: settle the ordinary overlap queue, choose
        whether GPU MTP state may remain in flight, compact stale rows, then
        hand the same ``(schedule, decode, prefill)`` partition to one of two
        commit policies. The launch itself is shared by both policies.
        """
        self._drain_pending()
        asynchronous = plan.use_async
        if not asynchronous:
            self._drain_mtp_pending()
            self._refresh_prefetched_input()
        if self._prefetched_input is None:
            self._build_prefetched_input()
            return

        batch = self._take_mtp_batch(plan)
        if not batch.seqs:
            if asynchronous:
                self._drain_mtp_pending()
            self._build_prefetched_input()
            return
        if not batch.decode:
            if asynchronous:
                self._drain_mtp_pending()
            # Every decode row retired under the prefetched batch, but its
            # prefill suffix is still real scheduled work. Let the ordinary
            # overlap path consume it next tick.
            self._prefetched_input = self._make_scheduled_input(batch.prefill)
            return

        if asynchronous:
            self._launch_mtp_async_batch(batch)
        else:
            self._commit_mtp_sync(batch)

    def _commit_mtp_sync(self, batch: _MtpBatch) -> None:
        """Launch and immediately commit a non-overlappable MTP step."""
        # A fused MTP step runs no decode forward, so building the decode
        # batch's per-token input arrays here would be immediately overwritten
        # by the draft/verify prep inside ``_mtp_decode``. Skip straight to the
        # batch bookkeeping when the fused fast path is guaranteed to be taken.
        # MTP graphs are captured on ``OverlapModelRunner.forward_stream`` (see
        # its ``capture_graph`` override), so replay and every metadata/state
        # update feeding that replay must run on the same stream; running this
        # step on the caller's default stream would violate the capture/replay
        # stream contract and race SSM block zero/free operations against the
        # next verify (silent GDN state drift, illegal memory accesses).
        next_tokens, default_stream, forward_stream = self._launch_mtp_step(
            batch, asynchronous=False
        )
        # ``process_output`` may immediately free/zero accepted sequences on
        # the default stream. Make that work wait for the verify/state commit.
        default_stream.wait_stream(forward_stream)
        if next_tokens is not None:
            self.scheduler.add_next_tokens(next_tokens, self.model_runner.last_logprobs)
            ipc_package = self.scheduler.process_output()
            if ipc_package is not None and self._polls_frontend():
                self.comm.send_output(ipc_package)
        # Build the next iter AFTER finalize so any max_len/eos seqs are freed.
        self._build_prefetched_input()

    def run_other(self):
        """Receive, launch and retire batches on a non-first PP stage."""
        self.recv_schedule_payload()
        launched = False
        if self.schedule_queue:
            launched = True
            input_data = self.schedule_queue.popleft()
            self._apply_ssm_restores(input_data.seqs)
            copy_done, batch_size, future_slot_ids, buf_idx, lp_k = (
                self._launch_batch(input_data)
            )
            if is_output_rank() and get_pp_size() > 1 and any(
                seq.logprobs_enabled or seq.prompt_logprobs_enabled
                for seq in input_data.seqs
            ):
                # Generation logprobs are copied asynchronously by the runner;
                # prompt logprobs already materialize on CPU.  This optional
                # sidecar preserves the OpenAI logprobs contract without putting
                # the ordinary token dependency back on the CPU path.
                copy_done.synchronize()
                logprobs = (
                    self._read_logprobs(buf_idx, batch_size, lp_k)
                    if lp_k is not None
                    else None
                )
                self.comm.send_tokens(
                    (
                        "overlap_logprobs",
                        logprobs,
                        self.model_runner.last_prompt_logprobs,
                    )
                )
            batch = _PendingBatch(
                copy_done,
                batch_size,
                buf_idx,
                future_slot_ids,
                None,
                input_data,
                False,
                lp_k,
            )
            self._adopt_pending_frees(batch)
            self._gpu_pending.append(batch)
            if self._async_retire:
                self._wait_q.put(batch)
        if not launched:
            # Nothing arrived to keep the pipeline moving: retire everything so
            # the driver's feedback receives are posted and buffers recycle.
            self._drain_pending()
        else:
            self._retire_pending()

    def _commit_dspark_verify_zero(self, batch, *, decision=None, selection=None):
        """Transition through the original drain and ordinary output boundary.

        This is a deliberate L=0 transition, not a new per-positive-L drain.
        Drain may retire scheduled rows: discard an invalidated score rather
        than applying it to a different cohort or reselecting fresh history.
        """
        if batch.prefill or not batch.decode or len(batch.seqs) != len(batch.decode):
            raise ValueError("Overlap L=0 requires a pure Decode batch")
        runner = self.model_runner
        runner._check_dspark_overlap_zero(batch.decode)
        self._drain_pending()
        self._drain_mtp_pending()
        seqs = self._filter_prefetched_freed(batch.seqs)
        if not seqs:
            runner._dspark_verify_overlap_state = None
            runner._dspark_verify_overlap_last_decision = None
            self._build_prefetched_input()
            return
        batch = self._partition_mtp_batch(seqs, {seq.seq_id for seq in batch.decode})
        if selection is not None and not runner._dspark_verify_overlap_selection_matches(
            selection, batch.decode
        ):
            runner._dspark_verify_overlap_state = None
            runner._dspark_verify_overlap_last_decision = None
            if batch.decode:
                self._launch_mtp_async_batch(
                    batch, verify_length=runner.speculative_num_draft_tokens)
            else:
                self._prefetched_input = self._make_scheduled_input(batch.prefill)
            return
        default_stream = torch.cuda.current_stream()
        forward_stream = runner.forward_stream
        with torch.cuda.stream(forward_stream):
            forward_stream.wait_stream(default_stream)
            tokens = runner._dspark_step_overlap_zero(batch.decode)
        # Scheduler can free/zero state on the default stream after commit.
        default_stream.wait_stream(forward_stream)
        if tokens is None:
            raise RuntimeError("ordinary DSpark Decode did not produce output")
        self.scheduler.add_next_tokens(tokens, runner.last_logprobs)
        package = self.scheduler.process_output()
        if package is not None and self._polls_frontend():
            self.comm.send_output(package)
        self._build_prefetched_input()
        if selection is not None:
            runner._commit_dspark_verify_overlap(decision, selection, batch.decode)
        else:
            runner._dspark_verify_overlap_state = None
            runner._dspark_verify_overlap_last_decision = None

    def _launch_mtp_async_batch(self, batch: _MtpBatch, *, verify_length=None) -> None:
        """Launch one batch with gLLM's launch-current/collect-previous cadence.

        The successor consumes GPU-resident relay/context/acceptance state. CPU
        placeholder compaction and user output for N happen only after N+1 has
        been enqueued, exactly like the ordinary FutureMap overlap pipeline.
        """
        # Select before launching N+1 or collecting N. Only already committed
        # records are available here; the in-flight predecessor is never read
        # to make the decision. Explicit callers bypass the optional policy.
        selection = decision = None
        policy_on = getattr(self.model_runner, "_dspark_verify_overlap_config", None) is not None
        if policy_on and verify_length is None:
            if batch.prefill or not batch.decode or len(batch.seqs) != len(batch.decode):
                self.model_runner._dspark_verify_overlap_configuration()
                self.model_runner._dspark_verify_overlap_state = None
                self.model_runner._dspark_verify_overlap_last_decision = None
            else:
                decision, selection = self.model_runner._select_dspark_verify_overlap(
                    batch.decode, pending=bool(self._mtp_pending))
                verify_length = decision.verify_length
        if type(verify_length) is int and verify_length == 0:
            self._commit_dspark_verify_zero(batch, decision=decision, selection=selection)
            return
        # None retains the fixed-width route. A selected/explicit positive L
        # stays frozen across the original drain/rebuild.
        if verify_length is not None and (
            type(verify_length) is not int
            or verify_length not in {1, min(3, self.model_runner.speculative_num_draft_tokens),
                                     self.model_runner.speculative_num_draft_tokens}
            or batch.prefill or not batch.decode or len(batch.seqs) != len(batch.decode)
        ):
            raise ValueError("explicit Verify length requires a pure asynchronous decode batch")
        decode_ids = {seq.seq_id for seq in batch.decode}

        prev = self._mtp_pending[0] if self._mtp_pending else None
        can_chain = bool(
            prev is not None and (
                self.model_runner.mtp_async_can_chain(batch.decode) if verify_length is None
                else self.model_runner._dspark_async_prefix_can_chain(
                    batch.decode, verify_length=verify_length)
            )
        )
        if prev is not None and not can_chain:
            # Membership/order changes are explicit drain boundaries. The batch
            # was already selected optimistically, but after compaction its row
            # set remains legal; rebuild only its input view below.
            self._drain_mtp_pending()
            seqs = self._filter_prefetched_freed(batch.seqs)
            if not seqs:
                if selection is not None:
                    self.model_runner._dspark_verify_overlap_state = None
                    self.model_runner._dspark_verify_overlap_last_decision = None
                self._build_prefetched_input()
                return
            batch = self._partition_mtp_batch(seqs, decode_ids)
            if not batch.decode:
                if selection is not None:
                    self.model_runner._dspark_verify_overlap_state = None
                    self.model_runner._dspark_verify_overlap_last_decision = None
                self._prefetched_input = self._make_scheduled_input(batch.prefill)
                return
            if selection is not None and not self.model_runner._dspark_verify_overlap_selection_matches(
                selection, batch.decode
            ):
                # The measured/scored cohort no longer exists. Do not reselect
                # using freshly drained history under a different cost mode.
                verify_length = self.model_runner.speculative_num_draft_tokens
                selection = decision = None
                self.model_runner._dspark_verify_overlap_state = None
                self.model_runner._dspark_verify_overlap_last_decision = None

        default_stream = torch.cuda.current_stream()
        forward_stream = self.model_runner.forward_stream
        with torch.cuda.stream(forward_stream):
            forward_stream.wait_stream(default_stream)
            if can_chain:
                self.model_runner.mtp_async_remap(batch.decode)
        with torch.profiler.record_function("gllm::mtp_launch_current"):
            completion, _, _ = self._launch_mtp_step(
                batch, asynchronous=True,
                **({} if verify_length is None else {"verify_length": verify_length}),
            )
        length = getattr(completion, "verify_length", None)
        if length is None:
            # Legacy manually constructed completion callers use fixed K.
            length = self.model_runner.speculative_num_draft_tokens
        if (type(length) is not int or not 1 <= length <= self.model_runner.speculative_num_draft_tokens
                or (verify_length is not None and length != verify_length)):
            raise ValueError("async MTP launch requires a positive frozen Verify length")
        current = _PendingMtpBatch(
            completion=completion,
            seqs=batch.seqs,
            decode_seqs=batch.decode,
            verify_length=length,
        )

        # The launch above is the overlap boundary. Now collect N while N+1 is
        # executing. Finalize before reserving N+1's placeholders so compacting
        # N cannot invalidate absolute positions owned by N+1.
        if prev is not None and can_chain:
            assert self._mtp_pending.popleft() is prev
            with torch.profiler.record_function("gllm::mtp_collect_previous"):
                self._collect_mtp_batch(
                    prev,
                    materialize_state=False,
                    defer_frees_to=current.release_after,
                )

        current.deferred = self.scheduler.process_mtp_output_deferred(
            decode_rows=len(batch.decode),
            width=1 + current.verify_length,
        )
        self._mtp_pending.append(current)

        # CPU scheduling/page allocation for the next tick overlaps the current
        # target verify and its async completion copy.
        self._build_prefetched_input()
        if selection is not None:
            self.model_runner._commit_dspark_verify_overlap(decision, selection, batch.decode)
        elif policy_on and verify_length is not None:
            # A successful explicit override must not leave an older dynamic
            # hold counter describing a shape that was not just executed.
            self.model_runner._dspark_verify_overlap_state = None
            self.model_runner._dspark_verify_overlap_last_decision = None

    def run_pp0(self):
        """Per-iter loop run by every PP-0 TP rank.

        Ordering is launch-first, collect-later -- but every TP rank executes
        it independently. Determinism + identical inputs keeps every rank's
        queue / future-map / scheduler in lockstep without any inter-TP zmq
        traffic on the critical path.

        DP-attention + EP (``self._dp``) wraps the same launch->collect pipeline
        in a per-iter cross-DP barrier (a tiny ``dp_all_gather_meta``
        all-gather) so the world stays lockstep through the MoE collectives:

        * every group agrees whether *anyone* has work (else nobody launches --
          a lone MoE collective would hang -- and the pipeline drains);
        * every group agrees whether the whole world can take the CUDA-graph
          path this step (only when *all* groups are pure decode / idle) and on
          the common bucket, so the captured global MoE batch matches;
        * an idle group rides along with a 1-token dummy so its MoE collective
          still joins; its sampled token is discarded.

        The agreed counts are published via ``set_dp_forward_counts`` right
        before dispatch (consumed synchronously as the eager forward is enqueued,
        or baked at capture time for graphs), so they never race the in-flight
        batch.
        """
        # ``recv_ipc_package`` also drives the disagg coordinator (TP0) and
        # applies its fanned-out ADMIT / EMB_READY events on every column.
        self.recv_ipc_package()
        self.check_abort_seqs()

        # Bootstrap on the first iter, otherwise this is a no-op
        # (the previous iter's tail already built next-iter's input).
        if self._prefetched_input is None:
            self._build_prefetched_input()

        # One plan owns the pure/mixed and sync/async decision for this tick.
        # DP+EP and batch-size crossover policy are encapsulated by the planner;
        # execution below only dispatches the selected state transition.
        mtp_plan = self._plan_mtp_batch()
        if self._mtp_pending and not mtp_plan.speculate:
            # Mixed/prefill/plain-decode metadata is CPU-derived, so leaving a
            # stable MTP cohort first materializes its newest GPU checkpoint and
            # compacts the optimistic token placeholders before rebuilding
            # ordinary input.
            self._drain_mtp_pending()
            self._refresh_prefetched_input()
            if self._prefetched_input is None:
                self._build_prefetched_input()
                return
            mtp_plan = self._plan_mtp_batch()
        if mtp_plan.speculate:
            self._run_mtp(mtp_plan)
            return

        input_data = self._prefetched_input
        is_dummy = False
        dp_padded_size = None

        if self._dp:
            # Cross-DP barrier: agree on who runs + the graph decision.
            if input_data is not None:
                real_ntok = int(input_data.tokens_cpu.shape[0])
                is_decode = bool(input_data.seqs[-1].computed_prompt)
            else:
                real_ntok = 0
                is_decode = True  # idle groups don't veto the graph path
            barrier = self._dp_forward_barrier(real_ntok, is_decode)
            if barrier is None:
                # Nobody has work: skip the forward in unison, drain the pipe.
                self._drain_pending()
                return
            counts_to_publish, dp_padded_size = barrier
            if input_data is None:
                input_data = self._build_dummy_input(1)
                is_dummy = True
            set_dp_forward_counts(counts_to_publish)

        if input_data is not None:
            # Keep the InputData alive in ``_gpu_pending`` until the batch
            # finishes -- ``forward_stream`` may still be DMA'ing from its CPU
            # tensors before executing the model.
            self._prefetched_input = None
            try:
                copy_done, batch_size, future_slot_ids, buf_idx, lp_k = (
                    self._launch_batch(input_data, dp_padded_size=dp_padded_size)
                )
            finally:
                if self._dp:
                    set_dp_forward_counts(None)
            deferred = (
                None
                if is_dummy
                else self.scheduler.process_output_deferred(future_slot_ids)
            )
            batch = _PendingBatch(
                copy_done,
                batch_size,
                buf_idx,
                future_slot_ids,
                deferred,
                input_data,
                is_dummy,
                lp_k,
            )
            self._adopt_pending_frees(batch)
            self._gpu_pending.append(batch)
            if self._async_retire:
                self._wait_q.put(batch)

        if input_data is None:
            # No new work to keep the pipeline moving: retire everything so
            # finished rows are published and their pages released.
            self._drain_pending()
        else:
            self._retire_pending()

        # Build the next iter AFTER finalize so any max_len/eos seqs from this
        # iter are already freed when we reschedule. Moving it ahead of the
        # retire measured neutral (+0.08%) and needs the batch to survive a
        # row being retired under it, so it is not worth the coupling.
        self._build_prefetched_input()


# The two worker classes share the per-iter loop contract (``init`` then
# ``run_pp0`` / ``run_other`` dispatched on ``pp_rank``), so a single entry
# point in :mod:`gllm.workers.worker` serves both. Kept under its historical
# name for ``gllm.engine.llm``'s import.
run_overlap_worker = run_worker

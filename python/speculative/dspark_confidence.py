"""Opt-in, bounded host observations for DSpark drafting.

The runner owns this observer. It never selects verify width or changes p, q,
acceptance, publication or scheduling. Asynchronous records use the existing
completion ring and become history only after normal Worker/Scheduler commit.
Synchronous Graph observation needs its own output-commit wiring.
"""
from collections import deque
from dataclasses import dataclass, replace
import math
import time
import weakref


def _verify_length(k, length):
    """Resolve the verified prefix, independently of the K proposal columns."""
    length = k if length is None else length
    if type(k) is not int or k < 1 or type(length) is not int or not 1 <= length <= k:
        raise ValueError("observation verify length must be in [1, K]")
    return length


@dataclass(frozen=True)
class DSparkConfidenceRecord:
    request_identity: tuple
    cache_epoch: int
    round_id: int
    anchor_pos: int
    anchor_token: int
    candidates: tuple
    confidence_logits: tuple
    accepted_drafts: int
    bonus_token: int
    sampling_signature: tuple
    previous_round_id: int | None
    started_ns: int
    completed_ns: int
    remaining_tokens: int
    finish_tokens: tuple
    ignore_eos: bool
    finite: bool
    history_round_id_at_launch: int | None = None
    history_age_rounds: int | None = None
    execution_signature: tuple = ()
    published_ns: int | None = None
    continuity_start_round_id: int | None = None
    history_pairing_status: str = "unavailable"
    # None only preserves old manually constructed records. Producers record L.
    verify_length: int | None = None
    # Decode decisions count ordinary L=0 steps; round_id counts only Drafts.
    decision_step: int | None = None
    history_source_step: int | None = None
    history_age_steps: int | None = None

    @property
    def candidate_indices(self) -> tuple:
        return tuple(range(len(self.candidates)))

    @property
    def prefix_labels(self) -> tuple:
        length = _verify_length(len(self.candidates), self.verify_length)
        return tuple(
            int(j < self.accepted_drafts) if j < length else None
            for j in self.candidate_indices
        )

    @property
    def conditional_labels(self) -> tuple:
        length = _verify_length(len(self.candidates), self.verify_length)
        return tuple(
            int(j < self.accepted_drafts)
            if j < length and j <= self.accepted_drafts else None
            for j in self.candidate_indices
        )


@dataclass
class _RequestState:
    owner: object
    instance: int
    round_id: int = 0
    lifecycle: int = 0
    active: bool = True
    latest: DSparkConfidenceRecord | None = None
    decision_step: int = 0


@dataclass
class _ObservationRow:
    state: _RequestState
    lifecycle: int
    request_identity: tuple
    cache_epoch: int
    round_id: int
    anchor_pos: int | None
    anchor_token: int | None
    sampling_signature: tuple
    previous_round_id: int | None
    started_ns: int
    remaining_tokens: int | None
    finish_tokens: tuple
    ignore_eos: bool
    consumed: bool = False
    output_end: int | None = None
    history: DSparkConfidenceRecord | None = None
    execution_signature: tuple = ()
    observer: object = None
    verify_length: int | None = None
    decision_step: int | None = None


@dataclass
class DSparkConfidenceBatch:
    """Detached CPU observations awaiting normal Worker/Scheduler commit.

    The batch shares the original weak request tickets, never pinned views or
    GPU buffers. Transport slot release and history publication are independent.
    """

    owner: object
    rows: tuple
    records: tuple
    finalized: bool = False


class DSparkConfidenceObserver:
    """One worker-lifetime observation sink; disabled unless explicitly attached.

    run_id must identify this worker lifetime. Records contain host values,
    never GenerationSequence or GPU tensor owners. Weak references retain the
    round identity across cache release/recompute without retaining requests.
    """

    def __init__(self, run_id: str, *, capacity: int = 1024) -> None:
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("run_id must identify the worker lifetime")
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.run_id = run_id
        self.capacity = capacity
        self.records = deque()
        self.dropped_records = 0
        self.stale_records = 0
        self.invalid_records = 0
        self._states = {}
        self._next_instance = 0

    @staticmethod
    def check_runner(runner, *, mixed=False, gpu_anchor=False) -> None:
        config = runner.config
        if (
            not getattr(runner, "dspark_enabled", False)
            or getattr(runner, "_dspark_drafter", None) is None
            or config.overlap_scheduling
            or not config.disable_cuda_graph
            or config.piecewise_cuda_graph is not False
            or getattr(runner, "_mtp_async_publish", False)
            or getattr(runner, "_piecewise_runner", None) is not None
            or getattr(runner, "_mtp_verify_graph", False)
            or getattr(runner, "_dspark_draft_graphs", None)
            or getattr(runner, "_dspark_sampled_graphs", None)
            or mixed or gpu_anchor
        ):
            raise ValueError("DSpark confidence observation requires strict synchronous Eager")

    def check_async_runner(self, runner, seqs, *, gpu_anchor=False) -> None:
        """Accept only startup-prepared asynchronous DSpark observation.

        This does not enable synchronous Graph observation. Validation uses
        tensor metadata/host identities only and happens before RNG or forward.
        """
        scores = getattr(runner, "_dspark_confidence_scratch", None)
        positions = getattr(runner, "_dspark_confidence_positions", None)
        state = getattr(runner, "_mtp_async_state", None)
        k = runner.speculative_num_draft_tokens
        n = len(seqs)
        if (
            not getattr(runner, "dspark_enabled", False)
            or getattr(runner, "_dspark_drafter", None) is None
            or not getattr(runner, "_mtp_async_publish", False)
            or not getattr(runner, "_dspark_confidence_startup_frozen", False)
            or getattr(runner, "_dspark_confidence_startup_observer", None) is not self
            or scores is None or positions is None or state is None
            or not n or k < 1
            or len({id(seq) for seq in seqs}) != n
            or len({seq.seq_id for seq in seqs}) != n
            or any(getattr(seq, "_overlap_freed", False) for seq in seqs)
        ):
            raise ValueError("async confidence requires prepared startup and unique live decode rows")
        weight = runner._dspark_drafter.draft.confidence_head.proj.weight
        if (
            scores.shape != (state.max_batch_size, k)
            or positions.shape != (state.max_batch_size,)
            or n > state.max_batch_size or state.k != k
            or state._confidence_device is None
            or scores.dtype != weight.dtype or state._confidence_dtype != weight.dtype
            or positions.dtype != state.context_lens.dtype
            or scores.device != weight.device or positions.device != scores.device
            or state.context_lens.device != scores.device
        ):
            raise ValueError("async confidence storage does not match the draft")
        if gpu_anchor and (
            not state.matches([seq.seq_id for seq in seqs])
            or getattr(runner, "_mtp_gpu_prep", None) is None
            or not getattr(runner, "_mtp_gpu_prep_on", False)
        ):
            raise ValueError("async confidence GPU anchors require the matching GPU-prep cohort")

    def _state(self, seq):
        key = id(seq)
        state = self._states.get(key)
        if state is None or state.owner() is not seq:
            def expired(owner):
                current = self._states.get(key)
                if current is not None and current.owner is owner:
                    self._states.pop(key, None)
            self._next_instance += 1
            state = _RequestState(weakref.ref(seq, expired), self._next_instance)
            self._states[key] = state
        return state

    @property
    def active_requests(self) -> int:
        return sum(state.active for state in self._states.values())

    def forget(self, seq) -> None:
        """Invalidate history/tickets on release, including preemption.

        Release alone cannot distinguish retirement from recomputation; keep
        only the weak identity and round counter until this object dies.
        """
        state = self._states.get(id(seq))
        if state is not None and state.owner() is seq:
            state.latest = None
            state.active = False
            state.lifecycle += 1

    def verify_snapshot(self, seqs):
        """Read identities, next Decode steps and committed history, without mutation.

        Unknown, released or replaced owners have no policy snapshot. Reading
        must not create a request, revive a lifecycle or consume an output.
        A record is detached host data; validity is checked for the current
        batch's sampling signature and prediction age by the policy adapter.
        """
        snapshots = []
        for seq in seqs:
            state = self._states.get(id(seq))
            if state is None or state.owner() is not seq or not state.active:
                return None
            snapshots.append((
                (self.run_id, seq.seq_id, state.instance),
                state.decision_step + 1, state.latest,
            ))
        return tuple(snapshots)

    def advance_plain_decode(self, seqs) -> None:
        """Count a successful ordinary Decode without refreshing confidence.

        The synchronous caller invokes this once per actual completed launch,
        not per read or publication. No Draft round, score, timestamp or latest
        record is manufactured. Released identities retain only weak counters.
        """
        seqs = tuple(seqs)
        if (not seqs or len({id(seq) for seq in seqs}) != len(seqs)
                or len({seq.seq_id for seq in seqs}) != len(seqs)
                or any(getattr(seq, "_overlap_freed", False) for seq in seqs)):
            raise ValueError("plain decode requires unique live requests")
        for seq in seqs:
            state = self._state(seq)
            state.decision_step += 1
            state.active = True

    @staticmethod
    def _decision_age(row):
        previous = row.history
        source = previous.decision_step if previous is not None else None
        return dict(
            decision_step=row.decision_step, history_source_step=source,
            history_age_steps=(row.decision_step - source
                               if source is not None and row.decision_step is not None else None),
        )

    def begin(self, seqs, positions, anchors, k, *, sampled, sparse, verify_length=None):
        length = _verify_length(k, verify_length)
        if len(seqs) != len(positions) or len(seqs) != len(anchors) or k < 1:
            raise ValueError("observation rows must match the actual draft batch")
        # Match decode dispatch: entirely greedy batches use unscaled logits.
        # In sampled batches the gate is shared, including any greedy peers.
        temperature_gate = sampled and any(
            seq.temperature > 1e-5 and abs(seq.temperature - 1.0) > 1e-5 for seq in seqs
        )
        started = time.perf_counter_ns()
        rows = []
        for seq, position, anchor in zip(seqs, positions, anchors):
            state = self._state(seq)
            epoch = seq._cache_epoch
            signature = (
                seq.temperature, seq.top_k, seq.top_p, seq.repetition_penalty,
                sampled, sparse, temperature_gate, k,
            )
            previous = state.latest
            continuous = (
                state.active and previous is not None
                and previous.finite and previous.cache_epoch == epoch
                and previous.sampling_signature == signature
                and position == previous.anchor_pos + 1 + previous.accepted_drafts
            )
            state.round_id += 1
            state.decision_step += 1
            state.active = True
            rows.append(_ObservationRow(
                state, state.lifecycle, (self.run_id, seq.seq_id, state.instance),
                epoch, state.round_id, int(position), int(anchor), signature,
                previous.round_id if continuous else None, started,
                max(0, seq.output_len - (len(seq.token_ids) - seq.raw_prompt_len)),
                tuple(seq.finish_tokens), seq.ignore_eos,
                verify_length=length, decision_step=state.decision_step,
                history=previous if continuous else None,
            ))
        return rows

    def complete(self, rows, scores, accepted, candidates, bonus) -> None:
        """Pair raw acceptance with this launch before EOS/budget publication.

        The caller already owns synchronous host acceptance. No tensor reads,
        RNG operations, scheduling, or output truncation occur in this sink.
        """
        if any(row.observer is not None for row in rows):
            raise ValueError("async confidence requires deferred publication")
        if not all(len(values) == len(rows) for values in (scores, accepted, candidates, bonus)):
            raise ValueError("confidence completion batch mismatch")
        if any(row.consumed for row in rows):
            raise RuntimeError("confidence observation completed twice")
        for row, values, count, proposed in zip(rows, scores, accepted, candidates):
            k = row.sampling_signature[-1]
            length = _verify_length(k, row.verify_length)
            if (len(values) != k or len(proposed) != k
                    or type(count) is not int or not 0 <= count <= length):
                raise ValueError("confidence completion position/acceptance mismatch")
        completed = time.perf_counter_ns()
        for row, values, count, proposed, token in zip(rows, scores, accepted, candidates, bonus):
            row.consumed = True
            state, seq = row.state, row.state.owner()
            if (seq is None or not state.active or state.lifecycle != row.lifecycle
                    or seq._cache_epoch != row.cache_epoch):
                self.stale_records += 1
                continue
            raw = tuple(float(value) for value in values)
            finite = all(math.isfinite(value) for value in raw)
            record = DSparkConfidenceRecord(
                row.request_identity, row.cache_epoch, row.round_id,
                row.anchor_pos, row.anchor_token, tuple(int(x) for x in proposed),
                raw, int(count), int(token), row.sampling_signature,
                row.previous_round_id, row.started_ns, completed,
                row.remaining_tokens, row.finish_tokens, row.ignore_eos, finite,
                verify_length=_verify_length(row.sampling_signature[-1], row.verify_length),
                **self._decision_age(row),
            )
            if not finite:
                self.invalid_records += 1
                state.latest = None
            elif state.latest is None or record.round_id > state.latest.round_id:
                state.latest = record
            if len(self.records) == self.capacity:
                self.records.popleft()
                self.dropped_records += 1
            self.records.append(record)

    def drain(self) -> list:
        records = list(self.records)
        self.records.clear()
        return records

    def begin_async(
        self, seqs, k, *, sampled, sparse, execution_signature, verify_length=None,
    ):
        """Reserve identities/history without reading GPU anchors or results.

        Only an actual Draft launch may call this. The caller later supplies
        the authoritative GPU positions; optimistic scheduler lengths are not
        used to establish anchor positions or remaining output budgets.
        """
        length = _verify_length(k, verify_length)
        if (
            not seqs or type(k) is not int or k < 1
            or len({id(seq) for seq in seqs}) != len(seqs)
            or len({seq.seq_id for seq in seqs}) != len(seqs)
            or not isinstance(execution_signature, tuple) or not execution_signature
            or not all(type(value) in (str, int, bool, type(None))
                       for value in execution_signature)
        ):
            raise ValueError("async observation requires unique rows and a frozen execution signature")
        if any(getattr(seq, "_overlap_freed", False) for seq in seqs):
            raise ValueError("cannot observe a retired request")
        gate = sampled and any(seq.temperature > 1e-5 and abs(seq.temperature - 1.0) > 1e-5
                   for seq in seqs)
        started, rows = time.perf_counter_ns(), []
        for seq in seqs:
            state = self._state(seq)
            signature = (
                seq.temperature, seq.top_k, seq.top_p, seq.repetition_penalty,
                sampled, sparse, gate, k,
            )
            previous = state.latest
            if not (
                state.active and previous is not None and previous.finite
                and previous.published_ns is not None
                and previous.cache_epoch == seq._cache_epoch
                and previous.sampling_signature == signature
            ):
                previous = None
            state.round_id += 1
            state.decision_step += 1
            state.active = True
            rows.append(_ObservationRow(
                state, state.lifecycle, (self.run_id, seq.seq_id, state.instance),
                seq._cache_epoch, state.round_id, None, None, signature,
                previous.round_id if previous is not None else None, started,
                None, tuple(seq.finish_tokens), seq.ignore_eos,
                output_end=seq.raw_prompt_len + seq.output_len,
                history=previous, execution_signature=execution_signature,
                observer=self, verify_length=length, decision_step=state.decision_step,
            ))
        return tuple(rows)

    @staticmethod
    def _async_history_pairing(row, position, finite):
        """Certify a frozen launch history through contiguous committed rounds.

        The existing latest record is the commit frontier. One scalar chain
        start per record suffices; no extra history cache or GPU state is kept.
        Bucket/reordering changes remain execution metadata, not identity gaps.
        """
        if not finite:
            return row.round_id, None, "nonfinite"
        frontier = row.state.latest
        continuous = (
            frontier is not None and frontier.finite
            and frontier.published_ns is not None
            and frontier.request_identity == row.request_identity
            and frontier.cache_epoch == row.cache_epoch
            and frontier.sampling_signature == row.sampling_signature
            and frontier.round_id + 1 == row.round_id
            and position == frontier.anchor_pos + 1 + frontier.accepted_drafts
        )
        start = (
            (frontier.continuity_start_round_id or frontier.round_id)
            if continuous else row.round_id
        )
        previous = row.history
        if previous is None:
            return start, None, "no_launch_history"
        if frontier is not None and frontier.round_id >= row.round_id:
            return start, None, "out_of_order"
        paired = (
            continuous and start <= previous.round_id < row.round_id
            and previous.request_identity == row.request_identity
            and previous.cache_epoch == row.cache_epoch
            and previous.sampling_signature == row.sampling_signature
            and previous.published_ns is not None
            and previous.published_ns <= row.started_ns
        )
        return start, previous.round_id if paired else None, "continuous" if paired else "gap"

    def materialize_async(
        self, rows, positions, anchors, scores, accepted, candidates, bonus,
        *, host_materialized_ns,
    ):
        """Build detached records; neither append records nor publish history.

        host_materialized_ns is the completion's first successful CPU read,
        not a GPU completion timestamp. The completion must cache this batch
        rather than rematerializing it when structured output reads early.
        """
        if not rows or any(row.observer is not self or row.output_end is None for row in rows):
            raise ValueError("async rows do not belong to this observer")
        if any(row.consumed for row in rows):
            raise RuntimeError("confidence observation materialized twice")
        if not all(len(values) == len(rows) for values in
                   (positions, anchors, scores, accepted, candidates, bonus)):
            raise ValueError("confidence completion batch mismatch")
        if type(host_materialized_ns) is not int or any(
            host_materialized_ns < row.started_ns for row in rows
        ):
            raise ValueError("invalid host materialization time")
        records = []
        for row, position, anchor, values, count, proposed, token in zip(
            rows, positions, anchors, scores, accepted, candidates, bonus
        ):
            k = row.sampling_signature[-1]
            length = _verify_length(k, row.verify_length)
            if (
                len(values) != k or len(proposed) != k
                or type(count) is not int or not 0 <= count <= length
                or type(position) is not int or position < 0
            ):
                raise ValueError("confidence completion position/acceptance mismatch")
            raw = tuple(float(value) for value in values)
            finite = all(math.isfinite(value) for value in raw)
            start, previous_round, pairing_status = self._async_history_pairing(row, position, finite)
            records.append(DSparkConfidenceRecord(
                row.request_identity, row.cache_epoch, row.round_id,
                position, int(anchor), tuple(int(value) for value in proposed),
                raw, count, int(token), row.sampling_signature,
                previous_round,
                row.started_ns, host_materialized_ns,
                max(0, row.output_end - position - 1),
                row.finish_tokens, row.ignore_eos,
                finite,
                history_round_id_at_launch=row.previous_round_id,
                history_age_rounds=(
                    row.round_id - row.previous_round_id
                    if row.previous_round_id is not None else None
                ),
                execution_signature=row.execution_signature,
                continuity_start_round_id=start,
                history_pairing_status=pairing_status,
                verify_length=length, **self._decision_age(row),
            ))
        # No ticket is consumed until the complete host payload validates.
        for row in rows:
            row.consumed = True
        return DSparkConfidenceBatch(self, tuple(rows), tuple(records))

    def _check_async_batch(self, batch):
        if batch.owner is not self:
            raise ValueError("confidence batch belongs to a different observer")
        if batch.finalized:
            raise RuntimeError("confidence batch finalized twice")

    def publish_async(self, batch, *, committed_seqs):
        """Publish once, only after the caller's normal output commit succeeds.

        committed_seqs must contain only successfully committed request objects.
        Skipped/retired/invalidated rows never become history. This method does
        not commit tokens, release a completion slot, or change GPU state.
        """
        self._check_async_batch(batch)
        committed = {id(seq) for seq in committed_seqs}
        if len(committed) != len(committed_seqs) or not committed.issubset({
            id(row.state.owner()) for row in batch.rows if row.state.owner() is not None
        }):
            raise ValueError("committed requests do not match the observation batch")
        batch.finalized = True
        published = []
        now = time.perf_counter_ns()
        for row, record in zip(batch.rows, batch.records):
            state, seq = row.state, row.state.owner()
            if (
                seq is None or id(seq) not in committed or not state.active
                or state.lifecycle != row.lifecycle or seq._cache_epoch != row.cache_epoch
                or getattr(seq, "_overlap_freed", False)
            ):
                self.stale_records += 1
                continue
            if record.finite:
                # Commit may follow materialization by other completed rows.
                # Revalidate against the actual frontier; never rewrite which
                # history was available when this Draft launched.
                start, previous_round, status = self._async_history_pairing(
                    row, record.anchor_pos, record.finite,
                )
                record = replace(
                    record, published_ns=now, previous_round_id=previous_round,
                    continuity_start_round_id=start, history_pairing_status=status,
                )
                if state.latest is None or record.round_id > state.latest.round_id:
                    state.latest = record
                published.append(record)
            else:
                self.invalid_records += 1
                if state.latest is None or record.round_id > state.latest.round_id:
                    state.latest = None
            if len(self.records) == self.capacity:
                self.records.popleft()
                self.dropped_records += 1
            self.records.append(record)
        return tuple(published)

    def discard_async(self, batch) -> None:
        """Consume a failed/aborted host batch without publishing any history."""
        self._check_async_batch(batch)
        batch.finalized = True
        self.stale_records += len(batch.rows)

    def discard_async_rows(self, rows) -> None:
        """Discard unmaterialized tickets after a failed/aborted finalize."""
        if any(row.observer is not self for row in rows):
            raise ValueError("async rows do not belong to this observer")
        for row in rows:
            if not row.consumed:
                row.consumed = True
                self.stale_records += 1

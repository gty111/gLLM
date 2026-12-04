"""Host-only DSpark verify-length selection; no execution or history mutation.

Conditional probabilities are supplied by an explicitly versioned predictor,
not inferred here from raw confidence logits. Cost keys identify the measured
profile, execution mode, physical bucket, context class and logical batch size.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class DSparkVerifyHistory:
    request_identity: tuple
    cache_epoch: int
    sampling_signature: tuple
    source_step: int
    published_ns: int | None
    conditional_probs: tuple
    prediction_version: str
    prediction_age: int


@dataclass(frozen=True)
class DSparkVerifyRequest:
    request_identity: tuple
    cache_epoch: int
    sampling_signature: tuple
    decision_step: int
    remaining_tokens: int


@dataclass(frozen=True)
class DSparkVerifyCost:
    service_ms: float
    switch_ms: float


@dataclass(frozen=True)
class DSparkVerifyDecision:
    verify_length: int
    reason: str
    # (request_identity, source_step, age), frozen at decision time.
    history_sources: tuple = ()
    # (L, expected batch output, effective cost in ms, output per ms).
    scores: tuple = ()


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _finite(value, minimum=0, *, positive=False):
    return (
        type(value) in (int, float) and math.isfinite(value)
        and (value > minimum if positive else value >= minimum)
    )


def choose_dspark_verify_length(
    requests, histories, costs, *, k, current_length, allowed_lengths,
    cost_key, prediction_version, launch_ns, max_history_age, supported_ages,
    expected_hold_steps, held_steps, min_hold_steps, switch_gain, mixed=False,
):
    """Select one L for a pure decode batch without reads, waits or commits.

    histories is keyed by worker/request/instance identity. Each probability
    vector is a caller-supplied prediction for prediction_age, not raw logits
    stored at commit. Changing age requires a newly mapped snapshot. costs is keyed by
    (cost_key, L), where cost_key is
    (profile_version, execution_mode, physical_bucket, context_class, batch_size).
    Callers must keep that key scoped to the measured model/device/dependencies.
    A cost's switch_ms is the incremental transition from *current_length*;
    staying in the same shape always costs zero extra.

    decision_step advances on every real decode launch, including L=0, unlike
    the observer's draft round_id. This function never advances either counter.
    K must remain a legal fallback; runtime eligibility is checked by the caller.
    Invalid runtime evidence returns fixed K. Invalid policy settings raise
    before selection. No probabilities or timing defaults are invented here.
    """
    if not _integer(k, 1) or not _integer(current_length) or current_length > k:
        raise ValueError("invalid maximum/current verify length")
    allowed = tuple(allowed_lengths)
    candidates = tuple(sorted({0, 1, min(3, k), k}.intersection(allowed)))
    if (
        not allowed or any(not _integer(n) or n > k for n in allowed)
        or k not in allowed
        or not _integer(launch_ns) or not _integer(max_history_age, 1)
        or not _integer(expected_hold_steps, 1)
        or not _integer(held_steps) or not _integer(min_hold_steps)
        or not _finite(switch_gain)
        or not isinstance(prediction_version, str) or not prediction_version
        or not supported_ages
        or any(not _integer(age, 1) or age > max_history_age for age in supported_ages)
    ):
        raise ValueError("invalid verify policy settings")
    requests = tuple(requests)
    if not requests:
        raise ValueError("verify selection requires a nonempty batch")
    identities = [r.request_identity for r in requests]
    if len(set(identities)) != len(identities):
        raise ValueError("duplicate request identity")
    if any(
        not r.request_identity or not _integer(r.cache_epoch)
        or not _integer(r.decision_step, 1)
        or not _integer(r.remaining_tokens, 1) for r in requests
    ):
        raise ValueError("invalid request snapshot")

    def fallback(reason):
        return DSparkVerifyDecision(k, reason)

    if mixed:
        return fallback("mixed_prefill_decode")
    if current_length not in candidates:
        return fallback("current_shape_unavailable")
    sources, probabilities = [], []
    for request in requests:
        history = histories.get(request.request_identity)
        if history is None:
            return fallback("missing_history")
        if (
            history.request_identity != request.request_identity
            or history.cache_epoch != request.cache_epoch
            or history.sampling_signature != request.sampling_signature
        ):
            return fallback("history_identity_changed")
        if (
            not _integer(history.source_step, 1)
            or history.source_step >= request.decision_step
            or not _integer(history.published_ns)
            or history.published_ns > launch_ns
        ):
            return fallback("history_not_available")
        age = request.decision_step - history.source_step
        if age > max_history_age:
            return fallback("history_expired")
        if age not in supported_ages:
            return fallback("history_age_unsupported")
        if type(history.prediction_age) is not int or history.prediction_age != age:
            return fallback("prediction_age_changed")
        if history.prediction_version != prediction_version:
            return fallback("prediction_version_changed")
        probs = history.conditional_probs
        if len(probs) != k or any(not _finite(p) or p > 1 for p in probs):
            return fallback("invalid_prediction")
        probabilities.append(probs)
        sources.append((request.request_identity, history.source_step, age))
    if (
        not isinstance(cost_key, tuple) or len(cost_key) != 5
        or not all(isinstance(v, str) and v for v in (cost_key[0], cost_key[1], cost_key[3]))
        or not _integer(cost_key[2], len(requests))
        or type(cost_key[4]) is not int or cost_key[4] != len(requests)
    ):
        return fallback("cost_context_mismatch")

    # Sum per-request survival products; averaging probabilities first would
    # invent interactions between independent requests in the same batch.
    expected = [float(len(requests))] * (k + 1)
    for probs in probabilities:
        survival, accepted = 1., 0.
        for j, prob in enumerate(probs, 1):
            survival *= prob
            accepted += survival
            expected[j] += accepted
    scores = []
    horizon = min(
        expected_hold_steps, *(r.remaining_tokens for r in requests),
        *(max_history_age - age + 1 for _, _, age in sources),
    )
    for length in candidates:
        cost = costs.get((cost_key, length))
        if cost is None:
            return fallback("missing_cost")
        if not _finite(cost.service_ms, positive=True) or not _finite(cost.switch_ms):
            return fallback("invalid_cost")
        effective = cost.service_ms + (cost.switch_ms / horizon if length != current_length else 0.)
        if not math.isfinite(effective):
            return fallback("invalid_cost")
        score = expected[length] / effective
        if not math.isfinite(score):
            return fallback("invalid_cost")
        scores.append((length, expected[length], effective, score))
    best = max(scores, key=lambda row: (row[3], row[0] == current_length, -row[0]))
    current = next(row for row in scores if row[0] == current_length)
    reason = "best_score"
    if best[0] != current_length:
        if held_steps < min_hold_steps:
            best, reason = current, "minimum_hold"
        elif best[3] <= current[3] * (1. + switch_gain):
            best, reason = current, "switch_gain"
    else:
        reason = "keep_current"
    return DSparkVerifyDecision(best[0], reason, tuple(sources), tuple(scores))


@dataclass(frozen=True)
class DSparkVerifyPolicy:
    """Explicit predictor/cost configuration, never a learned or default policy.

    predictor(record, decode_age) returns K conditional probabilities, or None
    when its registered domain is not applicable. Records carry verify_length
    and censored labels. LookupError denotes missing calibration; unexpected
    predictor errors propagate before any execution. Costs must come from a
    frozen profile for this model/device/dependency configuration, K, sampling
    settings and greedy/sparse/dense path. The context-class key is supplied
    from that registered profile; this adapter does not measure or learn costs.
    """
    predictor: object
    prediction_version: str
    costs: object
    cost_profile_version: str
    max_history_age: int
    supported_ages: tuple
    expected_hold_steps: int
    min_hold_steps: int
    switch_gain: float

    def __post_init__(self):
        if (
            (self.predictor is not None and not callable(self.predictor))
            or (self.costs is not None and not isinstance(self.costs, Mapping))
            or not isinstance(self.prediction_version, str) or not self.prediction_version
            or not isinstance(self.cost_profile_version, str) or not self.cost_profile_version
            or not _integer(self.max_history_age, 1)
            or not isinstance(self.supported_ages, tuple) or not self.supported_ages
            or any(not _integer(age, 1) or age > self.max_history_age for age in self.supported_ages)
            or not _integer(self.expected_hold_steps, 1)
            or not _integer(self.min_hold_steps)
            or not _finite(self.switch_gain)
        ):
            raise ValueError("invalid explicit DSpark verify policy")



@dataclass(frozen=True)
class DSparkVerifyEagerConfig:
    """Explicit startup-only research configuration for synchronous Eager.

    context_class(seqs) returns the class registered with the supplied cost
    profile, or None outside its measured domain. It must use CPU metadata
    only; it must not drain, read device values, train a predictor or mutate
    requests. No calibration, context classification or costs are invented.
    """
    policy: DSparkVerifyPolicy
    context_class: object

    def __post_init__(self):
        if not isinstance(self.policy, DSparkVerifyPolicy) or not callable(self.context_class):
            raise ValueError("explicit Eager policy and context classifier required")

@dataclass(frozen=True)
class DSparkVerifyGraphConfig:
    """Startup-only synchronous Target Graph policy with registered costs.

    The context callback follows DSparkVerifyEagerConfig's host-only contract.
    Positive lengths come from the separately frozen capture set. This config
    defaults to eager Draft. Opt-in draft_graph captures its existing full-K
    greedy/sparse replay; dense sampling keeps the eager Draft fallback.
    Cost modes distinguish these actual paths. L=0 requires the same ordinary
    and Verify bucket. This config does not enable Overlap.
    """
    policy: DSparkVerifyPolicy
    context_class: object

    draft_graph: bool = False

    def __post_init__(self):
        if (not isinstance(self.policy, DSparkVerifyPolicy) or not callable(self.context_class)
                or type(self.draft_graph) is not bool):
            raise ValueError("explicit Graph policy and context classifier required")



@dataclass(frozen=True)
class DSparkVerifyOverlapConfig:
    """Startup-only Overlap research policy, with explicit ordinary fallback.

    Start/chain/drain costs remain separate. Optional L=0 reuses synchronous
    ordinary Decode after the original safe drain; its service_ms must include
    that drain and ordinary sampling/commit. Do not also charge the same drain
    in switch_ms. No costs are created here. Default remains positive L only.
    """
    policy: DSparkVerifyPolicy
    context_class: object
    allow_zero: bool = False

    def __post_init__(self):
        if (not isinstance(self.policy, DSparkVerifyPolicy) or not callable(self.context_class)
                or type(self.allow_zero) is not bool):
            raise ValueError("explicit Overlap policy and context classifier required")


def choose_dspark_verify_from_history(
    observer, seqs, *, policy, k, sampled, sparse, cost_key, current_length,
    held_steps, launch_ns, execution_mode="eager", allowed_lengths=None,
):
    """Build immutable selector inputs from the latest committed CPU records.

    Eager has no padding: physical bucket equals logical batch size. Graph
    callers supply their actual common replay bucket and executable lengths;
    missing shapes must be excluded before this adapter. The caller supplies
    the measured context-class key; profile ID, mode and shape must match. This adapter never fills missing evidence with
    synthetic probabilities, drains a queue or writes an Observer state.
    """
    if (not _integer(k, 1) or not _integer(current_length)
            or current_length > k or not _integer(held_steps) or not _integer(launch_ns)):
        raise ValueError("invalid Eager verify decision inputs")
    if execution_mode not in (
        "eager", "graph", "graph_draft",
        "overlap_graph_start", "overlap_graph_drain",
        "overlap_graph_draft_start", "overlap_graph_draft_chain", "overlap_graph_draft_drain",
    ):
        raise ValueError("unsupported verify execution mode")
    allowed = tuple(sorted({0, 1, min(3, k), k})) if allowed_lengths is None else tuple(allowed_lengths)
    if (not allowed or any(type(n) is not int or n not in {0, 1, min(3, k), k} for n in allowed)
            or k not in allowed or len(set(allowed)) != len(allowed)):
        raise ValueError("invalid executable verify lengths")
    seqs = tuple(seqs)
    if not seqs or len({id(s) for s in seqs}) != len(seqs) or len({s.seq_id for s in seqs}) != len(seqs):
        raise ValueError("verify selection requires unique requests")
    def fixed(reason):
        return DSparkVerifyDecision(k, reason)
    if policy is None:
        return fixed("policy_disabled")
    if not isinstance(policy, DSparkVerifyPolicy):
        raise ValueError("explicit DSparkVerifyPolicy required")
    if policy.predictor is None:
        return fixed("prediction_unavailable")
    if policy.costs is None:
        return fixed("cost_unavailable")
    if (
        not isinstance(cost_key, tuple) or len(cost_key) != 5
        or cost_key[0] != policy.cost_profile_version or cost_key[1] != execution_mode
        or type(cost_key[2]) is not int or cost_key[2] < len(seqs)
        or (execution_mode == "eager" and cost_key[2] != len(seqs))
        or not isinstance(cost_key[3], str) or not cost_key[3]
        or type(cost_key[4]) is not int or cost_key[4] != len(seqs)
    ):
        return fixed("cost_context_mismatch")
    if observer is None:
        return fixed("missing_history")
    snapshots = observer.verify_snapshot(seqs)
    if snapshots is None:
        return fixed("missing_history")
    gate = sampled and any(s.temperature > 1e-5 and abs(s.temperature - 1.) > 1e-5 for s in seqs)
    requests, available, histories = [], [], {}
    for seq, (identity, step, record) in zip(seqs, snapshots):
        signature = (seq.temperature, seq.top_k, seq.top_p, seq.repetition_penalty,
                     sampled, sparse, gate, k)
        remaining = seq.raw_prompt_len + seq.output_len - len(seq.token_ids)
        if remaining < 1:
            return fixed("remaining_budget_exhausted")
        requests.append(DSparkVerifyRequest(identity, seq._cache_epoch, signature, step, remaining))
        if record is None:
            return fixed("missing_history")
        if (record.request_identity != identity or record.cache_epoch != seq._cache_epoch
                or record.sampling_signature != signature):
            return fixed("history_identity_changed")
        observed_length = k if record.verify_length is None else record.verify_length
        if (
            not record.finite or len(record.confidence_logits) != k or len(record.candidates) != k
            or not all(type(v) in (int, float) and math.isfinite(v) for v in record.confidence_logits)
            or not _integer(observed_length, 1) or observed_length > k
            or not _integer(record.accepted_drafts) or record.accepted_drafts > observed_length
            or not _integer(record.published_ns) or record.published_ns > launch_ns
            or not _integer(record.decision_step, 1) or record.decision_step >= step
        ):
            return fixed("history_not_available")
        age = step - record.decision_step
        if age > policy.max_history_age:
            return fixed("history_expired")
        if age not in policy.supported_ages:
            return fixed("history_age_unsupported")
        available.append((identity, record, age))
    # Reject the whole cohort before invoking any predictor. A late invalid row
    # or missing cost must not cause unnecessary partial prediction work.
    horizon = min(
        policy.expected_hold_steps, *(r.remaining_tokens for r in requests),
        *(policy.max_history_age - age + 1 for _, _, age in available),
    )
    for length in sorted(set(allowed)):
        cost = policy.costs.get((cost_key, length))
        if cost is None:
            return fixed("missing_cost")
        if (
            not isinstance(cost, DSparkVerifyCost)
            or not _finite(cost.service_ms, positive=True) or not _finite(cost.switch_ms)
            or not math.isfinite(cost.service_ms + (
                cost.switch_ms / horizon if length != current_length else 0.
            ))
        ):
            return fixed("invalid_cost")
    for identity, record, age in available:
        try:
            probabilities = policy.predictor(record, age)
        except LookupError:
            return fixed("prediction_unavailable")
        if probabilities is None:
            return fixed("prediction_unavailable")
        try:
            probabilities = tuple(probabilities)
        except TypeError:
            return fixed("invalid_prediction")
        histories[identity] = DSparkVerifyHistory(
            identity, record.cache_epoch, record.sampling_signature, record.decision_step,
            record.published_ns, probabilities, policy.prediction_version, age,
        )
    return choose_dspark_verify_length(
        requests, histories, policy.costs, k=k, current_length=current_length,
        allowed_lengths=allowed, cost_key=cost_key,
        prediction_version=policy.prediction_version, launch_ns=launch_ns,
        max_history_age=policy.max_history_age, supported_ages=policy.supported_ages,
        expected_hold_steps=policy.expected_hold_steps, held_steps=held_steps,
        min_hold_steps=policy.min_hold_steps, switch_gain=policy.switch_gain,
    )


@dataclass(frozen=True)
class DSparkVerifyCalibration:
    """Explicit age/position affine-sigmoid mapping, never fitted online.

    Each age owns K (scale, bias) pairs. This representation does not assert
    that the supplied mapping predicts acceptance or passed a quality screen.
    """
    rows: tuple

    def __call__(self, record, age):
        coefficients = next((pairs for value, pairs in self.rows if value == age), None)
        if coefficients is None:
            raise LookupError("unregistered Confidence history age")
        if len(record.confidence_logits) != len(coefficients):
            return None
        values = []
        for raw, (scale, bias) in zip(record.confidence_logits, coefficients):
            if not _finite(raw, -math.inf):
                return None
            value = scale * raw + bias
            # Both branches remain finite at saturated logits; do not clip
            # ordinary or proposal logits to make this prediction stable.
            values.append(1. / (1. + math.exp(-value)) if value >= 0
                          else math.exp(value) / (1. + math.exp(value)))
        return tuple(values)


@dataclass(frozen=True)
class DSparkVerifyProfile:
    """Worker-local frozen profile, loaded once before runtime execution.

    EngineConfig will carry only a path, not this object's read-only map.
    Context bounds describe a measured prompt class and maximum context. The
    CPU context may include Overlap placeholders, so it is used only as a
    conservative upper bound, never as the actual device position.
    """
    execution_signature: tuple
    speculative_num_draft_tokens: int
    sampling_signature: tuple
    contexts: tuple
    policy: DSparkVerifyPolicy

    @property
    def graph_lengths(self):
        k = self.speculative_num_draft_tokens
        return tuple(sorted({1, min(3, k), k}))

    def context_class(self, seqs):
        if not seqs:
            return None
        selected = None
        for seq in seqs:
            signature = (seq.temperature, seq.top_k, seq.top_p, seq.repetition_penalty)
            if signature != self.sampling_signature:
                return None
            prompt, context = seq.raw_prompt_len, len(seq.token_ids) - 1
            if not _integer(prompt, 1) or context < prompt - 1:
                return None
            name = next((name for name, lower, upper, limit in self.contexts
                         if lower <= prompt <= upper and context <= limit), None)
            if name is None or (selected is not None and name != selected):
                return None
            selected = name
        return selected


def load_dspark_verify_profile(path, *, speculative_num_draft_tokens, expected_signature):
    """Read an explicit JSON profile; None is disabled and does no file I/O.

    The startup caller supplies a nonempty exact model/device/dtype/dependency
    signature. No metadata is guessed here. Known cost keys must contain all
    L in {0,1,min(3,K),K}; an entirely absent runtime key still falls back to K
    in the existing selector. Parsing does not certify timings or calibration.
    No engine imports, GPU calls, history reads, or fallback defaults.
    """
    if path is None:
        return None
    import json
    from pathlib import Path
    from types import MappingProxyType

    def fields(value, names, label):
        if not isinstance(value, dict) or set(value) != set(names):
            raise ValueError("invalid " + label + " fields")

    def unique(pairs):
        result = {}
        for name, value in pairs:
            if name in result:
                raise ValueError("duplicate JSON field: " + name)
            result[name] = value
        return result

    k = speculative_num_draft_tokens
    if not _integer(k, 1) or k > 7:
        raise ValueError("invalid speculative_num_draft_tokens for DSpark profile")
    signature = expected_signature
    if (not isinstance(signature, dict) or not signature
            or any(not isinstance(v, str) or not v for pair in signature.items() for v in pair)):
        raise ValueError("explicit execution signature required")
    document = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)
    fields(document, ("schema_version", "execution_signature", "speculative_num_draft_tokens",
        "sampling_signature", "contexts", "prediction", "cost_profile", "control"), "verify profile")
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ValueError("unsupported verify profile schema_version")
    if (type(document["speculative_num_draft_tokens"]) is not int
            or document["speculative_num_draft_tokens"] != k):
        raise ValueError("profile speculative_num_draft_tokens mismatch")
    if document["execution_signature"] != signature:
        raise ValueError("profile execution signature mismatch")
    sampling = document["sampling_signature"]
    if (not isinstance(sampling, list) or len(sampling) != 4
            or not _finite(sampling[0]) or type(sampling[1]) is not int
            or (sampling[1] != -1 and sampling[1] < 1)
            or not _finite(sampling[2], positive=True) or sampling[2] > 1
            or not _finite(sampling[3], positive=True)):
        raise ValueError("invalid profile sampling_signature")
    contexts = []
    if not isinstance(document["contexts"], list) or not document["contexts"]:
        raise ValueError("profile contexts required")
    for row in document["contexts"]:
        fields(row, ("name", "min_prompt_tokens", "max_prompt_tokens", "max_context_tokens"), "context")
        name, lower, upper, limit = (row[key] for key in
            ("name", "min_prompt_tokens", "max_prompt_tokens", "max_context_tokens"))
        if (not isinstance(name, str) or not name or not _integer(lower, 1)
                or not _integer(upper, lower) or not _integer(limit, upper)):
            raise ValueError("invalid context bounds")
        contexts.append((name, lower, upper, limit))
    contexts.sort(key=lambda row: row[1])
    if (len({row[0] for row in contexts}) != len(contexts)
            or any(left[2] >= right[1] for left, right in zip(contexts, contexts[1:]))):
        raise ValueError("duplicate or overlapping profile contexts")
    prediction, cost_profile, control = (document[name] for name in ("prediction", "cost_profile", "control"))
    fields(prediction, ("version", "max_history_age", "supported_ages", "calibration"), "prediction")
    fields(cost_profile, ("version", "records"), "cost profile")
    fields(control, ("expected_hold_steps", "min_hold_steps", "switch_gain"), "control")
    if any(not isinstance(value, str) or not value
           for value in (prediction["version"], cost_profile["version"])):
        raise ValueError("explicit prediction/cost version required")
    ages = prediction["supported_ages"]
    if (not isinstance(ages, list) or not ages or any(not _integer(age, 1) for age in ages)
            or len(set(ages)) != len(ages)):
        raise ValueError("invalid prediction supported_ages")
    calibration = []
    if not isinstance(prediction["calibration"], list):
        raise ValueError("prediction calibration required")
    for row in prediction["calibration"]:
        fields(row, ("age", "scales", "biases"), "calibration")
        if (not _integer(row["age"], 1) or any(
                not isinstance(row[name], list) or len(row[name]) != k
                or any(not _finite(value, -math.inf) for value in row[name])
                for name in ("scales", "biases"))):
            raise ValueError("invalid calibration coefficients")
        calibration.append((row["age"], tuple(zip(row["scales"], row["biases"]))))
    if (len(calibration) != len(ages) or {age for age, _ in calibration} != set(ages)):
        raise ValueError("missing or duplicated calibration age")
    costs, groups = {}, {}
    modes = {"eager", "graph", "graph_draft", "overlap_graph_start", "overlap_graph_drain",
             "overlap_graph_draft_start", "overlap_graph_draft_chain", "overlap_graph_draft_drain"}
    candidates = {0, 1, min(3, k), k}
    if not isinstance(cost_profile["records"], list) or not cost_profile["records"]:
        raise ValueError("cost records required")
    for row in cost_profile["records"]:
        fields(row, ("mode", "bucket", "context_class", "batch_size", "verify_length",
                     "service_ms", "switch_ms"), "cost record")
        n, bucket, length = row["batch_size"], row["bucket"], row["verify_length"]
        if (not isinstance(row["mode"], str) or row["mode"] not in modes or not _integer(n, 1) or not _integer(bucket, n)
                or (row["mode"] == "eager" and bucket != n)
                or not isinstance(row["context_class"], str)
                or row["context_class"] not in {ctx[0] for ctx in contexts}
                or not _integer(length) or length not in candidates
                or not _finite(row["service_ms"], positive=True) or not _finite(row["switch_ms"])):
            raise ValueError("invalid cost record")
        key = (cost_profile["version"], row["mode"], bucket, row["context_class"], n)
        if (key, length) in costs:
            raise ValueError("duplicate cost record")
        costs[(key, length)] = DSparkVerifyCost(row["service_ms"], row["switch_ms"])
        groups.setdefault(key, set()).add(length)
    if any(lengths != candidates for lengths in groups.values()):
        raise ValueError("cost key must cover all verify lengths")
    policy = DSparkVerifyPolicy(
        DSparkVerifyCalibration(tuple(calibration)), prediction["version"], MappingProxyType(costs),
        cost_profile["version"], prediction["max_history_age"], tuple(ages),
        control["expected_hold_steps"], control["min_hold_steps"], control["switch_gain"],
    )
    return DSparkVerifyProfile(tuple(sorted(signature.items())), k, tuple(sampling), tuple(contexts), policy)

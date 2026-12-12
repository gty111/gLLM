"""The Rust engine core against recorded reference traces.

The traces were recorded from the Python scheduler the core replaced, on the
same requests (``tests/record_engine_core_golden.py``). Without aborts the
core must pick the recorded steps (rows, context, query length, page ids,
verify rows and, for hybrid models, state blocks, snapshots and state
commands) and emit the recorded outputs, with and without speculative
decoding. With aborts every request must keep a prefix of its oracle. Either
way every completed request must reproduce its greedy oracle, and every page
must come back.
"""
import pytest

from engine_core_sim import (
    RustDriver, Spec, followup_workload, mm_workload, normal, oracle, reference, repeat_workload,
    run, workload,
)

METHODS = ["chunked_prefill", "split_pd", "token_throttling"]
# (draft tokens, largest batch that speculates; 0 = any)
SPEC = [(0, 0), (3, 0), (2, 3)]


def _check_oracle(trace, specs, *, aborted=()):
    for spec in specs:
        if spec.seq_id in trace.errors:
            continue
        got = trace.outputs.get(spec.seq_id, [])
        want = oracle(spec.model_prompt, spec.output_len)
        if spec.seq_id in aborted:
            assert got == want[:len(got)], spec.seq_id
        else:
            assert got == want, spec.seq_id


def _blocks_as_sets(plan):
    """A recorded plan with each row's state blocks as a set: the core
    moves a verify's committed block first, which the recorded scheduler
    did not."""
    rows, *rest = plan
    return [[row[:5] + [sorted(row[5])] + row[6:] for row in rows], *rest]


def _assert_identical(ref, rs, specs):
    """The core took the recorded steps and emitted the recorded outputs."""
    got = normal(rs)
    for tick, (a, b) in enumerate(zip(ref["plans"], got["plans"])):
        assert _blocks_as_sets(a) == _blocks_as_sets(b), f"tick {tick}"
    assert len(ref["plans"]) == len(got["plans"])
    assert ref["events"] == got["events"]
    _check_oracle(rs, specs)
    assert ref["errors"] == got["errors"]


@pytest.mark.parametrize("spec", SPEC, ids=lambda s: f"k{s[0]}b{s[1]}")
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("pages,seed,heavy", [
    (400, 1, False), (400, 2, False), (40, 3, False), (24, 4, False), (24, 5, False),
    # Long prompts in a tiny cache: preemption, stalled-prefill recovery and
    # requests rejected because they cannot fit alone.
    (8, 21, True), (10, 22, True), (12, 23, True),
])
def test_identical_steps_and_outputs(spec, method, prefix, pages, seed, heavy):
    specs = (workload(seed, num_requests=16, max_prompt=140, max_output=60)
             if heavy else workload(seed))
    kw = dict(pages=pages, prefix=prefix, method=method,
              spec_k=spec[0], spec_max_batch=spec[1])
    rs = run(RustDriver(**kw), specs)
    _assert_identical(reference(kw, specs), rs, specs)


@pytest.mark.parametrize("spec", SPEC, ids=lambda s: f"k{s[0]}b{s[1]}")
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("prefix", [False, True])
# Seed 35 cancels a prefill that is scheduled but not yet launched while a
# later request hits its prompt pages.
@pytest.mark.parametrize("pages,seed", [(400, 11), (40, 12), (24, 13), (400, 35)])
def test_aborts_keep_outputs_and_return_every_page(spec, method, prefix, pages, seed):
    specs = workload(seed, abort_rate=0.4)
    aborted = {s.seq_id for s in specs if s.abort is not None}
    driver = RustDriver(pages=pages, prefix=prefix, method=method,
                        spec_k=spec[0], spec_max_batch=spec[1])
    trace = run(driver, specs)
    _check_oracle(trace, specs, aborted=aborted)
    assert trace.finished == {s.seq_id for s in specs}
    assert driver.num_free_pages() == pages


@pytest.mark.parametrize("spec", SPEC, ids=lambda s: f"k{s[0]}b{s[1]}")
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("pages,seed", [(400, 50), (400, 53), (40, 59), (400, -60)])
def test_later_turns_hit_only_written_pages(spec, method, pages, seed):
    """A page enters the prefix index only once its last slot is written,
    including a page closed by a request's final token. A negative seed
    repeats whole-page prompts, which hit every prompt page."""
    specs = followup_workload(seed) if seed >= 0 else repeat_workload(-seed)
    kw = dict(pages=pages, prefix=True, method=method,
              spec_k=spec[0], spec_max_batch=spec[1])
    rs = run(RustDriver(**kw), specs)
    _assert_identical(reference(kw, specs), rs, specs)


# Snapshot stride in pages; one stride page also covers requests below it.
HYBRID = [1, 2]


def _free_at_start(**kw):
    return RustDriver(**kw).num_free_pages()


@pytest.mark.parametrize("stride", HYBRID, ids=lambda s: f"stride{s}")
@pytest.mark.parametrize("spec", SPEC, ids=lambda s: f"k{s[0]}b{s[1]}")
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("pages,seed,heavy", [
    (400, 1, False), (400, 2, False), (60, 3, False), (40, 4, False),
    (16, 21, True), (20, 22, True),
])
def test_hybrid_identical_steps_and_outputs(stride, spec, method, prefix, pages, seed, heavy):
    specs = (workload(seed, num_requests=16, max_prompt=140, max_output=60)
             if heavy else workload(seed))
    kw = dict(pages=pages, prefix=prefix, method=method, state=stride,
              spec_k=spec[0], spec_max_batch=spec[1])
    rs = run(RustDriver(**kw), specs)
    _assert_identical(reference(kw, specs), rs, specs)


@pytest.mark.parametrize("stride", HYBRID, ids=lambda s: f"stride{s}")
@pytest.mark.parametrize("spec", SPEC, ids=lambda s: f"k{s[0]}b{s[1]}")
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("pages,seed", [(400, 50), (400, 53), (60, 59), (400, -60), (400, -61)])
def test_hybrid_later_turns_restore_snapshots(stride, spec, method, pages, seed):
    """Later turns resume from prefix snapshots, which must hold the state of
    exactly the tokens their page ends. A negative seed repeats whole-page
    prompts: the repeat gives back its last page rather than one token."""
    specs = followup_workload(seed) if seed >= 0 else repeat_workload(-seed)
    kw = dict(pages=pages, prefix=True, method=method, state=stride,
              spec_k=spec[0], spec_max_batch=spec[1])
    rs = run(RustDriver(**kw), specs)
    _assert_identical(reference(kw, specs), rs, specs)
    if pages >= 400:
        # A small cache reclaims snapshots before the later turn arrives.
        assert any(src >= 0 for _, ops in rs.plans for src, _ in ops)


@pytest.mark.parametrize("pp,spec_k", [(1, 0), (1, 3), (2, 0)])
def test_internal_snapshot_merges_prefill_and_restores(pp, spec_k):
    prefix = list(range(20, 84))
    specs = [
        Spec(1, prefix + [9] * 11, 20, 0),
        Spec(2, prefix + [17] * 13, 12, 2),
        Spec(3, prefix + [27] * 23, 12, 60),
    ]
    driver = RustDriver(
        pages=200, prefix=True, method="chunked_prefill", state=4,
        pp=pp, spec_k=spec_k, snapshot_alignment=8, maxp=128,
    )
    trace = run(driver, specs)
    _check_oracle(trace, specs)
    rows = [row for group, _ in trace.plans for row in group]
    assert any(row[:3] == (1, 0, 75) and row[-1] >= 0 for row in rows)
    assert any(row[:3] == (3, 64, 23) for row in rows)


def test_pipeline_internal_snapshot_waits_for_collection():
    prefix = list(range(20, 84))
    specs = [
        Spec(1, prefix + [9] * 11, 1, 0),
        Spec(2, prefix + [17] * 13, 1, 1),
        Spec(3, prefix + [27] * 23, 1, 60),
    ]
    trace = run(RustDriver(
        pages=200, prefix=True, method="chunked_prefill", state=4,
        pp=2, snapshot_alignment=8, maxp=128,
    ), specs)
    assert [
        row[:3] for group, _ in trace.plans for row in group
    ] == [(1, 0, 75), (2, 0, 77), (3, 64, 23)]
    _check_oracle(trace, specs)


@pytest.mark.parametrize("stride", HYBRID, ids=lambda s: f"stride{s}")
@pytest.mark.parametrize("spec", SPEC, ids=lambda s: f"k{s[0]}b{s[1]}")
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("pages,seed", [(400, 11), (60, 12), (400, 35)])
def test_hybrid_aborts_return_every_page(stride, spec, method, prefix, pages, seed):
    specs = workload(seed, abort_rate=0.4)
    aborted = {s.seq_id for s in specs if s.abort is not None}
    kw = dict(pages=pages, prefix=prefix, method=method, state=stride,
              spec_k=spec[0], spec_max_batch=spec[1])
    free = _free_at_start(**kw)
    driver = RustDriver(**kw)
    trace = run(driver, specs)
    _check_oracle(trace, specs, aborted=aborted)
    assert trace.finished == {s.seq_id for s in specs}
    assert driver.num_free_pages() == free


@pytest.mark.parametrize("state", [None, 1], ids=["attn", "ssm"])
@pytest.mark.parametrize("spec", SPEC, ids=lambda s: f"k{s[0]}b{s[1]}")
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("pages,seed,disagg", [
    (400, 70, 0.0), (400, 71, 0.5), (60, 72, 0.5), (400, 73, 1.0),
])
def test_multimodal_identical_steps(state, spec, method, prefix, pages, seed, disagg):
    """Prompts that differ only in their images never share pages, prompt
    logprob requests skip the cache, and a prefill never runs past an image
    whose embedding has not arrived."""
    specs = mm_workload(seed, disagg_rate=disagg)
    kw = dict(pages=pages, prefix=prefix, method=method, state=state,
              spec_k=spec[0], spec_max_batch=spec[1])
    _assert_identical(reference(kw, specs), run(RustDriver(**kw), specs), specs)


@pytest.mark.parametrize("spec", SPEC, ids=lambda s: f"k{s[0]}b{s[1]}")
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("pages,kind", [
    (400, "plain"), (40, "plain"), (16, "heavy"), (400, "followup"), (400, "repeat"),
    (400, "mm"),
])
def test_compressor_identical_steps(spec, method, prefix, pages, kind):
    """Compressor state: one block per request and no snapshots, so a prefix
    hit keeps its pages but computes the prompt again."""
    specs = {
        "plain": lambda: workload(80),
        "heavy": lambda: workload(81, num_requests=16, max_prompt=140, max_output=60),
        "followup": lambda: followup_workload(82),
        "repeat": lambda: repeat_workload(83),
        "mm": lambda: mm_workload(84, disagg_rate=0.5),
    }[kind]()
    kw = dict(pages=pages, prefix=prefix, method=method, state=1, state_kind="compressor",
              spec_k=spec[0], spec_max_batch=spec[1])
    _assert_identical(reference(kw, specs), run(RustDriver(**kw), specs), specs)


@pytest.mark.parametrize("pp", [2, 3])
@pytest.mark.parametrize("state", [None, 1], ids=["attn", "hybrid"])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("pages,seed,heavy", [
    (400, 1, False), (40, 3, False), (24, 4, False), (16, 21, True), (20, 23, True),
])
def test_pipeline_identical_steps_and_outputs(pp, state, method, prefix, pages, seed, heavy):
    """With ``pp`` stages a step stays in flight ``pp + 2`` launches and
    decode requests rotate through ``pp`` cohorts."""
    specs = (workload(seed, num_requests=16, max_prompt=140, max_output=60)
             if heavy else workload(seed))
    kw = dict(pages=pages, prefix=prefix, method=method, state=state, pp=pp)
    rs = run(RustDriver(**kw), specs)
    _assert_identical(reference(kw, specs), rs, specs)


@pytest.mark.parametrize("pp", [2, 3])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("pages,seed", [(400, 11), (24, 13), (400, 35)])
def test_pipeline_aborts_return_every_page(pp, method, pages, seed):
    specs = workload(seed, abort_rate=0.4)
    aborted = {s.seq_id for s in specs if s.abort is not None}
    driver = RustDriver(pages=pages, prefix=True, method=method, pp=pp)
    trace = run(driver, specs)
    _check_oracle(trace, specs, aborted=aborted)
    assert trace.finished == {s.seq_id for s in specs}
    assert driver.num_free_pages() == pages

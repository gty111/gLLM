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

import socket
import struct
from types import SimpleNamespace

import msgspec
import pytest

from engine_core_sim import (
    EOS, PAGE_SIZE, RustDriver, Spec, followup_workload, mm_workload, normal, oracle,
    reference, repeat_workload, run, workload,
)

METHODS = ["chunked_prefill", "split_pd", "token_throttling"]
# (draft tokens, largest batch that speculates; 0 = any)
SPEC = [(0, 0), (3, 0), (2, 3)]
# Every method with every speculative config, and two rotations that pair
# each method with one config: the cases below sample the full cross
# product so that every method, config, prefix setting, stride, pipeline
# depth and tight-memory seed still runs.
GRID = [(m, s) for m in METHODS for s in SPEC]
ROT = list(zip(METHODS, SPEC))
ROT2 = list(zip(METHODS, SPEC[1:] + SPEC[:1]))


def _id(value):
    if isinstance(value, tuple) and len(value) == 2 and all(isinstance(v, int) for v in value):
        return f"k{value[0]}b{value[1]}"
    return str(value)


def _case(*values, core=False):
    return pytest.param(*values, id="-".join(_id(v) for v in values),
                        marks=[pytest.mark.core] if core else [])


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


def _greedy(seq_id, prompt, finish, budget, ignore_eos=False):
    from gllm._worker import Request

    return Request(seq_id, prompt, finish, budget, ignore_eos=ignore_eos, temperature=0)


class _HandoffDriver(RustDriver):
    """Keep the real staged plans, including the token IDs the runner receives."""

    def __init__(self, pages, method="chunked_prefill"):
        super().__init__(pages=pages, prefix=False, method=method, maxp=PAGE_SIZE)
        self.plans = []

    def launch(self, data, *args):
        from gllm.runtime.core_plan import Plan

        self.plans.append(Plan(data))
        super().launch(data, *args)

    def track(self, spec):
        # Runner bookkeeping only. The two cores handle admission themselves.
        self.embed.admit([spec], [])
        self.added.add(spec.seq_id)

    def prefill(self, spec, *, finish=EOS, ignore_eos=False):
        self.track(spec)
        self.core.add_pd_prefill(_greedy(spec.seq_id, spec.prompt, [finish], spec.output_len, ignore_eos))

    def transfer(self, spec, dst):
        """Hand ``spec`` over. Each side finds its peer's messages waiting:
        what either would send is known, but for the pages D picks."""
        tokens = spec.prompt + oracle(spec.prompt, 1)
        offer = {"Offer": ["kv", [spec.seq_id, tokens, [EOS], spec.output_len, False, PAGE_SIZE]]}
        taken, replies = _with_peer([offer, "Written"], lambda end, kv: end.receive(dst.core, kv))
        assert taken and replies[1:] == ["Committed"]
        target = replies[0]["Reserved"][2]
        source = self.core.request_state(spec.seq_id)[3]
        assert len(source) == len(target) == -(-len(spec.prompt) // PAGE_SIZE)
        for pos, tok in enumerate(self.gpu._read(source, len(spec.prompt))):
            dst.gpu._write(target, pos, tok)
        sent, messages = _with_peer(replies, lambda end, kv: end.send(self.core, kv))
        assert sent and messages == [offer, "Written"]


def _with_peer(messages, run):
    """``run(end, kv)`` against a peer that sent ``messages`` up front:
    its result, and what it sent back."""
    from gllm._worker import Handoff, KvTransfer

    endpoint = SimpleNamespace(
        local_meta=lambda: b"peer", connect=lambda meta: "peer", write_descs=lambda *_: "write",
        is_done=lambda write: True, release=lambda write: None)
    kv = KvTransfer(endpoint, lambda: None, base=0, length=1 << 20, device=0, page_stride=PAGE_SIZE,
                    num_pages=64, banks=[(0, 1)], max_len=1 << 20, compatibility="kv")
    peer, end = socket.socketpair()
    with peer:
        for body in map(msgspec.msgpack.encode, messages):
            peer.sendall(struct.pack("<I", len(body)) + body)
        result = run(Handoff(end), kv)
        # The handoff closed its end.
        data, sent = b"".join(iter(lambda: peer.recv(1 << 16), b"")), []
    while data:
        size = struct.unpack("<I", data[:4])[0] + 4
        sent.append(msgspec.msgpack.decode(data[4:size]))
        data = data[size:]
    return result, sent


@pytest.mark.core
@pytest.mark.parametrize("length,budget,start", [
    (1, 2, 11), (31, 2, 11), (32, 3, 11), (33, 3, 11),
    (16, 8, 31),  # Early EOS on D while the next decode is already in flight.
])
@pytest.mark.parametrize("method", METHODS)
def test_pd_handoff_first_decode_uses_the_sample_once(length, budget, start, method):
    spec = Spec(7, list(range(start, start + length)), budget, 0)
    expected = oracle(spec.prompt, budget)
    chunks = -(-length // PAGE_SIZE)
    reference_driver = _HandoffDriver(chunks + 1, method)
    baseline = run(reference_driver, [spec])
    assert baseline.outputs == {7: expected}
    src, dst = _HandoffDriver(chunks, method), _HandoffDriver(chunks + 1, method)
    src.prefill(spec)
    for _ in range(chunks):
        src.tick([], [])
        assert src.core.pd_ready() is None
    # The final sample is pending. No speculative local continuation,
    # even when P has no space for the first decode page.
    assert src.core.request_state(7)[1:3] == (1, length)
    with pytest.raises(RuntimeError, match="no request is ready"):
        _with_peer([], lambda end, kv: end.send(src.core, kv))
    assert dst.idle() and not dst.core.take_outputs()
    src.tick([], [])
    assert src.core.pd_ready() == 7 and not src.core.idle()
    src.tick([], [])
    assert src.core.pd_ready() == 7
    assert len(src.plans) == chunks and all(p.num_decode == 0 for p in src.plans)
    assert src.core.num_preempted() == 0 and not src.trace.events
    assert src.core.request_state(7)[:3] == (spec.prompt + expected[:1], 0, length)

    dst.track(spec)
    # A slot recycled from a different request must not supply D's first input.
    dst.gpu.last[7], dst.gpu.pos[7] = -77, length
    src.transfer(spec, dst)
    src.core.check()
    dst.core.check()
    assert src.idle() and src.num_free_pages() == chunks
    assert not src.core.take_outputs() and src.core.pd_ready() is None
    assert src.core.take_released() == [(7, 0)]
    tokens, pending, computed, pages = dst.core.request_state(7)
    assert (tokens, pending, computed) == (spec.prompt + expected[:1], 0, length)
    assert len(pages) == length // PAGE_SIZE + 1
    assert not dst.plans

    for _ in range(budget + 2):
        dst.tick([], [])
        if dst.idle():
            break
    assert dst.idle() and dst.num_free_pages() == chunks + 1
    assert dst.trace.outputs == baseline.outputs
    assert dst.trace.finished == {7} and not dst.trace.errors
    assert sum(7 in event[2] for event in dst.trace.events) == 1
    # Collection can lag one launch at EOS. Compare launched decode rows
    # with the unsplit path, separately from the committed tokens.
    assert len(dst.plans) == len(reference_driver.plans) - chunks
    first = dst.plans[0]
    assert first.num_decode == 1 and first["ctx"] == [length] and first["qlen"] == [1]
    assert first["device_input"] == [False] and first.ids.tolist() == expected[:1]
    assert first.table_writes[2].tolist() == pages
    assert dst.gpu._read(pages, length + 1) == spec.prompt + expected[:1]
    for step in dst.plans[1:]:
        assert step["device_input"] == [True]
        assert step.ids.tolist() == [-(step["req"][0] + 1)]


@pytest.mark.parametrize("config", [dict(prefix=True), dict(spec_k=1), dict(state=2), dict(pp=2)])
def test_pd_handoff_unsupported_core_cannot_claim_pages(config):
    options = dict(pages=16, prefix=False, method="chunked_prefill")
    options.update(config)
    other = RustDriver(**options)
    free = other.num_free_pages()
    with pytest.raises(RuntimeError, match="handoff requires"):
        other.core.add_pd_prefill(_greedy(7, [11], [], 2))
    assert other.idle() and other.num_free_pages() == free


@pytest.mark.core
@pytest.mark.parametrize("state", ["empty", "pinned", "cached", "pending_zero"])
def test_pd_handoff_media_cache_rejected_before_copy(state):
    # One physical page: reclaiming a cached item would queue a zero of
    # the very page the importer writes before the next forward.
    core = _HandoffDriver(1).core
    core.register_mm(1, 1, remote=True)
    if state != "empty":
        assert core.claim_media(9, 0, 42, 1)[1] == [0]
        if state != "pinned":
            core.unpin(9, 0, state == "cached")
    assert core.idle()
    with pytest.raises(RuntimeError, match="media cache"):
        core.add_pd_prefill(_greedy(7, [11], [], 3))
    assert core.idle() and not core.take_outputs() and core.num_live_requests() == 0
    if state == "pinned":
        assert core.media_slots() == 1
        core.unpin(9, 0, True)
    hit, slots, zero, _ = core.claim_media(10, 0, 42, 1)
    assert hit == (state in ("cached", "pinned"))
    assert slots == [0] and zero == ([0] if state == "pending_zero" else [])
    core.unpin(10, 0, True)
    core.check()


def test_pd_handoff_blocks_media_registration_until_release():
    src, spec = _pd_source()
    dst = _HandoffDriver(3)
    dst.track(spec)
    with pytest.raises(RuntimeError, match="handoff"):
        src.core.register_mm(1, 1)
    src.transfer(spec, dst)
    with pytest.raises(RuntimeError, match="handoff"):
        dst.core.register_mm(1, 1)
    dst.tick([], [spec.seq_id])
    for core in (src.core, dst.core):
        assert core.idle()
        core.register_mm(1, 1)
        core.check()


def test_pd_handoff_rejects_mixed_admission_and_restores_ordinary_admission():
    src, spec = _pd_source()
    ordinary = Spec(8, [13, 14], 2, 0)
    with pytest.raises(RuntimeError, match="dedicated core"):
        src.core.add_request(_greedy(8, ordinary.prompt, [], 2))
    src.tick([], [spec.seq_id])
    assert src.idle() and src.num_free_pages() == 2
    src.tick([ordinary], [])
    with pytest.raises(RuntimeError, match="idle core"):
        src.core.add_pd_prefill(_greedy(7, [11], [], 2))
    for _ in range(4):
        src.tick([], [])
        if src.idle():
            break
    assert src.trace.outputs[8] == oracle(ordinary.prompt, 2)
    assert src.idle() and src.num_free_pages() == 2


@pytest.mark.parametrize("budget,stop,ignore", [(1, False, False), (3, True, False), (2, True, True)])
def test_pd_handoff_terminal_sample(budget, stop, ignore):
    spec = Spec(7, [11], budget, 0)
    first, = oracle(spec.prompt, 1)
    src = _HandoffDriver(1)
    src.prefill(spec, finish=first if stop else EOS, ignore_eos=ignore)
    src.tick([], [])
    src.tick([], [])
    if ignore:
        assert src.core.pd_ready() is not None and not src.trace.events
        src.tick([], [7])
        assert not src.trace.outputs
    else:
        assert src.core.pd_ready() is None
        assert src.trace.outputs == {7: [first]} and len(src.plans) == 1
    assert src.idle() and src.num_free_pages() == 1


@pytest.mark.parametrize("budget", [1, 3])
def test_pd_handoff_cancel_before_terminal_sample(budget):
    spec = Spec(7, [11, 12], budget, 0)
    src = _HandoffDriver(1)
    first, = oracle(spec.prompt, 1)
    src.prefill(spec, finish=first if budget > 1 else EOS)
    src.tick([], [])
    src.tick([], [7])
    assert src.trace.finished == {7} and not src.trace.outputs
    assert src.core.pd_ready() is None and src.idle() and src.num_free_pages() == 1


@pytest.mark.parametrize("in_flight", [False, True])
def test_pd_handoff_abort_and_reused_slot(in_flight):
    spec = Spec(7, [11, 12], 3, 0)
    src, dst = _HandoffDriver(1), _HandoffDriver(1)
    src.prefill(spec)
    src.tick([], [])
    if not in_flight:
        src.tick([], [])
    assert (src.core.pd_ready() is None) == in_flight
    src.core.add_aborts([7])
    assert src.core.pd_ready() is None
    src.tick([], [])
    assert src.idle() and src.num_free_pages() == 1
    assert not src.trace.outputs
    # The id is free again once the worker forgot it, as after every tick.
    assert src.core.take_released() == [(7, 0)]
    src.seq_of.pop(0)
    src.prefill(spec)
    src.tick([], [])
    src.tick([], [])
    src.transfer(spec, dst)
    assert src.idle() and src.num_free_pages() == 1


def _pd_source():
    spec = Spec(7, list(range(11, 43)), 3, 0)
    src = _HandoffDriver(2)
    src.prefill(spec)
    for _ in range(3):
        src.tick([], [])
    return src, spec


def test_prefetched_verify_fills_prefill_at_launch():
    requests = [
        Spec(1, [91, 92, 93, 94], 48, 0),
        Spec(2, list(range(100, 112)), 8, 2),
        Spec(3, list(range(200, 500)), 8, 2),
    ]
    driver = RustDriver(
        pages=500, prefix=True, method="chunked_prefill", state=2,
        spec_k=3, snapshot_alignment=8, maxp=64,
    )
    driver.policy.speculate = lambda seq_ids: bool(seq_ids)
    free = driver.num_free_pages()
    trace = run(driver, requests)
    mixed = next(rows for rows, _ in trace.plans if any(row[0] == 2 for row in rows))
    assert [row[0] for row in mixed] == [1, 2, 3]
    assert mixed[0][4] and mixed[0][2] == 4
    assert mixed[1][1:3] == (0, 12)
    assert mixed[2][1:3] == (0, 48)
    assert all(len({row[0] for row in rows}) == len(rows) for rows, _ in trace.plans)
    _check_oracle(trace, requests)
    assert trace.finished == {1, 2, 3}
    assert not trace.errors
    assert driver.num_free_pages() == free


def test_core_counts_draft_acceptance():
    """The core counts each collected verify row's accepted drafts, and a
    read starts the next window."""
    k = 3
    requests = [Spec(i, list(range(10 * i, 10 * i + 6)), 40, 0) for i in range(1, 5)]
    driver = RustDriver(pages=500, prefix=False, method="chunked_prefill", spec_k=k)
    driver.policy.speculate = lambda seq_ids: bool(seq_ids)
    trace = run(driver, requests)
    _check_oracle(trace, requests)
    drafts, accepted, per_pos = driver.core.take_spec_accept()
    assert drafts > 0 and 0 < accepted < drafts * k
    assert len(per_pos) == k and sum(per_pos) == accepted
    assert drafts >= per_pos[0] and all(a >= b for a, b in zip(per_pos, per_pos[1:]))
    assert driver.core.take_spec_accept() == (0, 0, [])


def _blocks_as_sets(plan):
    """A recorded plan with each row's state blocks as a set: the core
    moves a verify's committed block first, which the recorded scheduler
    did not."""
    rows, *rest = plan
    return [[row[:5] + [sorted(row[5])] + row[6:] for row in rows], *rest]


def _recorded_single_writer_plan(plan):
    """Keep the first writer when a historical plan repeats a snapshot target."""
    rows, ops = plan
    targets = set()
    normalized = []
    for row in rows:
        target = row[-1]
        if target >= 0 and target in targets:
            row = row[:-1] + [-1]
        targets.add(target)
        normalized.append(row)
    return [normalized, ops]


def _assert_identical(ref, rs, specs):
    """The core took the recorded steps and emitted the recorded outputs."""
    got = normal(rs)
    for tick, (a, b) in enumerate(zip(ref["plans"], got["plans"])):
        expected = _blocks_as_sets(_recorded_single_writer_plan(a))
        assert expected == _blocks_as_sets(b), f"tick {tick}"
    assert len(ref["plans"]) == len(got["plans"])
    assert ref["events"] == got["events"]
    _check_oracle(rs, specs)
    assert ref["errors"] == got["errors"]


IDENTICAL = (
    [_case(m, s, True, 400, 1, False) for m, s in GRID]
    + [_case(m, s, False, 400, 2, False) for m, s in ROT]
    + [_case(m, s, False, 24, 4, False) for m, s in ROT2]
    + [_case(*ROT2[0], True, 40, 3, False), _case(*ROT2[1], False, 24, 5, False)]
    # Long prompts in a tiny cache: preemption, stalled-prefill recovery and
    # requests rejected because they cannot fit alone.
    + [_case(*ROT[i % 3], i % 2 == 0, pages, seed, True, core=j == 0)
       for i, (j, pages, seed) in enumerate(
           (j, pages, seed) for pages, seed in ((8, 21), (10, 22), (12, 23)) for j in (0, 1))]
)


@pytest.mark.parametrize("method,spec,prefix,pages,seed,heavy", IDENTICAL)
def test_identical_steps_and_outputs(spec, method, prefix, pages, seed, heavy):
    specs = (workload(seed, num_requests=16, max_prompt=140, max_output=60)
             if heavy else workload(seed))
    kw = dict(pages=pages, prefix=prefix, method=method,
              spec_k=spec[0], spec_max_batch=spec[1])
    rs = run(RustDriver(**kw), specs)
    _assert_identical(reference(kw, specs), rs, specs)


# Seed 35 cancels a prefill that is scheduled but not yet launched while a
# later request hits its prompt pages.
@pytest.mark.parametrize("method,spec,prefix,pages,seed", (
    [_case(m, s, False, 24, 13, core=i == 0) for i, (m, s) in enumerate(ROT)]
    + [_case(m, s, True, 400, 35, core=i == 0) for i, (m, s) in enumerate(ROT2)]
    + [_case(*GRID[2], True, 400, 11), _case(*GRID[6], False, 40, 12)]
))
def test_aborts_keep_outputs_and_return_every_page(spec, method, prefix, pages, seed):
    specs = workload(seed, abort_rate=0.4)
    aborted = {s.seq_id for s in specs if s.abort is not None}
    driver = RustDriver(pages=pages, prefix=prefix, method=method,
                        spec_k=spec[0], spec_max_batch=spec[1])
    trace = run(driver, specs)
    _check_oracle(trace, specs, aborted=aborted)
    assert trace.finished == {s.seq_id for s in specs}
    assert driver.num_free_pages() == pages


@pytest.mark.parametrize("method,spec,pages,seed", (
    [_case(m, s, 400, 50) for m, s in ROT]
    + [_case(m, s, 400, -60) for m, s in ROT2]
    + [_case(*GRID[1], 40, 59), _case(*GRID[3], 400, 53)]
))
def test_later_turns_hit_only_written_pages(spec, method, pages, seed):
    """A page enters the prefix index only once its last slot is written,
    including a page closed by a request's final token. A negative seed
    repeats whole-page prompts, which hit every prompt page."""
    specs = followup_workload(seed) if seed >= 0 else repeat_workload(-seed)
    kw = dict(pages=pages, prefix=True, method=method,
              spec_k=spec[0], spec_max_batch=spec[1])
    rs = run(RustDriver(**kw), specs)
    _assert_identical(reference(kw, specs), rs, specs)


# Hybrid cases: ``stride`` is the snapshot stride in pages (1 or 2); one
# stride page also covers requests below it.


def _free_at_start(**kw):
    return RustDriver(**kw).num_free_pages()


@pytest.mark.parametrize("stride,method,spec,prefix,pages,seed,heavy", (
    [_case(1, m, s, True, 400, 1, False) for m, s in GRID]
    + [_case(2, m, s, False, 40, 4, False) for m, s in ROT]
    + [_case(1, m, s, True, 16, 21, True, core=True) for m, s in ROT]
    + [_case(2, m, s, False, 20, 22, True) for m, s in ROT2]
    + [_case(2, *GRID[4], True, 400, 2, False), _case(2, *GRID[8], True, 60, 3, False)]
))
def test_hybrid_identical_steps_and_outputs(stride, spec, method, prefix, pages, seed, heavy):
    specs = (workload(seed, num_requests=16, max_prompt=140, max_output=60)
             if heavy else workload(seed))
    kw = dict(pages=pages, prefix=prefix, method=method, state=stride,
              spec_k=spec[0], spec_max_batch=spec[1])
    rs = run(RustDriver(**kw), specs)
    _assert_identical(reference(kw, specs), rs, specs)


@pytest.mark.parametrize("stride,method,spec,pages,seed", (
    [_case(1, m, s, 400, 50) for m, s in ROT]
    + [_case(2, m, s, 400, -61) for m, s in ROT2]
    + [_case(1, *GRID[2], 60, 59), _case(2, *GRID[3], 400, -60), _case(1, *GRID[7], 400, 53)]
))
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


@pytest.mark.parametrize("alignment,pp,spec_k", [(0, 1, 0), (8, 1, 0), (8, 2, 0), (8, 1, 3)])
def test_hybrid_shared_prefix_checkpoint(alignment, pp, spec_k):
    # 111 KV pages match. The usual snapshot at 1792 includes the suffix.
    prefix = [91] * 1776
    specs = [
        Spec(i, prefix + [suffix] * 24, 4, 20 * (i - 1))
        for i, suffix in enumerate((7, 8, 9, 9), 1)
    ]
    driver = RustDriver(
        pages=1600, prefix=True, method="chunked_prefill", state=16,
        pp=pp, spec_k=spec_k, snapshot_alignment=alignment, maxp=2048,
    )
    trace = run(driver, specs)
    assert not trace.errors
    _check_oracle(trace, specs)
    rows = [row for group, _ in trace.plans for row in group]
    starts = [next(row[1] for row in rows if row[0] == i) for i in range(1, 5)]
    # Discovery still replays. The next sibling hits the shared point,
    # and repeating its exact prompt retains the deeper suffix checkpoint.
    assert starts == [0, 0, 1536, 1792]
    assert any(row[:3] == (2, 0, 1536) and row[-1] >= 0 for row in rows)
    if alignment:
        assert any(row[:3] == (1, 0, 1800) for row in rows)
        assert any(row[:3] == (3, 1536, 264) for row in rows)


@pytest.mark.parametrize("prefix_cache,shared,expected", [
    (True, 240, 0), (True, 256, 256), (False, 256, 0),
])
def test_hybrid_shared_replay_threshold(prefix_cache, shared, expected):
    specs = [Spec(i, [91] * shared + [i] * (327 - shared), 4, i * 20)
             for i in (1, 2, 3)]
    driver = RustDriver(pages=400, prefix=prefix_cache, method="chunked_prefill",
                        state=4, snapshot_alignment=8, maxp=512)
    trace = run(driver, specs)
    assert not trace.errors
    _check_oracle(trace, specs)
    rows = [row for group, _ in trace.plans for row in group]
    assert next(row[1] for row in rows if row[0] == 3) == expected
    if not expected:
        assert any(row[:3] == (2, 0, 327) for row in rows)


def test_shared_checkpoint_after_partial_restore():
    # A 512-token chunk already provides a shallow restore point.
    # A prompt-logprobs request must replay without seeding a junction.
    specs = [
        Spec(i, [91] * 816 + [i] * 89, 4, 20 * (i - 1), prompt_logprobs=i == 2)
        for i in range(1, 5)
    ]
    driver = RustDriver(
        pages=400, prefix=True, method="chunked_prefill", state=4,
        snapshot_alignment=8, maxp=512,
    )
    free = driver.num_free_pages()
    trace = run(driver, specs)
    assert not trace.errors
    _check_oracle(trace, specs)
    rows = [row for group, _ in trace.plans for row in group]
    assert [next(row[1] for row in rows if row[0] == i) for i in range(1, 5)] == [0, 0, 512, 768]
    assert any(row[:3] == (3, 512, 256) and row[-1] >= 0 for row in rows)
    assert driver.num_free_pages() == free


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("pp,spec_k", [(1, 0), (1, 3), (2, 0)])
@pytest.mark.parametrize("pages", [96, 400])
@pytest.mark.parametrize("alignment", [0, 64])
def test_shared_checkpoint_overlapping_siblings(method, pp, spec_k, pages, alignment):
    driver = RustDriver(
        pages=pages, prefix=True, method=method, state=4, pp=pp, spec_k=spec_k,
        snapshot_alignment=alignment, maxp=512,
    )
    free = driver.num_free_pages()
    # Multiple siblings can discover the same junction while work is in flight.
    specs = [
        Spec(k, [73] * 432 + [k + 10] * 23, 16, tick)
        for k, tick in enumerate([0, 25, 25, 26, 27, 50, 50, 100], 1)
    ]
    trace = run(driver, specs)
    assert not trace.errors
    _check_oracle(trace, specs)
    assert driver.num_free_pages() == free


def test_shared_checkpoint_skips_split_after_sibling_publishes():
    prefix = [91] * 1776
    specs = [
        Spec(i, prefix + [suffix] * 24, 4, tick)
        for i, (suffix, tick) in enumerate([(7, 0), (8, 30), (9, 30), (10, 60), (9, 80)], 1)
    ]
    driver = RustDriver(
        pages=2000, prefix=True, method="chunked_prefill", state=16,
        snapshot_alignment=8, maxp=2048,
    )
    trace = run(driver, specs)
    assert not trace.errors
    rows = [row for group, _ in trace.plans for row in group]
    assert any(row[:3] == (2, 0, 1536) and row[-1] >= 0 for row in rows)
    sibling_prefills = [
        row[:3] for row in rows if row[0] == 3 and row[1] < len(specs[2].prompt)
    ]
    assert sibling_prefills == [(3, 0, 512), (3, 512, 1288)]
    assert [next(row[1] for row in rows if row[0] == i) for i in (4, 5)] == [1536, 1792]
    _check_oracle(trace, specs)


def test_prefix_checkpoint_has_one_writer_per_batch():
    prefix = [91] * 1536
    specs = [
        Spec(1, prefix + [7] * 264, 4, 0),
        Spec(2, prefix + [8], 4, 30),
        Spec(3, prefix + [9], 4, 30),
        Spec(4, prefix + [10] * 24, 4, 60),
    ]
    driver = RustDriver(
        pages=2000, prefix=True, method="chunked_prefill", state=16,
        snapshot_alignment=8, maxp=4096,
    )
    trace = run(driver, specs)
    assert not trace.errors
    # The first request cached at 1792. Both shorter siblings replay from
    # zero in the same forward and can checkpoint the shared page at 1536.
    replaying = [
        [row for row in rows if row[0] in (2, 3) and row[1:3] == (0, 1537)]
        for rows, _ in trace.plans
    ]
    siblings, = [batch for batch in replaying if len(batch) == 2]
    targets = [row[-1] for row in siblings if row[-1] >= 0]
    assert len(targets) == 1, f"expected one writer for the shared checkpoint, got {targets}"
    assert next(row[1] for rows, _ in trace.plans for row in rows if row[0] == 4) == 1536
    _check_oracle(trace, specs)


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


@pytest.mark.parametrize("stride,method,spec,prefix,pages,seed", (
    [_case(1, m, s, True, 60, 12) for m, s in ROT]
    + [_case(2, m, s, False, 400, 35) for m, s in ROT2]
    + [_case(2, *GRID[0], True, 400, 11)]
))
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


# Each disaggregation setting three times, alternating attention and
# recurrent state and the prefix cache.
@pytest.mark.parametrize("state,method,spec,prefix,pages,seed,disagg", [
    _case((None, 1)[i % 2], *(ROT if r % 2 == 0 else ROT2)[i], (r + i) % 2 == 0,
          pages, seed, disagg, core=(r, i) == (1, 0))
    for r, (pages, seed, disagg) in enumerate(
        [(400, 70, 0.0), (400, 71, 0.5), (60, 72, 0.5), (400, 73, 1.0)])
    for i in range(3)
])
def test_multimodal_identical_steps(state, spec, method, prefix, pages, seed, disagg):
    """Prompts that differ only in their images never share pages, prompt
    logprob requests skip the cache, and a prefill never runs past an image
    whose embedding has not arrived."""
    specs = mm_workload(seed, disagg_rate=disagg)
    kw = dict(pages=pages, prefix=prefix, method=method, state=state,
              spec_k=spec[0], spec_max_batch=spec[1])
    _assert_identical(reference(kw, specs), run(RustDriver(**kw), specs), specs)


@pytest.mark.parametrize("method,spec,prefix,pages,kind", (
    [_case(*GRID[i], kind != "plain" or pages < 400, pages, kind, core=kind == "heavy")
     for i, (pages, kind) in enumerate([
         (400, "plain"), (40, "plain"), (16, "heavy"), (400, "followup"), (400, "repeat"),
         (400, "mm"),
     ])]
    + [_case(*GRID[6], True, 16, "heavy"), _case(*GRID[7], False, 16, "heavy"),
       _case(*GRID[8], True, 40, "plain")]
))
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


_PIPELINE_ROWS = [(400, 1, False), (40, 3, False), (24, 4, False), (16, 21, True), (20, 23, True)]


# Each depth with attention and hybrid state under every method; the
# workloads rotate so that both depths meet both tight heavy ones.
@pytest.mark.parametrize("pp,state,method,prefix,pages,seed,heavy", [
    _case(pp, state, method, k % 2 == 0, *_PIPELINE_ROWS[k % 5], core=k in (3, 9))
    for k, (pp, state, method) in enumerate(
        (pp, state, method) for pp in (2, 3) for state in (None, 1) for method in METHODS)
])
def test_pipeline_identical_steps_and_outputs(pp, state, method, prefix, pages, seed, heavy):
    """With ``pp`` stages a step stays in flight ``pp + 2`` launches and
    decode requests rotate through ``pp`` cohorts."""
    specs = (workload(seed, num_requests=16, max_prompt=140, max_output=60)
             if heavy else workload(seed))
    kw = dict(pages=pages, prefix=prefix, method=method, state=state, pp=pp)
    rs = run(RustDriver(**kw), specs)
    _assert_identical(reference(kw, specs), rs, specs)


@pytest.mark.parametrize("pp,method,pages,seed", [
    _case(2, METHODS[0], 24, 13), _case(3, METHODS[1], 400, 35), _case(2, METHODS[2], 400, 11),
])
def test_pipeline_aborts_return_every_page(pp, method, pages, seed):
    specs = workload(seed, abort_rate=0.4)
    aborted = {s.seq_id for s in specs if s.abort is not None}
    driver = RustDriver(pages=pages, prefix=True, method=method, pp=pp)
    trace = run(driver, specs)
    _check_oracle(trace, specs, aborted=aborted)
    assert trace.finished == {s.seq_id for s in specs}
    assert driver.num_free_pages() == pages


@pytest.mark.parametrize("pp,spec_k,pages", [(1, 3, 400), (1, 3, 60), (2, 0, 60)])
def test_logprob_rows_follow_their_requests(pp, spec_k, pages):
    """Each row carries its request's logprob counts, and prompt logprobs
    only until the core received them (the driver checks every plan; a
    small cache preempts some prompts after that). No speculative step
    carries either, and every prompt's logprobs arrive."""
    specs = mm_workload(91)
    with_logprobs = {s.seq_id for s in specs if s.seq_id % 5 == 0}
    driver = RustDriver(pages=pages, prefix=True, method="chunked_prefill", pp=pp,
                        spec_k=spec_k, logprobs=with_logprobs)
    trace = run(driver, specs)
    _check_oracle(trace, specs)
    assert driver.wants_prompt and driver.wants_prompt <= driver.prompt_sent | set(trace.errors)
    if spec_k:
        # Requests without logprobs still speculate.
        assert any(row[4] for rows, _ in trace.plans for row in rows)


@pytest.mark.parametrize("pages,prefix,state,spec_k,per_slot,disagg", [
    pytest.param(400, True, None, 0, 4, 0.0, marks=pytest.mark.core),
    pytest.param(40, True, 1, 0, 16, 0.0, marks=pytest.mark.core),
    (24, False, None, 3, 4, 0.0),
    (60, True, 4, 3, 16, 0.5),
    (16, True, None, 0, 8, 0.0),
])
def test_media_rows_live_in_core_slots(pages, prefix, state, spec_k, per_slot, disagg):
    """The core claims arena slots for a prompt's image rows and releases them
    once the prompt is computed or the request retires; the device writes the
    rows there when a plan names the slots and every prefill reads its images
    back from them. Slots share the arena with KV pages and state blocks."""
    specs = mm_workload(95 + pages, disagg_rate=disagg)
    kw = dict(pages=pages, prefix=prefix, method="chunked_prefill", state=state,
              spec_k=spec_k, spec_max_batch=4 if spec_k else 0, mm_rows_per_slot=per_slot,
              remote_media=disagg > 0)
    free = RustDriver(**kw).num_free_pages()
    driver = RustDriver(**kw)
    trace = run(driver, specs)
    _check_oracle(trace, specs)
    assert driver.mm_claims > 0
    assert driver.num_free_pages() == free


def test_media_items_are_shared_and_pinned():
    """An item claimed for an outside encoder before admission is cached
    only once it is unpinned whole; then another prompt with the same key
    shares it. Unheld items stay cached until their slots are wanted, and a
    claim never admitted is dropped at its unpin."""
    from engine_core_sim import PAD, VOCAB, media_items

    kw = dict(pages=40, prefix=False, method="chunked_prefill", mm_rows_per_slot=4,
              remote_media=True)
    free = RustDriver(**kw).num_free_pages()
    driver = RustDriver(**kw)
    core = driver.core
    image = [VOCAB + 100 + j for j in range(10)]
    head, tail = list(range(3, 15)), list(range(3, 9))
    spec = Spec(9, head + [PAD] * 10 + tail, 3, 0, hash_prompt=head + image + tail)
    (key, rows, _, _), = media_items(spec)
    hit, slots, zero, _ = core.claim_media(7, 0, key, 3)
    assert not hit and len(slots) == 3 and zero == [] and core.media_slots() == 3
    # Still pinned: another prompt with the same key gets its own copy.
    hit, other, _, _ = core.claim_media(8, 0, key, 3)
    assert not hit and not set(other) & set(slots)
    driver.gpu.write_mm(slots, rows, 4)
    core.unpin(7, 0, True)
    core.unpin(8, 0, False)  # partly written, and never admitted
    # Cached, and held by no request: reclaimable, not in use.
    assert core.media_slots() == 0
    trace = run(driver, [spec])
    _check_oracle(trace, [spec])
    assert driver.mm_hits == 1 and driver.mm_claims == 0
    core.check()
    # Finished, the item stays cached and counts as free pages.
    assert core.media_slots() == 0 and driver.num_free_pages() == free
    # An unpin drops a claim whose request never came.
    core.claim_media(10, 0, key + 1, 2)
    assert core.media_slots() == 2
    core.unpin(10, 0, True)
    assert core.media_slots() == 0
    core.check()


def test_sleep_drops_cached_media():
    """Sleep mode discards the arena: a cached media item must not be hit
    after ``drop_cached_contents`` (it would read zeroed rows), with or
    without a prefix cache."""
    from engine_core_sim import PAD, VOCAB, media_items

    for prefix in (False, True):
        driver = RustDriver(pages=40, prefix=prefix, method="chunked_prefill",
                            mm_rows_per_slot=4, remote_media=True)
        core = driver.core
        image = [VOCAB + 100 + j for j in range(10)]
        head, tail = list(range(3, 15)), list(range(3, 9))
        spec = Spec(9, head + [PAD] * 10 + tail, 3, 0, hash_prompt=head + image + tail)
        (key, rows, _, _), = media_items(spec)
        _, slots, _, _ = core.claim_media(7, 0, key, 3)
        driver.gpu.write_mm(slots, rows, 4)
        core.unpin(7, 0, True)
        assert core.media_slots() == 0  # cached, held by nobody
        assert core.drop_cached_contents() >= 3
        core.check()
        hit, _, _, _ = core.claim_media(10, 0, key, 3)
        assert not hit
        core.unpin(10, 0, False)
        core.check()


@pytest.mark.parametrize("spec_k", [0, 3])
def test_host_buffers_collect_like_lists(spec_k):
    """A runner may hand the core its host buffers' bytes (sampled tokens,
    a speculative step's token grid, sampled-token logprobs) instead of
    lists: the front end receives the same packages either way."""
    specs = mm_workload(91)
    with_logprobs = {s.seq_id for s in specs if s.seq_id % 5 == 0}
    traces = []
    for host in (False, True):
        driver = RustDriver(pages=400, prefix=True, method="chunked_prefill", spec_k=spec_k,
                            logprobs=with_logprobs, host_buffers=host)
        traces.append(run(driver, specs))
    _check_oracle(traces[1], specs)
    assert traces[0].events == traces[1].events
    assert traces[0].packages == traces[1].packages
    from frontend_wire import decode_output

    sent = [lp for data in traces[1].packages for lp in (decode_output(data).logprobs or []) if lp]
    assert sent, "no sampled-token logprobs reached the front end"


@pytest.mark.parametrize("k,budget,count,scenario,expected", [
    (1, 3, 1, "accept", [False]),
    (3, 5, 1, "accept", [False]),
    (3, 6, 1, "accept", [False, True]),
    (7, 2, 1, "accept", [False]),
    (7, 8, 1, "accept", [False]),
    (7, 9, 1, "accept", [False]),
    (7, 10, 1, "accept", [False, True]),
    (7, 8, 2, "accept", [False, True]),
    (7, 8, 1, "partial", [False, False]),
    (3, 5, 1, "reject", [False] * 4),
    (3, 5, 1, "sample", [False]),
    (3, 6, 1, "sample", [False, True]),
    (3, 6, 1, "miss", [False, False]),
])
def test_verify_tail_chain(monkeypatch, k, budget, count, scenario, expected):
    """Prefill emits one token. Drain when the remaining budget fits one verify."""
    import engine_core_sim as sim
    from gllm._worker import Request
    from gllm.runtime.core_plan import Plan

    def propose(ctx):
        # Reject the third proposal once, forcing a non-chained continuation.
        if scenario == "reject" or (scenario == "partial" and len(ctx) == 35):
            return sim.model(ctx) + 1
        return sim.model(ctx)

    monkeypatch.setattr(sim, "draft", propose)
    driver = RustDriver(pages=256, prefix=False, method="chunked_prefill", spec_k=k,
                        state=2, maxp=128)
    driver.policy.speculate = lambda ids: True

    def can_chain(ids, top_ks):
        assert list(top_ks) == [10 if scenario == "sample" else 1] * len(ids)
        return scenario != "miss"

    driver.can_chain = can_chain
    chains = []
    launch = driver.launch

    def record(data, *args):
        plan = Plan(data)
        if plan["num_decode"]:
            chains.append(plan["chain"])
        launch(data, *args)

    driver.launch = record
    free = driver.num_free_pages()
    specs = [Spec(i + 1, [7] * 32, budget, 0) for i in range(count)]
    driver.embed.admit(specs, [])
    for s in specs:
        driver.added.add(s.seq_id)
        driver.core.add_request(Request(s.seq_id, s.prompt, [], budget, ignore_eos=True,
                                        temperature=0.6 if scenario == "sample" else 0, top_k=10))
    for _ in range(20):
        driver.tick([], [])
        if driver.idle():
            break
    assert driver.idle() and driver.num_free_pages() == free
    assert chains == expected
    for s in specs:
        assert driver.trace.outputs[s.seq_id] == oracle(s.prompt, budget)

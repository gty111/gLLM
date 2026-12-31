import gc
import json
from types import SimpleNamespace

import pytest
import torch

import gllm.structured_output as so
from staged_rows import commit, staged, structured_mask, structured_rows
from frontend_wire import records
from gllm.layers.sampler import Sampler
from gllm._worker import Request
from staged_steps import sample_rows

pytestmark = pytest.mark.core

SCHEMA = {
    "type": "object", "properties": {"answer": {"type": "integer"}},
    "required": ["answer"], "additionalProperties": False,
}


@pytest.fixture
def backend(monkeypatch):
    import xgrammar as xgr

    info = xgr.TokenizerInfo(
        [chr(i) for i in range(128)] + ["<eos>", "<think>", "</think>"],
        vocab_type=xgr.VocabType.RAW, stop_token_ids=[128],
    )
    compiler = xgr.GrammarCompiler(info, max_threads=1)
    monkeypatch.setattr(so, "compiler", lambda *args: compiler)
    return so.StructuredSampler(so.Grammars(lambda: None, 131))


def seq(spec=None, seq_id=0, **kw):
    s = Request(seq_id, [1], [128], 128, **kw,
                structured_output=spec or so.StructuredOutput(json.dumps(SCHEMA)))
    s.computed_token_num = 0
    s.to_compute_token_num = 1
    return s


def emit(backend, seqs, tokens, spans=None):
    """Sample ``tokens`` under the grammar; ``spans`` stage the rows when
    the records do not carry progress."""
    spans = seqs if spans is None else spans
    logits = torch.zeros(len(seqs), 131)
    for row, token in enumerate(tokens):
        logits[row, token] = 10
    active = backend.mask(logits, seqs, *structured_rows(spans))
    result = logits.argmax(-1)
    assert result.tolist() == tokens
    backend.record(active, result)
    for s in spans:
        s.computed_token_num += 1
    return result


def test_array_length_bounds_are_enforced(backend):
    schema = {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}
    a = seq(so.StructuredOutput(json.dumps(schema)))
    emit(backend, [a], [ord(c) for c in "["])

    def allowed(char):
        logits = torch.zeros(1, 131)
        structured_mask(backend, logits, [a])
        return logits[0, ord(char)] == 0

    emit(backend, [a], [ord("1")])
    assert allowed(",") and not allowed("]")
    for char in ", 2":
        emit(backend, [a], [ord(char)])
    assert allowed("]") and not allowed(",")


def test_batched_different_schemas_and_row_reorder(backend):
    a = seq()
    b = seq(so.StructuredOutput('{"const":{"other":true}}'), 1)
    outputs = ['{"answer":42}', '{"other":true}']
    for index in range(max(map(len, outputs)) + 2):
        rows = [a, b] if index % 2 else [b, a]
        emit(backend, rows, [ord(outputs[s.seq_id][index]) if index < len(outputs[s.seq_id]) else 128 for s in rows])


def test_illegal_token_mask_and_plain_row(backend):
    a, plain = seq(), seq(seq_id=1)
    plain.structured_output = None
    logits = torch.zeros(2, 131)
    active = structured_mask(backend, logits, [a, plain])
    assert torch.isneginf(logits[0, ord("x")])
    assert logits[0, ord("{")] == 0
    assert torch.equal(logits[1], torch.zeros(131))
    assert len(active) == 1


def test_authoritative_token_feedback_not_cpu_history(backend):
    a = seq(so.StructuredOutput('{"type":"string"}'))
    emit(backend, [a], [ord('"')])
    sampled = emit(backend, [a], [ord('x')])
    sampled[0] = ord('y')  # simulate the runner's TP broadcast
    emit(backend, [a], [ord('"')])
    assert backend.states[a].history == [ord('"'), ord('y')]
    assert a.token_ids == [1]  # overlap CPU token history deliberately unchanged


def test_async_feedback_waits_previous_copy_event(backend):
    a = seq()
    emit(backend, [a], [ord('{')])
    class Ready:
        waited = False
        def synchronize(self):
            self.waited = True
    ready = Ready()
    backend.states[a].pending = (torch.tensor(ord('{')), ready)
    emit(backend, [a], [ord('"')])
    assert ready.waited


def test_chunked_prefill_and_preemption(backend):
    a = seq()
    a.prompt_len = 3
    active = structured_mask(backend, torch.zeros(1, 131), [a])
    assert not active and not backend.states
    a.computed_token_num = 2
    emit(backend, [a], [ord('{')])
    emit(backend, [a], [ord('"')])
    # Recompute the first output's input; discard the optimistic second output.
    a.computed_token_num = 3
    emit(backend, [a], [ord('"')])
    assert backend.states[a].history == [ord('{')]


@pytest.mark.parametrize("prefilled", [True, False])
def test_reasoning_transition(backend, prefilled):
    a = seq(so.StructuredOutput('{"const":7}', 129, 130, prefilled, not prefilled))
    if not prefilled:
        emit(backend, [a], [129])
    for token in [ord('x'), 130, ord('7'), 128, 128]:
        emit(backend, [a], [token])


def test_request_lifetime_and_id_reuse(backend):
    a = seq()
    emit(backend, [a], [ord('{')])
    del a
    gc.collect()
    assert len(backend.states) == 0
    emit(backend, [seq()], [ord('{')])


def test_sampler_greedy_cannot_bypass_mask(backend):
    a = seq(temperature=0.0)
    sampler = Sampler()
    sampler._structured = backend
    sampler.bind(0, a)
    logits = torch.zeros(1, 131)
    logits[0, ord('x')] = 100
    logits[0, ord('{')] = 10
    data = SimpleNamespace(seqs=[a], **sample_rows([a], 131),
                           staged_rows=lambda: staged([a])["rows"])
    tokens, lp = sampler.forward_gpu(logits, data, True, 20)
    assert tokens.tolist() == [ord('{')]
    assert torch.isfinite(lp[0]).all()
    assert torch.isfinite(lp[1]).all()


def test_reprefill_feedback_does_not_replace_previous_committed_token(backend):
    a = seq()
    a.prompt_len = 3
    a.computed_token_num = 2
    tokens = emit(backend, [a], [ord('{')])
    backend.stage_feedback(tokens)
    previous = backend.states[a].pending
    a.computed_token_num = 0  # intermediate chunk after preemption
    active = structured_mask(backend, torch.zeros(1, 131), [a])
    assert active == []
    backend.record(active, torch.tensor([0]))
    backend.stage_feedback(torch.tensor([0]))
    assert backend.states[a].pending is previous


def test_reasoning_cannot_finish_before_answer(backend):
    a = seq(so.StructuredOutput('{"const":7}', 129, 130, True, False))
    logits = torch.zeros(1, 131)
    structured_mask(backend, logits, [a])
    assert torch.isneginf(logits[0, 128])
    assert logits[0, 130] == 0


class _Follower(SimpleNamespace):
    __hash__ = object.__hash__


def _follower(s):
    """What a later stage's record of ``s`` has: no prompt."""
    (follower,) = records([s])
    return _Follower(
        seq_id=follower.seq_id, slot=follower.slot, token_ids=None,
        prompt_len=follower.prompt_len, finish_tokens=follower.finish_tokens,
        structured_output=follower.structured_output)


@pytest.mark.parametrize("schema,text", [
    ({"type": "object", "properties": {"x": {"type": ["string", "null"]}},
      "required": ["x"], "additionalProperties": False}, '{"x":null}'),
    ({"type": "object", "properties": {"x": {"anyOf": [{"type": "integer"}, {"type": "boolean"}]}},
      "required": ["x"], "additionalProperties": False}, '{"x":true}'),
    ({"type": "object", "properties": {"x": {"$ref": "#/$defs/value"}},
      "$defs": {"value": {"type": "integer", "enum": [2, 4]}},
      "required": ["x"], "additionalProperties": False}, '{"x":4}'),
    ({"type": "object", "properties": {"x": {"type": "integer"}}}, '{}'),
    ({"type": "object", "properties": {"x": {"type": "integer"}}}, '{"extra":true}'),
])
def test_schema_subset_is_actually_enforced(backend, schema, text):
    jsonschema = pytest.importorskip("jsonschema")

    a = seq(so.StructuredOutput(json.dumps(schema)))
    for token in [*map(ord, text), 128]:
        emit(backend, [a], [token])
    jsonschema.validate(json.loads(text), schema)


def test_no_grammar_gpu_work_for_ordinary_requests(monkeypatch):
    sampler = Sampler()
    a = seq(temperature=0.0)
    a.structured_output = None
    monkeypatch.setattr(so.StructuredSampler, "__init__", lambda *a: pytest.fail("ordinary request initialized grammar"))
    sampler.bind(0, a)
    result = sampler.forward_gpu(torch.tensor([[0., 1.]]),
                                 SimpleNamespace(seqs=[a], **sample_rows([a], 2)))
    assert result.tolist() == [1]


def test_speculative_rejected_suffix_does_not_advance_grammar(backend):
    a = seq(so.StructuredOutput('{"const":{"x":1}}'))
    candidates = [[ord('{'), ord('x'), ord('!')]]
    logits = torch.zeros(3, 131)
    active = backend.mask_speculative(logits, [a], [1], candidates)
    assert torch.isneginf(logits[0, ord('x')])
    assert logits[0, ord('"')] == 0
    assert torch.isfinite(logits[1:]).all()  # unreachable, no all-inf softmax
    assert backend.states[a].history == []
    commit(backend, [a], active, [[ord('{')]], [ord('"')])
    assert backend.states[a].history == [ord('{')]
    # Next relay consumes the bonus once and sees only committed history.
    logits = torch.zeros(3, 131)
    active = backend.mask_speculative(
        logits, [a], [2], [[ord('"'), ord('x'), ord('"')]])
    assert logits[0, ord('x')] == 0
    assert logits[2, ord(':')] == 0
    commit(backend, [a], active, [[ord('"'), ord('x'), ord('"')]], [ord(':')])
    assert backend.states[a].history == list(map(ord, '{"x"'))
    # Relay-to-plain handoff stages ':' as the next uncached token.
    a.computed_token_num = 5
    logits = torch.zeros(1, 131)
    structured_mask(backend, logits, [a])
    assert backend.states[a].history == list(map(ord, '{"x":'))
    assert logits[0, ord('1')] == 0


def test_speculative_thinking_boundary_eos_and_preemption(backend):
    a = seq(so.StructuredOutput('{"const":7}', 129, 130, True))
    logits = torch.zeros(3, 131)
    active = backend.mask_speculative(logits, [a], [1], [[ord('a'), 130, ord('7')]])
    assert torch.isneginf(logits[0, 128])
    assert logits[1, ord('7')] == 0 and torch.isneginf(logits[1, ord('x')])
    assert logits[2, 128] == 0
    commit(backend, [a], active, [[ord('a'), 130, ord('7')]], [128])
    # A preempted context can rewind beyond the end-thinking boundary.
    backend.mask_speculative(torch.zeros(1, 131), [a], [1], [[ord('b')]])
    assert backend.states[a].history == [] and backend.states[a].thinking


def test_speculative_mixed_rows_and_prior_plain_pending(backend):
    a, plain = seq(so.StructuredOutput('{"const":12}')), seq(seq_id=1)
    plain.structured_output = None
    emit(backend, [a], [ord('1')])
    logits = torch.zeros(4, 131)
    active = backend.mask_speculative(logits, [plain, a], [1, 2],
                                      [[0, 0], [ord('2'), 128]])
    assert torch.isfinite(logits[:2]).all()
    assert logits[2, 128] == 0
    assert torch.isneginf(logits[3, ord('x')])
    commit(backend, [plain, a], active, [[0], [ord('2'), 128]], [0, 128])
    assert backend.states[a].history == [ord('1'), ord('2'), 128]


def test_grammar_valid_but_target_rejected_draft_does_not_leak(backend):
    a = seq(so.StructuredOutput('{"enum":["abc","adc"]}'))
    logits = torch.zeros(3, 131)
    active = backend.mask_speculative(logits, [a], [1], [list(map(ord, '"ad'))])
    assert logits[1, ord('b')] == logits[1, ord('d')] == 0
    # Target chooses b, not grammar-valid d. Only quote+a were accepted.
    commit(backend, [a], active, [list(map(ord, '"a'))], [ord('b')])
    logits = torch.zeros(1, 131)
    backend.mask_speculative(logits, [a], [3], [[ord('b')]])
    assert logits[0, ord('c')] == 0
    assert torch.isneginf(logits[0, ord('d')])
    assert backend.states[a].history == list(map(ord, '"a'))


def completion(grid, seq_ids=(0,)):
    from gllm.speculative.async_state import MtpAsyncCompletion

    calls = []
    owner = SimpleNamespace(_host=[torch.tensor(grid)], _release=lambda slot: calls.append("release"))
    ready = SimpleNamespace(synchronize=lambda: calls.append("wait"))
    return MtpAsyncCompletion(owner, 0, seq_ids, len(grid), ready), calls


def test_acceptance_read_does_not_release_completion_ring():
    pending, calls = completion([[2, 10, 11, 12, -1]])
    assert pending.read() == ([2], [[11, 12]])
    assert pending.consumed_inputs() == [10]
    assert calls == ["wait"]
    assert pending.collect() == ([2], [[11, 12]])
    assert calls == ["wait", "release"]


def test_async_mask_uses_acceptance_not_scheduler_placeholders(backend):
    a = seq(so.StructuredOutput('{"enum":["abc","adc"]}'))
    active = backend.mask_speculative(torch.zeros(3, 131), [a], [1], [list(map(ord, '"ad'))])
    # x1 '"' consumed, draft 'a' accepted, bonus 'b' emitted.
    pending, calls = completion([[2, ord('"'), ord('a'), ord('b'), -1]])
    backend.record_speculative(active, pending)
    logits = torch.zeros(2, 131)
    next_active = backend.mask_speculative(logits, [a], [3], [[ord('b'), ord('c')]])
    assert backend.states[a].history == list(map(ord, '"a'))
    assert logits[0, ord('c')] == 0 and torch.isneginf(logits[0, ord('d')])
    assert calls == ["wait"]  # grammar didn't retire the scheduler's batch
    successor, _ = completion([[2, ord('b'), ord('c'), ord('"'), -1]])
    backend.record_speculative(next_active, successor)
    backend.finish_speculative([a], pending)  # collecting N must not commit N+1
    assert backend.states[a].history == list(map(ord, '"a'))
    pending.collect()
    backend.finish_speculative([a], successor)
    backend.finish_speculative([a], successor)  # idempotent across drain/barrier
    assert backend.states[a].history == list(map(ord, '"abc'))
    a.computed_token_num = 5  # next ordinary sample consumes the emitted bonus
    logits = torch.zeros(1, 131)
    structured_mask(backend, logits, [a])
    assert logits[0, 128] == 0
    assert backend.states[a].history == list(map(ord, '"abc"'))


def test_async_completed_prefill_does_not_consume_x1_twice(backend):
    a = seq(so.StructuredOutput('{"const":12}'))
    emit(backend, [a], [ord('1')])
    logits = torch.zeros(2, 131)
    active = backend.mask_speculative(logits, [a], [1], [[ord('1'), ord('2')]])
    assert backend.states[a].history == []
    pending, _ = completion([[2, ord('1'), ord('2'), 128, -1]])
    backend.record_speculative(active, pending)
    backend.finish_speculative([a], pending)
    assert backend.states[a].history == [ord('1'), ord('2')]


def test_async_completion_remap_keeps_per_request_row_identity(backend):
    a, b = seq(so.StructuredOutput('{"const":12}')), seq(so.StructuredOutput('{"const":34}'), 1)
    active = backend.mask_speculative(torch.zeros(4, 131), [a, b], [1, 1],
                                      [[ord('1'), ord('2')], [ord('3'), ord('4')]])
    # Both rows reject their draft and emit the target bonus instead.
    pending, calls = completion(
        [[1, ord('1'), ord('2'), -1], [1, ord('3'), ord('4'), -1]], seq_ids=(0, 1)
    )
    backend.record_speculative(active, pending)
    logits = torch.zeros(2, 131)
    backend.mask_speculative(logits, [b, a], [2, 2], [[ord('4')], [ord('2')]])
    assert backend.states[a].history == [ord('1')]
    assert backend.states[b].history == [ord('3')]
    assert calls == ["wait"]
    assert (logits[:, 128] == 0).all()


@pytest.mark.parametrize("follower,chunk_end,thinking", [
    (False, 1, False), (True, 4, False), (False, 4, True),
])
def test_reprefill_keeps_grammar_on_the_same_record(backend, follower, chunk_end, thinking):
    """A preemption keeps the request's slot, so the record (a later
    stage's included) and its grammar outlive it: the re-prefill's spans
    alone bring the grammar back to the committed outputs."""
    spec = so.StructuredOutput(json.dumps(SCHEMA), 129, 130, thinking)
    s = seq(spec)
    current = s
    if follower:
        current = _follower(s)
        assert current.token_ids is None
    # The plan's rows; a later stage's record carries no progress.
    span = SimpleNamespace(computed_token_num=0, to_compute_token_num=1,
                           prompt_len=current.prompt_len)
    prefix = ([ord('x'), 130] if thinking else []) + list(map(ord, '{"answer":'))
    for token in prefix:
        emit(backend, [current], [token], [span])
    # Preempted: the plan prefills the prompt and the committed outputs
    # again; only its final chunk samples.
    total = current.prompt_len + len(prefix)
    span.prompt_len = total
    span.computed_token_num, span.to_compute_token_num = 0, chunk_end
    assert backend.mask(torch.zeros(1, 131), [current], *structured_rows([span])) == []
    span.computed_token_num, span.to_compute_token_num = chunk_end, total - chunk_end
    logits = torch.zeros(1, 131)
    active = backend.mask(logits, [current], *structured_rows([span]))
    assert backend.states[current].history == prefix
    assert not backend.states[current].thinking
    assert logits[0, ord('4')] == 0
    assert torch.isneginf(logits[0, ord('{')])
    backend.record(active, torch.tensor([ord('4')]))
    backend.stage_feedback(torch.tensor([ord('4')]))

    # The first ordinary decode must consume the new sample exactly once.
    span.computed_token_num, span.to_compute_token_num = total, 1
    emit(backend, [current], [ord('2')], [span])
    emit(backend, [current], [ord('}')], [span])
    emit(backend, [current], [128], [span])


def test_reprefill_same_object_discards_uncommitted_feedback(backend):
    s = seq()
    prefix = list(map(ord, '{"answer":1'))
    for token in prefix:
        emit(backend, [s], [token])
    emit(backend, [s], [ord('2')])  # overlap sample not committed by scheduler
    previous_state = backend.states[s]
    # Preempted: the whole committed history is prefilled again.
    total = s.prompt_len + len(prefix)
    span = SimpleNamespace(computed_token_num=0, to_compute_token_num=total, prompt_len=total)
    emit(backend, [s], [ord('}')], [span])
    assert backend.states[s] is previous_state
    assert previous_state.history == prefix


@pytest.mark.parametrize("value", [
    {"type": "integer", "const": 1, "enum": [1, 2]},
    {"$ref": "#/$defs/X", "description": "An integer"},
])
def test_supported_schema_combinations_still_enforced(backend, value):
    schema = {"type": "object", "properties": {"x": value}, "required": ["x"],
              "additionalProperties": False, "$defs": {"X": {"type": "integer", "enum": [1, 2]}}}
    s = seq(so.StructuredOutput(json.dumps(schema)))
    for token in [*map(ord, '{"x":1}'), 128]:
        emit(backend, [s], [token])


def test_threads_fill_the_masks_one_would(backend, monkeypatch):
    """Threads fill the same masks, whatever else a row's state adds to them:
    finished and thinking rows, unconstrained ones, and drafts that end at an
    illegal token."""
    thinking = so.StructuredOutput(json.dumps(SCHEMA), think_start=129, think_end=130, thinking=True)
    may_think = so.StructuredOutput(json.dumps(SCHEMA), think_start=129, think_end=130, allow_think_start=True)
    text = [ord(c) for c in '{"answer": 12}'] + [128]

    def masks(thread_rows):
        monkeypatch.setattr(so, "_THREAD_ROWS", thread_rows)
        seqs, positions, candidates = [], [], []
        for i in range(48):
            done = i % len(text)
            s = seq((None, thinking, may_think)[i % 3], seq_id=i) if i % 7 else Request(i, [1], [128], 128)
            if i % 7 and i % 3 != 1:
                state = backend._state(s)
                for token in text[:done]:
                    state.accept(token)
                    state.history.append(token)
            else:
                done = 0
            seqs.append(s)
            positions.append(1 + done)
            draft = (text + [128] * 3)[done:done + 4]
            candidates.append(draft if i % 5 else [draft[0], ord("~"), *draft[2:]])
        ends = positions
        _, plain = backend.prepare(seqs, ends, [True] * 48, 131, torch.device("cpu"))
        active, verify = backend.speculative_mask(seqs, positions, candidates, 48 * 4, 131, False)
        return plain, verify, [row for row, _ in active]

    alone, batched = masks(10 ** 9), masks(1)
    assert torch.equal(alone[0], batched[0])
    assert torch.equal(alone[1], batched[1])
    assert alone[2] == batched[2] and len(alone[2]) == 41
    assert (alone[0] != -1).any(1).sum() == 41 and (alone[1] == 0).any()

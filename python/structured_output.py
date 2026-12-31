"""Request-local JSON constrained decoding. No model-specific forward changes.

Only serializable specifications cross worker boundaries. Compilers are cached
per process; mutable matchers belong to sequences on the sampling rank. The
sampler consumes its previous *authoritative* GPU token, not the scheduler's
potentially lagging overlap placeholders.
"""

import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from weakref import WeakKeyDictionary

import torch
from logger import logger


@lru_cache(maxsize=4)
def compiler(tokenizer, vocab_size, stop_tokens):
    import xgrammar as xgr

    info = xgr.TokenizerInfo.from_huggingface(
        tokenizer, vocab_size=vocab_size, stop_token_ids=list(stop_tokens)
    )
    return xgr.GrammarCompiler(info, max_threads=2, cache_limit_bytes=64 * 1024 * 1024)


@dataclass(frozen=True)
class StructuredOutput:
    schema: str | None
    think_start: int | None = None
    think_end: int | None = None
    thinking: bool = False
    allow_think_start: bool = False
    prefix_tail: tuple[int, ...] = ()
    tag: str | None = None


def _compile(schema, tag, grammar_compiler):
    """The compiled grammar of a request's constraint. The front end checked
    it, so what the compiler still refuses is told to the client."""
    try:
        if tag is not None:
            return grammar_compiler.compile_structural_tag(tag)
        return grammar_compiler.compile_json_schema(schema, strict_mode=False)
    except Exception as exc:
        raise ValueError(f"Invalid structured output constraint: {exc}") from exc


class Grammars:
    """Compiles output constraints on background threads.

    A schema can take seconds to compile, so nothing on the worker's loop may
    wait for one: the first stage admits a request only once its grammar is
    ready (``Worker._hold_for_grammars``), and every rank that samples starts
    compiling when it first hears of the request. Compiling releases the GIL.
    Methods are for the worker's own thread.
    """

    THREADS = 4
    # Compiled grammars kept for requests to come, by their reported size.
    CACHE_BYTES = 64 * 1024 * 1024
    # A compile slower than this is worth a log line.
    SLOW_SECONDS = 1.0

    def __init__(self, load_tokenizer, vocab_size, stop_tokens=()):
        self._load_tokenizer = load_tokenizer
        self._vocab_size = vocab_size
        self._stop_tokens = stop_tokens
        self._tokenizer = None
        # Guards the tokenizer and the building of a compiler.
        self._lock = threading.Lock()
        self._pool = None
        self._recent: "OrderedDict[tuple, Future]" = OrderedDict()
        # The grammar of each live request, whatever the cache drops.
        self._held = WeakKeyDictionary()

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            with self._lock:
                return self._get_tokenizer()
        return self._tokenizer

    def _get_tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = self._load_tokenizer()
        return self._tokenizer

    def _submit(self, fn, *args) -> Future:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(self.THREADS, thread_name_prefix="grammar")
        return self._pool.submit(fn, *args)

    def _build(self, schema, tag, stops):
        with self._lock:
            tokenizer = self._get_tokenizer()
            if schema is None and tag is None:
                return None  # only the reasoning guard, which needs the tokenizer
            grammar_compiler = compiler(tokenizer, self._vocab_size, stops)
        start = time.perf_counter()
        ctx = _compile(schema, tag, grammar_compiler)
        elapsed = time.perf_counter() - start
        if elapsed > self.SLOW_SECONDS:
            logger.info("Compiled a grammar of %d characters in %.1fs", len(tag or schema), elapsed)
        return ctx

    def _warm_up(self):
        start = time.perf_counter()
        # Mostly Python: let the worker's loop take the GIL back sooner than
        # after the usual 5 ms, each time a step needs it.
        interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-4)
        try:
            stops = set(self._stop_tokens)
            eos = self.tokenizer.eos_token_id
            if eos is not None:
                stops.add(eos)
            # Any object: also the grammar of ``json_object``.
            self._build('{"type":"object"}', None, tuple(sorted(stops)))
        except Exception as exc:
            logger.warning("Structured output is not warmed up: %s: %s", type(exc).__name__, exc)
        else:
            logger.info("Structured output ready in %.1fs", time.perf_counter() - start)
        sys.setswitchinterval(interval)

    def warm_up(self) -> None:
        """Load the tokenizer and build the usual compiler in the background."""
        self._submit(self._warm_up)

    def compile(self, schema, tag, stop_tokens) -> Future:
        """The compiled grammar, started now unless it is known."""
        key = (schema, tag, tuple(sorted(set(stop_tokens))))
        future = self._recent.get(key)
        if future is None or (future.done() and future.exception() is not None):
            future = self._recent[key] = self._submit(self._build, *key)
        self._recent.move_to_end(key)
        self._trim()
        return future

    def _trim(self) -> None:
        done = [(k, f) for k, f in self._recent.items() if f.done()]
        sizes = {}
        for key, future in done:
            if future.exception() is not None:
                sizes[key] = 0
            else:
                ctx = future.result()
                sizes[key] = 0 if ctx is None else ctx.memory_size_bytes
        total = sum(sizes.values())
        newest = next(reversed(self._recent))
        for key, _ in done:
            if total <= self.CACHE_BYTES and len(self._recent) <= 256:
                break
            if key != newest:
                total -= sizes[key]
                del self._recent[key]

    def request(self, seq) -> Future:
        """The grammar of ``seq``'s output constraint, kept while it lives."""
        future = self._held.get(seq)
        if future is None:
            spec = seq.structured_output
            future = self._held[seq] = self.compile(spec.schema, spec.tag, seq.finish_tokens)
        return future


class _State:
    def __init__(self, ctx, spec, stops, tokenizer=None):
        self.ctx, self.spec, self.stops = ctx, spec, stops
        self.tokenizer = tokenizer
        self.history = []
        self.pending = None
        self.spec_pending = None
        self.reset()

    def reset(self):
        import xgrammar as xgr

        self.matcher = xgr.GrammarMatcher(self.ctx, override_stop_tokens=self.stops) if self.ctx is not None else None
        self.guard = None
        if self.tokenizer is not None and (self.ctx is None or (
                self.spec.tag is not None and (self.spec.thinking or self.spec.allow_think_start))):
            from gllm._worker import ReasoningGuard

            self.guard = ReasoningGuard(
                self.tokenizer, prefilled=self.spec.thinking, prefix=self.spec.prefix_tail,
            )
        self.thinking = self.spec.thinking
        self.allow_start = self.spec.allow_think_start

    def accept(self, token):
        if self.guard is not None:
            if self.matcher is not None and self.guard.in_content:
                if not self.matcher.is_terminated() and not self.matcher.accept_token(token):
                    raise RuntimeError(f"Structured output sampled an invalid token: {token}")
            else:
                content = self.guard.accept(token)
                if self.matcher is not None and content and not self.matcher.accept_string(content):
                    raise RuntimeError("Invalid structured content after reasoning boundary")
            return
        if self.matcher is not None and self.matcher.is_terminated():
            return  # overlap can run past EOS before retirement
        if self.thinking:
            if token == self.spec.think_end:
                self.thinking = False
            return
        if self.allow_start and token == self.spec.think_start:
            self.allow_start = False
            self.thinking = True
            return
        self.allow_start = False
        if self.matcher is not None and not self.matcher.accept_token(token):
            raise RuntimeError(f"Structured output sampled an invalid token: {token}")

    def advance(self, position, previous=None):
        if previous is not None:
            self.history.append(previous)
        # Re-prefill after preemption may discard an optimistic overlap suffix.
        if position < len(self.history):
            self.history = self.history[:position]
            self.reset()
            for token in self.history:
                self.accept(token)
        elif position > len(self.history):
            raise RuntimeError(
                f"Structured output lost its sampled-token history: position={position}, "
                f"history={len(self.history)}, previous={previous}"
            )
        elif previous is not None:
            self.accept(previous)

    def mask_rule(self):
        """How this state constrains its next token: ``(fill, allow, forbid)``.
        The matcher writes the row if ``fill``; then ``allow`` tokens are
        added and ``forbid`` ones removed. A row starts out allowing all."""
        if self.guard is not None:
            if self.matcher is None or not self.guard.in_content:
                if self.matcher is not None and not self.guard.started:
                    start = self.spec.think_start
                    return True, () if start is None else (start,), ()
                closed = self.guard.allows_eos and self.matcher is None
                return False, (), () if closed else self.stops
            # Reasoning is closed; the tool grammar owns every subsequent token.
            return True, (), ()
        if self.thinking:
            return False, (), self.stops
        if self.matcher is None:
            return False, (), ()
        return True, (self.spec.think_start,) if self.allow_start else (), ()


# Rows a thread fills at least: a matcher takes 2 to 17 us for its row, handing
# rows to a thread some 40 us. More threads than this gain little.
_THREAD_ROWS = 32
_MAX_THREADS = 4


@lru_cache(maxsize=1)
def _fill_threads() -> ThreadPoolExecutor:
    """Standing threads: xgrammar's own are created anew by every call, which
    costs more than filling a batch of cheap rows."""
    return ThreadPoolExecutor(_MAX_THREADS - 1, thread_name_prefix="mask")


@lru_cache(maxsize=1)
def _batch_matcher():
    import xgrammar as xgr

    return xgr.BatchGrammarMatcher(max_threads=1)


def _run_matchers(matchers, mask, rows) -> None:
    """Each matcher writes its row of ``mask``, without the GIL."""
    fill = _batch_matcher().batch_fill_next_token_bitmask
    n = max(1, min(_MAX_THREADS, len(rows) // _THREAD_ROWS))
    others = [_fill_threads().submit(fill, matchers[k::n], mask, rows[k::n]) for k in range(1, n)]
    fill(matchers[::n], mask, rows[::n])
    for part in others:
        part.result()


def _set_tokens(mask, row, tokens, allowed: bool) -> None:
    for token in tokens:
        bit = (1 << (token % 32)) if token % 32 != 31 else -(1 << 31)
        if allowed:
            mask[row, token // 32] |= bit
        else:
            mask[row, token // 32] &= ~bit


def fill_masks(mask, rows) -> None:
    """Write the allowed tokens of ``rows``, ``(row, state)`` pairs, into
    ``mask``, whose rows allow everything so far."""
    matchers, at, edits = [], [], []
    for row, state in rows:
        fill, allow, forbid = state.mask_rule()
        if fill and state.matcher.is_terminated():
            mask[row].zero_()
            fill, allow = False, state.stops
        if fill:
            matchers.append(state.matcher)
            at.append(row)
        edits.append((row, allow, forbid))
    if at:
        _run_matchers(matchers, mask, at)
    for row, allow, forbid in edits:
        _set_tokens(mask, row, allow, True)
        _set_tokens(mask, row, forbid, False)


class StructuredSampler:
    def __init__(self, grammars):
        self.grammars = grammars
        self.states = WeakKeyDictionary()
        self._gpu_mask = None
        self._feedback_rows = []

    def _state(self, seq):
        state = self.states.get(seq)
        if state is None:
            # Ready by now on the rank that admitted the request; a TP peer or
            # a later stage started at the same time and may still finish it.
            ctx = self.grammars.request(seq).result()
            state = self.states[seq] = _State(
                ctx, seq.structured_output, seq.finish_tokens, self.grammars.tokenizer)
        return state

    @staticmethod
    def stage_speculative_inputs(context_lens, x1, drafts, stream=None):
        """Queue candidate feedback BEFORE target verify, not behind it."""
        packed = torch.cat((context_lens[:, None], x1[:, None], drafts), dim=1)
        if stream is None:
            return packed.cpu(), None
        host = torch.empty(packed.shape, dtype=packed.dtype, pin_memory=True)
        stream.wait_stream(torch.cuda.current_stream(packed.device))
        with torch.cuda.stream(stream):
            host.copy_(packed, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record()
        packed.record_stream(stream)
        return host, ready

    def record_speculative(self, active, completion):
        for row, state in active:
            if state.spec_pending is not None:
                raise RuntimeError("Unconsumed structured MTP acceptance")
            state.spec_pending = (completion, row)

    def finish_speculative(self, seqs, completion=None):
        """Advance grammar only; do not compact scheduler placeholders/free KV."""
        for seq in seqs:
            state = self.states.get(seq)
            if state is None or state.spec_pending is None:
                continue
            pending, row = state.spec_pending
            if completion is not None and pending is not completion:
                continue  # the successor already registered a newer completion
            _, committed = pending.read()
            emitted = committed[row]
            consumed = [pending.consumed_inputs()[row]] + emitted[:-1]
            for token in consumed:
                state.accept(token)
                state.history.append(token)
            # The bonus was emitted but not consumed yet, like a plain sample.
            state.pending = torch.tensor(emitted[-1], dtype=torch.int64)
            state.spec_pending = None

    def mask_speculative(self, logits, seqs, positions, candidates):
        """Mask target distributions after each verify input [x1, d1, ...].

        ``positions`` holds each row's cached context length (the outputs
        before x1, after its prompt), staged on the device and authoritative
        while records do not follow progress. Fork parsing state, not
        committed history. An unconstrained draft is a
        valid proposal q: masking target p before its sampling transforms makes
        illegal drafts reject with probability one, using the original q in
        the usual acceptance/residual calculation.
        """
        import xgrammar as xgr

        active, mask = self.speculative_mask(
            seqs, positions, candidates, len(logits), logits.shape[-1], logits.is_cuda)
        xgr.apply_token_bitmask_inplace(logits, mask.to(logits.device, non_blocking=logits.is_cuda))
        return active

    def speculative_mask(self, seqs, positions, candidates, rows, vocab_size, pin_memory):
        """The host half of :meth:`mask_speculative`: the constrained rows, and
        each logits row's allowed tokens."""
        import copy

        width = (vocab_size + 31) // 32
        mask = torch.full((rows, width), -1, dtype=torch.int32, pin_memory=pin_memory)
        active, trials = [], []
        self.finish_speculative(seqs)
        for i, (seq, tokens) in enumerate(zip(seqs, candidates)):
            if getattr(seq, "structured_output", None) is None:
                continue
            state = self._state(seq)
            # The pending token is this verify's x1 unless the history lacks
            # it: leave x1 to the trial matcher.
            position = positions[i] - seq.prompt_len
            previous = None
            if position > len(state.history) and state.pending is not None:
                value = state.pending
                if isinstance(value, tuple):
                    value, ready = value
                    ready.synchronize()
                if value.is_cuda:
                    raise RuntimeError("Structured feedback was not staged")
                previous = int(value)
            state.advance(position, previous)
            state.pending = None
            trial = copy.copy(state)
            trial.matcher = state.matcher.fork() if state.matcher is not None else None
            trial.guard = state.guard.fork() if state.guard is not None else None
            trials.append((i * len(tokens), tokens, trial))
            active.append((i, state))
        cells = mask.numpy()
        # A row's mask decides whether the token after it is reachable, so the
        # requests go through their tokens side by side.
        for j in range(len(candidates[0]) if trials else 0):
            reached = []
            for first, tokens, trial in trials:
                token = tokens[j]
                if j and not (cells[first + j - 1, token // 32] >> (token % 32)) & 1:
                    # Unreachable suffix: the preceding p assigns this draft
                    # zero mass. Leave finite logits to avoid NaN softmax rows.
                    continue
                trial.accept(token)
                reached.append((first, tokens, trial))
            trials = reached
            fill_masks(mask, [(first + j, trial) for first, _, trial in trials])
        return active, mask

    def mask(self, logits, seqs, ends, samples):
        prepared = self.prepare(seqs, ends, samples, logits.shape[-1], logits.device)
        return self.apply(logits, prepared)

    def prepare(self, seqs, ends, samples, vocab_size, device):
        """CPU grammar-ready boundary, after forward submission, before sampling.

        ``ends[row]`` is where the row's input ends and ``samples[row]``
        whether its sample counts, as the step staged them. A request's
        grammar state outlives a preemption: the re-prefill's final chunk
        ends after the committed outputs, so :meth:`_State.advance` drops
        any discarded overlap sample and keeps the rest."""
        active = []
        for row, seq in enumerate(seqs):
            if getattr(seq, "structured_output", None) is None or not samples[row]:
                continue  # intermediate prefill samples are discarded
            state = self._state(seq)
            active.append((row, int(ends[row]) - seq.prompt_len, state))
        if not active:
            return None
        # One batched feedback transfer. These views refer to the returned token
        # tensor, which the runner's TP broadcast overwrites with its authority.
        pending = [s.pending for _, _, s in active if s.pending is not None]
        previous = []
        waited = set()
        for value in pending:
            if isinstance(value, tuple):
                value, ready = value
                if ready not in waited:
                    ready.synchronize()
                    waited.add(ready)
            elif value.is_cuda:
                raise RuntimeError("Structured GPU feedback must be staged after token broadcast")
            previous.append(int(value))
        previous = iter(previous)
        width = (vocab_size + 31) // 32
        if (self._gpu_mask is None or self._gpu_mask.shape[0] < len(seqs)
                or self._gpu_mask.shape[1] != width
                or self._gpu_mask.device != device):
            self._gpu_mask = torch.empty((len(seqs), width), dtype=torch.int32, device=device)
        # CPU masks belong to batches, not the sampler. Mutating one reusable
        # pinned mask required waiting for an unrelated PP microbatch's H2D.
        # PyTorch's pinned allocator tracks non-blocking copies, so releasing
        # this tensor after apply() is safe without a host-side stream wait.
        mask = torch.full((len(seqs), width), -1, dtype=torch.int32,
                          pin_memory=device.type == "cuda")
        for row, position, state in active:
            state.advance(position, next(previous) if state.pending is not None else None)
            state.pending = None
        fill_masks(mask, [(row, state) for row, _, state in active])
        return active, mask

    def apply(self, logits, prepared):
        """GPU-only mask application; no token feedback wait inside sampling."""
        if prepared is None:
            return []
        import xgrammar as xgr

        active, mask = prepared
        device_mask = self._gpu_mask[:len(mask)]
        # Never block on the CURRENT forward stream: under PP it can be waiting
        # for activations while earlier stages need us to post token feedback.
        # Each prepared batch owns a distinct, immutable-after-copy host mask.
        device_mask.copy_(mask, non_blocking=logits.is_cuda)
        xgr.apply_token_bitmask_inplace(logits, device_mask)
        return active

    def record(self, active, tokens):
        self._feedback_rows = [(row, state) for row, _, state in active]
        for row, _, state in active:
            state.pending = tokens[row]

    def stage_feedback(self, tokens, stream=None):
        """Called by the runner AFTER its authoritative TP token broadcast."""
        rows, self._feedback_rows = self._feedback_rows, []
        if not rows:
            return
        # Only rows sampled in this batch own new feedback. Intermediate
        # re-prefill rows must not overwrite a sequence's earlier pending token
        # with the discarded sample from a prompt chunk.
        # Reuse the runner's pre-existing D2H stream. CUDA streams are pooled:
        # a late allocation after graph capture can alias a live forward/P2P
        # stream and introduce a cross-batch dependency cycle.
        if stream is None:
            host = tokens.cpu()
            for row, state in rows:
                state.pending = host[row]
            return
        host = torch.empty(tokens.shape, dtype=tokens.dtype, device="cpu", pin_memory=True)
        stream.wait_stream(torch.cuda.current_stream(tokens.device))
        with torch.cuda.stream(stream):
            host.copy_(tokens, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record()
        tokens.record_stream(stream)
        for row, state in rows:
            state.pending = (host[row], ready)

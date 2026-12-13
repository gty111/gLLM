from typing import List, Optional


def resolve_output_len(prompt_len: int, output_len: Optional[int], model_max_length: int) -> int:
    """Resolve an omitted generation budget without exceeding the context window."""
    remaining = model_max_length - prompt_len
    if remaining <= 0:
        raise ValueError(
            f"Input length ({prompt_len}) leaves no output space in the "
            f"model's context window ({model_max_length})."
        )
    if output_len is None:
        return remaining
    if output_len <= 0:
        raise ValueError("Output length must be positive.")
    if output_len > remaining:
        raise ValueError(
            f"Requested {prompt_len} input + {output_len} output tokens exceeds "
            f"the model's context window ({model_max_length})."
        )
    return output_len


class RequestCapacityError(RuntimeError):
    """A request cannot make progress with the available cache capacity.

    ``code`` is the OpenAI-style error code reported to the client (HTTP 503).
    """

    def __init__(self, message: str = "", code: str = "cache_capacity_exceeded"):
        super().__init__(message)
        self.code = code


class GenerationSequence:
    def __init__(
        self,
        seq_id,
        token_ids,
        finish_tokens,
        output_len: int,
        ignore_eos=False,
        temperature=0.6,
        top_p=0.9,
        top_k=10,
        repetition_penalty=1.0,
        mm_contents=None,
        logprobs_enabled=False,
        num_top_logprobs=0,
        prompt_logprobs_enabled=False,
        num_prompt_logprobs=0,
        structured_output=None,
    ):
        self.seq_id = seq_id
        self.structured_output = structured_output
        self.token_ids: List[int] = token_ids
        # ``raw_prompt_len`` is the *original* prompt length, fixed for the
        # whole lifetime of the request. ``prompt_len`` is the dynamic prefill
        # boundary used to distinguish prefill vs decode (see
        # ``computed_prompt``); it starts equal to ``raw_prompt_len`` but is
        # bumped to ``len(token_ids)`` on preempt because the already-generated
        # tokens must be re-prefilled from scratch. Always use
        # ``raw_prompt_len`` for output-length / usage accounting.
        self.raw_prompt_len = len(token_ids)
        self.prompt_len = len(token_ids)
        self.prompt = ""
        self.output = ""
        self.ignore_eos = ignore_eos
        self.finish_tokens: List[int] = finish_tokens
        # The engine resolves the budget using the actual prompt and context
        # lengths before constructing a sequence. Profiling callers pass an
        # explicit budget as well; there is no context-independent fallback.
        self.output_len = output_len
        self.cur_length = self.prompt_len
        self.temperature = temperature
        self.top_p = top_p
        # Normalize once so ordinary and speculative sampling agree: zero
        # temperature requests are greedy regardless of model sampling defaults.
        # The front end sends ``top_k <= 0`` for "no top-k limit"; every sampler
        # here spells that ``-1``. A ``0`` reaching a renorm kernel keeps no
        # token, which zeroes the MTP draft distribution ``q``.
        if top_k is None or top_k <= 0:
            top_k = -1
        self.top_k = 1 if temperature == 0 else top_k
        self.repetition_penalty = repetition_penalty
        # Per-token logprobs (OpenAI ``logprobs``). ``logprobs_enabled`` turns
        # the (gated) log_softmax + top-k on for this seq; ``num_top_logprobs``
        # is how many alternative tokens to report alongside the sampled one
        # (0 => only the sampled token's logprob). The computed per-step values
        # travel with the sampled tokens (runner ``_last_logprobs`` -> scheduler
        # -> IPC package), so no per-seq scratch slot is needed.
        self.logprobs_enabled = logprobs_enabled
        self.num_top_logprobs = num_top_logprobs
        # Prompt-token logprobs (``prompt_logprobs``). Accumulated on the
        # worker across (possibly chunked) prefill into ``prompt_logprobs_data``
        # -- a list of length ``raw_prompt_len`` where index 0 is ``None`` (no
        # preceding context) and later entries are
        # ``(token_id, logprob, top_ids, top_vals)``. Sent to the frontend once
        # via the IPC package on the step the prompt finishes prefill;
        # ``_prompt_logprobs_sent`` guards against re-sending on later decodes.
        self.prompt_logprobs_enabled = prompt_logprobs_enabled
        self.num_prompt_logprobs = num_prompt_logprobs
        self.prompt_logprobs_data = None
        self._prompt_logprobs_sent = False
        # used for prefix cache and chunked prefill
        self.computed_token_num = 0
        self.to_compute_token_num = 0
        self.is_abort = False
        self.mm_contents = mm_contents
        # used to remove redundant token_ids
        self.to_compute_tokens = None
        # True only between overlap-MTP's optimistic fixed-width reservation
        # and its variable-width accept finalize.  Prefix-cache allocation must
        # not hash the temporary ``-1`` token placeholders in that interval.
        self._mtp_async_pending: bool = False
        # Persistent per-seq slot in the repetition-penalty mask pool
        # (``MemoryManager._rep_pool``). ``None`` means no slot yet / the seq
        # has ``repetition_penalty == 1.0`` and needs none. ``rep_filled`` is
        # the number of ``token_ids`` already scattered into that pool row, so
        # each decode step only scatters the newly appended token(s) instead
        # of rebuilding the seq's whole history. Reset on free/preempt.
        self.rep_slot: Optional[int] = None
        self.rep_filled: int = 0
        # Alternate "view" of ``token_ids`` used *only* for prefix-cache
        # hashing. Multimodal pipelines splice content-derived ids into the
        # placeholder positions here so that VL prompts with identical text
        # but different images no longer collide in the cache. ``None``
        # falls back to ``token_ids`` (text-only path).
        self.hash_token_ids: Optional[List[int]] = None

    def __len__(self):
        return len(self.token_ids)

    def __getitem__(self, key):
        return self.token_ids[key]

    def append(self, token_id):
        self.token_ids.append(token_id)

    def detokenize_inc(self, tokenizer) -> str:
        from gllm._offline_tokenizer import decode_delta

        delta = decode_delta(
            tokenizer,
            self[self.cur_length - 1 : self.cur_length + 1],
            self[self.cur_length :],
        )
        if delta is None:
            return ""
        self.cur_length = len(self)
        return delta

    @property
    def is_finish(self):
        return self.computed_prompt and (
            (not self.ignore_eos and self[-1] in self.finish_tokens)
            or len(self) - self.raw_prompt_len >= self.output_len
        )

    def preempt(self):
        self.computed_token_num = 0
        self.to_compute_token_num = 0
        self.to_compute_tokens = None
        # Preemption recomputes the seq from scratch, so every token currently
        # in ``token_ids`` (original prompt + already-generated tokens) must be
        # re-prefilled. Bump the prefill boundary accordingly so
        # ``computed_prompt`` correctly reports prefill (not decode) until the
        # recompute catches up. ``raw_prompt_len`` stays untouched.
        self.prompt_len = len(self.token_ids)
        self._mtp_async_pending = False

    @property
    def computed_prompt(self):
        return self.computed_token_num >= self.prompt_len

    @property
    def seq_len(self):
        return self.computed_token_num + self.to_compute_token_num

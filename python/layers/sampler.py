import numpy as np
import torch

try:
    from flashinfer.sampling import (
        top_k_renorm_probs,
        top_k_top_p_sampling_from_probs,
        top_p_renorm_probs,
    )
except (ImportError, OSError):  # FlashInfer is unavailable on ROCm.
    top_k_top_p_sampling_from_probs = top_k_renorm_probs = top_p_renorm_probs = None

from gllm.runtime.input_data import InputData
from gllm.layers.repetition_penalty import apply_scaling_penalties


def _joint_top_k_top_p_probs(
    probs: torch.Tensor, top_ks: torch.Tensor, top_ps: torch.Tensor,
) -> torch.Tensor:
    """Filter original probabilities jointly, retaining entire cutoff ties.

    The count and mass strictly above a probability group are tested BEFORE
    normalization. Non-positive k/p retain the existing torch fallback's
    unbounded behavior; this does not extend public parameter validation.
    Inputs require positive row mass and valid finite nonnegative probabilities.
    """
    values, token_ids = probs.float().sort(dim=-1, descending=True)
    ranks = torch.arange(values.shape[-1], device=values.device).expand_as(token_ids)
    starts = torch.cat((
        torch.ones_like(values[:, :1], dtype=torch.bool),
        values[:, 1:] != values[:, :-1],
    ), dim=1)
    group_start = torch.where(starts, ranks, 0).cummax(dim=1).values
    exclusive = torch.cat((
        torch.zeros_like(values[:, :1]),
        values.cumsum(dim=1)[:, :-1],
    ), dim=1)
    mass_above = exclusive.gather(1, group_start)
    ks = torch.where(top_ks <= 0, values.shape[-1], top_ks).unsqueeze(1)
    ps = top_ps.unsqueeze(1)
    keep = (group_start < ks) & (values > 0)
    keep &= (ps >= 1) | (ps <= 0) | (mass_above < ps)
    weights = torch.where(keep, values, 0.)
    weights = weights / weights.sum(dim=1, keepdim=True)
    return torch.zeros_like(probs, dtype=torch.float32).scatter_(1, token_ids, weights)


def _joint_top_k_top_p_renorm(
    probs: torch.Tensor, top_ks: torch.Tensor, top_ps: torch.Tensor,
) -> torch.Tensor:
    """``_joint_top_k_top_p_probs`` without sorting the vocabulary.

    FlashInfer finds each row's top-k and top-p thresholds on the original
    probabilities (radix select); a token is kept when it passes both, which
    is the joint rule. Equal to the sorted version up to float rounding of
    the masses. CPU tensors, or no FlashInfer, take the sorted version.
    """
    if top_p_renorm_probs is None or not probs.is_cuda:
        return _joint_top_k_top_p_probs(probs, top_ks, top_ps)
    probs = probs.float().contiguous()
    vocab = probs.shape[-1]
    # Unbounded limits keep every positive token; the kernels would still
    # threshold them (a top-p of 1 drops tokens whose mass rounds away).
    no_k = ((top_ks <= 0) | (top_ks >= vocab)).unsqueeze(1)
    no_p = ((top_ps <= 0) | (top_ps >= 1)).unsqueeze(1)
    ks = torch.where(no_k.squeeze(1), vocab, top_ks).to(torch.int32)
    ps = torch.where(no_p.squeeze(1), 1., top_ps).float()
    keep = (top_k_renorm_probs(probs, ks) > 0) | no_k
    keep &= (top_p_renorm_probs(probs, ps) > 0) | no_p
    keep &= probs > 0
    weights = torch.where(keep, probs, 0.)
    return weights.div_(weights.sum(dim=1, keepdim=True))


def _top_k_top_p_torch(
    probs: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
) -> torch.Tensor:
    """Apply joint top-k/top-p filtering and sample without FlashInfer."""
    filtered = _joint_top_k_top_p_probs(probs, top_ks, top_ps)
    return torch.multinomial(filtered, 1).squeeze(1)


def _fused_top_k_top_p_sample(
    probs: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
) -> torch.Tensor:
    """Use FlashInfer when available, otherwise sample with PyTorch."""
    if top_k_top_p_sampling_from_probs is None:
        return _top_k_top_p_torch(probs, top_ks, top_ps)
    return top_k_top_p_sampling_from_probs(
        probs.float().contiguous(),
        top_ks.to(torch.int32),
        top_ps,
        filter_apply_order="joint",
    ).to(torch.int64)  # Same wire dtype as argmax and the PP FutureMap receiver.


class Sampler:

    def __init__(self, load_tokenizer=lambda: None):
        # Called for the first structured-output request only.
        self._load_tokenizer = load_tokenizer
        self._structured = None
        # Which request slots of the engine core hold a structured-output
        # request, so a step finds its grammar rows without its records.
        self._structured_reqs = np.zeros(0, dtype=bool)
        self._num_structured = 0

    def bind(self, req: int, seq) -> None:
        """``seq`` now holds the core's request slot ``req``."""
        structured = getattr(seq, "structured_output", None) is not None
        mask = self._structured_reqs
        if req >= mask.shape[0]:
            if not structured:
                return
            grown = np.zeros(max(req + 1, 2 * mask.shape[0]), dtype=bool)
            grown[:mask.shape[0]] = mask
            self._structured_reqs = mask = grown
        self._num_structured += int(structured) - int(mask[req])
        mask[req] = structured

    def release(self, req: int) -> None:
        """Request slot ``req`` was released."""
        mask = self._structured_reqs
        if req < mask.shape[0] and mask[req]:
            mask[req] = False
            self._num_structured -= 1

    def any_structured(self, reqs) -> bool:
        """Whether any of request slots ``reqs`` holds a structured-output
        request."""
        if not self._num_structured:
            return False
        mask = self._structured_reqs
        reqs = np.asarray(reqs)
        return bool(mask[reqs[reqs < mask.shape[0]]].any())

    def structured_step(self, input_data) -> bool:
        """Whether a sampling row of ``input_data`` (the staged rows from
        ``sample_first_row`` on) follows a grammar; only sampling rows
        advance one."""
        if not self._num_structured:
            return False
        lo = input_data.sample_first_row or 0
        hi = lo + len(input_data.seqs)
        samples = input_data.row_samples_cpu[lo:hi]
        return self.any_structured(input_data.row_req_cpu[lo:hi][samples != 0])

    def prepare_structured(self, logits, input_data):
        """Advance the grammars of ``input_data.seqs`` to this step's rows
        (the staged rows from ``input_data.sample_first_row`` on)."""
        if not self.structured_step(input_data):
            return None
        if self._structured is None:
            from gllm.structured_output import StructuredSampler

            self._structured = StructuredSampler(self._load_tokenizer())
        seqs = input_data.seqs
        rows = input_data.staged_rows()
        first = input_data.sample_first_row or 0
        span = range(first, first + len(seqs))
        ends = [int(rows.ctx[i] + rows.qlen[i]) for i in span]
        samples = [rows.finishes_prompt(i) for i in span]
        return self._structured.prepare(seqs, ends, samples, logits.shape[-1], logits.device)

    def forward_gpu(
        self,
        logits: torch.Tensor,
        input_data: InputData,
        return_logprobs: bool = False,
        num_logprobs: int = 0,
        *,
        structured=None,
    ):
        """Sample on GPU; caller is responsible for D2H.

        When ``return_logprobs`` is set the return value becomes
        ``(next_tokens, logprobs)`` where ``logprobs`` is the tuple produced by
        :meth:`compute_logprobs` (sampled-token logprob + top-``num_logprobs``
        alternatives). Logprobs are computed from the same (penalty- and
        temperature-adjusted) logits used to sample, so they match the
        effective sampling distribution.
        """
        flags = input_data.sample_flags

        if input_data.needs_repetition_penalty:
            apply_scaling_penalties(logits, input_data.repetition_penalty)

        active = None
        if structured is None:
            structured = self.prepare_structured(logits, input_data)
        if structured is not None:
            active = self._structured.apply(logits, structured)

        if flags.all_greedy:
            # argmax is invariant to positive temperature scaling, so the
            # full-vocab div_ would be wasted work here -- skip it.
            next_tokens = torch.argmax(logits, dim=-1)
            if active is not None:
                self._structured.record(active, next_tokens)
            if return_logprobs:
                return next_tokens, self.compute_logprobs(
                    logits, next_tokens, num_logprobs
                )
            return next_tokens

        if flags.temperature:
            logits.div_(input_data.temperature.unsqueeze(1))

        probs = torch.softmax(logits, dim=-1)
        greedy_mask = None
        top_p = input_data.top_p
        if flags.has_greedy:
            greedy_mask = input_data.top_k == 1
            top_p = torch.where(greedy_mask, 1.0, top_p)
        next_tokens = _fused_top_k_top_p_sample(
            probs, input_data.top_k, top_p
        )
        if greedy_mask is not None:
            next_tokens = torch.where(greedy_mask, logits.argmax(dim=-1), next_tokens)
        if active is not None:
            self._structured.record(active, next_tokens)
        if return_logprobs:
            return next_tokens, self.compute_logprobs(
                logits, next_tokens, num_logprobs
            )
        return next_tokens

    def forward(self, logits: torch.Tensor, input_data: InputData) -> list[int]:
        return self.forward_gpu(logits, input_data).cpu().tolist()

    def stage_structured_feedback(self, tokens, stream=None):
        """Hand the step's authoritative tokens to the grammars it advanced
        (none when it advanced none)."""
        if self._structured is not None:
            self._structured.stage_feedback(tokens, stream=stream)

    @staticmethod
    def compute_logprobs(
        logits: torch.Tensor,
        next_tokens: torch.Tensor,
        num_logprobs: int,
    ):
        """Return ``(sampled_logprob, top_vals, top_ids)`` on GPU.

        ``sampled_logprob`` is ``[batch]`` (logprob of the chosen token, always
        reported). ``top_vals`` / ``top_ids`` are ``[batch, k]`` (the k most
        likely tokens and their logprobs); ``k == 0`` yields empty columns.
        """
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        sampled = logprobs.gather(1, next_tokens.view(-1, 1)).squeeze(1)
        k = max(0, min(num_logprobs, logprobs.shape[-1]))
        if k > 0:
            top_vals, top_ids = torch.topk(logprobs, k, dim=-1)
            # A grammar can leave fewer than k valid tokens. JSON cannot carry
            # -Infinity; use the API's sentinel for zero-probability alternatives.
            top_vals = top_vals.clamp_min(-9999.0)
        else:
            top_vals = logprobs.new_zeros((logprobs.shape[0], 0))
            top_ids = next_tokens.new_zeros((logprobs.shape[0], 0))
        return sampled, top_vals, top_ids

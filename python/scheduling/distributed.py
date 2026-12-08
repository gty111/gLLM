"""What the first pipeline stage tells the later ones.

Every PP-0 rank runs the engine core; each step it launches goes, as the
core's encoded plan (:mod:`gllm.runtime.core_plan`), to the same TP rank of
every later stage. A plan already carries everything a step changes about
the requests in it: admissions and releases of request slots, page-table
growth and resets, recurrent-state blocks and commands, each row's context,
query length and input tokens, and the step's packed device input. A later
stage applies those deltas to its own :class:`FollowerSeq` records exactly as
the first stage applies them to its ``GenerationSequence`` records.

What a plan does not carry rides along in a :class:`SchedulePayload`:

* :class:`SeqRegister` -- the immutable per-request fields (prompt, sampling
  parameters, logprob flags, ``mm_contents``, structured output), sent once
  when the core admits a request to a slot. Releasing the slot drops the
  later stage's record, so a preempted request is registered again.
* ``frees`` -- requests released between plans (by request id).
* ``histories`` -- committed outputs a structured-output grammar replays on
  the final re-prefill chunk after a preemption.
* m-rope positions, which only the first stage computes, and the DP
  coordination of idle replicas.

A :class:`FollowerSeq` duck-types ``GenerationSequence`` for every attribute
the input builders, the sampler and ``_mm_prepare_cpu`` read on a later
stage. It keeps ``token_ids`` only when something there reads the history
(repetition penalty, multimodal prefill, prompt logprobs).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch

from gllm.runtime.sequence import GenerationSequence


@dataclass(slots=True)
class SeqRegister:
    """One-time per-seq registration sent to a follower group.

    Carries every field of ``GenerationSequence`` that the follower will need
    across the seq's lifetime *and* that is either fully immutable or
    bootstrap-only (the prompt token_ids are mutated only by the
    follower itself if it has to accumulate decode tokens for
    repetition-penalty mask building; everything else is immutable).
    """

    seq_id: int
    prompt_token_ids: List[int]
    prompt_len: int
    finish_tokens: List[int]
    ignore_eos: bool
    output_len: int
    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float
    # Generation-logprobs flags: the output rank (a follower under PP>1) needs
    # these to know which seqs want per-token logprobs and how many top
    # alternatives to report.
    logprobs_enabled: bool = False
    num_top_logprobs: int = 0
    # Prompt-logprobs flags (PP>1): the output-rank follower computes prompt
    # logprobs over the full prompt during prefill (it holds the hidden states
    # + LM head), so it needs the request flag, the top-k count, and the
    # original prompt length. The follower must also keep the full prompt
    # ``token_ids`` (to look up the target token at each position) -- forced on
    # via ``_keeps_token_ids`` when ``prompt_logprobs_enabled``.
    prompt_logprobs_enabled: bool = False
    num_prompt_logprobs: int = 0
    raw_prompt_len: int = 0
    # ``mm_contents`` is the dict produced by
    # ``ModelRunner.extract_modify_mm`` ({"image": [...], "video": [...]}).
    # For non-VL or non-multimodal requests it's ``None``.
    mm_contents: Optional[Dict] = None
    # If the follower must keep building the per-vocab repetition-penalty
    # mask, it has to accumulate decode tokens into ``token_ids``. Same
    # for VL prefill (until the prompt is fully consumed). For
    # non-VL non-rep-penalty seqs we skip the accumulation (small but
    # non-trivial Python overhead per decode).
    needs_token_id_accumulation: bool = False
    structured_output: Any = None


@dataclass(slots=True)
class SchedulePayload:
    """One message from a PP-0 rank to the same TP rank of a later stage."""

    # The engine core's encoded plan of one launched step.
    plan: Optional[bytes] = None
    # Requests the plan admits, in its order.
    registers: List[SeqRegister] = field(default_factory=list)
    # ``seq_id -> committed outputs``, see the module docstring.
    histories: Optional[Dict[int, List[int]]] = None
    # Requests released since the last plan.
    frees: List[int] = field(default_factory=list)
    # The step's m-rope positions, which only the first stage computes.
    mrope_positions: Optional[torch.Tensor] = None
    control_cmd: int = 0
    control_data: Any = None
    # DP+PP coordination (``pp_size > 1`` and ``dp_size > 1`` only). The stage-0
    # driver of a DP group reconciles the per-group token counts + graph bucket
    # via the cross-DP barrier once, then piggybacks the agreed decision on the
    # payload so every downstream PP stage sizes its MoE gather / picks the same
    # CUDA-graph bucket without re-running the barrier. ``dp_dummy_size > 0``
    # marks an idle group's filler microbatch: the follower builds a dummy input
    # of that many tokens (no real seqs) so the stage's MoE collectives stay
    # matched, and its sampled output is discarded (never returned to the driver).
    dp_counts: Optional[List[int]] = None
    dp_padded_size: Optional[int] = None
    dp_dummy_size: int = 0

    def is_empty(self) -> bool:
        return (
            self.plan is None
            and not self.registers
            and not self.frees
            and self.mrope_positions is None
            and self.control_cmd == 0
            and self.dp_counts is None
            and self.dp_dummy_size == 0
        )


# Each ``SeqRegister`` field, in declaration order: how the first stage reads
# it off a ``GenerationSequence``. ``None`` copies the attribute of that name.
_REGISTER_FIELDS = {
    "seq_id": None,
    # ``list(...)``: detached from the record, which keeps changing.
    "prompt_token_ids": lambda seq, use_mm: list(seq.token_ids[: seq.prompt_len]),
    "prompt_len": None,
    "finish_tokens": lambda seq, use_mm: list(seq.finish_tokens),
    "ignore_eos": None,
    "output_len": None,
    "temperature": None,
    "top_p": None,
    "top_k": None,
    "repetition_penalty": None,
    "logprobs_enabled": None,
    "num_top_logprobs": None,
    "prompt_logprobs_enabled": None,
    "num_prompt_logprobs": None,
    "raw_prompt_len": None,
    "mm_contents": lambda seq, use_mm: seq.mm_contents if use_mm else None,
    # The repetition-penalty mask reads the whole history every step.
    "needs_token_id_accumulation": lambda seq, use_mm: seq.repetition_penalty != 1.0,
    "structured_output": lambda seq, use_mm: getattr(seq, "structured_output", None),
}
assert list(_REGISTER_FIELDS) == list(SeqRegister.__dataclass_fields__), "SeqRegister drift"


def build_register(seq: GenerationSequence, use_mm: bool = False) -> SeqRegister:
    return SeqRegister(**{
        name: getattr(seq, name) if get is None else get(seq, use_mm)
        for name, get in _REGISTER_FIELDS.items()
    })


def structured_output_history(seq) -> Optional[List[int]]:
    """Committed outputs a grammar replays, on the final re-prefill chunk
    of a preempted structured-output request; else ``None``."""
    if (
        getattr(seq, "structured_output", None) is not None
        and seq.raw_prompt_len < seq.prompt_len
        and seq.computed_token_num < seq.prompt_len <= seq.seq_len
    ):
        return list(seq.token_ids[seq.raw_prompt_len : seq.prompt_len])
    return None


class FollowerSeq:
    """A later stage's record of one admitted request (see the module
    docstring). ``token_ids`` is ``None`` unless the stage reads the
    history."""

    __slots__ = (
        "__weakref__", *(n for n in _REGISTER_FIELDS
                         if n not in ("prompt_token_ids", "needs_token_id_accumulation")),
        # What the plans set.
        "computed_token_num", "to_compute_token_num", "to_compute_tokens",
        "recurrent_state_slot", "ssm_block_table", "ssm_num_accepted",
        "structured_output_history", "page_table", "_req", "_table_row",
        "_ssm_snapshot_end",
        # Stage-local.
        "token_ids", "_keeps_token_ids", "prompt_logprobs_data", "rep_slot",
        "rep_filled", "_device_page_row",
    )

    def __init__(self, reg: SeqRegister, mm_needs_token_ids: bool = False):
        for name in self.__slots__:
            if name in _REGISTER_FIELDS:
                setattr(self, name, getattr(reg, name))
        self.computed_token_num = 0
        self.to_compute_token_num = 0
        self.to_compute_tokens = None
        self.recurrent_state_slot = None
        self.ssm_block_table = None
        self.ssm_num_accepted = 1
        self.structured_output_history = None
        self.page_table: List[int] = []
        self._req = None
        self._table_row = None
        # The history is read by the repetition-penalty mask, by
        # ``_mm_prepare_cpu`` on every prefill of a multimodal model (m-rope
        # positions read ``token_ids`` even for a text-only prompt), and by
        # prompt logprobs (the target token at each position).
        self._keeps_token_ids = (
            reg.needs_token_id_accumulation
            or reg.mm_contents is not None
            or mm_needs_token_ids
            or reg.prompt_logprobs_enabled
        )
        self.token_ids: Optional[List[int]] = (
            list(reg.prompt_token_ids) if self._keeps_token_ids else None
        )
        # Filled by ``_compute_prompt_logprobs`` on the output rank.
        self.prompt_logprobs_data = None
        # This stage's repetition-penalty pool slot; every stage owns its own.
        self.rep_slot = None
        self.rep_filled = 0

    def advance(self, ctx: int, qlen: int, tokens) -> None:
        """One planned row: ``qlen`` inputs ``tokens`` after ``ctx`` cached."""
        self.computed_token_num = ctx
        self.to_compute_token_num = qlen
        self.to_compute_tokens = tokens
        if self._keeps_token_ids and tokens:
            # Only the suffix the history lacks: a chunk of the prompt it
            # already holds adds nothing.
            have = len(self.token_ids)
            if ctx + qlen > have:
                self.token_ids.extend(tokens[have - ctx:])

    @property
    def seq_len(self) -> int:
        return self.computed_token_num + self.to_compute_token_num

    @property
    def computed_prompt(self) -> bool:
        return self.computed_token_num >= self.prompt_len

    def __len__(self) -> int:
        if self.token_ids is not None:
            return len(self.token_ids)
        return self.seq_len

    def __getitem__(self, key):
        if self.token_ids is None:
            raise RuntimeError(f"FollowerSeq({self.seq_id}) keeps no token history")
        return self.token_ids[key]


class FollowerSeqStore:
    """A later stage's records, by ``seq_id``."""

    def __init__(self, mm_needs_token_ids: bool = False):
        # Set when the model is multimodal (see ``FollowerSeq``).
        self._table: Dict[int, FollowerSeq] = {}
        self._mm_needs_token_ids = mm_needs_token_ids

    def register(self, reg: SeqRegister) -> FollowerSeq:
        seq = self._table[reg.seq_id] = FollowerSeq(
            reg, mm_needs_token_ids=self._mm_needs_token_ids
        )
        return seq

    def get(self, seq_id: int) -> Optional[FollowerSeq]:
        return self._table.get(seq_id)

    def evict(self, seq_id: int) -> Optional[FollowerSeq]:
        return self._table.pop(seq_id, None)

    def active_count(self) -> int:
        return len(self._table)


__all__ = [
    "SeqRegister",
    "SchedulePayload",
    "build_register",
    "structured_output_history",
    "FollowerSeq",
    "FollowerSeqStore",
]

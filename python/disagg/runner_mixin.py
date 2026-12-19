"""Encoder-disaggregation state for :class:`gllm.runtime.model_runner.ModelRunner`.

:class:`DisaggMixin` is mixed into ``ModelRunner``. It owns
``self.disagg_embeds`` -- per-seq readiness of the visual embeddings of seqs
admitted before all their embeddings arrived -- which the LM disagg manager
updates, the scheduler reads for gate B and the multimodal embed path consumes.

The embeddings themselves stay where the encoder wrote them: in media slots
of this rank's model cache arena, which the engine core claims per media item
through the coordinator's fanned-out events (identically on every TP rank)
and names in its plans; prefill reads them as it reads locally encoded ones.
"""

from typing import Dict, List, Optional, Tuple

import torch
from attr import Factory, dataclass

from gllm.runtime.sequence import GenerationSequence


@dataclass
class DisaggSeqState:
    """Per-seq encoder-disaggregation overlap state.

    Owned by the :class:`ModelRunner` (keyed by ``seq_id``) so it is immune to
    the scheduler's chunked-prefill ``deepcopy`` of the :class:`GenerationSequence`. The
    LM disagg manager advances ``item_rows[i]`` (and flips ``item_ready[i]``)
    as each item's rows land over NIXL; the scheduler reads them for the
    two-layer prefill gate.

    Items are stored in prompt order. Each carries its ``[span_start,
    span_end)`` in the *expanded* token sequence so gate B can be computed.
    """

    num_items: int
    item_span: List[Tuple[int, int]]  # ordered: (start, end) in tokens
    item_modality: List[str]
    item_ready: List[bool]
    image_grid_thw: Optional[torch.Tensor]
    video_grid_thw: Optional[torch.Tensor]
    input_ids_cpu: torch.Tensor  # full expanded prompt ids (cpu)
    is_multimodal_cpu: torch.Tensor  # full mask (cpu)
    prompt_len: int
    # Rows ``[0, item_rows[i])`` of item ``i`` have landed (streamed items
    # advance segment by segment).
    item_rows: List[int] = Factory(list)


class DisaggMixin:
    def _init_disagg_state(self) -> None:
        # Encoder-disaggregation overlap: seq_id => per-item
        # readiness for seqs admitted before all their visual embeddings
        # arrived. Populated by the LM disagg manager; consumed by the
        # scheduler (gate B) and the embed path. Empty for the monolith.
        self.disagg_embeds: Dict[int, DisaggSeqState] = {}

    def _disagg_free(self, seq_id: int) -> None:
        """Drop a released seq's disagg state."""
        self.disagg_embeds.pop(seq_id, None)

    def disagg_register(self, seq_id: int, state: DisaggSeqState) -> None:
        """Register a disagg seq for overlapped, readiness-gated prefill.

        Called by the LM disagg manager once *all* per-item ``MmItemMeta`` have
        arrived and every item has its pages (positions/hashes determined; gate
        A satisfied) but before the visual embeddings have necessarily landed.
        Readiness then advances via :meth:`disagg_mark_ready`.
        """
        self.disagg_embeds[seq_id] = state

    def disagg_refetch(self, seq_id: int, idx: int) -> None:
        """Item ``idx`` is being encoded again (the core reclaimed its rows
        before a recompute read them): its rows land anew."""
        st = self.disagg_embeds.get(seq_id)
        if st is None:
            return
        st.item_rows[idx] = 0
        st.item_ready[idx] = False

    def disagg_mark_ready(
        self, seq_id: int, idx: int, rows_end: int, final: bool
    ) -> None:
        """Rows ``[0, rows_end)`` of one item have landed in its pages;
        ``final`` completes the item."""
        st = self.disagg_embeds.get(seq_id)
        if st is None:
            return
        st.item_rows[idx] = rows_end
        if final:
            st.item_ready[idx] = True

    def disagg_prefill_limit(self, seq: GenerationSequence) -> Optional[int]:
        """Gate-B upper bound: the largest token position this
        seq may prefill up to this round = the start of the first image span
        whose embedding hasn't landed yet (or ``prompt_len`` if all ready).
        ``None`` for non-disagg seqs (no cap).

        This deliberately matches :meth:`_disagg_ready_len` (the embed coverage)
        so the scheduler never advances ``computed_token_num`` past the embed
        coverage -- even when a prefix-cache hit would otherwise jump the cursor
        over an item whose embedding is still in flight. Such a (rare) seq waits
        for the embedding to land, then proceeds; the encoder's own embed cache
        keeps that wait short for repeated content.
        """
        st = self.disagg_embeds.get(seq.seq_id)
        if st is None:
            return None
        return self._disagg_ready_len(st)

    @staticmethod
    def _disagg_item_ready_end(st: DisaggSeqState, i: int) -> int:
        """End of item ``i``'s ready part: its span end when complete,
        otherwise the position of its first visual token whose embedding row
        has not landed (the span start when none has)."""
        start, end = st.item_span[i]
        if st.item_ready[i]:
            return end
        rows = st.item_rows[i] if st.item_rows else 0
        if rows == 0:
            return start
        mm_pos = st.is_multimodal_cpu[start:end].nonzero(as_tuple=True)[0]
        return end if rows >= mm_pos.numel() else start + int(mm_pos[rows])

    @staticmethod
    def _disagg_ready_len(st: DisaggSeqState) -> int:
        """Length of the ready prefix ``[0, ready_len)``.

        Stops at the first visual token (in token order) whose embedding has
        not landed, regardless of whether a later item happens to be ready: a
        prefix past it would have more ``is_multimodal`` positions than
        gathered embedding rows and the merge would misalign. A segment-streamed
        item contributes its landed rows.
        """
        rl = st.prompt_len
        for i in range(st.num_items):
            if not st.item_ready[i]:
                rl = min(rl, DisaggMixin._disagg_item_ready_end(st, i))
        return rl

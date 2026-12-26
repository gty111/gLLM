"""Multimodal preprocessing for :class:`ModelRunner`.

Method bodies here were moved verbatim out of ``gllm.runtime.model_runner``;
:class:`MmMixin` is mixed into ``ModelRunner`` (and thereby
``OverlapModelRunner``) so every ``self`` reference and call site keeps its
original meaning.
"""

from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import torch

from gllm.distributed.parallel_state import get_tp_size, is_first_pp_rank
from gllm.disagg.paging import PagedRows
from gllm.multimodal.common import media_row_width, profile_images
from gllm.runtime.core_plan import MASK_MEDIA, MASK_STRAY, MM_MISSING, MM_MTP, MM_STRAY, MM_WAITING
from gllm._worker import Request


class MtpVisual(NamedTuple):
    """The media rows of a step's MTP input (each prefill row's tokens one
    on): their batch positions and rows (``None`` without any), for a step
    of ``tokens`` tokens; not ``ready`` while a disaggregated encoder has
    not supplied a row's next-chunk rows."""

    ready: bool
    tokens: int
    indices: torch.Tensor
    rows: Optional[torch.Tensor]


def _leaf_rows(embeddings):
    """Each leaf tensor of ``embeddings`` as ``[rows, width]``, in order."""
    if isinstance(embeddings, torch.Tensor):
        yield embeddings.flatten(0, -2)
        return
    for item in embeddings:
        yield from _leaf_rows(item)


class MmMixin:
    # Arena slots holding encoded media rows (``mm_attach_arena``): the
    # ``[slots, rows, width]`` view and rows per slot. Each plan names the
    # media items to encode (``_mm_encodes``: per encoder call, its items as
    # ``(seq, item, rows, slots)``), replaced with each plan, never mutated;
    # its media rows say where every prefill row reads them.
    _mm_pool: Optional[torch.Tensor] = None
    _mm_rows_per_slot = 0
    _mm_encodes: List = []

    # ---- media rows in arena slots ------------------------------------------

    def mm_row_width(self) -> int:
        """Width of one encoded media row (see :func:`media_row_width`)."""
        return media_row_width(self.model.config, self.hidden_size)

    @torch.inference_mode()
    def mm_profile_encoder(self) -> Optional[int]:
        """Run the largest encoder call a step can launch, for the cache
        arena's runtime headroom: images at the pixel bound, as many as one
        call packs (``max_num_batched_tokens`` rows) or one when a single
        image is larger. Returns the rows encoded; ``None`` for models whose
        images have no pixel bound."""
        if self.mm_max_pixels is None:
            return None
        vision = self.model_loader.config.vision_config
        one = profile_images(vision, self.mm_max_pixels, 1)
        count = max(1, self.max_num_batched_tokens // one["pixel_values"].shape[0])
        mm_input = profile_images(vision, self.mm_max_pixels, count)
        out = self.model.embed_multimodal(**mm_input)
        torch.cuda.synchronize()
        return sum(int(e.shape[0]) for e in out or ())

    def mm_attach_arena(self):
        """Register the cache arena's media-row slots (once) and return the
        cache. Encoded media rows live there, in pages shared with the KV
        cache: the engine core claims each media item's slots and names them
        in its plans; the local encoder or a disaggregated one writes them."""
        from gllm.disagg.paging import MM_EMBED, embed_layout, rows_per_page

        arena = self.memory_manager.cache_arena
        if self._mm_pool is not None:
            return arena.cache(MM_EMBED)
        width = self.mm_row_width()
        dtype = self.model_loader.dtype
        rows = rows_per_page(arena.grid.page_bytes, width, dtype)
        cache = arena.register_cache(embed_layout(MM_EMBED, width, dtype, rows))
        self._mm_pool = cache.tensor("rows")
        self._mm_rows_per_slot = rows
        return cache

    def mm_zero_slots(self, slots) -> None:
        """Zero released media slots on the forward stream, before any later
        tenant of their pages: a KV page's unwritten slots must not read as
        NaN."""
        index = torch.as_tensor(slots, dtype=torch.long).to(self._mm_pool.device, non_blocking=True)
        with torch.cuda.stream(self.forward_stream):
            self._mm_pool.index_fill_(0, index, 0)

    def _mm_store_rows(self, embeddings, slots, num_rows: int) -> None:
        """Write an item's encoded media rows into its slots, row ``j`` at
        row ``j % rows_per_slot`` of ``slots[j // rows_per_slot]``."""
        per = self._mm_rows_per_slot
        if len(slots) != -(-num_rows // per):
            raise RuntimeError(f"{len(slots)} media slots for {num_rows} rows")
        j = np.arange(num_rows)
        device = self._mm_pool.device
        page = torch.from_numpy(np.asarray(slots, dtype=np.int64)[j // per]).to(device, non_blocking=True)
        off = torch.from_numpy(j % per).to(device, non_blocking=True)
        at = 0
        for rows in _leaf_rows(embeddings):
            n = rows.shape[0]
            if at + n > num_rows:
                break
            self._mm_pool.index_put_((page[at:at + n], off[at:at + n]), rows)
            at += n
        if at != num_rows:
            raise ValueError(f"Expected {num_rows} visual embedding rows, got more or fewer")

    def mm_rows_config(self) -> Tuple[List[int], bool, float, bool]:
        """How the engine core describes each step's prefill rows: the
        placeholder ids, whether positions are three-axis rotary ones,
        video frames per rotary time step, and whether the MTP head embeds
        media rows."""
        vision = getattr(self.model.config, "vision_config", None)
        tokens_per_second = float(getattr(vision, "tokens_per_second", None) or 1.0)
        return (list(map(int, self.model.get_mm_placeholder_token_ids())), bool(self.uses_mrope),
                tokens_per_second, self._mm_mtp_visual())

    def _mm_mtp_visual(self) -> bool:
        return bool(getattr(self, "mtp_enabled", False)) and getattr(
            getattr(self.model, "mtp", None), "supports_visual_inputs", False)

    @torch.inference_mode()
    def _mm_prepare_cpu(
        self, seqs: List[Request], *, num_decodes: int, rows,
    ) -> Dict:
        """CPU phase of :meth:`mm_prepare_inputs`.

        ``rows`` (:class:`~gllm.runtime.input_data.StagedRows`) describes
        each row as staged and its leading ``num_decodes`` rows are decode
        (or verify) rows: a request's record need not follow its progress.

        The engine core describes what the prefill rows embed (``rows.mm``,
        :class:`~gllm.runtime.core_plan.MmRows`): the placeholder mask of
        their tokens, the slots holding each placeholder's media row (written
        by the plan's encodes, run first in :meth:`_mm_prepare_gpu`, or
        earlier by a disaggregated encoder), the MTP head's shifted media
        and, with mrope, every row's positions; for a staged step all of
        it already sits on the device. Decode rows only contribute a token
        count: their embedding rows are re-written in one fused call by
        :meth:`OverlapModelRunner._fixup_vl_decode_embeddings`.
        """
        if num_decodes is not None and not 0 <= num_decodes <= len(seqs):
            raise ValueError("decode partition is outside the current batch")
        # Encoded once, by the step whose plan named them.
        encodes, self._mm_encodes = self._mm_encodes, []
        num_decode_tokens = int(rows.qsl[num_decodes])
        mm = rows.mm
        ids = rows.ids if rows.dev_ids is None else rows.dev_ids
        ctx = {"encodes": encodes, "ids": ids[num_decode_tokens:int(rows.qsl[-1])],
               "mm": mm, "mrope_positions": None, "num_decode_tokens": num_decode_tokens}
        if mm is None:
            if encodes or any(seq.has_media for seq in seqs[num_decodes:]):
                raise RuntimeError("media prefill rows without the plan's media rows")
            if self.uses_mrope:
                # The forward embeds every token from its id and derives
                # the positions on the device.
                ctx.update(encodes=[], num_text_tokens=int(rows.qsl[-1]))
            return ctx
        if mm.flags & MM_MISSING:
            raise RuntimeError("media rows without slots")
        if self.uses_mrope:
            # Qwen-VL's ``[3, N]`` positions; Kimi keeps plain positions.
            ctx["mrope_positions"] = rows.positions
        return ctx

    def mm_mrope_spec(self) -> Optional[Tuple[int, float, bool]]:
        """``(spatial_merge_size, tokens_per_second, per_frame_video)`` the
        Rust side computes each prompt's rotary segment table from, or
        ``None`` when the model has no multimodal rotary positions."""
        if not self.uses_mrope:
            return None
        vision = self.model.config.vision_config
        return (int(vision.spatial_merge_size),
                float(getattr(vision, "tokens_per_second", None) or 1.0),
                bool(getattr(self.model, "mrope_per_frame_video", False)))

    def _mm_placeholder_ids(self) -> torch.Tensor:
        """The model's media placeholder ids, on the device."""
        ids = getattr(self, "_mm_placeholder_ids_dev", None)
        if ids is None:
            ids = self._mm_placeholder_ids_dev = torch.tensor(
                self.model.get_mm_placeholder_token_ids(),
                device=self.input_hidden_states.device)
        return ids

    def _mm_encode(self, call) -> None:
        """Encode the media items of one encoder call into their slots."""
        inputs = [seq.mm_contents[item] for seq, item, _, _ in call]
        batch = inputs[0] if len(inputs) == 1 else {
            name: torch.cat([one[name] for one in inputs]) for name in inputs[0]
        }
        try:
            encoded = self.model.embed_multimodal(**batch)
        except torch.OutOfMemoryError:
            # A single rank in a TP group cannot retry independently.
            if get_tp_size() != 1 or len(call) == 1:
                raise
            for one in call:
                self._mm_encode([one])
            return
        if encoded is None or len(encoded) != len(call):
            raise RuntimeError("the media encoder returned the wrong number of items")
        for (_, _, rows, slots), embedding in zip(call, encoded):
            self._mm_store_rows(embedding, slots, rows)

    @torch.inference_mode()
    def _mm_prepare_gpu(self, ctx: Dict) -> Optional[torch.Tensor]:
        """GPU phase of :meth:`mm_prepare_inputs`.

        Encodes the media items the plan named into their slots, then embeds
        every prefill token in one call, merging the media rows read in
        place from their slots, and produces a single ``input_embeddings``
        tensor laid out as ``[decode_rows, prefill_rows]``. Decode rows are
        an uninitialized placeholder; they will be overwritten by
        :meth:`OverlapModelRunner._fixup_vl_decode_embeddings` on the forward
        stream right before the model runs.
        """
        device = self.input_hidden_states.device
        # Forward-stream-owned, consumed by the MTP KV refresh before the
        # next GPU prep.
        self._mtp_prefill_visual = None
        for call in ctx["encodes"]:
            self._mm_encode(call)
        num_decode_tokens = ctx["num_decode_tokens"]
        # Leading tokens the forward embeds from their ids: the decode rows,
        # or every row of a step without media.
        num_text_tokens = ctx.get("num_text_tokens")
        self._vl_text_tokens = (num_text_tokens or num_decode_tokens, num_decode_tokens)
        if num_text_tokens is not None:
            if not num_text_tokens:
                return None
            # Overwritten by ``_fixup_vl_decode_embeddings`` before the
            # forward reads it.
            return torch.empty((num_text_tokens, self.hidden_size), device=device,
                               dtype=self.input_hidden_states.dtype)
        ids = ctx["ids"].to(device, non_blocking=True)
        if not ids.shape[0]:
            # Decode rows only.
            return torch.empty((num_decode_tokens, self.hidden_size), device=device,
                               dtype=self.input_hidden_states.dtype) if num_decode_tokens else None
        mm = ctx["mm"]
        visual = None
        if mm is None:
            # A step built on the host: text rows only.
            mask = torch.isin(ids, self._mm_placeholder_ids())
            ids = ids.masked_fill(mask, 0)
            mask = torch.zeros_like(mask)
        else:
            byte = torch.as_tensor(mm.mask).to(device, non_blocking=True)
            mask = (byte & MASK_MEDIA).bool()
            if mm.flags & MM_STRAY:
                ids = ids.masked_fill((byte & MASK_STRAY).bool(), 0)
            if len(mm.slot):
                visual = (self._mm_rows(mm.slot, mm.off)[:],)
            if mm.flags & MM_MTP:
                rows = self._mm_rows(mm.mtp_slot, mm.mtp_off) if len(mm.mtp_slot) else None
                self._mtp_prefill_visual = MtpVisual(
                    ready=not mm.flags & MM_WAITING,
                    tokens=num_decode_tokens + ids.shape[0],
                    indices=torch.as_tensor(mm.mtp_idx).to(device, non_blocking=True),
                    rows=None if rows is None else rows[:, :self.hidden_size])
        embed_result = self.model.embed_input_ids(ids, visual, mask)
        if isinstance(embed_result, tuple):
            embedding, deepstack = embed_result
        else:
            embedding, deepstack = embed_result, None
        if deepstack is not None and hasattr(self.model, "_set_deepstack_input_embeds"):
            # The residual of each prefill token lands at its batch row;
            # decode rows have none (their visual residuals are in the KV
            # cache already). ``_clear_deepstack_input_embeds`` after the
            # previous forward only zeroed that batch's rows.
            self.model._clear_deepstack_input_embeds(num_decode_tokens + embedding.shape[0])
            self.model._set_deepstack_input_embeds(deepstack, offset=num_decode_tokens)
        if not num_decode_tokens:
            return embedding
        # Placeholder rows; ``_fixup_vl_decode_embeddings`` re-embeds these
        # token positions in one fused launch on the forward stream.
        placeholder = torch.empty((num_decode_tokens, self.hidden_size), device=device,
                                  dtype=self.input_hidden_states.dtype)
        return torch.cat((placeholder, embedding))

    def _mm_rows(self, slot, off) -> PagedRows:
        """Media rows read in place from their slots."""
        device = self._mm_pool.device
        return PagedRows(self._mm_pool, torch.as_tensor(slot).to(device, non_blocking=True),
                         torch.as_tensor(off).to(device, non_blocking=True))

    @torch.inference_mode()
    def mm_prepare_inputs(
        self, seqs: List[Request], *, num_decodes: int, rows,
    ):
        """Prepare embeddings and positions using the caller-owned partition."""
        ctx = self._mm_prepare_cpu(seqs, num_decodes=num_decodes, rows=rows)
        input_embeddings = self._mm_prepare_gpu(ctx)
        return input_embeddings, ctx["mrope_positions"]

    def _fixup_vl_decode_embeddings(self) -> None:
        """Embed the leading text tokens into ``input_hidden_states``.

        ``_mm_prepare_gpu`` inserts an ``torch.empty()`` placeholder for the
        decode rows of every VL batch (every row of a batch without media)
        and relies on this method to overwrite those rows with the real text
        embeddings *before* the model forward reads them. Prompt tokens that
        name a media placeholder embed as id 0, as the multimodal pass
        embeds text. Both the no-overlap base path (:meth:`forward`) and the
        overlap path (:meth:`OverlapModelRunner.run_batch_async`) must call
        this; otherwise the model consumes uninitialized memory for every
        decode token and silently produces garbage from the first decode
        step onward.
        """
        num_tokens, num_decode_tokens = getattr(self, "_vl_text_tokens", (0, 0))
        if (
            self.use_mm
            and is_first_pp_rank()
            and self.input_data.embedding_size > 0
            and num_tokens > 0
        ):
            ids = self.input_data.tokens[:num_tokens]
            if num_tokens > num_decode_tokens:
                ids = ids.clone()
                prompt = ids[num_decode_tokens:]
                prompt.masked_fill_(torch.isin(prompt, self._mm_placeholder_ids()), 0)
            self.input_hidden_states[:num_tokens] = (
                self.model.language_model.model.embed_tokens(ids))

"""Multimodal preprocessing for :class:`ModelRunner`.

Method bodies here were moved verbatim out of ``gllm.runtime.model_runner``;
:class:`MmMixin` is mixed into ``ModelRunner`` (and thereby
``OverlapModelRunner``) so every ``self`` reference and call site keeps its
original meaning.
"""

from typing import List, NamedTuple, Optional, Tuple

import numpy as np
import torch

from gllm.distributed.parallel_state import get_tp_size
from gllm.multimodal.common import media_row_width, profile_images
from gllm.multimodal.paged_rows import MM_EMBED, PagedRows, embed_layout, rows_per_page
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


class MmStep(NamedTuple):
    """What a prepared step embeds: its ``tokens``, those of prompts from
    ``first_prompt`` on, and their ``media`` rows (``None`` without any)."""

    first_prompt: int
    tokens: int
    media: Optional[object]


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
    def mm_prepare(self, seqs: List[Request], *, num_decodes: int, rows) -> Optional[torch.Tensor]:
        """Get a staged step's media ready: encode the items its plan names
        into their slots, and leave :meth:`mm_embeddings` what to read.
        Returns the step's ``[3, N]`` rotary positions, or ``None`` when they
        follow from the plain ones.

        ``rows`` (:class:`~gllm.runtime.input_data.StagedRows`) describes
        each row as staged and its leading ``num_decodes`` rows are decode
        (or verify) rows: a request's record need not follow its progress.
        The engine core describes what the prefill rows embed (``rows.mm``,
        :class:`~gllm.runtime.core_plan.MmRows`): the placeholder mask of
        their tokens, the slots holding each placeholder's media row (written
        by the plan's encodes, now or earlier, or by a disaggregated
        encoder), and the MTP head's shifted media.
        """
        if not 0 <= num_decodes < len(rows.qsl):
            raise ValueError("decode partition is outside the current batch")
        # Encoded once, by the step whose plan named them.
        encodes, self._mm_encodes = self._mm_encodes, []
        # Forward-stream-owned, consumed by the MTP KV refresh before the
        # next step is prepared.
        self._mtp_prefill_visual = None
        mm, tokens = rows.mm, int(rows.qsl[-1])
        step = self.input_data.mm_step = MmStep(int(rows.qsl[num_decodes]), tokens, mm)
        if mm is None:
            if encodes or any(seq.has_media for seq in seqs[num_decodes:]):
                raise RuntimeError("media prefill rows without the plan's media rows")
            return None
        if mm.flags & MM_MISSING:
            raise RuntimeError("media rows without slots")
        for call in encodes:
            self._mm_encode(call)
        if mm.flags & MM_MTP and tokens > step.first_prompt:
            shifted = self._mm_rows(mm.mtp_slot, mm.mtp_off) if len(mm.mtp_slot) else None
            self._mtp_prefill_visual = MtpVisual(
                ready=not mm.flags & MM_WAITING, tokens=tokens,
                indices=torch.as_tensor(mm.mtp_idx).to(self._mm_pool.device, non_blocking=True),
                rows=None if shifted is None else shifted[:, :self.hidden_size])
        # Qwen-VL's three-axis positions; Kimi keeps plain ones.
        return rows.positions if self.uses_mrope else None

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
    def mm_embeddings(self) -> Optional[torch.Tensor]:
        """The input embeddings of the prepared step, media rows merged in;
        ``None`` when the model can embed the token ids itself. Runs right
        before the forward, once the tokens of steps in flight are resolved.
        """
        step = self.input_data.mm_step
        if step is None or (step.media is None and step.first_prompt == step.tokens):
            return None
        first, mm = step.first_prompt, step.media
        ids = self.input_data.tokens[:step.tokens]
        visual = mask = None
        if mm is None:
            # A prompt's token that names a placeholder embeds as id 0.
            stray = torch.isin(ids, self._mm_placeholder_ids())
            stray[:first] = False
            ids = ids.masked_fill(stray, 0)
        else:
            byte = torch.as_tensor(mm.mask).to(ids.device, non_blocking=True)
            byte = torch.nn.functional.pad(byte, (first, 0))
            mask = (byte & MASK_MEDIA).bool()
            if mm.flags & MM_STRAY:
                ids = ids.masked_fill((byte & MASK_STRAY).bool(), 0)
            if len(mm.slot):
                # Read in place from their slots.
                visual = (self._mm_rows(mm.slot, mm.off)[:],)
        embeddings = self.model.embed_input_ids(ids, visual, mask)
        if isinstance(embeddings, tuple):
            embeddings, deepstack = embeddings
            if deepstack is not None:
                self.model._set_deepstack_input_embeds(deepstack)
        return embeddings

    def _mm_rows(self, slot, off) -> PagedRows:
        """Media rows read in place from their slots."""
        device = self._mm_pool.device
        return PagedRows(self._mm_pool, torch.as_tensor(slot).to(device, non_blocking=True),
                         torch.as_tensor(off).to(device, non_blocking=True))

"""Media input of a step: encoded into the cache arena's slots, and merged
from there into the input embeddings."""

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
    ``first_prompt`` on, and their ``media`` rows (``None`` without any);
    for an MTP head, also those of its input (``shifted``)."""

    first_prompt: int
    tokens: int
    media: Optional[object] = None
    shifted: Optional[MtpVisual] = None


def _leaf_rows(embeddings):
    """Each leaf tensor of ``embeddings`` as ``[rows, width]``, in order."""
    if isinstance(embeddings, torch.Tensor):
        yield embeddings.flatten(0, -2)
        return
    for item in embeddings:
        yield from _leaf_rows(item)


class StepMedia:
    """The media of a model runner's steps."""

    def __init__(self, runner):
        self.runner = runner
        # Arena slots holding encoded media rows (:meth:`attach_arena`): the
        # ``[slots, rows, width]`` view and rows per slot. A plan names the
        # media items to encode, and where every prefill row reads its media.
        self.pool: Optional[torch.Tensor] = None
        self.rows_per_slot = 0
        # The model's media placeholder ids, on the device.
        self._placeholders: Optional[torch.Tensor] = None

    # ---- media rows in arena slots ------------------------------------------

    def row_width(self) -> int:
        """Width of one encoded media row (see :func:`media_row_width`)."""
        return media_row_width(self.runner.model.config, self.runner.hidden_size)

    @torch.inference_mode()
    def profile_encoder(self) -> Optional[int]:
        """Run the largest encoder call a step can launch, for the cache
        arena's runtime headroom: images at the pixel bound, as many as one
        call packs (``max_num_batched_tokens`` rows) or one when a single
        image is larger. Returns the rows encoded; ``None`` for models whose
        images have no pixel bound."""
        if self.runner.mm_max_pixels is None:
            return None
        vision = self.runner.model_loader.config.vision_config
        one = profile_images(vision, self.runner.mm_max_pixels, 1)
        count = max(1, self.runner.max_num_batched_tokens // one["pixel_values"].shape[0])
        mm_input = profile_images(vision, self.runner.mm_max_pixels, count)
        out = self.runner.model.embed_multimodal(**mm_input)
        torch.cuda.synchronize()
        return sum(int(e.shape[0]) for e in out or ())

    def attach_arena(self):
        """Register the cache arena's media-row slots (once) and return the
        cache. Encoded media rows live there, in pages shared with the KV
        cache: the engine core claims each media item's slots and names them
        in its plans; the local encoder or a disaggregated one writes them."""
        arena = self.runner.memory_manager.cache_arena
        if self.pool is not None:
            return arena.cache(MM_EMBED)
        width = self.row_width()
        dtype = self.runner.model_loader.dtype
        rows = rows_per_page(arena.grid.page_bytes, width, dtype)
        cache = arena.register_cache(embed_layout(MM_EMBED, width, dtype, rows))
        self.pool = cache.tensor("rows")
        self.rows_per_slot = rows
        return cache

    def zero_slots(self, slots) -> None:
        """Zero released media slots on the forward stream, before any later
        tenant of their pages: a KV page's unwritten slots must not read as
        NaN."""
        index = torch.as_tensor(slots, dtype=torch.long).to(self.pool.device, non_blocking=True)
        with torch.cuda.stream(self.runner.forward_stream):
            self.pool.index_fill_(0, index, 0)

    def _store_rows(self, embeddings, slots, num_rows: int) -> None:
        """Write an item's encoded media rows into its slots, row ``j`` at
        row ``j % rows_per_slot`` of ``slots[j // rows_per_slot]``."""
        per = self.rows_per_slot
        if len(slots) != -(-num_rows // per):
            raise RuntimeError(f"{len(slots)} media slots for {num_rows} rows")
        j = np.arange(num_rows)
        device = self.pool.device
        page = torch.from_numpy(np.asarray(slots, dtype=np.int64)[j // per]).to(device, non_blocking=True)
        off = torch.from_numpy(j % per).to(device, non_blocking=True)
        at = 0
        for rows in _leaf_rows(embeddings):
            n = rows.shape[0]
            if at + n > num_rows:
                break
            self.pool.index_put_((page[at:at + n], off[at:at + n]), rows)
            at += n
        if at != num_rows:
            raise ValueError(f"Expected {num_rows} visual embedding rows, got more or fewer")

    def rows_config(self) -> Tuple[List[int], bool, float, bool]:
        """How the engine core describes each step's prefill rows: the
        placeholder ids, whether positions are three-axis rotary ones,
        video frames per rotary time step, and whether the MTP head embeds
        media rows."""
        vision = getattr(self.runner.model.config, "vision_config", None)
        tokens_per_second = float(getattr(vision, "tokens_per_second", None) or 1.0)
        return (list(map(int, self.runner.model.get_mm_placeholder_token_ids())), bool(self.runner.uses_mrope),
                tokens_per_second, self._draft_reads_media())

    def _draft_reads_media(self) -> bool:
        return self.runner.speculator.enabled and getattr(
            getattr(self.runner.model, "mtp", None), "supports_visual_inputs", False)

    @torch.inference_mode()
    def prepare(self, seqs: List[Request], *, num_decodes: int, rows) -> Optional[torch.Tensor]:
        """Get a staged step's media ready: encode the items its plan names
        into their slots, and leave :meth:`embeddings` what to read.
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
        mm, tokens = rows.mm, int(rows.qsl[-1])
        first_prompt, shifted = int(rows.qsl[num_decodes]), None
        if mm is None:
            if rows.encodes or any(seq.has_media for seq in seqs[num_decodes:]):
                raise RuntimeError("media prefill rows without the plan's media rows")
            self.runner.input_data.mm_step = MmStep(first_prompt, tokens)
            return None
        if mm.flags & MM_MISSING:
            raise RuntimeError("media rows without slots")
        for call in rows.encodes:
            self._encode(call)
        if mm.flags & MM_MTP and tokens > first_prompt:
            media = self._rows_at(mm.mtp_slot, mm.mtp_off) if len(mm.mtp_slot) else None
            shifted = MtpVisual(
                ready=not mm.flags & MM_WAITING, tokens=tokens,
                indices=torch.as_tensor(mm.mtp_idx).to(self.pool.device, non_blocking=True),
                rows=None if media is None else media[:, :self.runner.hidden_size])
        self.runner.input_data.mm_step = MmStep(first_prompt, tokens, mm, shifted)
        # Qwen-VL's three-axis positions; Kimi keeps plain ones.
        return rows.positions if self.runner.uses_mrope else None

    def mrope_spec(self) -> Optional[Tuple[int, float, bool]]:
        """``(spatial_merge_size, tokens_per_second, per_frame_video)`` the
        Rust side computes each prompt's rotary segment table from, or
        ``None`` when the model has no multimodal rotary positions."""
        if not self.runner.uses_mrope:
            return None
        vision = self.runner.model.config.vision_config
        return (int(vision.spatial_merge_size),
                float(getattr(vision, "tokens_per_second", None) or 1.0),
                bool(getattr(self.runner.model, "mrope_per_frame_video", False)))

    def _placeholder_ids(self) -> torch.Tensor:
        if self._placeholders is None:
            self._placeholders = torch.tensor(
                self.runner.model.get_mm_placeholder_token_ids(),
                device=self.runner.input_hidden_states.device)
        return self._placeholders

    def _encode(self, call) -> None:
        """Encode the media items of one encoder call into their slots."""
        inputs = [seq.mm_contents[item] for seq, item, _, _ in call]
        batch = inputs[0] if len(inputs) == 1 else {
            name: torch.cat([one[name] for one in inputs]) for name in inputs[0]
        }
        try:
            encoded = self.runner.model.embed_multimodal(**batch)
        except torch.OutOfMemoryError:
            # A single rank in a TP group cannot retry independently.
            if get_tp_size() != 1 or len(call) == 1:
                raise
            for one in call:
                self._encode([one])
            return
        if encoded is None or len(encoded) != len(call):
            raise RuntimeError("the media encoder returned the wrong number of items")
        for (_, _, rows, slots), embedding in zip(call, encoded):
            self._store_rows(embedding, slots, rows)

    @torch.inference_mode()
    def embeddings(self) -> Optional[torch.Tensor]:
        """The input embeddings of the prepared step, media rows merged in;
        ``None`` when the model can embed the token ids itself. Runs right
        before the forward, once the tokens of steps in flight are resolved.
        """
        step = self.runner.input_data.mm_step
        if step is None or (step.media is None and step.first_prompt == step.tokens):
            return None
        first, mm = step.first_prompt, step.media
        ids = self.runner.input_data.tokens[:step.tokens]
        visual = mask = None
        if mm is None:
            # A prompt's token that names a placeholder embeds as id 0.
            stray = torch.isin(ids, self._placeholder_ids())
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
                visual = (self._rows_at(mm.slot, mm.off)[:],)
        embeddings = self.runner.model.embed_input_ids(ids, visual, mask)
        if isinstance(embeddings, tuple):
            embeddings, deepstack = embeddings
            if deepstack is not None:
                self.runner.model._set_deepstack_input_embeds(deepstack)
        return embeddings

    def _rows_at(self, slot, off) -> PagedRows:
        """Media rows read in place from their slots."""
        device = self.pool.device
        return PagedRows(self.pool, torch.as_tensor(slot).to(device, non_blocking=True),
                         torch.as_tensor(off).to(device, non_blocking=True))

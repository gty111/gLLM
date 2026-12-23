"""Multimodal preprocessing for :class:`ModelRunner`.

Method bodies here were moved verbatim out of ``gllm.runtime.model_runner``;
:class:`MmMixin` is mixed into ``ModelRunner`` (and thereby
``OverlapModelRunner``) so every ``self`` reference and call site keeps its
original meaning.
"""

import hashlib
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import torch

from gllm.distributed.parallel_state import get_tp_size, is_first_pp_rank
from gllm.disagg.paging import PagedRows
from gllm.multimodal.batching import pack_media_items, split_media_items
from gllm.multimodal.common import media_row_width
from gllm.multimodal.media import local_media
from gllm.runtime.core_plan import MASK_MEDIA, MASK_STRAY, MM_MISSING, MM_MTP, MM_STRAY, MM_WAITING
from gllm.runtime.sequence import GenerationSequence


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
    # media items to encode (``_mm_encodes``: ``(seq, item, slots)``),
    # replaced with each plan, never mutated; its media rows say where every
    # prefill row reads them.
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
        arena's runtime headroom: images at the processor's pixel bound, as
        many as one call packs (``max_num_batched_tokens`` rows) or one when
        a single image is larger. Returns the rows encoded; ``None`` when
        there is no image processor to build the inputs."""
        from PIL import Image

        processor = self.image_processor
        if processor is None:
            return None
        max_pixels = getattr(processor, "max_pixels", None) or (processor.size or {}).get("longest_edge")
        if not max_pixels:
            return None
        side = int(max_pixels ** 0.5)
        image = Image.new("RGB", (side, side), (127, 127, 127))
        describe = getattr(self.model, "multimodal_batch_layout", None)
        count = 1
        if describe is not None:
            one = dict(processor(images=[image], return_tensors="pt"))
            rows = sum(sum(layout.costs) for layout in describe(one))
            count = max(1, self.max_num_batched_tokens // max(rows, 1))
        mm_input = dict(processor(images=[image] * count, return_tensors="pt"))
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
        rows = rows_per_page(arena.physical_page_bytes, width, dtype)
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
        self, seqs: List[GenerationSequence], *, num_decodes: int, rows,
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

        Returning a context dict (instead of going straight to GPU work) lets
        the overlap scheduler run this phase concurrently with the previous
        batch's GPU forward.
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
            if encodes or any(getattr(seq, "_media", None) is not None
                              for seq in seqs[num_decodes:]):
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

    def _mm_placeholder_mask(self, input_ids_cpu: torch.Tensor) -> torch.Tensor:
        """Which of ``input_ids_cpu`` are multimodal placeholders (on CPU)."""
        placeholder_token_id_cpu = torch.tensor(
            self.model.get_mm_placeholder_token_ids(), device="cpu"
        )
        return torch.isin(input_ids_cpu, placeholder_token_id_cpu)

    def _mm_run_processor(
        self, seq: GenerationSequence
    ) -> Tuple[Dict, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """The prompt's processor outputs ``(mm_input, image_grid_thw,
        video_grid_thw)``: the front end (or the encoder service's front
        end) ran the image/video processors and expanded the placeholders;
        the worker never decodes raw media itself."""
        preprocessed = (seq.mm_contents or {}).get("preprocessed")
        if preprocessed is None:
            raise RuntimeError(f"seq {seq.seq_id}: media must arrive preprocessed by the front end")
        mm_input = dict(preprocessed)
        return mm_input, mm_input.get("image_grid_thw"), mm_input.get("video_grid_thw")

    def _mm_build_is_multimodal_cpu(
        self, seq: GenerationSequence, start: int = 0, end: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build CPU IDs and placeholder mask for the requested token span.

        Explicitly CPU-side: the repo sets the default device to CUDA
        via ``ModelLoader``, so a bare ``torch.tensor(...)`` would
        silently allocate on GPU and the ``torch.isin`` below would
        launch a kernel on the default stream -- defeating overlap with
        the previous batch's forward.
        """
        input_ids_cpu = torch.tensor(seq.token_ids[start:end], device="cpu")
        return input_ids_cpu, self._mm_placeholder_mask(input_ids_cpu)

    def _mm_precompute_hash(self, seq: GenerationSequence) -> None:
        """Run the processors and lay out the prompt's media items before
        the engine core admits it.

        The core hashes ``seq.hash_token_ids`` for its prefix cache when
        present and otherwise ``seq.token_ids``; without content-derived
        placeholder ids every image-bearing prompt would share pages over
        its image span (wrong-image answers).

        The front end sends each item's content digest and the prompt with
        those keys spliced over the placeholders (``seq.hash_token_ids``);
        a request without them is refused.

        Side effects:
            * ``seq._mm_precomputed`` keeps the processor outputs and the
              placeholder mask, to encode the prompt's items whenever the
              core names them (again after a recompute).
            * ``seq._media`` lays out the prompt's media items
              (:class:`~gllm.multimodal.media.PromptMedia`) and
              ``seq._mm_parts`` their encoder inputs.
        """
        if not self.use_mm:
            return
        if seq.mm_contents is None:
            return
        if getattr(seq, "_mm_precomputed", None) is not None:
            return  # already built (e.g. preemption + re-schedule).

        # The front end keys each item by content (prompt order) and
        # splices those keys into ``hash_token_ids``.
        item_hashes = getattr(seq, "mm_item_hashes", None)
        if not item_hashes or seq.hash_token_ids is None:
            raise RuntimeError(f"seq {seq.seq_id}: the front end sent no media keys")
        mm_input, image_grid_thw, video_grid_thw = self._mm_run_processor(seq)
        input_ids_cpu, is_multimodal_cpu = self._mm_build_is_multimodal_cpu(seq)

        if self.uses_mrope and getattr(seq, "mrope_table", None) is None:
            raise RuntimeError(f"seq {seq.seq_id}: the front end sent no rotary table")
        seq._mm_precomputed = {
            "mm_input": mm_input,
            "image_grid_thw": image_grid_thw,
            "video_grid_thw": video_grid_thw,
            "input_ids_cpu": input_ids_cpu,
            "is_multimodal_cpu": is_multimodal_cpu,
            "mm_bundle_key": hashlib.sha256(b"".join(item_hashes)).digest(),
        }
        self._mm_layout(seq, item_hashes)

    def _mm_layout(self, seq, item_hashes) -> None:
        """Split the prompt's media into items the core caches by content:
        one per image or video when the model describes its encoder inputs
        per item, else the whole prompt's media as one."""
        pre = seq._mm_precomputed
        mm_input = pre["mm_input"]
        describe = getattr(self.model, "multimodal_batch_layout", None)
        parts = split_media_items(mm_input, describe(mm_input)) if describe and mm_input else None
        config = self.model.config
        modality_ids = {}
        for modality in {part.modality for part in parts or ()}:
            token = getattr(config, f"{modality}_token_id", None)
            if token is None:
                parts = None
                break
            modality_ids[modality] = int(token)
        bundle = pre["mm_bundle_key"] or hashlib.sha256(
            f"request:{seq.seq_id}".encode()).digest()
        seq._media = local_media(
            pre["input_ids_cpu"], pre["is_multimodal_cpu"], modality_ids,
            [(part.modality, part.cost) for part in parts] if parts else None,
            item_hashes or [], bundle)
        seq._mm_parts = parts if seq._media is not None and seq._media.encode != [None] else None

    def _mm_run_encodes(self, encodes) -> None:
        """Encode the media items the plan named into their slots, packing
        compatible items (across requests) into shared encoder calls."""
        if not encodes:
            return
        singles = []
        pending = []
        for seq, idx, slots in encodes:
            media = seq._media
            part = media.encode[idx] if media.encode is not None else None
            if part is None or seq._mm_parts is None:
                singles.append((seq, idx, slots))
            else:
                pending.append((seq._mm_parts[part], slots, media.rows[idx]))
        for seq, idx, slots in singles:
            # The whole prompt's media as one item.
            out = self.model.embed_multimodal(**seq._mm_precomputed["mm_input"])
            self._mm_store_rows(() if out is None else out, slots, seq._media.rows[idx])
        pending.sort(key=lambda entry: entry[0].modality)
        group = []
        cost = 0
        for entry in pending:
            item = entry[0]
            if group and (
                not group[0][0].compatible_with(item)
                or cost + item.cost > self.max_num_batched_tokens
            ):
                self._mm_encode_group(group)
                group = []
                cost = 0
            group.append(entry)
            cost += item.cost
        if group:
            self._mm_encode_group(group)

    def _mm_encode_group(self, group) -> None:
        try:
            encoded = self.model.embed_multimodal(
                **pack_media_items([item for item, _, _ in group]))
        except torch.OutOfMemoryError:
            # A single rank in a TP group cannot retry independently.
            if get_tp_size() != 1 or len(group) == 1:
                raise
            for entry in group:
                self._mm_encode_group([entry])
            return
        if encoded is None or len(encoded) != len(group):
            raise RuntimeError("Batched media encoder returned the wrong number of items")
        for (_, slots, rows), embedding in zip(group, encoded):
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
        self._mm_run_encodes(ctx["encodes"])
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
        self, seqs: List[GenerationSequence], *, num_decodes: int, rows,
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

"""Multimodal preprocessing for :class:`ModelRunner`.

Method bodies here were moved verbatim out of ``gllm.runtime.model_runner``;
:class:`MmMixin` is mixed into ``ModelRunner`` (and thereby
``OverlapModelRunner``) so every ``self`` reference and call site keeps its
original meaning.
"""

import hashlib
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers.image_utils import load_images
from transformers.video_utils import load_video

from gllm.distributed.parallel_state import get_tp_size, is_first_pp_rank
from gllm.multimodal import mrope
from gllm.disagg.paging import PagedRows
from gllm.multimodal.batching import pack_media_items, split_media_items
from gllm.multimodal.media import PromptMedia, local_media
from gllm.runtime.sequence import GenerationSequence


# High-id offset for the synthetic ``pad_id``s spliced into the prefix-cache
# key. The flag bit ``1 << 30`` keeps these well above any real vocab id (the
# largest model in this repo, Qwen3.5, tops out around 250k) and below the
# default ``int64`` tokenizer ceiling. The low 30 bits carry 30 bits of the
# multimodal content hash so two distinct images produce different pad ids
# with overwhelming probability.
_MM_PAD_ID_BASE = 1 << 30
_MM_PAD_ID_MASK = _MM_PAD_ID_BASE - 1


def _concat_mrope_positions_pinned(
    positions: List[torch.Tensor],
) -> torch.Tensor:
    """Concatenate ``[3, tokens]`` MRoPE positions into pinned CPU memory.

    ``torch.concat`` returns pageable memory even when every input is on the
    CPU.  The following H2D copy is therefore synchronizing despite being
    requested with ``non_blocking=True``.  Materializing the final layout
    directly in pinned memory keeps that metadata upload asynchronous with the
    preceding model forward.
    """
    if not positions:
        return torch.empty(
            (3, 0), dtype=torch.long, device="cpu", pin_memory=True
        )
    total_tokens = sum(int(position.shape[1]) for position in positions)
    output = torch.empty(
        (3, total_tokens),
        dtype=positions[0].dtype,
        device="cpu",
        pin_memory=True,
    )
    offset = 0
    for position in positions:
        num_tokens = int(position.shape[1])
        output[:, offset : offset + num_tokens].copy_(position)
        offset += num_tokens
    return output


def _mm_pad_id_from_hash(mm_hash: bytes) -> int:
    return _MM_PAD_ID_BASE | (int.from_bytes(mm_hash[:4], "big") & _MM_PAD_ID_MASK)


def _hash_tensor_bytes(*tensors: torch.Tensor) -> bytes:
    """Stable digest over the concatenated raw bytes of one or more tensors.

    Vision-tower inputs (pixel_values, grid_thw, timestamps, ...) are CPU-
    side when this runs (forced by ``_mm_prepare_cpu``), so we can lift the
    underlying storage directly without an extra D2H copy.
    """
    h = hashlib.sha256()
    for t in tensors:
        if t is None:
            h.update(b"\x00")
            continue
        if t.device.type != "cpu":
            t = t.detach().cpu()
        t = t.contiguous()
        # Mix dtype + shape so two tensors with identical bytes but
        # different reinterpretations can't collide.
        h.update(str(t.dtype).encode())
        h.update(repr(tuple(t.shape)).encode())
        # Raw bytes via a uint8 view: numpy has no bfloat16.
        h.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
    return h.digest()


def _build_item_content_hash(
    pixel_values: torch.Tensor,
    grid_thw: torch.Tensor,
) -> bytes:
    """Per-item content hash, byte-identical to the monolith's i-th item hash.

    The monolith (:meth:`ModelRunner._build_mm_content_hashes`) computes each
    item's digest as ``_hash_tensor_bytes(pixel_chunk_i, image_grid_thw[i])``
    where ``pixel_chunk_i`` is this item's slice of the concatenated
    ``pixel_values`` and ``image_grid_thw[i]`` is the 1-D ``[3]`` grid row.

    The encoder runs the processor on a *single* image, so its ``pixel_values``
    already equals ``pixel_chunk_i`` and its ``grid_thw`` is ``[1, 3]``; we take
    row 0 to match the monolith's 1-D grid tensor exactly. This determinism is
    what lets the LM's prefix-cache pad ids agree across the two paths.
    """
    if isinstance(grid_thw, torch.Tensor) and grid_thw.ndim == 2:
        thw = grid_thw[0]
    else:
        thw = grid_thw
    return _hash_tensor_bytes(pixel_values, thw)


class MultiModalEmbeddingCache:
    """LRU cache over ``model.embed_multimodal(**mm_input)`` outputs.

    Key is the prompt-level digest of all of a sequence's multimodal items
    (concatenation of per-item sha256s, computed once in
    :meth:`_mm_prepare_cpu`). Value is the per-item embedding tuple that
    ``embed_multimodal`` returns — i.e. the same shape the model expects to
    splice back into the input embeddings.

    Eviction is byte-aware so a single huge ViT output can't squat on the
    pool indefinitely; once the running total exceeds ``max_bytes`` we evict
    LRU until back under the cap.
    """

    def __init__(self, max_entries: int = 64, max_mb: float = 256.0):
        self._cache: "OrderedDict[bytes, tuple]" = OrderedDict()
        self.max_entries = max_entries
        self.max_bytes = int(max_mb * 1024 * 1024)
        self._cur_bytes = 0
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _size_of(value) -> int:
        if value is None:
            return 0
        total = 0
        for t in value:
            if isinstance(t, torch.Tensor):
                total += t.element_size() * t.numel()
        return total

    def get(self, key: Optional[bytes]):
        if key is None:
            return None
        v = self._cache.get(key)
        if v is None:
            self.misses += 1
            return None
        self.hits += 1
        self._cache.move_to_end(key)
        return v

    def put(self, key: Optional[bytes], value) -> None:
        if key is None or value is None:
            return
        sz = self._size_of(value)
        if sz > self.max_bytes:
            # Don't even try to cache something that wouldn't fit; the
            # eviction loop would just thrash.
            return
        if key in self._cache:
            self._cur_bytes -= self._size_of(self._cache[key])
            self._cache.move_to_end(key)
        self._cache[key] = value
        self._cur_bytes += sz
        # Evict by entry count first, then by byte budget.
        while len(self._cache) > self.max_entries or self._cur_bytes > self.max_bytes:
            _, evicted = self._cache.popitem(last=False)
            self._cur_bytes -= self._size_of(evicted)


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
    # media items to encode (``_mm_encodes``: ``(seq, item, slots)``) and the
    # slots of every item its prefill rows read (``_mm_reads``: request ->
    # slots per item, empty for an item not held). Both are replaced with
    # each plan, never mutated.
    _mm_pool: Optional[torch.Tensor] = None
    _mm_rows_per_slot = 0
    _mm_encodes: List = []
    _mm_reads: Dict[int, List[List[int]]] = {}

    # ---- media rows in arena slots ------------------------------------------

    def mm_row_width(self) -> int:
        """Width of one encoded media row: the vision output, with any
        deepstack levels concatenated."""
        vision = getattr(self.model.config, "vision_config", None)
        out = getattr(vision, "out_hidden_size", None)
        if out is None:
            return int(self.hidden_size)
        return int(out * (1 + len(getattr(vision, "deepstack_visual_indexes", None) or [])))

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

    def _mm_paged(self, seq, media: PromptMedia, reads, first: int, count: int):
        """Slot and row-in-slot of a prompt's visual rows ``[first, first +
        count)``, from the slots the plan names."""
        got = None if reads is None else media.paged(reads, first, count, self._mm_rows_per_slot)
        if got is None:
            raise RuntimeError(
                f"request {seq.seq_id}: media rows [{first}, {first + count}) without slots")
        return got

    def _mm_mtp_visual(self) -> bool:
        return bool(getattr(self, "mtp_enabled", False)) and getattr(
            getattr(self.model, "mtp", None), "supports_visual_inputs", False)

    def _mm_mtp_chunk(self, seq, media: PromptMedia, reads, start: int, end: int):
        """Visual replacements for the MTP input shifted one token left:
        ``(start, end, indices, rows)``, ``rows`` as :meth:`_mm_paged` gives
        them. Includes the *next* chunk's first visual row when the boundary
        splits an image; ``None`` while a disaggregated encoder has not
        supplied it yet. Deepstack residuals belong to the target layers, not
        to the MTP head's input embedding."""
        n = media.mask.numel()
        shifted_end = min(end + 1, n)
        st = self.disagg_embeds.get(seq.seq_id)
        if st is not None and shifted_end > self._disagg_ready_len(st):
            return None
        lo = min(start + 1, n)
        indices = media.mask[lo:shifted_end].nonzero(as_tuple=True)[0]
        if not indices.numel():
            return start, end, indices, None
        first, count = media.visual_slice(lo, shifted_end)
        return start, end, indices, self._mm_paged(seq, media, reads, first, count)

    @torch.inference_mode()
    def _mm_prepare_cpu(
        self, seqs: List[GenerationSequence], *, num_decodes: int, rows,
    ) -> Dict:
        """CPU phase of :meth:`mm_prepare_inputs`.

        ``rows`` (:class:`~gllm.runtime.input_data.StagedRows`) describes
        each row as staged and its leading ``num_decodes`` rows are decode
        (or verify) rows: a request's record need not follow its progress.

        Computes mrope positions and, per prefill row, its placeholder mask
        and where its visual rows live: in the slots of the prompt's media
        items the plan names (written by the plan's encodes, run first in
        :meth:`_mm_prepare_gpu`, or earlier by a disaggregated encoder).
        Decode rows only contribute positions and a token count: their
        embedding rows are re-written in one fused call by
        :meth:`OverlapModelRunner._fixup_vl_decode_embeddings` on the forward
        stream, so we skip the per-seq ``embed_input_ids`` launch entirely.

        Returning a context dict (instead of going straight to GPU work) lets
        the overlap scheduler run this phase concurrently with the previous
        batch's GPU forward.
        """
        if num_decodes is not None and not 0 <= num_decodes <= len(seqs):
            raise ValueError("decode partition is outside the current batch")
        # Encoded once, by the step whose plan named them.
        encodes, self._mm_encodes = self._mm_encodes, []
        if not encodes and self._mm_text_only(seqs, num_decodes):
            # No row carries media: the forward embeds every token from its
            # id and derives the positions on the device.
            return {
                "prefill_works": [],
                "encodes": [],
                "mrope_positions": None,
                "num_decode_tokens": int(rows.qsl[num_decodes]),
                "num_text_tokens": int(rows.qsl[-1]),
            }
        batch_positions: List[torch.Tensor] = []
        prefill_works: List[Dict] = []
        num_decode_tokens = 0

        if num_decodes:
            # Decode tokens: positions only; embed is deferred to fixup.
            decode_positions, num_decode_tokens = self._mm_decode_positions(
                rows.ctx[:num_decodes], rows.qlen[:num_decodes], rows.delta[:num_decodes],
            )
            batch_positions.append(decode_positions)

        mtp = self._mm_mtp_visual()
        for i in range(num_decodes, len(seqs)):
            seq = seqs[i]
            start, end, ids = rows.span(i)
            work = {"seq": seq, "row": i, "ids": ids, "visual": None, "mtp": None}
            media = getattr(seq, "_media", None)
            if media is None:
                # Text: only the scheduled span is materialized.
                positions = torch.arange(start, end, device="cpu")
                batch_positions.append(
                    positions.unsqueeze(0).expand(3, -1) if self.uses_mrope else positions)
                work["mask"] = self._mm_placeholder_mask(ids)
                prefill_works.append(work)
                continue
            batch_positions.append(self._mm_positions(seq, start, end))
            work["mask"] = media.span_mask(start, end)
            # Sliced by placeholder ordinal: chunks and prefix hits may start
            # in the middle of an item.
            first, count = media.visual_slice(start, end)
            reads = self._mm_reads.get(getattr(seq, "_core_req", None))
            if count:
                work["visual"] = self._mm_paged(seq, media, reads, first, count)
            if mtp:
                work["mtp"] = self._mm_mtp_chunk(seq, media, reads, start, end)
            prefill_works.append(work)

        # Qwen-VL packs positions as (3, N) and concatenates on the token axis
        # (dim=1); Kimi uses 1-D positions (dim=0). Kimi's result is discarded
        # by callers (``set_mrope_position`` is skipped) but we still build a
        # well-formed tensor.
        if self.uses_mrope:
            mrope_positions = _concat_mrope_positions_pinned(batch_positions)
        elif batch_positions:
            mrope_positions = torch.concat(batch_positions, dim=0)
        else:
            mrope_positions = None
        return {
            "prefill_works": prefill_works,
            "encodes": encodes,
            "mrope_positions": mrope_positions,
            "num_decode_tokens": num_decode_tokens,
        }

    def _mm_text_only(self, seqs, num_decodes: int) -> bool:
        """Whether no prefill row of the step carries media, for a Qwen-VL
        model, whose text embedding is the token embedding."""
        if not self.uses_mrope:
            return False
        return all(getattr(seq, "_media", None) is None for seq in seqs[num_decodes:])

    def _mm_decode_positions(self, ctx, qlen, delta):
        """Positions of decode rows with ``ctx`` cached and ``qlen`` query
        tokens each, built in one pass.

        mrope (Qwen-VL) rows are the text position plus the request's rotary
        offset ``delta``, which the engine core stages per row, on all three
        components. Kimi uses plain positions, discarded by the caller.
        """
        starts = np.asarray(ctx, dtype=np.int64).copy()
        counts = np.asarray(qlen, dtype=np.int64)
        if self.uses_mrope:
            starts += np.asarray(delta, dtype=np.int64)
        total = int(counts.sum())
        # positions[t] = start[row(t)] + (t - first token of row(t))
        offsets = np.cumsum(counts) - counts
        positions = np.arange(total, dtype=np.int64) + np.repeat(starts - offsets, counts)
        positions = torch.from_numpy(positions)
        if self.uses_mrope:
            positions = positions.unsqueeze(0).expand(3, -1)
        return positions, total

    def _mm_set_mrope(self, seq, image_grid_thw, video_grid_thw) -> None:
        """Give ``seq`` its prompt's rotary segment table and offset."""
        config = self.model.config
        vision = config.vision_config

        def grids(thw):
            return [] if thw is None else [list(map(int, g)) for g in thw.tolist()]

        seq.mrope_table, seq.mrope_delta = mrope.segments(
            seq.token_ids, grids(image_grid_thw), grids(video_grid_thw),
            image_token_id=config.image_token_id, video_token_id=config.video_token_id,
            spatial_merge_size=vision.spatial_merge_size,
            tokens_per_second=(getattr(vision, "tokens_per_second", None) or 1.0),
            per_frame_video=getattr(self.model, "mrope_per_frame_video", False),
        )

    def _mm_positions(self, seq, start: int, end: int) -> torch.Tensor:
        """Positions ``[start, end)`` of ``seq``: from its rotary segment
        table for mrope (``[3, n]``), else plain (Kimi)."""
        if not self.uses_mrope:
            return torch.arange(start, end, device="cpu")
        vision = self.model.config.vision_config
        return torch.from_numpy(mrope.span_positions(
            seq.mrope_table, start, end,
            tokens_per_second=(getattr(vision, "tokens_per_second", None) or 1.0)))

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
        """Run image/video processors for ``seq.mm_contents``.

        Returns ``(mm_input, image_grid_thw, video_grid_thw)``. The
        grid tensors are forced to CPU because ``get_input_positions``
        (and our content hashing) does per-element Python indexing on
        them; leaving CUDA tensors there would trigger a D2H sync per
        element and serialize the prepare-input stage against the
        previous batch's forward.
        """
        mm_input: Dict = {}
        image_grid_thw: Optional[torch.Tensor] = None
        video_grid_thw: Optional[torch.Tensor] = None
        preprocessed = (seq.mm_contents or {}).get("preprocessed")
        if preprocessed is not None:
            # A gateway already ran the image/video processors (and expanded
            # the prompt's placeholders); its tensors stand in for theirs.
            mm_input = dict(preprocessed)
            image_grid_thw = mm_input.get("image_grid_thw")
            video_grid_thw = mm_input.get("video_grid_thw")
            return mm_input, image_grid_thw, video_grid_thw
        if seq.mm_contents is not None and self.is_kimi_mm:
            return self._mm_run_processor_kimi(seq)
        if seq.mm_contents is not None:
            if len(seq.mm_contents["image"]) != 0:
                images = load_images(seq.mm_contents["image"])
                images_input = self.image_processor(images=images)
                mm_input.update(images_input)
                image_grid_thw = images_input["image_grid_thw"]
            if len(seq.mm_contents["video"]) != 0:
                videos = []
                video_metadata = []
                for video_content in seq.mm_contents["video"]:
                    video_data, metadata = load_video(video_content)
                    videos.append(video_data)
                    video_metadata.append(metadata)
                videos_input = self.video_processor(
                    videos=videos,
                    video_metadata=video_metadata,
                )
                mm_input.update(videos_input)
                video_grid_thw = videos_input["video_grid_thw"]
        if isinstance(image_grid_thw, torch.Tensor):
            image_grid_thw = image_grid_thw.cpu()
        if isinstance(video_grid_thw, torch.Tensor):
            video_grid_thw = video_grid_thw.cpu()
        return mm_input, image_grid_thw, video_grid_thw

    def _mm_run_processor_kimi(
        self, seq: GenerationSequence
    ) -> Tuple[Dict, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Kimi-K2.5 image + video preprocessing.

        ``KimiK25VisionProcessor.preprocess`` takes a list of media dicts
        (``{"type":"image",...}`` or ``{"type":"video_chunk",...}``) and returns
        ``pixel_values`` (patchified, ``[sum(t*h*w), 3, ps, ps]``) plus
        ``grid_thws`` (``[num_items, 3]``; video chunks have ``t>1``). We build
        one combined media list in embed order -- all images first, then every
        video's temporal chunks -- matching ``build_kimi_input_ids``'s
        placeholder order and ``embed_multimodal``'s iteration. ``grid_thws`` is
        surfaced as ``image_grid_thw`` so the generic content-hashing path
        (``prod(dim=-1)`` + ``split``) covers every item, while ``grid_thws``
        stays in ``mm_input`` for ``embed_multimodal``.
        """
        from PIL import Image as _PILImage
        from transformers.image_utils import load_image as _hf_load_image

        from gllm.models.kimi_k25_vision import split_video_chunks

        medias = []
        for img_ref in seq.mm_contents["image"]:
            pil = (
                img_ref
                if isinstance(img_ref, _PILImage.Image)
                else _hf_load_image(img_ref)
            )
            medias.append({"type": "image", "image": pil})
        cfg = self.processor.media_processor.media_proc_cfg
        for vid_ref in seq.mm_contents["video"]:
            for chunk in split_video_chunks(vid_ref, cfg):
                medias.append(chunk)

        mm_input: Dict = {}
        image_grid_thw: Optional[torch.Tensor] = None
        if medias:
            preprocessed = self.processor.media_processor.preprocess(
                medias, return_tensors="pt"
            )
            mm_input["pixel_values"] = preprocessed["pixel_values"]
            mm_input["grid_thws"] = preprocessed["grid_thws"]
            image_grid_thw = preprocessed["grid_thws"]
        if isinstance(image_grid_thw, torch.Tensor):
            image_grid_thw = image_grid_thw.cpu()
        return mm_input, image_grid_thw, None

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

        Side effects:
            * ``seq.hash_token_ids`` is populated when the prompt has
              at least one mm item, ``None`` otherwise.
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

        mm_input, image_grid_thw, video_grid_thw = self._mm_run_processor(seq)
        input_ids_cpu, is_multimodal_cpu = self._mm_build_is_multimodal_cpu(seq)
        mm_bundle_key, item_hashes, prompt_order = self._mm_item_hashes(
            seq, mm_input, image_grid_thw, video_grid_thw, is_multimodal_cpu)

        if self.uses_mrope and getattr(seq, "mrope_table", None) is None:
            self._mm_set_mrope(seq, image_grid_thw, video_grid_thw)
        seq._mm_precomputed = {
            "mm_input": mm_input,
            "image_grid_thw": image_grid_thw,
            "video_grid_thw": video_grid_thw,
            "input_ids_cpu": input_ids_cpu,
            "is_multimodal_cpu": is_multimodal_cpu,
            "mm_bundle_key": mm_bundle_key,
        }
        self._mm_layout(seq, item_hashes, prompt_order)

    def _mm_layout(self, seq, item_hashes, prompt_order: bool) -> None:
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
            item_hashes or [], bundle, prompt_order=prompt_order)
        seq._mm_parts = parts if seq._media is not None and seq._media.encode != [None] else None

    def _mm_item_hashes(
        self, seq, mm_input, image_grid_thw, video_grid_thw, is_multimodal_cpu,
    ) -> Tuple[Optional[bytes], List[bytes], bool]:
        """Set ``seq.hash_token_ids``; return the prompt's media key, each
        item's digest, and whether those are in prompt order (else in the
        model's embedding order).

        The front end sends each item's digest (prompt order) and the
        spliced prompt; a request without them hashes its processor outputs
        here."""
        item_hashes = getattr(seq, "mm_item_hashes", None)
        if item_hashes:
            if seq.hash_token_ids is None:
                seq.hash_token_ids = self._splice_mm_pad_ids(
                    seq.token_ids, is_multimodal_cpu, item_hashes)
            return hashlib.sha256(b"".join(item_hashes)).digest(), list(item_hashes), True
        mm_bundle_key, item_hashes = self._build_mm_content_hashes(
            mm_input, image_grid_thw, video_grid_thw
        )
        seq.hash_token_ids = (
            self._splice_mm_pad_ids(seq.token_ids, is_multimodal_cpu, item_hashes)
            if item_hashes else None
        )
        return mm_bundle_key, item_hashes, False

    @staticmethod
    def _build_mm_content_hashes(
        mm_input: Dict,
        image_grid_thw: Optional[torch.Tensor],
        video_grid_thw: Optional[torch.Tensor],
    ) -> Tuple[Optional[bytes], List[bytes]]:
        """Hash each MM item's content, return (prompt-level key, per-item).

        Per-item hash mixes pixel bytes + grid shape so two crops of the
        same image with different processor settings still differ. The
        prompt-level key is the concatenation of all per-item digests in
        the order they appear in ``mm_input`` (image items, then video
        items, mirroring :meth:`embed_multimodal`'s iteration). ``None`` is
        returned when there's nothing multimodal in the prompt — that
        signals downstream that the seq is text-only and falls back to the
        cheap ``token_ids`` cache key.
        """
        item_hashes: List[bytes] = []

        pixel_values = mm_input.get("pixel_values")
        if pixel_values is not None and image_grid_thw is not None:
            sizes = image_grid_thw.prod(dim=-1).tolist()
            if isinstance(pixel_values, torch.Tensor):
                chunks = pixel_values.split(sizes, dim=0)
            else:
                chunks = pixel_values
            for chunk, thw in zip(chunks, image_grid_thw):
                item_hashes.append(_hash_tensor_bytes(chunk, thw))

        pixel_values_videos = mm_input.get("pixel_values_videos")
        if pixel_values_videos is not None and video_grid_thw is not None:
            sizes = video_grid_thw.prod(dim=-1).tolist()
            if isinstance(pixel_values_videos, torch.Tensor):
                chunks = pixel_values_videos.split(sizes, dim=0)
            else:
                chunks = pixel_values_videos
            for chunk, thw in zip(chunks, video_grid_thw):
                item_hashes.append(_hash_tensor_bytes(chunk, thw))

        if not item_hashes:
            return None, []
        bundle = hashlib.sha256()
        for h in item_hashes:
            bundle.update(h)
        return bundle.digest(), item_hashes

    @staticmethod
    def _splice_mm_pad_ids(
        token_ids: List[int],
        is_multimodal_cpu: torch.Tensor,
        item_hashes: List[bytes],
    ) -> List[int]:
        """Return a copy of ``token_ids`` with placeholder spans rewritten.

        Each contiguous run of multimodal placeholders is replaced by a
        single ``pad_id`` derived from the next item's content hash, so the
        engine core's prefix-cache key naturally diverges between prompts
        whose only difference is the image content. Mirrors
        sglang's ``pad_input_tokens`` trick adapted to gllm's flat-page
        cache layout.
        """
        mask = (
            is_multimodal_cpu.tolist()
            if isinstance(is_multimodal_cpu, torch.Tensor)
            else list(is_multimodal_cpu)
        )
        out = list(token_ids)
        n = len(out)
        i = 0
        item_idx = 0
        while i < n:
            if not mask[i]:
                i += 1
                continue
            j = i
            while j < n and mask[j]:
                j += 1
            # ``item_hashes`` exhaustion would mean the processor produced
            # fewer MM items than there are placeholder spans, which
            # indicates a tokenizer/processor mismatch. We leave excess
            # spans untouched (falls back to the raw token id), which is
            # the safe-but-conservative behavior — at worst it widens the
            # cache hit set, never causing a false hit.
            if item_idx < len(item_hashes):
                pad_id = _mm_pad_id_from_hash(item_hashes[item_idx])
                for k in range(i, j):
                    out[k] = pad_id
                item_idx += 1
            i = j
        return out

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

        Encodes the media items the plan named into their slots, then runs
        each prefill row's embed, merging its visual rows read in place from
        the slots, and produces a single ``input_embeddings`` tensor laid
        out as ``[decode_rows, prefill_rows]``. Decode rows are an
        uninitialized placeholder; they will be overwritten by
        :meth:`OverlapModelRunner._fixup_vl_decode_embeddings` on the forward
        stream right before the model runs.
        """
        device = self.input_hidden_states.device
        # Forward-stream-owned references by batch row, consumed by the MTP
        # KV refresh before the next GPU prep.
        self._mtp_prefill_visual = {}
        self._mm_run_encodes(ctx["encodes"])
        # Leading tokens the forward embeds from their ids: the decode rows,
        # or every row of a step without media.
        num_text_tokens = ctx.get("num_text_tokens")
        self._vl_text_tokens = (
            num_text_tokens or ctx["num_decode_tokens"], ctx["num_decode_tokens"])
        if num_text_tokens is not None:
            if not num_text_tokens:
                return None
            # Overwritten by ``_fixup_vl_decode_embeddings`` before the
            # forward reads it.
            return torch.empty(
                (num_text_tokens, self.hidden_size),
                device=self.input_hidden_states.device,
                dtype=self.input_hidden_states.dtype,
            )
        works = ctx["prefill_works"]
        # Every row's slot indices in one upload.
        parts = []
        for work in works:
            if work["visual"] is not None:
                parts.append(work["visual"])
            if work["mtp"] is not None and work["mtp"][3] is not None:
                parts.append(work["mtp"][3])
        if parts:
            index = torch.from_numpy(np.stack((
                np.concatenate([p for p, _ in parts]), np.concatenate([o for _, o in parts]))))
            if self._mm_pool.is_cuda:
                index = index.pin_memory()
            page_all, off_all = index.to(self._mm_pool.device, non_blocking=True)
        at = 0

        def take(pair) -> PagedRows:
            nonlocal at
            n = len(pair[0])
            rows = PagedRows(self._mm_pool, page_all[at:at + n], off_all[at:at + n])
            at += n
            return rows

        batch_embeddings: List[torch.Tensor] = []
        # Per-chunk deepstack tensors aligned 1-1 with ``batch_embeddings``.
        # ``None`` means "no deepstack contribution for this chunk" (decode
        # rows, text-only prompts, non-deepstack VL models). A single
        # buffer-write at the end of this method stitches the non-``None``
        # chunks into the right rows of the model's deepstack buffer.
        batch_deepstack: List[Optional[torch.Tensor]] = []
        for work in works:
            visual_chunk = None
            if work["visual"] is not None:
                visual_chunk = (take(work["visual"])[:],)
            if work["mtp"] is not None:
                start, end, indices, rows = work["mtp"]
                self._mtp_prefill_visual[work["row"]] = (
                    start, end, indices,
                    None if rows is None else take(rows)[:, :self.hidden_size])
            # One path for text, images and video: embed only this chunk, then
            # merge its visual rows (and produce only this chunk's deepstack).
            embed_result = self.model.embed_input_ids(
                work["ids"].to(device, non_blocking=True),
                visual_chunk,
                work["mask"].to(device, non_blocking=True),
            )
            if isinstance(embed_result, tuple):
                embedding, deepstack_chunk = embed_result
            else:
                embedding, deepstack_chunk = embed_result, None
            batch_embeddings.append(embedding)
            batch_deepstack.append(deepstack_chunk)

        num_decode_tokens = ctx["num_decode_tokens"]
        if num_decode_tokens > 0:
            # Placeholder rows; ``_fixup_vl_decode_embeddings`` re-embeds these
            # token positions in a single fused launch on the forward stream
            # after future-token resolution. ``empty`` is fine since the
            # contents are dead-on-arrival.
            placeholder = torch.empty(
                (num_decode_tokens, self.hidden_size),
                device=self.input_hidden_states.device,
                dtype=self.input_hidden_states.dtype,
            )
            batch_embeddings.insert(0, placeholder)
            # Decode rows must contribute zero deepstack residual (they
            # represent already-prefilled tokens whose visual residuals
            # are baked into the KV cache, not the input embedding).
            batch_deepstack.insert(0, None)

        if not batch_embeddings:
            return None

        # Stitch per-chunk deepstack tensors into the model's per-batch
        # buffer at the offsets matching the final concatenated layout.
        # This makes ``model._get_deepstack_input_embeds(num_tokens)``
        # return rows aligned 1-1 with ``hidden_states`` regardless of
        # prefix-cache hits or chunked prefill -- the deepstack residual
        # for a token T at batch row R will land exactly at buffer row R.
        if any(d is not None for d in batch_deepstack) and hasattr(
            self.model, "_set_deepstack_input_embeds"
        ):
            total_tokens = sum(e.shape[0] for e in batch_embeddings)
            # Zero positions that no chunk will write to (decode rows,
            # text-only chunks). ``_clear_deepstack_input_embeds`` after
            # the previous forward only zeroed up to that batch's row
            # count, so anything beyond it could still hold stale values.
            self.model._clear_deepstack_input_embeds(total_tokens)
            offset = 0
            for chunk, emb in zip(batch_deepstack, batch_embeddings):
                n = emb.shape[0]
                if chunk is not None:
                    self.model._set_deepstack_input_embeds(chunk, offset=offset)
                offset += n

        return torch.concat(batch_embeddings)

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

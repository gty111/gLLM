"""Vision model runner for encoder-disaggregated inference.

A single encoder replica (one process, one GPU) runs the vision tower and
nothing else: no language model, no KV cache, no scheduler, no sampler. Its
inputs are preprocessed by the encoder service exactly as the front end
preprocesses them for a model worker, and the embedding is NIXL-written
straight to the LM's pages.

Numerical equivalence with the monolith is preserved by reusing the exact
``model.embed_multimodal`` code path (via ``embed_multimodal_single``).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Optional

import torch
from logger import logger

from gllm.runtime.model_loader import (
    ModelLoader, check_vision_attention_backend, resolve_vision_attention_backend,
)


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
            return None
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


class VisionEncoderRunner:
    """Loads the vision tower and encodes preprocessed items."""

    def __init__(
        self,
        model_path: str,
        load_format: str = "auto",
        mm_embed_cache_mb: float = 256.0,
        max_num_batched_tokens: int = 8192,
        attention_backend: str = "auto",
    ):
        self.model_path = model_path
        # Construct ONLY the vision tower: ``skip_language=True`` so the loader
        # builds no language model / KV cache / scheduler / sampler, and
        # ``skip_visual=False`` so the tower itself is loaded.
        self.model_loader = ModelLoader(
            load_format,
            model_path,
            max_num_batched_tokens,
            skip_visual=False,
            skip_language=True,
        )
        assert self.model_loader.use_mm, (
            f"{model_path} is not a multimodal model; nothing for the encoder "
            "to do"
        )
        # Per-replica content-hash -> embedding dedup cache.
        self.mm_embed_cache = MultiModalEmbeddingCache(
            max_entries=256, max_mb=mm_embed_cache_mb
        )
        self.model: torch.nn.Module = None
        self.dtype = self.model_loader.dtype
        self.attention_backend = attention_backend
        # Rows of embedding per temporal group = grid h * w / merge**2.
        self.spatial_merge_size = self.model_loader.config.vision_config.spatial_merge_size

    def init(self, mp_load_progress=None) -> None:
        self.attention_backend = resolve_vision_attention_backend(
            self.model_loader.config, self.attention_backend, self.dtype
        )
        self.model = self.model_loader.load_model(mp_load_progress)
        self.model.eval()
        assert getattr(self.model, "visual", None) is not None, (
            "encoder model has no vision tower"
        )
        check_vision_attention_backend(self.model, self.attention_backend)
        logger.info(
            "VisionEncoderRunner ready: vision tower loaded, language model skipped"
        )

    @torch.inference_mode()
    def encode_segment(self, mm_input: Dict) -> torch.Tensor:
        """ViT on one item, or one run of a video's temporal groups. Qwen-VL
        vision towers attend within a temporal group, so concatenated segment
        outputs equal the whole-video embedding up to rounding."""
        return self.model.embed_multimodal_single(**mm_input)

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

from typing import Dict

import torch
from logger import logger

from gllm.multimodal.mixin import MultiModalEmbeddingCache
from gllm.runtime.model_loader import ModelLoader, check_vision_attention_backend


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
        self.attention_backend = self._resolve_attention_backend()
        self.model_loader.config.attention_backend = self.attention_backend
        self.model = self.model_loader.load_model(mp_load_progress)
        self.model.eval()
        assert getattr(self.model, "visual", None) is not None, (
            "encoder model has no vision tower"
        )
        check_vision_attention_backend(self.model, self.attention_backend)
        logger.info(
            "VisionEncoderRunner ready: vision tower loaded, language model skipped"
        )

    def _resolve_attention_backend(self) -> str:
        """The vision tower's attention kernel, validated on this GPU for its
        head shape. The vision attention has no KV cache, so the choice is
        independent of the language model's."""
        from gllm.layers.ops.flash_attn_compat import resolve_varlen_backend

        vc = self.model_loader.config.vision_config
        hidden = getattr(vc, "hidden_size", None) or getattr(vc, "vt_hidden_size")
        heads = getattr(vc, "num_heads", None) or getattr(vc, "vt_num_attention_heads")
        resolved, skipped = resolve_varlen_backend(
            self.attention_backend, heads, hidden // heads, self.dtype,
            torch.device("cuda", torch.cuda.current_device()),
        )
        for name, why in skipped.items():
            logger.warning(f"Vision attention backend {name} skipped: {why}")
        logger.info(
            f"Vision attention backend: {resolved} (requested {self.attention_backend})"
        )
        return resolved

    @torch.inference_mode()
    def encode_segment(self, mm_input: Dict) -> torch.Tensor:
        """ViT on one item, or one run of a video's temporal groups. Qwen-VL
        vision towers attend within a temporal group, so concatenated segment
        outputs equal the whole-video embedding up to rounding."""
        return self.model.embed_multimodal_single(**mm_input)

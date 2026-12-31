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

from gllm.models.settings import ModelSettings
from gllm.runtime.attention_backends import check_vision_backend, select_vision_backend
from gllm.runtime.model_loader import ModelLoader


class VisionEncoderRunner:
    """Loads the vision tower and encodes preprocessed items."""

    def __init__(
        self,
        model_path: str,
        load_format: str = "auto",
        max_num_batched_tokens: int = 8192,
        attention_backend: str = "auto",
    ):
        self.model_path = model_path
        self.max_num_batched_tokens = max_num_batched_tokens
        self.model_loader = ModelLoader(load_format, model_path)
        assert self.model_loader.use_mm, (
            f"{model_path} is not a multimodal model; nothing for the encoder "
            "to do"
        )
        self.model: torch.nn.Module = None
        self.dtype = self.model_loader.dtype
        self.attention_backend = attention_backend
        # Rows of embedding per temporal group = grid h * w / merge**2.
        self.spatial_merge_size = self.model_loader.config.vision_config.spatial_merge_size

    def init(self) -> None:
        self.attention_backend = select_vision_backend(
            self.model_loader.config.vision_config, self.attention_backend, self.dtype
        )
        self.model = self.model_loader.load_model(ModelSettings(
            max_num_batched_tokens=self.max_num_batched_tokens,
            vision_attention_backend=self.attention_backend,
            skip_language=True,
        ))
        self.model.eval()
        assert getattr(self.model, "visual", None) is not None, (
            "encoder model has no vision tower"
        )
        check_vision_backend(self.model, self.attention_backend)
        logger.info(
            "VisionEncoderRunner ready: vision tower loaded, language model skipped"
        )

    @torch.inference_mode()
    def encode_segment(self, mm_input: Dict) -> torch.Tensor:
        """ViT on one item, or one run of a video's temporal groups. Qwen-VL
        vision towers attend within a temporal group, so concatenated segment
        outputs equal the whole-video embedding up to rounding."""
        return self.model.embed_multimodal_single(**mm_input)

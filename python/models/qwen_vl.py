"""What the Qwen vision-language models share: a vision tower of packed images
whose attention runs over spans of patches, and a wrapper that puts it next to
a text model."""

from functools import lru_cache
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from gllm.distributed.parallel_state import divide, get_tp_size, is_first_pp_rank
from gllm.layers.linear import QKVParallelLinear, RowParallelLinear
from gllm.layers.ops.flash_attn_compat import (
    FlashInferRaggedPrefillPlan,
    flash_attn_varlen_func,
)
from gllm.layers.rotary_embedding import pack_vision_qkv

from .mixins import NestedLanguageModelMixin
from .utils import _merge_multimodal_embeddings
from .weight_loader import LoadContext, run_vision_loader


class VisionPatchEmbed(nn.Module):
    def __init__(self, vision_config, bias: bool):
        super().__init__()
        patch = vision_config.patch_size
        kernel = (vision_config.temporal_patch_size, patch, patch)
        self.proj = nn.Conv3d(
            vision_config.in_channels, vision_config.hidden_size,
            kernel_size=kernel, stride=kernel, bias=bias, device="cuda",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.shape[0]
        return self.proj(x.view(rows, -1, *self.proj.kernel_size)).view(rows, -1)


class VisionAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, quant_config, attention_backend: str):
        super().__init__()
        self.head_dim = divide(dim, num_heads)
        self.num_heads = divide(num_heads, get_tp_size())
        self.attention_backend = attention_backend
        self.qkv = QKVParallelLinear(
            dim, self.head_dim, num_heads, num_heads, bias=True, quant_config=quant_config,
        )
        self.proj = RowParallelLinear(dim, dim, quant_config=quant_config)

    def forward(self, x, rotary_cos_sin, cu_seqlens, max_seqlen, flashinfer_plan):
        rows = x.shape[0]
        # This rank's heads: [q | k | v].
        q, k, v = (part.view(rows, 1, self.num_heads, self.head_dim)
                   for part in self.qkv(x).chunk(3, dim=-1))
        output = flash_attn_varlen_func(
            *pack_vision_qkv(q, k, v, *rotary_cos_sin),
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            causal=False,
            backend=self.attention_backend,
            flashinfer_plan=flashinfer_plan,
        )
        return self.proj(output.reshape(rows, -1))


class VisionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp, norm_layer, quant_config, attention_backend: str):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        self.attn = VisionAttention(dim, num_heads, quant_config, attention_backend)
        self.mlp = mlp

    def forward(self, x, rotary_cos_sin, spans: dict):
        x = x + self.attn(self.norm1(x), rotary_cos_sin, **spans)
        return x + self.mlp(self.norm2(x))


@lru_cache(maxsize=1024)
def merge_order_positions(h: int, w: int, merge: int) -> np.ndarray:
    """``(row, column)`` of a frame's patches, in the order the processor packs
    them: one ``merge x merge`` square after the other."""
    grid = np.stack(np.meshgrid(np.arange(h), np.arange(w), indexing="ij"), axis=-1)
    return grid.reshape(h // merge, merge, w // merge, merge, 2).transpose(0, 2, 1, 3, 4).reshape(-1, 2)


class VisionTransformerBase(nn.Module):
    """Patch embedding, rotary positions and attention spans of a tower."""

    def __init__(self, vision_config, attention_backend: str, patch_bias: bool):
        super().__init__()
        self.hidden_size = vision_config.hidden_size
        self.num_heads = vision_config.num_heads
        self.spatial_merge_size = vision_config.spatial_merge_size
        self.attention_backend = attention_backend
        self.patch_embed = VisionPatchEmbed(vision_config, patch_bias)
        self._rotary_freqs = None

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.proj.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.patch_embed.proj.weight.device

    def rotary_cos_sin(self, positions: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """The rotary tables of patches at ``positions``, ``[rows, 2]``."""
        size = int(positions.max()) + 1
        if self._rotary_freqs is None or self._rotary_freqs.shape[0] < size:
            dim = self.hidden_size // self.num_heads // 2
            steps = torch.arange(0, dim, 2, dtype=torch.float, device=self.device) / dim
            sides = torch.arange(2 * size, dtype=torch.float, device=self.device)
            self._rotary_freqs = torch.outer(sides, 1.0 / 10000.0**steps)
        index = torch.from_numpy(positions).to(self.device, non_blocking=True)
        angles = self._rotary_freqs[index].flatten(1)
        return angles.cos(), angles.sin()

    def attention_spans(self, lengths: np.ndarray) -> dict:
        """What a block's attention takes to run over consecutive spans of
        ``lengths`` patches, each attending within itself."""
        bounds = torch.from_numpy(np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32))
        cu_seqlens = bounds.to(self.device)
        return {
            "cu_seqlens": cu_seqlens,
            "max_seqlen": int(lengths.max()),
            # Planned once for all the blocks that share the spans.
            "flashinfer_plan": (FlashInferRaggedPrefillPlan(cu_seqlens, bounds)
                                if self.attention_backend == "flashinfer" else None),
        }


class QwenVLForConditionalGeneration(NestedLanguageModelMixin, nn.Module):
    """A vision tower and a text model. ``config.skip_visual`` leaves out the
    tower, whose rows a separate encoder process then supplies, and
    ``config.skip_language`` the text model, for that process."""

    def __init__(self, config, visual_type, language_model_type):
        super().__init__()
        self.config = config
        self.visual = None
        # Only the first stage embeds the prompt.
        if is_first_pp_rank() and not getattr(config, "skip_visual", False):
            self.visual = visual_type(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                # The tower's own setting only: a quantized checkpoint names its
                # scheme at the top level while its tower stays bf16.
                quant_config=getattr(config.vision_config, "quantization_config", None),
                attention_backend=getattr(config, "vision_attention_backend", "flashinfer"),
            )
        text_config = getattr(config, "text_config", config)
        if not hasattr(text_config, "tie_word_embeddings") and hasattr(config, "tie_word_embeddings"):
            text_config.tie_word_embeddings = config.tie_word_embeddings
        skip = getattr(config, "skip_language", False)
        self._set_language_model(None if skip else language_model_type(text_config))

    def get_mm_placeholder_token_ids(self):
        return [self.config.image_token_id, self.config.video_token_id]

    def embed_multimodal(self, pixel_values=None, image_grid_thw=None,
                         pixel_values_videos=None, video_grid_thw=None,
                         **unused) -> tuple[torch.Tensor, ...]:
        """The rows of each image, then of each video."""
        embeddings = ()
        for pixels, grid_thw in ((pixel_values, image_grid_thw), (pixel_values_videos, video_grid_thw)):
            if pixels is not None:
                grid = grid_thw.tolist()
                rows = [t * h * w // self.visual.spatial_merge_size**2 for t, h, w in grid]
                embeddings += self.visual(pixels, grid).split(rows)
        return embeddings

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings=None,
        is_multimodal: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text(input_ids, is_multimodal)
        if not multimodal_embeddings:
            return inputs_embeds
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(self, input_data, hidden_states=None, residual=None):
        return self.language_model(input_data, hidden_states, residual)

    def load_weights(self, weights, mp_load_progress=None):
        if self.language_model is not None:
            self.language_model.load_weights(weights, mp_load_progress)
        if self.visual is not None:
            ctx = LoadContext(
                weights=weights,
                num_heads=self.visual.num_heads // get_tp_size(),
                head_dim=self.visual.hidden_size // self.visual.num_heads,
                extra={"prefix": "visual."},
            )
            run_vision_loader(self.visual, weights, self._vision_rules(), ctx)

from functools import lru_cache, partial

import numpy as np
import torch
import torch.nn as nn

from gllm.layers.activation import SiluAndMul
from gllm.layers.layernorm import RMSNorm
from gllm.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from gllm.utils import cast_overflow_tensors

from .qwen2 import Qwen2ForCausalLM
from .qwen_vl import (
    QwenVLForConditionalGeneration,
    VisionBlock,
    VisionTransformerBase,
    merge_order_positions,
)
from .weight_loader import (
    WeightRule,
    contains,
    hv_gate_up,
    hv_merger_mlp,
    hv_proj_dim1,
    hv_qkv_fused_split,
)


class Qwen2_5_VisionMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, quant_config):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            dim, [hidden_dim] * 2, bias=True, quant_config=quant_config)
        self.down_proj = RowParallelLinear(hidden_dim, dim, quant_config=quant_config)
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor):
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))


class Qwen2_5_VisionPatchMerger(nn.Module):
    def __init__(self, d_model: int, context_dim: int, norm_layer, spatial_merge_size: int):
        super().__init__()
        self.hidden_size = context_dim * spatial_merge_size**2
        self.ln_q = norm_layer(context_dim)
        self.mlp = nn.Sequential(
            ColumnParallelLinear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            RowParallelLinear(self.hidden_size, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.ln_q(x).view(-1, self.hidden_size))


@lru_cache(maxsize=1024)
def window_order(h: int, w: int, window: int) -> tuple[np.ndarray, np.ndarray]:
    """The cells of an ``h x w`` grid sorted by the ``window x window`` square
    they fall in, and how many each square holds."""
    rows, cols = np.indices((h, w)).reshape(2, -1)
    square = rows // window * -(-w // window) + cols // window
    return np.argsort(square, kind="stable"), np.bincount(square)


class Qwen2_5_VisionTransformer(VisionTransformerBase):
    """Most blocks attend within windows of a frame, ``fullatt_block_indexes``
    within the whole frame. The patches are therefore kept in window order, in
    units of the ``spatial_merge_size`` squares that the merger joins."""

    def __init__(self, vision_config, norm_eps: float, quant_config, attention_backend: str):
        super().__init__(vision_config, attention_backend, patch_bias=False)
        assert vision_config.hidden_act == "silu"
        self.window = vision_config.window_size // self.spatial_merge_size // vision_config.patch_size
        self.fullatt_block_indexes = vision_config.fullatt_block_indexes
        norm_layer = partial(RMSNorm, eps=norm_eps)
        self.blocks = nn.ModuleList(
            VisionBlock(
                self.hidden_size, self.num_heads,
                Qwen2_5_VisionMLP(self.hidden_size, vision_config.intermediate_size, quant_config),
                norm_layer, quant_config, attention_backend,
            )
            for _ in range(vision_config.depth)
        )
        self.merger = Qwen2_5_VisionPatchMerger(
            vision_config.out_hidden_size, self.hidden_size, norm_layer, self.spatial_merge_size)

    def forward(self, x: torch.Tensor, grid_thw: list[list[int]]) -> torch.Tensor:
        merge, unit = self.spatial_merge_size, self.spatial_merge_size**2
        order, positions, windows, frames = [], [], [], []
        start = 0
        for t, h, w in grid_thw:
            cells, sizes = window_order(h // merge, w // merge, self.window)
            frame = merge_order_positions(h, w, merge).reshape(-1, unit, 2)[cells].reshape(-1, 2)
            for _ in range(t):
                order.append(cells + start)
                start += len(cells)
            positions += [frame] * t
            windows += [sizes * unit] * t
            frames += [h * w] * t
        order = np.concatenate(order)
        rotary_cos_sin = self.rotary_cos_sin(np.concatenate(positions))
        window_spans = self.attention_spans(np.concatenate(windows))
        frame_spans = self.attention_spans(np.array(frames))
        to_device = lambda index: torch.from_numpy(index).to(self.device, non_blocking=True)

        hidden_states = self.patch_embed(x.to(device=self.device, dtype=self.dtype))
        hidden_states = hidden_states.view(len(order), unit, -1)[to_device(order)].flatten(0, 1)
        for i, block in enumerate(self.blocks):
            spans = frame_spans if i in self.fullatt_block_indexes else window_spans
            hidden_states = block(hidden_states, rotary_cos_sin, spans)

        # For Qwen2.5-VL-3B, float16 will overflow at last block
        # for long visual tokens sequences.
        if hidden_states.dtype == torch.float16:
            hidden_states = cast_overflow_tensors(hidden_states)
        return self.merger(hidden_states)[to_device(np.argsort(order))]


class Qwen2_5_VLForConditionalGeneration(QwenVLForConditionalGeneration):
    def __init__(self, config, settings):
        super().__init__(config, settings, Qwen2_5_VisionTransformer, Qwen2ForCausalLM)

    def _vision_rules(self):
        return [
            WeightRule(contains("gate_up_proj"), hv_gate_up, "v_gate_up"),
            WeightRule(contains("attn.qkv"), hv_qkv_fused_split, "v_qkv"),
            WeightRule(
                contains("attn.proj.weight", "down_proj.weight"),
                hv_proj_dim1,
                "v_proj_dim1",
            ),
            WeightRule(contains("merger.mlp"), hv_merger_mlp, "v_merger"),
        ]

from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gllm.distributed.parallel_state import is_first_pp_rank, is_last_pp_rank
from gllm.layers.linear import ColumnParallelLinear, RowParallelLinear
from gllm.runtime.input_data import InputData

from .qwen3 import Qwen3ForCausalLM
from .qwen_vl import (
    QwenVLForConditionalGeneration,
    VisionBlock,
    VisionTransformerBase,
    merge_order_positions,
)
from .utils import _merge_multimodal_embeddings
from .weight_loader import (
    WeightRule,
    contains,
    hv_proj_dim0,
    hv_proj_dim1,
    hv_qkv_fused_split,
)


class Qwen3_VisionMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, act_fn, quant_config):
        super().__init__()
        self.linear_fc1 = ColumnParallelLinear(dim, hidden_dim, quant_config=quant_config)
        self.linear_fc2 = RowParallelLinear(hidden_dim, dim, quant_config=quant_config)
        self.act_fn = act_fn

    def forward(self, x: torch.Tensor):
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


class Qwen3_VisionPatchMerger(nn.Module):
    def __init__(self, d_model: int, context_dim: int, norm_layer, spatial_merge_size: int,
                 quant_config, use_postshuffle_norm: bool = False):
        super().__init__()
        self.hidden_size = context_dim * spatial_merge_size**2
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = norm_layer(self.hidden_size if use_postshuffle_norm else context_dim)
        self.linear_fc1 = ColumnParallelLinear(self.hidden_size, self.hidden_size, quant_config=quant_config)
        self.act_fn = nn.GELU()
        self.linear_fc2 = RowParallelLinear(self.hidden_size, d_model, quant_config=quant_config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_postshuffle_norm:
            x = self.norm(x.view(-1, self.hidden_size))
        else:
            x = self.norm(x).view(-1, self.hidden_size)
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


class Qwen3_VisionTransformer(VisionTransformerBase):
    """Every block attends within a frame. The output of ``deepstack_visual_indexes``
    blocks is merged too, and follows the last block's in each row."""

    ACTIVATIONS = {"silu": F.silu, "gelu_pytorch_tanh": partial(F.gelu, approximate="tanh")}

    def __init__(self, vision_config, norm_eps: float, quant_config, attention_backend: str):
        super().__init__(vision_config, attention_backend, patch_bias=True)
        self.deepstack_visual_indexes = getattr(vision_config, "deepstack_visual_indexes", [])
        self.num_grid_per_side = int(vision_config.num_position_embeddings**0.5)
        self.pos_embed = nn.Embedding(
            vision_config.num_position_embeddings, self.hidden_size, device="cuda")
        norm_layer = partial(nn.LayerNorm, eps=norm_eps, device="cuda")
        merger = partial(
            Qwen3_VisionPatchMerger, vision_config.out_hidden_size, self.hidden_size,
            norm_layer, self.spatial_merge_size, quant_config,
        )
        self.merger = merger()
        self.deepstack_merger_list = nn.ModuleList(
            merger(use_postshuffle_norm=True) for _ in self.deepstack_visual_indexes)
        act_fn = self.ACTIVATIONS[vision_config.hidden_act]
        self.blocks = nn.ModuleList(
            VisionBlock(
                self.hidden_size, self.num_heads,
                Qwen3_VisionMLP(self.hidden_size, vision_config.intermediate_size, act_fn, quant_config),
                norm_layer, quant_config, attention_backend,
            )
            for _ in range(vision_config.depth)
        )

    def fast_pos_embed_interpolate(self, grid_thw: list[list[int]]) -> torch.Tensor:
        num_grid_per_side = self.num_grid_per_side
        m_size = self.spatial_merge_size
        hidden_dim = self.pos_embed.embedding_dim

        outputs = []
        for t, h, w in grid_thw:
            h_idxs = torch.linspace(
                0, num_grid_per_side - 1, h, dtype=torch.float32, device=self.device
            )
            w_idxs = torch.linspace(
                0, num_grid_per_side - 1, w, dtype=torch.float32, device=self.device
            )

            h_floor = h_idxs.to(torch.long)
            w_floor = w_idxs.to(torch.long)
            h_ceil = torch.clamp(h_floor + 1, max=num_grid_per_side - 1)
            w_ceil = torch.clamp(w_floor + 1, max=num_grid_per_side - 1)

            dh = h_idxs - h_floor
            dw = w_idxs - w_floor

            dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
            h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
            h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")

            # reuse w11 to avoid a duplicate dh_grid * dw_grid computation
            w11 = dh_grid * dw_grid
            w10 = dh_grid - w11
            w01 = dw_grid - w11
            w00 = 1 - dh_grid - w01

            h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
            w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
            h_grid_idx = h_grid * num_grid_per_side

            indices = (h_grid_idx + w_grid).reshape(4, -1)
            weights = torch.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1)
            weights = weights.to(dtype=self.dtype)

            embeds = self.pos_embed(indices)
            embeds *= weights
            combined = embeds.sum(dim=0)

            combined = combined.reshape(
                h // m_size, m_size, w // m_size, m_size, hidden_dim
            )
            combined = combined.permute(0, 2, 1, 3, 4).reshape(1, -1, hidden_dim)
            repeated = combined.expand(t, -1, -1).reshape(-1, hidden_dim)
            outputs.append(repeated)

        return torch.cat(outputs, dim=0)

    def forward(self, x: torch.Tensor, grid_thw: list[list[int]]) -> torch.Tensor:
        positions = np.concatenate([
            np.tile(merge_order_positions(h, w, self.spatial_merge_size), (t, 1)) for t, h, w in grid_thw])
        rotary_cos_sin = self.rotary_cos_sin(positions)
        spans = self.attention_spans(np.repeat([h * w for _, h, w in grid_thw], [t for t, _, _ in grid_thw]))

        hidden_states = self.patch_embed(x.to(device=self.device, dtype=self.dtype, non_blocking=True))
        hidden_states = hidden_states + self.fast_pos_embed_interpolate(grid_thw)
        deepstack = []
        for i, block in enumerate(self.blocks):
            hidden_states = block(hidden_states, rotary_cos_sin, spans)
            if i in self.deepstack_visual_indexes:
                deepstack.append(self.deepstack_merger_list[len(deepstack)](hidden_states))
        return torch.cat([self.merger(hidden_states), *deepstack], dim=1)


class Qwen3VLForConditionalGeneration(QwenVLForConditionalGeneration):
    # Prompts put a timestamp before each temporal frame group of a video, so
    # each group takes its own rotary positions (see the front end's ``mrope.rs``).
    mrope_per_frame_video = True

    def __init__(self, config, language_model_type=Qwen3ForCausalLM):
        super().__init__(config, Qwen3_VisionTransformer, language_model_type)
        self.use_deepstack = hasattr(config.vision_config, "deepstack_visual_indexes")
        self.deepstack_num_level = len(getattr(config.vision_config, "deepstack_visual_indexes", ()))
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level
        if self.language_model is None:
            return
        if not is_first_pp_rank():
            assert self.language_model.start_layer >= self.deepstack_num_level, (
                "the deepstack layers must all be on the first stage")
        # One fixed buffer per level, read in place by the forward (and
        # the graphs that capture it); rows without media stay zero.
        self.deepstack_input_embeds = [
            torch.zeros(config.max_num_batched_tokens, config.text_config.hidden_size, device="cuda")
            for _ in range(self.deepstack_num_level)
        ]

    def _get_deepstack_input_embeds(
        self,
        num_tokens: int,
    ):
        if not getattr(self, "deepstack_input_embeds", None):
            return None  # If vision tower is skipped

        return  {
            f"deepstack_input_embeds_{idx}": self.deepstack_input_embeds[idx][
                :num_tokens
            ]
            for idx in range(self.deepstack_num_level)
        }

    def _set_deepstack_input_embeds(
        self,
        deepstack_input_embeds: torch.Tensor,
        offset: int = 0,
    ) -> None:
        """Write a chunk of deepstack residuals into the per-batch buffer.

        ``deepstack_input_embeds`` is ``[L, N, hidden]`` and is copied into
        rows ``[offset : offset + N]`` of the buffer (one row per token
        in the *final batch layout*, i.e. ``hidden_states.size(0)``).

        With prefix caching + chunked prefill, a single forward batch can
        contain ``[decode_rows ‖ seq1_chunk ‖ seq2_chunk ‖ ...]`` where
        each prefill seq only contributes the un-cached tail of its
        prompt. The deepstack buffer must mirror that layout exactly,
        otherwise rows produced by the embed-time vision merger get added
        to the wrong tokens at every ``deepstack_visual_indexes`` layer
        and the LM output degrades (silently — embed_tokens still
        works, but the residual stream picks up bogus per-token visual
        deltas). The caller (model runner) is responsible for zeroing
        positions that no chunk will write to (decode rows, text-only
        prefill chunks); see ``_clear_deepstack_input_embeds``.
        """
        if not getattr(self, "deepstack_input_embeds", None):
            return

        num_tokens = deepstack_input_embeds.size(1)
        end = offset + num_tokens
        # The buffer keeps its address: captured graphs read it in place.
        if end > self.deepstack_input_embeds[0].size(0):
            raise RuntimeError(
                f"deepstack rows {offset}:{end} exceed the "
                f"{self.deepstack_input_embeds[0].size(0)}-row buffer")
        for idx in range(self.deepstack_num_level):
            self.deepstack_input_embeds[idx][offset:end].copy_(
                deepstack_input_embeds[idx]
            )

    def _clear_deepstack_input_embeds(self, num_tokens: int) -> None:
        if not getattr(self, "deepstack_input_embeds", None):
            return

        if num_tokens > 0:
            for idx in range(self.deepstack_num_level):
                self.deepstack_input_embeds[idx][:num_tokens].zero_()

    def _compute_deepstack_embeds(
        self,
        inputs_embeds: torch.Tensor,
        multimodal_embeddings: tuple[torch.Tensor, ...],
        is_multimodal: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        visual_lens = [len(x) for x in multimodal_embeddings]
        multimodal_embeddings_cat = torch.cat(multimodal_embeddings, dim=0)

        (
            multimodal_embeddings_main,
            multimodal_embeddings_multiscale,
        ) = torch.split(
            multimodal_embeddings_cat,
            [self.visual_dim, self.multiscale_dim],
            dim=-1,
        )

        multimodal_embeddings = torch.split(
            multimodal_embeddings_main, visual_lens, dim=0
        )
        multimodal_embeddings_multiscale = torch.split(
            multimodal_embeddings_multiscale, visual_lens, dim=0
        )

        deepstack_input_embeds = inputs_embeds.new_zeros(
            inputs_embeds.size(0), self.deepstack_num_level * inputs_embeds.size(1)
        )

        deepstack_input_embeds = _merge_multimodal_embeddings(
            inputs_embeds=deepstack_input_embeds,
            multimodal_embeddings=multimodal_embeddings_multiscale,
            is_multimodal=is_multimodal,
        )
        deepstack_input_embeds = deepstack_input_embeds.view(
            inputs_embeds.shape[0], self.deepstack_num_level, self.visual_dim
        )
        deepstack_input_embeds = deepstack_input_embeds.permute(1, 0, 2)

        return deepstack_input_embeds, multimodal_embeddings

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: tuple[torch.Tensor, ...] | None = None,
        is_multimodal: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return ``(inputs_embeds, deepstack_input_embeds_or_None)``.

        ``deepstack_input_embeds`` is the per-token residual for the supplied
        chunk, with shape ``[deepstack_num_level, N, hidden]``. The caller
        supplies only this chunk's token IDs, mask and visual feature rows,
        including when a prefix-cache hit starts partway through an image.

        Return the residual instead of eagerly writing the shared model
        buffer: the caller places it at the offset matching this sequence's
        rows in the combined decode + prefill batch via
        :meth:`_set_deepstack_input_embeds`. Chunks without visual rows and
        non-deepstack models return ``None`` here.
        """
        inputs_embeds = self._embed_text(input_ids, is_multimodal)
        if not multimodal_embeddings:
            return inputs_embeds, None

        if self.use_deepstack:
            (
                deepstack_input_embeds,
                multimodal_embeddings,
            ) = self._compute_deepstack_embeds(
                inputs_embeds=inputs_embeds,
                multimodal_embeddings=multimodal_embeddings,
                is_multimodal=is_multimodal,
            )
        else:
            deepstack_input_embeds = None

        inputs_embeds = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

        return inputs_embeds, deepstack_input_embeds

    def forward(
        self,
        input_data: InputData,
        hidden_states=None,
        residual=None,
    ):
        if hidden_states is not None and is_first_pp_rank():
            deepstack_input_embeds = self._get_deepstack_input_embeds(
                hidden_states.size(0)
            )
        else:
            deepstack_input_embeds = None

        result = self.language_model.model(
            input_data,
            hidden_states,
            residual,
            deepstack_input_embeds=deepstack_input_embeds,
        )
        residual = None
        if isinstance(result, tuple):
            hidden_states, residual = result
        else:
            hidden_states = result

        if hidden_states is not None and is_first_pp_rank():
            self._clear_deepstack_input_embeds(hidden_states.size(0))

        if is_last_pp_rank():
            return hidden_states
        else:
            assert residual is not None
            return hidden_states, residual

    def _vision_rules(self):
        return [
            WeightRule(contains("attn.qkv"), hv_qkv_fused_split, "v_qkv"),
            WeightRule(
                contains("attn.proj.weight", "linear_fc2.weight"),
                hv_proj_dim1,
                "v_proj_dim1",
            ),
            WeightRule(contains("linear_fc1"), hv_proj_dim0, "v_fc1"),
        ]

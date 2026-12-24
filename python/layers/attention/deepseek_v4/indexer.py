"""DeepSeek-V4 C4 indexer reference operations."""

from __future__ import annotations

import torch

from gllm.distributed.parallel_state import get_tp_size
from gllm.layers.attention.deepseek_v4.ops import apply_rope_inplace
from gllm.layers.attention.deepseek_v4.compressor import DeepseekV4Compressor
from gllm.layers.linear import ColumnParallelLinear
from gllm.layers.ops.deepseek_v4 import hadamard_mxfp4_fake_quantize_fused


def _check_hadamard_input(x: torch.Tensor) -> None:
    width = x.shape[-1]
    if width <= 0 or width & (width - 1):
        raise ValueError(f"Hadamard width must be a power of two, got {width}")
    if x.dtype is not torch.bfloat16:
        raise TypeError(
            "DeepSeek-V4 Hadamard input must be bfloat16, "
            f"got {x.dtype}"
        )


def rotate_and_quantize(x: torch.Tensor) -> torch.Tensor:
    """Normalized Hadamard transform, then MXFP4 (E2M1, E8M0 scale per 32)."""
    _check_hadamard_input(x)
    return hadamard_mxfp4_fake_quantize_fused(x)


def indexer_scores(
    query: torch.Tensor,
    compressed_kv: torch.Tensor,
    head_weights: torch.Tensor,
) -> torch.Tensor:
    """Compute the official ReLU-weighted multi-head index scores."""
    if query.ndim != 4 or compressed_kv.ndim != 3 or head_weights.ndim != 3:
        raise ValueError("query, compressed_kv and head_weights must be 4D/3D/3D")
    b, s, h, d = query.shape
    if compressed_kv.shape[0] != b or compressed_kv.shape[2] != d:
        raise ValueError("compressed_kv does not match query")
    if tuple(head_weights.shape) != (b, s, h):
        raise ValueError("head_weights does not match query")
    if not (
        query.dtype == compressed_kv.dtype == head_weights.dtype
        == torch.bfloat16
    ):
        raise TypeError("DeepSeek-V4 indexer score inputs must all be bfloat16")
    # Keep every intermediate in BF16. This is intentional: the official
    # reference does not upcast this einsum or the head reduction, and an FP32
    # helper can change top-k choices for nearby scores.
    logits = torch.einsum("bshd,btd->bsht", query, compressed_kv)
    return (logits.relu_() * head_weights.unsqueeze(-1)).sum(dim=2)


def prepare_indexer_query_and_weights(
    query: torch.Tensor,
    head_weights: torch.Tensor,
    *,
    num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Hadamard+FP4 QAT and the indexer's score-weight scaling."""
    # Keep this helper valid for either full or partitioned head tensors while
    # always applying the official global-head normalization.
    if head_weights.shape != query.shape[:-1]:
        raise ValueError("query/head_weights local shapes do not match")
    if num_heads <= 0 or num_heads % query.shape[-2]:
        raise ValueError("global num_heads must be a multiple of local heads")
    query = rotate_and_quantize(query)
    scale = query.shape[-1] ** -0.5 * num_heads**-0.5
    return query, head_weights * scale


class DeepseekV4Indexer(torch.nn.Module):
    """C4 lightning indexer with externally managed compressed cache/state."""

    def __init__(self, config) -> None:
        super().__init__()
        self.num_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.topk = config.index_topk
        self.compress_ratio = 4
        tp_size = get_tp_size()
        if self.num_heads % tp_size:
            raise ValueError("V4 index heads must divide tensor parallelism")
        self.local_num_heads = self.num_heads // tp_size
        self.wq_b = ColumnParallelLinear(
            config.q_lora_rank,
            self.num_heads * self.head_dim,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=config.quantization_config,
        )
        self.weights_proj = ColumnParallelLinear(
            config.hidden_size,
            self.num_heads,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=None,
        )
        self.compressor = DeepseekV4Compressor(
            config.hidden_size,
            self.head_dim,
            self.rope_dim,
            self.compress_ratio,
            norm_eps=config.rms_norm_eps,
            rotate=True,
        )


    def prepare_query(
        self,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        frequencies: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query = self.wq_b(q_lora).view(
            *q_lora.shape[:2], self.local_num_heads, self.head_dim
        )
        apply_rope_inplace(query[..., -self.rope_dim :], frequencies)
        head_weights = self.weights_proj(hidden_states)
        return prepare_indexer_query_and_weights(
            query,
            head_weights,
            num_heads=self.num_heads,
        )


__all__ = [
    "DeepseekV4Indexer",
    "indexer_scores",
    "prepare_indexer_query_and_weights",
    "rotate_and_quantize",
]

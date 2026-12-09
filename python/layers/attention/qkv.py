"""Explicit-QKV attention cache writes and backend dispatch."""

from typing import TYPE_CHECKING, Optional

import torch

from gllm.runtime.input_data import InputData
from gllm.runtime.piecewise_cuda_graph import PiecewiseRuntime

if TYPE_CHECKING:
    from gllm.layers.attention.qkv_backends import QKVAttentionBackend


class QKVAttention:
    """Per-layer QKV cache state shared with a worker-level backend."""

    def __init__(
        self,
        layer_id: int,
        scale: float,
        num_heads: int,
        num_key_value_heads: int,
        head_dim: int,
    ):
        self.scale = scale
        self.layer_id = layer_id
        self.num_heads = num_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.backend: Optional["QKVAttentionBackend"] = None

    def set_backend(self, backend: "QKVAttentionBackend") -> None:
        self.backend = backend

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        input_data: InputData,
        out: Optional[torch.Tensor] = None,
    ):
        """Store ``k``/``v`` and attend; ``out`` (tokens x q width) is a hint
        the backend may write into (see ``QKVAttentionBackend.forward``)."""
        self.store(k, v, input_data, input_data.get_slot_mapping())
        return self.attend(q, input_data, out=out)

    def store(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        input_data: InputData,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Write ``k``/``v`` rows to their cache slots; rows whose slot is
        negative are skipped, so a padded graph bucket may store all rows."""
        # The KV segment is built only after the memory-profile forward.
        if getattr(input_data.memory_manager, "segment", None) is None:
            return
        input_data.memory_manager.batch_store(
            self.layer_id,
            k.view(-1, self.num_key_value_heads, self.head_dim),
            v.view(-1, self.num_key_value_heads, self.head_dim),
            slot_mapping,
        )

    def attend(
        self,
        q: torch.Tensor,
        input_data: InputData,
        out: Optional[torch.Tensor] = None,
    ):
        """Attention over the cache for this step's (already stored) rows."""
        if getattr(input_data.memory_manager, "segment", None) is None:
            return q
        q = q.view(-1, self.num_heads, self.head_dim)
        k_cache = input_data.memory_manager.segment.k_cache[self.layer_id]
        v_cache = input_data.memory_manager.segment.v_cache[self.layer_id]

        if self.backend is None:
            raise RuntimeError(
                "QKV attention backend was not injected into QKVAttention"
            )
        extra = {} if out is None else {"out": out.view(q.shape)}
        layout = getattr(PiecewiseRuntime.current(), "mixed_graph", None)
        if layout is not None and layout.attention:
            # Captured in a mixed bucket: the step layout replaces the plan.
            output = self.backend.forward_graph(
                q, k_cache, v_cache, layout.view(q.shape[0]).attention, self.scale, **extra
            )
            return output.view(-1, output.shape[-2] * output.shape[-1])
        plan = input_data.forward_metadata_plan
        if plan is None or plan.attention_metadata is None:
            raise RuntimeError(
                "QKV attention metadata plan was not prepared before forward"
            )
        # ``out`` only when given: backends without the hint stay valid.
        output = self.backend.forward(
            q,
            k_cache,
            v_cache,
            plan.attention_metadata,
            self.scale,
            **extra,
        )
        return output.view(-1, output.shape[-2] * output.shape[-1])

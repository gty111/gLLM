"""What each kind of model asks the cache arena to hold per slot."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch


@dataclass
class DeepseekV4KVCacheConfig:
    """PP-local V4 paged-cache banks sharing the ordinary request page table."""

    compress_ratios: List[int]
    head_dim: int
    index_head_dim: int = 128
    qk_rope_head_dim: int = 64
    dtype: torch.dtype = torch.bfloat16
    _c4_layers: Dict[int, int] = field(init=False, repr=False)
    _c128_layers: Dict[int, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.compress_ratios = [int(ratio) for ratio in self.compress_ratios]
        if self.head_dim <= 0 or self.index_head_dim <= 0:
            raise ValueError((self.head_dim, self.index_head_dim))
        invalid = [ratio for ratio in self.compress_ratios if ratio not in (0, 4, 128)]
        if invalid:
            raise ValueError(f"unsupported V4 compression ratios: {invalid}")
        self._c4_layers = {
            layer_id: index
            for index, layer_id in enumerate(
                i for i, ratio in enumerate(self.compress_ratios) if ratio == 4
            )
        }
        self._c128_layers = {
            layer_id: index
            for index, layer_id in enumerate(
                i for i, ratio in enumerate(self.compress_ratios) if ratio == 128
            )
        }

    @classmethod
    def from_model_config(
        cls,
        config,
        *,
        start_layer: int = 0,
        end_layer: Optional[int] = None,
    ) -> "DeepseekV4KVCacheConfig":
        ratios = getattr(config, "compress_ratios", None)
        if ratios is None:
            rates = getattr(config, "compress_rates", {})
            ratios = [rates.get(layer_type, 0) for layer_type in config.layer_types]
        if end_layer is None:
            end_layer = len(ratios)
        return cls(
            compress_ratios=list(ratios[start_layer:end_layer]),
            head_dim=config.head_dim,
            index_head_dim=config.index_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
        )

    @property
    def num_layers(self) -> int:
        return len(self.compress_ratios)

    @property
    def num_c4_layers(self) -> int:
        return len(self._c4_layers)

    @property
    def num_c128_layers(self) -> int:
        return len(self._c128_layers)

    @staticmethod
    def compressed_rows_per_page(page_size: int, ratio: int) -> int:
        return max(1, (int(page_size) + int(ratio) - 1) // int(ratio))


@dataclass
class SSMCacheConfig:
    """Layout description for the recurrent-state cache used by linear-attention
    (Mamba / Gated DeltaNet) layers.

    ``num_layers`` is the count of *linear-attention* layers on this PP rank,
    *not* the total decoder depth. The full-attention layers continue to use
    the regular paged KV cache (``Segment.k_cache`` / ``v_cache``) and do not
    consume slots here.

    Shapes (per layer, after TP sharding on the head dim):

    * ``conv_state``  : ``(num_slots, conv_dim, conv_kernel - 1)``
    * ``temporal_state``: ``(num_slots, num_v_heads, head_v_dim, head_k_dim)``

    A running request that speculates also holds a window slot (see
    :mod:`gllm.layers.ops.fla.gdn_window`): the updates its temporal state
    lags by, and the other histories after each token of its last window.

    Slot 0 in the working-state arena view is reserved as the CUDA-graph dummy
    (mirrors how :class:`MemoryManager` reserves a dummy KV page) so a padded
    decode row can write into it without polluting any real request's state.
    """

    num_layers: int
    conv_dim: int
    conv_kernel: int
    num_k_heads: int
    num_v_heads: int
    head_v_dim: int
    head_k_dim: int
    # Recurrent (temporal) SSM state dtype. Mamba/GDN papers accumulate the
    # delta-rule recurrence in fp32 even when the rest of the model is
    # bf16/fp16, controlled by ``mamba_ssm_dtype`` in the HF config.
    dtype: torch.dtype = torch.float32
    # Conv-state dtype tracks the model's activation dtype because the vendored
    # ``causal_conv1d_*`` kernels do a typed ``tl.load(...)`` from the conv
    # state buffer and need it to match the input ``mixed_qkv`` dtype to keep
    # the Triton ``tl.if`` branches type-consistent.
    conv_state_dtype: torch.dtype = torch.bfloat16

    # ``layer_id`` here is the PP-local *decoder* layer id (0..num_local_layers-1).
    # ``ssm_layer_ids`` is the subset that should hit the SSM cache. Both are
    # populated by the model file at construction time.
    ssm_layer_ids: List[int] = field(default_factory=list)
    # Additional histories share the request slot and prefix snapshot lifecycle.
    # Shapes exclude the slot axis; dtype follows the convolution state.
    auxiliary_shapes: Dict[str, tuple] = field(default_factory=dict)
    auxiliary_dtypes: Dict[str, torch.dtype] = field(default_factory=dict)

    def conv_state_shape_per_slot(self):
        return (self.conv_dim, self.conv_kernel - 1)

    def temporal_state_shape_per_slot(self):
        return (self.num_v_heads, self.head_v_dim, self.head_k_dim)

    def window_tensors(self, window: int):
        """The tensors of a slot for windows of ``window`` tokens, as
        ``{name: (dtype, shape)}``; the auxiliary ones are named as their
        states."""
        from gllm.layers.ops.fla.gdn_window import ring_size

        layers, ring = self.num_layers, ring_size(window)
        return {
            "delta": (torch.float32, (layers, self.num_v_heads, ring, self.head_v_dim)),
            "key": (self.conv_state_dtype, (layers, self.num_k_heads, ring, self.head_k_dim)),
            "decay": (torch.float32, (layers, self.num_v_heads, ring)),
            "cursor": (torch.int32, (2,)),
            "conv_state": (self.conv_state_dtype,
                           (layers, window, *self.conv_state_shape_per_slot())),
            **{name: (self.auxiliary_dtypes.get(name, self.conv_state_dtype), (window, *shape))
               for name, shape in self.auxiliary_shapes.items()},
        }


@dataclass
class DeepseekV4StateCacheConfig:
    """Packed per-request state layout for V4 learned KV compressors.

    V4 has two incompatible recurrent-state shapes: C4 layers keep an
    overlapping main-compressor window and a second indexer-compressor window,
    while C128 layers keep one much wider main-compressor window.  Packing all
    of them into one flat row gives every request one stable arena slot without
    padding every layer to the largest shape.

    ``compress_ratios`` is PP-local and uses 0 for ordinary sliding-window
    layers.  The offsets below are therefore also PP-local decoder-layer ids.
    """

    compress_ratios: List[int]
    head_dim: int
    index_head_dim: int = 128
    dtype: torch.dtype = torch.float32
    # Sliding-window ring. A window row is readable for exactly ``window_size``
    # positions, so this is one ring per request rather than one row per token:
    # the per-token form allocated 32x what could ever be read back at 4K
    # context and 256x at 32K, and it was 76% of every KV page.
    window_size: int = 128
    qk_rope_head_dim: int = 64
    # The ring holds values the model already rounded through E4M3 (see
    # ``deepseek_v4.kv_fp8``), so it is stored packed by default. False keeps
    # plain BF16 rows -- same numbers, 1.75x the bytes.
    window_fp8: bool = True
    _main_layouts: Dict[int, Tuple[int, int, Tuple[int, int]]] = field(
        init=False, repr=False
    )
    _index_layouts: Dict[int, Tuple[int, int, Tuple[int, int]]] = field(
        init=False, repr=False
    )
    state_numel: int = field(init=False)

    @classmethod
    def from_model_config(
        cls,
        config,
        *,
        start_layer: int = 0,
        end_layer: Optional[int] = None,
    ) -> "DeepseekV4StateCacheConfig":
        """Build a PP-local layout from raw or Transformers-normalized config."""
        ratios = getattr(config, "compress_ratios", None)
        if ratios is None:
            rates = getattr(config, "compress_rates", {})
            ratios = [rates.get(layer_type, 0) for layer_type in config.layer_types]
        if end_layer is None:
            end_layer = len(ratios)
        return cls(
            compress_ratios=list(ratios[start_layer:end_layer]),
            head_dim=config.head_dim,
            index_head_dim=config.index_head_dim,
            window_size=int(
                getattr(config, "window_size", None)
                or getattr(config, "sliding_window", 128)
            ),
            qk_rope_head_dim=config.qk_rope_head_dim,
        )

    def __post_init__(self) -> None:
        from gllm.layers.attention.deepseek_v4.kv_fp8 import supports_packed_layout

        if self.dtype != torch.float32:
            raise ValueError("DeepSeek-V4 compressor state must be float32")
        if self.window_size <= 0:
            raise ValueError(f"window_size must be positive, got {self.window_size}")
        # Packing needs whole 64-wide NoPE groups. Every real V4 checkpoint
        # (512 latent / 64 RoPE -> 448 NoPE) qualifies; the synthetic
        # geometries in unit tests do not, and keep BF16 rows.
        self.window_fp8 = self.window_fp8 and supports_packed_layout(
            self.head_dim, self.qk_rope_head_dim
        )
        if self.head_dim <= 0 or self.index_head_dim <= 0:
            raise ValueError((self.head_dim, self.index_head_dim))

        self.compress_ratios = [int(ratio) for ratio in self.compress_ratios]
        self._main_layouts = {}
        self._index_layouts = {}
        offset = 0
        for layer_id, ratio in enumerate(self.compress_ratios):
            if ratio not in (0, 4, 128):
                raise ValueError(
                    f"unsupported V4 compression ratio {ratio} at layer {layer_id}"
                )
            if ratio == 0:
                continue
            coefficient = 2 if ratio == 4 else 1
            shape = (coefficient * ratio, coefficient * self.head_dim)
            end = offset + shape[0] * shape[1]
            self._main_layouts[layer_id] = (offset, end, shape)
            offset = end
            if ratio == 4:
                index_shape = (
                    coefficient * ratio,
                    coefficient * self.index_head_dim,
                )
                end = offset + index_shape[0] * index_shape[1]
                self._index_layouts[layer_id] = (offset, end, index_shape)
                offset = end
        if offset == 0:
            raise ValueError("V4 state cache needs at least one compressed layer")
        self.state_numel = offset

    @property
    def num_layers(self) -> int:
        return len(self.compress_ratios)

    @property
    def window_row_width(self) -> int:
        """Elements per ring row: packed bytes, or BF16 latent dims."""
        if not self.window_fp8:
            return self.head_dim
        from gllm.layers.attention.deepseek_v4.kv_fp8 import raw_row_bytes

        return raw_row_bytes(self.head_dim, self.qk_rope_head_dim)

    @property
    def window_row_dtype(self) -> torch.dtype:
        return torch.uint8 if self.window_fp8 else torch.bfloat16

    def state_layout(
        self, layer_id: int, *, indexer: bool = False
    ) -> Tuple[int, int, Tuple[int, int]]:
        layouts = self._index_layouts if indexer else self._main_layouts
        try:
            return layouts[int(layer_id)]
        except KeyError as exc:
            kind = "indexer" if indexer else "main"
            raise ValueError(
                f"V4 layer {layer_id} has no {kind} compressor state"
            ) from exc

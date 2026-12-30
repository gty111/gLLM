"""The tensor views models read and write over the arena's registered caches:
attention KV pages and per-request recurrent states."""

from typing import TYPE_CHECKING, Optional

import torch

from gllm.runtime.cache_arena import RegisteredCache
from gllm.runtime.cache_config import (
    DeepseekV4KVCacheConfig,
    DeepseekV4StateCacheConfig,
    SSMCacheConfig,
)
from gllm.runtime.state_reset import zero_slots

if TYPE_CHECKING:
    from gllm.layers.attention.deepseek_v4.compressor import CompressorState


class RecurrentStateSegment:
    """One arena-backed block of recurrent state per running request.

    Two model families need this and only differ in what a block *contains*:
    GDN/Mamba keep a conv window plus a temporal state, DeepSeek-V4 keeps the
    learned KV-compressor windows.  The engine core allocates, resets and
    frees the blocks (as plan state ops); both want slot 0 reserved as the
    CUDA-graph padding sentinel that padded rows can point at without aliasing
    a live request.

    Subclasses own their tensor views and implement :meth:`_reset_block`.
    """

    cache: RegisteredCache

    def _reset_block(self, block: int) -> None:
        raise NotImplementedError

    def reset_blocks(self, blocks: list) -> None:
        """Reset several blocks; subclasses may batch the launches."""
        for block in blocks:
            self._reset_block(block)


class DeepseekV4StateSegment(RecurrentStateSegment):
    """Request-owned V4 compressor states backed by the shared cache arena."""

    def __init__(
        self,
        cfg: DeepseekV4StateCacheConfig,
        *,
        state_cache: RegisteredCache,
    ) -> None:
        self.cfg = cfg
        self.cache = state_cache
        self.kv = state_cache.tensor("compressor_kv")
        self.score = state_cache.tensor("compressor_score")
        # [blocks, layers, window_size, row_width]: one sliding-window ring per
        # request, addressed by ``position % window_size``.
        self.window = state_cache.tensor("window")
        expected = (state_cache.capacity_slots, cfg.state_numel)
        if self.kv.shape != expected or self.score.shape != expected:
            raise ValueError((self.kv.shape, self.score.shape, expected))

        self._reset_block(0)

    def _reset_block(self, block: int) -> None:
        self.kv[block].zero_()
        self.score[block].fill_(-torch.inf)
        self.window[block].zero_()

    def _window_rows(
        self, blocks: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """Ring row index for each position: ``position % window_size``."""
        window = self.window
        return positions.to(device=window.device, dtype=torch.int64).remainder(
            window.shape[2]
        )

    def _window_offsets(
        self, blocks: torch.Tensor, layer_id: int, positions: torch.Tensor
    ) -> torch.Tensor:
        """Flat element offsets of ``(block, layer, position % W)`` ring rows.

        The ring shares a block with the compressor states, so it is a strided
        view rather than a contiguous one; the offsets are built from its own
        strides.
        """
        window = self.window
        return (
            blocks.to(device=window.device, dtype=torch.int64) * window.stride(0)
            + int(layer_id) * window.stride(1)
            + self._window_rows(blocks, positions) * window.stride(2)
        )

    def store_window(
        self,
        layer_id: int,
        blocks: torch.Tensor,
        positions: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        """Write one KV row per (request, position) into the ring."""
        cfg = self.cfg
        values = values.reshape(-1, values.shape[-1])
        if not cfg.window_fp8:
            self.window[
                blocks.to(self.window.device, torch.int64),
                int(layer_id),
                self._window_rows(blocks, positions),
            ] = values
            return
        offsets = self._window_offsets(blocks, layer_id, positions)
        from gllm.layers.attention.deepseek_v4.kv_fp8 import pack_raw_fp8

        pack_raw_fp8(
            values,
            self.window,
            offsets.reshape(-1),
            rope_dim=cfg.qk_rope_head_dim,
        )

    def gather_window(
        self,
        layer_id: int,
        blocks: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Read ring rows as BF16, whatever the ring's storage format.

        Both sparse-attention kernels V4 dispatches to take BF16 KV, so a
        packed ring is dequantized on the way into their workspace; the bytes
        moved from HBM still drop by 43%.
        """
        cfg = self.cfg
        if not cfg.window_fp8:
            return self.window[
                blocks.to(self.window.device, torch.int64),
                int(layer_id),
                self._window_rows(blocks, positions),
            ]
        offsets = self._window_offsets(blocks, layer_id, positions)
        from gllm.layers.attention.deepseek_v4.kv_fp8 import gather_raw_fp8

        return gather_raw_fp8(
            self.window,
            offsets,
            head_dim=cfg.head_dim,
            rope_dim=cfg.qk_rope_head_dim,
        )

    def gather_states(
        self, blocks: torch.Tensor, layer_id: int, *, indexer: bool = False
    ) -> "CompressorState":
        """Gather a batch for the pure-PyTorch compressor reference path.

        Advanced indexing creates a batch-contiguous copy; call
        :meth:`store_states` after decode.  Fused online kernels can instead
        consume the stable flat arena plus slot ids directly.
        """
        from gllm.layers.attention.deepseek_v4.compressor import CompressorState

        start, end, shape = self.cfg.state_layout(layer_id, indexer=indexer)
        indices = blocks.to(device=self.kv.device, dtype=torch.long)
        return CompressorState(
            kv=self.kv[:, start:end].index_select(0, indices).view(-1, *shape),
            score=self.score[:, start:end]
            .index_select(0, indices)
            .view(-1, *shape),
        )

    def store_states(
        self,
        blocks: torch.Tensor,
        layer_id: int,
        state: "CompressorState",
        *,
        indexer: bool = False,
    ) -> None:
        """Commit a gathered compressor state batch back to request slots."""
        start, end, shape = self.cfg.state_layout(layer_id, indexer=indexer)
        indices = blocks.to(device=self.kv.device, dtype=torch.long)
        expected = (indices.numel(), *shape)
        if state.kv.shape != expected or state.score.shape != expected:
            raise ValueError((state.kv.shape, state.score.shape, expected))
        self.kv[:, start:end].index_copy_(0, indices, state.kv.reshape(-1, end - start))
        self.score[:, start:end].index_copy_(
            0, indices, state.score.reshape(-1, end - start)
        )

class SSMSegment(RecurrentStateSegment):
    """GDN/Mamba tensor views and lifecycle over the shared cache arena.

    Working state and prefix snapshots register separate allocation types so
    the arena can treat snapshots as pressure-reclaimable, but both types use
    the same aligned slot grid and the same conv/temporal tensor views. Their
    slot ids are therefore directly usable by the existing GDN kernels. Slot 0
    of the working type is reserved for CUDA-graph padding.

    The segment never allocates storage itself. Both working state and prefix
    snapshots are registered cache layouts over the process-wide arena.
    """

    # Class-level default: ``__init__`` resets slot 0 before it assigns the
    # instance attribute below.
    restore_stream: Optional["torch.cuda.Stream"] = None

    def __init__(
        self,
        cfg: SSMCacheConfig,
        *,
        state_cache: RegisteredCache,
        snapshot_cache: RegisteredCache,
        window_cache: Optional[RegisteredCache] = None,
    ):
        self.cfg = cfg
        if state_cache.arena is not snapshot_cache.arena:
            raise ValueError("SSM working state and snapshots must share one arena")
        if state_cache.layout.tensors != snapshot_cache.layout.tensors:
            raise ValueError("SSM working state and snapshot layouts must match")
        self.cache = state_cache
        self.snapshot_cache = snapshot_cache
        # Each logical block holds ONE full per-layer
        # GDN recurrent state (conv window + temporal state). A running sequence
        # borrows one block for its rolling state; a prefix-cached prefix keeps
        # its state in a reclaimable arena slot. The
        # cached state is copied into a fresh working slot on a hit, so GDN's
        # in-place updates never touch the cached copy.
        conv_shape = cfg.conv_state_shape_per_slot()
        temp_shape = cfg.temporal_state_shape_per_slot()

        # Layout: ``[num_layers, num_blocks, *per_block]`` as a single stacked
        # tensor view. ``conv_state[layer_id]`` still returns that layer's
        # ``[num_blocks, *per_block]`` slice, now with an arena entry stride.
        # Kernels consume the explicit stride. The stacked view lets one
        # indexed copy move a block across ALL layers instead of one launch
        # per layer.
        # Registered tensors are slot-major; recurrent kernels use layer-major
        # views. ``movedim`` changes only metadata and retains the stable arena
        # entry stride required by CUDA Graph replay.
        self.conv_state = state_cache.tensor("conv_state").movedim(1, 0)
        self.temporal_state = state_cache.tensor("temporal_state").movedim(1, 0)
        self.auxiliary_states = {
            name: state_cache.tensor(name) for name in cfg.auxiliary_shapes
        }
        if self.conv_state.shape != (cfg.num_layers, state_cache.capacity_slots, *conv_shape):
            raise ValueError(self.conv_state.shape)
        if self.temporal_state.shape != (
            cfg.num_layers,
            state_cache.capacity_slots,
            *temp_shape,
        ):
            raise ValueError(self.temporal_state.shape)
        self._entries = state_cache.entries

        # Speculative windows, one slot per running request, layer-major as
        # the states (see ``ops.fla.gdn_window``): the ring of rank-1 updates
        # the temporal state lags by, and the conv window and auxiliary
        # histories after each token of the last window.
        self.window_cache = window_cache
        if window_cache is not None:
            self.delta, self.key, self.decay, self.conv_windows = (
                window_cache.tensor(name).movedim(1, 0)
                for name in ("delta", "key", "decay", "conv_state"))
            self.cursor = window_cache.tensor("cursor")
            self.auxiliary_windows = {
                name: window_cache.tensor(name) for name in cfg.auxiliary_shapes
            }

        self._reset_block(0)

        # Optional CUDA stream that ``copy_state`` (the prefix-cache restore)
        # must run on. Under overlap scheduling the snapshot WRITE happens
        # inside the model forward on ``forward_stream``, while the restore is
        # issued from the scheduler on the CPU thread (default stream). With no
        # shared stream the restore could read a snapshot the in-flight forward
        # has not finished writing. ``OverlapModelRunner`` sets this to
        # ``forward_stream`` so the restore is FIFO-ordered after the forward's
        # snapshot write (it is always enqueued after the forward launch).
        # ``None`` (non-overlap) keeps the restore on the single default stream,
        # where it is already serialized with the forward.
        self.restore_stream: Optional["torch.cuda.Stream"] = None

    def _reset_block(self, block: int) -> None:
        if self.restore_stream is not None:
            with torch.cuda.stream(self.restore_stream):
                self._entries[block].zero_()
        else:
            self._entries[block].zero_()

    def reset_blocks(self, blocks: list) -> None:
        """Zero several blocks on the current stream.

        A block is one contiguous entry. One kernel writes every listed entry
        at bandwidth; an indexed fill was several times slower for
        multi-megabyte entries, and a fill per block costs a launch each.
        """
        zero_slots(self._entries, list(blocks))

    def reset_windows(self, windows: list) -> None:
        """Zero windows whose requests gave them up."""
        zero_slots(self.window_cache.entries, list(windows))

    @torch.inference_mode()
    def commit_windows(self, rows: list) -> None:
        """Bring the states of requests that leave speculation up to date:
        ``rows`` are ``(state block, window, tokens kept of the last
        window)``."""
        from gllm.layers.ops.fla.gdn_window import fold_windows

        table = torch.tensor(rows, dtype=torch.int32).T.contiguous()
        device = self.temporal_state.device
        if device.type == "cuda":
            table = table.pin_memory()
        states, windows, accepted = table.to(device, non_blocking=True).unbind(0)
        fold_windows(states, windows, accepted, self.cursor,
                     self.temporal_state, self.delta, self.key, self.decay)
        states, windows, last = states.long(), windows.long(), accepted.long() - 1
        self.conv_state[:, states] = self.conv_windows[:, windows, last]
        for name, state in self.auxiliary_states.items():
            state[states] = self.auxiliary_windows[name][windows, last]

    def copy_state(
        self,
        src_kind: str,
        src_slot: int,
        dst_kind: str,
        dst_slot: int,
    ) -> None:
        """Copy a full multi-layer recurrent state between two arena entries.

        ``src_kind``/``dst_kind`` ("working"/"snapshot") are semantic labels
        for the copy direction; both index the same strided tensor view.

        * Prefill capture: ``copy_state("working", req_block, "snapshot",
          cached_block)`` after the GDN layer crosses a cacheable page boundary.
        * Prefix-cache hit restore: ``copy_state("snapshot", cached_block,
          "working", req_block)`` before the new request's first forward, giving
          it a private mutable copy (copy-on-write; the cached block stays
          read-only for other future hits).
        """
        src_conv, src_temp = self._pool(src_kind)
        dst_conv, dst_temp = self._pool(dst_kind)
        if src_conv is None or dst_conv is None:
            return

        def _do_copies():
            # Stacked ``[num_layers, num_blocks, *]`` -> copy every layer's slot
            # in one op per state (2 launches) instead of ``2 * num_layers``.
            dst_conv[:, dst_slot].copy_(src_conv[:, src_slot])
            dst_temp[:, dst_slot].copy_(src_temp[:, src_slot])
            for state in getattr(self, "auxiliary_states", {}).values():
                state[dst_slot].copy_(state[src_slot])

        # Pin the copies to ``restore_stream`` when set (overlap scheduling) so
        # a restore that reads a snapshot written by the in-flight forward is
        # ordered after that write. The restore is always enqueued after the
        # forward launch on the CPU thread, so same-stream FIFO is sufficient
        # -- no explicit event needed. ``None`` -> current (default) stream.
        if self.restore_stream is not None:
            with torch.cuda.stream(self.restore_stream):
                _do_copies()
        else:
            _do_copies()

    def _pool(self, kind: str):
        # Working state and snapshots use the same logical grid over the same
        # physical arena. The kind only documents capture vs restore; the two
        # entries always have distinct live ownership.
        if kind in ("working", "snapshot"):
            return self.conv_state, self.temporal_state
        raise ValueError(f"unknown SSM state kind: {kind!r}")


class Segment:
    def __init__(
        self,
        num_layers: int,
        page_size: int,
        kv_head_num: int,
        kv_head_dim: int,
        use_mla: bool,
        cache: RegisteredCache,
        index_head_dim: int = 0,
        qk_rope_head_dim: int = 0,
        mla_cache_fp8: bool = False,
        dsv4_kv_cache_config: Optional[DeepseekV4KVCacheConfig] = None,
        index_key_fp8: bool = False,
    ):
        """``num_layers`` here is the number of layers that *actually consume
        KV pages*. For text-only / non-hybrid models that's the full decoder
        depth; for Qwen3.5 and other hybrid GDN models it's the count of
        ``full_attention`` layers (the linear-attention layers route their
        recurrent state through :class:`SSMSegment` instead).

        ``index_head_dim`` (> 0 only for DeepSeek Sparse Attention / V3.2)
        allocates a parallel per-layer **indexer key cache** of shape
        ``[num_pages, page_size, index_head_dim]``. The lightning indexer's
        post-norm+rope key is a single-head ``index_head_dim`` (128) vector per
        token that cannot be derived from the MLA latent (it comes from a
        separate ``wk`` projection), so it needs its own paged cache written by
        the same ``slot_mapping`` as the MLA latent. ``index_key_fp8`` adds
        the packed FP8 copy that DSA's FP8 scoring reads.
        """
        self.num_layers = num_layers
        self.cache = cache
        self.page_size = page_size
        self.kv_head_num = kv_head_num
        self.kv_head_dim = kv_head_dim
        self.index_head_dim = index_head_dim
        # DeepSeek Sparse Attention: the MLA latent cache is stored in FlashMLA's
        # FP8 packed layout (656 bytes/token) only when ``mla_cache_fp8`` is
        # explicitly enabled -- that layout is what the SM90 *sparse* decode
        # kernel reads (bf16 sparse decode is Blackwell-only). Default is a plain
        # bf16 latent cache + dense decode, which is exact for prompts <=
        # index_topk. Every non-DSA model keeps its bf16 latent cache unchanged.
        self.mla_cache_fp8 = use_mla and index_head_dim > 0 and mla_cache_fp8
        self.dsv4_kv_cache_config = dsv4_kv_cache_config
        if dsv4_kv_cache_config is not None:
            self.dsv4_compressed_cache = [None] * dsv4_kv_cache_config.num_layers
            self.dsv4_index_cache = [None] * dsv4_kv_cache_config.num_layers
            if dsv4_kv_cache_config.num_c4_layers:
                c4 = cache.tensor("dsv4_c4")
                index = cache.tensor("dsv4_c4_index")
                for layer_id, bank_id in dsv4_kv_cache_config._c4_layers.items():
                    self.dsv4_compressed_cache[layer_id] = c4[:, bank_id]
                    self.dsv4_index_cache[layer_id] = index[:, bank_id]
            if dsv4_kv_cache_config.num_c128_layers:
                c128 = cache.tensor("dsv4_c128")
                for layer_id, bank_id in dsv4_kv_cache_config._c128_layers.items():
                    self.dsv4_compressed_cache[layer_id] = c128[:, bank_id]
            # Keep generic cache attributes well-defined for callers that
            # branch on model capability rather than probing attributes.
            self.kv_cache = self.dsv4_compressed_cache
            self.index_k_cache = None
            self.index_k_fp8_cache = None
        elif not use_mla:
            keys = cache.tensor("key")
            values = cache.tensor("value")
            expected = (
                cache.capacity_slots,
                num_layers,
                page_size,
                kv_head_num,
                kv_head_dim,
            )
            if keys.shape != expected or values.shape != expected:
                raise ValueError((keys.shape, values.shape, expected))
            self.k_cache = [keys[:, layer] for layer in range(num_layers)]
            self.v_cache = [values[:, layer] for layer in range(num_layers)]
        else:
            latent = cache.tensor("mla")
            self.kv_cache = [latent[:, layer] for layer in range(num_layers)]
        # DeepSeek Sparse Attention: parallel indexer key cache (bf16, one
        # single-head index_head_dim vector per token per layer). Only
        # allocated when index_head_dim > 0.
        if index_head_dim > 0 and dsv4_kv_cache_config is None:
            index = cache.tensor("index_key")
            self.index_k_cache = [index[:, layer] for layer in range(num_layers)]
            self.index_k_fp8_cache = None
            if index_key_fp8:
                # DSA FP8 indexer scoring: a parallel paged FP8 index-K cache in
                # the 132-byte block-contiguous layout the deep_gemm paged-MQA-
                # logits kernel reads (per page: [page_size*index_head_dim fp8]
                # [page_size*(index_head_dim/128)*4 scale]). ``index_head_dim``
                # (128) => 128 fp8 + 4 scale = 132 bytes/token.
                index_fp8 = cache.tensor("index_key_fp8")
                self.index_fp8_bytes = index_fp8.shape[-1] // page_size
                self.index_k_fp8_cache = [
                    index_fp8[:, layer] for layer in range(num_layers)
                ]
        else:
            self.index_k_cache = None
            self.index_k_fp8_cache = None

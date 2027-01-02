import gc
from math import lcm
from typing import Dict, Optional

import torch
import torch.distributed as dist
from logger import logger

from gllm._worker import ArenaGrid
from gllm.layers.repetition_penalty import RepetitionPenaltyPool
from gllm.runtime.cache_arena import CacheArena, CacheLayout, CacheTensorLayout, page_grid
from gllm.runtime.cache_config import (
    DeepseekV4KVCacheConfig,
    DeepseekV4StateCacheConfig,
    SSMCacheConfig,
)
from gllm.runtime.cache_segments import DeepseekV4StateSegment, Segment, SSMSegment
from gllm.runtime.sleep_mode import SleepAllocator
from gllm.utils import get_dtype_bytes

# DeepSeek Sparse Attention FP8 MLA cache: the nope latent is quantized in
# 128-wide tiles (one fp32 scale per tile), matching FlashMLA's packed layout.
_DSA_FP8_TILE = 128


def fixed_cache_reserve(peak: int, growth: int, layers: int, decode_buckets: int,
                        piecewise_sizes: list[int], max_tokens: int) -> int:
    """Estimate startup and graph memory beyond the eager runtime headroom."""
    buckets = decode_buckets + len(piecewise_sizes)
    # Runtime headroom already covers peak prefill. Only piecewise graphs
    # capture prefill shapes in the shared graph pool.
    workspace = 64 << 20
    if piecewise_sizes:
        workspace = max(workspace, growth, 2 * peak * max(piecewise_sizes) // max_tokens)
    return workspace + (256 << 10) * layers * buckets


class MemoryManager:
    # Set per instance in ``__init__``; the class default keeps managers built
    # without it (tests use ``__new__``) on the unpadded layout.
    kv_layer_rows_aligned = False
    # The page every padding row reads and writes; reserved by :meth:`init`.
    # Forwards before it (the startup memory profile) have no KV cache.
    dummy_page: Optional[int] = None
    # The padding recurrent-state slots: block 0, and a window if any.
    dummy_state: tuple = ()
    # Bytes of device memory the engine leaves to others: the share of the
    # free memory before the weights loaded beyond ``gpu_memory_util``.
    keep_free: int = 0

    def __init__(
        self,
        gpu_memory_util: Optional[float],
        num_layers: int,
        dtype: torch.dtype,
        page_size: int,
        kv_head_num: int,
        kv_head_dim: int,
        vocab_size: int,
        use_mla: bool = False,
        kv_dtype: Optional[torch.dtype] = None,
        ssm_cache_config: Optional[SSMCacheConfig] = None,
        dsv4_state_cache_config: Optional[DeepseekV4StateCacheConfig] = None,
        dsv4_kv_cache_config: Optional[DeepseekV4KVCacheConfig] = None,
        max_running_seqs: int = 256,
        index_head_dim: int = 0,
        index_key_fp8: bool = False,
        qk_rope_head_dim: int = 0,
        mla_cache_fp8: bool = False,
        speculative_num_draft_tokens: int = 0,
        ssm_snapshot_stride_tokens: int = 256,
        kv_layer_rows_aligned: bool = False,
    ):
        """
        Args:
            num_layers: number of decoder layers *that consume KV cache pages*.
                For text-only models that's every layer; for hybrid GDN
                models (Qwen3.5) it's only the full-attention layers.
            page_size: number of tokens in a KV page.
            kv_head_num: number of k/v heads (post-TP-shard).
            kv_head_dim: dimension of one k/v head.
            ssm_cache_config: layout for the recurrent (Mamba/GDN) state
                cache. ``None`` registers only the attention cache in the arena.
            dsv4_state_cache_config: packed request-owned state layout for
                DeepSeek-V4 learned KV compressors.
            dsv4_kv_cache_config: V4 raw/compressed/index paged-cache banks.
            ssm_snapshot_stride_tokens: token granularity of recurrent-state
                prefix caching, rounded down to whole KV pages (see
                :attr:`ssm_snapshot_stride`). Smaller = finer restore points
                but more reclaimable arena entries per prompt.

            kv_layer_rows_aligned: pad each explicit K/V cache entry to a
                whole number of one layer's K page, so a single page-major
                view addresses every layer's K (or V) page as one row.
            kv_dtype: dtype of the explicit K/V banks (``None``: ``dtype``).
            index_head_dim: width of a per-layer indexer key bank (0: none).
            index_key_fp8: also keep DSA's packed FP8 copy of that bank. Each
                optional bank is allocated only when its model asks for it.
        """
        self.gpu_memory_util = gpu_memory_util
        self.num_layers = num_layers
        self.page_size = page_size
        self.kv_head_num = kv_head_num
        self.kv_head_dim = kv_head_dim
        self.dtype = dtype
        self.kv_dtype = dtype if kv_dtype is None else kv_dtype
        self.vocab_size = vocab_size
        self.use_mla = use_mla
        # Indexer key cache head dim (0 = disabled), and whether DSA's packed
        # FP8 copy is kept beside it.
        self.index_head_dim = index_head_dim
        self.index_key_fp8 = index_head_dim > 0 and index_key_fp8
        # MLA rope head dim, needed to size the native FP8 MLA cache layout.
        self.qk_rope_head_dim = qk_rope_head_dim
        # Whether the MLA latent cache is stored natively in FP8 (DSA). Default
        # is bf16 (full precision, dense decode); FP8-packed is opt-in and only
        # needed to drive FlashMLA's *sparse* decode kernel on SM90 for long
        # context (> index_topk). DSA on bf16 runs dense decode, which is exact
        # for prompts <= index_topk (the sparse top-k would select every key).
        self.mla_cache_fp8 = use_mla and index_head_dim > 0 and mla_cache_fp8
        self.ssm_cache_config = ssm_cache_config
        self.dsv4_state_cache_config = dsv4_state_cache_config
        self.dsv4_kv_cache_config = dsv4_kv_cache_config
        # Draft-chain length (0 = no speculation). With recurrent state, a
        # running request then holds a window slot beside its state block.
        self.speculative_num_draft_tokens = speculative_num_draft_tokens
        # Recurrent-state prefix-cache granularity, in TOKENS; the engine
        # core takes it in whole pages (``ssm_snapshot_stride``).
        self.ssm_snapshot_stride_tokens = ssm_snapshot_stride_tokens
        self.kv_layer_rows_aligned = kv_layer_rows_aligned and not use_mla
        # Populated by :meth:`init`; ``None`` when the model is not hybrid.
        self.ssm_segment: Optional[SSMSegment] = None
        self.dsv4_state_segment: Optional[DeepseekV4StateSegment] = None
        self.cache_arena: Optional[CacheArena] = None
        self.segment: Optional[Segment] = None

        # Per-request penalty rows; allocates nothing until a request sets a
        # repetition penalty.
        self.penalty_pool = RepetitionPenaltyPool(vocab_size, dtype, max_running_seqs)

    @property
    def use_ssm_cache(self) -> bool:
        """True for GDN/Mamba models, which own snapshots and block tables."""
        return self.ssm_cache_config is not None

    @property
    def use_recurrent_state(self) -> bool:
        return (
            self.ssm_cache_config is not None
            or self.dsv4_state_cache_config is not None
        )

    def init(self, *, warmup_kv_pages: int = 1, fixed_slots: Optional[int] = None):
        """Bind the cache views. Only the VMM arena can grow after capture."""
        if fixed_slots is not None and (
            self.use_recurrent_state or self.use_mla or self.index_head_dim
            or self.dsv4_kv_cache_config is not None
        ):
            raise ValueError("A fixed KV cache requires plain GQA")
        layouts = self._cache_layouts()
        grid = self._page_grid(layouts)
        kv_slot_bytes = grid.slot_bytes("kv_cache")
        self.fixed_cache = fixed_slots is not None
        if fixed_slots is not None:
            committed_bytes = fixed_slots * kv_slot_bytes
            if (fixed_slots < grid.warmup_slots(warmup_kv_pages)
                    or committed_bytes + (1 << 30) > self.usable_free()):
                raise RuntimeError("Insufficient memory for fixed KV warmup and runtime headroom")
            backing = torch.empty(committed_bytes, dtype=torch.uint8, device="cuda")
        else:
            allocator = SleepAllocator.get()
            budget = self.usable_free() // allocator.granularity * allocator.granularity
            num_kv_slots = self._common_slots(budget // kv_slot_bytes)
            # Piecewise capture borrows one request's states and releases them.
            warmup_slots = self._common_slots(
                grid.warmup_slots(warmup_kv_pages), reduce=max
            )
            if warmup_slots > num_kv_slots:
                raise RuntimeError("Not enough GPU memory to warm up the cache arena")
            committed_bytes = warmup_slots * kv_slot_bytes
            backing = allocator.reserve_cache(num_kv_slots * kv_slot_bytes, committed_bytes)
        arena = CacheArena(backing, grid)
        arena.commit(committed_bytes)
        # The same immutable layouts drive grain selection and registration.
        # New persistent groups must be declared in _cache_layouts as well.
        caches = {name: arena.register_cache(layout) for name, layout in layouts.items()}
        kv_cache = caches["kv_cache"]
        self.cache_arena = arena
        self.num_pages = kv_cache.num_slots
        self.segment = Segment(
            self.num_layers,
            self.page_size,
            self.kv_head_num,
            self.kv_head_dim,
            self.use_mla,
            kv_cache,
            index_head_dim=self.index_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            mla_cache_fp8=self.mla_cache_fp8,
            dsv4_kv_cache_config=self.dsv4_kv_cache_config,
            index_key_fp8=self.index_key_fp8,
        )

        if self.ssm_cache_config is not None:
            cfg = self.ssm_cache_config
            state_cache = caches["ssm_state"]
            snapshot_cache = caches["ssm_snapshot"]
            self.ssm_segment = SSMSegment(
                cfg,
                state_cache=state_cache,
                snapshot_cache=snapshot_cache,
                window_cache=caches.get("ssm_window"),
            )

        if self.dsv4_state_cache_config is not None:
            state_cache = caches["dsv4_state"]
            usable_dsv4_slots = max(0, state_cache.num_slots - 1)
            if usable_dsv4_slots < 1:
                need = 2 * state_cache.slot_bytes
                raise RuntimeError(
                    f"cache arena needs >= {need / (1 << 30):.1f} GB to run "
                    "one DeepSeek-V4 request, but its total budget is "
                    f"{committed_bytes / (1 << 30):.1f} GB. Raise "
                    "--gpu-memory-util or --tp."
                )
            self.dsv4_state_segment = DeepseekV4StateSegment(
                self.dsv4_state_cache_config,
                state_cache=state_cache,
            )
        else:
            usable_dsv4_slots = None

        # The engine core allocates every other slot; these back rows no
        # request owns (warmup, graph capture, padding).
        self.dummy_page = grid.dummy_page
        self.dummy_state = tuple(grid.dummy_state)

        logger.info(
            "%s cache arena: %.2f GiB, physical page %.2f KB; registered caches: "
            "%s; KV=%d pages (%d tokens/page, %.2f KB/token: %s)",
            "Warmup",
            committed_bytes / (1 << 30),
            grid.page_bytes / 1024,
            ", ".join(layouts),
            self.num_pages,
            self.page_size,
            kv_slot_bytes / (1024 * self.page_size),
            self.kv_bank_summary(layouts["kv_cache"]),
        )
        if self.ssm_segment is not None:
            logger.info(
                "Recurrent state of a running request: %.1f MB (%s)",
                self.state_bytes_per_request / 1e6,
                ", ".join(f"{name} {layouts[name].entry_bytes / 1e6:.1f} MB"
                          for name in ("ssm_state", "ssm_window") if name in layouts),
            )
        if usable_dsv4_slots is not None:
            logger.info(
                "Shared DeepSeek-V4 compressor-state capacity: %d request slots",
                usable_dsv4_slots,
            )

        # Recurrent-state caching granularity in pages: only page boundaries
        # can carry a snapshot, so the stride rounds down with a floor of one.
        stride_tokens = int(self.ssm_snapshot_stride_tokens)
        if self.ssm_segment is not None and stride_tokens < self.page_size:
            logger.warning(
                "ssm_snapshot_stride_tokens=%d is below page_size=%d; clamping to one page.",
                stride_tokens, self.page_size,
            )
        self.ssm_snapshot_stride = max(1, stride_tokens // self.page_size)

    def kv_bank_summary(self, layout: CacheLayout) -> str:
        """Each K/V-page bank's share of a token, so an allocated but unused
        bank shows in the startup log."""
        return ", ".join(
            f"{tensor.name} {tensor.nbytes / (1024 * self.page_size):.2f} KB"
            for tensor in layout.tensors
        )

    @staticmethod
    def _page_grid(layouts: Dict[str, CacheLayout]) -> ArenaGrid:
        """The arena's slot grid. Every rank uses the slot ids the first
        pipeline stage chose, so a slot must name the same physical pages on
        every rank."""
        if not dist.is_initialized() or dist.get_world_size() == 1:
            return page_grid(layouts.values())

        def all_gather(local):
            gathered = [None for _ in range(dist.get_world_size())]
            dist.all_gather_object(gathered, local)
            return gathered

        grid = page_grid(layouts.values(), all_gather, dist.get_rank())
        logger.info(
            "Cache arena slot grid shared by all ranks: physical page %.2f KB, %s",
            grid.page_bytes / 1024,
            ", ".join(
                f"{name} {grid.span(name)} pages ({layout.entry_bytes} -> "
                f"{grid.slot_bytes(name)} bytes)" for name, layout in layouts.items()
            ),
        )
        return grid

    @staticmethod
    def _common_slots(local: int, *, reduce=min) -> int:
        if not dist.is_initialized():
            return local
        gathered = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered, local)
        return reduce(gathered)

    @staticmethod
    def _runtime_headroom(transient_peak: int, reserve_growth: int) -> int:
        # Allocator growth includes fragmentation. Leave a margin on the live
        # peak for the fragmentation other batch shapes may add.
        return max(
            reserve_growth + (1 << 30),
            transient_peak + max(1 << 30, 3 * transient_peak // 4),
        )

    def size_fixed_cache(self, max_length: int, transient_peak: int, reserve_growth: int,
                         *, decode_buckets: int, piecewise_sizes: list[int], max_tokens: int) -> None:
        """Replace the temporary GQA cache before any graph records its address."""
        if not self.fixed_cache:
            raise RuntimeError("Cannot replace a VMM arena with a fixed KV cache")
        slot_bytes = self.cache_arena.grid.slot_bytes("kv_cache")
        minimum = max(self.num_pages, 1 + (max_length + self.page_size - 1) // self.page_size)
        torch.cuda.synchronize()
        self.segment = None
        self.cache_arena = None
        gc.collect()  # RegisteredCache points back to its arena.
        torch.cuda.empty_cache()

        headroom = self._runtime_headroom(transient_peak, reserve_growth)
        extra = fixed_cache_reserve(transient_peak, reserve_growth, self.num_layers,
                                    decode_buckets, piecewise_sizes, max_tokens)
        # Allow for rounding of the single CUDA allocation.
        budget = self.usable_free() - headroom - extra - (32 << 20)
        slots = budget // slot_bytes
        if slots < minimum:
            raise RuntimeError(
                f"Fixed KV cache needs {minimum} slots ({minimum * slot_bytes} bytes), "
                f"budget after reserves is {budget} bytes. Raise --gpu-memory-util "
                "or reduce --model-max-length."
            )
        self.init(fixed_slots=slots)
        if self.usable_free() < headroom + extra:
            raise RuntimeError("Fixed KV allocation left insufficient memory for warmup")

    def finalize_auto_capacity(self, transient_peak: int, reserve_growth: int) -> None:
        """Verify runtime headroom and grow only the VMM arena."""
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        free_mem = self.usable_free()
        headroom = self._runtime_headroom(transient_peak, reserve_growth)
        if self.fixed_cache:
            if free_mem < headroom:
                raise RuntimeError("Not enough GPU memory to retain the measured runtime headroom")
            return

        arena = self.cache_arena
        allocator = SleepAllocator.get()
        initial_bytes = arena.mapped.numel()
        kv_slot_bytes = arena.grid.slot_bytes("kv_cache")
        # Allow for driver allocation granularity at the end of the mapping.
        candidate_slots = 0
        if free_mem >= headroom:
            budget = max(0, free_mem - headroom - (allocator.granularity - 1))
            candidate_slots = min(
                arena.backing.numel() // kv_slot_bytes,
                self.num_pages + budget // kv_slot_bytes,
            )
        slots = self._common_slots(candidate_slots)
        size = slots * kv_slot_bytes
        if size < initial_bytes:
            raise RuntimeError("Not enough GPU memory to retain the measured runtime headroom")
        allocator.extend_cache(arena.backing, size)
        arena.commit(size)
        self.num_pages = slots
        logger.info(
            "Automatic cache arena: %.2f GiB, %d KV pages, %.2f GiB runtime "
            "headroom (%.2f GiB transient peak, %.2f GiB allocator growth)",
            size / (1 << 30), slots, headroom / (1 << 30),
            transient_peak / (1 << 30), reserve_growth / (1 << 30),
        )

    def validate_model_max_length(
        self, model_max_length: int, *, mtp_lookahead: int = 0,
    ) -> int:
        """Check the final single-request capacity before admitting requests.

        The shared arena's advertised KV and recurrent capacities overlap, so
        this counts the pages left beside one request's recurrent state and
        the padding slots. Prefix snapshots are evictable and need no
        permanent reservation.
        """
        lookahead = mtp_lookahead
        kv_pages = self.cache_arena.grid.request_kv_pages()
        if kv_pages is None:
            raise RuntimeError(
                "Cache arena cannot hold the recurrent working states "
                "for one request. Raise --gpu-memory-util or --tp."
            )
        # Reserve the worst speculative suffix for both paged histories.
        max_length = max(0, kv_pages * self.page_size - lookahead)

        logger.info(
            "Single-request cache capacity: %d tokens (%d KV pages after "
            "recurrent state and dummy reservations, lookahead=%d)",
            max_length, kv_pages, lookahead,
        )
        if model_max_length > max_length:
            raise RuntimeError(
                f"--model-max-length={model_max_length} exceeds single-request "
                f"cache capacity ({max_length} tokens, including recurrent "
                "working states and speculative lookahead). Reduce --model-max-length "
                f"to <= {max_length}, or raise --gpu-memory-util or --tp."
            )
        return max_length

    @property
    def state_bytes_per_request(self) -> int:
        """Recurrent state of a running request: its state block, and its
        window with speculative decoding."""
        layouts = [self._ssm_cache_layout("ssm_state")]
        if self.speculative_num_draft_tokens:
            layouts.append(self._ssm_window_layout())
        return sum(layout.entry_bytes for layout in layouts)

    def usable_free(self) -> int:
        """Free device memory the engine may still take."""
        return max(0, torch.cuda.mem_get_info()[0] - self.keep_free)

    def max_recurrent_requests(self, budget_bytes: int) -> Optional[int]:
        """Most running requests whose recurrent state fits in ``budget_bytes``.

        They share the arena with the KV cache, so this bounds concurrency
        before the arena is sized. ``None`` when the
        model keeps no recurrent state.
        """
        if self.ssm_cache_config is None:
            return None
        return budget_bytes // self.state_bytes_per_request

    def _cache_layouts(self) -> Dict[str, CacheLayout]:
        """Declare all arena groups before choosing a physical page size."""
        layouts = [self._kv_cache_layout()]
        if self.ssm_cache_config is not None:
            layouts.extend((
                self._ssm_cache_layout("ssm_state"),
                self._ssm_cache_layout("ssm_snapshot"),
            ))
            if self.speculative_num_draft_tokens:
                layouts.append(self._ssm_window_layout())
        if self.dsv4_state_cache_config is not None:
            layouts.append(self._dsv4_state_cache_layout())
        return {layout.name: layout for layout in layouts}

    def _kv_cache_layout(self) -> CacheLayout:
        """Describe all tensor banks that share one attention-cache page id."""
        tensors = []
        if self.dsv4_kv_cache_config is not None:
            cfg = self.dsv4_kv_cache_config
            if cfg.num_c4_layers:
                rows = cfg.compressed_rows_per_page(self.page_size, 4)
                tensors.extend(
                    (
                        CacheTensorLayout(
                            "dsv4_c4",
                            cfg.dtype,
                            (cfg.num_c4_layers, rows, cfg.head_dim),
                        ),
                        CacheTensorLayout(
                            "dsv4_c4_index",
                            cfg.dtype,
                            (cfg.num_c4_layers, rows, cfg.index_head_dim),
                        ),
                    )
                )
            if cfg.num_c128_layers:
                rows = cfg.compressed_rows_per_page(self.page_size, 128)
                tensors.append(
                    CacheTensorLayout(
                        "dsv4_c128",
                        cfg.dtype,
                        (cfg.num_c128_layers, rows, cfg.head_dim),
                    )
                )
            if not tensors:
                # Every layer is pure sliding-window, so nothing is paged: the
                # window lives in the per-request ring. Pages remain the unit
                # of admission, so register a minimal bank rather than hand the
                # arena an empty layout. No real V4 checkpoint lands here.
                tensors.append(
                    CacheTensorLayout("dsv4_unused", torch.uint8, (1,))
                )
        elif not self.use_mla:
            shape = (
                self.num_layers,
                self.page_size,
                self.kv_head_num,
                self.kv_head_dim,
            )
            tensors.extend(
                (
                    CacheTensorLayout("key", self.kv_dtype, shape),
                    CacheTensorLayout("value", self.kv_dtype, shape),
                )
            )
        else:
            if self.mla_cache_fp8:
                qk_rope = self.qk_rope_head_dim
                kv_lora = self.kv_head_dim - qk_rope
                if kv_lora % _DSA_FP8_TILE:
                    raise ValueError(
                        f"kv_lora_rank {kv_lora} must be divisible by "
                        f"{_DSA_FP8_TILE} for the DSA FP8 MLA cache"
                    )
                mla_dim = (
                    kv_lora
                    + (kv_lora // _DSA_FP8_TILE) * 4
                    + qk_rope * get_dtype_bytes(self.dtype)
                )
                tensors.append(
                    CacheTensorLayout(
                        "mla",
                        torch.float8_e4m3fn,
                        (self.num_layers, self.page_size, 1, mla_dim),
                    )
                )
            else:
                tensors.append(
                    CacheTensorLayout(
                        "mla",
                        self.dtype,
                        (self.num_layers, self.page_size, self.kv_head_dim),
                    )
                )

        if self.index_head_dim > 0 and self.dsv4_kv_cache_config is None:
            tensors.append(
                CacheTensorLayout(
                    "index_key",
                    self.dtype,
                    (self.num_layers, self.page_size, self.index_head_dim),
                )
            )
            if self.index_key_fp8:
                if self.index_head_dim % _DSA_FP8_TILE:
                    raise ValueError(
                        f"index_head_dim {self.index_head_dim} must be divisible by "
                        f"{_DSA_FP8_TILE}"
                    )
                index_fp8_bytes = self.index_head_dim + (
                    self.index_head_dim // _DSA_FP8_TILE
                ) * 4
                tensors.append(
                    CacheTensorLayout(
                        "index_key_fp8",
                        torch.uint8,
                        (self.num_layers, self.page_size * index_fp8_bytes),
                    )
                )
        row = None
        if self.kv_layer_rows_aligned and self.dsv4_kv_cache_config is None:
            # K and V banks start at multiples of one layer's page (row); a
            # trailing pad makes the entry a multiple too, so row r of layer l
            # in entry p is row ``p * rows_per_entry + l`` of a row view.
            row = self.page_size * self.kv_head_num * self.kv_head_dim * get_dtype_bytes(self.kv_dtype)
        elif self.use_mla and self.index_head_dim > 0 and self.dsv4_kv_cache_config is None:
            # The sparse MLA kernels index a layer's latents as rows of one
            # array, so its pages must lie a whole number of latents apart
            # (see ``MLAAttention._latent_rows``).
            latent = tensors[0]
            row = lcm(16, latent.shape[-1] * get_dtype_bytes(latent.dtype))
        if row is not None:
            used = CacheLayout("kv_cache", tuple(tensors)).entry_bytes
            pad = -used % row
            if pad:
                tensors.append(CacheTensorLayout("layer_row_pad", torch.uint8, (pad,)))
        return CacheLayout("kv_cache", tuple(tensors))

    def _ssm_cache_layout(self, name: str) -> CacheLayout:
        cfg = self.ssm_cache_config
        if cfg is None:
            raise RuntimeError("cannot register SSM cache without its config")
        tensors = [
            CacheTensorLayout(
                "conv_state",
                cfg.conv_state_dtype,
                (cfg.num_layers, *cfg.conv_state_shape_per_slot()),
            ),
            CacheTensorLayout(
                "temporal_state",
                cfg.dtype,
                (cfg.num_layers, *cfg.temporal_state_shape_per_slot()),
            ),
        ]
        for auxiliary_name, shape in cfg.auxiliary_shapes.items():
            if auxiliary_name in {"conv_state", "temporal_state"}:
                raise ValueError("Auxiliary state name collides with SSM state")
            if not shape or any(dim <= 0 for dim in shape):
                raise ValueError("Auxiliary state dimensions must be positive")
            tensors.append(
                CacheTensorLayout(auxiliary_name, cfg.auxiliary_dtypes.get(auxiliary_name, cfg.conv_state_dtype), shape)
            )
        return CacheLayout(name, tuple(tensors))

    def _ssm_window_layout(self) -> CacheLayout:
        tensors = self.ssm_cache_config.window_tensors(1 + self.speculative_num_draft_tokens)
        return CacheLayout("ssm_window", tuple(
            CacheTensorLayout(name, dtype, shape) for name, (dtype, shape) in tensors.items()))

    def _dsv4_state_cache_layout(self) -> CacheLayout:
        cfg = self.dsv4_state_cache_config
        if cfg is None:
            raise RuntimeError("cannot register V4 state cache without its config")
        return CacheLayout(
            "dsv4_state",
            (
                CacheTensorLayout(
                    "compressor_kv", cfg.dtype, (cfg.state_numel,)
                ),
                CacheTensorLayout(
                    "compressor_score", cfg.dtype, (cfg.state_numel,)
                ),
                CacheTensorLayout(
                    "window",
                    cfg.window_row_dtype,
                    (cfg.num_layers, cfg.window_size, cfg.window_row_width),
                ),
            ),
        )

    def store_index_k(
        self,
        layer_idx: int,
        index_k: torch.Tensor,
        slot_mapping_tensor: torch.Tensor,
    ):
        """Write the DSA indexer key into the paged index cache by slot.

        ``index_k`` is ``[num_tokens, index_head_dim]`` (post norm+rope, single
        head). The paged cache is ``[num_pages, page_size, index_head_dim]``;
        ``slot_mapping_tensor`` gives the flattened ``page*page_size + offset``
        slot for each token, identical to the MLA latent's slot mapping. A plain
        indexed scatter is enough here -- the indexer is not the throughput
        bottleneck and this keeps the write dtype-agnostic and kernel-free.
        """
        cache = self.segment.index_k_cache[layer_idx]
        page_size = cache.shape[1]
        cache[slot_mapping_tensor // page_size, slot_mapping_tensor % page_size] = (
            index_k.to(cache.dtype))

    def store_index_k_fp8(
        self,
        layer_idx: int,
        index_k: torch.Tensor,
        slot_mapping_tensor: torch.Tensor,
        use_ue8m0: bool = False,
    ):
        """Quantize + write the indexer key into the paged FP8 index cache.

        Companion to :meth:`store_index_k` for the DSA FP8 scoring path: writes
        ``index_k`` ``[num_tokens, index_head_dim]`` into the 132-byte
        block-contiguous paged FP8 index cache that ``fp8_paged_mqa_logits``
        reads. ``use_ue8m0`` rounds the per-token scale to a power of two (set
        by the caller from the checkpoint's ``scale_fmt``).
        """
        from gllm import _custom_ops as ops

        cache = self.segment.index_k_fp8_cache[layer_idx]
        ops.store_index_k_fp8(
            index_k,
            cache,
            slot_mapping_tensor,
            self.segment.page_size,
            self.segment.index_head_dim,
            use_ue8m0=use_ue8m0,
        )

    def batch_store(
        self,
        layer_idx: int,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        slot_mapping_tensor: torch.Tensor,
    ):
        from gllm import _custom_ops as ops

        ops.reshape_and_cache_flash(
            k_cache,
            v_cache,
            self.segment.k_cache[layer_idx],
            self.segment.v_cache[layer_idx],
            slot_mapping_tensor,
        )

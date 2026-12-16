"""Qwen4 QSA backend: grouped block-sparse attention over paged K/V.

QSA selects whole micro-blocks (``ratio`` tokens) and appends the open block's
causal tail. FlashInfer's QToken-KvBlock-Sparse kernel attends a group of a
request's query rows over the union of their selected blocks, reading each
block once per group. The per-row Triton kernel in ``paged_sparse`` remains the
portable path (other GPUs/dtypes, and forwards prepared without metadata).
"""

import warnings
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch
import triton
from logger import logger

from gllm.layers.attention.paged_sparse import (
    _zero_open_block_tails,
    fp8_prefill_staging_pages,
    paged_sparse_attention,
    selection_extent,
    stage_prefill_fp8_kv,
)
from gllm.layers.attention.sparse.base import ShapePlanCache, SparseAttentionBackend

try:
    from flashinfer.attention.prims_ts import (
        QTokenKvBlockSparsePagedTSWrapper,
        get_q_token_kv_block_sparse_workspace_size,
        make_q_token_kv_block_sparse_qo_indptr,
    )

    warnings.filterwarnings("ignore", message=".*experimental FlashInfer API.*")
except ImportError:  # FlashInfer without the block-sparse kernels
    QTokenKvBlockSparsePagedTSWrapper = None

# Query rows of one request that share a block-sparse tile.
BLOCK_SPARSE_GROUP = 8


def block_sparse_supported(dtype, device, *, heads, kv_heads, dim, page_size, ratio, count):
    """Whether the grouped block-sparse kernel covers this geometry here."""
    return (
        QTokenKvBlockSparsePagedTSWrapper is not None
        and torch.device(device).type == "cuda"
        and torch.cuda.get_device_capability(device)[0] == 10
        and dtype == torch.bfloat16
        and dim in (64, 128, 256)
        and ratio in (4, 8, 16, 32, 64, 128)
        and page_size % ratio == 0
        and count <= 512
        and BLOCK_SPARSE_GROUP * (heads // kv_heads) <= 128
    )


class BlockSparsePlan:
    """Request layout, selection width and workspace of block-sparse runs.

    Every layer of a forward runs the same plan on its own query and K/V,
    which share shapes and strides. ``uniform=(requests, rows_each)`` plans a
    decode / speculative-verify batch whose layout follows from its shape, so
    the plan also serves CUDA-graph replays; a ragged plan follows
    ``query_start_cpu`` and is rebuilt when the layout changes.
    """

    def __init__(self):
        self.wrapper = QTokenKvBlockSparsePagedTSWrapper()
        self.key = None
        self.workspace = None
        self.qo_indptr = None
        self.seq_lens = None
        self.rows = 0
        # Set once a graph captured this plan: its addresses must then stay.
        self.captured = False
        self.kept_states = []
        # Rows past the routes are padding: zero them instead of leaving them
        # unwritten (set for plans whose routes cover only part of the rows).
        self.zero_padding = False

    def prepare(
        self,
        query_start_cpu,
        seq_lens,
        *,
        heads,
        kv_heads,
        dim,
        ratio,
        page_size,
        count,
        max_context,
        table_cols,
        device,
        kv_dtype=torch.bfloat16,
        uniform=None,
        routes=None,
    ):
        """``routes=(qo_indptr, rows)`` plans a fixed route capacity over
        ``rows`` query rows; the caller rewrites the device ``qo_indptr``
        (padded with empty routes) before each run."""
        max_kv = min(max_context, table_cols * page_size)
        if routes is not None:
            layout = ("routes", routes[0].data_ptr(), routes[0].numel(), routes[1])
        else:
            layout = uniform if uniform is not None else query_start_cpu.numpy().tobytes()
        key = (heads, kv_heads, dim, ratio, page_size, count, max_kv, layout, kv_dtype)
        # Sequence lengths stay on the device: a chained speculative step only
        # knows them there, and the host copy may lag the accepted tokens.
        self.seq_lens = seq_lens
        if key == self.key:
            return self
        if self.captured:
            raise RuntimeError("a captured block-sparse plan cannot be re-planned")
        if routes is not None:
            group = BLOCK_SPARSE_GROUP
            self.qo_indptr, rows = routes
            self.zero_padding = True
        elif uniform is not None:
            requests, group = uniform
            rows = requests * group
            self.qo_indptr = torch.arange(0, rows + 1, group, device=device, dtype=torch.int32)
        else:
            group = BLOCK_SPARSE_GROUP
            rows = int(query_start_cpu[-1])
            qo_indptr = make_q_token_kv_block_sparse_qo_indptr(
                query_start_cpu.to(torch.int32), rows, group_size=group, device="cpu"
            )
            self.qo_indptr = qo_indptr.pin_memory().to(device, non_blocking=True)
        # Workspace size depends only on shapes, so placeholders stand in.
        # The kernel reads FP8 K/V only with an FP8 query.
        q_dtype = kv_dtype if kv_dtype == torch.float8_e4m3fn else torch.bfloat16
        placeholder_q = torch.empty((1, 1, 1), dtype=q_dtype, device=device).expand(
            rows, heads, dim
        )
        placeholder_k = torch.empty((1, kv_heads, page_size, dim), dtype=kv_dtype, device=device)
        placeholder_table = torch.empty((1, 1), dtype=torch.int32, device=device).expand(
            seq_lens.shape[0], triton.cdiv(max_kv, page_size)
        )
        size = get_q_token_kv_block_sparse_workspace_size(
            placeholder_q,
            placeholder_k,
            placeholder_table,
            block_topk=count,
            max_seq_len_kv=max_kv,
            qo_indptr=self.qo_indptr,
            group_size=group,
            kv_block_size=ratio,
            split_kv=False,
            out_dtype=torch.bfloat16,
        )
        if self.workspace is None or self.workspace.numel() < size:
            self.workspace = torch.zeros(
                max(size, 2 * (0 if self.workspace is None else self.workspace.numel())),
                dtype=torch.uint8,
                device=device,
            )
        self.wrapper.plan(
            self.qo_indptr.numel() - 1,
            heads,
            kv_heads,
            dim,
            ratio,
            page_size,
            count,
            max_kv,
            device=device,
            workspace_buffer=self.workspace,
            group_size=group,
            packed_query=True,
            split_kv=False,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
            out_dtype=torch.bfloat16,
        )
        self.rows = rows
        self.key = key
        return self

    @property
    def ready_for_capture(self):
        """Whether an eager run bound this plan's tensors, so a captured run
        replays that state instead of preparing it on the host."""
        return self.key is not None and self.wrapper._prepared_plan is not None


def all_layer_view(cache, layer):
    """View one layer's ``[pages, page, heads, dim]`` slice of a page-major
    cache as rows of every layer's pages: page ``p`` of this layer is row
    ``p * rows_per_entry + layer``. Returns ``(view, rows_per_entry)``, or
    ``(None, 1)`` when entries are not whole multiples of a layer page."""
    pages, page, heads, dim = cache.shape
    row = page * heads * dim
    if cache.stride()[1:] != (heads * dim, dim, 1) or cache.stride(0) % row:
        return None, 1
    rows_per_entry = cache.stride(0) // row
    base = cache.storage_offset() - layer * row
    if base < 0:
        return None, 1
    available = cache.untyped_storage().nbytes() // cache.element_size() - base
    view = cache.as_strided(
        (min(pages * rows_per_entry, available // row), page, heads, dim),
        (row, heads * dim, dim, 1),
        base,
    )
    return view, rows_per_entry


def block_sparse_attention(
    query,
    keys,
    values,
    table,
    block_ids,
    requests,
    positions,
    plan,
    *,
    page_size,
    ratio,
    scale,
    layer,
    memo=None,
    k_scale=1.0,
    v_scale=1.0,
):
    """Attend each group of a request's rows over the union of their selected
    blocks plus the open block's causal tail. Rows beyond the plan (graph
    padding) produce zeros. ``float8_e4m3fn`` K/V hold each value divided by
    ``k_scale`` / ``v_scale``; the kernel then also reads the query in FP8.

    ``layer`` is the slice index of ``keys``/``values`` in their page-major
    cache. The kernel binds K/V storage when a plan first runs, so every layer
    passes the same all-layer view with remapped page ids; per-layer views
    would rebuild the run state on the host for every layer.

    ``memo``, a dict shared by one forward's layers, keeps the layer-
    independent page-table and position conversions to one launch."""
    # The kernel loads whole blocks: unwritten slots of the open block must
    # hold finite values, and arena pages may carry any bytes.
    fp8 = keys.dtype == torch.float8_e4m3fn
    _zero_open_block_tails[(plan.seq_lens.shape[0],)](
        keys.view(torch.uint8) if fp8 else keys,
        values.view(torch.uint8) if fp8 else values,
        table,
        plan.seq_lens,
        *keys.stride()[:3],
        *values.stride()[:3],
        table.stride(0),
        page_size,
        ratio,
        keys.shape[2],
        keys.shape[3],
    )
    rows = plan.rows
    output = (
        torch.empty_like(query)
        if rows == query.shape[0] and not plan.zero_padding
        else torch.zeros_like(query)
    )
    all_keys, rows_per_entry = all_layer_view(keys, layer)
    all_values, value_rows = all_layer_view(values, layer)
    if all_keys is None or all_values is None or rows_per_entry != value_rows:
        all_keys, all_values, rows_per_entry = keys, values, 1
    elif all_keys.shape[0] != all_values.shape[0]:
        # The V bank starts later in the entry, so less storage follows it;
        # the kernel needs equal shapes and no live page is past either end.
        common = min(all_keys.shape[0], all_values.shape[0])
        all_keys, all_values = all_keys[:common], all_values[:common]
    memo = {} if memo is None else memo
    if rows_per_entry == 1:
        layer_table = table
    else:
        key = ("tables", table.data_ptr(), tuple(table.shape), rows_per_entry)
        tables = memo.get(key)
        if tables is None:
            # Every layer's entry-row ids in one launch; layers index a slice.
            layers = min(rows_per_entry, memo.get("layers") or rows_per_entry)
            offsets = torch.arange(layers, device=table.device, dtype=table.dtype)
            tables = memo[key] = table[None] * rows_per_entry + offsets[:, None, None]
        layer_table = (
            tables[layer] if layer < tables.shape[0] else table * rows_per_entry + layer
        )
    key = ("positions", positions.data_ptr(), rows)
    row_positions = memo.get(key)
    if row_positions is None:
        row_positions = memo[key] = positions[:rows].to(torch.int32)
    if fp8:
        # FP8 K/V take an FP8 query, at unit scale (beyond 448 saturates).
        query = query[:rows].clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    plan.wrapper.run(
        query[:rows].contiguous(),
        (all_keys.permute(0, 2, 1, 3), all_values.permute(0, 2, 1, 3)),
        layer_table,
        block_ids[:rows],
        requests[:rows],
        row_positions,
        qo_indptr=plan.qo_indptr,
        sm_scale=scale * k_scale,
        v_scale=v_scale,
        out=output[:rows],
    )
    if plan.captured:
        # Keep every run state a captured graph may have recorded alive, even
        # if a later eager run with a different tensor layout rebinds it.
        state = plan.wrapper._prepared_plan
        if not any(kept is state for kept in plan.kept_states):
            plan.kept_states.append(state)
    return output


@dataclass
class QsaForwardMetadata:
    """One forward's QSA decisions, shared by every QSA layer.

    ``plan`` is the block-sparse plan, or ``None`` for the per-row kernel.
    ``search_context`` bounds the selection scan (``None``: full width, as
    graphs require); with a plan, selection returns block ids.
    ``prefill_layout`` is ``(query_start_loc, max_query_len)`` of a ragged
    batch, letting index scoring share key loads within a request.
    A ragged plan is prepared on the host when a layer first reads it, so a
    forward replayed from a mixed-step graph does not pay for it.
    """

    _plan: Optional[BlockSparsePlan]
    search_context: Optional[int]
    prefill_layout: Optional[tuple] = None
    prefill_num_warps: int = 4
    direct_prefix: bool = False
    staging_layout: Optional[tuple[torch.Tensor, int]] = None
    memo: dict = field(default_factory=dict, repr=False)
    _prepare: Optional[Callable[[], BlockSparsePlan]] = field(default=None, repr=False)

    @property
    def plan(self) -> Optional[BlockSparsePlan]:
        if self._prepare is not None:
            self._plan, self._prepare = self._prepare(), None
        return self._plan


class QsaSparseAttentionBackend(SparseAttentionBackend):
    """Batch layout and kernel choice for Qwen4 QSA layers."""

    name = "qsa"

    def __init__(
        self, *, heads, kv_heads, dim, ratio, budget, max_context, dtype, device=None,
        kv_dtype=torch.bfloat16,
    ):
        self.heads = heads
        self.kv_heads = kv_heads
        self.dim = dim
        self.ratio = ratio
        self.budget = budget
        self.count = budget // ratio
        # Number of QSA layers sharing the cache (set by the model): bounds
        # the per-forward page-table conversions.
        self.layers = None
        self.max_context = max_context
        self.dtype = dtype
        self.kv_dtype = kv_dtype
        self.device = torch.device("cuda", torch.cuda.current_device()) if device is None else device
        self._tune_sm80_prefill = (
            self.device.type == "cuda"
            and torch.version.cuda is not None
            and dtype == torch.bfloat16
            and dim == 256
            and heads == 8 * kv_heads
            and torch.cuda.get_device_capability(self.device) == (8, 0)
        )
        self._supported = {}
        self._uniform = ShapePlanCache(BlockSparsePlan, lambda plan: plan.ready_for_capture)
        self._ragged = None
        self._graph_plans = {}
        self._fallback_shapes = set()

    @property
    def verify_direct_prefix_budget(self) -> int:
        """Largest whole prefix served by the SM80 direct verify graph."""
        return self.count * self.ratio if self._tune_sm80_prefill else 0

    def supported(self, page_size):
        if page_size not in self._supported:
            self._supported[page_size] = torch.cuda.is_available() and block_sparse_supported(
                self.dtype,
                self.device,
                heads=self.heads,
                kv_heads=self.kv_heads,
                dim=self.dim,
                page_size=page_size,
                ratio=self.ratio,
                count=self.count,
            )
        return self._supported[page_size]

    def _plan_args(self, input_data, page_size, search_context):
        # The plan's block count must equal the selection width, which
        # shrinks with the scanned context of short batches.
        _, count = selection_extent(
            self.max_context,
            search_context,
            page_size=page_size,
            ratio=self.ratio,
            budget=self.budget,
        )
        return dict(
            heads=self.heads,
            kv_heads=self.kv_heads,
            dim=self.dim,
            ratio=self.ratio,
            page_size=page_size,
            count=count,
            max_context=self.max_context,
            table_cols=input_data.block_table.shape[1],
            device=self.device,
            kv_dtype=self.kv_dtype,
        )

    def prepare_metadata(self, input_data, plan):
        segment = getattr(input_data.memory_manager, "segment", None)
        if segment is None:
            return None
        if getattr(input_data, "qsa_verify_direct_prefix", False):
            return QsaForwardMetadata(None, None, direct_prefix=True)
        page_size = segment.page_size
        capturing = torch.cuda.is_current_stream_capturing()
        search_context = (
            None if capturing or getattr(input_data, "full_width_selection", False)
            else input_data.block_table_cols * page_size
        )
        lens = plan.query_lens
        if not lens:
            return QsaForwardMetadata(None, search_context)
        requests, rows_each = len(lens), max(lens)
        uniform = rows_each <= BLOCK_SPARSE_GROUP and requests * rows_each == sum(lens)
        starts = None
        if not capturing and not uniform:
            starts = np.zeros(requests + 1, dtype=np.int32)
            np.cumsum(lens, out=starts[1:])
            layout = (
                torch.from_numpy(starts).pin_memory().to(self.device, non_blocking=True),
                rows_each,
            )
        if not self.supported(page_size):
            # Two warps reduce the cost of the 64-token tile on SM80
            # when a BF16 prefill has enough rows to run without split-K.
            tuned_prefill = (
                self._tune_sm80_prefill and not capturing and plan.num_decodes < requests
            )
            direct_prefix = False
            if tuned_prefill and sum(lens) * self.kv_heads > 128:
                context, _ = selection_extent(
                    self.max_context, search_context,
                    page_size=page_size, ratio=self.ratio, budget=self.budget,
                )
                direct_prefix = context <= self.budget
            staging_layout = None
            if (
                tuned_prefill and not direct_prefix and rows_each >= 4096
                and self.kv_dtype == torch.float8_e4m3fn
            ):
                # The startup profile scans the full selection width, but only
                # the pages held by the current requests need staging.
                offsets = np.zeros(requests + 1, dtype=np.int32)
                np.cumsum(input_data.row_pages_cpu, out=offsets[1:])
                pages = int(offsets[-1])
                if 0 < pages <= fp8_prefill_staging_pages(page_size, self.kv_heads, self.dim):
                    staging_layout = (
                        torch.from_numpy(offsets).pin_memory().to(self.device, non_blocking=True),
                        pages,
                    )
            return QsaForwardMetadata(
                None, search_context, None if starts is None else layout,
                prefill_num_warps=2 if tuned_prefill else 4,
                direct_prefix=direct_prefix,
                staging_layout=staging_layout,
            )
        seq_lens = input_data.seq_lens[:requests]
        if uniform:
            # Decode / verify: plans are per shape and replayed by graphs.
            # Selection scans the full width so an eager warmup binds exactly
            # the plan a capture of the same shape replays.
            key = (requests, rows_each)
            block_plan = self._uniform.get(key, capturing=capturing)
            if block_plan is None:
                if capturing and key not in self._fallback_shapes:
                    self._fallback_shapes.add(key)
                    logger.info(
                        "QSA graph for %d requests x %d rows uses the per-row kernel "
                        "(no eager run prepared its block-sparse plan)", *key,
                    )
                return QsaForwardMetadata(None, search_context)
            if capturing:
                block_plan.captured = True
            block_plan.prepare(
                None, seq_lens, uniform=key, **self._plan_args(input_data, page_size, None)
            )
            return QsaForwardMetadata(block_plan, None)
        if capturing:
            return QsaForwardMetadata(None, search_context)
        if self._ragged is None:
            self._ragged = BlockSparsePlan()
        plan_args = self._plan_args(input_data, page_size, search_context)
        ragged = self._ragged
        return QsaForwardMetadata(
            None, search_context, layout,
            _prepare=lambda: ragged.prepare(torch.from_numpy(starts), seq_lens, **plan_args),
        )

    def graph_metadata(self, input_data, sequences, bucket, page_size):
        """Metadata of a captured mixed bucket (``runtime.mixed_graph``):
        full-width selection, request-tiled scoring over the padded sequence
        rows, and a block-sparse plan over the bucket's route capacity."""
        layout = (sequences.cu, bucket)
        if not self.supported(page_size):
            return QsaForwardMetadata(None, None, layout)
        plan = self._graph_plans.get(bucket)
        if plan is None:
            plan = self._graph_plans[bucket] = BlockSparsePlan()
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            if not plan.ready_for_capture:
                raise RuntimeError("QSA graph plan was not prepared by a warmup run")
            plan.captured = True
        plan.prepare(
            None, sequences.seq_lens, routes=(sequences.routes, bucket),
            **self._plan_args(input_data, page_size, None),
        )
        return QsaForwardMetadata(plan, None, layout)

    def search_context(self, metadata, input_data, page_size):
        if metadata is not None:
            return metadata.search_context
        if torch.cuda.is_current_stream_capturing() or getattr(
            input_data, "full_width_selection", False
        ):
            return None
        return input_data.block_table_cols * page_size

    def attend(
        self, metadata, query, keys, values, table, selected, requests, positions, *, page_size, scale, layer,
        k_scale=1.0, v_scale=1.0,
    ):
        if metadata is None or metadata.plan is None:
            # The fused FP8 reader uses four warps for K/V unpacking.
            prefill_warps = 4
            staged_page_offsets = None
            if metadata is not None and keys.dtype != torch.float8_e4m3fn:
                prefill_warps = metadata.prefill_num_warps
            elif metadata is not None and metadata.staging_layout is not None:
                offsets, pages = metadata.staging_layout
                staging = stage_prefill_fp8_kv(keys, values, table, offsets, pages)
                if staging is not None:
                    keys, values = staging
                    prefill_warps = metadata.prefill_num_warps
                    staged_page_offsets = offsets
            return paged_sparse_attention(
                query, keys, values, table, selected, requests, page_size=page_size, scale=scale,
                prefill_num_warps=prefill_warps,
                causal_positions=positions if metadata is not None and metadata.direct_prefix else None,
                k_scale=k_scale, v_scale=v_scale,
                staged_page_offsets=staged_page_offsets,
            )
        return block_sparse_attention(
            query,
            keys,
            values,
            table,
            selected,
            requests,
            positions,
            metadata.plan,
            page_size=page_size,
            ratio=self.ratio,
            scale=scale,
            layer=layer,
            memo=self._memo(metadata),
            k_scale=k_scale,
            v_scale=v_scale,
        )

    def _memo(self, metadata):
        metadata.memo.setdefault("layers", self.layers)
        return metadata.memo

# Resolve weights loading for TP

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Callable, Optional

import torch

from gllm.distributed.parallel_state import (
    get_tp_rank,
    get_tp_size,
    is_use_ep,
    resolve_ep_expert_idx,
)


def copy_qkv_proj(dst_qkv, src_q, src_k, src_v, num_heads, num_kv_heads, head_dim):
    dst_qkv[: num_heads * head_dim] = src_q[
        get_tp_rank()
        * num_heads
        * head_dim : (get_tp_rank() + 1)
        * num_heads
        * head_dim
    ]
    dst_qkv[num_heads * head_dim : (num_heads + num_kv_heads) * head_dim] = src_k[
        get_tp_rank()
        * num_kv_heads
        * head_dim : (get_tp_rank() + 1)
        * num_kv_heads
        * head_dim
    ]
    dst_qkv[(num_heads + num_kv_heads) * head_dim :] = src_v[
        get_tp_rank()
        * num_kv_heads
        * head_dim : (get_tp_rank() + 1)
        * num_kv_heads
        * head_dim
    ]


def copy_qkv_proj_gqa(
    dst_qkv,
    src_q,
    src_k,
    src_v,
    num_q_rows_per_rank: int,
    num_kv_heads_per_rank: int,
    num_kv_head_replicas: int,
    head_dim_or_blocks: int,
):
    """TP-rank-local copy of [Q | K | V] into ``dst_qkv``, with GQA-aware
    broadcasting for ``num_kv_head_replicas > 1``.

    When ``TP > total_num_kv_heads`` (the QKVParallelLinear layout used by
    Qwen3.5-MoE with TP=4 + 2 kv heads), each kv head is replicated across
    ``num_kv_head_replicas`` adjacent TP ranks. The checkpoint stores the
    un-replicated tensor, so we map this rank back to its physical kv head
    via ``tp_rank // num_kv_head_replicas`` and slice from there.

    Args:
        dst_qkv: this rank's fused ``qkv_proj.weight`` (or
            ``weight_scale_inv``) parameter; shape ``[Q_p + K_p + V_p, ...]``
            for the leading dim.
        src_q, src_k, src_v: checkpoint tensors for ``q_proj`` / ``k_proj``
            / ``v_proj`` (un-replicated).
        num_q_rows_per_rank: per-rank q-row count. With ``attn_output_gate``
            this is ``num_heads_per_rank * 2``.
        num_kv_heads_per_rank: per-rank kv-head count, i.e.
            ``max(1, total_kv // tp)``.
        num_kv_head_replicas: how many TP ranks share the same kv head,
            ``tp // total_kv`` (1 when no replication).
        head_dim_or_blocks: ``head_dim`` for the weight tensor, or
            ``head_dim // block_n`` for the FP8 ``weight_scale_inv`` tensor
            (which has one row per ``block_n`` output rows of the weight).
    """
    tp_rank = get_tp_rank()
    q_chunk = num_q_rows_per_rank * head_dim_or_blocks
    dst_qkv[:q_chunk] = src_q[tp_rank * q_chunk : (tp_rank + 1) * q_chunk]
    kv_chunk = num_kv_heads_per_rank * head_dim_or_blocks
    kv_offset = (tp_rank // max(num_kv_head_replicas, 1)) * kv_chunk
    dst_qkv[q_chunk : q_chunk + kv_chunk] = src_k[
        kv_offset : kv_offset + kv_chunk
    ]
    dst_qkv[q_chunk + kv_chunk :] = src_v[
        kv_offset : kv_offset + kv_chunk
    ]


def copy_qkv_a_proj(dst, q_a_proj, kv_a_proj_with_mqa):
    size_partition = q_a_proj.shape[0]
    dst[:size_partition] = q_a_proj
    dst[size_partition:] = kv_a_proj_with_mqa


def copy_gate_up_proj(dst, src_gate, src_up, partition_tp=True):
    size_partition = dst.shape[0] // 2
    if partition_tp:
        dst[:size_partition] = src_gate[
            get_tp_rank() * size_partition : (get_tp_rank() + 1) * size_partition
        ]
        dst[size_partition:] = src_up[
            get_tp_rank() * size_partition : (get_tp_rank() + 1) * size_partition
        ]
    else:
        dst[:size_partition] = src_gate
        dst[size_partition:] = src_up


def copy_single_proj_dim1(dst, src, partition_tp=True):
    # partition on column
    if partition_tp:
        size_partition = dst.shape[1]
        dst.copy_(
            src[
                :, get_tp_rank() * size_partition : (get_tp_rank() + 1) * size_partition
            ]
        )
    else:
        dst.copy_(src)


def copy_single_proj_dim0(dst, src):
    # partition on row
    size_partition = dst.shape[0]
    dst.copy_(
        src[get_tp_rank() * size_partition : (get_tp_rank() + 1) * size_partition]
    )
    

def _checkpoint_key_candidates(k):
    """Ordered checkpoint-key candidates for a model-parameter key ``k``.

    A single place that bridges the naming gaps between gLLM's parameter names
    and the various checkpoint layouts we load, so that
    :func:`get_tensor_from_dict` and :func:`has_tensor_in_dict` can never drift:

    * ``model.language_model.`` / ``model.visual.`` — the Qwen-VL wrappers embed
      their language / vision sub-trees under a shared ``model.`` root, so a
      backbone lookup of ``model.<x>`` maps to ``model.language_model.<x>``.
    * ``language_model.`` prefix — Kimi-K2.5 reuses a standalone DeepSeek
      backbone (params named ``model.<x>`` / ``lm_head.<x>``) but namespaces the
      whole language checkpoint under ``language_model.`` and hands the LM the
      *full* multimodal view. Prepending ``language_model.`` recovers the key
      without the caller having to pre-strip the prefix.

    Candidates are matched first-hit in order, so the plain key wins for pure
    text checkpoints and the existing Qwen-VL rewrites are unchanged; the
    ``language_model.``-prefixed form is only reached when nothing else matches.
    """
    return (
        k,
        k.replace('model', 'model.language_model'),
        k.replace('visual', 'model.visual'),
        f"language_model.{k}",
    )


def get_tensor_from_dict(weights, k):
    for cand in _checkpoint_key_candidates(k):
        if cand in weights:
            return weights[cand]
    raise KeyError(
        f"Fail to extract {k!r} from weights (tried candidates "
        f"{list(_checkpoint_key_candidates(k))})"
    )


def has_tensor_in_dict(weights, k) -> bool:
    """Non-raising existence check mirroring :func:`get_tensor_from_dict`.

    Used to probe which MoE checkpoint layout a key is stored in (per-expert
    vs stacked) without triggering the verbose KeyError path.
    """
    return any(cand in weights for cand in _checkpoint_key_candidates(k))


# ---------------------------------------------------------------------------
# MoE expert-weight loaders
# ---------------------------------------------------------------------------
#
# Two checkpoint layouts are supported:
#
#   * "per-expert" — every expert is stored as a separate tensor in the
#     checkpoint, e.g. ``layers.0.mlp.experts.{i}.gate_proj.weight`` for
#     ``i in [0, num_experts)``. Used by Qwen2/3-MoE, DeepSeek-V2/V3, and
#     Mixtral (Mixtral uses ``w1``/``w2``/``w3`` instead of
#     ``gate_proj``/``down_proj``/``up_proj``).
#
#   * "stacked" — all experts are pre-stacked into one tensor in the
#     checkpoint, e.g. shape ``(E, H, 2I)`` for gate_up and ``(E, I, H)`` for
#     down. Used by Qwen3-VL-MoE's ``gate_up_proj`` / ``down_proj``.
#
# For the per-expert layout the source tensors live in different mmap'd
# offsets so loading the fused MoE weight inherently requires ``num_experts``
# small CPU->GPU copies per layer. The Python+CUDA per-call overhead
# (typically ~3-5 ms each) dominates load time when ``num_experts`` is large
# (Qwen3-30B-A3B has 128 experts x 48 layers => >12k copies). PyTorch
# releases the GIL during ``.copy_()``, so a small ThreadPool lets multiple
# H2D transfers be in-flight on the PCIe bus simultaneously and cuts the
# load-weights phase by ~25-30x on Qwen3-30B-A3B with TP=4.
#
# For the stacked layout, the EP-off + TP>1 path can collapse the per-expert
# loop into ``O(1)`` bulk slice + permute + H2D copies, which is even faster
# than threading because there is no per-call overhead at all. EP-on (each
# rank owns a subset of experts) still needs a per-expert loop, so we thread
# that path too.

_MOE_LOAD_MAX_WORKERS = 8


@contextmanager
def moe_expert_load_pool(num_experts: int):
    """Context-managed ThreadPool for parallelizing per-expert MoE H2D copies.

    Usage::

        with moe_expert_load_pool(num_experts) as pool:
            for k, v in parameters.items():
                ...
                if k.find("w13_weight") != -1:
                    load_fused_w13_per_expert(v.data, weights, ..., pool=pool)

    Sized as ``min(_MOE_LOAD_MAX_WORKERS, num_experts)``. Empirically 8
    threads is enough to saturate PCIe Gen4 with bf16 expert tensors; beyond
    that the GIL contention starts to hurt.
    """
    pool = ThreadPoolExecutor(
        max_workers=min(_MOE_LOAD_MAX_WORKERS, max(1, num_experts)),
        thread_name_prefix="moe-load",
    )
    try:
        yield pool
    finally:
        pool.shutdown(wait=True)


def iter_experts(num_experts: int, body: Callable[[int], None],
                 pool: Optional[ThreadPoolExecutor]):
    """Run ``body(expert_idx)`` for every expert, optionally in parallel."""
    if pool is None:
        for i in range(num_experts):
            body(i)
    else:
        # ``list(...)`` forces materialization so exceptions surface here.
        list(pool.map(body, range(num_experts)))


def load_fused_w13_per_expert(
    dst,
    weights,
    key_for_gate: Callable[[int], str],
    key_for_up: Callable[[int], str],
    expert_map,
    num_experts: int,
    pool: Optional[ThreadPoolExecutor] = None,
):
    """Load the fused ``w13_weight`` (gate ++ up) MoE parameter from a
    per-expert checkpoint.

    Args:
        dst: GPU param tensor of shape
            ``(local_num_experts, 2 * inter_per_partition, hidden)``.
        weights: dict of source CPU tensors.
        key_for_gate: ``expert_idx -> source key`` for the gate projection.
        key_for_up: ``expert_idx -> source key`` for the up projection.
        expert_map: EP expert map (``None`` when EP is disabled).
        num_experts: global expert count.
        pool: optional pool from :func:`moe_expert_load_pool`. When provided
            the per-expert copies run concurrently; otherwise they run
            serially.

    The per-expert checkpoint keys are looked up via
    :func:`get_tensor_from_dict` so callers that own a top-level wrapper
    (e.g. ``model.language_model.layers.X.mlp.experts.Y.gate_proj.weight``)
    don't need to pre-rewrite the key path -- the lookup automatically
    falls back through the ``language_model.`` and ``visual.`` alternates.
    """
    partition_tp = not is_use_ep()

    def _one(expert_idx: int):
        local_expert_idx = resolve_ep_expert_idx(expert_idx, expert_map)
        if local_expert_idx == -1:
            return
        copy_gate_up_proj(
            dst[local_expert_idx],
            get_tensor_from_dict(weights, key_for_gate(expert_idx)),
            get_tensor_from_dict(weights, key_for_up(expert_idx)),
            partition_tp,
        )

    iter_experts(num_experts, _one, pool)


def load_w2_per_expert(
    dst,
    weights,
    key_for_down: Callable[[int], str],
    expert_map,
    num_experts: int,
    pool: Optional[ThreadPoolExecutor] = None,
):
    """Load the ``w2_weight`` (down) MoE parameter from a per-expert
    checkpoint.

    See :func:`load_fused_w13_per_expert` for argument semantics; ``dst`` has
    shape ``(local_num_experts, hidden, inter_per_partition)`` here.
    """
    partition_tp = not is_use_ep()

    def _one(expert_idx: int):
        local_expert_idx = resolve_ep_expert_idx(expert_idx, expert_map)
        if local_expert_idx == -1:
            return
        copy_single_proj_dim1(
            dst[local_expert_idx],
            get_tensor_from_dict(weights, key_for_down(expert_idx)),
            partition_tp,
        )

    iter_experts(num_experts, _one, pool)


def load_fused_w13_stacked(
    dst,
    w13_weight,
    expert_map,
    num_experts: int,
    pool: Optional[ThreadPoolExecutor] = None,
):
    """Load the fused ``w13_weight`` MoE parameter from a stacked checkpoint.

    Checkpoint layout: ``(E, H, 2I)`` where gate and up are concatenated
    along the last dim. Target layout: ``(local_E, 2 * I_p, H)``.

    EP-off + TP>1 fast path: replaces the per-expert Python loop with two
    bulk slice + permute + H2D copies (one for the gate half, one for the
    up half). The per-expert slicing path took ~4m23s for Qwen3-VL-30B-A3B
    because each ``w13_weight[e][:, slice]`` view is doubly non-contiguous
    after ``.permute(1, 0)``.

    EP-on (or TP==1) slow path: per-expert loop, optionally threaded.
    """
    if not is_use_ep() and get_tp_size() > 1:
        inter = w13_weight.shape[-1] // 2
        size_p = inter // get_tp_size()
        tp_rank = get_tp_rank()
        dst[:, :size_p, :].copy_(
            w13_weight[
                :, :, tp_rank * size_p : (tp_rank + 1) * size_p
            ].permute(0, 2, 1)
        )
        dst[:, size_p:, :].copy_(
            w13_weight[
                :,
                :,
                inter + tp_rank * size_p : inter + (tp_rank + 1) * size_p,
            ].permute(0, 2, 1)
        )
        return

    def _one(expert_idx: int):
        local_expert_idx = resolve_ep_expert_idx(expert_idx, expert_map)
        if local_expert_idx == -1:
            return
        # w13_weight[expert_idx]: (H, 2I) -> dst slot: (2 * I_p, H)
        # When EP is on every rank owns the full intermediate dim (I_p = I),
        # so we just need a permute, no further slicing.
        dst[local_expert_idx].copy_(w13_weight[expert_idx].permute(1, 0))

    iter_experts(num_experts, _one, pool)


def load_w2_stacked(
    dst,
    w2_weight,
    expert_map,
    num_experts: int,
    pool: Optional[ThreadPoolExecutor] = None,
):
    """Load the ``w2_weight`` MoE parameter from a stacked checkpoint.

    Checkpoint layout: ``(E, I, H)``. Target layout:
    ``(local_E, H, I_p)``. EP-off + TP>1 is collapsed into one bulk slice +
    permute + H2D copy. EP-on falls back to a per-expert loop (optionally
    threaded via ``pool``).
    """
    if not is_use_ep() and get_tp_size() > 1:
        inter = w2_weight.shape[1]
        size_p = inter // get_tp_size()
        tp_rank = get_tp_rank()
        dst.copy_(
            w2_weight[
                :, tp_rank * size_p : (tp_rank + 1) * size_p, :
            ].permute(0, 2, 1)
        )
        return

    def _one(expert_idx: int):
        local_expert_idx = resolve_ep_expert_idx(expert_idx, expert_map)
        if local_expert_idx == -1:
            return
        dst[local_expert_idx].copy_(w2_weight[expert_idx].permute(1, 0))

    iter_experts(num_experts, _one, pool)


# ---------------------------------------------------------------------------
# Stacked layout, "natural" (out, in) convention.
#
# Some checkpoints (e.g. Qwen3.5-MoE bf16) pre-stack the experts AND store each
# projection in its natural ``(out_features, in_features)`` Linear layout --
# unlike :func:`load_fused_w13_stacked` / :func:`load_w2_stacked` above, which
# expect the transposed ``(in, out)`` convention used by Qwen3-VL-MoE. The
# natural layout already matches the target FusedMoE param shape, so no permute
# is needed -- only a TP slice along the intermediate dim.
#
#   gate_up : checkpoint ``(E, 2I, H)`` (rows [0,I)=gate, [I,2I)=up)
#             target     ``(local_E, 2 * I_p, H)``
#   down    : checkpoint ``(E, H, I)``
#             target     ``(local_E, H, I_p)``
# ---------------------------------------------------------------------------


def load_fused_w13_stacked_natural(
    dst,
    w13_weight,
    expert_map,
    num_experts: int,
    pool: Optional[ThreadPoolExecutor] = None,
):
    """Load fused ``w13_weight`` from a stacked ``(E, 2I, H)`` checkpoint.

    Gate and up are concatenated along dim 1 (rows); ``H`` is the last dim --
    already the target param layout, so TP only slices the per-half
    intermediate dim (no permute). See module note above for shapes.
    """
    if not is_use_ep() and get_tp_size() > 1:
        inter = w13_weight.shape[1] // 2  # 2I -> I
        size_p = inter // get_tp_size()
        tp_rank = get_tp_rank()
        # gate half -> dst rows [0, I_p); up half -> dst rows [I_p, 2 I_p).
        dst[:, :size_p, :].copy_(
            w13_weight[:, tp_rank * size_p : (tp_rank + 1) * size_p, :]
        )
        dst[:, size_p:, :].copy_(
            w13_weight[
                :, inter + tp_rank * size_p : inter + (tp_rank + 1) * size_p, :
            ]
        )
        return

    def _one(expert_idx: int):
        local_expert_idx = resolve_ep_expert_idx(expert_idx, expert_map)
        if local_expert_idx == -1:
            return
        # EP-on (full intermediate per rank) or TP==1: copy the slot verbatim.
        dst[local_expert_idx].copy_(w13_weight[expert_idx])

    iter_experts(num_experts, _one, pool)


def load_w2_stacked_natural(
    dst,
    w2_weight,
    expert_map,
    num_experts: int,
    pool: Optional[ThreadPoolExecutor] = None,
):
    """Load ``w2_weight`` (down) from a stacked ``(E, H, I)`` checkpoint.

    Natural ``(out=H, in=I)`` layout -> target ``(local_E, H, I_p)``;
    RowParallel slices the input dim ``I`` (last dim), no permute.
    """
    if not is_use_ep() and get_tp_size() > 1:
        inter = w2_weight.shape[2]  # I
        size_p = inter // get_tp_size()
        tp_rank = get_tp_rank()
        dst.copy_(w2_weight[:, :, tp_rank * size_p : (tp_rank + 1) * size_p])
        return

    def _one(expert_idx: int):
        local_expert_idx = resolve_ep_expert_idx(expert_idx, expert_map)
        if local_expert_idx == -1:
            return
        dst[local_expert_idx].copy_(w2_weight[expert_idx])

    iter_experts(num_experts, _one, pool)



class ShardedEmbeddingLookup:
    """Checkpoint row slices and optional TP-sharded resident GPU lookup.

    The CPU lookup is a reference path. ``load_parallel`` copies only local
    rows in bounded chunks and preserves FP8 storage plus its global scale.
    Handles are local to this object: do not share it across threads.
    """

    def __init__(self, path, tensor_keys):
        import json
        from pathlib import Path

        from safetensors import safe_open

        tensor_keys = list(tensor_keys)
        if not tensor_keys:
            raise ValueError("Embedding checkpoint parts must not be empty")
        self._handles = {}
        self._slices = []
        self._ends = []
        path = Path(path)
        index = json.loads((path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        end = 0
        for key in tensor_keys:
            filename = str(path / index[key])
            if filename not in self._handles:
                self._handles[filename] = safe_open(
                    filename, framework="pt", device="cpu"
                )
            view = self._handles[filename].get_slice(key)
            if view.get_dtype() not in {"BF16", "F8_E4M3"}:
                raise ValueError("Embedding lookup supports BF16 and globally scaled FP8 tables")
            source_dtype = torch.bfloat16 if view.get_dtype() == "BF16" else torch.float8_e4m3fn
            if self._slices and source_dtype != self.source_dtype:
                raise ValueError("Embedding checkpoint parts must have the same dtype")
            self.source_dtype = source_dtype
            shape = view.get_shape()
            if len(shape) != 2 or (self._slices and shape[1] != self.head_dim):
                raise ValueError("Inconsistent embedding checkpoint shape")
            self.head_dim = shape[1]
            end += shape[0]
            self._ends.append(end)
            self._slices.append(view)
        self.num_rows = end
        self.scale = None
        if self.source_dtype == torch.float8_e4m3fn:
            scale_key = tensor_keys[0].rsplit(".shard_", 1)[0] + ".weight_scale"
            if scale_key not in index:
                raise ValueError("FP8 embedding checkpoint is missing its global scale")
            with safe_open(str(path / index[scale_key]), framework="pt", device="cpu") as handle:
                self.scale = handle.get_tensor(scale_key)
            if self.scale.numel() != 1 or not torch.isfinite(self.scale).all() or (self.scale <= 0).any():
                raise ValueError("Invalid FP8 embedding global scale")

    def __call__(self, ids, *, device=None, dtype=None):
        import bisect

        import torch

        if ids.dtype != torch.long:
            raise ValueError("Embedding lookup IDs must be int64")
        original_shape = ids.shape
        unique, inverse = torch.unique(ids.cpu().reshape(-1), return_inverse=True)
        if unique.numel() and (unique[0] < 0 or unique[-1] >= self.num_rows):
            raise ValueError("Embedding lookup ID is outside the checkpoint table")
        rows = torch.empty(unique.numel(), self.head_dim, dtype=torch.bfloat16)
        for output_row, row in enumerate(unique.tolist()):
            shard = bisect.bisect_right(self._ends, row)
            start = self._ends[shard - 1] if shard else 0
            rows[output_row] = self._slices[shard][row - start : row - start + 1][0]
        if self.scale is not None:
            rows = rows * self.scale.to(rows.dtype)
        output = rows[inverse].reshape(*original_shape, self.head_dim)
        return output.to(
            device=ids.device if device is None else device,
            dtype=torch.bfloat16 if dtype is None else dtype,
        )

    def close(self):
        self._slices.clear()
        self._handles.clear()

    def load_parallel(self, *, device="cuda", host=False):
        """Materialize only this TP rank's rows, preserving the source dtype.

        With ``host``, the rows stay in host memory mapped for the GPU, which
        reads the looked-up rows directly; ``device`` then only places the
        scale and the lookup output.
        """
        from gllm.distributed.parallel_state import get_tp_rank, get_tp_size

        size, rank = get_tp_size(), get_tp_rank()
        rows = (self.num_rows + size - 1) // size
        start, end = rank * rows, min((rank + 1) * rows, self.num_rows)
        weight = torch.zeros(
            rows, self.head_dim, device="cpu" if host else device, dtype=self.source_dtype
        )
        shard_start = 0
        for view, shard_end in zip(self._slices, self._ends):
            lo, hi = max(start, shard_start), min(end, shard_end)
            # Bound host staging memory even for the 320-million-row PLE table.
            for chunk in range(lo, hi, 65536):
                chunk_end = min(chunk + 65536, hi)
                weight[chunk - start : chunk_end - start].copy_(
                    view[chunk - shard_start : chunk_end - shard_start]
                )
            shard_start = shard_end
        scale = None if self.scale is None else self.scale.to(device)
        if host:
            from gllm.layers.ops.host_gather import register_host_table

            return ParallelEmbeddingLookup(
                register_host_table(weight), start, end, size, scale, host=True
            )
        return ParallelEmbeddingLookup(weight, start, end, size, scale)


class ParallelEmbeddingLookup(torch.nn.Module):
    """Graph-safe row-sharded lookup with a single TP reduction.

    A ``host`` table is registered host memory that the GPU gathers from;
    it is kept off the module's buffers so moving the module leaves it there.
    """

    def __init__(self, weight, start, end, tp_size, scale=None, host=False):
        super().__init__()
        self.host = host
        if host:
            self.host_weight = weight
            self.weight = None
        else:
            self.register_buffer("weight", weight, persistent=False)
        self.register_buffer("scale", scale, persistent=False)
        self.start, self.end, self.tp_size = start, end, tp_size

    def close(self):
        if self.host:
            from gllm.layers.ops.host_gather import unregister_host_table

            unregister_host_table(self.host_weight)
            self.host_weight = None
        self.weight = None
        self.scale = None

    def forward(self, ids, *, device=None, dtype=None):
        from gllm.distributed.parallel_state import tensor_model_parallel_all_reduce

        valid = (ids >= self.start) & (ids < self.end)
        local = torch.where(valid, ids - self.start, 0).reshape(-1)
        if self.host:
            from gllm.layers.ops.host_gather import gather_host_rows

            output = gather_host_rows(
                self.host_weight, local, valid.reshape(-1), self.scale, dtype or torch.bfloat16
            ).reshape(*ids.shape, self.host_weight.shape[1])
            if self.tp_size > 1:
                output = tensor_model_parallel_all_reduce(output)
            return output
        # Byte gathering also works when PyTorch lacks float8 index_select.
        weight = self.weight
        if weight.dtype == torch.float8_e4m3fn:
            output = weight.view(torch.uint8).index_select(0, local).view(weight.dtype)
        else:
            output = weight.index_select(0, local)
        output = output.to(dtype=dtype or torch.bfloat16).reshape(*ids.shape, weight.shape[1])
        if self.scale is not None:
            output = output * self.scale.to(output.dtype)
        output = output * valid.unsqueeze(-1)
        if self.tp_size > 1:
            output = tensor_model_parallel_all_reduce(output)
        return output

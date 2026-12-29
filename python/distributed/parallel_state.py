from collections.abc import Sequence
from typing import Optional

import torch
import torch.distributed as dist
from logger import logger


def _send_tensors(output):
    """Normalize a PP payload to the tuple of tensors to send element-wise."""
    if type(output) == tuple:
        assert len(output) == 2
        return output
    return (output,)


def send_pp_data_async(output, dst):
    """Enqueue PP activations and order output-buffer reuse on this stream."""
    works = [dist.isend(tensor, dst) for tensor in _send_tensors(output)]
    # For NCCL, Work.wait() inserts a dependency on the current CUDA stream;
    # it does not CPU-synchronize in the default non-blocking-wait mode.  This
    # keeps the output buffer alive until the transport has consumed it.
    for work in works:
        work.wait()
    return works


def _recv_buffers(num_tokens, recv_hidden_states, recv_residual, has_residual):
    """Per-element receive buffers for one PP payload, in wire order."""
    buffers = [recv_hidden_states[:num_tokens]]
    if has_residual:
        buffers.append(recv_residual[:num_tokens])
    return buffers


def recv_pp_data_async(
    src, num_tokens, recv_hidden_states, recv_residual, has_residual
):
    """Enqueue a pipeline activation receive on the current CUDA stream.

    This does not make the worker thread wait for the upstream stage.  NCCL establishes the dependency on the current stream,
    so the model forward enqueued immediately afterwards consumes the received
    activation in-order.
    """
    works = [
        dist.irecv(buffer, src)
        for buffer in _recv_buffers(num_tokens, recv_hidden_states, recv_residual, has_residual)
    ]
    for work in works:
        work.wait()
    return works


def get_last_pp_stage_rank():
    """Global rank of this ``(dp, tp)`` column's last pipeline stage."""
    return get_rank() + (get_pp_size() - 1 - get_pp_rank()) * _pp_stage_size()


def send_pp_tokens_to_previous_stages(tokens):
    """Broadcast sampled GPU tokens back along the rank's PP column."""
    assert is_last_pp_rank()
    if tokens.dtype != torch.int64:
        raise TypeError("PP sampled-token feedback requires int64 tokens")
    work = dist.broadcast(
        tokens,
        src=get_last_pp_stage_rank(),
        group=get_pp_group(),
        async_op=True,
    )
    work.wait()
    return work


def recv_pp_tokens_from_last_stage(tokens):
    """Join the sampled-token broadcast and receive into ``tokens``."""
    assert not is_last_pp_rank()
    if tokens.dtype != torch.int64:
        raise TypeError("PP sampled-token feedback requires an int64 receive buffer")
    work = dist.broadcast(
        tokens,
        src=get_last_pp_stage_rank(),
        group=get_pp_group(),
        async_op=True,
    )
    work.wait()
    return work


def warmup_pp_communicators():
    """Create the pipeline's NCCL communicators before the cache is sized.

    NCCL builds a communicator, and allocates its buffers, on the first
    operation that needs it: a 2-rank one per adjacent stage pair for the
    activation send/recv and one per PP column for the token broadcast.
    Created after the cache arena has taken the free memory, they fail with
    out-of-memory, so run each operation once while memory is still free.
    """
    if get_pp_size() <= 1:
        return
    buf = torch.zeros(1, dtype=torch.int64, device="cuda")
    # Stage k joins the (k-1, k) pair before opening (k, k+1): a chain, so
    # the blocking communicator setups cannot wait on each other in a cycle.
    if not is_first_pp_rank():
        dist.irecv(buf, get_last_pp_rank()).wait()
    if not is_last_pp_rank():
        dist.isend(buf, get_next_pp_rank()).wait()
    dist.broadcast(buf, src=get_last_pp_stage_rank(), group=get_pp_group())
    torch.cuda.synchronize()


def send_object(obj, dst):
    dist.send_object_list([obj], dst=dst)


def recv_object(src):
    received = [None]
    dist.recv_object_list(received, src=src)
    return received[0]


_RANK = 0
_PP_RANK = 0
_TP_RANK = 0
_EP_RANK = 0
_LOCAL_RANK = 0
_PP_SIZE = 1
_TP_SIZE = 1
_EP_SIZE = 1
_WORLD_SIZE = 1
# Data-parallel (DP) attention state. When ``_DP_SIZE > 1`` the engine runs
# ``_DP_SIZE`` full-model replicas (one per GPU). Each replica owns its own
# scheduler + KV cache and serves a disjoint shard of requests (round-robined
# by the frontend), so the *attention* path is pure data-parallel -- the
# compressed MLA latent KV cache is sharded across replicas instead of being
# replicated on every TP rank.
#
# With ``--enable-ep`` the *experts* are, in contrast, sharded across all
# replicas with ``EP = DP x TP``: every replica holds ``1/DP`` of the routed
# experts. Each MoE layer therefore all-gathers the per-replica tokens into the
# global batch, runs its local expert shard, and reduces the contributions
# for each replica's rows. Without EP every replica holds
# all experts (TP-sharding each expert's projections) and its MoE runs on its
# own tokens only.
#
# Only sharded experts tie the replicas together: they then exchange what each
# of them runs and enter every forward together (:func:`init_dp_lockstep`).
# Either way all ranks form a shared NCCL communicator, the torch *default*
# process group (see :func:`init_dp_ep`). gLLM's own TP/PP/world
# bookkeeping is deliberately left
# in single-rank mode so each replica still behaves as a self-contained column
# driver (own frontend sockets, no PP/TP followers); only ``_EP_*`` and the DP
# collectives use the default group.
_DP_RANK = 0
_DP_SIZE = 1
# Per-forward token counts across the DP group (one int per replica), published
# by the worker before each forward and consumed by the MoE layers to drive the
# variable-length all-gather. ``None`` outside a driven forward (profile /
# graph-warmup), where the MoE falls back to a symmetric gather.
_DP_FWD_COUNTS = None
# Set while a graph is captured: marks the padding rows (``DpPadding``).
_DP_PADDING = None
_ASSIGNED_LAYERS = None
_TP_GROUP = None
# One communicator per fixed ``(dp,tp)`` column across pipeline stages.  PP
# activation traffic remains adjacent point-to-point; sampled-token feedback
# uses this dedicated group for one broadcast instead of ``pp_size-1`` P2P
# sends.
_PP_GROUP = None
# DP process group: the ranks that share this replica's ``tp_rank`` across all
# DP groups (``{d*tp_size + tp_rank : d in range(dp_size)}``). Used by the MoE
# to all-gather tokens across the DP dimension. ``None`` outside DP.
_DP_GROUP = None
# EP process group: the routed experts are sharded across the ranks of a single
# pipeline stage (``dp_size * tp_size`` ranks). For ``pp_size == 1`` this is the
# whole world. Both routed-output reductions use this group. ``None``
# outside DP+EP (the non-DP MoE path reduces over the TP group instead).
_EP_GROUP = None
_USE_EP = True
# Whether the DP replicas run every forward together (``init_dp_lockstep``).
_DP_LOCKSTEP = False


def get_rank():
    return _RANK


def get_world_size():
    return _WORLD_SIZE


def get_pp_rank():
    return _PP_RANK


def get_tp_rank():
    return _TP_RANK


def get_ep_rank():
    return _EP_RANK


def get_dp_rank():
    return _DP_RANK


def get_dp_size():
    return _DP_SIZE


def get_dp_group():
    return _DP_GROUP


def get_ep_group():
    return _EP_GROUP


def is_dp_attn():
    """True when DP-attention (independent per-GPU replicas) is enabled."""
    return _DP_SIZE > 1


def init_dp_lockstep(model) -> None:
    """Decide whether the DP replicas have to run every forward together: only
    if a layer of ``model`` runs experts sharded across them (``use_dp_ep``).
    The stages of a pipeline agree, as one may hold only dense layers.
    Otherwise each replica serves on its own.
    """
    global _DP_LOCKSTEP
    _DP_LOCKSTEP = False
    if not is_dp_attn():
        return
    lockstep = is_use_ep() and any(getattr(m, "use_dp_ep", False) for m in model.modules())
    if is_use_ep() and get_pp_size() > 1:
        flag = torch.tensor([int(lockstep)], device="cuda")
        dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=get_pp_group())
        lockstep = bool(flag.item())
    _DP_LOCKSTEP = lockstep
    logger.info("DP replicas %s", "share experts and run every forward together"
                if lockstep else "serve independently: no layer shares experts")


def is_dp_lockstep() -> bool:
    """Whether the DP replicas run every forward together."""
    return _DP_LOCKSTEP


def set_dp_info(dp_rank, dp_size, local_rank=None):
    """Record this replica's DP rank/size (bookkeeping/logging only).

    Used on the ``dp_size == 1`` path (and as a fallback) to record
    ``local_rank`` in parallel state: with ``pp_size == tp_size == 1`` the engine
    never calls :func:`init_dist`, so ``_LOCAL_RANK`` would otherwise stay ``0``
    on every process. Several call sites key off ``get_local_rank()`` -- most
    importantly the weight-load progress array (indexed ``rank*2`` /
    ``rank*2+1``), which would collide onto slot 0 and hang the frontend's
    ``load_progress`` wait. The ``dp_size > 1`` path uses :func:`init_dp_ep`
    instead, which records the same state and additionally forms the NCCL group.
    """
    global _DP_RANK, _DP_SIZE, _LOCAL_RANK
    _DP_RANK = dp_rank
    _DP_SIZE = dp_size
    if local_rank is not None:
        _LOCAL_RANK = local_rank


def _init_process_group(master_addr, master_port, master_fd):
    """Join this rank to the world's NCCL group at ``master_addr:master_port``.

    ``master_fd`` is rank 0's listening socket on that port when the launcher
    has held it since choosing it; without one rank 0 binds the port here.

    Every rank passes a store: torch prefixes the keys of a store it opens from
    an ``init_method``, so ranks that mix the two never see each other.
    """
    timeout = dist.constants.default_pg_nccl_timeout
    if master_fd is not None:
        store = dist.TCPStore(
            master_addr, int(master_port), _WORLD_SIZE, is_master=True,
            timeout=timeout, master_listen_fd=master_fd,
        )
    else:
        store, _, _ = next(dist.rendezvous(
            f"tcp://{master_addr}:{master_port}", _RANK, _WORLD_SIZE, timeout=timeout,
        ))
    dist.init_process_group("nccl", store=store, world_size=_WORLD_SIZE, rank=_RANK)


def init_dp_ep(
    pp_size,
    dp_size,
    tp_size,
    pp_rank,
    dp_rank,
    tp_rank,
    use_ep,
    local_rank,
    master_addr,
    master_port,
    assigned_layers=None,
    master_fd=None,
):
    """Bring up (PP x) DP-attention with optional EP (``EP = DP x TP``).

    Layout: ``world = pp_size * dp_size * tp_size`` ranks arranged as a
    ``pp x dp x tp`` grid with

        ``global_rank = pp_rank * S + dp_rank * tp_size + tp_rank``,  ``S = dp_size * tp_size``.

    ``S`` is the *stage size*: within one pipeline stage the ``dp x tp`` grid is
    exactly the single-stage DP+EP layout, offset by ``pp_rank * S``. Four group
    families are formed (every rank calls ``new_group`` the same number of times
    in the same order, since all iterate the identical nested loops):

    * **TP subgroups** -- fix ``(pp, dp)``, vary ``tp``. Standard tensor
      parallelism *within* a DP group at one stage (attention heads,
      embedding/lm-head, o_proj/down_proj all-reduce). The MLA latent KV is
      replicated across these ``tp_size`` ranks and sharded across DP groups.
    * **DP subgroups** -- fix ``(pp, tp)``, vary ``dp``. Used by the MoE to
      all-gather tokens across the DP dimension *within a stage*
      (:func:`dp_gather_hidden`, :func:`dp_all_gather_rows`).
    * **Optional EP groups** -- fix ``pp``, all ``(dp, tp)`` (the ``S`` ranks of one
      stage). The routed experts are sharded across a stage's ``S`` ranks;
      :func:`dp_reduce_routed` sums the shards over :func:`get_ep_group`.
    * **PP** -- adjacent stages talk via ``rank +/- S`` (same ``(dp, tp)``),
      see :func:`get_next_pp_rank` / :func:`get_last_pp_rank`.

    For ``pp_size == 1`` this reduces to the single-stage DP+EP layout (EP group
    == whole world). For ``tp_size == 1`` the TP subgroups are singletons.
    """
    global _DP_RANK, _DP_SIZE, _DP_GROUP, _EP_RANK, _EP_SIZE, _EP_GROUP, _USE_EP
    global _RANK, _WORLD_SIZE, _TP_SIZE, _PP_SIZE, _TP_RANK, _PP_RANK, _LOCAL_RANK
    global _TP_GROUP, _PP_GROUP, _ASSIGNED_LAYERS

    stage_size = dp_size * tp_size
    world_size = pp_size * stage_size
    global_rank = pp_rank * stage_size + dp_rank * tp_size + tp_rank

    _DP_RANK = dp_rank
    _DP_SIZE = dp_size
    _TP_SIZE = tp_size
    _TP_RANK = tp_rank
    _PP_SIZE = pp_size
    _PP_RANK = pp_rank
    _RANK = global_rank
    _WORLD_SIZE = world_size
    _USE_EP = use_ep
    _ASSIGNED_LAYERS = assigned_layers
    # Loaders derive their expert map from these values. Match init_dist:
    # TP-only shards need every expert ID, even when TP is greater than one.
    _EP_SIZE = stage_size if use_ep else 1
    _EP_RANK = (dp_rank * tp_size + tp_rank) if use_ep else 0
    _LOCAL_RANK = local_rank

    init_method = f"tcp://{master_addr}:{master_port}"
    logger.info(
        f"NCCL(DP+EP): Init_method {init_method}, Rank {global_rank}, "
        f"PP {pp_rank}/{pp_size}, DP {dp_rank}/{dp_size}, TP {tp_rank}/{tp_size}, "
        f"EP size {_EP_SIZE}, World_size {world_size}"
    )
    _init_process_group(master_addr, master_port, master_fd)

    def _stage_base(pp):
        return pp * stage_size

    # TP subgroups (attention / embedding / lm-head).
    tp_groups = [
        [_stage_base(pp) + d * tp_size + t for t in range(tp_size)]
        for pp in range(pp_size)
        for d in range(dp_size)
    ]
    for ranks in tp_groups:
        g = dist.new_group(ranks)
        if global_rank in ranks:
            _TP_GROUP = g

    # DP subgroups (MoE token all-gather across the DP dimension, per stage).
    dp_groups = [
        [_stage_base(pp) + d * tp_size + t for d in range(dp_size)]
        for pp in range(pp_size)
        for t in range(tp_size)
    ]
    for ranks in dp_groups:
        g = dist.new_group(ranks)
        if global_rank in ranks:
            _DP_GROUP = g

    # All ranks use the same flag and create groups in the same order.
    _EP_GROUP = None
    if use_ep:
        for pp in range(pp_size):
            ranks = [_stage_base(pp) + i for i in range(stage_size)]
            g = dist.new_group(ranks)
            if global_rank in ranks:
                _EP_GROUP = g

    # PP columns: fix (dp,tp), vary pp.
    pp_groups = [
        [pp * stage_size + d * tp_size + t for pp in range(pp_size)]
        for d in range(dp_size)
        for t in range(tp_size)
    ]
    for ranks in pp_groups:
        g = dist.new_group(ranks)
        if global_rank in ranks:
            _PP_GROUP = g


def set_dp_forward_counts(counts, padding: Optional["DpPadding"] = None):
    """Publish this forward's per-replica token counts (see ``_DP_FWD_COUNTS``),
    and what marks the padding rows if a graph is being captured."""
    global _DP_FWD_COUNTS, _DP_PADDING
    _DP_FWD_COUNTS = counts
    _DP_PADDING = padding


def get_dp_forward_counts():
    return _DP_FWD_COUNTS


def get_dp_padding() -> Optional["DpPadding"]:
    return _DP_PADDING


class DpPadding:
    """Keeps the padding rows of a captured DP step off the experts.

    A graph's global MoE batch has ``bucket`` rows of every replica, however
    few of them are real. A captured MoE layer lowers the router logits of a
    padding row for this rank's own experts, so the row routes to experts of
    other ranks; as every rank does so, nobody computes it. The rows' outputs
    are never read, so this only saves work.
    """

    LOGIT = -1e4

    def __init__(self, max_bucket: int, expert_map: torch.Tensor):
        self._local = expert_map >= 0
        self._mask = torch.zeros(
            (_DP_SIZE * max_bucket, expert_map.shape[0]), dtype=torch.bool,
            device=expert_map.device,
        )

    def set(self, counts, bucket: int) -> None:
        """Mark the padding rows of a step, before its graph replays."""
        mask = self._mask[: _DP_SIZE * bucket]
        mask.zero_()
        for replica, count in enumerate(counts):
            if count < bucket:
                mask[replica * bucket + count: (replica + 1) * bucket] = self._local

    def apply(self, router_logits: torch.Tensor) -> torch.Tensor:
        return router_logits.masked_fill(self._mask[: router_logits.shape[0]], self.LOGIT)


def dp_all_gather_rows(row, idle: bool = False):
    """All-gather what each DP replica runs this iteration.

    A single fixed-size collective (one row per replica) that doubles as the
    per-iteration lockstep barrier. ``idle`` says the replica has nothing left
    to run, so every replica may block for input once all of them are. Returns
    each replica's ``row`` (integers, equally many everywhere) and whether every
    replica is idle.
    """
    t = torch.tensor([*row, int(idle)], dtype=torch.long, device="cuda")
    out = torch.empty(_DP_SIZE, t.shape[0], dtype=torch.long, device="cuda")
    dist.all_gather_single(out, t, group=_DP_GROUP)
    out = out.tolist()
    return [tuple(row[:-1]) for row in out], all(row[-1] for row in out)


def _dp_counts_uniform(counts) -> bool:
    return all(c == counts[0] for c in counts)


_RAGGED_OPS = None


def init_ragged_collectives():
    """Share one NCCL communicator across both variable-length operations."""
    global _RAGGED_OPS
    if _TP_SIZE != 1 or not is_dp_attn() or not is_use_ep() or torch.version.cuda is None:
        return
    from gllm.distributed.ragged_collectives import RaggedCollectives

    # TP=1 gives the DP and EP groups identical rank order within this stage.
    _RAGGED_OPS = RaggedCollectives(_EP_GROUP)
    return _RAGGED_OPS


def dp_gather_hidden(x: torch.Tensor, counts) -> torch.Tensor:
    """Gather per-replica token rows into the global batch.

    ``x`` is this replica's ``[counts[dp_rank], H]`` hidden states. Two layouts:

    * **Uniform** (``counts`` all equal -- SGLang's MAX_LEN mode, used on the
      CUDA-graph decode path where every group is padded to a common bucket):
      the fixed-size all-gather output *is* the contiguous global batch
      ``[dp_size*B, H]`` already, so we return it directly. No ``torch.cat`` ->
      no data-dependent allocation, so this is safe to capture in a CUDA graph.
    * **Ragged** (variable ``counts`` -- eager prefill / mixed): gather directly into
      compact slices with NCCL4Py, otherwise pad, gather and concatenate.
    """
    uniform = _dp_counts_uniform(counts)
    if not uniform and _RAGGED_OPS is not None:
        return _RAGGED_OPS.all_gatherv(x, counts)

    max_n = max(counts)
    hidden = x.shape[1]
    if x.shape[0] == max_n:
        padded = x.contiguous()
    else:
        padded = x.new_zeros((max_n, hidden))
        padded[: x.shape[0]] = x
    gathered = x.new_empty((_DP_SIZE * max_n, hidden))
    dist.all_gather_single(gathered, padded, group=_DP_GROUP)
    if uniform:
        return gathered
    gathered = gathered.view(_DP_SIZE, max_n, hidden)
    parts = [gathered[d, : counts[d]] for d in range(_DP_SIZE)]
    return torch.cat(parts, dim=0)


def dp_local_slice(x_global: torch.Tensor, counts) -> torch.Tensor:
    """Slice this replica's own rows back out of the global batch.

    Mirrors :func:`dp_gather_hidden`: for the uniform layout each group owns a
    contiguous ``B``-row block at ``dp_rank*B``; for the ragged layout the
    offset is the prefix sum of ``counts``.
    """
    if _dp_counts_uniform(counts):
        block = counts[0]
        start = _DP_RANK * block
        return x_global[start : start + block]
    start = sum(counts[:_DP_RANK])
    end = start + counts[_DP_RANK]
    return x_global[start:end]


def dp_reduce_routed(x: torch.Tensor, counts) -> torch.Tensor:
    """Sum DP+EP expert contributions and return this replica's token rows.

    At TP=1 the stage's EP ranks are in DP order, so one reduce-scatter
    returns exactly the slice each replica consumes. With TP>1 each slice
    is needed by multiple ranks. All ranks decide from the same counts.
    """
    if _TP_SIZE != 1 or not is_dp_attn() or not is_use_ep():
        return dp_local_slice(ep_all_reduce(x), counts)

    if not _dp_counts_uniform(counts):
        if _RAGGED_OPS is None:
            return dp_local_slice(ep_all_reduce(x), counts)
        return _RAGGED_OPS.reduce_scatterv(x, counts)

    local = x.new_empty((counts[0], x.shape[1]))
    dist.reduce_scatter_single(local, x.contiguous(), group=_EP_GROUP)
    return local


def ep_all_reduce(x: torch.Tensor) -> torch.Tensor:
    """Sum expert-shard contributions across the EP group (one pipeline stage).

    EP spans the ``dp_size * tp_size`` ranks of a single stage (``_EP_GROUP``).
    Without DP-attention, EP and TP contain exactly the same ranks.  Reuse the
    ordinary TP collective in that case so eligible decode-sized messages take
    the repository's custom NVLink all-reduce path instead of paying NCCL
    RING_LL launch latency once per MoE layer.  Under DP-attention EP expands
    across ``dp_size * tp_size`` ranks, while custom all-reduce is initialized
    only for a TP subgroup, so that topology continues to use NCCL.
    """
    if not is_dp_attn() or not is_use_ep():
        return tensor_model_parallel_all_reduce(x)
    dist.all_reduce(x, group=_EP_GROUP)
    return x


def get_local_rank():
    return _LOCAL_RANK


def get_output_rank():
    return (get_pp_size() - 1) * get_tp_size()


def is_output_rank():
    return is_last_pp_rank() and is_first_tp_rank()


def is_first_pp_rank():
    return get_pp_rank() == 0


def is_first_tp_rank():
    return get_tp_rank() == 0


def is_last_pp_rank():
    return get_pp_rank() == get_pp_size() - 1


def is_use_ep():
    return _USE_EP


def _pp_stage_size():
    """Ranks per pipeline stage: ``dp_size * tp_size`` (``tp_size`` when no DP)."""
    return get_dp_size() * get_tp_size()


def get_next_pp_rank():
    return get_rank() + _pp_stage_size()


def get_last_pp_rank():
    return get_rank() - _pp_stage_size()


def get_pp_size():
    return _PP_SIZE


def get_tp_size():
    return _TP_SIZE


def get_ep_size():
    return _EP_SIZE


def get_tp_group():
    return _TP_GROUP


def get_pp_group():
    return _PP_GROUP


def init_tp_group():
    global _TP_GROUP, _PP_GROUP
    tp_groups = [
        list(range(_pp_rank * get_tp_size(), (_pp_rank + 1) * get_tp_size()))
        for _pp_rank in range(get_pp_size())
    ]
    # ``dist.new_group`` is collective: every rank creates every group.
    for tp_ranks in tp_groups:
        tp_group = dist.new_group(tp_ranks)
        if _RANK in tp_ranks:
            _TP_GROUP = tp_group
    pp_groups = [
        [pp_rank * get_tp_size() + tp_rank for pp_rank in range(get_pp_size())]
        for tp_rank in range(get_tp_size())
    ]
    for pp_ranks in pp_groups:
        pp_group = dist.new_group(pp_ranks)
        if _RANK in pp_ranks:
            _PP_GROUP = pp_group


def init_dist(
    pp_size,
    tp_size,
    use_ep,
    local_rank,
    pp_rank,
    tp_rank,
    master_addr,
    master_port,
    assigned_layers,
    master_fd=None,
):
    global _RANK, _PP_RANK, _TP_RANK, _PP_SIZE, _TP_SIZE, _WORLD_SIZE, _ASSIGNED_LAYERS, _LOCAL_RANK
    global _EP_SIZE, _EP_RANK, _USE_EP
    _RANK = pp_rank * tp_size + tp_rank
    _PP_RANK = pp_rank
    _TP_RANK = tp_rank
    _EP_RANK = _TP_RANK if use_ep else 0
    _LOCAL_RANK = local_rank
    _PP_SIZE = pp_size
    _TP_SIZE = tp_size
    _EP_SIZE = _TP_SIZE if use_ep else 1
    _USE_EP = use_ep
    _WORLD_SIZE = pp_size * tp_size
    _ASSIGNED_LAYERS = assigned_layers

    self_tp_ranks = list(range(pp_rank * tp_size, (pp_rank + 1) * tp_size))

    init_method = f"tcp://{master_addr}:{master_port}"
    tp_ep_log = "TP Groups" if not use_ep or tp_size == 1 else "TP/EP Groups"
    logger.info(
        f"NCCL: Init_method {init_method}, Backend nccl, Rank {_RANK}, {tp_ep_log} {self_tp_ranks}, Word_size {_WORLD_SIZE}"
    )
    _init_process_group(master_addr, master_port, master_fd)

    init_tp_group()


def _stage_layers(num_layers):
    if _ASSIGNED_LAYERS is None:
        num_layers_pp = num_layers // get_pp_size()

        if num_layers % get_pp_size() != 0:
            num_layers_pp += 1

        if get_pp_rank() != get_pp_size() - 1:
            assigned_layers = num_layers_pp * get_pp_rank(), num_layers_pp * (
                get_pp_rank() + 1
            )
        else:
            assigned_layers = num_layers_pp * get_pp_rank(), num_layers
    else:
        total_assigned_layers = [int(i) for i in _ASSIGNED_LAYERS.split(",")]
        assert (
            len(total_assigned_layers) == get_pp_size()
            and sum(total_assigned_layers) == num_layers
        )
        assigned_layers = [
            sum(total_assigned_layers[: get_pp_rank()]),
            sum(total_assigned_layers[: get_pp_rank() + 1]),
        ]
    return assigned_layers


def get_cache_id(layer_id, num_layers):
    """A layer's index in this stage's KV cache, from its place ``layer_id`` in
    the whole model of ``num_layers``."""
    return layer_id - _stage_layers(num_layers)[0]


def get_pp_layers(num_layers):
    assigned_layers = _stage_layers(num_layers)
    if get_pp_size() > 1:
        logger.info(
            "Assigned %2d layers: (%3d,%3d)"
            % (
                assigned_layers[1] - assigned_layers[0],
                assigned_layers[0],
                assigned_layers[1] - 1,
            )
        )

    return assigned_layers


def resolve_pp_layer_idx(layer_name, idx, start_layer_idx):
    if "layers" in layer_name:
        layer_name_list = layer_name.split(".")
        layer_name_list[idx] = str(int(layer_name_list[idx]) + start_layer_idx)
        return ".".join(layer_name_list)
    else:
        return layer_name


def tensor_model_parallel_all_gather(input_: torch.Tensor, dim=-1) -> torch.Tensor:
    """All-gather the input tensor across model parallel group."""
    if dim < 0:
        # Convert negative dim to positive.
        dim += input_.dim()
    input_size = input_.size()
    # NOTE: we have to use concat-style all-gather here,
    # stack-style all-gather has compatibility issues with
    # torch.compile . see https://github.com/pytorch/pytorch/issues/138795
    output_size = (input_size[0] * get_tp_size(),) + input_size[1:]
    output_tensor = torch.empty(output_size, dtype=input_.dtype, device=input_.device)
    dist.all_gather_single(output_tensor, input_, group=get_tp_group())
    output_tensor = output_tensor.reshape((get_tp_size(),) + input_size)
    output_tensor = output_tensor.movedim(0, dim)
    output_tensor = output_tensor.reshape(
        input_size[:dim] + (get_tp_size() * input_size[dim],) + input_size[dim + 1 :]
    )
    return output_tensor


def tensor_model_parallel_all_reduce(input_: torch.Tensor) -> torch.Tensor:
    """All-reduce ``input_`` across the TP group.

    Fast path: when an NVLink-P2P-capable ``CustomAllreduce`` has been
    initialised and the message fits its registered staging window, route
    through ``sgl_kernel``'s two-shot AR kernel (~3-5x lower latency than
    NCCL's RING_LL for the <1 MB / small-batch decode regime on H100).

    Fall back to ``dist.all_reduce`` otherwise (custom AR disabled, too
    large a tensor, non-contiguous input, etc.).

    Return semantics: callers must use the returned tensor; the custom-AR
    path may return a buffer distinct from ``input_`` (out-of-place
    kernel). Do NOT mirror the result back into ``input_`` -- that extra
    device copy per AR is pure overhead with no semantic benefit (SGLang
    doesn't do it either).
    """
    # Import lazily to avoid a circular import at module init (parallel state is
    # imported by gllm.distributed.cuda_wrapper transitively via ``logger``).
    from gllm.distributed import get_custom_allreduce

    car = get_custom_allreduce()
    if car is not None and car.should_custom_ar(input_):
        return car.all_reduce(input_)
    # The custom kernel vectorizes 16-byte loads. Tiny score reductions (for
    # example DeepSeek sparse-index scores) often contain an odd number of
    # FP32 elements when online arrivals produce batch sizes such as 25 or 7.
    # Falling all the way back to NCCL for those few bytes costs one RING_LL
    # launch per sparse layer. Zero-pad a contiguous eligible message to the
    # next vector boundary, reduce it with the same common custom-AR path, then
    # return a view of the real prefix. Padding is algebraically neutral for a
    # sum and keeps this optimization model-agnostic.
    if car is not None and input_.is_contiguous() and input_.numel() > 0:
        element_size = input_.element_size()
        if 16 % element_size == 0:
            alignment = 16 // element_size
            pad_elements = (-input_.numel()) % alignment
            if pad_elements:
                flat = input_.view(-1)
                padded = torch.nn.functional.pad(flat, (0, pad_elements))
                if car.should_custom_ar(padded):
                    reduced = car.all_reduce(padded)
                    return reduced[: input_.numel()].view_as(input_)
    dist.all_reduce(input_, group=get_tp_group())
    return input_


def ensure_divisibility(numerator, denominator):
    """Ensure that numerator is divisible by the denominator."""
    assert numerator % denominator == 0, "{} is not divisible by {}".format(
        numerator, denominator
    )


def divide(numerator, denominator):
    """Ensure that numerator is divisible by the denominator and return
    the division value."""
    ensure_divisibility(numerator, denominator)
    return numerator // denominator


def split_tensor_along_last_dim(
    tensor: torch.Tensor,
    num_partitions: int,
    contiguous_split_chunks: bool = False,
) -> Sequence[torch.Tensor]:
    """Split a tensor along its last dimension.

    Arguments:
        tensor: input tensor.
        num_partitions: number of partitions to split the tensor
        contiguous_split_chunks: If True, make each chunk contiguous
                                 in memory.

    Returns:
        A list of Tensors
    """
    last_dim = tensor.dim() - 1
    last_dim_size = divide(tensor.size()[last_dim], num_partitions)
    tensor_list = torch.split(tensor, last_dim_size, dim=last_dim)
    # NOTE: torch.split does not create contiguous tensors by default.
    if contiguous_split_chunks:
        return tuple(chunk.contiguous() for chunk in tensor_list)

    return tensor_list

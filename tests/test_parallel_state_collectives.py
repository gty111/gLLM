import socket

import pytest
import torch

import gllm.distributed.parallel_state as parallel_state


@pytest.mark.parametrize(
    "counts,tp,scatter",
    [
        ([4, 4], 1, True),
        ([64, 64], 2, False),
        ([64, 96], 2, False),
        ([4, 3], 1, False),  # No NCCL4Py communicator
    ],
)
def test_dp_reduce_routed_returns_only_local_rows(monkeypatch, counts, tp, scatter):
    ps = parallel_state
    group = object()
    monkeypatch.setattr(ps, "_DP_SIZE", len(counts))
    monkeypatch.setattr(ps, "_TP_SIZE", tp)
    monkeypatch.setattr(ps, "_USE_EP", True)
    monkeypatch.setattr(ps, "_EP_GROUP", group)
    # Distinct rows and an extra contribution make missed reductions and
    # slices starting at the wrong offset observable.
    x = torch.arange(sum(counts) * 1024, dtype=torch.float32).view(-1, 1024)
    expected = (x + 1).split(counts)
    calls = []

    def reduce_scatter(out, packed, group):
        assert group is ps.get_ep_group()
        assert packed.is_contiguous()
        shards = packed.view(len(counts), max(counts), -1)
        for shard, source in zip(shards, x.split(counts)):
            torch.testing.assert_close(shard[: len(source)], source)
            assert not shard[len(source) :].count_nonzero()
        out.copy_(shards[rank] + 1)
        calls.append("scatter")

    def all_reduce(value, group):
        assert group is ps.get_ep_group()
        value.add_(1)
        calls.append("all_reduce")

    monkeypatch.setattr(ps.dist, "reduce_scatter_single", reduce_scatter)
    monkeypatch.setattr(ps.dist, "all_reduce", all_reduce)
    for rank, want in enumerate(expected):
        monkeypatch.setattr(ps, "_DP_RANK", rank)
        torch.testing.assert_close(ps.dp_reduce_routed(x.clone(), counts), want)
    assert calls == ["scatter" if scatter else "all_reduce"] * len(counts)


def test_ep_all_reduce_reuses_tp_fast_path_without_dp(monkeypatch):
    source = torch.tensor([1.0])
    reduced = torch.tensor([4.0])
    calls = []

    monkeypatch.setattr(parallel_state, "_DP_SIZE", 1)
    monkeypatch.setattr(
        parallel_state,
        "tensor_model_parallel_all_reduce",
        lambda value: calls.append(value) or reduced,
    )

    assert parallel_state.ep_all_reduce(source) is reduced
    assert calls == [source]


def test_ep_all_reduce_keeps_ep_group_under_dp(monkeypatch):
    source = torch.tensor([1.0])
    ep_group = object()
    calls = []

    monkeypatch.setattr(parallel_state, "_DP_SIZE", 2)
    monkeypatch.setattr(parallel_state, "_EP_GROUP", ep_group)
    monkeypatch.setattr(
        parallel_state.dist,
        "all_reduce",
        lambda value, group: calls.append((value, group)),
    )
    monkeypatch.setattr(
        parallel_state,
        "tensor_model_parallel_all_reduce",
        lambda value: (_ for _ in ()).throw(
            AssertionError("DP+EP must not use the TP-only custom all-reduce")
        ),
    )

    assert parallel_state.ep_all_reduce(source) is source
    assert calls == [(source, ep_group)]


def test_tp_all_reduce_pads_small_unaligned_message_for_custom_ar(monkeypatch):
    source = torch.arange(5, dtype=torch.float32)
    calls = []

    class _FakeCustomAllreduce:
        @staticmethod
        def should_custom_ar(value):
            return value.numel() * value.element_size() % 16 == 0

        @staticmethod
        def all_reduce(value):
            calls.append(value.clone())
            return value * 4

    import gllm.distributed as distributed

    monkeypatch.setattr(
        distributed, "get_custom_allreduce", lambda: _FakeCustomAllreduce()
    )
    monkeypatch.setattr(
        parallel_state.dist,
        "all_reduce",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("an alignable small message must not fall back to NCCL")
        ),
    )

    actual = parallel_state.tensor_model_parallel_all_reduce(source)
    torch.testing.assert_close(actual, source * 4)
    assert actual.shape == source.shape
    assert calls[0].numel() == 8
    assert torch.count_nonzero(calls[0][5:]) == 0


@pytest.mark.parametrize(
    "counts", [[4, 3], [512, 0], [0, 512], [64, 96], [512] + [256] * 7]
)
def test_ragged_collectives_dispatch(monkeypatch, counts):
    from types import SimpleNamespace

    ps = parallel_state
    monkeypatch.setattr(ps, "_DP_SIZE", len(counts))
    monkeypatch.setattr(ps, "_DP_RANK", 1)
    monkeypatch.setattr(ps, "_TP_SIZE", 1)
    monkeypatch.setattr(ps, "_USE_EP", True)
    rows = torch.zeros(sum(counts), 4)
    local = rows.split(counts)[1]

    def gather(value, sizes):
        assert value is local and sizes == counts
        return rows

    def reduce(value, sizes):
        assert value is rows and sizes == counts
        return local

    ops = SimpleNamespace(all_gatherv=gather, reduce_scatterv=reduce)
    monkeypatch.setattr(ps, "_RAGGED_OPS", ops)
    assert ps.dp_gather_hidden(local, counts) is rows
    assert ps.dp_reduce_routed(rows, counts) is local


def test_grouped_reduce_offsets_and_idle_rank(monkeypatch):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    from gllm.distributed.ragged_collectives import RaggedCollectives

    calls = []

    def reduce(chunk, out, op, *, root, stream):
        calls.append((root, op, stream, chunk.tolist()))
        if root == 2:
            out.copy_(chunk)

    core = SimpleNamespace(SUM="sum", group=nullcontext)
    monkeypatch.setitem(sys.modules, "nccl.core", core)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=7))
    reducer = RaggedCollectives.__new__(RaggedCollectives)
    reducer.comm = SimpleNamespace(reduce=reduce)
    reducer.rank = 2
    rows = torch.arange(6).view(2, 3).T
    result = reducer.reduce_scatterv(rows, [2, 0, 1])
    torch.testing.assert_close(result, rows[2:])
    assert calls == [(0, "sum", 7, [[0, 3], [1, 4]]), (2, "sum", 7, [[2, 5]])]


@pytest.mark.parametrize("rank", [0, 1, 2])
def test_grouped_gather_compacts_noncontiguous_rows(monkeypatch, rank):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    from gllm.distributed.ragged_collectives import RaggedCollectives

    rows = torch.arange(12).view(4, 3).T
    counts = [2, 0, 1]
    shards = rows.split(counts)
    roots = []

    def broadcast(local, dst, *, root, stream):
        assert stream == 7 and dst.is_contiguous()
        if root == rank:
            assert local.is_contiguous()
            torch.testing.assert_close(local, shards[root])
        roots.append(root)
        dst.copy_(shards[root])

    monkeypatch.setitem(sys.modules, "nccl.core", SimpleNamespace(group=nullcontext))
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=7)
    )
    ops = RaggedCollectives.__new__(RaggedCollectives)
    ops.comm = SimpleNamespace(broadcast=broadcast)
    ops.rank = rank
    result = ops.all_gatherv(shards[rank], counts)
    torch.testing.assert_close(result, rows)
    assert result.is_contiguous()
    assert roots == [0, 2]


@pytest.mark.parametrize(
    "dp,tp,ep,cuda,expected",
    [
        (2, 1, True, "13.0", True),
        (4, 1, True, "13.0", True),
        (8, 1, True, "13.0", True),
        (2, 2, True, "13.0", False),
        (2, 1, False, "13.0", False),
        (1, 1, True, "13.0", False),
        (2, 1, True, None, False),
    ],
)
def test_ragged_collective_selection(monkeypatch, dp, tp, ep, cuda, expected):
    from gllm.distributed import ragged_collectives

    ps = parallel_state
    monkeypatch.setattr(torch.version, "cuda", cuda)
    monkeypatch.setattr(ps, "_DP_SIZE", dp)
    monkeypatch.setattr(ps, "_TP_SIZE", tp)
    monkeypatch.setattr(ps, "_USE_EP", ep)
    monkeypatch.setattr(ps, "_EP_GROUP", object())
    monkeypatch.setattr(ps, "_RAGGED_OPS", None)
    groups = []
    monkeypatch.setattr(
        ragged_collectives.RaggedCollectives, "__init__",
        lambda self, group: groups.append(group),
    )
    ps.init_ragged_collectives()
    assert (ps._RAGGED_OPS is not None) == expected
    assert groups == ([ps.get_ep_group()] if expected else [])


def test_ranks_meet_on_the_launchers_socket(monkeypatch):
    joined = []
    monkeypatch.setattr(parallel_state, "_WORLD_SIZE", 1)
    monkeypatch.setattr(parallel_state.dist, "init_process_group", lambda *a, **kw: joined.append(kw))
    listener = socket.create_server(("127.0.0.1", 0))
    port = str(listener.getsockname()[1])
    # Rank 0's store takes ownership of the descriptor.
    for rank, fd in ((0, listener.detach()), (1, None)):
        monkeypatch.setattr(parallel_state, "_RANK", rank)
        parallel_state._init_process_group("127.0.0.1", port, fd)
    # Torch adds a key prefix only when it opens the store itself.
    assert not any("init_method" in kw for kw in joined)
    joined[1]["store"].set("key", "value")
    assert joined[0]["store"].get("key") == b"value"

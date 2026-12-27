import pytest
import torch

import gllm.distributed.parallel_state as parallel_state


@pytest.mark.parametrize(
    "counts,tp,scatter",
    [
        ([4, 4], 1, True),
        ([64, 96], 1, True),
        ([128, 64], 1, True),
        ([72, 80, 64], 1, True),
        ([192, 64], 1, True),  # padding ratio 1.5, 256 KiB saved per replica
        ([193, 64], 1, False),
        ([96, 48], 1, False),  # too little traffic saved after padding
        ([128, 96, 112, 80], 1, True),
        ([512] + [256] * 7, 1, False),
        ([128, 128, 128, 0], 1, False),
        ([4, 3], 1, False),
        ([1, 256], 1, False),
        ([256, 0], 1, False),
        ([64, 64], 2, False),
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


def test_ragged_reduce_scatter_budget_includes_output(monkeypatch):
    counts = [512, 448, 416, 384]
    row_bytes = 4096 * 2
    budget = (len(counts) + 1) * max(counts) * row_bytes
    ps = parallel_state
    assert not ps._should_pad_routed([8192] + [7168] * 7, 8192, row_bytes)
    monkeypatch.setattr(ps, "_MAX_RAGGED_RS_BYTES", budget)
    assert ps._should_pad_routed(counts, max(counts), row_bytes)
    monkeypatch.setattr(ps, "_MAX_RAGGED_RS_BYTES", budget - 1)
    assert not ps._should_pad_routed(counts, max(counts), row_bytes)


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

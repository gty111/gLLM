"""Check MoE dispatch, reduction ownership and expert loading without a GPU."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gllm.distributed import parallel_state as ps
from gllm.layers.fused_allreduce_norm import defer_reduce, link_fused_reduces
from gllm.layers.moe import determine_expert_map
from gllm.layers.moe.batch_rows import moe_batch_rows
from gllm.models import deepseek_v2, mixtral, qwen2_moe, utils
from gllm.models.weight_utils import load_fused_w13_per_expert, load_w2_per_expert

pytestmark = pytest.mark.core


class _Experts(nn.Module):
    def __init__(self, *, reduce_results, **kwargs):
        super().__init__()
        self.reduce_results = reduce_results

    def forward(self, hidden_states, router_logits):
        return hidden_states


@pytest.mark.parametrize("counts", [None, [3, 3]])
def test_dp_ep_chunked_routes_reduce_once(monkeypatch, counts):
    """Both graph warmup and real batches reduce after joining the chunks."""
    monkeypatch.setattr(ps, "_DP_SIZE", 2)
    monkeypatch.setattr(ps, "_DP_RANK", 1)
    monkeypatch.setattr(ps, "_TP_SIZE", 1)
    monkeypatch.setattr(ps, "_USE_EP", True)
    monkeypatch.setattr(ps, "_DP_FWD_COUNTS", counts)
    monkeypatch.setenv("GLLM_FUSED_MOE_CHUNK_SIZE", "4")
    rows = torch.arange(24, dtype=torch.float32).view(6, 4)
    calls = []

    def gather(out, local, group):
        torch.testing.assert_close(local, rows[3:])
        out.copy_(rows)

    def experts(hidden_states, router_logits):
        calls.append(len(hidden_states))
        return hidden_states + router_logits

    def scatter(out, packed, group):
        calls.append("reduce")
        torch.testing.assert_close(packed, rows * 2)
        out.copy_(packed[3:] + 1)

    monkeypatch.setattr(ps.dist, "all_gather_single", gather)
    monkeypatch.setattr(ps.dist, "reduce_scatter_single", scatter)
    result = utils.dp_ep_moe_routed(experts, nn.Identity(), rows[3:], 3)
    torch.testing.assert_close(result, rows[3:] * 2 + 1)
    assert calls == [4, 2, "reduce"]


def test_padding_rows_route_to_other_ranks(monkeypatch):
    """A captured step's padding rows reach no expert of this rank, and real
    rows keep their logits."""
    monkeypatch.setattr(ps, "_DP_SIZE", 2)
    # Four experts; this rank holds the last two.
    padding = ps.DpPadding(8, torch.tensor([-1, -1, 0, 1]))
    logits = torch.arange(32, dtype=torch.float32).view(8, 4)
    padding.set([3, 4], 4)
    masked = padding.apply(logits)
    real = [0, 1, 2, 4, 5, 6, 7]
    torch.testing.assert_close(masked[real], logits[real])
    assert sorted(masked[3].topk(2).indices.tolist()) == [0, 1]
    # The next step leaves no trace of this one.
    padding.set([1, 1], 1)
    torch.testing.assert_close(padding.apply(logits[:2]), logits[:2])


def test_scratch_covers_every_replica(monkeypatch):
    monkeypatch.setenv("GLLM_FUSED_MOE_CHUNK_SIZE", "1024")
    monkeypatch.setattr(ps, "_USE_EP", True)
    monkeypatch.setattr(ps, "_DP_SIZE", 1)
    assert moe_batch_rows([64, 256]) == [64, 256]
    monkeypatch.setattr(ps, "_DP_SIZE", 2)
    # 2 x 768 rows run as one chunk of 1024 and one of 512.
    assert moe_batch_rows([64, 256, 768]) == [128, 512, 1024]


@pytest.mark.parametrize(
    "module,block",
    [
        (qwen2_moe, qwen2_moe.Qwen2MoeSparseMoeBlock),
        (deepseek_v2, deepseek_v2.DeepseekV2MOE),
        (mixtral, mixtral.MixtralMoE),
    ],
)
@pytest.mark.parametrize("dp", [1, 2])
@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("ep", [False, True])
def test_moe_dispatch_and_reduce_owner(monkeypatch, module, block, dp, tp, ep):
    monkeypatch.setattr(ps, "_DP_SIZE", dp)
    monkeypatch.setattr(ps, "_TP_SIZE", tp)
    monkeypatch.setattr(ps, "_USE_EP", ep)
    monkeypatch.setattr(module, "FusedMoE", _Experts)

    def gate(*args, **kwargs):
        return nn.Identity()

    if module is deepseek_v2:
        monkeypatch.setattr(module, "ReplicatedLinear", gate)
    else:
        monkeypatch.setattr(module, "nn", SimpleNamespace(Linear=gate))

    def routed(experts, gate, hidden_states, num_tokens):
        assert not experts.reduce_results
        return hidden_states * 3  # Distinguish the stage-wide path from local TP.

    monkeypatch.setattr(module, "dp_ep_moe_routed", routed)
    config = SimpleNamespace(
        hidden_size=4,
        num_experts=8,
        num_local_experts=8,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        intermediate_size=8,
        n_shared_experts=None,
        routed_scaling_factor=1.0,
        topk_method="greedy",
        scoring_func="softmax",
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
    )
    moe = block(config)
    stage_reduce = dp > 1 and ep
    if module is mixtral:
        # Mixtral performs the local reduction inside FusedMoE.
        assert moe.experts.reduce_results is (not stage_reduce)
    else:
        # Qwen and DeepSeek can pass a local TP partial to the next norm.
        pending = tp > 1 and not stage_reduce
        deferred = defer_reduce(moe)
        assert deferred is pending
        layers = [SimpleNamespace(_fuse_mlp=deferred), SimpleNamespace()]
        link_fused_reduces(layers)
        assert layers[1]._fuse_input is pending
        assert link_fused_reduces(layers[:1]) is pending

    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    torch.testing.assert_close(moe(x), x * (3 if stage_reduce else 1))


@pytest.mark.parametrize("dp,ep,moe,elsewhere,lockstep", [
    (2, True, True, False, True),
    (2, True, False, True, True),  # experts on another pipeline stage
    (2, True, False, False, False),  # a dense model
    (2, False, False, False, False),  # every replica holds all experts
    (1, True, False, False, False),
])
def test_only_shared_experts_need_lockstep(monkeypatch, dp, ep, moe, elsewhere, lockstep):
    for name, value in dict(_DP_SIZE=dp, _USE_EP=ep, _PP_SIZE=2, _PP_GROUP="pp",
                            _DP_LOCKSTEP=False).items():
        monkeypatch.setattr(ps, name, value)
    monkeypatch.setattr(ps.torch, "tensor", lambda data, device: torch.as_tensor(data))

    def all_reduce(flag, op, group):
        assert dp > 1 and ep and group == "pp"  # the others need no collective
        flag.clamp_(min=int(elsewhere))

    monkeypatch.setattr(ps.dist, "all_reduce", all_reduce)
    model = nn.Sequential(nn.Identity(), nn.Identity())
    model[1].use_dp_ep = moe
    ps.init_dp_lockstep(model)
    assert ps.is_dp_lockstep() == lockstep


@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("tp_rank", [0, 1])
def test_dp_ep_topology_and_tp_expert_loading(monkeypatch, ep, tp_rank):
    # init_dp_ep updates module globals. Restore them even if an assertion fails.
    for name, value in list(vars(ps).items()):
        if name.startswith("_") and name.isupper():
            monkeypatch.setattr(ps, name, value)
    monkeypatch.setattr(ps, "_EP_GROUP", object())
    monkeypatch.setattr(ps, "_init_process_group", lambda *args: None)
    monkeypatch.setattr(ps, "dist", SimpleNamespace(new_group=tuple))
    ps.init_dp_ep(
        pp_size=2,
        dp_size=2,
        tp_size=2,
        pp_rank=1,
        dp_rank=1,
        tp_rank=tp_rank,
        use_ep=ep,
        local_rank=tp_rank,
        master_addr="localhost",
        master_port=12345,
    )
    assert ps.get_tp_group() == (6, 7)
    assert ps.get_dp_group() == (4 + tp_rank, 6 + tp_rank)
    if ep:
        assert (ps.get_ep_size(), ps.get_ep_rank()) == (4, 2 + tp_rank)
        assert ps.get_ep_group() == (4, 5, 6, 7)
        return

    assert (ps.get_ep_size(), ps.get_ep_rank()) == (1, 0)
    assert ps.get_ep_group() is None
    count, mapping = determine_expert_map(ps.get_ep_size(), ps.get_ep_rank(), 8)
    assert count == 8 and mapping is None

    # Every expert must load the TP rank's slice of each projection.
    gate = torch.arange(count * 4 * 2, dtype=torch.float32).view(count, 4, 2)
    up, down = gate + 100, gate.transpose(1, 2) + 200
    weights = {
        f"{i}.{name}": src[i]
        for name, src in (("gate", gate), ("up", up), ("down", down))
        for i in range(count)
    }
    w13 = torch.full((count, 4, 2), torch.nan)
    w2 = torch.full((count, 2, 2), torch.nan)
    load_fused_w13_per_expert(
        w13, weights, lambda i: f"{i}.gate", lambda i: f"{i}.up", mapping, count
    )
    load_w2_per_expert(w2, weights, lambda i: f"{i}.down", mapping, count)
    part = slice(tp_rank * 2, (tp_rank + 1) * 2)
    torch.testing.assert_close(w13, torch.cat([gate[:, part], up[:, part]], dim=1))
    torch.testing.assert_close(w2, down[:, :, part])

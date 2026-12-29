"""Load a synthetic Qwen3.5 checkpoint on each tensor-parallel rank."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gllm.distributed import parallel_state
from gllm.models.qwen3_5 import Qwen3_5ForCausalLM
from gllm.models.qwen3_5_moe import Qwen3_5MoeLLMForCausalLM


@pytest.mark.parametrize("model_cls", [Qwen3_5ForCausalLM, Qwen3_5MoeLLMForCausalLM])
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("name, stride", [("weight", 256), ("weight_scale_inv", 2)])
def test_qkv_shards(monkeypatch, model_cls, tp, gated, name, stride):
    # Keep the 27B head geometry but use one column and just the QKV parameter.
    monkeypatch.setattr(parallel_state, "_TP_SIZE", tp)
    model = model_cls.__new__(model_cls)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(num_experts=8)
    model.start_layer = 0
    model.mtp = None
    model.model = nn.Module()
    layer = nn.Module()
    model.model.layers = nn.ModuleList([layer])
    attn = layer.self_attn = nn.Module()
    attn.num_heads = 24 // tp
    attn.total_num_kv_heads = 4
    attn.num_kv_heads = max(1, 4 // tp)
    attn.head_dim = 256
    attn.attn_output_gate = gated
    proj = attn.qkv_proj = nn.Module()
    proj.num_kv_head_replicas = max(1, tp // 4)
    if name == "weight_scale_inv":
        proj.weight_block_size = [128, 128]

    q = torch.arange((48 if gated else 24) * stride).float()[:, None]
    k = torch.arange(4 * stride).float()[:, None] + 20000
    v = k + 10000
    weights = {
        f"model.layers.0.self_attn.{key}_proj.{name}": value
        for key, value in zip("qkv", (q, k, v))
    }
    rows = len(q) // tp + 2 * attn.num_kv_heads * stride
    param = nn.Parameter(torch.empty(rows, 1), requires_grad=False)
    proj.register_parameter(name, param)
    for rank in range(tp):
        monkeypatch.setattr(parallel_state, "_TP_RANK", rank)
        param.fill_(float("nan"))
        model.load_weights(weights)
        # Each rank gets its own queries, but adjacent ranks may share K/V.
        kv_parts = min(tp, 4)
        part = rank * kv_parts // tp
        expected = torch.cat(
            [q.chunk(tp)[rank], k.chunk(kv_parts)[part], v.chunk(kv_parts)[part]]
        )
        torch.testing.assert_close(param, expected)

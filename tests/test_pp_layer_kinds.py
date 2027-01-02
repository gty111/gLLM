"""A layer's kind follows its place in the whole model, not in its PP stage."""

from types import SimpleNamespace

import pytest
from torch import nn

from gllm.distributed import parallel_state
from gllm.models.settings import ModelSettings
from gllm.models import deepseek_v2, qwen2, qwen2_moe, qwen3_moe

pytestmark = pytest.mark.core

LAYERS = 8


class _Part(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.args = args


class _Dense(_Part):
    pass


class _Sparse(_Part):
    pass


def _stages(monkeypatch, model_type, config, pp_size):
    """Each layer's (sparse, cache id), stage by stage."""
    monkeypatch.setattr(parallel_state, "_PP_SIZE", pp_size)
    kinds = []
    for rank in range(pp_size):
        monkeypatch.setattr(parallel_state, "_PP_RANK", rank)
        layers = model_type(config, ModelSettings()).layers
        kinds.append([(type(l.mlp) is _Sparse, parallel_state.get_cache_id(l.self_attn.args[0], LAYERS)) for l in layers])
    return kinds


@pytest.fixture(autouse=True)
def _stubs(monkeypatch):
    for module, names in (
        (qwen2, ("RMSNorm", "VocabParallelEmbedding")),
        (deepseek_v2, ("RMSNorm", "DeepseekV2MLAAttention")),
        (qwen3_moe, ("Qwen3Attention",)),
    ):
        for name in names:
            monkeypatch.setattr(module, name, _Part)
    monkeypatch.setattr(qwen2, "defer_reduce", lambda module: False)
    monkeypatch.setattr(deepseek_v2, "defer_reduce", lambda module: False)
    monkeypatch.setattr(qwen2_moe, "Qwen2MLP", _Dense)
    monkeypatch.setattr(qwen2_moe, "Qwen2MoeSparseMoeBlock", _Sparse)
    monkeypatch.setattr(deepseek_v2, "DeepseekV2MLP", _Dense)
    monkeypatch.setattr(deepseek_v2, "DeepseekV2MOE", _Sparse)


def _config(**kinds):
    return SimpleNamespace(
        num_hidden_layers=LAYERS, hidden_size=8, intermediate_size=8, vocab_size=8,
        rms_norm_eps=1e-6, tie_word_embeddings=False, **kinds)


@pytest.mark.parametrize("pp_size", [1, 2, 3])
@pytest.mark.parametrize("model_type, config, dense", [
    (qwen3_moe.Qwen3MoeModel,
     _config(num_experts=4, decoder_sparse_step=1, mlp_only_layers=[0, 5]), {0, 5}),
    (qwen3_moe.Qwen3MoeModel,
     _config(num_experts=4, decoder_sparse_step=3, mlp_only_layers=[]), {0, 1, 3, 4, 6, 7}),
    (deepseek_v2.DeepseekV2Model,
     _config(n_routed_experts=4, first_k_dense_replace=5, moe_layer_freq=1), {0, 1, 2, 3, 4}),
])
def test_layer_kinds_do_not_depend_on_the_stages(monkeypatch, model_type, config, dense, pp_size):
    stages = _stages(monkeypatch, model_type, config, pp_size)
    kinds = [sparse for stage in stages for sparse, _ in stage]
    assert kinds == [i not in dense for i in range(LAYERS)]
    # The cache holds this stage's layers only.
    for stage in stages:
        assert [cache_id for _, cache_id in stage] == list(range(len(stage)))

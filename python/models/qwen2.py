from typing import Optional

import torch
from torch import nn

from gllm.distributed.parallel_state import (
    tensor_model_parallel_all_reduce,
    get_cache_id,
    get_pp_layers,
    is_first_pp_rank,
    is_last_pp_rank,
)
from gllm.runtime.input_data import InputData
from gllm.runtime.piecewise_cuda_graph import PiecewiseRuntime, piecewise_dynamic_tensor
from gllm.layers.activation import SiluAndMul
from gllm.layers.attention.base import AttentionLayerBase
from gllm.layers.attention.qkv import QKVAttention
from gllm.layers.fused_allreduce_norm import (
    defer_reduce,
    link_fused_reduces,
    maybe_fused_norm,
)
from gllm.layers.layernorm import RMSNorm
from gllm.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from gllm.layers.rotary_embedding import MRotaryEmbedding, RotaryEmbedding
from gllm.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding

from .mixins import StandardCausalLMMixin
from .utils import extract_rope_config
from .weight_loader import (
    LoadContext,
    WeightRule,
    contains,
    h_gate_up,
    h_proj_dim0,
    h_proj_dim1,
    h_qkv_proj,
    run_weight_loader,
)


class Qwen2MLP(nn.Module):

    def __init__(self, config, shared_expert=False):
        super().__init__()
        quant_config = getattr(config, "quantization_config", None)
        if not shared_expert:
            intermediate_size = config.intermediate_size
        else:
            intermediate_size = config.shared_expert_intermediate_size
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
        )

        self.down_proj = RowParallelLinear(
            intermediate_size, config.hidden_size, bias=False, quant_config=quant_config
        )

        self.act_fn = SiluAndMul()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))


def attention_forward_piecewise(attn, input_data, hidden_states, *passthrough):
    """qkv -> RoPE -> K/V store -> eager attention -> o_proj.

    Everything but the attention kernels is graph-captured: RoPE reads the
    persistent position buffer and the K/V store the persistent slot buffer,
    whose padding rows the runner sets to -1. The eager core writes its result
    straight into the boundary buffer when the backend can, saving a copy.
    """
    qkv = attn.qkv_proj(hidden_states)
    if isinstance(attn.rotary_emb, MRotaryEmbedding):
        # 3-D positions live in a separate buffer chosen per step.
        return _attention_core_piecewise(attn, input_data, qkv, *passthrough)
    rows = qkv.shape[0]
    q, k, v = attn._rope(input_data, qkv, input_data.positions[:rows])
    attn.attn.store(k, v, input_data, input_data.slot_mapping[:rows])
    layout = getattr(PiecewiseRuntime.current(), "mixed_graph", None)
    if layout is not None and layout.attention:
        # The step layout makes the kernels capturable: no break.
        return (attn.o_proj(attn.attn.attend(q, input_data)), *passthrough)

    def attend_into(out, q):
        result = attn.attn.attend(q, input_data, out=out)
        if result.data_ptr() != out.data_ptr():
            out.copy_(result)
        return out

    attn_out, *bridged = piecewise_dynamic_tensor(
        lambda q: attn.attn.attend(q, input_data),
        q,
        *passthrough,
        output_shape=(attn.q_size,),
        out_fn=attend_into,
    )
    return (attn.o_proj(attn_out), *bridged)


def _attention_core_piecewise(attn, input_data, qkv, *passthrough):
    """Projections captured, the whole ``attn._core`` eager."""

    def core_into(out, qkv):
        result = attn._core(input_data, qkv, out=out)
        if result.data_ptr() != out.data_ptr():
            out.copy_(result)
        return out

    attn_out, *bridged = piecewise_dynamic_tensor(
        lambda qkv: attn._core(input_data, qkv),
        qkv,
        *passthrough,
        output_shape=(attn.q_size,),
        out_fn=core_into,
    )
    return (attn.o_proj(attn_out), *bridged)


def run_attention(attn, input_data, hidden_states, residual):
    """Attention block of a decoder layer, piecewise-graph aware.

    An attention with ``forward_piecewise`` keeps its projections inside the
    captured segments; any other runs whole between them.
    """
    if PiecewiseRuntime.current() is not None and hasattr(attn, "forward_piecewise"):
        return attn.forward_piecewise(input_data, hidden_states, residual)
    return piecewise_dynamic_tensor(
        lambda x: attn(input_data, x), hidden_states, residual
    )


class Qwen2Attention(AttentionLayerBase):
    """Self-attention with rotary positions. Models differ in the class
    attributes, the rotary embedding and what ``_rope`` does to q and k."""

    default_rope_theta = 10000.0

    def __init__(self, layer_id: int, config, settings, qkv_bias=True):
        super().__init__(
            config.num_attention_heads,
            config.num_key_value_heads,
            config.hidden_size,
            getattr(config, "head_dim", None),
        )
        quant_config = getattr(config, "quantization_config", None)
        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
            quant_config=quant_config,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
        )
        self.rope_theta, rope_scaling = extract_rope_config(
            config, default_theta=self.default_rope_theta
        )
        self.rotary_emb = self._make_rotary_emb(config, settings, rope_scaling)
        self.attn = QKVAttention(
            get_cache_id(layer_id, config.num_hidden_layers),
            self.scaling, self.num_heads, self.num_kv_heads, self.head_dim,
        )

    def _make_rotary_emb(self, config, settings, rope_scaling):
        limit = getattr(config, "max_position_embeddings", 8192)
        common = (self.head_dim, self.head_dim, limit, self.rope_theta, True)
        if rope_scaling is None:
            return RotaryEmbedding(*common)
        assert "mrope_section" in rope_scaling
        return MRotaryEmbedding(
            *common, rope_scaling["mrope_section"], rope_scaling.get("mrope_interleaved", False)
        )

    def forward(self, input_data: InputData, hidden_states: torch.Tensor):
        return self.o_proj(self._core(input_data, self.qkv_proj(hidden_states)))

    def _rope(self, input_data: InputData, qkv: torch.Tensor, positions):
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        return q, k, v

    def _core(self, input_data: InputData, qkv: torch.Tensor, out=None):
        """Position- and KV-dependent part."""
        q, k, v = self._rope(input_data, qkv, input_data.get_position())
        return self.attn.forward(q, k, v, input_data, out=out)

    def forward_piecewise(self, input_data: InputData, hidden_states, *passthrough):
        """Only the attention kernels run eagerly between captured segments."""
        return attention_forward_piecewise(self, input_data, hidden_states, *passthrough)


class Qwen2DecoderLayer(nn.Module):
    supports_piecewise_cuda_graph = True

    def __init__(
        self, layer_id: int, config, settings, attention_type=Qwen2Attention, mlp_type=Qwen2MLP
    ):
        super().__init__()
        self.self_attn = attention_type(layer_id, config, settings)
        self.mlp = mlp_type(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        # Hand each output projection's all-reduce to the norm that consumes
        # it, so one flashinfer kernel does all-reduce + residual add + norm.
        # ``defer_reduce`` reports whether it could, and ``maybe_fused_norm``
        # falls back to the plain norm when it could not.
        self._fuse_attn = defer_reduce(self.self_attn)
        self._fuse_mlp = defer_reduce(self.mlp)
        # ``_fuse_attn``: this layer's attention left its output un-reduced, so
        # ``post_attention_layernorm`` owns that all-reduce.
        # ``_fuse_input``: whether the tensor arriving at ``input_layernorm`` is
        # still a per-rank partial. That depends on the *predecessor*, not on
        # this layer, so the model sets it after building the stack: layer 0 of
        # any stage always receives a reduced tensor (an embedding, or a value
        # the previous PP stage reduced before sending), and it stays False here
        # so a layer used standalone is safe.
        self._fuse_input = False


    def forward(
        self,
        input_data: InputData,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
    ):
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = maybe_fused_norm(
                hidden_states, residual, self.input_layernorm, self._fuse_input
            )
        hidden_states, residual = run_attention(
            self.self_attn, input_data, hidden_states, residual
        )

        hidden_states, residual = maybe_fused_norm(
            hidden_states, residual, self.post_attention_layernorm, self._fuse_attn
        )
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen2Model(nn.Module):
    def __init__(self, config, settings, decoder_layer_type=Qwen2DecoderLayer):
        super().__init__()
        if is_first_pp_rank() or (config.tie_word_embeddings and is_last_pp_rank()):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
            )
        self.start_layer, self.end_layer = get_pp_layers(config.num_hidden_layers)

        self.layers = nn.ModuleList(
            [
                decoder_layer_type(i, config, settings)
                for i in range(self.start_layer, self.end_layer)
            ]
        )
        self._fuse_tail = link_fused_reduces(self.layers)
        if is_last_pp_rank():
            self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        input_data: InputData,
        hidden_states=None,
        residual=None,
        deepstack_input_embeds=None,
    ):
        """``deepstack_input_embeds``: visual features to add after the first
        layers, one tensor per layer."""
        if is_first_pp_rank() and hidden_states is None:
            hidden_states = self.embed_tokens(input_data.get_tokens())
        deepstack = deepstack_input_embeds or {}
        for layer_idx, layer in enumerate(self.layers, self.start_layer):
            hidden_states, residual = layer(input_data, hidden_states, residual)
            embeds = deepstack.get(f"deepstack_input_embeds_{layer_idx}")
            if embeds is not None:
                # Into the residual, which every rank holds in full. The hidden
                # states may still be a per-rank partial, and the all-reduce
                # would then count the features ``tp_size`` times.
                residual = residual + embeds
        if is_last_pp_rank():
            hidden_states, _ = maybe_fused_norm(
                hidden_states, residual, self.norm, self._fuse_tail
            )
            return hidden_states
        # The final layer's mlp output is a per-rank partial when its reduce was
        # deferred, and it is about to leave this stage: reduce it here, since
        # the next stage's first layer takes the ``residual is None`` branch.
        if self._fuse_tail:
            hidden_states = tensor_model_parallel_all_reduce(hidden_states)
        return hidden_states, residual
        
    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)


class Qwen2ForCausalLM(StandardCausalLMMixin, nn.Module):
    def __init__(self, config, settings, model_type=Qwen2Model):
        super().__init__()
        self.config = config
        self.max_model_len = config.max_position_embeddings
        self.num_kv_heads = config.num_key_value_heads
        # Mixtral-style configs carry ``head_dim: null``.
        self.head_dim = (
            getattr(config, "head_dim", None)
            or config.hidden_size // config.num_attention_heads
        )
        self.model = model_type(config, settings)
        self.num_layers = len(self.model.layers)
        self.start_layer = self.model.start_layer
        self.end_layer = self.model.end_layer
        self.ret_residual = True
        if is_last_pp_rank():
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
            )
            if config.tie_word_embeddings:
                self.lm_head.tie_weights(self.model.embed_tokens)

    def forward(self, input_data: InputData, hidden_states=None, residual=None):
        return self.model(input_data, hidden_states, residual)

    def weight_rules(self):
        """Ordered ``(match, handler)`` table for this rank's parameters.

        Subclasses compose ``super().weight_rules() + [...]`` (or override) to
        add architecture-specific rules. First match wins, mirroring the old
        ``if/elif`` priority.
        """
        return [
            WeightRule(contains("self_attn.qkv_proj"), h_qkv_proj, "qkv_proj"),
            WeightRule(contains("self_attn.o_proj"), h_proj_dim1, "o_proj"),
            WeightRule(contains("gate_up_proj"), h_gate_up, "gate_up_proj"),
            WeightRule(contains("down_proj"), h_proj_dim1, "down_proj"),
            WeightRule(
                contains("embed_tokens", "lm_head"), h_proj_dim0, "embed_lm_head"
            ),
        ]

    def _make_load_context(self, weights):
        """Build the :class:`LoadContext` shared with every handler.

        Reads attention head geometry off layer 0. Dense models leave the MoE
        fields (``expert_map`` / ``num_experts`` / ``pool``) at their ``None``
        defaults; MoE subclasses populate them in their override.
        """
        attn = self.model.layers[0].self_attn
        return LoadContext(
            weights=weights,
            num_heads=attn.num_heads,
            num_kv_heads=attn.num_kv_heads,
            head_dim=attn.head_dim,
        )

    def load_weights(self, weights):
        run_weight_loader(
            self,
            weights,
            self.weight_rules(),
            pp_idx_offset=2,
            start_layer=self.model.start_layer,
            ctx=self._make_load_context(weights),
        )

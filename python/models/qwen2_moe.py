from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from gllm.distributed.parallel_state import (
    get_ep_rank,
    get_ep_size,
    get_tp_size,
    is_dp_attn,
    is_use_ep,
    tensor_model_parallel_all_reduce,
)

from gllm.runtime.input_data import InputData
from gllm.layers.fused_allreduce_norm import defer_reduce, maybe_fused_norm
from gllm.layers.layernorm import RMSNorm
from gllm.layers.moe import FusedMoE, SharedExpertRunner, determine_expert_map

from .qwen2 import Qwen2Attention as Qwen2MoeAttention
from .qwen2 import run_attention
from .qwen2 import Qwen2ForCausalLM
from .qwen2 import Qwen2MLP as Qwen2MoeMLP
from .qwen2 import Qwen2Model
from .utils import dp_ep_moe_routed
from .weight_loader import (
    WeightRule,
    contains,
    make_w13_loader,
    make_w2_loader,
)


class Qwen2MoeSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        quant_config = getattr(config, "moe_quantization_config", None)
        if quant_config is None:
            quant_config = getattr(config, "quantization_config", None)
        self.tp_size = get_tp_size()

        if self.tp_size > config.num_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.num_experts}."
            )

        self.experts = FusedMoE(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            reduce_results=False,
            renormalize=getattr(config, "norm_topk_prob", True),
            quant_config=quant_config,
        )
        self.gate = nn.Linear(
            config.hidden_size, config.num_experts, bias=False, device="cuda"
        )

        if getattr(config, "shared_expert_intermediate_size", 0) > 0:
            self.shared_expert = Qwen2MoeMLP(config, shared_expert=True)
            self.shared_expert_runner = SharedExpertRunner()
            # The shared branch consumes the same input, potentially on an
            # auxiliary stream. Keep the routed result out-of-place so it
            # cannot overwrite that input before the shared GEMMs finish.
            self.experts.inplace = False
            # ``Qwen2MoeMLP.down_proj`` is a ``RowParallelLinear`` that
            # all-reduces by default. We defer the all-reduce to this
            # block's tail (after summing the FusedMoE and shared-expert
            # contributions) so the shared output is not reduced twice
            # under TP > 1 — without this each TP rank's shared
            # contribution would be summed ``tp_size`` times in the final
            # output.
            if self.tp_size > 1:
                self.shared_expert.down_proj.reduce_results = False
        else:
            self.shared_expert = None
        if hasattr(config, "shared_expert_intermediate_size"):
            self.shared_expert_gate = torch.nn.Linear(
                config.hidden_size, 1, bias=False, device="cuda"
            )
        # DP+EP finishes both reductions inside the block. Only the local
        # path can defer a pending TP sum to the next norm via defer_reduce.
        self.use_dp_ep = is_dp_attn() and is_use_ep()
        self.reduce_results = not self.use_dp_ep

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # NOTE: hidden_states can have either 1D or 2D shape.
        orig_shape = hidden_states.shape
        hidden_dim = hidden_states.shape[-1]
        hidden_states = hidden_states.view(-1, hidden_dim)
        if self.use_dp_ep:
            return self._forward_dp_ep(hidden_states, orig_shape)
        if self.shared_expert is not None:

            def routed_forward():
                router_logits = self.gate(hidden_states)
                return self.experts(
                    hidden_states=hidden_states, router_logits=router_logits
                )

            final_hidden_states, (shared_output, shared_gate) = self.shared_expert_runner.run(
                hidden_states, routed_forward, lambda: self._shared_branch(hidden_states)
            )
            if shared_gate is None:
                final_hidden_states = final_hidden_states + shared_output
            else:
                # One pass applies the gate and adds the shared branch.
                final_hidden_states = torch.addcmul(
                    final_hidden_states, shared_gate, shared_output
                )
        else:
            router_logits = self.gate(hidden_states)
            final_hidden_states = self.experts(
                hidden_states=hidden_states, router_logits=router_logits
            )

        if self.tp_size > 1 and self.reduce_results:
            final_hidden_states = tensor_model_parallel_all_reduce(final_hidden_states)

        return final_hidden_states.view(orig_shape)

    def forward_parts(self, hidden_states: torch.Tensor):
        """``(routed, (shared, gate_logits))`` for a caller that applies the
        sigmoid gate and adds the shared expert itself, or ``None`` when this
        block must reduce or sum its branches (tensor parallel, DP+EP, no gated
        shared expert)."""
        if (
            self.shared_expert is None
            or self.shared_expert_gate is None
            or self.use_dp_ep
            or self.tp_size > 1
        ):
            return None
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

        def routed_forward():
            router_logits = self.gate(hidden_states)
            return self.experts(hidden_states=hidden_states, router_logits=router_logits)

        def shared_forward():
            return self.shared_expert(hidden_states), self.shared_expert_gate(hidden_states)

        return self.shared_expert_runner.run(hidden_states, routed_forward, shared_forward)

    def _shared_branch(self, hidden_states: torch.Tensor):
        """Shared expert output and its per-token sigmoid gate (or ``None``)."""
        shared_output = self.shared_expert(hidden_states)
        if self.shared_expert_gate is None:
            return shared_output, None
        return shared_output, F.sigmoid(self.shared_expert_gate(hidden_states))

    def _shared_output(self, hidden_states: torch.Tensor):
        if self.shared_expert is None:
            return None
        shared_output, gate = self._shared_branch(hidden_states)
        return shared_output if gate is None else gate * shared_output

    def _forward_dp_ep(self, hidden_states: torch.Tensor, orig_shape):
        """DP-attention + Expert-Parallel MoE (``EP = DP x TP``).

        Attention already ran data-parallel (this replica holds only its own
        tokens). The routed experts are EP-sharded across the whole DP/TP group,
        so the routed core all-gathers the global batch, runs the local shard,
        EP-all-reduces, and slices this replica's rows back out (see
        :func:`dp_ep_moe_routed`). The dense shared expert runs on local tokens;
        under TP its ``down_proj`` was built with ``reduce_results=False`` so we
        sum its partials over the TP subgroup here (the routed leg's EP all-reduce
        replaces the block's usual trailing TP all-reduce).
        """
        num_tokens = hidden_states.shape[0]
        shared_output = self._shared_output(hidden_states)
        if shared_output is not None and self.tp_size > 1:
            shared_output = tensor_model_parallel_all_reduce(shared_output)

        final_hidden_states = dp_ep_moe_routed(
            self.experts, self.gate, hidden_states, num_tokens
        )
        if shared_output is not None:
            final_hidden_states = final_hidden_states + shared_output

        return final_hidden_states.view(orig_shape)


class Qwen2MoeDecoderLayer(nn.Module):
    supports_piecewise_cuda_graph = True


    def __init__(
        self,
        layer_id,
        config,
        moe_block_type=Qwen2MoeSparseMoeBlock,
        mlp_type=Qwen2MoeMLP,
        attn_type=Qwen2MoeAttention,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = attn_type(layer_id, config)

        # Note: Qwen/Qwen2-57B-A14B-Instruct does not have
        # `mlp_only_layers` in the config.
        mlp_only_layers = (
            [] if not hasattr(config, "mlp_only_layers") else config.mlp_only_layers
        )
        if (layer_id not in mlp_only_layers) and (
            config.num_experts > 0 and (layer_id + 1) % config.decoder_sparse_step == 0
        ):
            self.mlp = moe_block_type(config=config)
        else:
            self.mlp = mlp_type(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        # Hand each output projection's all-reduce to the norm that consumes it
        # so one flashinfer kernel does all-reduce + residual add + norm.
        self._fuse_attn = defer_reduce(self.self_attn)
        self._fuse_mlp = defer_reduce(self.mlp)
        # ``_fuse_input`` is whether the tensor arriving at ``input_layernorm``
        # is still a per-rank partial. That depends on the *predecessor*, not on
        # this layer, so the model sets it after building the stack (see
        # ``_link_fused_reduces``): layer 0 of any stage always receives a
        # reduced tensor -- an embedding, or a value the previous PP stage
        # reduced before sending -- and the default here keeps a standalone
        # layer (the MTP block) safe.
        self._fuse_input = False

    def forward(
        self,
        input_data: InputData,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
    ) -> torch.Tensor:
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


class Qwen2MoeModel(Qwen2Model):
    def __init__(self, config, decoder_layer_type=Qwen2MoeDecoderLayer):
        super().__init__(config, decoder_layer_type)


class Qwen2MoeForCausalLM(Qwen2ForCausalLM):
    def __init__(self, config, model_type=Qwen2MoeModel):
        super().__init__(config, model_type)

    def _resolve_num_experts(self):
        n = getattr(
            self.config, "num_experts", getattr(self.config, "n_routed_experts", None)
        )
        assert n is not None
        return n

    def _make_load_context(self, weights):
        ctx = super()._make_load_context(weights)
        ctx.num_experts = self._resolve_num_experts()
        _, ctx.expert_map = determine_expert_map(
            get_ep_size(), get_ep_rank(), ctx.num_experts
        )
        return ctx

    def expert_weight_rules(self):
        """Routed-expert rules for the standard ``gate_proj``/``up_proj``/
        ``down_proj`` per-expert checkpoint layout (Qwen2/3-MoE, DeepSeek bf16).

        Subclasses with other expert key conventions (Mixtral's ``w1``/``w3``/
        ``w2``, int4 packed) override or extend this.
        """
        return [
            WeightRule(
                contains("w13_weight"),
                make_w13_loader("w13_weight", "gate_proj.weight", "up_proj.weight"),
                "w13_expert",
            ),
            WeightRule(
                contains("w2_weight"),
                make_w2_loader("w2_weight", "down_proj.weight"),
                "w2_expert",
            ),
        ]

    def weight_rules(self):
        # Expert rules first; their FusedMoE param names (``w13_weight`` /
        # ``w2_weight``) are disjoint from the dense base patterns, so order
        # between the two groups is not load-bearing, but keeping experts up
        # front documents that the MoE block is the specialization.
        return self.expert_weight_rules() + super().weight_rules()

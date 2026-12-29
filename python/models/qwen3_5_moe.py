"""Qwen3.5-MoE: hybrid (linear-attention + full-attention) decoder with
sparse-MoE MLPs and FP8 block-quantized linear projections.

This module reuses the GDN / full-attention layer classes from
``qwen3_5.py`` verbatim and only swaps the per-layer dense MLP for a
``Qwen2MoeSparseMoeBlock`` (with the optional shared expert + shared-
expert gate that the Qwen3.5-MoE checkpoint always ships).

The VL wrapper (``Qwen3_5MoeForConditionalGeneration``) is
``Qwen3_5ForConditionalGeneration`` with this language model. The checkpoint's
``mtp.*`` MTP head is loaded when MTP is enabled (its block is a MoE
decoder layer, like every other layer here -- the MoE/dense dispatch is
inside ``Qwen3_5DecoderLayer``).

FP8 block-quant scope:

* Full-attention ``qkv_proj``/``o_proj`` are FP8 (the per-rank component
  sizes 2048/512 and 1024 are all multiples of ``block_n=128``).
* GDN ``in_proj_qkvz`` (qkv+z fused) and ``out_proj`` are FP8; the merged
  parameter shape stays block-aligned because every component is
  ``key_dim/tp_size`` or ``value_dim/tp_size`` rows.
* GDN ``in_proj_ba`` and ``conv1d`` stay in bf16 (sub-block size — the
  Qwen3.5-MoE checkpoint flags them in ``modules_to_not_convert``).
* MoE expert ``w13``/``w2`` are FP8 via ``Fp8MoEMethod``; the shared expert
  and ``lm_head`` follow the per-config quant scheme (FP8 for the shared
  expert, bf16 for ``lm_head``/``embed_tokens`` per the checkpoint).
"""

from __future__ import annotations

from gllm.distributed.parallel_state import (
    get_ep_rank,
    get_ep_size,
)
from gllm.layers.moe import determine_expert_map
from gllm.models.qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5Model,
    _load_gdn_layer_weights,
)
from gllm.models.mtp_utils import load_remapped_weights
from gllm.models.weight_loader import (
    WeightRule,
    contains,
    h_gate_up,
    h_proj_dim0,
    h_proj_dim1,
    h_qkv_proj_gqa,
    h_w13_hybrid,
    h_w2_hybrid,
    make_gdn_pre_pass,
    run_weight_loader,
)


class Qwen3_5MoeLLMForCausalLM(Qwen3_5ForCausalLM):
    """Text-only Qwen3.5-MoE causal LM.

    Inherits the GDN / full-attention plumbing from the dense parent and
    only overrides :meth:`load_weights` to additionally handle the per-
    expert MoE tensors, the shared expert + gate, the router, and the FP8
    block-quant ``weight_scale_inv`` for every quantized linear (including
    the GQA-replicated qkv_proj where ``TP > total_num_kv_heads``).
    """

    def __init__(self, config):
        # The MoE/dense dispatch happens inside ``Qwen3_5DecoderLayer`` via
        # ``_is_moe_text_config``, so the plain ``Qwen3_5Model`` suffices.
        super().__init__(config, model_type=Qwen3_5Model)

    def _make_load_context(self, weights):
        ctx = super()._make_load_context(weights)
        attn = ctx.extra.get("_attn_ref")
        assert attn is not None, "Qwen3.5-MoE expects >=1 full-attn layer"

        num_experts = getattr(self.config, "num_experts", 0)
        if num_experts <= 0:
            raise ValueError(
                "Qwen3_5MoeLLMForCausalLM expects ``num_experts > 0``; got "
                f"{num_experts}. Use Qwen3_5ForCausalLM for the dense variant."
            )
        ctx.num_experts = num_experts
        _, ctx.expert_map = determine_expert_map(
            get_ep_size(), get_ep_rank(), num_experts
        )
        return ctx

    def weight_rules(self):
        # GQA/FP8-aware qkv + hybrid (stacked-or-per-expert, FP8-aware) experts,
        # then the dense rules for o_proj / shared-expert gate_up / down /
        # embed. Router (``mlp.gate.weight``), ``shared_expert_gate`` and
        # q_norm/k_norm fall through to the default verbatim copy.
        return [
            WeightRule(contains("self_attn.qkv_proj"), h_qkv_proj_gqa, "qkv_proj"),
            WeightRule(contains("mlp.experts.w13_weight"), h_w13_hybrid, "w13_expert"),
            WeightRule(contains("mlp.experts.w2_weight"), h_w2_hybrid, "w2_expert"),
            WeightRule(contains("self_attn.o_proj"), h_proj_dim1, "o_proj"),
            WeightRule(contains("gate_up_proj"), h_gate_up, "gate_up_proj"),
            WeightRule(contains("down_proj"), h_proj_dim1, "down_proj"),
            WeightRule(
                contains("embed_tokens", "lm_head"), h_proj_dim0, "embed_lm_head"
            ),
        ]

    def _mtp_pre_pass(self, model, parameters, ctx, update):
        """Load the ``mtp.*`` MTP head; returns the parameter names it filled.

        A pre-pass rather than a second loader run, because the head's
        parameters need a *different key mapping* than everything else: they
        live under ``mtp.*`` in the checkpoint with no ``model.layers.N`` path,
        so the main loop -- which looks each parameter up by its own path --
        cannot resolve them. Reporting them as filled is exactly the contract
        the main loop uses to skip the GDN blocks.

        The head's block is a MoE decoder layer like every other layer here, and
        it loads through THIS class's rule table: the expert handlers derive
        their per-expert keys from the parameter path, so the head's
        ``mtp.layers.0.mlp.experts.w13_weight`` gathers
        ``mtp.layers.0.mlp.experts.<i>.{gate,up}_proj.weight`` from the
        checkpoint the same way the base layers do. ``Qwen3_5MTP._src_key``
        supplies the ``mtp_block.<x>`` -> ``mtp.layers.0.<x>`` remap.
        """
        mtp = getattr(model, "mtp", None)
        if mtp is None:
            return set()
        # The embed/lm_head rule can never match an MTP parameter (the head
        # shares the base model's), so drop it.
        rules = [r for r in self.weight_rules() if r.name != "embed_lm_head"]
        filled = set()

        def _after(name):
            filled.add(f"mtp.{name}")
            update()

        load_remapped_weights(
            mtp,
            rules,
            ctx,
            mtp._src_key,
            skip=lambda name: f"mtp.{name}" not in parameters,
            after=_after,
        )
        return filled

    def load_weights(self, weights, mp_load_progress=None):
        run_weight_loader(
            self,
            weights,
            self.weight_rules(),
            mp_load_progress,
            pp_idx_offset=2,
            start_layer=self.start_layer,
            ctx=self._make_load_context(weights),
            pre_passes=[
                make_gdn_pre_pass(self.GDN_SUBS, _load_gdn_layer_weights),
                self._mtp_pre_pass,
            ],
        )



# ---------------------------------------------------------------------------
# Qwen3_5MoeForConditionalGeneration (VL wrapper)
# ---------------------------------------------------------------------------


class Qwen3_5MoeForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    """Qwen3.5-MoE-VL: Qwen3-VL vision tower + Qwen3.5-MoE hybrid text LM.

    ``quantization_config``, which FP8 checkpoints carry at the top level only,
    has been mirrored onto ``config.text_config`` by
    :func:`gllm.runtime.model_loader.propagate_quantization_config`.
    """

    def __init__(self, config):
        super().__init__(config, language_model_type=Qwen3_5MoeLLMForCausalLM)

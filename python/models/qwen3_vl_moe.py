from .qwen3_moe import Qwen3MoeForCausalLM
from .qwen3_vl import Qwen3VLForConditionalGeneration
from .weight_loader import (
    WeightRule,
    contains,
    make_w13_stacked_loader,
    make_w2_stacked_loader,
)


class Qwen3MoeLLMForCausalLM(Qwen3MoeForCausalLM):
    def expert_weight_rules(self):
        # Qwen3-VL-MoE pre-stacks experts: ``gate_up_proj`` (E, H, 2I) and
        # ``down_proj`` (E, I, H) single tensors instead of per-expert keys.
        return [
            WeightRule(
                contains("w13_weight"),
                make_w13_stacked_loader("w13_weight", "gate_up_proj"),
                "w13_stacked",
            ),
            WeightRule(
                contains("w2_weight"),
                make_w2_stacked_loader("w2_weight", "down_proj"),
                "w2_stacked",
            ),
        ]



class Qwen3VLMoeForConditionalGeneration(Qwen3VLForConditionalGeneration):
    def __init__(self, config, settings):
        super().__init__(config, settings, language_model_type=Qwen3MoeLLMForCausalLM)

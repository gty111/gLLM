from .qwen2_moe import Qwen2MoeDecoderLayer, Qwen2MoeForCausalLM, Qwen2MoeModel
from .qwen3 import Qwen3Attention


class Qwen3MoeDecoderLayer(Qwen2MoeDecoderLayer):
    def __init__(self, layer_id, config, settings):
        super().__init__(layer_id, config, settings, attention_type=Qwen3Attention)


class Qwen3MoeModel(Qwen2MoeModel):
    def __init__(self, config, settings):
        super().__init__(config, settings, decoder_layer_type=Qwen3MoeDecoderLayer)


class Qwen3MoeForCausalLM(Qwen2MoeForCausalLM):
    def __init__(self, config, settings):
        super().__init__(config, settings, model_type=Qwen3MoeModel)

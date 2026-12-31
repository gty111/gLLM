from gllm.layers.rotary_embedding import (
    LinearScalingRotaryEmbedding,
    Llama3RotaryEmbedding,
    RotaryEmbedding,
)

from .qwen2 import Qwen2Attention, Qwen2DecoderLayer, Qwen2ForCausalLM, Qwen2Model


class LlamaAttention(Qwen2Attention):
    def __init__(self, layer_id: int, config, settings):
        super().__init__(layer_id, config, settings, qkv_bias=False)

    def _make_rotary_emb(self, config, settings, rope_scaling):
        limit = config.max_position_embeddings
        dims = (self.head_dim, self.head_dim)
        if rope_scaling is None:
            return RotaryEmbedding(*dims, limit, self.rope_theta, True)
        kind = rope_scaling.get("type") or rope_scaling["rope_type"]
        if kind == "llama3":
            return Llama3RotaryEmbedding(
                *dims,
                limit if settings.max_seq_len is None else settings.max_seq_len,
                self.rope_theta,
                True,
                rope_scaling["factor"],
                rope_scaling["low_freq_factor"],
                rope_scaling["high_freq_factor"],
                rope_scaling["original_max_position_embeddings"],
            )
        if kind == "linear":
            return LinearScalingRotaryEmbedding(
                *dims, limit, self.rope_theta, True, rope_scaling["factor"])
        raise ValueError(f"unsupported rope scaling {kind!r}")


class LlamaDecoderLayer(Qwen2DecoderLayer):
    def __init__(self, layer_id: int, config, settings):
        super().__init__(layer_id, config, settings, attention_type=LlamaAttention)


class LlamaModel(Qwen2Model):

    def __init__(self, config, settings):
        super().__init__(config, settings, LlamaDecoderLayer)


class LlamaForCausalLM(Qwen2ForCausalLM):

    def __init__(self, config, settings):
        super().__init__(config, settings, LlamaModel)

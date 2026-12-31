import torch

from gllm.layers.layernorm import RMSNorm
from gllm.layers.ops.qk_norm import fused_qk_norm_inplace
from gllm.layers.rotary_embedding import RotaryEmbedding
from gllm.runtime.input_data import InputData

from .qwen2 import Qwen2Attention, Qwen2DecoderLayer, Qwen2ForCausalLM, Qwen2Model

try:
    from sgl_kernel import fused_qk_norm_rope as _sgl_fused_qk_norm_rope
except ImportError:
    _sgl_fused_qk_norm_rope = None


class Qwen3Attention(Qwen2Attention):
    """Qwen2's attention with an RMS norm on each head of q and k."""

    default_rope_theta = 1000000.0

    def __init__(self, layer_id, config, settings):
        super().__init__(layer_id, config, settings, qkv_bias=getattr(config, "attention_bias", False))
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)

        # `sgl_kernel.fused_qk_norm_rope` fuses 2 x RMSNorm + RoPE into one
        # kernel pass, eliminating 2 RMSNorm launches + the standalone RoPE
        # kernel per layer. Constraints (mirrored from sgl Qwen3 path):
        #   - vanilla RoPE only (MRoPE / YaRN / Llama3 scaling fall back),
        #   - head_dim in {64, 128, 256} (kernel template constraint),
        #   - dtype == bfloat16 (kernel only ships a bf16 specialization).
        # Decided once at __init__ to keep `forward` branch-free.
        self._use_fused_qk_norm_rope = (
            _sgl_fused_qk_norm_rope is not None
            and type(self.rotary_emb) is RotaryEmbedding
            and self.head_dim in (64, 128, 256)
        )

    def _rope(self, input_data: InputData, qkv: torch.Tensor, positions):
        """q/k norm and RoPE over every row of ``qkv``."""
        if self._use_fused_qk_norm_rope and qkv.dtype == torch.bfloat16:
            # Operates in-place on qkv; layout is [q | k | v] along the last
            # dim, which matches QKVParallelLinear's output. The kernel
            # computes inv_freq on-the-fly from `base` (no cos_sin cache
            # lookup), so we skip materializing self.rotary_emb.cos_sin_cache.
            positions = (
                positions.view(-1).to(dtype=torch.int32, device=qkv.device).contiguous()
            )
            _sgl_fused_qk_norm_rope(
                qkv,
                self.num_heads,
                self.num_kv_heads,
                self.num_kv_heads,
                self.head_dim,
                self.q_norm.variance_epsilon,
                self.q_norm.weight,
                self.k_norm.weight,
                float(self.rope_theta),
                True,  # is_neox_style; Qwen3 RoPE is always NeoX-style.
                positions,
                1.0,
                0.0,
                0.0,
                1.0,
            )
            return qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        # One launch, in place on the q and k columns of ``qkv``.
        fused_qk_norm_inplace(
            q,
            k,
            self.q_norm.weight,
            self.k_norm.weight,
            self.q_norm.variance_epsilon,
        )
        q, k = self.rotary_emb(positions, q, k)
        return q, k, v


class Qwen3DecoderLayer(Qwen2DecoderLayer):
    def __init__(self, layer_id, config, settings):
        super().__init__(layer_id, config, settings, attention_type=Qwen3Attention)


class Qwen3Model(Qwen2Model):
    def __init__(self, config, settings):
        super().__init__(config, settings, decoder_layer_type=Qwen3DecoderLayer)


class Qwen3ForCausalLM(Qwen2ForCausalLM):
    def __init__(self, config, settings):
        super().__init__(config, settings, model_type=Qwen3Model)

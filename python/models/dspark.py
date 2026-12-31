"""DSpark draft models: a block of Qwen3-style layers plus a Markov head.

One definition covers every checkpoint of this structure, whatever target it
was trained for: SpecForge's (``RadixArk/Qwen3.8-27B-DSpark``) and
speculators' (``RedHatAI/*-speculator.dspark``) name the same tensors and
differ in how ``config.json`` spells them (:class:`DSparkConfig`).

Two details are easy to get subtly wrong:

* **The draft block is dual-source.**  ``q`` comes from the noisy block alone
  while ``k``/``v`` come from ``cat([target context, noisy block])``, so a
  fused ``qkv_proj`` cannot express it and the projections stay separate.
* **Every noisy row proposes the token after it**, including the first, whose
  input is the anchor. Verification consumes the anchor plus the proposals, so
  its width is one larger than the noisy block.

The context K/V lives in extra layers of the target's paged cache: rows are
written once, by :meth:`DSparkDraftModel.write_context_kv`, and the noisy
block is attended against them and dropped. A confidence head is not used.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from gllm.distributed.parallel_state import (
    get_tp_size,
    tensor_model_parallel_all_reduce,
)
from gllm.layers.layernorm import RMSNorm
from gllm.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from gllm.layers.rotary_embedding import YaRNScalingRotaryEmbedding
from gllm.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from gllm.models.qwen2 import Qwen2MLP
from gllm.models.weight_loader import (
    LoadContext,
    WeightRule,
    contains,
    h_gate_up,
    h_proj_dim0,
    h_proj_dim1,
    run_weight_loader,
)
from gllm.models.weight_utils import get_tensor_from_dict


if TYPE_CHECKING:
    from gllm.runtime.cache_segments import Segment


@dataclass(frozen=True)
class DSparkConfig:
    """What the draft model needs of a checkpoint's ``config.json``."""

    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    num_hidden_layers: int
    rms_norm_eps: float
    vocab_size: int
    # The most tokens one block proposes.
    block_size: int
    # Zero-based target layers whose output the draft reads.
    target_layer_ids: tuple[int, ...]
    mask_token_id: int
    markov_rank: int
    rope_theta: float
    max_position_embeddings: int
    rope_scaling: dict[str, Any] | None = None
    # Per layer, how many tokens up to its own a row attends; ``None``: all.
    sliding_windows: tuple[int | None, ...] = ()
    # Whether a noisy row attends only the ones before it.
    causal: bool = False

    @property
    def target_hidden_size(self) -> int:
        """Width of the concatenated target-hidden taps ``fc`` consumes."""
        return len(self.target_layer_ids) * self.hidden_size

    @classmethod
    def load(cls, path: str) -> "DSparkConfig":
        with open(os.path.join(path, "config.json"), encoding="utf-8") as stream:
            return cls.from_dict(json.load(stream))

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DSparkConfig":
        if raw.get("speculators_model_type") is not None:
            return cls._from_speculators(raw)
        # SpecForge mirrors the draft's fields in a nested block, which some
        # derived configs lack.
        dspark = raw.get("dspark_config") or raw.get("dflash_config") or {}
        fields = {**raw, **dspark}
        layer_ids = fields.get("target_layer_ids")
        if layer_ids is None:
            if raw.get("num_target_layers") is None:
                raise ValueError(
                    "a DSpark config needs target_layer_ids or num_target_layers to "
                    "know which target layers to read")
            layer_ids = _spread_target_layers(raw["num_target_layers"], raw["num_hidden_layers"])
        return cls._build(
            raw, fields, layer_ids, block_size=raw["block_size"], causal=False,
            rope_scaling=raw.get("rope_scaling"), rope_theta=raw.get("rope_theta", 10000.0))

    @classmethod
    def _from_speculators(cls, raw: dict[str, Any]) -> "DSparkConfig":
        if raw["speculators_model_type"] != "dspark":
            raise ValueError(f"not a DSpark checkpoint: {raw['speculators_model_type']!r}")
        layers = raw["transformer_layer_config"]
        rope = layers.get("rope_parameters") or {}
        scaled = rope.get("rope_type", "default") != "default"
        # Its layer ids count the embedding as 0. Without ``sample_from_anchor``
        # the anchor row proposes nothing.
        if not raw.get("sample_from_anchor", False):
            raise ValueError("DSpark checkpoints without sample_from_anchor are not supported")
        return cls._build(
            layers, raw, [i - 1 for i in raw["aux_hidden_state_layer_ids"]],
            block_size=raw["block_size"], causal=not raw.get("sliding_window_non_causal", True),
            rope_scaling=rope if scaled else None,
            rope_theta=rope.get("rope_theta", layers.get("rope_theta", 10000.0)))

    @classmethod
    def _build(cls, layers, fields, layer_ids, *, block_size, causal, rope_scaling, rope_theta):
        """``layers`` describes the decoder layers, ``fields`` the draft."""
        if fields.get("mask_token_id") is None:
            raise ValueError("a DSpark config needs mask_token_id, the token noisy rows embed")
        if fields.get("markov_head_type", "vanilla") != "vanilla":
            raise ValueError(f"unsupported DSpark markov head {fields['markov_head_type']!r}")
        vocab = layers["vocab_size"]
        if (fields.get("draft_vocab_size") or vocab) != vocab:
            raise ValueError("DSpark checkpoints with a pruned vocabulary are not supported")
        if rope_scaling and rope_scaling.get("rope_type", rope_scaling.get("type")) != "yarn":
            raise ValueError(f"unsupported DSpark rope scaling {rope_scaling}")
        count = layers["num_hidden_layers"]
        kinds = layers.get("layer_types") or ["full_attention"] * count
        window = layers.get("sliding_window")
        if "sliding_attention" in kinds and not window:
            raise ValueError("DSpark sliding attention needs a sliding_window")
        return cls(
            hidden_size=layers["hidden_size"],
            num_attention_heads=layers["num_attention_heads"],
            num_key_value_heads=layers["num_key_value_heads"],
            head_dim=layers.get("head_dim") or layers["hidden_size"] // layers["num_attention_heads"],
            intermediate_size=layers["intermediate_size"],
            num_hidden_layers=count,
            rms_norm_eps=layers["rms_norm_eps"],
            vocab_size=vocab,
            block_size=int(block_size),
            target_layer_ids=tuple(int(i) for i in layer_ids),
            mask_token_id=int(fields["mask_token_id"]),
            markov_rank=int(fields.get("markov_rank", 0)),
            rope_theta=float(rope_theta),
            max_position_embeddings=int(layers.get("max_position_embeddings", 8192)),
            rope_scaling=rope_scaling,
            sliding_windows=tuple(window if k == "sliding_attention" else None for k in kinds),
            causal=causal,
        )


def _spread_target_layers(num_target_layers: int, num_draft_layers: int) -> list[int]:
    """Evenly spaced target taps, matching SpecForge's own default.

    Used only when a config omits ``target_layer_ids``; the published
    checkpoint spells the list out (``[5, 19, 33, 47, 61]``), so this is a
    safety net rather than the normal path.
    """
    if num_draft_layers <= 1:
        return [num_target_layers // 2]
    start, end = 1, num_target_layers - 3
    span = end - start
    return [
        int(round(start + (i * span) / (num_draft_layers - 1)))
        for i in range(num_draft_layers)
    ]


class DSparkTapProjection(ReplicatedLinear):
    """The columns of the checkpoint's ``fc`` for the taps of one pipeline
    stage, ``layer_ids`` (possibly none). The stages' outputs, and under TP
    the ranks', sum to the projected context.
    """

    def __init__(self, config: DSparkConfig, layer_ids: tuple[int, ...]) -> None:
        super().__init__(len(layer_ids) * config.hidden_size, config.hidden_size, bias=False)
        self.layer_ids = layer_ids
        self._columns = [config.target_layer_ids.index(i) for i in layer_ids]

    @torch.no_grad()
    def load_columns(self, weight: torch.Tensor) -> None:
        """Copy this stage's columns of the whole ``fc``."""
        hidden = self.weight.shape[0]
        for at, column in enumerate(self._columns):
            self.weight[:, at * hidden:(at + 1) * hidden].copy_(
                weight[:, column * hidden:(column + 1) * hidden])


class DSparkMarkovHead(nn.Module):
    """Low-rank previous-token logit bias (SpecForge ``VanillaMarkovHead``).

    ``markov_w2`` is stored ``[vocab, rank]`` in the checkpoint, i.e. a
    ``Linear(rank -> vocab)``, which is what ``ParallelLMHead`` exposes.
    """

    def __init__(self, vocab_size: int, markov_rank: int) -> None:
        super().__init__()
        self.markov_rank = markov_rank
        self.markov_w1 = VocabParallelEmbedding(vocab_size, markov_rank)
        self.markov_w2 = ParallelLMHead(vocab_size, markov_rank)


class DSparkAttention(nn.Module):
    """Dual-source GQA: ``q`` from the draft block, ``k``/``v`` from context too.

    Mirrors SpecForge's ``Qwen3DFlashAttention._compute_qkv``: the keys are
    ordered *context first, then draft*, ``k_norm`` sees both halves, and RoPE
    is applied to ``q`` at the draft positions while ``k`` gets the full
    context-plus-draft position range.
    """

    def __init__(self, config: DSparkConfig, window: int | None = None) -> None:
        super().__init__()
        self.window, self.causal = window, config.causal
        tp_size = get_tp_size()
        if config.num_attention_heads % tp_size:
            raise ValueError(
                f"num_attention_heads ({config.num_attention_heads}) must be "
                f"divisible by TP size ({tp_size})"
            )
        self.total_num_heads = config.num_attention_heads
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim**-0.5

        # Separate projections on purpose: ``q`` reads the draft block while
        # ``k``/``v`` read context ++ draft, so they cannot share an input.
        self.q_proj = ColumnParallelLinear(
            config.hidden_size,
            self.total_num_heads * self.head_dim,
            bias=False,
        )
        self.k_proj = ColumnParallelLinear(
            config.hidden_size,
            self.total_num_kv_heads * self.head_dim,
            bias=False,
        )
        self.v_proj = ColumnParallelLinear(
            config.hidden_size,
            self.total_num_kv_heads * self.head_dim,
            bias=False,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
        )
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)

    def _project_kv(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``[B, S, H]`` -> normalised, unrotated ``k``/``v`` ``[B, kvh, S, d]``."""
        batch, length = x.shape[:-1]
        k = self.k_proj(x).view(batch, length, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(batch, length, self.num_kv_heads, self.head_dim)
        return self.k_norm(k).transpose(1, 2), v.transpose(1, 2)

    def prefill_context(
        self,
        context: torch.Tensor,
        positions: torch.Tensor,
        rotary_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project the prompt's context once and hand it back ready to cache."""
        k, v = self._project_kv(context)
        return _rotate(k, rotary_cache, positions), v

    def forward(
        self,
        hidden_states: torch.Tensor,
        cached_k: torch.Tensor,
        cached_v: torch.Tensor,
        noise_positions: torch.Tensor,
        rotary_cache: torch.Tensor,
        block_rows: torch.Tensor,
        seq_lens_rows: torch.Tensor,
    ) -> torch.Tensor:
        """Noise block over a nonempty paged history, with device-only metadata.

        ``block_rows`` / ``seq_lens_rows`` hold one page-table row and history
        length per noise row (``B * noise_width``). Shapes depend only on the
        batch, so the call is CUDA-graph capturable.
        """
        from gllm.layers.ops.merge_attn_states import merge_attn_states
        from gllm.layers.ops.triton_decode_attention import decode_attention_fwd

        batch, query_len = hidden_states.shape[:-1]
        q = self.q_proj(hidden_states).view(batch, query_len, self.num_heads, self.head_dim)
        q = _rotate(self.q_norm(q).transpose(1, 2), rotary_cache, noise_positions)
        k_noise, v_noise = self._project_kv(hidden_states)
        k_noise = _rotate(k_noise, rotary_cache, noise_positions)

        noise_k = _repeat_kv(k_noise, self.num_key_value_groups)
        noise_v = _repeat_kv(v_noise, self.num_key_value_groups)
        scores = torch.matmul(q.float(), noise_k.float().transpose(-1, -2)) * self.scaling
        if self.causal:
            scores = scores.masked_fill(
                torch.ones(query_len, query_len, dtype=torch.bool, device=q.device).triu(1),
                float("-inf"))
        # A window ends at the row's own token, and holds the whole block.
        first = None
        if self.window is not None:
            first = (noise_positions.view(-1) + 1 - self.window).clamp_(min=0).to(torch.int32)
        noise_output = torch.matmul(scores.softmax(-1), noise_v.float()).to(q.dtype)
        rows = batch * query_len
        query = q.transpose(1, 2).reshape(rows, self.num_heads, self.head_dim).contiguous()
        history_output = torch.empty_like(query)
        history_lse = torch.empty(rows, self.num_heads, device=q.device, dtype=torch.float32)
        num_splits = 4
        scratch = torch.empty(
            rows, self.num_heads, num_splits, self.head_dim + 1,
            device=q.device, dtype=torch.float32,
        )
        decode_attention_fwd(
            query, cached_k, cached_v, history_output, history_lse,
            block_rows, seq_lens_rows, scratch, num_splits, self.scaling,
            cached_k.shape[1], first,
        )
        merged = torch.empty_like(history_output)
        merge_attn_states(
            merged, history_output, history_lse,
            noise_output.transpose(1, 2).reshape(rows, self.num_heads, self.head_dim).contiguous(),
            scores.logsumexp(-1).transpose(1, 2).reshape(rows, self.num_heads).contiguous(),
        )
        return self.o_proj(merged.view(batch, query_len, -1))


class DSparkDecoderLayer(nn.Module):
    """Pre-norm residual block: dual-source attention then a SwiGLU MLP."""

    def __init__(self, config: DSparkConfig, window: int | None = None) -> None:
        super().__init__()
        self.self_attn = DSparkAttention(config, window)
        self.mlp = Qwen2MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )

    def forward(self, hidden_states, cached_k, cached_v, noise_positions,
                rotary_cache, block_rows, seq_lens_rows):
        residual = hidden_states
        hidden_states = self.self_attn(
            self.input_layernorm(hidden_states), cached_k, cached_v,
            noise_positions, rotary_cache, block_rows, seq_lens_rows,
        )
        hidden_states = residual + hidden_states
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class DSparkDraftModel(nn.Module):
    """A DSpark draft network over the target's paged K/V."""

    def __init__(
        self,
        config: DSparkConfig,
        *,
        embed: nn.Module,
        lm_head: nn.Module | None = None,
        speculative_num_draft_tokens: int | None = None,
        tap_layer_ids: tuple[int, ...] | None = None,
    ) -> None:
        # Validate before constructing CUDA modules. The checkpoint config is
        # immutable; only this model instance's fixed execution width changes.
        if type(config.block_size) is not int or config.block_size < 1:
            raise ValueError("checkpoint block_size must be a positive integer")
        width = config.block_size if speculative_num_draft_tokens is None else speculative_num_draft_tokens
        if type(width) is not int or not 1 <= width <= config.block_size:
            raise ValueError("speculative_num_draft_tokens must be an integer in [1, checkpoint block_size]")
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        # Every noisy row predicts one proposal, including the anchor row.
        # The verifier also consumes the anchor id, so its width is one larger.
        self._speculative_num_draft_tokens = width
        self.mask_token_id = config.mask_token_id

        # The drafter ships no vocabulary: both of these belong to the target
        # and are held in lists so they are not registered a second time.
        self._embed = [embed]
        self._lm_head = [lm_head]

        self.fc = DSparkTapProjection(
            config, config.target_layer_ids if tap_layer_ids is None else tap_layer_ids)
        self.hidden_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.layers = nn.ModuleList(
            DSparkDecoderLayer(config, window)
            for window in config.sliding_windows or (None,) * config.num_hidden_layers
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.markov_head = DSparkMarkovHead(
            config.vocab_size, config.markov_rank
        )
        self.rotary_emb = _build_rope(config)

    @property
    def block_size(self) -> int:
        """Fixed runtime proposal count; config.block_size retains the checkpoint value."""
        return self._speculative_num_draft_tokens

    @property
    def noise_width(self) -> int:
        """Each noisy row predicts one proposal, including the anchor input row."""
        return self._speculative_num_draft_tokens

    # -- internals ---------------------------------------------------------

    def _embed_noise(self, anchors: torch.Tensor) -> torch.Tensor:
        """Anchor token ids ``[B]`` -> the ``noise_width``-row embedding block."""
        block = anchors.new_full(
            (anchors.shape[0], self.noise_width), self.mask_token_id
        )
        block[:, 0] = anchors
        return self._embed[0](block)

    # -- drafter API over the target's KV segment ------------------------

    def kv_layer_views(self, segment: Segment, base_layer: int):
        """Per-layer ``(k, v)`` views of the target segment's extra layers.

        The draft owns layers ``base_layer .. base_layer + num_layers`` of the
        target KV segment and shares its page tables and slot mapping. Its
        K/V geometry must have the target's bytes per token per layer.
        """
        heads, dim = self.layers[0].self_attn.num_kv_heads, self.config.head_dim
        views = []
        for index in range(len(self.layers)):
            k_cache = segment.k_cache[base_layer + index]
            v_cache = segment.v_cache[base_layer + index]
            if k_cache.shape[-2] * k_cache.shape[-1] != heads * dim:
                raise ValueError("draft K/V geometry does not match the target KV layer")
            views.append((
                k_cache.view(*k_cache.shape[:-2], heads, dim),
                v_cache.view(*v_cache.shape[:-2], heads, dim),
            ))
        return views

    @torch.no_grad()
    def write_context_kv(self, context, positions, slot_mapping, kv_views) -> None:
        """Write draft K/V for target rows from their projected taps.

        ``context`` is this TP rank's share of ``fc(taps)``, ``[rows, H]`` in
        target query order;
        ``positions`` / ``slot_mapping`` are the target forward's. Slots < 0
        (padding) are skipped. Device-only, so CUDA-graph capturable.
        """
        from gllm.layers.ops.cache_kernels import reshape_and_cache_flash

        if get_tp_size() > 1:
            context = tensor_model_parallel_all_reduce(context)
        context = self.hidden_norm(context.unsqueeze(0))
        for layer, (k_cache, v_cache) in zip(self.layers, kv_views):
            key, value = layer.self_attn.prefill_context(
                context, positions, self.rotary_emb.cos_sin_cache
            )
            key = key[0].transpose(0, 1).contiguous()
            value = value[0].transpose(0, 1).contiguous()
            reshape_and_cache_flash(key, value, k_cache, v_cache, slot_mapping)

    @torch.no_grad()
    def propose(self, anchors, context_lens, block_table, kv_views) -> torch.Tensor:
        """Greedy proposals ``[B, k]`` after each anchor, all on the device.

        ``anchors[b]`` sits at position ``context_lens[b]`` (> 0); the history
        ``[0, context_lens[b])`` is in the draft K/V, addressed by
        ``block_table[b]``. Shapes depend only on ``B``: CUDA-graph capturable.
        """
        hidden = self.noise_hidden(anchors, context_lens, block_table, kv_views)
        return self.greedy_proposals(hidden, anchors)

    @torch.no_grad()
    def greedy_proposals(self, hidden, anchors) -> torch.Tensor:
        """Greedy LM-head + Markov chain over normed noise hidden ``[B, k, H]``."""
        return self.chain_proposals(
            self._lm_head[0](hidden), anchors, lambda logits: logits.argmax(dim=-1)
        )

    def markov_bias(self, prev_token_ids: torch.Tensor) -> torch.Tensor:
        """``[B]`` previous tokens -> ``[B, vocab]`` additive logit bias."""
        return self.markov_head.markov_w2(self.markov_head.markov_w1(prev_token_ids))

    @torch.no_grad()
    def chain_proposals(self, logits, anchors, pick) -> torch.Tensor:
        """Draw ``k`` proposals left to right from per-position ``logits``.

        Position ``j``'s logits get the Markov bias of the token actually
        drawn at ``j - 1`` (the anchor for ``j = 0``); ``pick`` maps the biased
        ``[B, vocab]`` logits to ``[B]`` tokens (argmax, or a sampler that
        also records its proposal distribution).
        """
        proposals = anchors.new_empty((anchors.shape[0], self.block_size))
        prev = anchors
        for position in range(self.block_size):
            prev = pick(logits[:, position] + self.markov_bias(prev)).to(anchors.dtype)
            proposals[:, position] = prev
        return proposals

    @torch.no_grad()
    def noise_hidden(self, anchors, context_lens, block_table, kv_views) -> torch.Tensor:
        """Normed noise-block hidden ``[B, k, H]`` over the paged history."""
        width = self.noise_width
        offsets = torch.arange(width, device=anchors.device, dtype=torch.int64)
        noise_positions = context_lens.to(torch.int64)[:, None] + offsets
        block_rows = block_table.repeat_interleave(width, dim=0)
        seq_lens_rows = context_lens.to(torch.int32).repeat_interleave(width)
        hidden = self._embed_noise(anchors)
        rotary = self.rotary_emb.cos_sin_cache
        for layer, (k_cache, v_cache) in zip(self.layers, kv_views):
            hidden = layer(
                hidden, k_cache, v_cache, noise_positions, rotary, block_rows, seq_lens_rows,
            )
        return self.norm(hidden)

    @torch.no_grad()
    def load_weights(self, weights) -> None:
        """Load the standalone draft checkpoint through the shared mapping."""
        mapping = DSparkMapping(self)
        run_weight_loader(
            self,
            weights,
            mapping.weight_rules(),
            pp_idx_offset=1,
            start_layer=0,
            ctx=mapping.load_context(weights),
        )


def _rope_cache_length(config: DSparkConfig) -> int:
    """Pre-scaling length to hand YaRN so its cache spans the serving window.

    ``YaRNScalingRotaryEmbedding`` builds ``max_position_embeddings *
    scaling_factor`` cache rows, so this argument must be the length *before*
    scaling.  Passing the already-extended ``config.max_position_embeddings``
    multiplies the window a second time: at the published 262144 x 32 that asks
    for 8.4M rows (~4 GiB) where the serving window needs 262144 (~128 MiB).
    DeepSeek-V3.2 avoids the same trap by passing
    ``original_max_position_embeddings``.
    """
    scaling = config.rope_scaling or {}
    original = scaling.get("original_max_position_embeddings")
    if original is not None:
        return int(original)
    # No pre-scaling length in the config: undo the factor instead of applying
    # it, so the cache still lands on the serving window.
    factor = float(scaling.get("factor", 1.0))
    return max(int(config.max_position_embeddings / max(factor, 1.0)), 1)


def _build_rope(config: DSparkConfig) -> YaRNScalingRotaryEmbedding:
    """Qwen's generic YaRN: one ``mscale`` term, no DeepSeek ratio form."""
    scaling = config.rope_scaling or {}
    return YaRNScalingRotaryEmbedding(
        config.head_dim,
        config.head_dim,
        _rope_cache_length(config),
        config.rope_theta,
        True,  # neox / half-split, matching HF's ``rotate_half``
        float(scaling.get("factor", 1.0)),
        beta_fast=int(scaling.get("beta_fast", 32)),
        beta_slow=int(scaling.get("beta_slow", 1)),
    )


def _cos_sin(
    cache: torch.Tensor, positions: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Index shared [S] or request-specific [B, S] positions into cos/sin.

    gLLM's ``RotaryEmbedding`` applies RoPE through a fused op that takes one
    position tensor for *both* q and k.  The dual-source block cannot use it:
    ``q`` sits on the draft positions only while ``k`` spans context ++ draft.
    Reading the same cache the op would (YaRN's ``mscale`` is baked into it)
    and rotating the two with different slices is equivalent.

    Positions can exceed ``max_position_embeddings``; the YaRN cache is built
    for ``max_position_embeddings * scaling_factor`` entries to cover that.
    """
    freqs = cache[positions].to(dtype)
    cos_half, sin_half = freqs.chunk(2, dim=-1)
    # gLLM stores ``cat(cos, sin)`` with each half only ``head_dim // 2`` wide
    # (the fused op expands them internally).  ``_rotate`` uses HF's
    # ``rotate_half`` form, which wants both at full width -- duplicating each
    # half is the same rotation, written the other way round.
    cos = torch.cat([cos_half, cos_half], dim=-1)
    sin = torch.cat([sin_half, sin_half], dim=-1)
    if positions.ndim == 2:
        return cos[:, None], sin[:, None]
    return cos[None, None], sin[None, None]


def _rotate(
    x: torch.Tensor, cache: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """Apply RoPE to ``x`` at ``positions``, reading gLLM's rotary cache.

    SpecForge rotates ``cat([context, draft])`` in one call and lets ``q`` take
    the tail slice; rotating each source with its own positions is the same
    rotation and is what the dual-source layout needs.
    """
    cos, sin = _cos_sin(cache, positions, x.dtype)
    return x * cos + _rotate_half(x) * sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Half-split rotation, matching HF's ``rotate_half`` / neox style."""
    first, second = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-second, first), dim=-1)


def _repeat_kv(x: torch.Tensor, groups: int) -> torch.Tensor:
    if groups == 1:
        return x
    return x.repeat_interleave(groups, dim=1)


class DSparkMapping:
    """How the drafter's standalone ``model.safetensors`` is sharded.

    Its keys are the module paths. ``q_proj`` / ``k_proj`` / ``v_proj`` stay
    separate rather than fused into ``qkv_proj`` because the dual-source
    attention projects them from different tensors. Only the MLP fuses.
    """

    def __init__(self, draft: Any = None) -> None:
        # Only ``load_context`` needs the module.
        self.draft = draft

    def weight_rules(self) -> list[WeightRule]:
        return [
            # -- attention / MLP projections ------------------------------
            WeightRule(contains("self_attn.q_proj"), h_proj_dim0, "q_proj"),
            WeightRule(contains("self_attn.k_proj"), h_proj_dim0, "k_proj"),
            WeightRule(contains("self_attn.v_proj"), h_proj_dim0, "v_proj"),
            WeightRule(contains("self_attn.o_proj"), h_proj_dim1, "o_proj"),
            WeightRule(contains("mlp.gate_up_proj"), h_gate_up, "gate_up_proj"),
            WeightRule(contains("mlp.down_proj"), h_proj_dim1, "down_proj"),
            # -- Markov tables: vocab-parallel, one shard per rank ---------
            WeightRule(contains("markov_w"), _h_markov_vocab_shard, "markov"),
            WeightRule(lambda key: key == "fc.weight", _h_tap_columns, "fc"),
            # -- the norms are replicated ---------------------------------
            WeightRule(lambda _: True, _h_replicated, "replicated"),
        ]

    def load_context(self, weights: dict[str, Any]) -> LoadContext:
        """Head geometry for the projections, plus the Markov shard maps."""
        attn = self.draft.layers[0].self_attn
        return LoadContext(
            weights=weights,
            num_heads=attn.num_heads,
            num_kv_heads=attn.num_kv_heads,
            head_dim=attn.head_dim,
            extra={
                "fc": self.draft.fc,
                "vocab_shards": {
                    "markov_head.markov_w1.weight": (
                        self.draft.markov_head.markov_w1.shard_indices
                    ),
                    "markov_head.markov_w2.weight": (
                        self.draft.markov_head.markov_w2.shard_indices
                    ),
                }
            },
        )


def _h_tap_columns(ctx: LoadContext, key: str, param: Any) -> None:
    ctx.extra["fc"].load_columns(get_tensor_from_dict(ctx.weights, key))


def _h_replicated(ctx: LoadContext, key: str, param: Any) -> None:
    """Whole tensor on every rank."""
    param.copy_(get_tensor_from_dict(ctx.weights, key))


def _h_markov_vocab_shard(ctx: LoadContext, key: str, param: Any) -> None:
    """Copy this rank's vocabulary window of a Markov table.

    Both tables are ``[vocab_size, markov_rank]`` -- 248320 x 256 at BF16, i.e.
    ~127 MB each -- so sharding the vocabulary axis keeps them off every rank
    in full.  The padded tail past ``num_org_elements`` stays zero so a padded
    id can never alias a real row.
    """
    shard = ctx.extra["vocab_shards"][key]
    param.zero_()
    weight = get_tensor_from_dict(ctx.weights, key)
    param[: shard.num_org_elements].copy_(
        weight[shard.org_vocab_start_index : shard.org_vocab_end_index].to(
            param.dtype
        )
    )

__all__ = [
    "DSparkDraftModel",
    "DSparkConfig",
    "DSparkMapping",
]

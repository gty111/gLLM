import math
from typing import Dict, List, Optional, Union

import torch
import triton
import triton.language as tl
from torch import nn

from gllm.utils import yarn_get_mscale


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool = False) -> torch.Tensor:
    """
    Apply rotary embedding to tensor x using cos and sin.

    Args:
        x: [..., head_size] - arbitrary leading dims
        cos: [..., head_size // 2] - must broadcast with x
        sin: [..., head_size // 2] - must broadcast with x
        interleaved: if True, use GPT-J style (interleaved pairs);
                     if False, use NeoX style (split halves)

    Returns:
        Tensor with rotary embedding applied.
    """
    rot_dim = cos.shape[-1] * 2
    x_rot = x[..., :rot_dim]
    x_pass = x[..., rot_dim:]

    if not interleaved:
        x1, x2 = x_rot.chunk(2, dim=-1)
    else:
        x1 = x_rot[..., ::2]
        x2 = x_rot[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    if not interleaved:
        # Partial NeoX RoPE used to concatenate ``o1``/``o2`` first and then
        # concatenate that temporary with ``x_pass``.  A single three-input
        # cat has the identical byte layout and removes one allocation and one
        # CUDA cat kernel from every Q and K rotation.
        if x_pass.shape[-1] > 0:
            return torch.cat((o1, o2, x_pass), dim=-1)
        return torch.cat((o1, o2), dim=-1)

    out_rot = torch.stack((o1, o2), dim=-1).flatten(-2)
    if x_pass.shape[-1] > 0:
        return torch.cat((out_rot, x_pass), dim=-1)
    return out_rot


@triton.jit(do_not_specialize=["S", "B"])
def _pack_vision_qkv(
    Q, K, V, Cos, Sin, QOut, KOut, VOut,
    S, B, H: tl.constexpr, D: tl.constexpr,
    STRIDE_S: tl.constexpr, STRIDE_B: tl.constexpr,
    STRIDE_H: tl.constexpr, STRIDE_D: tl.constexpr,
    HALF_ROT: tl.constexpr, ROWS_PER_BLOCK: tl.constexpr, BLOCK_D: tl.constexpr,
    SINGLE_BATCH: tl.constexpr,
):
    row = tl.program_id(0) * ROWS_PER_BLOCK + tl.arange(0, ROWS_PER_BLOCK)
    head = row % H
    dim = tl.arange(0, BLOCK_D)
    if SINGLE_BATCH:
        seq = row // H
        base = seq * STRIDE_S + head * STRIDE_H
        valid_row = seq < S
    else:
        seq = row // H % S
        batch = row // H // S
        base = seq * STRIDE_S + batch * STRIDE_B + head * STRIDE_H
        valid_row = batch < B
    valid = valid_row[:, None] & (dim[None, :] < D)
    rotate = valid & (dim[None, :] < 2 * HALF_ROT)
    off = base[:, None] + dim[None, :] * STRIDE_D
    first_half = dim < HALF_ROT
    partner = tl.where(first_half, dim + HALF_ROT, dim - HALF_ROT)
    other = base[:, None] + partner[None, :] * STRIDE_D
    trig = seq[:, None] * HALF_ROT + (dim % HALF_ROT)[None, :]
    cos = tl.load(Cos + trig, rotate, other=0).to(tl.float32)
    sin = tl.load(Sin + trig, rotate, other=0).to(tl.float32)
    q = tl.load(Q + off, valid, other=0).to(tl.float32)
    k = tl.load(K + off, valid, other=0).to(tl.float32)
    q_other = tl.load(Q + other, rotate, other=0).to(tl.float32)
    k_other = tl.load(K + other, rotate, other=0).to(tl.float32)
    q_rot = tl.where(first_half[None, :], q * cos - q_other * sin, q * cos + q_other * sin)
    k_rot = tl.where(first_half[None, :], k * cos - k_other * sin, k * cos + k_other * sin)
    out = row[:, None] * D + dim[None, :]
    tl.store(QOut + out, tl.where(rotate, q_rot, q), valid)
    tl.store(KOut + out, tl.where(rotate, k_rot, k), valid)
    tl.store(VOut + out, tl.load(V + off, valid, other=0), valid)


def pack_vision_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rotate equal-stride Q/K views with contiguous tables and pack Q/K/V."""
    seq, batch, heads, head_dim = q.shape
    shape = (batch * seq, heads, head_dim)
    if not q.is_cuda:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        q_out, k_out = (
            apply_rotary_emb(x.transpose(0, 1).float(), cos, sin)
            .to(x.dtype)
            .reshape(shape)
            for x in (q, k)
        )
        return q_out, k_out, v.transpose(0, 1).reshape(shape).contiguous()
    q_out = q.new_empty(shape)
    k_out = k.new_empty(shape)
    v_out = v.new_empty(shape)
    if q.numel():
        rows_per_block = 4
        _pack_vision_qkv[(triton.cdiv(batch * seq * heads, rows_per_block),)](
            q, k, v, cos, sin, q_out, k_out, v_out,
            seq, batch, heads, head_dim, *q.stride(), cos.shape[-1],
            rows_per_block, triton.next_power_of_2(head_dim),
            batch == 1,
            num_warps=4, enable_fp_fusion=False,
        )
    return q_out, k_out, v_out


class RotaryEmbedding(nn.Module):
    """Original rotary positional embedding."""

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        is_neox_style: bool,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        self.rotary_dim = rotary_dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self.is_neox_style = is_neox_style

        cache = self._compute_cos_sin_cache()

        # FlashInfer's precomputed-cache RoPE kernel requires FP32 cosine and
        # sine values even when the query/key tensors use a lower precision.
        cache = cache.to(dtype=torch.float32)
        self.register_buffer("cos_sin_cache", cache, persistent=False)
        # The position axis (T/H/W) each frequency pair follows.
        self.register_buffer(
            "pair_axes",
            torch.zeros(rotary_dim // 2, dtype=torch.int32, device=cache.device),
            persistent=False,
        )

    def _compute_inv_freq(self, base):
        """Compute the inverse frequency."""
        # NOTE(woosuk): The HF implementation uses `torch.arange(...).float()`.
        # However, we use `torch.arange(..., dtype=torch.float)` instead to
        # avoid numerical issues with large base values (e.g., 10000000).
        # This may cause a slight numerical difference between the HF
        # implementation and ours.
        # NOTE(woosuk): To exactly match the HF implementation, we need to
        # use CPU to compute the cache and then move it to GPU. However, we
        # create the cache on GPU for faster initialization. This may cause
        # a slight numerical difference between the HF implementation and ours.
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(
                    0, self.rotary_dim, 2, dtype=torch.float, device="cuda"
                )
                / self.rotary_dim
            )
        )
        return inv_freq

    def _compute_cos_sin_cache(self):
        """Compute the cos and sin cache."""
        inv_freq = self._compute_inv_freq(self.base)
        t = torch.arange(
            self.max_position_embeddings, dtype=torch.float, device=inv_freq.device
        )

        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        cache = torch.cat((cos, sin), dim=-1)
        return cache

    def forward(
        self,
        positions,
        query,
        key,
        offsets=None,
    ):
        from gllm import _custom_ops as ops

        # ops.rotary_embedding()/batched_rotary_embedding()
        # are in-place operations that update the query and key tensors.
        if offsets is not None:
            ops.batched_rotary_embedding(
                positions,
                query,
                key,
                self.head_size,
                self.cos_sin_cache,
                self.is_neox_style,
                self.rotary_dim,
                offsets,
            )
        else:
            ops.rotary_embedding(
                positions,
                query,
                key,
                self.head_size,
                self.cos_sin_cache,
                self.is_neox_style,
            )
        return query, key


class LinearScalingRotaryEmbedding(RotaryEmbedding):
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int,
        is_neox_style: bool,
        scaling_factors: Union[List[float], float],
    ) -> None:
        if isinstance(scaling_factors, float):
            scaling_factors = [scaling_factors]
        self.scaling_factors: List[float] = scaling_factors  # noqa
        super().__init__(
            head_size, rotary_dim, max_position_embeddings, base, is_neox_style
        )
        # Lazy initialized.
        self._scaling_factor_to_offset: Dict[float, int]

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        inv_freq = self._compute_inv_freq(self.base)
        cache_list: List[torch.Tensor] = []
        # offsets to the next cache in a tensor.
        # Each offset corresponds to the same index in scaling_factors.
        offsets: List[int] = []
        for scaling_factor in self.scaling_factors:
            # NOTE(woosuk): self.max_position_embeddings is the original
            # maximum length before applying the rope scaling.
            # Thus, the maximum length after applying the rope scaling is
            # self.max_position_embeddings * self.scaling_factor.
            max_len = self.max_position_embeddings * scaling_factor
            t = torch.arange(max_len, dtype=torch.float, device=inv_freq.device)
            t = t / scaling_factor

            freqs = torch.einsum("i,j -> ij", t, inv_freq)
            cos = freqs.cos()
            sin = freqs.sin()
            cache = torch.cat((cos, sin), dim=-1)
            if not cache_list:
                offset = 0
            else:
                last_offset = offsets[-1]
                next_max_len = cache_list[-1].shape[0]
                offset = last_offset + next_max_len
            offsets.append(offset)
            cache_list.append(cache)
        self._scaling_factor_to_offset = {
            float(scaling_factor): offsets[i]
            for i, scaling_factor in enumerate(self.scaling_factors)
        }
        assert len(self.scaling_factors) == len(offsets)
        return torch.cat(cache_list, dim=0)


class Llama3RotaryEmbedding(RotaryEmbedding):

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int,
        is_neox_style: bool,
        scaling_factor: float,
        low_freq_factor: float,
        high_freq_factor: float,
        orig_max_position: int,
    ) -> None:
        self.scaling_factor = scaling_factor
        self.low_freq_factor = low_freq_factor
        self.high_freq_factor = high_freq_factor
        self.orig_max_position = orig_max_position
        super().__init__(
            head_size, rotary_dim, max_position_embeddings, base, is_neox_style
        )

    def _compute_inv_freq(self, base: Union[int, float]) -> torch.Tensor:
        inv_freqs = super()._compute_inv_freq(base)
        low_freq_wavelen = self.orig_max_position / self.low_freq_factor
        high_freq_wavelen = self.orig_max_position / self.high_freq_factor

        wave_len = 2 * math.pi / inv_freqs
        if self.low_freq_factor != self.high_freq_factor:
            smooth = (self.orig_max_position / wave_len - self.low_freq_factor) / (
                self.high_freq_factor - self.low_freq_factor
            )
        else:
            smooth = 0
        new_freqs = torch.where(
            wave_len < high_freq_wavelen,
            inv_freqs,
            torch.where(
                wave_len > low_freq_wavelen,
                inv_freqs / self.scaling_factor,
                (1 - smooth) * inv_freqs / self.scaling_factor + smooth * inv_freqs,
            ),
        )
        return new_freqs


# Inverse dim formula to find dim based on number of rotations


# Inverse dim formula to find dim based on number of rotations
def yarn_find_correction_dim(
    num_rotations: int,
    dim: int,
    base: float = 10000,
    max_position_embeddings: int = 2048,
) -> float:
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (
        2 * math.log(base)
    )


# Find dim range bounds based on rotations
def yarn_find_correction_range(
    low_rot: int,
    high_rot: int,
    dim: int,
    base: float = 10000,
    max_position_embeddings: int = 2048,
) -> tuple[int, int]:
    low = math.floor(
        yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings)
    )
    high = math.ceil(
        yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings)
    )
    return max(low, 0), min(high, dim - 1)  # Clamp values just in case


def yarn_linear_ramp_mask(
    low: float, high: float, dim: int, dtype: torch.dtype
) -> torch.Tensor:
    if low == high:
        high += 0.001  # Prevent singularity

    linear_func = (
        torch.arange(dim, dtype=dtype, device="cuda") - low
    ) / (high - low)
    ramp_func = torch.clamp(linear_func, 0, 1)
    return ramp_func


class YaRNScalingRotaryEmbedding(RotaryEmbedding):
    """RotaryEmbedding extended with YaRN method.

    Credits to Peng et al. github.com/jquesnelle/yarn
    """

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        is_neox_style: bool,
        scaling_factor: float,
        *,
        extrapolation_factor: float = 1,
        attn_factor: float = 1,
        beta_fast: int = 32,
        beta_slow: int = 1,
        mscale: Optional[float] = None,
        mscale_all_dim: Optional[float] = None,
    ) -> None:
        self.scaling_factor = scaling_factor
        self.extrapolation_factor = extrapolation_factor
        self.attn_factor = attn_factor
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        # Get n-d magnitude scaling corrected for interpolation.
        #
        # Two YaRN conventions for the cos/sin amplitude (``mscale``):
        #
        # * Generic YaRN (Qwen et al.): a single ``yarn_get_mscale(factor)``
        #   term, baked into cos/sin AND nowhere else.
        # * DeepSeek-V2/V3 / Kimi YaRN: the amplitude is the *ratio*
        #   ``yarn_get_mscale(factor, mscale) / yarn_get_mscale(factor,
        #   mscale_all_dim)``. The attention softmax scale separately carries
        #   ``yarn_get_mscale(factor, mscale_all_dim) ** 2`` (applied by the
        #   model). When ``mscale == mscale_all_dim`` the cos/sin ratio is 1.0,
        #   so ALL of the YaRN magnitude correction flows through the softmax
        #   scale -- baking ``yarn_get_mscale(factor)`` into cos/sin as well
        #   would double the RoPE-part attention score (it enters q_pe and
        #   k_pe, i.e. squared) and over-weight positional information.
        #
        # Pass ``mscale`` + ``mscale_all_dim`` to select the DeepSeek ratio
        # form; leave them ``None`` for the generic single-term form.
        if mscale is not None and mscale_all_dim is not None:
            self.mscale = float(
                yarn_get_mscale(self.scaling_factor, float(mscale))
                / yarn_get_mscale(self.scaling_factor, float(mscale_all_dim))
                * attn_factor
            )
        else:
            self.mscale = float(yarn_get_mscale(self.scaling_factor) * attn_factor)
        super().__init__(
            head_size, rotary_dim, max_position_embeddings, base, is_neox_style
        )

    def _compute_inv_freq(self, scaling_factor: float) -> torch.Tensor:
        pos_freqs = self.base ** (
            torch.arange(
                0, self.rotary_dim, 2, dtype=torch.float, device="cuda"
            )
            / self.rotary_dim
        )
        inv_freq_extrapolation = 1.0 / pos_freqs
        inv_freq_interpolation = 1.0 / (scaling_factor * pos_freqs)

        low, high = yarn_find_correction_range(
            self.beta_fast,
            self.beta_slow,
            self.rotary_dim,
            self.base,
            self.max_position_embeddings,
        )
        # Get n-d rotational scaling corrected for extrapolation
        inv_freq_mask = (
            1
            - yarn_linear_ramp_mask(low, high, self.rotary_dim // 2, dtype=torch.float)
        ) * self.extrapolation_factor
        inv_freq = (
            inv_freq_interpolation * (1 - inv_freq_mask)
            + inv_freq_extrapolation * inv_freq_mask
        )
        return inv_freq

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        inv_freq = self._compute_inv_freq(self.scaling_factor)
        t = torch.arange(
            self.max_position_embeddings * self.scaling_factor,
            dtype=torch.float32,
            device=inv_freq.device,
        )
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos() * self.mscale
        sin = freqs.sin() * self.mscale
        cache = torch.cat((cos, sin), dim=-1)
        return cache


@triton.jit
def _mrope_kernel(
    q_ptr,
    k_ptr,
    position_ptr,
    axis_ptr,
    cache_ptr,
    AXIS_STRIDE,
    Q_HEADS: tl.constexpr,
    K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
    Q_PAD: tl.constexpr,
    K_PAD: tl.constexpr,
    HALF_PAD: tl.constexpr,
):
    token = tl.program_id(0)
    pair = tl.arange(0, HALF_PAD)
    pair_mask = pair < HALF

    # Each frequency pair reads the cache row of its own T/H/W position.
    axis = tl.load(axis_ptr + pair, mask=pair_mask, other=0)
    position_ptr += token
    t = tl.load(position_ptr)
    h = tl.load(position_ptr + AXIS_STRIDE)
    w = tl.load(position_ptr + 2 * AXIS_STRIDE)
    row = tl.where(axis == 0, t, tl.where(axis == 1, h, w)).to(tl.int64)
    entry = cache_ptr + row * (2 * HALF) + pair
    cos = tl.load(entry, mask=pair_mask, other=0)
    sin = tl.load(entry + HALF, mask=pair_mask, other=0)

    q_head = tl.arange(0, Q_PAD)[:, None]
    q_mask = (q_head < Q_HEADS) & pair_mask[None, :]
    q_low = q_ptr + token * (Q_HEADS * HEAD_DIM) + q_head * HEAD_DIM + pair[None, :]
    q1 = tl.load(q_low, mask=q_mask, other=0).to(cos.dtype)
    q2 = tl.load(q_low + HALF, mask=q_mask, other=0).to(cos.dtype)
    tl.store(q_low, q1 * cos - q2 * sin, mask=q_mask)
    tl.store(q_low + HALF, q2 * cos + q1 * sin, mask=q_mask)

    k_head = tl.arange(0, K_PAD)[:, None]
    k_mask = (k_head < K_HEADS) & pair_mask[None, :]
    k_low = k_ptr + token * (K_HEADS * HEAD_DIM) + k_head * HEAD_DIM + pair[None, :]
    k1 = tl.load(k_low, mask=k_mask, other=0).to(cos.dtype)
    k2 = tl.load(k_low + HALF, mask=k_mask, other=0).to(cos.dtype)
    tl.store(k_low, k1 * cos - k2 * sin, mask=k_mask)
    tl.store(k_low + HALF, k2 * cos + k1 * sin, mask=k_mask)


class MRotaryEmbedding(RotaryEmbedding):
    """Rotary embedding whose frequency pairs follow T, H or W positions.

    ``mrope_section`` gives the number of pairs per axis. They are laid out as
    ``[T | H | W]`` sections (Qwen2.5-VL), or with ``mrope_interleaved`` as
    ``T H W T H W ...`` with T taking the pairs left once a section is used up
    (Qwen3-VL, Qwen3.5). Dims past ``rotary_dim`` of a head are not rotated.
    """

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        is_neox_style: bool,
        mrope_section: list[int],
        mrope_interleaved: bool = False,
    ) -> None:
        assert is_neox_style and sum(mrope_section) == rotary_dim // 2
        # In Qwen2.5-VL, the maximum index value is related to the duration of
        # the input video. We enlarge max_position_embeddings to 4 times to get
        # a larger the cos and sin cache.
        self.cache_max_position_num = max_position_embeddings * 4
        super().__init__(
            head_size, rotary_dim, self.cache_max_position_num, base, is_neox_style
        )
        self.mrope_section = mrope_section
        self.mrope_interleaved = mrope_interleaved
        if mrope_interleaved:
            self.pair_axes[1 : mrope_section[1] * 3 : 3] = 1
            self.pair_axes[2 : mrope_section[2] * 3 : 3] = 2
        else:
            t, h, _ = mrope_section
            self.pair_axes[t:] = 1
            self.pair_axes[t + h :] = 2

    def forward(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate ``query`` and ``key`` ``[tokens, heads * head_size]`` in place.

        ``positions`` is ``[3, tokens]``, or ``[tokens]`` for text, whose three
        axes are equal.
        """
        # Contiguous operands are returned as they are. ``positions`` is a slice
        # of a wider buffer, so the kernel takes its stride instead of a copy.
        query, key = query.contiguous(), key.contiguous()
        q_heads = query.shape[1] // self.head_size
        k_heads = key.shape[1] // self.head_size
        half = self.rotary_dim // 2
        _mrope_kernel[(query.shape[0],)](
            query,
            key,
            positions,
            self.pair_axes,
            self.cos_sin_cache,
            positions.stride(0) if positions.ndim == 2 else 0,
            q_heads,
            k_heads,
            self.head_size,
            half,
            triton.next_power_of_2(q_heads),
            triton.next_power_of_2(k_heads),
            triton.next_power_of_2(half),
        )
        return query, key

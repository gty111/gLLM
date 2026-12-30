import functools
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import triton
import triton.language as tl

from gllm.distributed.parallel_state import get_tp_size
from gllm.utils import cdiv
from logger import logger

@functools.lru_cache(maxsize=1)
def _sgl_group_quant_fp8():
    """Return the sgl-kernel fused per-token-group FP8 quant op, or ``None``.

    The Triton ``_per_token_group_quant_fp8`` launches one program per token and
    is dominated by launch overhead at decode batch sizes (thousands of tiny
    calls). sgl-kernel ships a compiled CUDA implementation that is markedly
    cheaper per launch; it is resolved once, lazily, and falls
    back to Triton when sgl-kernel is unavailable.
    """
    try:
        from sgl_kernel import sgl_per_token_group_quant_fp8

        return sgl_per_token_group_quant_fp8
    except Exception as e:  # noqa: BLE001
        logger.warning(f"sgl-kernel FP8 quant unavailable, using Triton: {e}")
        return None


@functools.lru_cache(maxsize=1)
def deepgemm_available() -> bool:
    """Whether the DeepGEMM block-FP8 GEMM backend can be used on this device.

    DeepGEMM ships hand-tuned Hopper (SM90+) FP8 kernels that are markedly
    faster than the Triton ``_w8a8_block_fp8_matmul`` fallback. Availability is
    resolved once, lazily (on the first FP8 linear call, i.e. during warmup,
    never during CUDA-graph capture), and includes a tiny self-test GEMM so a
    broken JIT toolchain degrades gracefully to Triton instead of crashing on
    the first real matmul.
    """
    if not torch.cuda.is_available():
        return False
    # This W8A8 block-scale integration targets DeepGEMM's Hopper API.  The
    # Blackwell package aliases ``fp8_gemm_nt`` to its FP8/FP4 implementation,
    # whose UE8M0 scale contract is different from the raw FP32 block scales
    # passed below.  A failed device assertion cannot be recovered by the
    # Python fallback, because it poisons the CUDA context.
    if torch.cuda.get_device_capability() != (9, 0):
        return False
    try:
        import deep_gemm  # noqa: F401

        a = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        aq, as_ = per_token_group_quant_fp8(a, 128, column_major_scales=False)
        wq = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16).to(
            torch.float8_e4m3fn
        )
        ws = torch.ones(1, 1, device="cuda", dtype=torch.float32)
        c = torch.empty(128, 128, device="cuda", dtype=torch.bfloat16)
        deep_gemm.fp8_gemm_nt((aq, as_), (wq, ws), c)
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"DeepGEMM FP8 backend unavailable, falling back to Triton: {e}")
        return False
    # NOTE: intentionally silent -- this is a pure capability probe (device +
    # library self-test) and is also called during CUDA-graph warmup regardless
    # of whether the model has any FP8 weights. The "enabled" line is emitted
    # once from the actual FP8 GEMM path (see ``_log_deepgemm_enabled_once``) so
    # it only appears when the model really runs DeepGEMM FP8 kernels.
    return True


@functools.lru_cache(maxsize=1)
def deepgemm_packed_available() -> bool:
    """Whether DeepGEMM's Blackwell packed-UE8M0 block-FP8 GEMM can be used.

    On SM100/SM120 ``fp8_gemm_nt`` dispatches to the FP8/FP4 ``gemm_1d1d``
    kernel, which wants *per-row* scales for both operands, packed four to an
    int32 in a TMA-aligned mn-major layout. Handed the checkpoint's raw
    ``(N/128, K/128)`` FP32 block scales it still runs, but re-lays them out on
    every call -- measured at a flat ~15 us regardless of shape, which is most
    of the kernel time at decode sizes. Pre-packing the weight scales once and
    packing the activation scales with DeepGEMM's own kernel makes the same
    GEMM 2.2-2.6x faster than the Triton fallback (measured on GB200, TP=4
    DeepSeek-V4 shapes, M=1..32).

    Packing rounds scales to UE8M0, so this path is only taken for
    ``scale_fmt="ue8m0"`` checkpoints, whose weights are already quantized that
    way -- there it is the model's native contract, not a precision downgrade.
    """
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability() not in ((10, 0), (12, 0)):
        return False
    try:
        import deep_gemm

        pack = deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor
        a = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
        aq, as_ = per_token_group_quant_fp8(
            a, 128, column_major_scales=False, round_scale=True
        )
        wq = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16).to(
            torch.float8_e4m3fn
        )
        ws = torch.ones(2, 2, device="cuda", dtype=torch.float32)
        c = torch.empty(4, 256, device="cuda", dtype=torch.bfloat16)
        deep_gemm.fp8_gemm_nt(
            (aq, pack(as_)),
            (wq, pack(ws.repeat_interleave(128, dim=0).contiguous())),
            c,
        )
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        logger.warning(
            f"DeepGEMM packed-UE8M0 backend unavailable, falling back: {e}"
        )
        return False
    return True


# Cache the packed form on the scale Parameter: it is derived purely from the
# loaded weights, so it is built once (during warmup, never under CUDA-graph
# capture) and reused by every forward.
_PACKED_SCALE_ATTR = "_deepgemm_packed_scale"


def packed_weight_scale(
    weight_scale: torch.Tensor, N: int, block_n: int
) -> torch.Tensor:
    """Expand ``(N/block_n, K/block_k)`` block scales to DeepGEMM's 1d1d form."""
    cached = getattr(weight_scale, _PACKED_SCALE_ATTR, None)
    if cached is None:
        import deep_gemm

        rows = weight_scale.repeat_interleave(block_n, dim=0)[:N].contiguous()
        cached = deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor(rows)
        setattr(weight_scale, _PACKED_SCALE_ATTR, cached)
    return cached


def w8a8_block_fp8_matmul_deepgemm_packed(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs_packed: torch.Tensor,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Block-FP8 ``C = A @ B^T`` via DeepGEMM's Blackwell packed-UE8M0 kernel."""
    import deep_gemm

    assert output_dtype == torch.bfloat16, "DeepGEMM only outputs bfloat16"
    N = B.shape[0]
    C = A.new_empty(A.shape[:-1] + (N,), dtype=output_dtype)
    As_packed = deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor(As)
    deep_gemm.fp8_gemm_nt((A, As_packed), (B, Bs_packed), C.view(-1, N))
    return C


# Blackwell (SM100) block-scale FP8 GEMM from FlashInfer: takes the
# checkpoint's FP32 (1x128 activation, 128x128 weight) scales as-is, so unlike
# the packed-UE8M0 DeepGEMM path it is exact for ordinary FP8 checkpoints.
# Measured 2-3x faster than the Triton fallback on Qwen3.8-27B shapes and on par
# with bf16 cuBLAS for large M. Scales are passed in "MN"-major layout.
_GROUPWISE_SCALE_ATTR = "_flashinfer_groupwise_scale"
_groupwise_probe: Optional[bool] = None


def flashinfer_groupwise_available() -> bool:
    """Whether FlashInfer's SM100 groupwise FP8 GEMM runs and is exact here."""
    global _groupwise_probe
    if _groupwise_probe is not None:
        return _groupwise_probe
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        _groupwise_probe = False
        return False
    if torch.cuda.is_current_stream_capturing():
        return False  # probe later, outside capture
    try:
        from flashinfer.gemm import gemm_fp8_nt_groupwise

        a = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16) * 0.05
        ws = w.view(2, 128, 2, 128).abs().amax(dim=(1, 3)).float() / 448.0
        wq = (w.view(2, 128, 2, 128) / ws[:, None, :, None]).to(torch.float8_e4m3fn).view(256, 256)
        aq, as_ = per_token_group_quant_fp8(a, 128, column_major_scales=True)
        out = gemm_fp8_nt_groupwise(
            aq, wq, as_.t(), ws.t().contiguous(),
            scale_major_mode="MN", out_dtype=torch.bfloat16,
        )
        wdq = (wq.float().view(2, 128, 2, 128) * ws[:, None, :, None]).view(256, 256)
        ref = aq.float().view(4, 2, 128).mul(as_[:, :, None]).view(4, 256) @ wdq.t()
        ok = bool(((out.float() - ref).abs().max() <= 1e-2 * ref.abs().max()).item())
    except Exception as e:  # noqa: BLE001
        logger.warning(f"FlashInfer groupwise FP8 GEMM unavailable: {e}")
        ok = False
    _groupwise_probe = ok
    return ok


def _groupwise_weight_scale(weight_scale: torch.Tensor) -> Optional[torch.Tensor]:
    """``(N/128, K/128)`` scales in the kernel's MN-major ``(K/128, N/128)`` form.

    Built once per weight during the eager bucket warmup; ``None`` under graph
    capture if it is somehow still missing (the caller then falls back).
    """
    cached = getattr(weight_scale, _GROUPWISE_SCALE_ATTR, None)
    if cached is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        cached = weight_scale.t().contiguous()
        setattr(weight_scale, _GROUPWISE_SCALE_ATTR, cached)
    return cached


def w8a8_block_fp8_matmul_flashinfer_groupwise(
    x: torch.Tensor, B: torch.Tensor, Bs_mn: torch.Tensor
) -> torch.Tensor:
    """``C = x @ B^T`` for a BF16 ``x`` (M, K), quantized here.

    The quantizer writes the scales in the kernel's MN-major ``(K/128, M)``
    layout. (Its K-major mode would take row-major scales, but in FlashInfer
    0.7.6 it is wrong by up to 20% for 17 to 32 rows.) Their row stride must
    be 16-byte aligned, so the quantized rows leave room up to a multiple of
    4. Rows are independent: what the spare ones hold only reaches output rows
    that are sliced off.
    """
    from flashinfer.gemm import gemm_fp8_nt_groupwise

    M = x.shape[0]
    A, As = per_token_group_quant_fp8(x, 128, column_major_scales=True, row_multiple=4)
    out = gemm_fp8_nt_groupwise(
        A, B, As.t(), Bs_mn, scale_major_mode="MN", out_dtype=torch.bfloat16,
    )
    return out[:M]


def fp8_backend_requires_bucket_warmup(quant_config) -> bool:
    """Whether an FP8 model needs eager per-bucket backend warmup.

    Backend probes may launch CUDA kernels, so they must never run merely
    because CUDA graphs are enabled on an unquantized model.
    """
    if not isinstance(quant_config, dict):
        return False
    if quant_config.get("quant_method") != "fp8":
        return False
    return (
        deepgemm_available()
        or deepgemm_packed_available()
        or flashinfer_swapab_available()
        or flashinfer_groupwise_available()
    )


_deepgemm_logged = False
_groupwise_logged = False


def _log_groupwise_enabled_once() -> None:
    global _groupwise_logged
    if not _groupwise_logged:
        _groupwise_logged = True
        logger.info("FlashInfer groupwise FP8 GEMM backend enabled (SM100 block-scale kernels).")


def _log_deepgemm_enabled_once(packed: bool = False) -> None:
    """Emit the DeepGEMM-enabled info line once, on first real FP8 GEMM use."""
    global _deepgemm_logged
    if not _deepgemm_logged:
        _deepgemm_logged = True
        logger.info(
            "DeepGEMM FP8 GEMM backend enabled "
            + (
                "(Blackwell packed-UE8M0 1d1d kernels)."
                if packed
                else "(Hopper block-scale kernels)."
            )
        )


def _deepgemm_shape_supported(
    N: int, K: int, block_n: int, block_k: int, output_dtype: torch.dtype
) -> bool:
    # DeepGEMM's block-scale nt kernel requires bf16 output and N/K aligned to
    # the quantization block; anything else stays on the Triton path.
    return output_dtype == torch.bfloat16 and N % block_n == 0 and K % block_k == 0


# Only small-M decode matmuls benefit from FlashInfer's swapAB kernel. The
# measured M<32 threshold is also a correctness guard: the swapAB path loses
# accuracy at M>=32, so larger matrices must use the regular backend.
_FLASHINFER_SWAPAB_MAX_M = 32


@functools.lru_cache(maxsize=1)
def _flashinfer_blockscale_gemm():
    """Return FlashInfer's ``fp8_blockscale_gemm_sm90`` op, or ``None``."""
    try:
        from flashinfer.gemm import fp8_blockscale_gemm_sm90

        return fp8_blockscale_gemm_sm90
    except Exception as e:  # noqa: BLE001
        logger.warning(f"FlashInfer swapAB FP8 GEMM unavailable: {e}")
        return None


@functools.lru_cache(maxsize=1)
def flashinfer_swapab_available() -> bool:
    """Whether FlashInfer's Hopper swapAB FP8 block-scale GEMM can be used.

    ``fp8_blockscale_gemm_sm90`` takes a *BF16* activation and fuses the
    per-token FP8 quantization with a swapAB GEMM that is ~2x faster than
    DeepGEMM's 1d2d kernel for skinny-M (decode) shapes. It is Hopper-only and
    JIT-compiled on first use (needs ninja + nvcc + CUDA_HOME), so availability
    is resolved once, lazily, with a self-test that degrades gracefully to the
    DeepGEMM/Triton path when the JIT toolchain is missing.
    """
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability() != (9, 0):
        return False
    fi_gemm = _flashinfer_blockscale_gemm()
    if fi_gemm is None:
        return False
    try:
        a = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16).to(
            torch.float8_e4m3fn
        )
        ws = torch.ones(1, 2, device="cuda", dtype=torch.float32)
        fi_gemm(a, w, None, ws, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        logger.warning(
            f"FlashInfer swapAB self-test failed, using DeepGEMM/Triton: {e}"
        )
        return False
    logger.info("FlashInfer swapAB FP8 GEMM enabled for decode (M<32).")
    return True


def _flashinfer_shape_supported(
    N: int, K: int, block_n: int, block_k: int, weight_scale: torch.Tensor
) -> bool:
    # fp8_blockscale_gemm_sm90 hardcodes 128x128 block quantization: it quantizes
    # the BF16 activation at group=128 internally and expects per-block weight
    # scales laid out as (ceil(N/128), ceil(K/128)). Reject any other block
    # geometry or a mismatched scale tensor so we never feed the kernel a layout
    # it will silently misinterpret (wrong results) instead of the intended GEMM.
    if block_n != 128 or block_k != 128:
        return False
    if N % 64 != 0 or K % 128 != 0:
        return False
    return tuple(weight_scale.shape) == (cdiv(N, 128), cdiv(K, 128))


def validate_fp8_block_shape(
    layer: torch.nn.Module,
    input_size: int,
    output_size: int,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    block_size: list[int],
) -> None:
    """Validate block quantization shapes for tensor parallelism."""

    tp_size = getattr(layer, "tp_size", get_tp_size())
    block_n, block_k = block_size[0], block_size[1]

    # Required by row parallel
    if (
        tp_size > 1
        and input_size // input_size_per_partition == tp_size
        and input_size_per_partition % block_k != 0
    ):
        raise ValueError(
            f"Weight input_size_per_partition = {input_size_per_partition} "
            f"is not divisible by weight quantization block_k = {block_k}."
        )

    # Required by column parallel or enabling merged weights
    is_tp_split = tp_size > 1 and output_size // sum(output_partition_sizes) == tp_size
    is_merged_gemm = len(output_partition_sizes) > 1
    if is_tp_split or is_merged_gemm:
        sizes_to_check = output_partition_sizes
        if not is_tp_split and is_merged_gemm:
            # In case of merged matrices, we allow the last
            # matrix to not be a multiple of block size
            sizes_to_check = output_partition_sizes[:-1]
        for output_partition_size in sizes_to_check:
            if output_partition_size % block_n != 0:
                raise ValueError(
                    f"Weight output_partition_size = "
                    f"{output_partition_size} is not divisible by "
                    f"weight quantization block_n = {block_n}."
                )


@dataclass(frozen=True)
class Fp8GemmCase:
    """What the backend rules look at for one block-FP8 linear call."""

    M: int
    N: int
    K: int
    block_n: int
    block_k: int
    round_scale: bool  # UE8M0 activation scales (``scale_fmt="ue8m0"`` checkpoints)
    input_dtype: torch.dtype

    @property
    def block_128(self) -> bool:
        return self.block_n == 128 and self.block_k == 128

    @property
    def shape_ok(self) -> bool:
        return _deepgemm_shape_supported(
            self.N, self.K, self.block_n, self.block_k, self.input_dtype
        )


@dataclass(frozen=True)
class Fp8GemmRule:
    """One backend and the empirically-derived conditions it is used under.

    ``applies(case, weight_scale)`` holds the rule (device, scale format,
    shape, M range) and finally the backend's availability probe, cheapest
    checks first. ``run(case, input_2d, weight, weight_scale)`` returns the
    bf16 output; rules marked ``fused_quant`` take the bf16 activation, the
    others quantize it with :func:`_quantize_activation` first.
    """

    name: str
    applies: Callable[[Fp8GemmCase, torch.Tensor], bool]
    run: Callable[..., torch.Tensor]


def _quantize_activation(case: Fp8GemmCase, input_2d: torch.Tensor):
    return per_token_group_quant_fp8(
        input_2d, case.block_k, column_major_scales=False,
        round_scale=case.round_scale,
    )


def _run_swapab(case, input_2d, weight, weight_scale):
    return _flashinfer_blockscale_gemm()(
        input_2d, weight, None, weight_scale, out_dtype=torch.bfloat16
    )


def _run_groupwise(case, input_2d, weight, weight_scale):
    _log_groupwise_enabled_once()
    return w8a8_block_fp8_matmul_flashinfer_groupwise(
        input_2d, weight, _groupwise_weight_scale(weight_scale)
    )


def _run_deepgemm_packed(case, input_2d, weight, weight_scale):
    _log_deepgemm_enabled_once(packed=True)
    q_input, x_scale = _quantize_activation(case, input_2d)
    return w8a8_block_fp8_matmul_deepgemm_packed(
        q_input, weight, x_scale,
        packed_weight_scale(weight_scale, case.N, case.block_n), case.input_dtype,
    )


def _run_deepgemm(case, input_2d, weight, weight_scale):
    _log_deepgemm_enabled_once()
    q_input, x_scale = _quantize_activation(case, input_2d)
    return w8a8_block_fp8_matmul_deepgemm(
        q_input, weight, x_scale, weight_scale,
        [case.block_n, case.block_k], case.input_dtype,
    )


def _run_triton(case, input_2d, weight, weight_scale):
    q_input, x_scale = _quantize_activation(case, input_2d)
    return w8a8_block_fp8_matmul(
        q_input, weight, x_scale, weight_scale,
        [case.block_n, case.block_k], case.input_dtype,
    )


# Block-FP8 GEMM backends in priority order; the first rule that applies is
# used, and the Triton kernel always applies. The conditions are measured
# rules of thumb, not autotuning; keep the reason next to each one.
FP8_GEMM_RULES: tuple[Fp8GemmRule, ...] = (
    # Decode on capability 9.0: takes the bf16 activation and fuses its
    # quantization into a swapAB GEMM, ~2x faster than DeepGEMM's 1d2d kernel.
    # M<32 is a perf *and* accuracy bound (swapAB degrades at larger M). UE8M0
    # activation rounding needs the explicit quant path, so it is excluded.
    Fp8GemmRule(
        "flashinfer_swapab",
        lambda case, ws: (
            not case.round_scale
            and case.M < _FLASHINFER_SWAPAB_MAX_M
            and case.input_dtype == torch.bfloat16
            and _flashinfer_shape_supported(case.N, case.K, case.block_n, case.block_k, ws)
            and flashinfer_swapab_available()
        ),
        _run_swapab,
    ),
    # Capability 10.0, FP32 scales: CUTLASS groupwise GEMM consumes the
    # checkpoint scales as-is; 2-3x faster than Triton on Qwen3.8-27B shapes
    # at every M. Its scale cache is never built under graph capture.
    Fp8GemmRule(
        "flashinfer_groupwise",
        lambda case, ws: (
            case.shape_ok
            and not case.round_scale
            and case.block_128
            and flashinfer_groupwise_available()
            and _groupwise_weight_scale(ws) is not None
        ),
        _run_groupwise,
    ),
    # Capability 10.0/12.0, UE8M0 checkpoints: packing rounds scales to UE8M0,
    # which is these checkpoints' native format and therefore lossless here.
    Fp8GemmRule(
        "deepgemm_packed",
        lambda case, ws: case.shape_ok and case.round_scale and deepgemm_packed_available(),
        _run_deepgemm_packed,
    ),
    # Capability 9.0 block-scale kernels for everything swapAB does not take.
    Fp8GemmRule(
        "deepgemm",
        lambda case, ws: case.shape_ok and deepgemm_available(),
        _run_deepgemm,
    ),
    Fp8GemmRule("triton", lambda case, ws: True, _run_triton),
)


def select_fp8_gemm_rule(case: Fp8GemmCase, weight_scale: torch.Tensor) -> Fp8GemmRule:
    return next(rule for rule in FP8_GEMM_RULES if rule.applies(case, weight_scale))


def fp8LinearMethod(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: list[int],
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    round_scale: bool = False,
):
    assert input_scale is None
    input_2d = input.view(-1, input.shape[-1])
    output_shape = [*input.shape[:-1], weight.shape[0]]
    N, K = weight.shape
    case = Fp8GemmCase(
        M=input_2d.shape[0], N=N, K=K, block_n=block_size[0], block_k=block_size[1],
        round_scale=round_scale, input_dtype=input.dtype,
    )
    output = select_fp8_gemm_rule(case, weight_scale).run(
        case, input_2d, weight, weight_scale
    )
    if bias is not None:
        output = output + bias
    return output.to(dtype=input.dtype).view(*output_shape)


def w8a8_block_fp8_matmul_deepgemm(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    block_size: list[int],
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Block-wise FP8 matmul via DeepGEMM's Hopper kernels (``C = A @ B^T``).

    Drop-in replacement for :func:`w8a8_block_fp8_matmul` with identical
    inputs: ``A`` (M, K) fp8 activations with per-token-group row-major scales
    ``As`` (M, K/block_k), and ``B`` (N, K) fp8 weights with per-block scales
    ``Bs`` (N/block_n, K/block_k). DeepGEMM re-lays-out the scales into its
    required TMA/UE8M0 form internally, so the raw scales are passed as-is.
    """
    import deep_gemm

    assert output_dtype == torch.bfloat16, "DeepGEMM only outputs bfloat16"
    N = B.shape[0]
    C = A.new_empty(A.shape[:-1] + (N,), dtype=output_dtype)
    deep_gemm.fp8_gemm_nt((A, As), (B, Bs), C.view(-1, N))
    return C


def w8a8_block_fp8_matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    block_size: list[int],
    output_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """This function performs matrix multiplication with block-wise
    quantization.
    It takes two input tensors `A` and `B` with scales `As` and `Bs`.
    The output is returned in the specified `output_dtype`.
    Args:
        A: The input tensor, e.g., activation.
        B: The input tensor, e.g., weight.
        As: The per-token-group quantization scale for `A`.
        Bs: The per-block quantization scale for `B`.
        block_size: The block size for per-block quantization. It should
        be 2-dim, e.g., [128, 128].
        output_dytpe: The dtype of the returned tensor.
    Returns:
        torch.Tensor: The result of matmul.
    """
    assert len(block_size) == 2
    block_n, block_k = block_size[0], block_size[1]

    assert A.shape[-1] == B.shape[-1]
    assert A.shape[:-1] == As.shape[:-1] and A.is_contiguous()
    assert triton.cdiv(A.shape[-1], block_k) == As.shape[-1]
    M = A.numel() // A.shape[-1]

    assert B.ndim == 2 and Bs.ndim == 2
    N, K = B.shape
    assert triton.cdiv(N, block_n) == Bs.shape[0]
    assert triton.cdiv(K, block_k) == Bs.shape[1]

    C_shape = A.shape[:-1] + (N,)
    C = A.new_empty(C_shape, dtype=output_dtype)

    # BLOCK_SIZE_N and BLOCK_SIZE_K must divide the quantization block.
    config = {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": block_size[0],
        "BLOCK_SIZE_K": block_size[1],
        "GROUP_SIZE_M": 32,
        "num_warps": 4,
        "num_stages": 2,
    }

    def grid(META):
        return (
            triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
        )

    _w8a8_block_fp8_matmul[grid](
        A,
        B,
        C,
        As,
        Bs,
        M,
        N,
        K,
        block_n,
        block_k,
        A.stride(-2),
        A.stride(-1),
        B.stride(1),
        B.stride(0),
        C.stride(-2),
        C.stride(-1),
        As.stride(-2),
        As.stride(-1),
        Bs.stride(1),
        Bs.stride(0),
        **config,
    )

    return C


@triton.jit
def _w8a8_block_fp8_matmul(
    # Pointers to inputs and output
    A,
    B,
    C,
    As,
    Bs,
    # Shape for matmul
    M,
    N,
    K,
    # Block size for block-wise quantization
    group_n,
    group_k,
    # Stride for inputs and output
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_As_m,
    stride_As_k,
    stride_Bs_k,
    stride_Bs_n,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """Triton-accelerated function used to perform linear operations (dot
    product) on input tensors `A` and `B` with block-wise quantization, and
    store the result in output tensor `C`.
    """

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    As_ptrs = As + offs_am * stride_As_m
    offs_bsn = offs_bn // group_n
    Bs_ptrs = Bs + offs_bsn * stride_Bs_n

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)

        k_start = k * BLOCK_SIZE_K
        offs_ks = k_start // group_k
        a_s = tl.load(As_ptrs + offs_ks * stride_As_k)
        b_s = tl.load(Bs_ptrs + offs_ks * stride_Bs_k)

        accumulator += tl.dot(a, b) * a_s[:, None] * b_s[None, :]
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    if C.dtype.element_ty == tl.bfloat16:
        c = accumulator.to(tl.bfloat16)
    elif C.dtype.element_ty == tl.float16:
        c = accumulator.to(tl.float16)
    else:
        c = accumulator.to(tl.float32)

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


# E4M3's largest finite value, and the smallest group maximum that is divided by.
_FP8_MAX = 448.0
_GROUP_EPS = 1e-10


@triton.jit
def _quantize_group(x, FP8_MAX: tl.constexpr, EPS: tl.constexpr, ROUND_SCALE: tl.constexpr):
    """``x`` in E4M3 and the scale that maps its largest value to ``FP8_MAX``."""
    scale = tl.maximum(tl.max(tl.abs(x)), EPS) / FP8_MAX
    if ROUND_SCALE:
        # UE8M0: round the scale up to the next power of two (matches the
        # reference ``fast_pow2(fast_log2_ceil(amax/fp8_max))``).
        scale = tl.exp2(tl.ceil(tl.log2(scale)))
    return tl.clamp(x / scale, -FP8_MAX, FP8_MAX).to(tl.float8e4nv), scale


@triton.jit
def _per_token_group_quant_fp8(
    y_ptr,
    y_q_ptr,
    y_s_ptr,
    group_size,
    groups_per_row,
    y_row_stride,
    y_s_row_stride,
    y_s_col_stride,
    BLOCK: tl.constexpr,
    FP8_MAX: tl.constexpr,
    EPS: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
):
    """Quantize one group of a row; the output rows are compact."""
    g_id = tl.program_id(0).to(tl.int64)
    row = g_id // groups_per_row
    group = g_id % groups_per_row
    cols = tl.arange(0, BLOCK)
    mask = cols < group_size
    y = tl.load(
        y_ptr + row * y_row_stride + group * group_size + cols, mask=mask, other=0.0
    ).to(tl.float32)
    y_q, y_s = _quantize_group(y, FP8_MAX, EPS, ROUND_SCALE)
    tl.store(y_q_ptr + g_id * group_size + cols, y_q, mask=mask)
    tl.store(y_s_ptr + row * y_s_row_stride + group * y_s_col_stride, y_s)


@triton.jit
def _per_token_group_fp8_fake_quant_inplace(
    x_ptr,
    group_size,
    groups_per_row,
    row_stride,
    BLOCK: tl.constexpr,
    FP8_MAX: tl.constexpr,
    EPS: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
):
    """Quantize and immediately dequantize one logical group in place.

    Keeping the FP8 round trip in one program avoids materializing the FP8
    tensor and scale tensor when callers only need the QAT-rounded value.
    ``row_stride`` deliberately supports a prefix slice of a wider tensor,
    which is the layout used by latent KV caches.
    """
    g_id = tl.program_id(0).to(tl.int64)
    base = g_id // groups_per_row * row_stride + g_id % groups_per_row * group_size
    cols = tl.arange(0, BLOCK)
    mask = cols < group_size
    x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    quantized, scale = _quantize_group(x, FP8_MAX, EPS, ROUND_SCALE)
    tl.store(x_ptr + base + cols, quantized.to(tl.float32) * scale, mask=mask)


def block_fp8_scale_to_float32(scale: torch.Tensor) -> torch.Tensor:
    """Normalize a checkpoint's block-FP8 scale tensor to FP32.

    Checkpoints store the per-block scale in one of three ways: already FP32,
    as ``float8_e8m0fnu``, or as raw ``uint8`` E8M0 exponent bytes.  The last
    form is a bit pattern, not a small integer -- casting it with ``.float()``
    would silently produce values like 127.0 instead of 1.0 -- so shift it into
    the FP32 exponent field instead.
    """
    if scale.dtype == torch.float8_e8m0fnu:
        return scale.float()
    if scale.dtype == torch.uint8:
        return (scale.to(torch.int32) << 23).view(torch.float32)
    return scale.float()


def per_token_group_fp8_fake_quant_inplace(
    x: torch.Tensor,
    group_size: int,
    *,
    round_scale: bool = False,
) -> torch.Tensor:
    """Apply an E4M3 per-group fake-quantization round trip in place.

    The result is numerically equivalent to
    :func:`per_token_group_quant_fp8` followed by FP32 dequantization, but it
    uses no temporary tensors and a single GPU launch. The last dimension is
    grouped; compact tensors and prefix slices of compact tensors are accepted.
    """
    if not x.is_cuda:
        raise ValueError("FP8 fake quantization requires a CUDA tensor")
    if x.dtype is not torch.bfloat16:
        raise TypeError(f"FP8 fake quantization expects bfloat16, got {x.dtype}")
    if x.ndim < 2:
        raise ValueError("FP8 fake quantization expects at least two dimensions")
    width = x.shape[-1]
    if width % group_size:
        raise ValueError(
            f"last dimension {width} must be divisible by group_size {group_size}"
        )
    if x.stride(-1) != 1:
        raise ValueError("FP8 fake-quantization groups must be contiguous")

    row_stride = x.stride(-2)
    expected_stride = row_stride
    for dim in range(x.ndim - 2, 0, -1):
        expected_stride *= x.shape[dim]
        if x.stride(dim - 1) != expected_stride:
            raise ValueError(
                "FP8 fake quantization requires compact logical rows or a "
                "prefix slice of compact rows"
            )

    rows = x.numel() // width
    groups_per_row = width // group_size
    if rows == 0:
        return x
    block = triton.next_power_of_2(group_size)
    _per_token_group_fp8_fake_quant_inplace[(rows * groups_per_row,)](
        x,
        group_size,
        groups_per_row,
        row_stride,
        BLOCK=block,
        FP8_MAX=_FP8_MAX,
        EPS=_GROUP_EPS,
        ROUND_SCALE=round_scale,
        num_warps=min(max(block // 256, 1), 8),
        num_stages=1,
    )
    return x


def per_token_group_quant_fp8(
    x: torch.Tensor,
    group_size: int,
    *,
    column_major_scales: bool = False,
    round_scale: bool = False,
    row_multiple: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize every ``group_size`` values of each row of ``x`` to E4M3.

    Returns the quantized tensor and the FP32 scales ``[rows, groups]``, which
    ``column_major_scales`` stores as the transpose of a compact tensor.
    ``round_scale`` rounds each scale up to the next power of two (UE8M0), as
    ``scale_fmt="ue8m0"`` checkpoints (e.g. DeepSeek-V3.2) expect. Both results
    have ``rows`` rounded up to ``row_multiple``; the spare rows are not written.
    """
    assert x.ndim == 2 and x.stride(-1) == 1, "`x` must have contiguous rows"
    rows, width = x.shape
    assert width % group_size == 0, (
        f"the last dimension of `x` {width} must be divisible "
        f"by `group_size` {group_size}"
    )
    groups = width // group_size
    room = -(-rows // row_multiple) * row_multiple
    padded_q = torch.empty((room, width), device=x.device, dtype=torch.float8_e4m3fn)
    if column_major_scales:
        padded_s = torch.empty(groups, room, device=x.device, dtype=torch.float32).t()
    else:
        padded_s = torch.empty(room, groups, device=x.device, dtype=torch.float32)
    if rows == 0:
        return padded_q, padded_s
    x_q, x_s = padded_q[:rows], padded_s[:rows]

    # The compiled kernels launch much faster, but do not round the scales.
    sgl_quant = None if round_scale else _sgl_group_quant_fp8()
    if sgl_quant is not None and x.is_contiguous() and (
        not column_major_scales or group_size in (16, 32, 64, 128)
    ):
        # The v2 kernel writes the scales through their strides. Its values
        # and scales may differ from the Triton kernel's in the last bit.
        # The argument is explicit because the wrapper otherwise imports
        # sglang just to read an env var.
        sgl_quant(
            x, x_q, x_s, group_size, _GROUP_EPS, -_FP8_MAX, _FP8_MAX,
            enable_v2=column_major_scales,
        )
        return padded_q, padded_s

    block = triton.next_power_of_2(group_size)
    _per_token_group_quant_fp8[(rows * groups,)](
        x,
        x_q,
        x_s,
        group_size,
        groups,
        x.stride(0),
        x_s.stride(0),
        x_s.stride(1),
        BLOCK=block,
        FP8_MAX=_FP8_MAX,
        EPS=_GROUP_EPS,
        ROUND_SCALE=round_scale,
        num_warps=min(max(block // 256, 1), 8),
        num_stages=1,
    )
    return padded_q, padded_s

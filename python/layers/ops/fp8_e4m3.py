"""FP8 E4M3 (``float8_e4m3fn``) conversion by integer ops in Triton.

Kernels read and write FP8 caches through ``uint8`` views, so the same code
runs on GPUs without native FP8 conversions (SM80).
"""

import triton
import triton.language as tl

# ``e4m3_to_half`` returns the value divided by this; fold it into a scale.
E4M3_HALF_SCALE = 256.0


@triton.jit
def e4m3_to_half(bits):
    """``float8_e4m3fn`` bytes (uint8) to FP16 values scaled by 1/256.

    E4M3 sign, exponent and mantissa land on FP16's fields with an exponent
    bias 8 lower, so the shifted bits read as the value divided by 256;
    E4M3 subnormals map onto FP16 subnormals the same way.
    """
    bits = bits.to(tl.uint16)
    return (((bits & 0x80) << 8) | ((bits & 0x7F) << 7)).to(tl.float16, bitcast=True)


@triton.jit
def float_to_e4m3(x):
    """FP32 values to ``float8_e4m3fn`` bytes (uint8), saturating at 448.

    Rounds to nearest even. Normal values round the FP32 mantissa to three
    bits and rebias the exponent; values below the smallest normal (2^-6)
    become subnormal multiples of 2^-9, shifted out of the full significand.
    """
    magnitude = tl.minimum(tl.abs(x), 448.0)
    bits = magnitude.to(tl.uint32, bitcast=True)
    rounded = bits + 0x7FFFF + ((bits >> 20) & 1)
    normal = (rounded >> 20) - (120 << 3)
    # magnitude / 2^-9 = significand * 2^(exponent - 141), exponent <= 120.
    exponent = (bits >> 23).to(tl.int32)
    shift = tl.minimum(tl.maximum(141 - exponent, 21), 31).to(tl.uint32)
    significand = (bits & 0x7FFFFF) | 0x800000
    half = (1 << (shift - 1)) - 1
    subnormal = (significand + half + ((significand >> shift) & 1)) >> shift
    code = tl.where(magnitude < 0.015625, subnormal, normal)
    sign = (x.to(tl.uint32, bitcast=True) >> 24) & 0x80
    return (code | sign).to(tl.uint8)

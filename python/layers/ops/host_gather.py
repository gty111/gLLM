"""Gather embedding rows that live in host memory, from a GPU kernel.

A table registered with the CUDA driver is mapped into the device address
space, so a kernel reads its rows over the host link without a staging copy.
Lookups whose indices are known on the device (hashed n-gram IDs) then cost
one pass over the selected rows, and the table itself takes no GPU memory.
The gather has fixed launch arguments, so it can be captured in CUDA graphs.
"""

import torch
import triton
import triton.language as tl

_REGISTER_PORTABLE_MAPPED = 3  # cudaHostRegisterPortable | cudaHostRegisterMapped


def register_host_table(table: torch.Tensor) -> torch.Tensor:
    """Pin ``table`` in place and map it into the device address space.

    Registration avoids the pinned allocator, which rounds requests up to a
    power of two; a table of tens of gigabytes would waste up to half again.
    """
    if table.device.type != "cpu" or not table.is_contiguous():
        raise ValueError("A host table must be a contiguous CPU tensor")
    if table.numel():
        error = torch.cuda.cudart().cudaHostRegister(
            table.data_ptr(), table.numel() * table.element_size(), _REGISTER_PORTABLE_MAPPED
        )
        if int(error) != 0:
            raise RuntimeError(f"cudaHostRegister failed ({int(error)}) for a {table.nbytes} byte table")
    return table


def unregister_host_table(table: torch.Tensor) -> None:
    if table is not None and table.numel():
        torch.cuda.cudart().cudaHostUnregister(table.data_ptr())


@triton.jit
def _decode_e4m3fn(raw):
    bits = raw.to(tl.uint32)
    magnitude = bits & 0x7F
    # Normal values have the same bit layout after adjusting the exponent bias.
    normal = ((magnitude << 20) + (120 << 23)).to(tl.float32, bitcast=True)
    subnormal = magnitude.to(tl.float32) * (2.0 ** -9)
    value = tl.where(magnitude < 8, subnormal, normal)
    value = tl.where(magnitude == 0x7F, float("nan"), value)
    return (value.to(tl.uint32, bitcast=True) | ((bits & 0x80) << 24)).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _gather_rows(table, rows, valid, scale, out, width: tl.constexpr, block: tl.constexpr,
                 fp8: tl.constexpr, native_fp8: tl.constexpr, has_scale: tl.constexpr):
    i = tl.program_id(0)
    keep = tl.load(valid + i) != 0
    row = tl.load(rows + i).to(tl.int64)
    cols = tl.arange(0, block)
    inside = (cols < width) & keep
    if fp8:
        raw = tl.load(table + row * width + cols, mask=inside, other=0)
        if native_fp8:
            values = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        else:
            values = _decode_e4m3fn(raw)
    else:
        values = tl.load(table + row * width + cols, mask=inside, other=0.0).to(tl.float32)
    if has_scale:
        # Round as the resident lookup does: rows and scale in the output
        # dtype, their product rounded once.
        values = values.to(out.dtype.element_ty).to(tl.float32)
        values = values * tl.load(scale).to(out.dtype.element_ty).to(tl.float32)
    values = tl.where(inside, values, 0.0)
    tl.store(out + i.to(tl.int64) * width + cols, values.to(out.dtype.element_ty), mask=cols < width)


def gather_host_rows(table, rows, valid, scale=None, dtype=torch.bfloat16):
    """``out[i] = table[rows[i]] * scale`` where ``valid[i]``, else zeros.

    ``table`` is a registered host tensor (``register_host_table``); ``rows``
    and ``valid`` are flat device tensors of equal length. FP8 tables are read
    as bytes and widened in the kernel.
    """
    count, width = rows.numel(), table.shape[1]
    out = torch.empty(count, width, device=rows.device, dtype=dtype)
    if count == 0:
        return out
    fp8 = table.dtype == torch.float8_e4m3fn
    native_fp8 = fp8 and (
        torch.version.cuda is None or torch.cuda.get_device_capability(rows.device) >= (8, 9)
    )
    source = table.view(torch.uint8) if fp8 else table
    _gather_rows[(count,)](
        source,
        rows,
        valid.to(torch.uint8) if valid.dtype == torch.bool else valid,
        out if scale is None else scale,
        out,
        width=width,
        block=triton.next_power_of_2(width),
        fp8=fp8,
        native_fp8=native_fp8,
        has_scale=scale is not None,
    )
    return out

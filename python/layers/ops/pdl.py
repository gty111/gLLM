"""Programmatic dependent launch (PDL) for small Triton kernels.

With PDL a kernel may be scheduled while its predecessor in the stream is
still draining, hiding the launch and block-dispatch gap between consecutive
small kernels (decode runs thousands of them per step). A kernel launched
this way must execute ``griddepcontrol.wait`` before it touches memory the
predecessor reads or writes; :func:`pdl_prologue` does that first and then
lets the next kernel launch early in turn (:func:`pdl_mode` picks when).
"""

from functools import cache

import torch
import triton
import triton.language as tl
from triton.language.extra import cuda as tl_cuda


@cache
def _pdl_device(index: int) -> bool:
    return torch.cuda.get_device_capability(index)[0] >= 9


def pdl_enabled(tensor: torch.Tensor) -> bool:
    """Whether kernels on ``tensor``'s device may launch with PDL (SM90+)."""
    if not tensor.is_cuda:
        return False
    index = tensor.device.index
    return _pdl_device(torch.cuda.current_device() if index is None else index)


@cache
def _sm_count(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def pdl_mode(tensor: torch.Tensor, ctas: int) -> int:
    """``PDL`` value for a kernel of ``ctas`` blocks on ``tensor``'s device.

    A small grid (1), at most a quarter as many blocks as SMs, releases its
    successor at entry so the successor's launch hides entirely behind it.
    A larger grid (2) releases it after its stores: released at entry, the
    successor's blocks would hold SM slots this grid's own blocks still
    need (releasing a 64-row HC chain at entry was 6% slower than without
    PDL). The quarter-wave split measured best for HC decode chains of 1 to
    64 rows. Grids beyond four waves (0) launch without PDL: the launch gap
    is negligible next to them, and they were not measured with it.
    """
    if not pdl_enabled(tensor):
        return 0
    index = tensor.device.index
    sms = _sm_count(torch.cuda.current_device() if index is None else index)
    if 4 * ctas <= sms:
        return 1
    return 2 if ctas <= 4 * sms else 0


@triton.jit
def pdl_prologue(PDL: tl.constexpr):
    """Wait for the predecessor's writes before any global access."""
    if PDL > 0:
        tl_cuda.gdc_wait()
    if PDL == 1:
        tl_cuda.gdc_launch_dependents()


@triton.jit
def pdl_epilogue(PDL: tl.constexpr):
    """Release the next kernel after this program's stores (mode 2)."""
    if PDL == 2:
        tl_cuda.gdc_launch_dependents()

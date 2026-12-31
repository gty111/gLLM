"""Zero a list of recurrent-state slots in one launch."""

from typing import List

import torch
import triton
import triton.language as tl

_BLOCK = 8192


@triton.jit
def _zero_slots_kernel(base, slots, slot_stride, entry_bytes, BLOCK: tl.constexpr):
    slot = tl.load(slots + tl.program_id(0)).to(tl.int64)
    offset = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tl.store(base + slot * slot_stride + offset, tl.zeros([BLOCK], tl.uint8),
             mask=offset < entry_bytes)


def zero_slots(entries: torch.Tensor, slots: List[int]) -> None:
    """Zero the ``slots`` rows of ``entries`` (``[slots, bytes]``, each row one
    whole cache slot)."""
    if not slots:
        return
    if entries.device.type != "cuda":
        for slot in slots:
            entries[slot].zero_()
        return
    rows = torch.tensor(slots, dtype=torch.int64).pin_memory().to(entries.device, non_blocking=True)
    size = entries.shape[1]
    _zero_slots_kernel[(len(slots), triton.cdiv(size, _BLOCK))](
        entries, rows, entries.stride(0), size, BLOCK=_BLOCK,
    )

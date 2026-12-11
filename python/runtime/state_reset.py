"""Zero a list of recurrent-state blocks with one launch per state tensor."""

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


def slot_bytes(state: torch.Tensor) -> torch.Tensor:
    """``state`` (slot-major, each slot one contiguous entry) as ``[slots, bytes]``."""
    return state.view(state.shape[0], -1).view(torch.uint8)


def zero_slots(states: List[torch.Tensor], blocks: List[int]) -> None:
    """``state[block] = 0`` for every block of every ``[slots, bytes]`` state."""
    if not blocks or not states:
        return
    device = states[0].device
    if device.type != "cuda":
        for state in states:
            for block in blocks:
                state[block].zero_()
        return
    slots = torch.tensor(blocks, dtype=torch.int64).pin_memory().to(device, non_blocking=True)
    for state in states:
        entry = state.shape[1]
        _zero_slots_kernel[(len(blocks), triton.cdiv(entry, _BLOCK))](
            state, slots, state.stride(0), entry, BLOCK=_BLOCK,
        )

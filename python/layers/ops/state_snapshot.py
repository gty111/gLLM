"""Copy request-slot states to optional snapshot slots without host decisions."""

import math

import triton
import triton.language as tl

from gllm.layers.ops.triton_launch import launcher


@triton.jit
def _copy_slots(
    State,
    Sources,
    Targets,
    STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    target = tl.load(Targets + row).to(tl.int64)
    if target >= 0:
        source = tl.load(Sources + row).to(tl.int64)
        columns = tile * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(State + source * STRIDE + columns, columns < WIDTH, 0)
        tl.store(State + target * STRIDE + columns, value, columns < WIDTH)


_copy_launch = launcher(_copy_slots)


def copy_slot_snapshots(state, sources, targets):
    width = math.prod(state.shape[1:])
    _copy_launch[(sources.numel(), triton.cdiv(width, 256))](
        state, sources, targets, state.stride(0), width, 256
    )


@triton.jit
def _copy_history_checkpoints(
    Inputs, Bounds, Checkpoints, State,
    CHANNELS: tl.constexpr, HISTORY: tl.constexpr,
    INPUT_TOKEN: tl.constexpr, INPUT_CHANNEL: tl.constexpr,
    STATE_SLOT: tl.constexpr, STATE_TOKEN: tl.constexpr, STATE_CHANNEL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    slot = tl.load(Checkpoints + 2 * row + 1).to(tl.int64)
    if slot >= 0:
        end = (tl.load(Bounds + row) + tl.load(Checkpoints + 2 * row)).to(tl.int64)
        column = tile * BLOCK + tl.arange(0, BLOCK)
        token, channel = column // CHANNELS, column % CHANNELS
        mask = token < HISTORY
        value = tl.load(
            Inputs + (end - HISTORY + token) * INPUT_TOKEN + channel * INPUT_CHANNEL,
            mask, 0,
        )
        tl.store(
            State + slot * STATE_SLOT + token * STATE_TOKEN + channel * STATE_CHANNEL,
            value, mask,
        )


def copy_prefill_history_checkpoints(inputs, state, boundaries, checkpoints):
    """Save the pre-checkpoint history from token-major inputs into arena slots."""
    if inputs.ndim == 1:
        inputs = inputs[:, None]
        state = state[:, :, None]
    _, history, channels = state.shape
    if history:
        _copy_history_checkpoints[(checkpoints.shape[0], triton.cdiv(history * channels, 256))](
            inputs, boundaries, checkpoints, state, channels, history,
            *inputs.stride(), *state.stride(), 256,
        )

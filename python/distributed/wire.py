"""The worker's side of its messages (msgpack).

The front end and the driver worker of each DP replica exchange messages
over ZMQ, whose format the Rust crate ``gllm-protocol`` defines. The engine
core decodes the input message into one record per request
(``gllm._engine_core.WireRequest``) and admits each from it; this module
prepares a record's output constraint and media. The messages between
pipeline stages are defined here.

Structs are encoded as msgpack arrays in field order. Append new fields at the
end with a default so older senders stay decodable.
"""

from typing import Any, Dict, List, Optional, Tuple

import msgspec

from gllm._engine_core import decode_input as _decode_input


def mrope_table(flat):
    """The ``[items, 5]`` rotary segment table of its flattened rows."""
    import numpy as np

    return np.array(flat, dtype=np.int64).reshape(-1, 5)


LogprobRow = Tuple[float, List[int], List[float]]  # sampled, top ids, top values
PromptLogprob = Tuple[int, float, List[int], List[float]]


# ---------------------------------------------------------------------------
# First pipeline stage -> later stages
# ---------------------------------------------------------------------------
class StagePayload(msgspec.Struct, array_like=True):
    """One message from a first-stage rank to the same TP rank of a later
    stage: the engine core's encoded plan of one launched step and what the
    plan does not carry."""
    plan: Optional[bytes] = None
    # The requests the plan admits, in its order (the engine core's
    # ``encode_registers``, decoded by its ``Followers``).
    registers: bytes = b""
    # Requests released since the last plan.
    frees: List[int] = []
    control_cmd: int = 0
    control_data: Any = None
    # DP+PP: the group-wide token counts and graph bucket the first stage
    # agreed on, so later stages size their MoE collectives alike without
    # another barrier. ``dp_dummy_size > 0`` marks an idle group's filler
    # step of that many tokens, whose output is discarded.
    dp_counts: Optional[List[int]] = None
    dp_padded_size: Optional[int] = None
    dp_dummy_size: int = 0

    def is_empty(self) -> bool:
        return (
            self.plan is None
            and not self.registers
            and not self.frees
            and self.control_cmd == 0
            and self.dp_counts is None
            and self.dp_dummy_size == 0
        )


class StageLogprobs(msgspec.Struct, array_like=True):
    """The last stage's logprobs of one step, back to the first stage:
    per row of the step, and completed prompt logprobs by request slot."""
    rows: Optional[List[Optional[LogprobRow]]] = None
    prompt: Dict[int, List[Optional[PromptLogprob]]] = {}


_encoder = msgspec.msgpack.Encoder()
_stage_payload_decoder = msgspec.msgpack.Decoder(StagePayload)
_stage_logprobs_decoder = msgspec.msgpack.Decoder(StageLogprobs)


# ---------------------------------------------------------------------------
# Front end -> worker
# ---------------------------------------------------------------------------
_TORCH_DTYPES = {
    "float32": "float32", "bfloat16": "bfloat16", "float16": "float16",
    "int64": "int64", "int32": "int32", "uint8": "uint8", "bool": "bool",
}


_arena = None


def map_media_arena(path: str) -> None:
    """Map the front end's shared-memory media arena into this process.

    Driver workers call it during startup with their ``--media-arena``:
    the front end's open descriptor (``/proc/<pid>/fd/<fd>``), since the file
    itself is unlinked at creation so a crash cannot leave it behind.
    """
    global _arena
    import mmap

    with open(path, "r+b") as f:
        _arena = mmap.mmap(f.fileno(), 0)


def media_arena():
    if _arena is None:
        raise ValueError("media tensors reference an arena, but none is mapped")
    return _arena


def decode_tensor(t, arena=None):
    """A decoded tensor ``(name, dtype, shape, batched, data, offset)``; an
    offset is into ``arena`` (default: the front end's media arena), or keys
    a dict of the arena's bytes a TP peer received (:func:`arena_ranges`)."""
    import math

    import torch

    _, dtype_name, shape, _, data, offset = t
    name = _TORCH_DTYPES.get(dtype_name)
    if name is None:
        raise ValueError(f"unsupported tensor dtype {dtype_name}")
    dtype = getattr(torch, name)
    if offset is not None:
        count = math.prod(shape)
        if count == 0:
            return torch.empty(shape, dtype=dtype)
        if isinstance(arena, dict):
            return torch.frombuffer(arena[offset], dtype=dtype, count=count).reshape(shape)
        # A view of shared memory; its owner keeps it until the reader is done.
        return torch.frombuffer(arena if arena is not None else media_arena(), dtype=dtype, count=count, offset=offset).reshape(shape)
    if not data:
        return torch.empty(shape, dtype=dtype)
    # A writable copy: the decoded bytes are immutable.
    return torch.frombuffer(bytearray(data), dtype=dtype).reshape(shape)


# Processor outputs the vision towers consume; others (front-end bookkeeping
# such as per-item patch counts) are dropped.
MODEL_INPUTS = frozenset({
    "pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw",
    "second_per_grid_ts",
})


def arena_ranges(requests) -> List[Tuple[int, int]]:
    """The ``(offset, nbytes)`` media-arena ranges that decoded requests'
    tensors view, for TP peers that cannot map the arena."""
    import math

    import torch

    ranges = set()
    for req in requests:
        tensors = list(getattr(req, "media_tensors", None) or ())
        for item in getattr(req, "media", None) or ():
            tensors.extend(item[2] or ())
        for _, dtype_name, shape, _, _, offset in tensors:
            if offset is not None:
                itemsize = getattr(torch, _TORCH_DTYPES[dtype_name]).itemsize
                ranges.add((offset, math.prod(shape) * itemsize))
    return sorted(ranges)


def _preprocessed(items, arena=None) -> Dict[str, Any]:
    """Merge per-item processor outputs into one batch, in prompt order."""
    import torch

    parts: Dict[str, list] = {}
    batched: Dict[str, bool] = {}
    for _, _, tensors, _ in items:
        if not tensors:
            raise ValueError("a request cannot mix preprocessed and raw media")
        for t in tensors:
            if t[0] not in MODEL_INPUTS:
                continue
            parts.setdefault(t[0], []).append(decode_tensor(t, arena))
            batched[t[0]] = t[3]
    return {
        name: torch.stack(ts) if batched[name] else torch.cat(ts, dim=0)
        for name, ts in parts.items()
    }


def structured_output(spec):
    """The output constraint of a raw ``structured`` tuple ``(schema, tag,
    think_start, think_end, thinking, allow_think_start, prefix_tail)``."""
    from gllm.structured_output import StructuredOutput

    schema, tag, think_start, think_end, thinking, allow_think_start, tail = spec
    return StructuredOutput(
        schema, think_start=think_start, think_end=think_end,
        thinking=thinking, allow_think_start=allow_think_start,
        prefix_tail=tuple(tail), tag=tag,
    )


def _prepare(req, arena=None) -> None:
    """Give a decoded request its output constraint and media inputs."""
    spec = req.structured
    if spec is not None:
        req.structured_output = structured_output(spec)
    mrope = req.mrope
    if mrope is not None:
        req.mrope_table = mrope_table(mrope[0])
        req.mrope_delta = mrope[1]
    if not req.has_media:
        return
    media = req.media
    if media:
        mm_contents = {"image": [], "video": []}
        tensors = req.media_tensors
        if tensors:
            mm_contents["preprocessed"] = {
                t[0]: decode_tensor(t, arena) for t in tensors if t[0] in MODEL_INPUTS
            }
        elif any(item[2] for item in media):
            mm_contents["preprocessed"] = _preprocessed(media, arena)
        else:
            raise ValueError(f"seq {req.seq_id}: media must arrive preprocessed")
        req.mm_contents = mm_contents
        hashes = [item[3] for item in media]
        if all(hashes):
            req.mm_item_hashes = hashes
    disagg = req.disagg_items
    if disagg:
        req.mm_items = [(modality, ref) for modality, ref, _, _ in disagg]


def encode_raw(obj) -> bytes:
    """Plain msgpack of builtin values (lists, ints, strings, None)."""
    return _encoder.encode(obj)


def decode_raw(data):
    return msgspec.msgpack.decode(data)


def decode_input(data, arena=None):
    """Decode into the :class:`IPCPackage` the driver worker consumes.
    ``arena`` resolves media-arena offsets (see :func:`decode_tensor`)."""
    from gllm.distributed.comm import IPCPackage

    # Read in place: bytes, a zmq frame or a memoryview.
    requests, aborts, control, log = _decode_input(data)
    for req in requests:
        _prepare(req, arena)
    pkg = IPCPackage(requests)
    pkg.abort_ids = aborts
    pkg.log = log
    if control is not None:
        cmd, tags = control
        pkg.control_cmd = (cmd, tuple(tags or ())) if cmd in ("sleep", "wake_up") else cmd
    return pkg


def decode_stage_payload(data) -> StagePayload:
    return _stage_payload_decoder.decode(data)


def decode_stage_logprobs(data) -> StageLogprobs:
    return _stage_logprobs_decoder.decode(data)

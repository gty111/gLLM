"""What the workers' Python makes of the front end's messages.

The Rust worker loop decodes them (their format is the crate
``gllm-protocol``'s) into one record per request (``gllm._worker.Request``);
this module gives a record its output constraint and its media tensors.
"""

from typing import Any, Dict, List, Tuple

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
    a dict of the arena's bytes a TP peer received (:func:`arena_bytes`)."""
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


def arena_bytes(requests) -> List[Tuple[int, bytes]]:
    """The media-arena bytes that requests' tensors view, by offset, for TP
    peers that cannot map the arena."""
    import math

    import torch

    ranges = set()
    for req in requests:
        tensors = list(req.media_tensors or ())
        for item in req.media or ():
            tensors.extend(item[2] or ())
        for _, dtype_name, shape, _, _, offset in tensors:
            if offset is not None:
                itemsize = getattr(torch, _TORCH_DTYPES[dtype_name]).itemsize
                ranges.add((offset, math.prod(shape) * itemsize))
    return [(offset, bytes(media_arena()[offset:offset + n])) for offset, n in sorted(ranges)]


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


def prepare(req, arena=None) -> None:
    """Give a decoded request its output constraint and media inputs.
    ``arena`` resolves media-arena offsets (see :func:`decode_tensor`)."""
    spec = req.structured
    if spec is not None:
        req.structured_output = structured_output(spec)
    media = req.media
    if not media:
        return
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

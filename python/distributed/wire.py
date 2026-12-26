"""What the workers' Python makes of the front end's messages.

The Rust worker loop decodes them (their format is the crate
``gllm-protocol``'s) into one record per request (``gllm._worker.Request``);
this module gives a record its output constraint and its media tensors.
"""

from typing import List, Tuple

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
    """A decoded tensor ``(name, dtype, shape, data, offset)``; an
    offset is into ``arena`` (default: the front end's media arena), or keys
    a dict of the arena's bytes a TP peer received (:func:`arena_bytes`)."""
    import math

    import torch

    _, dtype_name, shape, data, offset = t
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


def arena_bytes(requests) -> List[Tuple[int, bytes]]:
    """The media-arena bytes that requests' tensors view, by offset, for TP
    peers that cannot map the arena."""
    import math

    import torch

    ranges = set()
    for req in requests:
        for _, _, tensors, _ in req.media or ():
            for _, dtype_name, shape, _, offset in tensors or ():
                if offset is not None:
                    itemsize = getattr(torch, _TORCH_DTYPES[dtype_name]).itemsize
                    ranges.add((offset, math.prod(shape) * itemsize))
    return [(offset, bytes(media_arena()[offset:offset + n])) for offset, n in sorted(ranges)]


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
    """Give a decoded request its output constraint and media inputs: the
    vision tower's, by name, of each item in prompt order.
    ``arena`` resolves media-arena offsets (see :func:`decode_tensor`)."""
    spec = req.structured
    if spec is not None:
        req.structured_output = structured_output(spec)
    media = req.media
    if not media:
        return
    if not all(tensors for _, _, tensors, _ in media):
        raise ValueError(f"seq {req.seq_id}: media must arrive preprocessed")
    req.mm_contents = [
        {t[0]: decode_tensor(t, arena) for t in tensors} for _, _, tensors, _ in media
    ]

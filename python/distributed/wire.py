"""Front end <-> worker wire format (msgpack).

The front end and the driver worker of each DP replica exchange these messages
over ZMQ instead of pickled Python objects, so a front end written in another
language can drive the workers. The engine core decodes the input message
into one record per request (``gllm._engine_core.WireRequest``, read like a
:class:`GenerationSequence`) and admits each from it; this module prepares a
record's output constraint and media, and encodes the messages Python sends.

Structs are encoded as msgpack arrays in field order. Append new fields at the
end with a default so older senders stay decodable.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import msgspec

from gllm._engine_core import decode_input as _decode_input
from gllm.runtime.sequence import GenerationSequence


class Structured(msgspec.Struct, array_like=True):
    schema: Optional[str]
    tag: Optional[str] = None
    think_start: Optional[int] = None
    think_end: Optional[int] = None
    thinking: bool = False
    allow_think_start: bool = False
    prefix_tail: List[int] = []


class Tensor(msgspec.Struct, array_like=True):
    name: str  # processor output name, e.g. pixel_values / image_grid_thw
    dtype: str  # torch dtype name without the "torch." prefix
    shape: List[int]
    # True: one row per item (stacked across items); False: concatenated on dim 0.
    batched: bool
    data: bytes
    # Set when the bytes live in the media arena (shared memory) instead of
    # ``data``: their offset there. The tensor is a view, not a copy.
    offset: Optional[int] = None


class MediaItem(msgspec.Struct, array_like=True):
    modality: str  # "image" | "video"
    # A URL, data URL or local path the worker's processor loads itself.
    ref: Optional[str] = None
    # Or the processor outputs, already computed by the front end (which then
    # sends a prompt with the placeholders expanded).
    tensors: Optional[List[Tensor]] = None
    # Digest of the item's processor outputs, from the front end.
    hash: Optional[bytes] = None


class Mrope(msgspec.Struct, array_like=True):
    """A prompt's multimodal rotary segment table (``[items, 5]`` flattened
    row-major, see ``multimodal/mrope.py``) and offset."""
    table: List[int]
    delta: int


class Request(msgspec.Struct, array_like=True):
    seq_id: int
    token_ids: List[int]
    finish_tokens: List[int]
    output_len: int
    requested_output_len: Optional[int]
    model_max_length: int
    ignore_eos: bool
    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float
    logprobs: Optional[int] = None  # number of top logprobs; None = off
    prompt_logprobs: Optional[int] = None
    structured: Optional[Structured] = None
    media: Optional[List[MediaItem]] = None
    # Encoder disaggregation: prompt-ordered raw items for the encoder; the
    # token ids are then a skeleton with one sentinel per item.
    disagg_items: Optional[List[MediaItem]] = None
    # Processor outputs of all ``media`` items, already merged per name in
    # prompt order (the items then carry only their modality).
    media_tensors: Optional[List[Tensor]] = None
    # The prompt as the prefix cache keys it (media positions carry ids
    # derived from their item's digest), from the front end.
    hash_token_ids: Optional[List[int]] = None
    # Models with multimodal rotary positions: computed by the front end.
    mrope: Optional[Mrope] = None


class Control(msgspec.Struct, array_like=True):
    cmd: str  # start_profile | stop_profile | sleep | wake_up
    tags: Optional[List[str]] = None


class Input(msgspec.Struct, array_like=True):
    requests: List[Request] = []
    aborts: List[int] = []
    control: Optional[Control] = None
    log: Optional[bool] = None


LogprobRow = Tuple[float, List[int], List[float]]  # sampled, top ids, top values
PromptLogprob = Tuple[int, float, List[int], List[float]]


class Output(msgspec.Struct, array_like=True):
    seq_ids: List[int] = []
    tokens: List[Union[int, List[int]]] = []  # a list when MTP commits several
    logprobs: List[Optional[LogprobRow]] = []
    prompt_logprobs: Dict[int, List[Optional[PromptLogprob]]] = {}
    finished: List[int] = []
    errors: Dict[int, str] = {}
    control_ack: Optional[Dict[str, Any]] = None
    error_codes: Dict[int, str] = {}  # absent: the request exceeds cache capacity
    # Prompt tokens read from / newly written to the prefix cache, sent with
    # a request's first token.
    prompt_cache: Dict[int, Tuple[int, int]] = {}
    # Prompts expanded after the front end submitted them (media an outside
    # encoder fills), sent with a request's first token.
    prompts: Dict[int, List[int]] = {}


# ---------------------------------------------------------------------------
# First pipeline stage -> later stages
# ---------------------------------------------------------------------------
class Register(msgspec.Struct, array_like=True):
    """What a later stage keeps of a request the first stage admits, sent
    once at admission (decoded by the engine core's ``Followers``). Media
    are prepared on the first stage only."""
    seq_id: int
    prompt_token_ids: List[int]
    prompt_len: int
    finish_tokens: List[int]
    ignore_eos: bool
    output_len: int
    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float
    raw_prompt_len: int
    # Whether the stage seeds a repetition-penalty mask from the prompt.
    keep_prompt: bool
    # The output constraint as the first stage validated it.
    structured: Optional[Structured] = None


class StagePayload(msgspec.Struct, array_like=True):
    """One message from a first-stage rank to the same TP rank of a later
    stage: the engine core's encoded plan of one launched step and what the
    plan does not carry."""
    plan: Optional[bytes] = None
    # msgpack ``Register``s of the requests the plan admits, in its order.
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
_output_decoder = msgspec.msgpack.Decoder(Output)
_stage_payload_decoder = msgspec.msgpack.Decoder(StagePayload)
_stage_logprobs_decoder = msgspec.msgpack.Decoder(StageLogprobs)


# ---------------------------------------------------------------------------
# Front end -> worker
# ---------------------------------------------------------------------------
def _media_items(mm_contents) -> Optional[List[MediaItem]]:
    if mm_contents is None:
        return None
    if mm_contents.get("preprocessed") is not None:
        raise NotImplementedError("preprocessed media need the media arena")
    items = []
    for modality in ("image", "video"):
        for ref in mm_contents.get(modality, ()):
            if not isinstance(ref, str):
                raise TypeError(f"{modality} inputs must be URLs or paths, got {type(ref).__name__}")
            items.append(MediaItem(modality, ref))
    return items


def request_from_seq(seq: GenerationSequence) -> Request:
    so = seq.structured_output
    structured = None
    if so is not None:
        structured = Structured(
            so.schema, so.tag, so.think_start, so.think_end, so.thinking,
            so.allow_think_start, list(so.prefix_tail),
        )
    mm_items = getattr(seq, "mm_items", None)
    return Request(
        seq_id=seq.seq_id,
        token_ids=list(seq.token_ids),
        finish_tokens=list(seq.finish_tokens),
        output_len=seq.output_len,
        requested_output_len=getattr(seq, "requested_output_len", None),
        model_max_length=getattr(seq, "model_max_length", 0),
        ignore_eos=seq.ignore_eos,
        temperature=seq.temperature,
        top_p=seq.top_p,
        top_k=seq.top_k,
        repetition_penalty=seq.repetition_penalty,
        logprobs=seq.num_top_logprobs if seq.logprobs_enabled else None,
        prompt_logprobs=seq.num_prompt_logprobs if seq.prompt_logprobs_enabled else None,
        structured=structured,
        media=_media_items(seq.mm_contents),
        disagg_items=(
            [MediaItem(modality, ref) for modality, ref in mm_items] if mm_items else None
        ),
    )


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
        import numpy as np

        req.mrope_table = np.array(mrope[0], dtype=np.int64).reshape(-1, 5)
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
            for modality, ref, _, _ in media:
                mm_contents[modality].append(ref)
        req.mm_contents = mm_contents
        hashes = [item[3] for item in media]
        if all(hashes):
            req.mm_item_hashes = hashes
    disagg = req.disagg_items
    if disagg:
        req.mm_items = [(modality, ref) for modality, ref, _, _ in disagg]


def encode_input(pkg) -> bytes:
    """Encode a front-end :class:`IPCPackage`."""
    control = None
    cmd = pkg.control_cmd
    if isinstance(cmd, tuple):  # sleep mode: (name, tags)
        control = Control(cmd[0], list(cmd[1]) if cmd[1] is not None else None)
    elif cmd is not None:
        control = Control(cmd)
    return _encoder.encode(Input(
        [request_from_seq(seq) for seq in pkg.schedule_lists],
        list(pkg.abort_ids),
        control,
        pkg.log,
    ))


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


# ---------------------------------------------------------------------------
# Worker -> front end
# ---------------------------------------------------------------------------
def encode_output(pkg) -> bytes:
    """Encode a worker :class:`IPCPackage`."""
    return _encoder.encode(Output(
        pkg.act_schedule_ids,
        pkg.next_tokens,
        pkg.logprobs,
        pkg.prompt_logprobs,
        pkg.free_ids,
        getattr(pkg, "request_errors", None) or {},
        pkg.control_ack,
        getattr(pkg, "request_error_codes", None) or {},
        getattr(pkg, "prompt_cache", None) or {},
        getattr(pkg, "prompts", None) or {},
    ))


def decode_output(data: bytes):
    from gllm.distributed.comm import IPCPackage

    msg = _output_decoder.decode(data)
    pkg = IPCPackage([])
    pkg.act_schedule_ids = msg.seq_ids
    pkg.next_tokens = msg.tokens
    pkg.logprobs = msg.logprobs
    pkg.prompt_logprobs = msg.prompt_logprobs
    pkg.free_ids = msg.finished
    pkg.request_errors = msg.errors
    pkg.control_ack = msg.control_ack
    pkg.request_error_codes = msg.error_codes
    pkg.prompt_cache = msg.prompt_cache
    pkg.prompts = msg.prompts
    return pkg


# ---------------------------------------------------------------------------
# Between pipeline stages
# ---------------------------------------------------------------------------
def encode_registers(seqs) -> bytes:
    """The msgpack ``Register``s of first-stage request records."""
    regs = []
    for seq in seqs:
        so = getattr(seq, "structured_output", None)
        regs.append(Register(
            seq.seq_id, list(seq.token_ids[:seq.prompt_len]), seq.prompt_len,
            list(seq.finish_tokens), bool(seq.ignore_eos), seq.output_len,
            float(seq.temperature), float(seq.top_p), seq.top_k,
            float(seq.repetition_penalty), seq.raw_prompt_len,
            seq.repetition_penalty != 1.0,
            None if so is None else Structured(
                so.schema, so.tag, so.think_start, so.think_end, so.thinking,
                so.allow_think_start, list(so.prefix_tail)),
        ))
    return _encoder.encode(regs) if regs else b""


def decode_stage_payload(data) -> StagePayload:
    return _stage_payload_decoder.decode(data)


def decode_stage_logprobs(data) -> StageLogprobs:
    return _stage_logprobs_decoder.decode(data)

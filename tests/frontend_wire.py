"""The front end's side of its messages with the workers, for tests: a
second writer and reader of the format ``rust/protocol`` defines, so that a
change there which breaks the layout fails here."""

from typing import Any, Dict, List, Optional, Tuple, Union

import msgspec

from gllm._worker import encode_registers as _encode_registers
from gllm.distributed.wire import decode_input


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
    row-major: each media item's first token, merged ``t``, ``h``, ``w``
    and whether it is a video; computed by the Rust front end) and offset."""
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


_encoder = msgspec.msgpack.Encoder()
_output_decoder = msgspec.msgpack.Decoder(Output)


def request_from_seq(seq) -> Request:
    """The message that makes the worker's record ``seq``."""
    so = seq.structured_output
    structured = None
    if so is not None:
        structured = Structured(
            so.schema, so.tag, so.think_start, so.think_end, so.thinking,
            so.allow_think_start, list(so.prefix_tail),
        )
    return Request(
        seq_id=seq.seq_id,
        token_ids=list(seq.token_ids),
        finish_tokens=list(seq.finish_tokens),
        output_len=seq.output_len,
        requested_output_len=seq.requested_output_len,
        model_max_length=seq.model_max_length,
        ignore_eos=seq.ignore_eos,
        temperature=seq.temperature,
        top_p=seq.top_p,
        top_k=seq.top_k,
        repetition_penalty=seq.repetition_penalty,
        logprobs=seq.num_top_logprobs if seq.logprobs_enabled else None,
        prompt_logprobs=seq.num_prompt_logprobs if seq.prompt_logprobs_enabled else None,
        structured=structured,
        disagg_items=(
            [MediaItem(modality, ref) for modality, ref in seq.mm_items] if seq.mm_items else None
        ),
    )


def encode_input(seqs=(), aborts=(), control=None, log=True) -> bytes:
    """One input message; ``control`` is a command or ``(command, tags)``."""
    if isinstance(control, tuple):
        control = Control(control[0], list(control[1]))
    elif control is not None:
        control = Control(control)
    return _encoder.encode(Input([request_from_seq(seq) for seq in seqs], list(aborts), control, log))


def received(req: Request):
    """The worker's record of one request message."""
    return decode_input(_encoder.encode(Input([req]))).schedule_lists[0]


def records(seqs) -> list:
    """``seqs`` as the worker holds them once received."""
    return decode_input(encode_input(seqs)).schedule_lists


def encode_registers(seqs) -> bytes:
    """The registrations a first pipeline stage sends for ``seqs``."""
    return _encode_registers(records(seqs))


def decode_output(data) -> Output:
    return _output_decoder.decode(data)

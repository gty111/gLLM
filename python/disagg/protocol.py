"""Wire formats for the encoder-disaggregation control plane.

Messages are msgpack over ZMQ PUSH/PULL: msgspec structs encoded as arrays in
field order, so the encoder service need not be Python. They are tiny -- the
bulk payload (the visual embedding tensor) never travels the control plane;
it goes GPU->GPU over NIXL (:mod:`gllm.transfer.nixl_transfer`).

Both ends of the job and meta channels are Rust (the LM coordinator in
``rust/disagg``, the encoder service in ``rust/frontend/src/encoder``); the encoder's Python GPU
worker decodes the jobs the LM sent (:class:`EncoderJob`) and signals over
NIXL with the notifications below. The job channel (LM -> encoder) carries a
tagged union, ``[tag, field, ...]`` with tag ``"job"``, ``"target"`` or
``"cancel"``. Append new fields at the end with a default so older senders
stay decodable.
"""

from __future__ import annotations

from typing import List

import msgspec


class Region(msgspec.Struct, array_like=True):
    """One LM TP rank's registered arena, as the encoder writes into it."""

    agent_name: str  # NIXL agent name of the region's owner
    base_addr: int  # device pointer of the region start (bytes)
    length: int  # region length in bytes
    dev_id: int  # CUDA device ordinal on the owner


class EncoderJob(msgspec.Struct, array_like=True, tag="job"):
    """LM PP0 -> Encoder: "encode this one mm item".

    ``content`` is the *raw* mm reference (image URL / path / base64 / video
    ref) exactly as the OpenAI request carried it -- the encoder owns all pixel
    IO + processing.

    The job carries no destination: the LM learns the item's row count from
    its meta (the encoder sends it first), allocates that many embedding
    pages in its cache arena and sends them in a ``"target"`` message. Under LM tensor parallelism the
    *same* embedding is needed on every LM TP rank, so it is multi-written into
    every rank's arena (``dst_regions``, rank order; index 0 == TP0) at the
    same page ids, and a *single* notification goes to TP0
    (``lm_agent_names[0]``).
    """

    seq_id: int
    # Item index in *prompt order* (matching the skeleton sentinel order):
    # the LM coordinator assigns it by the item's position in the prompt,
    # so it pairs the i-th sentinel with the i-th encoder job regardless of
    # modality interleaving.
    item_idx: int
    modality: str  # "image" | "video"
    content: str
    # Each LM TP rank's whole registered arena, plus its embedding page layout
    # (identical across ranks): page ``p`` row ``r`` is at byte
    # ``p * dst_page_stride + r * row_bytes`` of the region.
    dst_regions: List[Region] = []
    dst_page_stride: int = 0
    dst_rows_per_page: int = 0
    # LM meta-channel (TP0) + per-rank NIXL agent names so a freshly discovered
    # encoder can reply without a separate registry round-trip.
    # ``lm_agent_names[0]`` is TP0 and is the single notification target.
    lm_meta_addr: str = ""
    lm_agent_names: List[str] = []


_encoder = msgspec.msgpack.Encoder()
_job_decoder = msgspec.msgpack.Decoder(EncoderJob)


def encode(job: EncoderJob) -> bytes:
    return _encoder.encode(job)


def decode_job(raw: bytes) -> EncoderJob:
    return _job_decoder.decode(raw)


def emb_notif(seq_id: int, item_idx: int) -> bytes:
    """Canonical NIXL notification payload for "(seq, item) embedding ready"."""
    return f"emb:{seq_id}:{item_idx}".encode()


def emb_partial_notif(seq_id: int, item_idx: int, rows: int) -> bytes:
    """Encoder -> LM TP0: rows ``[0, rows)`` of the item's embedding have
    landed in every rank's pages (segment-streamed video). The final segment is
    signalled with the regular :func:`emb_notif`."""
    return f"embp:{seq_id}:{item_idx}:{rows}".encode()


def emb_fail_notif(seq_id: int, item_idx: int) -> bytes:
    """Encoder -> LM TP0: this replica gave up on the item (bad input,
    transfer failure, ...); the LM re-dispatches it right away."""
    return f"embf:{seq_id}:{item_idx}".encode()

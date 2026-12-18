"""The encoder job is a msgpack array in field order led by its tag: the LM's
Rust coordinator writes it (``job_carries_the_layout`` pins the same array)
and the encoder's Python worker reads it."""

import msgspec
import pytest

from gllm.disagg import protocol
from gllm.disagg.protocol import EncoderJob, Region


def _raw(msg):
    return msgspec.msgpack.decode(protocol.encode(msg))


def test_job_channel_layout_and_roundtrip():
    job = EncoderJob(
        seq_id=3, item_idx=1, modality="image", content="data:image/png;base64,AA==",
        dst_regions=[Region("lm-0", 1 << 40, 4096, 0), Region("lm-1", 1 << 41, 4096, 1)],
        dst_page_stride=1024, dst_rows_per_page=8,
        lm_meta_addr="tcp://127.0.0.1:5000", lm_agent_names=["lm-0", "lm-1"],
    )
    assert _raw(job) == [
        "job", 3, 1, "image", "data:image/png;base64,AA==",
        [["lm-0", 1 << 40, 4096, 0], ["lm-1", 1 << 41, 4096, 1]],
        1024, 8, "tcp://127.0.0.1:5000", ["lm-0", "lm-1"],
    ]
    assert protocol.decode_job(protocol.encode(job)) == job


def test_unknown_tag_is_rejected():
    with pytest.raises(msgspec.ValidationError):
        protocol.decode_job(msgspec.msgpack.encode(["nope", 1, 2]))

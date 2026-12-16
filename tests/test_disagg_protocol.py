"""The encoder-disaggregation control plane is msgpack arrays in field order
(job-channel messages lead with a tag), so a non-Python peer can speak it."""

import msgspec
import pytest

from gllm.disagg import protocol
from gllm.disagg.protocol import EmbCancel, EmbTarget, EncoderJob, MmItemMeta, Region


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
    assert _raw(EmbTarget(3, 1, [4, 9])) == ["target", 3, 1, [4, 9]]
    assert _raw(EmbCancel(3, 1)) == ["cancel", 3, 1]
    for msg in (job, EmbTarget(3, 1, [4, 9]), EmbCancel(3, 1)):
        assert protocol.decode_job(protocol.encode(msg)) == msg


def test_meta_layout_and_roundtrip():
    meta = MmItemMeta(3, 1, "video", 64, 2048, [2, 16, 16], b"\x01\x02", 0.5)
    assert _raw(meta) == [3, 1, "video", 64, 2048, [2, 16, 16], b"\x01\x02", 0.5]
    assert protocol.decode_meta(protocol.encode(meta)) == meta
    # The trailing optional field may be left out by a sender.
    short = msgspec.msgpack.encode([3, 1, "image", 4, 8, [1, 4, 4], b""])
    assert protocol.decode_meta(short).second_per_grid_ts is None


def test_unknown_tag_is_rejected():
    with pytest.raises(msgspec.ValidationError):
        protocol.decode_job(msgspec.msgpack.encode(["nope", 1, 2]))

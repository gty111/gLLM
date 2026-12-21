import msgspec
import pytest

from gllm.distributed import wire
from gllm.distributed.comm import IPCPackage
from gllm.runtime.sequence import GenerationSequence
from gllm.structured_output import StructuredOutput

pytestmark = pytest.mark.core


def _seq(**kw):
    seq = GenerationSequence(
        7, [1, 2, 3], [151645, 151643], 32, False, 0.7, 0.8, 20, 1.05,
        kw.get("mm_contents"), True, 3, True, 2,
        structured_output=kw.get("structured_output"),
    )
    seq.mm_items = kw.get("mm_items")
    seq.requested_output_len = 32
    seq.model_max_length = 4096
    return seq


_FIELDS = (
    "seq_id", "token_ids", "finish_tokens", "output_len", "ignore_eos", "temperature",
    "top_p", "top_k", "repetition_penalty", "mm_contents", "logprobs_enabled",
    "num_top_logprobs", "prompt_logprobs_enabled", "num_prompt_logprobs",
    "structured_output", "mm_items", "requested_output_len", "model_max_length",
    "raw_prompt_len", "prompt_len",
)


def _roundtrip_input(pkg):
    return wire.decode_input(wire.encode_input(pkg))


@pytest.mark.parametrize("kw", [
    {},
    {"structured_output": StructuredOutput(
        '{"type": "object"}', think_start=5, think_end=6, thinking=True,
        allow_think_start=True, prefix_tail=(9, 10), tag='{"type": "structural_tag"}')},
    {"mm_items": [("image", "a.png"), ("video", "v.mp4")]},
])
def test_request_roundtrip_keeps_every_field(kw):
    seq = _seq(**kw)
    out = _roundtrip_input(IPCPackage([seq])).schedule_lists[0]
    for name in _FIELDS:
        assert getattr(out, name) == getattr(seq, name), name


def test_greedy_requests_still_normalize_top_k():
    seq = GenerationSequence(1, [1], [2], 4, temperature=0.0, top_k=50)
    assert _roundtrip_input(IPCPackage([seq])).schedule_lists[0].top_k == 1


def test_no_top_k_limit_is_minus_one():
    seq = GenerationSequence(1, [1], [2], 4, temperature=0.7, top_k=-1)
    raw = msgspec.msgpack.decode(wire.encode_input(IPCPackage([seq])))
    raw[0][0][9] = 0  # a front end may send 0 for "no limit"
    assert wire.decode_input(msgspec.msgpack.encode(raw)).schedule_lists[0].top_k == -1


def test_older_senders_omit_trailing_fields():
    raw = msgspec.msgpack.decode(wire.encode_input(IPCPackage([_seq()])))
    raw[0][0] = raw[0][0][:11]
    out = wire.decode_input(msgspec.msgpack.encode([raw[0]])).schedule_lists[0]
    assert (out.logprobs_enabled, out.prompt_logprobs_enabled, out.structured_output) == (False, False, None)
    assert out.hash_token_ids is None and not out.has_media


def test_malformed_messages_raise():
    data = wire.encode_input(IPCPackage([_seq()]))
    with pytest.raises(ValueError, match="malformed input message"):
        wire.decode_input(data[:-3])


def test_frames_decode_in_place():
    # Received frames are read without a copy. Receivers hand over the
    # frame's ``buffer`` (a zmq.Frame itself exports no strides).
    import zmq

    data = wire.encode_input(IPCPackage([_seq()]))
    for frame in (data, bytearray(data), memoryview(data), zmq.Frame(data).buffer):
        assert wire.decode_input(frame).schedule_lists[0].token_ids == [1, 2, 3]
    with pytest.raises(ValueError, match="contiguous"):
        wire.decode_input(memoryview(data + data)[::2])


def test_records_survive_pickling():
    # The driver pickles media requests (and disaggregation events) to its
    # TP peers, after preparing them.
    import pickle

    spec = StructuredOutput('{"type": "object"}', prefix_tail=(3,))
    seq = _seq(structured_output=spec, mm_items=[("image", "a.png")])
    out = _roundtrip_input(IPCPackage([seq])).schedule_lists[0]
    out.token_ids = [5, 6, 7, 8]
    out.prompt_len = out.raw_prompt_len = 4
    out.output_len = 9
    out.hash_token_ids = [5, -1, -1, 8]
    out.mm_contents = {"image": ["a.png"], "video": []}
    out._media = ("layout", 1)
    back = pickle.loads(pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL))
    for name in _FIELDS + ("hash_token_ids", "_media"):
        assert getattr(back, name) == getattr(out, name), name


@pytest.mark.parametrize("cmd", [None, "start_profile", "stop_profile",
                                 ("sleep", ("weights", "kv_cache")), ("wake_up", ())])
def test_aborts_and_control_commands(cmd):
    pkg = IPCPackage([])
    pkg.abort_ids = [4, 5]
    pkg.control_cmd = cmd
    pkg.log = False
    out = _roundtrip_input(pkg)
    assert out.abort_ids == [4, 5] and out.control_cmd == cmd and out.log is False
    assert out.schedule_lists == []


def test_output_roundtrip():
    pkg = IPCPackage([])
    pkg.act_schedule_ids = [1, 2]
    pkg.next_tokens = [11, [12, 13, 14]]  # plain and MTP rows
    pkg.logprobs = [None, (-0.5, [12, 3], [-0.5, -1.25])]
    pkg.prompt_logprobs = {2: [None, (5, -0.1, [5], [-0.1])]}
    pkg.free_ids = [2, 9]
    pkg.request_errors = {9: "too long"}
    pkg.control_ack = {"cmd": "sleep", "ok": True, "freed_bytes": 123}
    pkg.prompt_cache = {1: (32, 16)}
    pkg.prompts = {1: [5, 6, 6, 7]}
    out = wire.decode_output(wire.encode_output(pkg))
    assert out.act_schedule_ids == [1, 2]
    assert out.next_tokens == [11, [12, 13, 14]]
    assert out.logprobs == [None, (-0.5, [12, 3], [-0.5, -1.25])]
    assert out.prompt_logprobs == {2: [None, (5, -0.1, [5], [-0.1])]}
    assert out.free_ids == [2, 9] and out.request_errors == {9: "too long"}
    assert out.control_ack == pkg.control_ack
    assert out.prompt_cache == {1: (32, 16)}
    assert out.prompts == {1: [5, 6, 6, 7]}


@pytest.mark.parametrize("logprobs,prompt", [
    ([], {}),
    ([None, (-0.5, [12, 3], [-0.5, -1.25])], {2: [None, (5, -0.1, [5], [-0.1])]}),
    # Only the first row asked: the core leaves the rest out.
    ([(-1e-9, [], [])], {}),
    ([None, None], {1: [None, (70000, -3.0, [70000, 1, 2], [-3.0, -4.0, -5.5])] * 20}),
])
def test_core_encodes_outputs_as_the_worker_did(logprobs, prompt):
    from gllm._engine_core import encode_output

    pkg = IPCPackage([])
    pkg.act_schedule_ids = [1, 2]
    pkg.next_tokens = [11, [12, 13, 14]]
    pkg.logprobs = logprobs + [None] * (2 - len(logprobs))
    pkg.prompt_logprobs = prompt
    pkg.free_ids = [2]
    pkg.request_errors = {9: "too long"}
    data = encode_output([1, 2], [[11], [12, 13, 14]], [2], [(9, "too long")],
                         logprobs, list(prompt.items()))
    assert data == wire.encode_output(pkg)


def test_media_are_not_encoded_from_python():
    with pytest.raises(NotImplementedError):
        wire.encode_input(IPCPackage([_seq(mm_contents={"image": ["a.png"], "video": []})]))


def test_messages_are_plain_msgpack_arrays():
    # Any msgpack implementation can read them: no Python-specific types.
    seq = _seq()
    raw = msgspec.msgpack.decode(wire.encode_input(IPCPackage([seq])))
    assert isinstance(raw, list) and raw[0][0][0] == seq.seq_id


def test_preprocessed_media_merge_in_prompt_order():
    import torch

    def tensor(name, t, batched):
        dtype = str(t.dtype).removeprefix("torch.")
        return wire.Tensor(name, dtype, list(t.shape), batched, t.contiguous().view(torch.uint8).numpy().tobytes())

    a, b = torch.randn(8, 6, dtype=torch.bfloat16), torch.randn(4, 6, dtype=torch.bfloat16)
    v = torch.randn(4, 6, dtype=torch.bfloat16)
    items = [
        wire.MediaItem("image", tensors=[tensor("pixel_values", a, False), tensor("image_grid_thw", torch.tensor([1, 2, 4]), True)]),
        wire.MediaItem("video", tensors=[tensor("pixel_values_videos", v, False), tensor("video_grid_thw", torch.tensor([1, 2, 2]), True)]),
        wire.MediaItem("image", tensors=[tensor("pixel_values", b, False), tensor("image_grid_thw", torch.tensor([1, 2, 2]), True)]),
    ]
    req = wire.Request(3, [1, 2], [9], 8, 8, 4096, False, 0.0, 1.0, 0, 1.0, media=items)
    seq = wire.decode_input(msgspec.msgpack.encode(wire.Input([req]))).schedule_lists[0]
    pre = seq.mm_contents["preprocessed"]
    assert torch.equal(pre["pixel_values"], torch.cat([a, b]))
    assert pre["image_grid_thw"].tolist() == [[1, 2, 4], [1, 2, 2]]
    assert torch.equal(pre["pixel_values_videos"], v)
    assert pre["video_grid_thw"].tolist() == [[1, 2, 2]]


def test_arena_tensors_are_views_of_shared_memory(tmp_path, monkeypatch):
    import torch

    pixels = torch.randn(6, 4, dtype=torch.bfloat16)
    grid = torch.tensor([[1, 2, 3]])
    raw_p = pixels.view(torch.uint8).numpy().tobytes()
    raw_g = grid.view(torch.uint8).numpy().tobytes()
    arena = tmp_path / "arena"
    arena.write_bytes(b"\0" * 256 + raw_p + b"\0" * (512 - len(raw_p)) + raw_g + b"\0" * 64)
    monkeypatch.setattr(wire, "_arena", None)
    wire.map_media_arena(str(arena))
    tensors = [wire.Tensor("pixel_values", "bfloat16", [6, 4], False, b"", 256),
               wire.Tensor("image_grid_thw", "int64", [1, 3], True, b"", 768),
               wire.Tensor("patches_per_image", "int64", [1], True, b"", 768)]
    req = wire.Request(3, [1, 2], [9], 8, 8, 4096, False, 0.0, 1.0, 0, 1.0,
                       media=[wire.MediaItem("image")], media_tensors=tensors)
    pre = wire.decode_input(msgspec.msgpack.encode(wire.Input([req]))).schedule_lists[0].mm_contents["preprocessed"]
    assert set(pre) == {"pixel_values", "image_grid_thw"}
    assert torch.equal(pre["pixel_values"], pixels)
    assert pre["image_grid_thw"].tolist() == [[1, 2, 3]]


def test_front_end_media_keys_skip_the_worker_hash():
    import hashlib
    from types import SimpleNamespace

    import torch

    from gllm.multimodal.mixin import MmMixin

    hashes = [bytes([1] * 32), bytes([2] * 32)]
    items = [wire.MediaItem("image", hash=h) for h in hashes]
    keyed = [1, 1 << 30 | 5, 1 << 30 | 5, 2, 1 << 30 | 6]
    grids = torch.tensor([[1, 2, 4], [1, 2, 2]])
    tensors = [wire.Tensor("image_grid_thw", "int64", [2, 3], False, grids.numpy().tobytes())]
    req = wire.Request(3, [1, 9, 9, 2, 9], [9], 8, 8, 4096, False, 0.0, 1.0, 0, 1.0,
                       media=items, media_tensors=tensors, hash_token_ids=keyed)
    seq = wire.decode_input(msgspec.msgpack.encode(wire.Input([req]))).schedule_lists[0]
    assert seq.mm_item_hashes == hashes and seq.hash_token_ids == keyed

    def no_worker_hash(*_):
        raise AssertionError("the worker hashed media the front end keyed")

    runner = SimpleNamespace(_build_mm_content_hashes=no_worker_hash,
                             _splice_mm_pad_ids=MmMixin._splice_mm_pad_ids)
    mask = torch.tensor([False, True, True, False, True])
    key, digests, prompt_order = MmMixin._mm_item_hashes(runner, seq, None, None, None, mask)
    assert key == hashlib.sha256(b"".join(hashes)).digest()
    assert digests == list(hashes) and prompt_order
    assert seq.hash_token_ids == keyed
    # Without the spliced prompt the worker splices the front end's digests.
    seq.hash_token_ids = None
    MmMixin._mm_item_hashes(runner, seq, None, None, None, mask)
    spliced = seq.hash_token_ids
    assert spliced[0] == 1 and spliced[3] == 2
    assert spliced[1] == spliced[2] != spliced[4]


def test_stage_payload_roundtrip():
    """The first stage's message to a later one is msgpack, plan bytes and
    registrations included; sleep tags come back as a list."""
    from gllm._engine_core import Followers

    seq = GenerationSequence(4, [1, 2, 3, 9], [0], 8, repetition_penalty=1.1)
    seq.prompt_len = 3
    payload = wire.StagePayload(
        plan=b"\x01\x02", registers=wire.encode_registers([seq]), frees=[2, 5],
        control_cmd=3, control_data=("kv_cache",), dp_counts=[4, 0], dp_padded_size=8)
    got = wire.decode_stage_payload(wire.encode_raw(payload))
    assert (got.plan, got.frees, got.control_cmd, got.control_data) == (b"\x01\x02", [2, 5], 3, ["kv_cache"])
    assert (got.dp_counts, got.dp_padded_size, got.dp_dummy_size) == ([4, 0], 8, 0)
    (rec,) = Followers().register(got.registers)
    assert (rec.seq_id, rec.prompt_len, rec.output_len, rec.finish_tokens) == (4, 3, 8, [0])
    assert rec.token_ids == [1, 2, 3]  # the prompt, for the penalty mask
    assert rec.structured is None and rec.structured_output is None
    assert wire.StagePayload().is_empty() and wire.encode_registers([]) == b""
    assert not wire.decode_stage_payload(wire.encode_raw(wire.StagePayload(frees=[1]))).is_empty()


def test_stage_logprobs_keep_their_tuples():
    """Logprobs from the last stage decode into the tuples the core encodes."""
    rows = [(-0.5, [3, 4], [-0.5, -1.0]), (-0.1, [], [])]
    prompt = {7: [None, (5, -2.0, [5], [-2.0])]}
    got = wire.decode_stage_logprobs(wire.encode_raw(wire.StageLogprobs(rows, prompt)))
    assert got.rows == rows and got.prompt == prompt
    assert isinstance(got.rows[0], tuple) and isinstance(got.prompt[7][1], tuple)
    assert wire.decode_stage_logprobs(wire.encode_raw(wire.StageLogprobs())).rows is None


def test_raw_media_references_are_refused():
    """Media reach the worker preprocessed: a frame naming raw references
    is an error, not a request the worker decodes itself."""
    req = wire.Request(3, [1, 9, 2], [9], 8, 8, 4096, False, 0.0, 1.0, 0, 1.0,
                       media=[wire.MediaItem("image", "a.png")])
    with pytest.raises(ValueError, match="preprocessed"):
        wire.decode_input(msgspec.msgpack.encode(wire.Input([req])))

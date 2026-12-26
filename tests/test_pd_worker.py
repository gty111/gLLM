"""Offline handoffs between whole ``PDWorker``s, with fake forwards and NIXL
over shared memory: P in pytest, D in a process of its own."""

import contextlib
from types import SimpleNamespace

import pytest
import torch

import frontend_wire
import test_core_worker as sim
from engine_core_sim import EOS, PAGE_SIZE, oracle
from frontend_wire import decode_output
from gllm._worker import HandoffUnknown, Request
from gllm.distributed.comm import Links
from gllm.disagg.pd_manager import PDManager
from gllm.runtime.cache_segments import Segment
from gllm.runtime.config import EngineConfig
from gllm.runtime.memory_manager import MemoryManager
from gllm.transfer.pd_connector import compatibility_id
from gllm.workers import core_worker
from gllm.workers.pd_worker import PDWorker, build_pd_worker
from pd_process import FakeAgent, decode_peer, fake_nixl
from staged_steps import arena_for


def _patch(patch):
    fake_nixl(patch)
    patch.setattr(core_worker, "InputData", sim._InputData)
    patch.setattr(core_worker, "PlanStaging", sim._CpuStaging)
    patch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())


@pytest.fixture(autouse=True)
def _fakes(monkeypatch):
    _patch(monkeypatch)


class _TensorKV:
    """Back the replay runner's dictionary operations with actual arena rows."""

    def __init__(self, segment):
        self.banks = segment.k_cache + segment.v_cache
        for bank in self.banks:
            bank.fill_(-1)

    def __setitem__(self, index, token):
        for i, bank in enumerate(self.banks):
            bank[index].fill_(token + i)

    def __getitem__(self, index):
        token = int(self.banks[0][index][0, 0])
        assert token >= 0
        for i, bank in enumerate(self.banks):
            assert torch.all(bank[index] == token + i)
        return token


def _segment(pages, page_size=PAGE_SIZE):
    layout = MemoryManager(
        0.9, num_layers=2, dtype=torch.float32, page_size=page_size,
        kv_head_num=2, kv_head_dim=8, vocab_size=1000,
    )._kv_cache_layout()
    _, caches = arena_for([layout], pages * layout.entry_bytes)
    return Segment(2, page_size, 2, 8, False, caches[layout.name])


def _worker(pages, *, model_path="checkpoint", dummy=0, load_format="auto", staging_bytes=0):
    runner = sim._Runner(pages)
    runner.enable_prefix_caching = False
    runner.model_path = model_path
    runner.model_loader = SimpleNamespace(load_format=load_format)
    runner.dummy = dummy
    mm = runner.memory_manager
    mm.dummy_page = dummy
    mm.dtype, mm.use_mla = torch.float32, False
    mm.segment = _segment(pages)
    runner.kv = _TensorKV(mm.segment)
    w = PDWorker.__new__(PDWorker)
    w.staging_bytes = staging_bytes
    w.model_runner, w.schedule_method = runner, "chunked_prefill"
    w.links, w.sent = Links(), []
    w.emit = lambda data: w.sent.append(decode_output(data))
    w._init_role_state()
    runner.future_map = sim._LastTokens()
    w._build_loop()
    return w


def _greedy(prompt, budget, stops=(EOS,), seq_id=7, **options):
    return Request(seq_id, prompt, list(stops), budget, temperature=0, **options)


def _outputs(worker):
    tokens, finished = [], []
    for out in worker.sent:
        assert not out.errors
        for row in out.tokens:
            tokens.extend(row if isinstance(row, list) else [row])
        finished.extend(out.finished)
    return tokens, finished


def _drained(worker):
    core = worker.core
    core.check()
    assert core.idle() and not core.num_live_requests() and not core.num_records()
    assert not worker._launched
    assert core.num_free_pages() == worker._num_kv_pages - 1


def _decode_child(endpoint, prompt, mode):
    # A process of its own, without the parent's pytest fixtures.
    with pytest.MonkeyPatch.context() as patch:
        _patch(patch)
        worker = _worker(3 if mode in ("short", "stall") else 5, dummy=2,
                         staging_bytes=16384 if mode in ("staged", "scatter_error", "cancelled") else 0,
                         model_path="other" if mode == "model" else "checkpoint")
        if mode == "context":
            worker.model_runner.model_max_length = len(prompt) + 1
        if mode in ("scatter_error", "cancelled"):
            def fail(*args):
                raise RuntimeError("injected local copy failure")
            patch.setattr(worker.connector, "finish", fail)
        if mode in ("unknown", "scatter_error"):
            with pytest.raises(HandoffUnknown):
                worker.decode(endpoint)
            assert not worker.sent and not worker.core.num_records()
            assert not worker.core.idle() and worker.core.num_free_pages() == 1
            worker.core.check()
            return
        if mode == "emit_failure":
            def fail(_):
                raise OSError("output sink failed")

            worker.emit = fail
            with pytest.raises(OSError, match="output sink failed"):
                worker.decode(endpoint)
            assert not worker.model_runner.forwards
            return
        accepted = worker.decode(endpoint)
        _drained(worker)
        if mode == "stall":
            # The first write fits. The next page does not, even after preemption.
            assert accepted is True and worker.core.num_preempted() == 1
            assert [out.tokens for out in worker.sent[:2]] == [[t] for t in oracle(prompt, 2)]
            last = worker.sent[-1]
            assert len(worker.sent) == 3 and last.finished == [7]
            assert "Insufficient cache" in last.errors[7]
        elif mode in ("commit", "staged"):
            assert accepted is True
            assert _outputs(worker) == (oracle(prompt, 3), [7])
            assert worker.model_runner.freed == [7]
            record = worker.model_runner.input_data.seqs[0]
            assert record.token_ids == prompt and record.top_k == 1 and record.output_len == 3
            assert worker.model_runner._pages(record)[0] == 0
        else:
            assert accepted is (None if mode == "terminal" else False)
            assert not worker.sent and not worker.model_runner.forwards
            if mode == "model":
                assert "incompatible model" in endpoint.rejection_reason
            if mode == "context":
                assert "context window" in endpoint.rejection_reason


def _attempt(worker, req, prompt, mode):
    with decode_peer(_decode_child, prompt, mode) as source:
        return worker.prefill(source, req)


@pytest.mark.core
def test_rejected_admission_preserves_source():
    worker = _worker(4)
    prompt = list(range(11, 43))
    assert not _attempt(worker, _greedy(prompt, 3), prompt, "short")
    ticket = worker.core.pd_ready()
    assert ticket is not None

    for seq_id in (7, 8):
        with pytest.raises(RuntimeError, match="dedicated core"):
            worker.core.add_request(_greedy([33], 1, seq_id=seq_id))
        assert worker.core.num_records() == 1 and worker.core.pd_ready() == ticket

    worker.core.add_aborts([7])
    worker._step()
    _drained(worker)

    worker.sent.clear()
    worker.core.add_request(_greedy([33], 1, seq_id=8))
    while not worker.core.idle():
        worker._step()
    assert _outputs(worker) == (oracle([33], 1), [8])
    _drained(worker)


@pytest.mark.core
def test_retry_and_decode(monkeypatch):
    worker = _worker(4)
    prompt = list(range(11, 43))
    req = _greedy(prompt, 3)
    assert not _attempt(worker, req, prompt, "short")
    ticket = worker.core.pd_ready()
    assert ticket is not None and worker.core.num_free_pages() == 1

    with monkeypatch.context() as patch:
        patch.setattr(worker.connector, "write", lambda *_: pytest.fail("unexpected reservation"))
        for mode in ("model", "context"):
            assert not _attempt(worker, None, prompt, mode)
    assert worker.core.pd_ready() == ticket and worker.core.num_records() == 1
    assert _attempt(worker, None, prompt, "commit")
    assert not worker.sent and len(worker.model_runner.forwards) == 1
    assert worker.model_runner.freed == [7] and req.slot is None
    _drained(worker)


def test_staged_decode():
    worker = _worker(4)
    prompt = list(range(11, 43))
    assert _attempt(worker, _greedy(prompt, 3), prompt, "staged")
    _drained(worker)


def test_local_copy_failure_is_not_retryable():
    worker = _worker(4)
    prompt = list(range(11, 44))
    with pytest.raises(HandoffUnknown):
        _attempt(worker, _greedy(prompt, 3), prompt, "scatter_error")
    assert worker.core.pd_ready() is None and worker.core.num_free_pages() == 0
    assert not worker.sent and not worker.model_runner.freed


def test_failure_before_the_write_can_retry(monkeypatch):
    """P failing to reach D's memory launched no write: neither side loses
    the request or its pages."""
    worker = _worker(4)
    prompt = list(range(11, 43))

    def fail(self, metadata):
        raise RuntimeError("injected connect failure")

    with monkeypatch.context() as patch:
        patch.setattr(FakeAgent, "add_remote_agent", fail)
        with decode_peer(_decode_child, prompt, "cancelled") as source:
            assert worker.prefill(source, _greedy(prompt, 3)) is False
        assert "injected connect failure" in str(source.copy_error)
    assert worker.core.pd_ready() is not None and worker.connector.pending is None
    assert _attempt(worker, None, prompt, "commit")
    _drained(worker)


@pytest.mark.parametrize("budget", [1, 3])
def test_terminal_on_source(budget):
    worker = _worker(4)
    prompt = [11, 12, 13]
    first = oracle(prompt, 1)
    req = _greedy(prompt, budget, first if budget > 1 else [])
    assert _attempt(worker, req, prompt, "terminal") is None
    assert _outputs(worker) == (first, [7])
    _drained(worker)


def _message(**fields):
    """A request as the front end's message decodes."""
    data = frontend_wire._encoder.encode(frontend_wire.Input([
        frontend_wire.Request(7, [1, 2], [], 3, 3, 4096, False, 0.0, 1.0, 1, 1.0, **fields)]))
    return Request.decode(data)[0]


@pytest.mark.parametrize("req", [
    lambda: Request(7, [1], [], 3, temperature=0.5),
    lambda: _greedy([1], 3, logprobs=0),
    lambda: _greedy([1], 3, prompt_logprobs=0),
    lambda: _greedy([1], 3, repetition_penalty=1.1),
    lambda: _message(structured=frontend_wire.Structured("{}")),
    lambda: _message(media=[frontend_wire.MediaItem("image")]),
    lambda: _message(disagg_items=[frontend_wire.MediaItem("image")]),
], ids=["sampled", "logprobs", "prompt_logprobs", "penalty", "structured", "media", "encoder"])
def test_rejects_unsupported_requests(req):
    worker = _worker(4)
    source, target = PDManager.pair()
    with source.conn, target.conn:
        with pytest.raises(ValueError, match="greedy"):
            worker.prefill(source, req())
    _drained(worker)


def test_compatibility_id(tmp_path):
    """The model, however its directory is spelled, its dtype and KV layout."""
    model, link = tmp_path / "model", tmp_path / "link"
    model.mkdir()
    link.symlink_to(model)
    worker = _worker(4, model_path=str(model))
    assert worker.compatibility == _worker(4, model_path=f"{link}/").compatibility
    assert worker.compatibility != _worker(4, model_path="other").compatibility
    runner = worker.model_runner
    runner.memory_manager.dtype = torch.float16
    assert compatibility_id(runner) != worker.compatibility
    runner.memory_manager.dtype = torch.float32
    assert compatibility_id(runner) == worker.compatibility
    runner.memory_manager.segment = _segment(4, page_size=2 * PAGE_SIZE)
    assert compatibility_id(runner) != worker.compatibility


def test_rejects_dummy_weights_at_start():
    with pytest.raises(ValueError, match="dummy"):
        _worker(4, load_format="dummy")


def test_closed_endpoint_preserves_idle_core():
    worker = _worker(4)
    source, target = PDManager.pair()
    with target.conn:
        source.conn.close()
        with pytest.raises(RuntimeError, match="fresh pipe"):
            worker.prefill(source, _greedy([11], 3))
    _drained(worker)
    assert not worker.model_runner.forwards


def test_stall_after_commit():
    worker = _worker(4)
    prompt = list(range(11, 42))
    assert _attempt(worker, _greedy(prompt, 4, [], ignore_eos=True), prompt, "stall") is True
    _drained(worker)
    assert not worker.sent and worker.core.pd_ready() is None


def test_terminal_notification_failure():
    worker = _worker(4)
    source, target = PDManager.pair()
    target.conn.close()
    with pytest.raises(BrokenPipeError):
        worker.prefill(source, _greedy([11], 1))
    assert _outputs(worker) == (oracle([11], 1), [7])
    _drained(worker)
    assert worker.core.pd_ready() is None


def test_ack_precedes_emit():
    worker = _worker(4)
    prompt = [11, 12]
    assert _attempt(worker, _greedy(prompt, 3, []), prompt, "emit_failure") is True
    _drained(worker)
    assert not worker.sent and worker.core.pd_ready() is None
    with pytest.raises(RuntimeError, match="no retryable"):
        worker.prefill(None)


def test_uncertain_copy_is_not_retryable(monkeypatch):
    worker = _worker(4)
    prompt = list(range(11, 44))

    def timeout(self, handle):
        raise TimeoutError("injected after launch")

    monkeypatch.setattr(FakeAgent, "check_xfer_state", timeout)
    with pytest.raises(HandoffUnknown):
        _attempt(worker, _greedy(prompt, 3), prompt, "unknown")
    assert worker.connector.pending is not None
    assert worker.core.pd_ready() is None and worker.core.num_free_pages() == 0
    assert not worker.sent and not worker.model_runner.freed
    with pytest.raises(RuntimeError, match="no retryable"):
        worker.prefill(None)


@pytest.mark.parametrize("invalid", [{"tp_size": 2}, {"enable_prefix_caching": True},
                                     {"speculative_backend": "mtp"}, {"load_format": "dummy"}])
def test_offline_config_guard(invalid):
    options = dict(enable_prefix_caching=False, speculative_backend="none")
    options.update(invalid)
    with pytest.raises(ValueError, match="offline PD"):
        build_pd_worker(EngineConfig("checkpoint", **options), lambda data: None)

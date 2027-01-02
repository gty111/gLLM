"""Offline handoffs between whole ``PDWorker``s, with fake forwards and NIXL
over shared memory: P in pytest, D in a process of its own."""

import contextlib
import signal
import socket
from types import SimpleNamespace

import pytest
import torch

import frontend_wire
import test_core_worker as sim
from engine_core_sim import EOS, PAGE_SIZE, oracle
from frontend_wire import decode_output
from gllm._worker import Handoff, HandoffUnknown, Request
from gllm._worker import Links
from gllm.runtime.cache_segments import Segment
from gllm.runtime.config import EngineConfig
from gllm.runtime.memory_manager import MemoryManager
from gllm.workers import worker as worker_module
from gllm.workers.pd_worker import PDWorker, _build_pd_worker, build_pd_worker, compatibility_id
from pd_process import FakeAgent, decode_peer, fake_nixl
from staged_steps import arena_for


def _patch(patch):
    fake_nixl(patch)
    patch.setattr(worker_module, "PlanStaging", sim._CpuStaging)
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


def _worker(pages, *, model_path="checkpoint", dummy=0, load_format="auto", max_len=None):
    runner = sim._Runner(pages)
    if max_len is not None:
        runner.model_max_length = max_len
    runner.model_path = model_path
    runner.model_loader = SimpleNamespace(load_format=load_format)
    runner.dummy = dummy
    mm = runner.memory_manager
    mm.dummy_page = dummy
    mm.dtype, mm.use_mla = torch.float32, False
    mm.segment = _segment(pages)
    runner.kv = _TensorKV(mm.segment)
    w = PDWorker.__new__(PDWorker)
    w.model_runner = runner
    w.config = sim.worker_config(enable_prefix_caching=False)
    w.links, w.sent = Links(), []
    w.emit = lambda data: w.sent.append(decode_output(data))
    w._init_role_state()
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


def _decode_child(end, prompt, mode):
    # A process of its own, without the parent's pytest fixtures.
    handoff = Handoff(end)
    with pytest.MonkeyPatch.context() as patch:
        _patch(patch)
        worker = _worker(3 if mode in ("short", "stall") else 5, dummy=2,
                         model_path="other" if mode == "model" else "checkpoint",
                         max_len=len(prompt) + 1 if mode == "context" else None)
        if mode == "unknown":
            with pytest.raises(HandoffUnknown):
                worker.decode(handoff)
            assert not worker.sent and not worker.core.num_records()
            assert not worker.core.idle() and worker.core.num_free_pages() == 1
            worker.core.check()
            return
        if mode == "emit_failure":
            def fail(_):
                raise OSError("output sink failed")

            worker.emit = fail
            with pytest.raises(OSError, match="output sink failed"):
                worker.decode(handoff)
            assert not worker.model_runner.forwards
            return
        accepted = worker.decode(handoff)
        _drained(worker)
        if mode == "stall":
            # The first write fits. The next page does not, even after preemption.
            assert accepted is True and worker.core.num_preempted() == 1
            assert [out.tokens for out in worker.sent[:2]] == [[t] for t in oracle(prompt, 2)]
            last = worker.sent[-1]
            assert len(worker.sent) == 3 and last.finished == [7]
            assert "Insufficient cache" in last.errors[7]
        elif mode == "commit":
            assert accepted is True
            assert _outputs(worker) == (oracle(prompt, 3), [7])
            assert worker.model_runner.freed == [0]
            record = worker.model_runner.input_data.seqs[0]
            assert record.token_ids == prompt and record.top_k == 1 and record.output_len == 3
            assert worker.model_runner._pages(record)[0] == 0
        else:
            assert accepted is (None if mode == "terminal" else False)
            assert not worker.sent and not worker.model_runner.forwards
            if mode == "model":
                assert "incompatible model" in handoff.reason
            if mode == "context":
                assert "context window" in handoff.reason


def _attempt(worker, req, prompt, mode):
    with decode_peer(_decode_child, prompt, mode) as source:
        return worker.prefill(source, req)


@pytest.mark.core
def test_rejected_admission_preserves_source():
    worker = _worker(4)
    prompt = list(range(11, 43))
    assert not _attempt(worker, _greedy(prompt, 3), prompt, "short")
    assert worker.core.pd_ready() == 7

    for seq_id in (7, 8):
        with pytest.raises(RuntimeError, match="dedicated core"):
            worker.core.add_request(_greedy([33], 1, seq_id=seq_id))
        assert worker.core.num_records() == 1 and worker.core.pd_ready() == 7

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
    assert worker.core.pd_ready() == 7 and worker.core.num_free_pages() == 1

    with monkeypatch.context() as patch:
        patch.setattr(FakeAgent, "add_remote_agent", lambda *_: pytest.fail("unexpected reservation"))
        for mode in ("model", "context"):
            assert not _attempt(worker, None, prompt, mode)
    assert worker.core.pd_ready() == 7 and worker.core.num_records() == 1
    assert _attempt(worker, None, prompt, "commit")
    assert not worker.sent and len(worker.model_runner.forwards) == 1
    assert worker.model_runner.freed == [0] and req.slot is None
    _drained(worker)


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
        assert "injected connect failure" in source.reason
    assert worker.core.pd_ready() == 7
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
    source, target = socket.socketpair()
    with target, pytest.raises(ValueError, match="greedy"):
        worker.prefill(Handoff(source), req())
    _drained(worker)


def test_compatibility_id(tmp_path):
    """The model, however its directory is spelled, its dtype and KV layout."""
    model, link = tmp_path / "model", tmp_path / "link"
    model.mkdir()
    link.symlink_to(model)

    def runner(path):
        return _worker(4, model_path=str(path)).model_runner

    runner_, expected = runner(model), compatibility_id(runner(model))
    assert compatibility_id(runner(f"{link}/")) == expected != compatibility_id(runner("other"))
    mm = runner_.memory_manager
    mm.dtype = torch.float16
    assert compatibility_id(runner_) != expected
    mm.dtype = torch.float32
    assert compatibility_id(runner_) == expected
    mm.segment = _segment(4, page_size=2 * PAGE_SIZE)
    assert compatibility_id(runner_) != expected


def test_rejects_dummy_weights_at_start():
    with pytest.raises(ValueError, match="dummy"):
        _worker(4, load_format="dummy")


def test_used_handoff_preserves_idle_core():
    worker = _worker(4)
    source, target = socket.socketpair()
    handoff = Handoff(source)
    target.close()
    with pytest.raises(HandoffUnknown, match="closed"):
        worker.decode(handoff)
    with pytest.raises(ValueError, match="closed"):
        Handoff(source)
    with pytest.raises(RuntimeError, match="fresh socket pair"):
        worker.prefill(handoff, _greedy([11], 3))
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
    source, target = socket.socketpair()
    target.close()
    with pytest.raises(HandoffUnknown, match="closed"):
        worker.prefill(Handoff(source), _greedy([11], 1))
    assert _outputs(worker) == (oracle([11], 1), [7])
    _drained(worker)
    assert worker.core.pd_ready() is None


def _assert_nothing_to_retry(worker):
    source, target = socket.socketpair()
    with target, pytest.raises(RuntimeError, match="no request is ready"):
        worker.prefill(Handoff(source))


def test_ack_precedes_emit():
    worker = _worker(4)
    prompt = [11, 12]
    assert _attempt(worker, _greedy(prompt, 3, []), prompt, "emit_failure") is True
    _drained(worker)
    assert not worker.sent and worker.core.pd_ready() is None
    _assert_nothing_to_retry(worker)


def test_uncertain_copy_is_not_retryable(monkeypatch):
    worker = _worker(4)
    prompt = list(range(11, 44))

    def timeout(self, handle):
        raise TimeoutError("injected after launch")

    monkeypatch.setattr(FakeAgent, "check_xfer_state", timeout)
    with pytest.raises(HandoffUnknown):
        _attempt(worker, _greedy(prompt, 3), prompt, "unknown")
    assert worker.core.pd_ready() is None and worker.core.num_free_pages() == 0
    assert not worker.sent and not worker.model_runner.freed
    _assert_nothing_to_retry(worker)


def test_a_signal_interrupts_a_wait():
    """Ctrl-C must not have to wait for the handoff's timeout."""
    worker = _worker(4)
    source, target = socket.socketpair()

    def interrupt(*_):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGALRM, interrupt)
    signal.setitimer(signal.ITIMER_REAL, 0.1)
    try:
        with target, pytest.raises(HandoffUnknown) as error:
            worker.decode(Handoff(source, timeout=20))
    finally:
        signal.signal(signal.SIGALRM, previous)
    assert isinstance(error.value.__cause__, KeyboardInterrupt)


@pytest.mark.parametrize("invalid", [{"tp_size": 2}, {"enable_prefix_caching": True},
                                     {"speculative_backend": "mtp"}, {"load_format": "dummy"}])
def test_offline_config_guard(invalid):
    options = dict(enable_prefix_caching=False, speculative_backend="none")
    options.update(invalid)
    with pytest.raises(ValueError, match="offline PD"):
        build_pd_worker(EngineConfig("checkpoint", **options), lambda data: None)


def test_fixed_kv_rejects_sleep_mode():
    config = EngineConfig("checkpoint", enable_prefix_caching=False, speculative_backend="none", sleep_mode=True)
    with pytest.raises(ValueError, match="sleep_mode"):
        _build_pd_worker(config, lambda data: None, fixed_kv_cache=True)


@pytest.mark.parametrize("sleep,devices,env,fixed", [
    (None, [], {}, False),
    (True, [], {"UCX_TLS": "tcp,sm,cuda_copy,cuda_ipc"}, False),
    (False, [], {}, True),
    (False, ["mlx5_0"], {}, False),
    (False, FileNotFoundError(), {}, False),
    (False, PermissionError(), {}, False),
    (False, PermissionError(), {"UCX_TLS": "tcp,sm,cuda_copy,cuda_ipc"}, False),
    (False, [], {"UCX_TLS": ""}, False),
    (False, [], {"UCX_TLS": "tcp,sm,cuda_copy"}, False),
    (False, [], {"UCX_TLS": "sm,tcp,cuda_ipc,cuda_copy"}, True),
    (False, ["mlx5_0"], {"UCX_TLS": "tcp,sm,cuda_copy,cuda_ipc"}, False),
    (False, [], {"UCX_TLS": "rc,cuda_copy,cuda_ipc"}, False),
    (False, [], {"UCX_TLS": "^rc"}, False),
    (False, [], {"UCX_NET_DEVICES": "all"}, False),
    (False, [], {"PYTORCH_ALLOC_CONF": "expandable_segments:True"}, False),
    (False, [], {"PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync"}, False),
    (False, [], {"PYTORCH_NO_CUDA_MEMORY_CACHING": "1"}, False),
])
def test_pd_cache_selection(monkeypatch, sleep, devices, env, fixed):
    from gllm.workers import pd_worker

    def listdir(path):
        assert path == "/sys/class/infiniband"
        if isinstance(devices, OSError):
            raise devices
        return devices

    options = {} if sleep is None else {"sleep_mode": sleep}
    config = EngineConfig("checkpoint", enable_prefix_caching=False, speculative_backend="none", **options)
    monkeypatch.setattr(pd_worker, "os", SimpleNamespace(environ=env, listdir=listdir))
    monkeypatch.setattr(pd_worker, "_build_pd_worker", lambda config, emit, *, fixed_kv_cache: fixed_kv_cache)
    assert build_pd_worker(config, lambda data: None) is fixed

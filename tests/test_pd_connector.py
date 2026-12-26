"""KV pages copied between two arenas by NIXL descriptors, over shared memory."""

import pytest
import torch

from gllm._worker import ArenaGrid, EngineCore, HandoffRejected, HandoffUnknown, Request
from gllm.runtime.cache_arena import CacheArena
from gllm.runtime.cache_segments import Segment
from gllm.runtime.core_plan import Plan
from gllm.runtime.memory_manager import MemoryManager
from gllm.transfer import pd_connector
from pd_process import FakeAgent, fake_nixl


def _segment(slots=6, *, padding=0, device="cpu", **overrides):
    config = dict(num_layers=2, dtype=torch.bfloat16, page_size=4,
                  kv_head_num=2, kv_head_dim=8, vocab_size=32)
    config.update(overrides)
    manager = MemoryManager(0.9, **config)
    layout = manager._kv_cache_layout()
    # Slots may be wider than their entry: arenas pad them to whole pages.
    grid = ArenaGrid([[(layout.name, layout.entry_bytes + padding)]], 0, 16)
    arena = CacheArena(torch.zeros(slots * grid.slot_bytes(layout.name), dtype=torch.uint8, device=device), grid)
    return Segment(
        manager.num_layers, manager.page_size, manager.kv_head_num, manager.kv_head_dim,
        manager.use_mla, arena.register_cache(layout), index_head_dim=manager.index_head_dim,
    )


@pytest.fixture
def pd_transport(monkeypatch):
    fake_nixl(monkeypatch)
    return pd_connector.PDConnector


@pytest.mark.parametrize("length", [1, 4, 5, 8])
@pytest.mark.parametrize("staged", [False, True])
def test_write_preserves_tail_and_padding(length, staged, pd_transport):
    src, dst = _segment(), _segment(padding=64)
    count = -(-length // 4)
    source, target = [4, 0][:count], [1, 3][:count]
    for i, bank in enumerate(src.k_cache + src.v_cache):
        bank.copy_(torch.arange(bank.numel()).view_as(bank) + i * 500)
    dst.cache.arena.backing.fill_(37)
    expected = _segment(padding=64)
    expected.cache.arena.backing.fill_(37)
    for original, reference in zip(src.k_cache + src.v_cache, expected.k_cache + expected.v_cache):
        for pos in range(length):
            page, row = divmod(pos, 4)
            reference[target[page], row].copy_(original[source[page], row])
    receiver = pd_transport(dst, staging_bytes=length * 128 if staged else 0)
    pages = target
    target = receiver.reserve(pages, length, 4, 6)
    assert sum(size for _, size, _ in target.pieces) == 2 * 2 * length * 2 * 8 * 2
    pd_transport(src).write(source, length, 4, target, 1)
    if staged:
        assert torch.all(dst.cache.arena.backing == 37)
    receiver.finish(target, pages, length, 4)
    assert torch.equal(dst.cache.arena.backing, expected.cache.arena.backing)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_staged_writeback_reordered_pages(dtype, pd_transport):
    # Two full pages in reverse order and a single valid row on the last page.
    dst = _segment(num_layers=3, padding=64, dtype=dtype)
    receiver = pd_transport(dst, staging_bytes=8193)
    pages = [4, 0, 2]
    target = receiver.reserve(pages, 9, 4, 6)
    assert target.region is receiver.staging_region
    dst.cache.arena.backing.fill_(37)
    receiver.staging.random_(0, 256)
    expected = _segment(num_layers=3, padding=64, dtype=dtype)
    expected.cache.arena.backing.fill_(37)
    offset = 0
    for bank in expected.k_cache + expected.v_cache:
        for i in range(9):
            row = bank[pages[i // 4], i % 4].view(torch.uint8).flatten()
            row.copy_(receiver.staging[offset:offset + row.nbytes])
            offset += row.nbytes
    receiver.finish(target, pages, 9, 4)
    assert torch.equal(dst.cache.arena.backing, expected.cache.arena.backing)


def test_staging_reuse_and_direct_fallback(pd_transport):
    src, dst = _segment(), _segment()
    writer, receiver = pd_transport(src), pd_transport(dst, staging_bytes=512)
    for length in (4, 5, 3):
        pages = [1, 3] if length == 5 else [1]
        src.cache.arena.backing.fill_(length)
        target = receiver.reserve(pages, length, 4, 6)
        assert (target.region is receiver.region) == (length == 5)
        writer.write(pages, length, 4, target, 1)
        receiver.finish(target, pages, length, 4)
        for bank in dst.k_cache + dst.v_cache:
            assert torch.all(bank[1, :length].view(torch.uint8) == length)
    with pytest.raises(ValueError, match="negative"):
        pd_transport(dst, staging_bytes=-1)


@pytest.mark.parametrize("change", ["dtype", "heads", "length", "size", "grid",
                                     "truncated", "duplicate", "out_of_bounds", "address"])
def test_mismatch_never_writes(change, pd_transport):
    options = {"dtype": dict(dtype=torch.float16), "heads": dict(kv_head_num=1, kv_head_dim=16)}
    dst = _segment(**options.get(change, {}))
    dst.cache.arena.backing.fill_(73)
    with pytest.raises((ValueError, HandoffRejected)):
        target = pd_transport(dst).reserve(
            {"duplicate": [2, 2], "out_of_bounds": [1, 6]}.get(change, [1, 3]),
            6 if change == "length" else 5, 8 if change == "size" else 4,
            7 if change == "grid" else 6,
        )
        if change == "truncated":
            target.pieces.pop()
        if change == "address":
            _, length, dev = target.pieces[0]
            target.pieces[0] = (target.region.base_addr - 1, length, dev)
        pd_transport(_segment()).write([4, 0], 5, 4, target, 1)
    assert torch.all(dst.cache.arena.backing == 73)


@pytest.mark.parametrize("error", [RuntimeError, AssertionError, OSError])
def test_failure_before_the_write_is_a_refusal(pd_transport, monkeypatch, error):
    def fail(self, metadata):
        raise error("no route to the peer")

    writer = pd_transport(_segment())
    target = pd_transport(_segment()).reserve([1], 4, 4, 6)
    monkeypatch.setattr(FakeAgent, "add_remote_agent", fail)
    with pytest.raises(HandoffRejected, match="no route"):
        writer.write([2], 4, 4, target, 1)
    assert writer.pending is None


@pytest.mark.parametrize("fault", ["launch", "timeout", "error"])
def test_nixl_failure_never_releases_uncertain_write(pd_transport, monkeypatch, fault):
    writer = pd_transport(_segment())
    target = pd_transport(_segment()).reserve([1], 4, 4, 6)
    released = []
    monkeypatch.setattr(FakeAgent, "release_xfer_handle", lambda self, h: released.append(h))
    if fault == "launch":
        monkeypatch.setattr(FakeAgent, "transfer", lambda self, h: "ERR")
    else:
        state = "PROC" if fault == "timeout" else "ERR"
        monkeypatch.setattr(FakeAgent, "check_xfer_state", lambda self, h: state)
    with pytest.raises(HandoffUnknown):
        writer.write([2], 4, 4, target, 0)
    assert not released
    if fault != "launch":
        assert writer.pending is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires one CUDA device")
@pytest.mark.parametrize("staging_bytes", [0, 1024])
def test_cuda_descriptors_across_streams(pd_transport, staging_bytes):
    src, dst = _segment(device="cuda"), _segment(device="cuda", padding=64)
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(producer):
        for i, bank in enumerate(src.k_cache + src.v_cache):
            bank.fill_(i + 5)
        for bank in dst.k_cache + dst.v_cache:
            bank.fill_(-1)
    receiver = pd_transport(dst, staging_bytes=staging_bytes)
    target = receiver.reserve([1, 3], 5, 4, 6)
    pd_transport(src).write([4, 0], 5, 4, target, 1)
    with torch.cuda.stream(producer):
        receiver.finish(target, [1, 3], 5, 4)
    with torch.cuda.stream(consumer):
        for i, bank in enumerate(dst.k_cache + dst.v_cache):
            assert torch.all(bank[1] == i + 5) and torch.all(bank[3, 0] == i + 5)
            assert torch.all(bank[3, 1:] == -1) and torch.all(bank[0] == -1)


def test_core_owns_the_copy_and_first_write(pd_transport):
    """Two real core allocators own the page IDs; the arenas only hold bytes."""

    def core(reserved):
        return EngineCore(
            page_size=4, num_pages=6, reserved_pages=reserved, table_rows=2,
            prefix_cache=False, maxp=8, maxd=1, max_num_batched_tokens=8,
            minp=1, iterp=1, init_new_token_ratio=0.1, min_new_token_ratio=0.1,
            schedule_method="chunked_prefill", collect_lag=0,
        )

    class Runner:
        def launch(self, data, *_):
            self.plan = Plan(data)

        def collect(self, step):
            assert step == self.plan.step
            return [[0]]  # A real token ID, distinct from a negative placeholder.

    src, dst = _segment(), _segment(padding=64)
    p, d = core([1, 3, 4, 5]), core([0, 2, 4])
    prompt = list(range(11, 19))
    p.add_pd_prefill(Request(7, prompt, [], 2, temperature=0))
    runner = Runner()
    p.tick(runner)
    ticket = p.pd_ready()
    assert runner.plan.table_writes[2].tolist() == [0, 2]
    assert ticket is not None and not p.take_outputs()
    generator = torch.Generator().manual_seed(42)
    for bank in src.k_cache + src.v_cache:
        bank.normal_(generator=generator)
    before = src.cache.arena.backing.clone()
    dst.cache.arena.backing.fill_(37)
    pages, prompt_data = p.pd_export(ticket, 1)
    writer, receiver = pd_transport(src), pd_transport(dst)

    def restore(target, n, size, capacity):
        # The extra page reserved for the first decode is not part of the transfer.
        assert (target, n, size) == ([1, 3], 8, 4)
        writer.write(pages, n, size, receiver.reserve(target, n, size, capacity), 1)

    def interrupt(*args):
        restore(*args)
        raise OSError("copy interrupted")

    with pytest.raises(OSError, match="copy interrupted"):
        d.pd_import(7, prompt_data, interrupt)
    p.pd_resolve(ticket, 1, False)
    p.check()
    d.check()
    assert p.pd_ready() == ticket and p.num_free_pages() == 0
    assert d.idle() and d.num_free_pages() == 3 and d.request_state(7) is None
    assert not d.take_outputs() and not p.take_outputs()
    assert torch.equal(src.cache.arena.backing, before)

    pages, prompt_data = p.pd_export(ticket, 2)
    assert d.pd_import(7, prompt_data, restore)
    p.pd_resolve(ticket, 2, True)
    assert d.request_state(7) == (prompt + [0], 0, 8, [1, 3, 5])
    assert d.take_outputs() == [([7], [[0]], [], [])]
    assert p.num_free_pages() == 2 and d.num_free_pages() == 0
    assert not p.take_outputs()
    for a, b in zip(src.k_cache + src.v_cache, dst.k_cache + dst.v_cache):
        assert torch.equal(a[[0, 2]], b[[1, 3]])
    assert torch.all(dst.cache.arena.backing.view(6, -1)[[0, 2, 4, 5]] == 37)

    d.tick(runner)
    assert runner.plan.num_decode == 1 and runner.plan.ids.tolist() == [0]
    assert runner.plan.table_writes[2].tolist() == [1, 3, 5]
    assert d.take_outputs() == [([7], [[0]], [7], [])]
    d.drain_all(runner)
    d.check()
    p.check()
    assert p.idle() and d.idle() and d.num_free_pages() == 3

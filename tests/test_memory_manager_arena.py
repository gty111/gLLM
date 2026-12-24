import pytest
import torch

from gllm.layers.ops.triton_decode_attention import decode_attention_fwd
from gllm.runtime.cache_arena import CacheArena
from gllm.runtime.memory_manager import (
    DeepseekV4KVCacheConfig,
    DeepseekV4StateCacheConfig,
    DeepseekV4StateSegment,
    MemoryManager,
    SSMSegment,
    SSMCacheConfig,
    Segment,
)
from gllm.transfer import pd_connector
from staged_steps import return_blocks, return_pages, take_blocks, take_pages


def _arena_for(layout, slots=12, *, padding=0, device="cpu"):
    stride = layout.entry_bytes + padding
    arena = CacheArena(
        torch.empty(slots * stride, dtype=torch.uint8, device=device),
        physical_page_bytes=stride,
    )
    return arena, arena.register_cache(layout)


def _pd_segment(slots=6, *, padding=0, device="cpu", **overrides):
    config = dict(num_layers=2, dtype=torch.bfloat16, page_size=4,
                  kv_head_num=2, kv_head_dim=8, vocab_size=32)
    config.update(overrides)
    manager = MemoryManager(0.9, **config)
    _, cache = _arena_for(manager._kv_cache_layout(), slots=slots, padding=padding, device=device)
    return Segment(
        manager.num_layers, manager.page_size, manager.kv_head_num, manager.kv_head_dim,
        manager.use_mla, cache, index_head_dim=manager.index_head_dim,
    )


@pytest.fixture
def pd_transport(monkeypatch):
    from pd_process import fake_nixl

    fake_nixl(monkeypatch)
    return pd_connector.PDConnector


@pytest.mark.parametrize("length", [1, 4, 5, 8])
def test_pd_handoff_write_preserves_tail_and_padding(length, pd_transport):
    src, dst = _pd_segment(), _pd_segment(padding=64)
    count = -(-length // 4)
    source, target = [4, 0][:count], [1, 3][:count]
    for i, bank in enumerate(src.k_cache + src.v_cache):
        bank.copy_(torch.arange(bank.numel()).view_as(bank) + i * 500)
    dst.id_allocator.arena.backing.fill_(37)
    expected = _pd_segment(padding=64)
    expected.id_allocator.arena.backing.fill_(37)
    for original, reference in zip(src.k_cache + src.v_cache, expected.k_cache + expected.v_cache):
        for pos in range(length):
            page, row = divmod(pos, 4)
            reference[target[page], row].copy_(original[source[page], row])
    target = pd_transport(dst).reserve(target, length, 4, 6)
    assert sum(size for _, size, _ in target.pieces) == 2 * 2 * length * 2 * 8 * 2
    pd_transport(src).write(source, length, 4, target, 1)
    assert torch.equal(dst.id_allocator.arena.backing, expected.id_allocator.arena.backing)


@pytest.mark.parametrize("change", ["dtype", "heads", "length", "size", "grid",
                                     "truncated", "duplicate", "out_of_bounds", "address"])
def test_pd_handoff_mismatch_never_writes(change, pd_transport):
    options = {"dtype": dict(dtype=torch.float16), "heads": dict(kv_head_num=1, kv_head_dim=16)}
    dst = _pd_segment(**options.get(change, {}))
    dst.id_allocator.arena.backing.fill_(73)
    from gllm.disagg.pd_manager import HandoffRejected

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
        pd_transport(_pd_segment()).write([4, 0], 5, 4, target, 1)
    assert torch.all(dst.id_allocator.arena.backing == 73)


@pytest.mark.parametrize("fault", ["launch", "timeout", "error"])
def test_pd_handoff_nixl_failure_never_releases_uncertain_write(pd_transport, monkeypatch, fault):
    from gllm.disagg.pd_manager import HandoffUnknown
    from pd_process import FakeAgent

    writer = pd_transport(_pd_segment())
    target = pd_transport(_pd_segment()).reserve([1], 4, 4, 6)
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
def test_pd_handoff_cuda_descriptors_across_streams(pd_transport):
    src, dst = _pd_segment(device="cuda"), _pd_segment(device="cuda", padding=64)
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(producer):
        for i, bank in enumerate(src.k_cache + src.v_cache):
            bank.fill_(i + 5)
        for bank in dst.k_cache + dst.v_cache:
            bank.fill_(-1)
    target = pd_transport(dst).reserve([1, 3], 5, 4, 6)
    pd_transport(src).write([4, 0], 5, 4, target, 1)
    with torch.cuda.stream(consumer):
        for i, bank in enumerate(dst.k_cache + dst.v_cache):
            assert torch.all(bank[1] == i + 5) and torch.all(bank[3, 0] == i + 5)
            assert torch.all(bank[3, 1:] == -1) and torch.all(bank[0] == -1)


def test_pd_handoff_core_owns_the_copy_and_first_write(pd_transport):
    """Two real core allocators own the page IDs; the arenas only hold bytes."""
    from gllm._engine_core import EngineCore
    from gllm.runtime.core_plan import Plan

    def core(reserved):
        return EngineCore(
            page_size=4, num_pages=6, reserved_pages=reserved, table_rows=2,
            prefix_cache=False, maxp=8, maxd=1, max_num_batched_tokens=8,
            minp=1, iterp=1, init_new_token_ratio=0.1, min_new_token_ratio=0.1,
            schedule_method="chunked_prefill", collect_lag=0,
        )

    class Runner:
        def launch(self, data):
            self.plan = Plan(data)

        def collect(self, step):
            assert step == self.plan.step
            return [0]  # A real token ID, distinct from a negative placeholder.

    src, dst = _pd_segment(), _pd_segment(padding=64)
    p, d = core([1, 3, 4, 5]), core([0, 2, 4])
    prompt = list(range(11, 19))
    p.add_pd_prefill(7, prompt, [], 2)
    runner = Runner()
    p.tick(runner)
    ticket = p.pd_ready()
    assert runner.plan.table_writes[2].tolist() == [0, 2]
    assert ticket is not None and not p.take_outputs()
    generator = torch.Generator().manual_seed(42)
    for bank in src.k_cache + src.v_cache:
        bank.normal_(generator=generator)
    before = src.id_allocator.arena.backing.clone()
    dst.id_allocator.arena.backing.fill_(37)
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
    assert torch.equal(src.id_allocator.arena.backing, before)

    pages, prompt_data = p.pd_export(ticket, 2)
    assert d.pd_import(7, prompt_data, restore)
    p.pd_resolve(ticket, 2, True)
    assert d.request_state(7) == (prompt + [0], 0, 8, [1, 3, 5])
    assert d.take_outputs() == [([7], [[0]], [], [])]
    assert p.num_free_pages() == 2 and d.num_free_pages() == 0
    assert not p.take_outputs()
    # No second allocation against the Python side of either arena.
    assert src.get_num_free_pages() == dst.get_num_free_pages() == 6
    for a, b in zip(src.k_cache + src.v_cache, dst.k_cache + dst.v_cache):
        assert torch.equal(a[[0, 2]], b[[1, 3]])
    assert torch.all(dst.id_allocator.arena.backing.view(6, -1)[[0, 2, 4, 5]] == 37)

    d.tick(runner)
    assert runner.plan.num_decode == 1 and runner.plan.ids.tolist() == [0]
    assert runner.plan.table_writes[2].tolist() == [1, 3, 5]
    assert d.take_outputs() == [([7], [[0]], [7], [])]
    d.drain_all(runner)
    d.check()
    p.check()
    assert p.idle() and d.idle() and d.num_free_pages() == 3


def test_ssm_reset_blocks_zeroes_only_the_given_blocks():
    cfg = SSMCacheConfig(
        num_layers=2, conv_dim=12, conv_kernel=4, num_v_heads=2,
        head_v_dim=4, head_k_dim=4, dtype=torch.float32,
        conv_state_dtype=torch.bfloat16,
    )
    manager = MemoryManager(
        0.9, num_layers=2, dtype=torch.bfloat16, page_size=4, kv_head_num=2,
        kv_head_dim=8, vocab_size=32, ssm_cache_config=cfg,
    )
    kv_layout = manager._kv_cache_layout()
    arena = CacheArena(
        torch.empty(24 * kv_layout.entry_bytes, dtype=torch.uint8),
        physical_page_bytes=kv_layout.entry_bytes,
    )
    arena.register_cache(kv_layout)
    working = arena.register_cache(manager._ssm_cache_layout("ssm_state"))
    snapshot = arena.register_cache(manager._ssm_cache_layout("ssm_snapshot"))
    segment = SSMSegment(cfg, state_cache=working, snapshot_cache=snapshot)
    blocks = take_blocks(segment, 4)
    segment.conv_state.fill_(1)
    segment.temporal_state.fill_(2)
    segment.reset_blocks([blocks[0], blocks[2]])
    for i, block in enumerate(blocks):
        zeroed = i in (0, 2)
        assert bool((segment.conv_state[:, block] == 0).all()) == zeroed
        assert bool((segment.temporal_state[:, block] == 0).all()) == zeroed


def test_dsv4_state_segment_is_request_owned_and_resets_reused_slots():
    cfg = DeepseekV4StateCacheConfig(
        compress_ratios=[4, 128], head_dim=16, index_head_dim=8
    )
    manager = MemoryManager(
        0.9,
        num_layers=2,
        dtype=torch.bfloat16,
        page_size=4,
        kv_head_num=2,
        kv_head_dim=8,
        vocab_size=32,
        dsv4_state_cache_config=cfg,
    )
    layout = manager._dsv4_state_cache_layout()
    arena, cache = _arena_for(layout, slots=5)
    segment = DeepseekV4StateSegment(cfg, state_cache=cache)

    first, = take_blocks(segment, 1)
    second, = take_blocks(segment, 1)
    assert first is not None and second is not None and first != second
    def state(block, indexer=False):
        return segment.gather_states(
            torch.tensor([block], dtype=torch.int32), 0, indexer=indexer)

    slots = torch.tensor([first, second], dtype=torch.int32)
    main = segment.gather_states(slots, 0)
    main.kv[0].fill_(3)
    main.score[0].fill_(5)
    segment.store_states(slots, 0, main)
    assert torch.all(state(first).kv == 3)
    assert torch.all(state(second).kv == 0)
    assert torch.all(torch.isneginf(state(second).score))

    gathered = segment.gather_states(slots, 0, indexer=True)
    gathered.kv[0].fill_(7)
    gathered.score[0].fill_(11)
    segment.store_states(slots, 0, gathered, indexer=True)
    assert torch.all(state(first, True).kv == 7)
    assert torch.all(state(first, True).score == 11)
    assert torch.all(state(second, True).kv == 0)

    return_blocks(segment, [first])
    reused, = take_blocks(segment, 1)
    assert reused == first
    reset = state(reused)
    assert torch.all(reset.kv == 0)
    assert torch.all(torch.isneginf(reset.score))


def test_dsv4_paged_banks_share_page_lifetime():
    cfg = DeepseekV4KVCacheConfig(
        compress_ratios=[0, 4, 128, 4], head_dim=16, index_head_dim=8
    )
    manager = MemoryManager(
        0.9,
        num_layers=4,
        dtype=torch.bfloat16,
        page_size=64,
        kv_head_num=1,
        kv_head_dim=16,
        vocab_size=32,
        use_mla=True,
        dsv4_kv_cache_config=cfg,
    )
    layout = manager._kv_cache_layout()
    arena, cache = _arena_for(layout, slots=3)
    segment = Segment(
        4,
        64,
        1,
        16,
        True,
        cache,
        dsv4_kv_cache_config=cfg,
    )

    # The sliding window lives in the per-request ring, so the paged banks
    # hold compressed state only.
    assert tuple(tensor.name for tensor in layout.tensors) == (
        "dsv4_c4",
        "dsv4_c4_index",
        "dsv4_c128",
    )
    assert segment.dsv4_compressed_cache[1].shape == (3, 16, 16)
    assert segment.dsv4_index_cache[3].shape == (3, 16, 8)
    assert segment.dsv4_compressed_cache[2].shape == (3, 1, 16)
    assert segment.dsv4_compressed_cache[0] is None

    page, page2 = take_pages(segment, 2)
    segment.dsv4_compressed_cache[1][page].fill_(2)
    segment.dsv4_index_cache[1][page].fill_(3)
    assert all(
        tensor.untyped_storage().data_ptr()
        == arena.backing.untyped_storage().data_ptr()
        for tensor in (
            segment.dsv4_compressed_cache[1],
            segment.dsv4_index_cache[1],
        )
    )
    return_pages(segment, [page, page2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_triton_mla_decode_honors_arena_block_stride():
    torch.manual_seed(0)
    batch, heads, dim, page_size, num_blocks, num_splits = 3, 8, 32, 16, 12, 4
    q = torch.randn(batch, heads, dim, device="cuda", dtype=torch.bfloat16)
    key_backing = torch.randn(
        num_blocks, 2, page_size, 1, dim, device="cuda", dtype=torch.bfloat16
    )
    value_backing = torch.randn_like(key_backing)
    key_strided = key_backing[:, 0]
    value_strided = value_backing[:, 0]
    block_table = torch.tensor(
        [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]],
        device="cuda",
        dtype=torch.int32,
    )
    seq_lens = torch.tensor([61, 55, 48], device="cuda", dtype=torch.int32)

    def run(key, value):
        output = torch.empty_like(q)
        lse = torch.empty(batch, heads, device="cuda", dtype=torch.bfloat16)
        logits = torch.empty(
            batch,
            heads,
            num_splits,
            dim + 1,
            device="cuda",
            dtype=torch.float32,
        )
        decode_attention_fwd(
            q,
            key,
            value,
            output,
            lse,
            block_table,
            seq_lens,
            logits,
            num_splits,
            dim**-0.5,
            page_size,
        )
        return output, lse

    contiguous = run(key_strided.contiguous(), value_strided.contiguous())
    strided = run(key_strided, value_strided)
    torch.cuda.synchronize()
    assert torch.equal(contiguous[0], strided[0])
    assert torch.equal(contiguous[1], strided[1])


def test_recurrent_request_bound_covers_what_the_arena_can_run():
    cfg = SSMCacheConfig(
        num_layers=2, conv_dim=12, conv_kernel=4, num_v_heads=2, head_v_dim=4,
        head_k_dim=4, dtype=torch.float32, conv_state_dtype=torch.bfloat16,
    )
    kwargs = dict(num_layers=2, dtype=torch.bfloat16, page_size=4, kv_head_num=2,
                  kv_head_dim=8, vocab_size=32, speculative_num_draft_tokens=3)
    assert MemoryManager(0.9, **kwargs).max_recurrent_requests(1 << 30) is None
    manager = MemoryManager(0.9, ssm_cache_config=cfg, **kwargs)
    state = manager._ssm_cache_layout("ssm_state")
    budget = 40 * state.entry_bytes
    assert manager.max_recurrent_requests(budget) == 10
    # An arena of that size never holds more working states than the bound.
    arena = CacheArena(torch.empty(budget, dtype=torch.uint8),
                       physical_page_bytes=state.entry_bytes)
    assert arena.register_cache(state).num_slots // 4 <= 10


def test_fp8_kv_banks_halve_the_entry_and_keep_layer_rows_aligned():
    kwargs = dict(num_layers=3, dtype=torch.bfloat16, page_size=4, kv_head_num=2,
                  kv_head_dim=8, vocab_size=32, index_head_dim=128,
                  kv_layer_rows_aligned=True)
    bf16 = MemoryManager(0.9, **kwargs)._kv_cache_layout()
    manager = MemoryManager(0.9, kv_dtype=torch.float8_e4m3fn, **kwargs)
    fp8 = manager._kv_cache_layout()
    bank = 3 * 4 * 2 * 8  # layers x page x heads x dim elements
    sizes = {t.name: (t.dtype, t.nbytes) for t in fp8.tensors}
    assert sizes["key"] == sizes["value"] == (torch.float8_e4m3fn, bank)
    assert {t.name: t.nbytes for t in bf16.tensors}["key"] == 2 * bank
    assert fp8.entry_bytes < bf16.entry_bytes
    # Every layer's K (or V) page is a row of a page-major view.
    row = 4 * 2 * 8
    assert fp8.entry_bytes % row == 0
    arena, cache = _arena_for(fp8)
    segment = Segment(3, 4, 2, 8, False, cache, index_head_dim=128)
    assert segment.k_cache[1].dtype == segment.v_cache[2].dtype == torch.float8_e4m3fn
    assert segment.k_cache[0].stride(0) % row == 0


def _segment_reads(manager, layout):
    """Build ``manager``'s Segment over ``layout`` and return the banks it reads."""
    arena, cache = _arena_for(layout, slots=4)
    read = set()
    tensor = cache.tensor

    def recording(name):
        read.add(name)
        return tensor(name)

    cache.tensor = recording
    Segment(
        manager.num_layers, manager.page_size, manager.kv_head_num, manager.kv_head_dim,
        manager.use_mla, cache, index_head_dim=manager.index_head_dim,
        qk_rope_head_dim=manager.qk_rope_head_dim, mla_cache_fp8=manager.mla_cache_fp8,
        index_key_fp8=manager.index_key_fp8,
    )
    return read


@pytest.mark.parametrize(
    "kwargs,banks",
    [
        # Plain attention: K and V only.
        (dict(num_layers=4, page_size=16, kv_head_num=8, kv_head_dim=128),
         {"key", "value"}),
        # Qwen4 QSA (35B-A3B, 10 + 1 MTP layers): one BF16 index bank and no
        # FP8 copy, which only DSA's scoring reads.
        (dict(num_layers=11, page_size=16, kv_head_num=2, kv_head_dim=256,
              index_head_dim=320, kv_layer_rows_aligned=True),
         {"key", "value", "index_key", "layer_row_pad"}),
        # DeepSeek V3.2 (DSA): MLA latent, index keys and their FP8 copy.
        (dict(num_layers=4, page_size=64, kv_head_num=1, kv_head_dim=576, use_mla=True,
              index_head_dim=128, index_key_fp8=True, qk_rope_head_dim=64),
         {"mla", "index_key", "index_key_fp8"}),
    ],
)
def test_kv_entry_holds_only_banks_the_model_reads(kwargs, banks):
    manager = MemoryManager(0.9, dtype=torch.bfloat16, vocab_size=32, **kwargs)
    layout = manager._kv_cache_layout()
    declared = {tensor.name for tensor in layout.tensors}
    assert declared == banks
    # Every bank but alignment padding is exposed to the model.
    assert declared - {"layer_row_pad"} <= _segment_reads(manager, layout)


@pytest.mark.parametrize("kv_dtype,kb_per_token", [(torch.bfloat16, 29.0), (torch.float8_e4m3fn, 18.0)])
def test_qwen4_kv_bytes_per_token(kv_dtype, kb_per_token):
    # Qwen4-35B-A3B: 11 QSA layers x (K, V: 2 heads x 256) + a 320-wide index row.
    manager = MemoryManager(
        0.9, num_layers=11, dtype=torch.bfloat16, page_size=16, kv_head_num=2,
        kv_head_dim=256, vocab_size=32, index_head_dim=320, kv_layer_rows_aligned=True,
        kv_dtype=kv_dtype,
    )
    assert manager._kv_cache_layout().entry_bytes / (16 * 1024) == kb_per_token

"""Pinned staging must survive launch-current/collect-previous overlap."""

from types import SimpleNamespace

import pytest
import torch

from gllm.layers.ops.state_snapshot import copy_slot_snapshots
from gllm.speculative.async_state import MtpAsyncBatchState
from gllm.runtime.device_page_table import DevicePageTables
from gllm.runtime.input_kernels import RowField
from gllm.speculative.gpu_prep import MtpGpuPrep
from gllm.speculative.staging import MtpStagingBuffers
from gllm.speculative.mtp import MtpMixin
from gllm.runtime.sequence import GenerationSequence


def _rows(prep, seqs, ctx_lens):
    """The row meta an engine core would stage for ``seqs``: their contexts,
    and page-table rows written through ``prep``'s table."""
    import numpy as np

    from gllm.runtime.input_kernels import ROW_W

    rows, pages = prep.page_tables.sync(seqs)
    meta = np.zeros((len(seqs), ROW_W), dtype=np.int64)
    meta[:, RowField.CTX] = ctx_lens
    meta[:, RowField.TABLE] = rows
    meta[:, RowField.PAGES] = pages
    return meta


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_production_context_boundary_stages_only_fitting_mtp_window():
    runner = MtpMixin()
    runner.speculative_num_draft_tokens = 3
    runner.model_max_length = 240000
    seq = GenerationSequence(1, [10] * 239996, [], output_len=64)
    seq.raw_prompt_len = 239990
    prep = MtpGpuPrep(
        max_bs=1, page_tables=DevicePageTables(4, 15000, torch.device("cuda")),
        bt_width=0, page_size=16, uses_mrope=False, device=torch.device("cuda"),
    )
    assert runner.mtp_context_compatible([seq])
    reserved_length = len(seq) + 1 + runner.speculative_num_draft_tokens
    seq.page_table = list(range((reserved_length + 15) // 16))
    prep.push_meta([seq], 1, epoch=1, row_meta=_rows(prep, [seq], [len(seq)]), x1=[10], dummy_page=0,
    )
    torch.cuda.synchronize()
    assert prep.pt_cols == 15000
    row = prep._d_rows[0, RowField.TABLE].item()
    assert prep.page_tables.table[row, -1].item() == 14999
    seq.append(10)
    # This would reserve 15001 pages and crash the fixed-width copy. The
    # planner must now leave MTP before touching page or GPU metadata buffers.
    assert (len(seq) + 4 + 15) // 16 == 15001
    assert not runner.mtp_context_compatible([seq])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("second_epoch", [2, 3])
def test_overlapping_staging_keeps_first_host_payload(second_epoch):
    prep = MtpGpuPrep(
        max_bs=2,
        page_tables=DevicePageTables(4, 8, torch.device("cuda")),
        bt_width=4,
        page_size=16,
        uses_mrope=False,
        device=torch.device("cuda"),
    )
    seq = SimpleNamespace(
        seq_id=7,
        page_table=[2, 3],
        ssm_block_table=[1, 2, 3, 4],
        ssm_num_accepted=1,
    )
    first_meta = torch.empty_like(prep._d_rows)
    first_pages = torch.empty_like(prep.page_tables.table[0])
    first_states = torch.empty_like(prep._d_bt)
    second_meta = torch.empty_like(prep._d_rows)
    stream = torch.cuda.Stream()
    # Warm copy machinery before delaying the stream; lazy initialization
    # would otherwise synchronize and hide premature host-buffer reuse.
    prep.push_meta([seq], 2, epoch=0, row_meta=_rows(prep, [seq], [10]), x1=[1], dummy_page=0)
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(200_000_000)
        prep.push_meta([seq], 2, epoch=1, row_meta=_rows(prep, [seq], [20]), x1=[123], dummy_page=0)
        first_meta.copy_(prep._d_rows)
        first_pages.copy_(prep.page_tables.table[prep._d_rows[0, RowField.TABLE]])
        first_states.copy_(prep._d_bt)
        seq.page_table = [5, 6]
        seq.ssm_block_table = [5, 6, 7, 8]
        # Consecutive epochs alternate slots; epoch 3 exercises guarded reuse.
        prep.push_meta([seq],
            2,
            epoch=second_epoch,
            row_meta=_rows(prep, [seq], [30]),
            x1=[456],
            dummy_page=0,
        )
        second_meta.copy_(prep._d_rows)
    stream.synchronize()
    assert first_meta[:, RowField.CTX].tolist() == [20, 1]
    assert first_meta[:, RowField.X1].tolist() == [123, 1]
    assert first_pages[:2].tolist() == [2, 3]
    assert first_states[0].tolist() == [1, 2, 3, 4]
    assert second_meta[:, RowField.CTX].tolist() == [30, 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_overlapping_remaps_preserve_request_row_indices():
    state = MtpAsyncBatchState(
        max_batch_size=3,
        k=3,
        hidden_size=2,
        hidden_dtype=torch.float32,
        device=torch.device("cuda"),
    )
    state.seq_ids = (1, 2, 3)
    state.batch_size = 3
    state.remap((3, 1, 2))
    torch.cuda.synchronize()
    state.seq_ids = (1, 2, 3)
    state.batch_size = 3
    state.context_lens.copy_(torch.tensor([20, 30, 40], device="cuda"))
    state.relay_tokens.copy_(torch.tensor([120, 130, 140], device="cuda"))
    state.resume_num_accepted.copy_(torch.tensor([1, 2, 3], device="cuda"))
    state.relay_hidden.copy_(
        torch.tensor([[20, 21], [30, 31], [40, 41]], device="cuda")
    )
    snapshots = [torch.empty((n, 5), device="cuda") for n in (3, 2, 1)]
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(200_000_000)
        for ids, out in zip(((3, 1, 2), (2, 3), (3,)), snapshots):
            state.remap(ids)
            n = len(ids)
            out[:, 0].copy_(state.context_lens[:n])
            out[:, 1].copy_(state.relay_tokens[:n])
            out[:, 2].copy_(state.resume_num_accepted[:n])
            out[:, 3:].copy_(state.relay_hidden[:n])
    stream.synchronize()
    rows = {1: [20, 120, 1, 20, 21], 2: [30, 130, 2, 30, 31], 3: [40, 140, 3, 40, 41]}
    for ids, out in zip(((3, 1, 2), (2, 3), (3,)), snapshots):
        assert out.tolist() == [rows[i] for i in ids]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_completed_prefill_staging_preserves_each_launch():
    staging = MtpStagingBuffers(2, 8, 2, torch.float32, torch.device("cuda"))
    snapshots = [
        torch.empty((2, 1), device="cuda", dtype=torch.int64) for _ in range(3)
    ]
    stream = torch.cuda.Stream()
    staging.stage_completed_prefills([0], [10])
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(200_000_000)
        for (idx, ctx), out in zip(((1, 40), (0, 100), (1, 200)), snapshots):
            indices, contexts = staging.stage_completed_prefills([idx], [ctx])
            out[0].copy_(indices)
            out[1].copy_(contexts)
    stream.synchronize()
    assert [out.tolist() for out in snapshots] == [
        [[1], [40]],
        [[0], [100]],
        [[1], [200]],
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_overlapping_token_boundary_patches_preserve_sources():
    staging = MtpStagingBuffers(2, 8, 2, torch.float32, torch.device("cuda"))
    shifted = torch.zeros(3, device="cuda", dtype=torch.int64)
    gpu_src = torch.tensor([101, 202], device="cuda")
    snapshots = [torch.empty_like(shifted) for _ in range(3)]
    stream = torch.cuda.Stream()
    staging.patch_shifted_tokens(shifted, [(0, 1)], gpu_src, [(1, 0)])
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(200_000_000)
        for (host, gpu), out in zip(
            (([(0, 13)], [(1, 0)]), ([(1, 23)], [(2, 1)]), ([(2, 33)], [(0, 0)])),
            snapshots,
        ):
            shifted.zero_()
            staging.patch_shifted_tokens(shifted, host, gpu_src, gpu)
            out.copy_(shifted)
    stream.synchronize()
    assert [out.tolist() for out in snapshots] == [
        [13, 101, 0],
        [0, 23, 202],
        [101, 0, 33],
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.int64])
def test_snapshot_replay_uses_current_slots(dtype):
    backing = torch.zeros(12, 3, 8, dtype=dtype, device="cuda")
    state = backing[:, 1]
    state[2].fill_(17)
    state[5].fill_(29)
    sources = torch.tensor([2, 5], dtype=torch.int32, device="cuda")
    targets = torch.tensor([-1, -1], dtype=torch.int32, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        copy_slot_snapshots(state, sources, targets)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        copy_slot_snapshots(state, sources, targets)
    targets.copy_(torch.tensor([7, -1], dtype=torch.int32, device="cuda"))
    graph.replay()
    torch.testing.assert_close(state[7], state[2], rtol=0, atol=0)
    assert state[0].count_nonzero() == 0
    state[2].fill_(41)
    targets.copy_(torch.tensor([8, 9], dtype=torch.int32, device="cuda"))
    graph.replay()
    torch.testing.assert_close(state[8], state[2], rtol=0, atol=0)
    torch.testing.assert_close(state[9], state[5], rtol=0, atol=0)
    assert backing[:, 0].count_nonzero() == 0
    assert backing[:, 2].count_nonzero() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "dtype,width", [(torch.float32, 196608), (torch.bfloat16, 6144), (torch.int64, 8)]
)
@torch.inference_mode()
def test_prefill_snapshot_matches_gather_scatter(dtype, width):
    from types import SimpleNamespace

    from gllm.models.qwen3_5 import Qwen3_5GatedDeltaNet

    backing = torch.randint(0, 100, (9, 2, width), device="cuda").to(dtype)
    conv = backing[:, 0]
    temporal = backing[:, 1]
    sources = torch.tensor([3, 1, 2], device="cuda", dtype=torch.int64)
    targets = torch.tensor([6, 8, 7], device="cuda", dtype=torch.int64)
    expected = backing.clone()
    for view in [expected[:, 0], expected[:, 1]]:
        view.index_copy_(0, targets, view.index_select(0, sources))
    publications = []
    data = SimpleNamespace(
        max_query_len=129,
        memory_manager=SimpleNamespace(ssm_segment=object()),
        get_ssm_snapshot_copy_indices=lambda row_start: (sources, targets),
        mark_ssm_snapshot_writes_enqueued=lambda: publications.append(True),
    )
    Qwen3_5GatedDeltaNet._maybe_snapshot_state(None, data, conv, temporal, row_start=2)
    torch.testing.assert_close(backing, expected, atol=0, rtol=0)
    assert publications == [True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_staged_rows_feed_the_per_row_block_table():
    """DSpark reads ``x1`` / context / block table from the staged rows."""
    prep = MtpGpuPrep(
        max_bs=4,
        page_tables=DevicePageTables(8, 6, torch.device("cuda")),
        bt_width=0,
        page_size=16,
        uses_mrope=False,
        device=torch.device("cuda"),
    )
    block_table = prep.enable_block_table()
    seqs = [
        SimpleNamespace(seq_id=1, page_table=[5, 6, 7], ssm_num_accepted=1,
                        ssm_block_table=None, recurrent_state_slot=None),
        SimpleNamespace(seq_id=2, page_table=[9], ssm_num_accepted=1,
                        ssm_block_table=None, recurrent_state_slot=None),
    ]
    prep.push_meta(seqs, 4, epoch=1, row_meta=_rows(prep, seqs, [40, 3]), x1=[11, 12], dummy_page=99)
    torch.cuda.synchronize()
    assert prep.x1_gpu(4).tolist() == [11, 12, 1, 1]
    assert prep.ctx_gpu(4).tolist() == [40, 3, 1, 1]
    assert block_table[:4].tolist() == [
        [5, 6, 7, 0, 0, 0],
        [9, 0, 0, 0, 0, 0],
        [99, 0, 0, 0, 0, 0],
        [99, 0, 0, 0, 0, 0],
    ]
    # Growth reaches the table on the next step.
    seqs[1].page_table.append(4)
    prep.push_meta(seqs, 2, epoch=2, row_meta=_rows(prep, seqs, [41, 17]), x1=[13, 14], dummy_page=99)
    torch.cuda.synchronize()
    assert block_table[1].tolist() == [9, 4, 0, 0, 0, 0]


def _publish_reference(x1, drafts, na, bonus, hidden, k):
    """Completion rows and relay state an acceptance must publish."""
    rows, tokens, ctx_add = [], [], []
    for i in range(len(x1)):
        n = int(na[i])
        rec = [d if c < n else -1 for c, d in enumerate(drafts[i])] + [-1]
        rec[n] = int(bonus[i])
        rows.append([n + 1, int(x1[i])] + rec)
        tokens.append(int(bonus[i]))
        ctx_add.append(n + 1)
    return rows, tokens, ctx_add, hidden


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("greedy", [True, False])
@pytest.mark.parametrize("k", [0, 1, 3])
def test_publish_matches_reference(greedy, k):
    dev = torch.device("cuda")
    n, hidden_size, qlen = 37, 1100, k + 1
    gen = torch.Generator(device=dev).manual_seed(k)
    state = MtpAsyncBatchState(max_batch_size=64, k=k, hidden_size=hidden_size,
                               hidden_dtype=torch.bfloat16, device=dev)
    state.install(tuple(range(n)), torch.arange(n, device=dev) + 100,
                  torch.zeros(n, dtype=torch.int64, device=dev),
                  torch.zeros((n, hidden_size), dtype=torch.bfloat16, device=dev))
    x1 = torch.randint(0, 50, (n,), device=dev, generator=gen)
    drafts = torch.randint(0, 4, (n, k), device=dev, generator=gen)
    verify_hidden = torch.randn((n * qlen, hidden_size), device=dev, generator=gen).bfloat16()
    if greedy:
        vp = torch.randint(0, 4, (n, qlen), device=dev, generator=gen)
        vp[:5, :k] = drafts[:5]  # some rows accept everything
        match = (vp[:, :k] == drafts).int()
        na = match.cumprod(1).sum(1) if k else torch.zeros(n, dtype=torch.int64, device=dev)
        bonus = vp[torch.arange(n, device=dev), na]
        hidden = verify_hidden[torch.arange(n, device=dev) * qlen + na]
        completion = state.publish(current_x1=x1, drafts=drafts, verify_argmax=vp,
                                   verify_hidden=verify_hidden,
                                   producer_stream=torch.cuda.current_stream())
    else:
        na = torch.randint(0, k + 1, (n,), device=dev, generator=gen).int()
        bonus = torch.randint(0, 50, (n,), device=dev, generator=gen)
        hidden = verify_hidden[:n]
        completion = state.publish(current_x1=x1, drafts=drafts, num_accepted_drafts=na,
                                   next_bonus=bonus, next_hidden=hidden,
                                   producer_stream=torch.cuda.current_stream())
    torch.cuda.synchronize()
    rows, tokens, ctx_add, ref_hidden = _publish_reference(
        x1.tolist(), drafts.tolist(), na.tolist(), bonus.tolist(), hidden, k)
    assert state._device[completion.slot][:n].tolist() == rows
    assert state.relay_tokens[:n].tolist() == tokens
    assert state.context_lens[:n].tolist() == [100 + i + a for i, a in enumerate(ctx_add)]
    assert state.resume_num_accepted[:n].tolist() == ctx_add
    assert torch.equal(state.relay_hidden[:n], ref_hidden)
    if greedy:
        assert state.num_accepted[:n].tolist() == na.tolist()

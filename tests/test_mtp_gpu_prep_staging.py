"""MTP input staging from the engine core's rows, and its device kernels."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gllm.layers.ops.state_snapshot import copy_slot_snapshots
from gllm.speculative.async_state import MtpAsyncBatchState
from gllm.runtime.config import Speculation
from gllm.runtime.device_page_table import DevicePageTables
from gllm.runtime.input_kernels import RowField
from gllm.speculative.gpu_prep import MtpGpuPrep
from gllm.speculative.in_step import InStepSpeculator
from gllm._worker import Request
from staged_steps import commit


def _rows(prep, seqs, ctx_lens, anchors=None):
    """The row meta an engine core would stage for verify rows ``seqs``:
    their contexts, anchor tokens and page-table rows written through
    ``prep``'s table; as ``row_meta`` and ``device_meta`` keywords."""
    import numpy as np

    from gllm.runtime.input_kernels import ROW_W

    table = prep.page_tables.table
    for i, seq in enumerate(seqs):
        table[i, :len(seq.page_table)] = torch.tensor(seq.page_table, dtype=torch.int32)
    meta = np.zeros((len(seqs), ROW_W), dtype=np.int64)
    meta[:, RowField.CTX] = ctx_lens
    meta[:, RowField.TABLE] = np.arange(len(seqs))
    meta[:, RowField.PAGES] = [len(s.page_table) for s in seqs]
    meta[:, RowField.X1] = anchors if anchors is not None else 0
    meta[:, RowField.NUM_ACCEPTED] = 2
    return {"row_meta": meta, "device_meta": torch.from_numpy(meta).cuda()}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_production_context_boundary_stages_only_fitting_mtp_window():
    speculator = InStepSpeculator(
        SimpleNamespace(config=SimpleNamespace(mtp_max_batch=0), model_max_length=240000), Speculation("mtp", 3))
    seq = Request(1, [10] * 239996, [], output_len=64)
    seq.prompt_len = 239990
    prep = MtpGpuPrep(
        max_bs=1, page_tables=DevicePageTables(4, 15000, torch.device("cuda")),
        state_width=0, page_size=16, uses_mrope=False, device=torch.device("cuda"),
    )
    assert speculator._fits_context([len(seq) - 1])
    reserved_length = len(seq) + speculator.verify_width
    seq.page_table = list(range((reserved_length + 15) // 16))
    prep.push_meta([seq], 1, epoch=1, dummy_page=0, **_rows(prep, [seq], [len(seq)], [10]))
    torch.cuda.synchronize()
    assert prep.pt_cols == 15000
    row = prep._d_rows[0, RowField.TABLE].item()
    assert prep.page_tables.table[row, -1].item() == 14999
    commit(seq, 10)
    # This would reserve 15001 pages and crash the fixed-width copy. The
    # planner must now leave MTP before touching page or GPU metadata buffers.
    assert (len(seq) + 4 + 15) // 16 == 15001
    assert not speculator._fits_context([len(seq) - 1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_staging_lays_out_core_rows_padding_and_chained_state():
    prep = MtpGpuPrep(
        max_bs=3,
        page_tables=DevicePageTables(4, 8, torch.device("cuda")),
        state_width=2,
        page_size=16,
        uses_mrope=False,
        device=torch.device("cuda"),
    )
    seq = SimpleNamespace(seq_id=7, page_table=[2, 3])
    state = torch.tensor([[1, 2]], device="cuda")
    prep.push_meta([seq], 3, epoch=0, dummy_page=9, dummy_state=(0, 5), row_state=state,
                   **_rows(prep, [seq], [20], [123]))
    rows = prep._d_rows[:3].tolist()
    # The core's row, as staged: context, page-table row, pages, anchor.
    assert [rows[0][f] for f in (RowField.CTX, RowField.TABLE, RowField.PAGES,
                                 RowField.X1, RowField.NUM_ACCEPTED)] == [20, 0, 2, 123, 2]
    # Padding rows read the dummy page.
    pad = prep.pad_row().tolist()
    assert rows[1] == pad and rows[2] == pad
    assert prep.page_tables.table[pad[RowField.TABLE]].tolist() == [9] * 8
    assert prep._d_state[:3].tolist() == [[1, 2], [0, 5], [0, 5]]
    # Same step and bucket: staged once.
    prep.push_meta([seq], 3, epoch=0, dummy_page=9, dummy_state=(0, 5), row_state=state,
                   **_rows(prep, [seq], [99], [5]))
    assert prep._d_rows[0, RowField.CTX].item() == 20
    # A chained step takes context, anchor and accepted count from the device.
    prep.push_meta(
        [seq], 2, epoch=1, dummy_page=9, dummy_state=(0, 5), row_state=state,
        ctx_lens_gpu=torch.tensor([31], device="cuda"),
        x1_gpu=torch.tensor([456], device="cuda"),
        num_accepted_gpu=torch.tensor([3], device="cuda"),
        **_rows(prep, [seq], [30]),
    )
    row = prep._d_rows[0].tolist()
    assert [row[RowField.CTX], row[RowField.X1], row[RowField.NUM_ACCEPTED]] == [31, 456, 3]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16])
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
    "dtype,width", [(torch.bfloat16, 6144)]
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
    data = SimpleNamespace(
        max_query_len=129,
        memory_manager=SimpleNamespace(ssm_segment=object()),
        get_ssm_snapshot_copy_indices=lambda row_start: (sources, targets),
    )
    Qwen3_5GatedDeltaNet._maybe_snapshot_state(None, data, conv, temporal, row_start=2)
    torch.testing.assert_close(backing, expected, atol=0, rtol=0)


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
@pytest.mark.parametrize("greedy,k", [(True, 0), (False, 1), (True, 3)])
def test_publish_matches_reference(greedy, k):
    dev = torch.device("cuda")
    n, hidden_size, qlen = 37, 1100, k + 1
    gen = torch.Generator(device=dev).manual_seed(k)
    state = MtpAsyncBatchState(max_batch_size=64, k=k, hidden_size=hidden_size,
                               hidden_dtype=torch.bfloat16, device=dev)
    state.install(tuple(range(n)), tuple(range(n)), torch.arange(n, device=dev) + 100,
                  torch.zeros(n, dtype=torch.int64, device=dev),
                  torch.zeros((n, hidden_size), dtype=torch.bfloat16, device=dev),
                  torch.zeros(n, dtype=torch.int64, device=dev))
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_remap_takes_the_rows_the_core_names():
    """Successor row ``i`` takes live row ``rows[i]``; an identical cohort
    moves nothing; rows outside the live cohort, or naming other
    requests, are refused."""
    dev = torch.device("cuda")
    state = MtpAsyncBatchState(max_batch_size=8, k=2, hidden_size=4,
                               hidden_dtype=torch.float32, device=dev)
    hidden = torch.arange(12, dtype=torch.float32, device=dev).view(3, 4)
    state.install((7, 8, 9), (0, 1, 2), torch.tensor([10, 11, 12], device=dev),
                  torch.tensor([70, 80, 90], device=dev), hidden,
                  torch.tensor([1, 0, 3], device=dev))
    def remap(rows, ids, reqs):
        return state.remap(*(np.array(a, np.int64) for a in (rows, ids, reqs)))

    assert remap([0, 1, 2], [7, 8, 9], [0, 1, 2]) is False
    assert remap([2, 0], [9, 7], [2, 0]) is True
    assert state.seq_ids == (9, 7) and state.reqs == (2, 0) and state.batch_size == 2
    assert state.relay_tokens[:2].tolist() == [90, 70]
    assert state.context_lens[:2].tolist() == [12, 10]
    assert state.resume_num_accepted[:2].tolist() == [3, 1]
    torch.testing.assert_close(state.relay_hidden[:2], hidden[[2, 0]])
    # Out of range, repeated, empty, or naming other requests.
    for rows, ids in (([2], [9]), ([0, 0], [9, 9]), ([], []), ([1, 0], [9, 7])):
        with pytest.raises(ValueError):
            remap(rows, ids, ids)

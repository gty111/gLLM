"""Device-derived positions / KV slots / block tables match the host formulas."""
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from staged_steps import recorded_layout, recorded_rows, stage_rows

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

PAGE = 16


def _input_data(max_rows=8, max_len=4096, use_mla=False):
    from gllm.runtime.input_data import InputData

    mm = SimpleNamespace(
        page_size=PAGE, use_mla=use_mla, kv_head_dim=576, use_recurrent_state=False,
        use_ssm_cache=False, dummy_state=(),
        dtype=torch.bfloat16, vocab_size=1000, uses_mrope=True,
        penalty_pool=SimpleNamespace(gather=lambda seqs, ids, rows, penalties: None),
    )
    return InputData(mm, max_len, max_running_seqs=max_rows)


class _Seq:
    """Just the attributes ``InputData`` reads."""

    def __init__(self, seq_id, prompt):
        self.seq_id = seq_id
        # The test's record of the request's pages.
        self.token_ids = list(prompt)
        self.page_table = []
        self.computed_token_num = 0
        self.to_compute_token_num = 0
        self.to_compute_tokens = None
        self.computed_prompt = False
        self.temperature = 0.0
        self.top_p = 1.0
        self.top_k = -1

    @property
    def seq_len(self):
        return self.computed_token_num + self.to_compute_token_num

    def __getitem__(self, key):
        return self.token_ids[key]

    def grow_pages(self, pool):
        need = -(-self.seq_len // PAGE)
        while len(self.page_table) < need:
            self.page_table.append(pool.pop())


def _reference(seqs):
    pos, slots, bt = [], [], []
    for s in seqs:
        for p in range(s.computed_token_num, s.seq_len):
            pos.append(p)
            slots.append(s.page_table[p // PAGE] * PAGE + p % PAGE)
    cols = max(max(len(s.page_table) for s in seqs), 1)
    bt = np.zeros((len(seqs), cols), dtype=np.int32)
    for i, s in enumerate(seqs):
        bt[i, : len(s.page_table)] = s.page_table
    return pos, slots, [s.seq_len for s in seqs], bt


def _check(idata, seqs):
    stage_rows(idata, seqs, recorded_rows(seqs), recorded_layout(idata, seqs))
    idata.copy_to_input_buffer()
    torch.cuda.synchronize()
    pos, slots, seq_lens, bt = _reference(seqs)
    assert idata.positions[:len(pos)].tolist() == pos
    assert idata.get_slot_mapping().tolist() == slots
    assert idata.get_seq_lens().tolist() == seq_lens
    got_bt = idata.get_block_table()[:, : bt.shape[1]].cpu().numpy()
    np.testing.assert_array_equal(got_bt, bt)
    n = len(pos)
    assert idata.mrope_positions[:, :n].tolist() == [pos] * 3


def test_random_batches_over_many_steps():
    rng = random.Random(0)
    idata = _input_data(max_rows=8)
    pool = list(range(1, 2000))
    rng.shuffle(pool)
    live = {}
    next_id = 0
    for step in range(60):
        # Admit, finish, or preempt requests.
        while len(live) < 6 and rng.random() < 0.7:
            live[next_id] = _Seq(next_id, [rng.randrange(1000) for _ in range(rng.randint(1, 300))])
            next_id += 1
        for sid in list(live):
            if rng.random() < 0.05:
                del live[sid]
            elif rng.random() < 0.05:
                seq = live[sid]
                seq.page_table = []          # preemption: a new list, recomputed from 0
                seq.computed_token_num = 0
                seq.computed_prompt = False
        batch = []
        for seq in list(live.values())[:8]:
            remaining = len(seq.token_ids) - seq.computed_token_num
            if remaining > 0:                # prefill chunk
                seq.to_compute_token_num = min(remaining, rng.choice([1, 5, 64, 200]))
            else:                            # decode one token
                seq.computed_prompt = True
                seq.token_ids.append(rng.randrange(1000))
                seq.to_compute_token_num = 1
            seq.grow_pages(pool)
            batch.append(seq)
        if not batch:
            continue
        _check(idata, batch)
        for seq in batch:
            seq.computed_token_num += seq.to_compute_token_num
            seq.to_compute_token_num = 0


def _mla_reference(ctx, qlen, nd, workspace):
    """MLA's decode/prefill views and context chunks of a staged step, as
    the runner once computed them on the host."""
    ctx, qlen = torch.tensor(ctx, dtype=torch.int32), torch.tensor(qlen, dtype=torch.int32)
    seq_lens = ctx + qlen
    qsl = torch.zeros(len(ctx) + 1, dtype=torch.int32)
    qsl[1:] = torch.cumsum(qlen, 0)
    context = ctx[nd:]
    k = int((context > 0).sum())
    size = (workspace // k) // PAGE * PAGE
    num_chunks = -(-int(context.max()) // size)
    starts = torch.arange(num_chunks, dtype=torch.int32).unsqueeze(1).expand(-1, len(context)) * size
    lens = (torch.min(context.unsqueeze(0), starts + size) - starts).clamp(min=0)
    cu = torch.zeros(num_chunks, len(context) + 1, dtype=torch.int32)
    torch.cumsum(lens, dim=1, out=cu[:, 1:], dtype=torch.int32)
    return dict(
        decode_seq_lens=seq_lens[:nd].tolist(), decode_max_query_len=int(qlen[:nd].max()),
        prefill_qsl=(qsl[nd:] - qsl[nd]).tolist(), prefill_max_query_len=int(qlen[nd:].max()),
        max_context_len=int(context.max()), starts=starts.tolist(), cu=cu.tolist(),
        seq_tot=lens.sum(dim=1).tolist(), max_seq_lens=lens.max(dim=1).values.tolist())


def test_mla_metadata_of_a_mixed_step():
    """Decode rows and prefill rows with long cached contexts: MLA's views of
    the step and the chunks its prefill rows read the context back in."""
    idata = _input_data(max_rows=8, max_len=1 << 18, use_mla=True)
    pool = list(range(1, 20_000))
    ctx, qlen, nd = [300, 7, 0, 40_000, 150_000, 33], [1, 1, 50, 200, 17, 64], 2
    seqs = []
    for i, (c, q) in enumerate(zip(ctx, qlen)):
        seq = _Seq(i, [1] * (c + q))
        seq.computed_token_num, seq.to_compute_token_num = c, q
        seq.grow_pages(pool)
        seqs.append(seq)
    stage_rows(idata, seqs, recorded_rows(seqs), recorded_layout(idata, seqs),
                          num_decodes=nd)
    idata.copy_to_input_buffer()
    torch.cuda.synchronize()
    ref = _mla_reference(ctx, qlen, nd, idata.chunked_prefill_workspace_size)
    meta = idata.metadata
    assert (meta.num_decodes, meta.num_prefills) == (nd, len(ctx) - nd)
    assert meta.decode.seq_lens.tolist() == ref["decode_seq_lens"]
    assert meta.decode.max_query_len == ref["decode_max_query_len"]
    prefill = meta.prefill
    assert prefill.query_start_loc.tolist() == ref["prefill_qsl"]
    assert prefill.max_query_len == ref["prefill_max_query_len"]
    assert prefill.context_lens.tolist() == ctx[nd:]
    assert idata.max_context_len == ref["max_context_len"]
    chunks = prefill.chunked_context
    assert chunks.starts.tolist() == ref["starts"]
    assert chunks.cu_seq_lens.tolist() == ref["cu"]
    assert (chunks.seq_tot, chunks.max_seq_lens) == (ref["seq_tot"], ref["max_seq_lens"])


class _CoreRunner:
    """Runs the engine core's plans through the staged input path and checks
    the derived device metadata against the pages each row's device
    page-table row holds."""

    def __init__(self, idata, rows):
        from gllm._worker import EngineCore

        self.idata = idata
        self.core = EngineCore(
            page_size=PAGE, num_pages=48, prefix_cache=True, maxd=6, maxp=64,
            max_num_batched_tokens=64, minp=1, iterp=1, init_new_token_ratio=0.7,
            min_new_token_ratio=0.1, schedule_method="chunked_prefill",
            table_rows=rows,
        )
        self.seqs = {}
        self.by_req = {}
        self.pending = {}
        self.steps = 0

    def launch(self, data, *_):
        from gllm.runtime.core_plan import PlanStaging

        if not hasattr(self, "staging"):
            self.staging = PlanStaging("cuda")
        plan = self.staging.load(data)
        for r in plan["released"]:
            self.by_req.pop(r)
        for r, sid in plan["admitted"]:
            self.by_req[r] = self.seqs[sid]
        step = self.staging.upload(plan, torch.cuda.current_stream())
        if step.writes is not None:
            self.idata.page_tables.apply_device_writes(step.writes)
        table = self.idata.page_tables.table.cpu()
        seqs = []
        for i, (r, row, ctx, qlen) in enumerate(
                zip(plan["req"], plan["row"], plan["ctx"], plan["qlen"])):
            seq = self.by_req[r]
            seq.page_table = table[row, :int(plan.meta[i, 4])].tolist()
            seq.computed_token_num = ctx
            seq.to_compute_token_num = qlen
            seqs.append(seq)
        self.idata.stage_plan(seqs, plan, step, num_decodes=plan.num_decode)
        self.idata.copy_to_input_buffer()
        torch.cuda.synchronize()
        pos, slots, seq_lens, bt = _reference(seqs)
        assert self.idata.positions[:len(pos)].tolist() == pos
        assert self.idata.get_slot_mapping().tolist() == slots
        assert self.idata.get_seq_lens().tolist() == seq_lens
        got_bt = self.idata.get_block_table()[:, : bt.shape[1]].cpu().numpy()
        np.testing.assert_array_equal(got_bt, bt)
        self.pending[plan["step"]] = [[7] if s else [] for s in plan["samples"]]
        self.steps += 1

    def collect(self, step):
        return self.pending.pop(step)

    def speculate(self, seq_ids, reqs, ctx):
        return False

    def can_chain(self, seq_ids, top_ks):
        return False


@pytest.mark.parametrize("rows", [7, 64])
def test_core_staged_input_matches_page_tables(rows):
    """Rows assigned (and, with few rows, reclaimed) by the core give the
    device metadata their pages imply."""
    from gllm._worker import Request

    rng = random.Random(rows)
    idata = _input_data(max_rows=8)
    runner = _CoreRunner(idata, rows)
    for sid in range(40):
        prompt = [rng.randrange(1, 900) for _ in range(rng.randint(1, 90))]
        if sid % 3 == 0 and sid:
            prompt = list(runner.seqs[sid - 3].token_ids[:40]) + prompt
        seq = _Seq(sid, prompt)
        runner.seqs[sid] = seq
        runner.core.add_request(Request(sid, prompt, [0], rng.randint(1, 40), ignore_eos=True))
        runner.core.tick(runner)
    for _ in range(2000):
        if runner.core.idle() and runner.core.num_live_requests() == 0:
            break
        runner.core.tick(runner)
        runner.core.take_outputs()
    assert runner.core.num_live_requests() == 0
    assert runner.steps > 40


def test_mixed_step_samples_its_trailing_rows():
    """A mixed speculative step samples only the rows after its verify rows."""
    idata = _input_data()
    pool = list(range(1, 1000))
    seqs = []
    for sid, (t, p, k) in enumerate([(0.0, 1.0, -1), (0.7, 0.999, 20), (1.3, 0.5, -1)]):
        seq = _Seq(sid, list(range(1, 20)))
        seq.to_compute_token_num = 19
        seq.temperature, seq.top_p, seq.top_k = t, p, k
        seq.grow_pages(pool)
        seqs.append(seq)
    stage_rows(idata, seqs, recorded_rows(seqs), recorded_layout(idata, seqs))
    idata.copy_to_input_buffer()
    sampled = idata.sample_rows(1)
    assert sampled.seqs == seqs[1:] and idata.seqs == seqs
    torch.cuda.synchronize()
    # Exact in FP32: 16-bit floats would round top-p .999 to 1.
    assert sampled.temperature.tolist() == pytest.approx([0.7, 1.3], rel=1e-6)
    assert sampled.top_p.tolist() == pytest.approx([0.999, 0.5], rel=1e-6)
    assert sampled.top_k.tolist() == [20, 1000]


def test_leading_verify_rows_come_from_the_caller_not_the_sequence():
    """Verify rows are staged from the given context and ids; the sequences
    keep describing their own (decode) step."""
    idata = _input_data()
    pool = list(range(1, 1000))
    decode = _Seq(0, list(range(40)))
    decode.computed_prompt = True
    decode.computed_token_num, decode.to_compute_token_num = 39, 1
    decode.page_table = [pool.pop() for _ in range(3)]  # covers the 1+3 window
    prefill = _Seq(1, list(range(100, 130)))
    prefill.to_compute_token_num = 30
    prefill.grow_pages(pool)
    view = (decode.computed_token_num, decode.to_compute_token_num, decode.to_compute_tokens)

    stage_rows(idata, [decode, prefill], ([39, 0], [[39, 7, 8, 9], list(range(100, 130))]),
               recorded_layout(idata, [decode, prefill]), num_mtp_verify_rows=1)
    idata.copy_to_input_buffer()
    torch.cuda.synchronize()

    assert (idata.num_mtp_verify_rows, idata.num_decodes) == (1, 0)
    assert idata.tokens_cpu.tolist() == [39, 7, 8, 9] + list(range(100, 130))
    assert idata.get_position().tolist() == [[39, 40, 41, 42] + list(range(30))] * 3
    assert idata.get_seq_lens().tolist() == [43, 30]
    slots = [decode.page_table[p // PAGE] * PAGE + p % PAGE for p in range(39, 43)]
    assert idata.get_slot_mapping().tolist()[:4] == slots
    assert (decode.computed_token_num, decode.to_compute_token_num,
            decode.to_compute_tokens) == view


def test_uniform_batches_rotate_after_an_image():
    """Draft and verify batches laid out on the device read mrope positions,
    as every other forward does: after an image they are not the token count."""
    from gllm.runtime.input_kernels import RowField
    from gllm.speculative.gpu_prep import MtpGpuPrep

    idata = _input_data(max_rows=4)
    prep = MtpGpuPrep(
        max_bs=4, page_tables=idata.page_tables, state_width=0, page_size=PAGE,
        uses_mrope=idata.uses_mrope, device=torch.device("cuda"))
    prep.fill_padding()
    prep._d_rows[:2, RowField.CTX] = torch.tensor([20, 40], device="cuda")
    prep._d_rows[:2, RowField.DELTA] = torch.tensor([0, -25], device="cuda")
    prep.bucket, prep.nd = 2, 2
    prep.prepare_verify(idata, [], 3, torch.zeros((2, 2), dtype=torch.int64, device="cuda"))
    assert idata.positions[:6].tolist() == [20, 21, 22, 40, 41, 42]
    assert idata.get_position().tolist() == [[20, 21, 22, 15, 16, 17]] * 3
    prep.prepare_draft(idata, [])
    assert idata.get_position().tolist() == [[19, 14]] * 3

"""Device-derived positions / KV slots / block tables match the host formulas."""
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

PAGE = 16


def _input_data(max_rows=8, max_len=4096):
    from gllm.runtime.input_data import InputData

    mm = SimpleNamespace(
        page_size=PAGE, use_mla=False, use_recurrent_state=False, use_ssm_cache=False,
        dtype=torch.bfloat16, vocab_size=1000, requires_mrope_buffer=True,
        build_repetition_penalty_mask=lambda seqs: None,
    )
    return InputData(True, mm, max_len, max_running_seqs=max_rows)


class _Seq:
    """Just the attributes ``InputData`` reads."""

    def __init__(self, seq_id, prompt):
        self.seq_id = seq_id
        self.token_ids = list(prompt)
        self.page_table = []
        self.computed_token_num = 0
        self.to_compute_token_num = 0
        self.to_compute_tokens = None
        self.computed_prompt = False
        self.recurrent_state_slot = None
        self.ssm_block_table = None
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
    idata.stage_sequences(seqs)
    idata.copy_to_input_buffer()
    torch.cuda.synchronize()
    pos, slots, seq_lens, bt = _reference(seqs)
    assert idata.get_position().tolist() == pos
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


def test_rows_are_recycled_without_stale_pages():
    idata = _input_data(max_rows=2)  # capacity 64 rows
    pool = list(range(1, 100000))
    for sid in range(300):           # far more requests than rows
        seq = _Seq(sid, list(range(40)))
        seq.to_compute_token_num = 40
        seq.grow_pages(pool)
        _check(idata, [seq])


def test_chunk_copy_is_a_new_list_with_the_same_pages():
    import copy

    idata = _input_data()
    pool = list(range(1, 1000))
    seq = _Seq(0, list(range(100)))
    seq.to_compute_token_num = 48
    seq.grow_pages(pool)
    _check(idata, [seq])
    nxt = copy.deepcopy(seq)
    nxt.computed_token_num, nxt.to_compute_token_num = 48, 52
    nxt.grow_pages(pool)
    _check(idata, [nxt])


def test_duplicate_ids_in_one_batch_keep_their_own_pages():
    idata = _input_data()
    pool = list(range(1, 1000))
    real = _Seq(0, list(range(40)))
    real.to_compute_token_num = 40
    real.grow_pages(pool)
    dummy = _Seq(0, [1])                 # dummy padding rows reuse ids from 0
    dummy.to_compute_token_num = 1
    dummy.page_table = [999]
    _check(idata, [real, dummy])
    _check(idata, [real])                # the real row is still intact


def _check_prebuilt(idata, cpu_view, seqs):
    """The overlap worker's order: CPU view first, buffers filled later."""
    idata.set_input_from_prebuilt_cpu(cpu_view)
    idata.copy_to_input_buffer()
    torch.cuda.synchronize()
    pos, slots, seq_lens, bt = _reference(seqs)
    assert idata.get_position().tolist() == pos
    assert idata.get_slot_mapping().tolist() == slots
    assert idata.get_seq_lens().tolist() == seq_lens
    got_bt = idata.get_block_table()[:, : bt.shape[1]].cpu().numpy()
    np.testing.assert_array_equal(got_bt, bt)


def _cpu_view(idata, seqs):
    from gllm.runtime.input_data import InputData

    view = InputData(False, idata.memory_manager, 4096)
    view.stage_sequences(seqs)
    return view


def test_prebuilt_view_uses_rows_found_while_building_it():
    idata = _input_data(max_rows=2)
    pool = list(range(1, 100000))
    for sid in range(100):
        seq = _Seq(sid, list(range(40)))
        seq.to_compute_token_num = 40
        seq.grow_pages(pool)
        _check_prebuilt(idata, _cpu_view(idata, [seq]), [seq])


def test_prebuilt_view_refuses_rows_recycled_before_launch():
    idata = _input_data(max_rows=2)  # capacity 64 rows
    pool = list(range(1, 100000))
    kept = _Seq(10_000, list(range(40)))
    kept.to_compute_token_num = 40
    kept.grow_pages(pool)
    view = _cpu_view(idata, [kept])
    # Enough other requests to recycle every row, ``kept``'s included.
    for sid in range(130):
        seq = _Seq(sid, list(range(20)))
        seq.to_compute_token_num = 20
        seq.grow_pages(pool)
        _check(idata, [seq])
    with pytest.raises(RuntimeError, match="recycled"):
        _check_prebuilt(idata, view, [kept])


def test_growth_queued_by_an_unlaunched_view_still_reaches_the_table():
    idata = _input_data()
    pool = list(range(1, 1000))
    seq = _Seq(0, list(range(100)))
    seq.to_compute_token_num = 16
    seq.grow_pages(pool)
    _check(idata, [seq])
    seq.computed_token_num, seq.to_compute_token_num = 16, 84
    seq.grow_pages(pool)
    _cpu_view(idata, [seq])            # queues the new pages, never launched
    _check(idata, [seq])               # finds nothing new; must still see them


class _CoreRunner:
    """Runs the engine core's plans through the staged input path and checks
    the derived device metadata against the page tables the plans imply."""

    def __init__(self, idata, rows):
        from gllm._engine_core import EngineCore

        self.idata = idata
        self.core = EngineCore(
            page_size=PAGE, num_pages=48, prefix_cache=True, maxd=6, maxp=64,
            max_num_batched_tokens=64, minp=1, iterp=1, init_new_token_ratio=0.7,
            min_new_token_ratio=0.1, schedule_method="chunked_prefill",
            table_rows=rows,
        )
        idata.page_tables.bind_core()
        self.seqs = {}
        self.by_req = {}
        self.pending = {}
        self.steps = 0

    def launch(self, data):
        from gllm.runtime.core_plan import PlanStaging
        from gllm.runtime.input_data import InputData

        if not hasattr(self, "staging"):
            self.staging = PlanStaging("cuda")
        plan = self.staging.load(data)
        for r in plan["released"]:
            self.by_req.pop(r)
        for r, sid in plan["admitted"]:
            self.by_req[r] = self.seqs[sid]
            self.by_req[r].page_table = []
        for r in plan["page_reset"]:
            self.by_req[r].page_table = []
        at = 0
        for r, off, n in zip(plan["page_req"], plan["page_offset"], plan["page_count"]):
            table = self.by_req[r].page_table
            assert len(table) == off
            table.extend(plan["pages"][at:at + n])
            at += n
        step = self.staging.upload(plan, torch.cuda.current_stream())
        if step.writes is not None:
            self.idata.page_tables.apply_device_writes(step.writes)
        seqs = []
        for r, row, ctx, qlen in zip(plan["req"], plan["row"], plan["ctx"], plan["qlen"]):
            seq = self.by_req[r]
            seq._table_row = row
            seq.computed_token_num = ctx
            seq.to_compute_token_num = qlen
            seqs.append(seq)
        view = InputData(False, self.idata.memory_manager, 4096)
        view.cal_input_staged(seqs, plan, step, num_decodes=plan.num_decode)
        self.idata.set_input_from_prebuilt(view)
        torch.cuda.synchronize()
        pos, slots, seq_lens, bt = _reference(seqs)
        assert self.idata.get_position().tolist() == pos
        assert self.idata.get_slot_mapping().tolist() == slots
        assert self.idata.get_seq_lens().tolist() == seq_lens
        got_bt = self.idata.get_block_table()[:, : bt.shape[1]].cpu().numpy()
        np.testing.assert_array_equal(got_bt, bt)
        self.pending[plan["step"]] = [[7] if s else [] for s in plan["samples"]]
        self.steps += 1

    def collect(self, step):
        return self.pending.pop(step)

    def speculate(self, seq_ids):
        return False

    def can_chain(self, seq_ids):
        return False


@pytest.mark.parametrize("rows", [7, 64])
def test_core_staged_input_matches_page_tables(rows):
    """Rows assigned (and, with few rows, reclaimed) by the core give the
    same device metadata as the page tables rebuilt from the plans."""
    rng = random.Random(rows)
    idata = _input_data(max_rows=8)
    runner = _CoreRunner(idata, rows)
    for sid in range(40):
        prompt = [rng.randrange(1, 900) for _ in range(rng.randint(1, 90))]
        if sid % 3 == 0 and sid:
            prompt = list(runner.seqs[sid - 3].token_ids[:40]) + prompt
        seq = _Seq(sid, prompt)
        runner.seqs[sid] = seq
        runner.core.add_request(sid, prompt, [0], rng.randint(1, 40), True)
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
    for sid, (t, p, k) in enumerate([(0.0, 1.0, -1), (0.7, 0.9, 20), (1.3, 0.5, -1)]):
        seq = _Seq(sid, list(range(1, 20)))
        seq.to_compute_token_num = 19
        seq.temperature, seq.top_p, seq.top_k = t, p, k
        seq.grow_pages(pool)
        seqs.append(seq)
    idata.stage_and_set_input(seqs)
    idata.seqs = seqs[1:]
    idata.prepare_sample(first_row=1)
    torch.cuda.synchronize()
    assert idata.temperature.float().tolist() == pytest.approx([0.7, 1.3], rel=1e-2)
    assert idata.top_p.float().tolist() == pytest.approx([0.9, 0.5], rel=1e-2)
    assert idata.top_k.tolist() == [20, 1000]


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

    idata.stage_sequences(
        [decode, prefill], num_mtp_verify_rows=1, lead=([39], [[39, 7, 8, 9]]))
    idata.copy_to_input_buffer()
    torch.cuda.synchronize()

    assert (idata.num_mtp_verify_rows, idata.num_decodes) == (1, 0)
    assert idata.tokens_cpu.tolist() == [39, 7, 8, 9] + list(range(100, 130))
    assert idata.get_position().tolist() == [39, 40, 41, 42] + list(range(30))
    assert idata.get_seq_lens().tolist() == [43, 30]
    slots = [decode.page_table[p // PAGE] * PAGE + p % PAGE for p in range(39, 43)]
    assert idata.get_slot_mapping().tolist()[:4] == slots
    assert (decode.computed_token_num, decode.to_compute_token_num,
            decode.to_compute_tokens) == view

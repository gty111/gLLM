"""DSpark drafter over the target KV segment vs the dense reference path."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _tensor_config():
    from gllm.models.qwen38_dspark import Qwen38DSparkConfig

    return Qwen38DSparkConfig(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        intermediate_size=128, num_hidden_layers=2, rms_norm_eps=1e-6, vocab_size=128,
        block_size=5, target_layer_ids=(0, 1), mask_token_id=127, markov_rank=8,
        rope_theta=10000.0, max_position_embeddings=64, rope_scaling=None,
    )


def _build_model(config):
    """Build on CUDA in BF16, with random stand-ins for the target vocab."""
    from gllm.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
    from gllm.models.qwen38_dspark import Qwen38DSpark

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        embed = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        with torch.no_grad():
            embed.weight.normal_(0, 0.02)
            lm_head.weight.normal_(0, 0.02)
        model = Qwen38DSpark(config, embed=embed, lm_head=lm_head)
        with torch.no_grad():
            for param in model.parameters():
                param.normal_(0, 0.05)
        return model
    finally:
        torch.set_default_dtype(previous)


def _setup(context_lens, page_size=16, base_layer=3):
    torch.manual_seed(0)
    config = _tensor_config()
    draft = _build_model(config)
    width = draft.noise_width
    # Target geometry: 1 head x (2 * 16) dims = the draft's 2 heads x 16 dims.
    layers = base_layer + config.num_hidden_layers
    pages_per_request = [(n + width + page_size - 1) // page_size for n in context_lens]
    num_pages = sum(pages_per_request) + 4
    shape = (num_pages, layers, page_size, 1, config.num_key_value_heads * config.head_dim)
    keys = torch.zeros(shape, device="cuda", dtype=torch.bfloat16)
    values = torch.zeros_like(keys)
    segment = SimpleNamespace(
        k_cache=[keys[:, i] for i in range(layers)], v_cache=[values[:, i] for i in range(layers)]
    )
    pages = torch.randperm(num_pages - 1)[: sum(pages_per_request)] + 1  # shuffled, avoid page 0
    tables, begin = [], 0
    for count in pages_per_request:
        tables.append(pages[begin:begin + count].tolist())
        begin += count
    return config, draft, segment, tables


def test_paged_drafter_matches_dense_reference():
    context_lens = [37, 20]
    page_size = 16
    config, draft, segment, tables = _setup(context_lens, page_size)
    views = draft.kv_layer_views(segment, base_layer=3)
    taps = [torch.randn(n, config.target_hidden_size, device="cuda", dtype=torch.bfloat16)
            for n in context_lens]

    # Pack both histories (plus a padding row that must be skipped) like a
    # target batch, then write them through the drafter API.
    rows, positions, slots = [], [], []
    for request, (n, table) in enumerate(zip(context_lens, tables)):
        rows.append(taps[request])
        pos = torch.arange(n)
        positions.append(pos)
        slots.append(torch.tensor(table)[pos // page_size] * page_size + pos % page_size)
    rows.append(torch.randn(1, config.target_hidden_size, device="cuda", dtype=torch.bfloat16))
    positions.append(torch.tensor([0]))
    slots.append(torch.tensor([-1]))
    draft.write_context_kv(
        torch.cat(rows), torch.cat(positions).cuda(), torch.cat(slots).cuda(), views
    )

    anchors = torch.tensor([5, 9], device="cuda")
    lens = torch.tensor(context_lens, device="cuda", dtype=torch.int32)
    width = max(len(t) for t in tables)
    block_table = torch.zeros((2, width), dtype=torch.int32)
    for request, table in enumerate(tables):
        block_table[request, : len(table)] = torch.tensor(table)
    hidden = draft.noise_hidden(anchors, lens, block_table.cuda(), views)
    proposals = draft.greedy_proposals(hidden, anchors)

    for request, n in enumerate(context_lens):
        cache = draft.prefill(taps[request][None, : n - 1], anchors[request : request + 1])
        expected, _ = draft.forward_draft(
            taps[request][None, n - 1 :], anchors[request : request + 1],
            start_pos=n, caches=cache,
        )
        torch.testing.assert_close(hidden[request].float(), expected[0].float(), atol=3e-2, rtol=3e-2)
        reference, _, _ = draft.forward_head(hidden[request : request + 1].clone(), anchors[request : request + 1])
        assert proposals[request].tolist() == reference[0, 1:].tolist()


def test_padding_slot_writes_nothing():
    config, draft, segment, tables = _setup([4])
    views = draft.kv_layer_views(segment, base_layer=3)
    before = [k.clone() for k, _ in views]
    draft.write_context_kv(
        torch.randn(2, config.target_hidden_size, device="cuda", dtype=torch.bfloat16),
        torch.tensor([0, 1], device="cuda"), torch.tensor([-1, -1], device="cuda"), views,
    )
    assert all(torch.equal(a, k) for a, (k, _) in zip(before, views))


def _sampler_runner():
    from gllm.speculative.mtp import MtpMixin

    runner = SimpleNamespace(_mtp_tie_overflow=torch.zeros((), device="cuda", dtype=torch.int64))
    for name in ("_mtp_sparse_probs", "_mtp_probs_static", "_gumbel_argmax",
                 "_dspark_sparse_pick", "_dspark_dense_pick"):
        setattr(runner, name, getattr(MtpMixin, name).__get__(runner))
    return runner


def test_propose_with_argmax_matches_greedy_proposals():
    from gllm.speculative.dspark_drafter import DSparkDrafter

    config, draft, segment, tables = _setup([9, 30])
    drafter = DSparkDrafter(draft, kv_base_layer=3, taps=None)
    drafter.bind_kv(segment)
    anchors = torch.tensor([3, 7], device="cuda")
    lens = torch.tensor([9, 30], device="cuda", dtype=torch.int32)
    width = max(len(t) for t in tables)
    block_table = torch.zeros((2, width), dtype=torch.int32)
    for request, table in enumerate(tables):
        block_table[request, : len(table)] = torch.tensor(table)
    block_table = block_table.cuda()
    greedy = drafter.propose(anchors, lens, block_table)
    picked = drafter.propose_with(anchors, lens, block_table, lambda logits: logits.argmax(-1))
    assert torch.equal(greedy, picked)


@pytest.mark.parametrize("sparse", [True, False])
def test_sampled_pick_records_the_distribution_it_draws_from(sparse):
    """Every draw lies in q's support and ``drawn`` is q at the drawn token;
    the empirical draw frequencies match q."""
    torch.manual_seed(0)
    runner = _sampler_runner()
    vocab, rows = 128, 4096
    logits = torch.randn(1, vocab, device="cuda").repeat(rows, 1) * 3
    temps = torch.full((rows, 1), 0.8, device="cuda")
    top_ks = torch.full((rows,), 8, dtype=torch.int32, device="cuda")
    top_ps = torch.full((rows,), 0.9, device="cuda")
    record = []
    if sparse:
        pick = runner._dspark_sparse_pick(temps, top_ks, top_ps, 72, record)
    else:
        dense = torch.empty((rows, 1, vocab), device="cuda")
        pick = runner._dspark_dense_pick(temps, top_ks, top_ps, dense)
    tokens = pick(logits)
    if sparse:
        vals, idx, drawn = record[0]
        column = (idx == tokens[:, None]).float().argmax(1)
        assert torch.equal(idx.gather(1, column[:, None]).squeeze(1), tokens)
        torch.testing.assert_close(drawn, vals.gather(1, column[:, None]).squeeze(1))
        q = torch.zeros(vocab, device="cuda").scatter_(0, idx[0], vals[0])
    else:
        q = dense[0, 0]
    assert (q[tokens] > 0).all()
    empirical = torch.bincount(tokens, minlength=vocab).float() / rows
    assert (empirical - q).abs().max() < 0.03


@pytest.mark.parametrize("batch", [1, 4])
@torch.no_grad()
def test_propose_confidence_matches_head_and_reuses_output(batch):
    from gllm.speculative.dspark_drafter import DSparkDrafter

    lengths = [4, 9, 17, 30][:batch]
    config, draft, segment, tables = _setup(lengths)
    drafter = DSparkDrafter(draft, kv_base_layer=3, taps=None)
    drafter.bind_kv(segment)
    anchors = torch.arange(batch, device="cuda", dtype=torch.long) + 3
    lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    block_table = torch.zeros((batch, max(map(len, tables))), dtype=torch.int32)
    for row, table in enumerate(tables):
        block_table[row, :len(table)] = torch.tensor(table)
    block_table = block_table.cuda()
    output = torch.full((batch, draft.block_size), float("nan"),
                        device="cuda", dtype=draft.confidence_head.proj.weight.dtype)
    pointer = output.data_ptr()
    lm_calls = []
    hook = draft._lm_head[0].register_forward_hook(lambda *args: lm_calls.append(1))
    rng = torch.cuda.get_rng_state()
    plain = drafter.propose(anchors, lens, block_table)
    observed = drafter.propose(anchors, lens, block_table, confidence_out=output)
    hook.remove()
    assert len(lm_calls) == 2  # observation must not rerun the LM head
    assert torch.equal(plain, observed)
    assert torch.equal(rng, torch.cuda.get_rng_state())
    hidden = draft.noise_hidden(anchors, lens, block_table, drafter.kv_views)
    ids, _, reference = draft.forward_head(hidden, anchors)
    assert torch.equal(observed, ids[:, 1:])
    torch.testing.assert_close(output, reference)

    # A caller that keeps an older record owns its snapshot, not this scratch.
    first = output.clone()
    saved = first.clone()
    anchors = anchors + 17
    output.fill_(float("nan"))
    next_proposals = drafter.propose(anchors, lens, block_table, confidence_out=output)
    hidden = draft.noise_hidden(anchors, lens, block_table, drafter.kv_views)
    ids, _, reference = draft.forward_head(hidden, anchors)
    assert torch.equal(next_proposals, ids[:, 1:])
    torch.testing.assert_close(output, reference)
    assert output.data_ptr() == pointer
    assert torch.equal(first, saved)


@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("sparse", [False, True])
@torch.no_grad()
def test_propose_confidence_preserves_sampled_q_and_rng(batch, sparse):
    from gllm.speculative.dspark_drafter import DSparkDrafter

    lengths = [4, 9, 17, 30][:batch]
    config, draft, segment, tables = _setup(lengths)
    drafter = DSparkDrafter(draft, kv_base_layer=3, taps=None)
    drafter.bind_kv(segment)
    anchors = torch.arange(batch, device="cuda", dtype=torch.long) + 3
    lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    block_table = torch.zeros((batch, max(map(len, tables))), dtype=torch.int32)
    for row, table in enumerate(tables):
        block_table[row, :len(table)] = torch.tensor(table)
    block_table = block_table.cuda()
    runner = _sampler_runner()
    temps = torch.full((batch, 1), 0.8, device="cuda")
    top_ks = torch.full((batch,), 8 if sparse else -1, dtype=torch.int32, device="cuda")
    top_ps = torch.full((batch,), 0.9, device="cuda")
    output = torch.empty((batch, draft.block_size),
                         device="cuda", dtype=draft.confidence_head.proj.weight.dtype)
    initial_rng = torch.cuda.get_rng_state()

    def draw(confidence_out):
        torch.cuda.set_rng_state(initial_rng)
        record = []
        if sparse:
            pick = runner._dspark_sparse_pick(temps, top_ks, top_ps, 72, record)
        else:
            q = torch.empty((batch, draft.block_size, config.vocab_size), device="cuda")
            pick = runner._dspark_dense_pick(temps, top_ks, top_ps, q)
        proposals = drafter.propose_with(
            anchors, lens, block_table, pick, confidence_out=confidence_out
        )
        distributions = (
            tuple(torch.stack(part, dim=1) for part in zip(*record))
            if sparse else (q,)
        )
        return proposals, distributions, torch.cuda.get_rng_state()

    lm_calls = []
    hook = draft._lm_head[0].register_forward_hook(lambda *args: lm_calls.append(1))
    plain, plain_q, plain_rng = draw(None)
    observed, observed_q, observed_rng = draw(output)
    hook.remove()
    assert len(lm_calls) == 2
    assert torch.equal(plain, observed)
    assert torch.equal(plain_rng, observed_rng)
    for actual, expected in zip(observed_q, plain_q):
        assert torch.equal(actual, expected)

    # Replay the already-drawn tokens through the existing head without drawing.
    hidden = draft.noise_hidden(anchors, lens, block_table, drafter.kv_views)
    columns = iter(observed.unbind(1))
    ids, _, reference = draft.forward_head(hidden, anchors, sample=lambda logits: next(columns))
    assert torch.equal(ids[:, 1:], observed)
    torch.testing.assert_close(output, reference)


def _tap_target(hidden_size, num_layers=3):
    """Tiny target backbone (real ``Qwen3_5Model._forward``) with dense layers."""
    from gllm.models.qwen3_5 import Qwen3_5Model

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)

        def forward(self, data, hidden, residual):
            residual = hidden.clone() if residual is None else residual + hidden
            return torch.tanh(self.proj(residual)), residual

    class Norm(torch.nn.Module):
        def forward(self, hidden, residual):
            return hidden + residual, residual

    model = Qwen3_5Model.__new__(Qwen3_5Model)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=hidden_size)
    model.start_layer, model.end_layer = 0, num_layers
    model.embed_tokens = torch.nn.Embedding(128, hidden_size)
    model.layers = torch.nn.ModuleList(Layer() for _ in range(num_layers))
    model.norm = Norm()
    model._fuse_tail = False
    return model.cuda().bfloat16()


@torch.no_grad()
def test_graph_replays_refresh_tap_sink_and_draft_kv():
    """A captured target forward + ``kv_sync`` must follow each replay's inputs.

    The sink and the draft K/V are written at fixed addresses inside the
    graph; every replay with new tokens, positions and slots must leave
    exactly what an eager run on those inputs leaves.
    """
    from gllm.speculative.dspark_drafter import DSparkDrafter

    rows, page_size = 6, 16
    config, draft, segment, tables = _setup([3 * page_size], page_size)
    target = _tap_target(config.hidden_size)
    taps = torch.zeros(16, config.target_hidden_size, device="cuda", dtype=torch.bfloat16)
    target.set_hidden_tap_sink(config.target_layer_ids, taps)
    drafter = DSparkDrafter(draft, kv_base_layer=3, taps=taps)
    drafter.bind_kv(segment)

    tokens = torch.zeros(rows, dtype=torch.long, device="cuda")
    positions = torch.zeros(rows, dtype=torch.long, device="cuda")
    slots = torch.zeros(rows, dtype=torch.long, device="cuda")
    data = SimpleNamespace(
        seqs=[SimpleNamespace(mm_contents=None)], get_tokens=lambda: tokens,
        get_position=lambda: positions, get_slot_mapping=lambda: slots,
    )

    def step():
        target(data)
        drafter.kv_sync(data, rows)

    table = torch.tensor(tables[0])
    gen = torch.Generator().manual_seed(1)

    def load(start):
        """New tokens for rows at positions ``start..start+rows``."""
        tokens.copy_(torch.randint(0, 128, (rows,), generator=gen))
        pos = torch.arange(start, start + rows)
        positions.copy_(pos)
        slots.copy_(table[pos // page_size] * page_size + pos % page_size)

    def snapshot():
        return taps[:rows].clone(), [(k.clone(), v.clone()) for k, v in drafter.kv_views]

    load(0)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        step()  # warm up outside capture
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()

    previous = None
    for start in (0, 10, 20):  # the second window crosses a page boundary
        load(start)
        state = (tokens.clone(), positions.clone(), slots.clone())
        graph.replay()
        torch.cuda.synchronize()
        replayed = snapshot()

        # Eager rerun of the same inputs from a clean slate.
        taps.zero_()
        for k, v in drafter.kv_views:
            k.zero_()
            v.zero_()
        if previous is not None:  # restore earlier windows the eager run does not rewrite
            for (k, v), (pk, pv) in zip(drafter.kv_views, previous[1]):
                k.copy_(pk)
                v.copy_(pv)
        for dst, src in zip((tokens, positions, slots), state):
            dst.copy_(src)
        step()
        eager = snapshot()

        torch.testing.assert_close(replayed[0], eager[0], rtol=0, atol=0)
        for (rk, rv), (ek, ev) in zip(replayed[1], eager[1]):
            torch.testing.assert_close(rk, ek, rtol=0, atol=0)
            torch.testing.assert_close(rv, ev, rtol=0, atol=0)
        if previous is not None:
            assert not torch.equal(replayed[0], previous[0])  # the sink did move
        written = slots // page_size, slots % page_size
        assert all(k[written].abs().sum() > 0 for k, _ in drafter.kv_views)
        previous = replayed


def _confidence_graph_runner(*, observed, capture=True, forbid_scores=False):
    """Real draft/prep/capture helpers with synthetic KV and model weights."""
    from gllm.speculative.dspark_drafter import DSparkDrafter
    from gllm.speculative.gpu_prep import MtpGpuPrep
    from gllm.speculative.mtp import MtpMixin

    lengths = [9, 10, 17, 30]
    config, draft, segment, tables = _setup(lengths)
    drafter = DSparkDrafter(draft, kv_base_layer=3, taps=None)
    drafter.bind_kv(segment)
    for key, value in drafter.kv_views:
        key.normal_(0, 0.05)
        value.normal_(0, 0.05)
        key[0].zero_()
        value[0].zero_()
    if forbid_scores:
        def unexpected(*args):
            raise AssertionError("disabled graph computed confidence")
        draft.confidence_head.proj.register_forward_pre_hook(unexpected)
    runner = MtpMixin()
    runner._dspark_drafter = drafter
    runner._verify_size_to_graph = {1: None, 4: None}
    runner._mtp_gpu_prep = MtpGpuPrep(
        max_bs=4, max_blocks=max(map(len, tables)), bt_width=0, page_size=16,
        uses_mrope=False, device=torch.device("cuda"),
    )
    runner._mtp_gpu_prep_on = True
    runner._mtp_async_state = None
    runner._mtp_can_sample = True
    runner._mtp_prep_epoch = 0
    runner._sparse_kpad_capture = 72
    runner._mtp_tie_overflow = torch.zeros((), dtype=torch.int64, device="cuda")
    runner._sp_host_f = runner._sp_host_k = None
    runner._sp_dev_f = runner._sp_dev_k = None
    runner.max_running_seqs = 4
    runner.uses_mrope = False
    runner.memory_manager = SimpleNamespace(dummy_page=0, vocab_size=config.vocab_size)
    seqs = [
        SimpleNamespace(seq_id=i, page_table=list(table), ssm_num_accepted=1,
                        temperature=0.8, top_k=8, top_p=0.9)
        for i, table in enumerate(tables)
    ]
    output = (
        torch.empty((4, draft.block_size), device="cuda",
                    dtype=draft.confidence_head.proj.weight.dtype)
        if observed else None
    )
    if capture:
        runner._capture_dspark_draft_graphs(
            torch.cuda.graph_pool_handle(), torch.cuda.Stream(), confidence_out=output,
        )
    return runner, seqs, lengths, output


def _confidence_graph_propose(runner, seqs, lengths, *, sampled, confidence_out=None):
    runner._mtp_prep_epoch += 1
    anchors = [3 + seq.seq_id + runner._mtp_prep_epoch for seq in seqs]
    anchor_gpu = torch.tensor(anchors, dtype=torch.int64, device="cuda")
    return runner._dspark_propose(
        seqs, lengths, anchors, anchor_gpu, False,
        sampled=sampled, sparse=sampled, confidence_out=confidence_out,
    )


@pytest.mark.parametrize("sampled", [False, True])
@torch.no_grad()
def test_draft_graph_confidence_replay_refreshes_inputs_pages_and_valid_rows(sampled):
    from gllm.speculative.gpu_prep import META_CTX, META_X1

    runner, all_seqs, lengths, scratch = _confidence_graph_runner(observed=True)
    pointer = scratch.data_ptr()
    saved = None
    # Change bucket, reorder, pad B3 to B4, then shrink. Page 0 is dummy only.
    for step, order in enumerate(([0], [0, 1, 2, 3], [3, 0, 2], [1])):
        selected = [all_seqs[i] for i in order]
        current = [lengths[i] + step % 2 for i in order]
        if step == 2:
            for seq in selected:
                seq.page_table.reverse()
        output = torch.full(
            (len(order), scratch.shape[1]), float("nan"),
            dtype=scratch.dtype, device="cuda",
        )
        proposals = _confidence_graph_propose(
            runner, selected, current, sampled=sampled, confidence_out=output,
        )
        if sampled:
            proposals, q = proposals
            assert q.dense is None and q.drawn.shape == proposals.shape
        bucket = 1 if len(order) == 1 else 4
        gp = runner._mtp_gpu_prep
        anchors = gp._d_meta[:bucket, META_X1]
        contexts = gp._d_meta[:bucket, META_CTX]
        full_proposals = (
            runner._dspark_sampled_drafts if sampled else runner._dspark_drafts
        )[:bucket]
        draft = runner._dspark_drafter.draft
        hidden = draft.noise_hidden(
            anchors, contexts, gp._d_pt[:bucket], runner._dspark_drafter.kv_views,
        )
        # Force the actual draws through the existing reference head, without
        # drawing again or comparing a B3 head against a B4 padded head.
        columns = iter(full_proposals.unbind(1))
        ids, _, expected = draft.forward_head(
            hidden, anchors, sample=lambda logits: next(columns),
        )
        assert torch.equal(proposals, ids[:len(order), 1:])
        torch.testing.assert_close(output, expected[:len(order)])
        assert output.shape[0] == len(order) and torch.isfinite(output).all()
        assert runner._dspark_draft_confidence_out.data_ptr() == pointer
        assert runner._dspark_sampled_confidence_out.data_ptr() == pointer
        if saved is not None:
            old, backup = saved
            assert torch.equal(old, backup)  # next replay cannot mutate a snapshot
        saved = (output, output.clone())


@pytest.mark.parametrize("sampled", [False, True])
@torch.no_grad()
def test_draft_graph_confidence_preserves_proposals_q_and_rng(sampled):
    plain, seqs, lengths, _ = _confidence_graph_runner(observed=False)
    observed, other_seqs, other_lengths, scratch = _confidence_graph_runner(observed=True)
    initial = torch.cuda.get_rng_state()
    first = _confidence_graph_propose(plain, seqs, lengths, sampled=sampled)
    first_rng = torch.cuda.get_rng_state()
    if sampled:
        first_ids, first_q = first
        first_ids = first_ids.clone()
        first_q = (first_q.vals.clone(), first_q.idx.clone(), first_q.drawn.clone())
    else:
        first_ids = first.clone()
    torch.cuda.synchronize()  # test fence before resetting a graph generator
    torch.cuda.set_rng_state(initial)
    output = torch.empty_like(scratch)
    second = _confidence_graph_propose(
        observed, other_seqs, other_lengths, sampled=sampled, confidence_out=output,
    )
    second_rng = torch.cuda.get_rng_state()
    assert torch.equal(first_rng, second_rng)
    if sampled:
        second_ids, second_q = second
        for left, right in zip(first_q, (second_q.vals, second_q.idx, second_q.drawn)):
            assert torch.equal(left, right)
    else:
        second_ids = second
    assert torch.equal(first_ids, second_ids)
    assert torch.isfinite(output).all()


@torch.no_grad()
def test_draft_graph_confidence_disabled_does_not_capture_or_compute_scores():
    runner, seqs, lengths, scratch = _confidence_graph_runner(
        observed=False, forbid_scores=True,
    )
    assert scratch is None
    assert runner._dspark_draft_confidence_out is None
    assert runner._dspark_sampled_confidence_out is None
    _confidence_graph_propose(runner, seqs, lengths, sampled=False)
    _confidence_graph_propose(runner, seqs, lengths, sampled=True)


@pytest.mark.parametrize("bad", ["batch", "width", "dtype", "device"])
@torch.no_grad()
def test_draft_graph_confidence_rejects_bad_capture_buffer_before_warmup(monkeypatch, bad):
    runner, _, _, scratch = _confidence_graph_runner(observed=True, capture=False)
    if bad == "batch":
        scratch = scratch[:3]
    elif bad == "width":
        scratch = scratch[:, :-1]
    elif bad == "dtype":
        scratch = scratch.float()
    else:
        scratch = scratch.cpu()
    def unexpected(*args, **kwargs):
        raise AssertionError("invalid output reached draft warmup")
    monkeypatch.setattr(runner._dspark_drafter, "propose", unexpected)
    before = torch.cuda.get_rng_state()
    with pytest.raises(ValueError, match="confidence_out"):
        runner._capture_dspark_draft_graphs(
            torch.cuda.graph_pool_handle(), torch.cuda.Stream(), confidence_out=scratch,
        )
    assert torch.equal(before, torch.cuda.get_rng_state())


@pytest.mark.parametrize("sampled", [False, True])
@torch.no_grad()
def test_draft_graph_confidence_requires_scores_in_the_selected_graph(sampled):
    runner, seqs, lengths, _ = _confidence_graph_runner(observed=False)
    graphs = runner._dspark_sampled_graphs if sampled else runner._dspark_draft_graphs
    def unexpected():
        raise AssertionError("uncaptured confidence replayed a graph")
    graphs[4] = SimpleNamespace(replay=unexpected)
    output = torch.empty(
        (4, runner._dspark_drafter.num_draft_tokens), device="cuda",
        dtype=runner._dspark_drafter.draft.confidence_head.proj.weight.dtype,
    )
    before = torch.cuda.get_rng_state()
    with pytest.raises(ValueError, match="did not capture confidence"):
        _confidence_graph_propose(runner, seqs, lengths, sampled=sampled, confidence_out=output)
    assert torch.equal(before, torch.cuda.get_rng_state())


@torch.no_grad()
def test_draft_graph_confidence_dense_sampling_keeps_the_eager_fallback():
    runner, seqs, lengths, scratch = _confidence_graph_runner(observed=True)
    for seq in seqs:
        seq.top_k = -1
    anchors = torch.tensor([3, 4, 5, 6], dtype=torch.int64, device="cuda")
    initial = torch.cuda.get_rng_state()
    runner._mtp_prep_epoch += 1
    plain, plain_q = runner._dspark_propose(
        seqs, lengths, [3, 4, 5, 6], anchors, False, sampled=True, sparse=False,
    )
    end_rng = torch.cuda.get_rng_state()
    torch.cuda.synchronize()  # test fence before resetting a graph generator
    torch.cuda.set_rng_state(initial)
    output = torch.empty_like(scratch)
    runner._mtp_prep_epoch += 1
    observed, observed_q = runner._dspark_propose(
        seqs, lengths, [3, 4, 5, 6], anchors, False,
        sampled=True, sparse=False, confidence_out=output,
    )
    assert observed_q.dense is not None
    assert torch.equal(plain, observed) and torch.equal(plain_q.dense, observed_q.dense)
    assert torch.equal(end_rng, torch.cuda.get_rng_state())
    assert torch.isfinite(output).all()


def _confidence_prepared_graph_runner(monkeypatch):
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    runner, seqs, lengths, _ = _confidence_graph_runner(observed=False, capture=False)
    runner._verify_size_to_graph = {}
    runner.dspark_enabled = runner.mtp_enabled = True
    runner.speculative_num_draft_tokens = runner._dspark_drafter.num_draft_tokens
    runner._dspark_confidence_observer = None
    runner.output_hidden_states = torch.zeros((32, 64), dtype=torch.bfloat16, device="cuda")
    # Synthetic KV was created by the fixture; this manager models pre-arena
    # startup. It is not a real ModelRunner initialization/capacity test.
    runner.memory_manager.segment = None
    monkeypatch.setattr(type(runner), "_dspark_confidence_observer_factory",
                        staticmethod(lambda owner: DSparkConfidenceObserver("startup-graph")))
    runner._init_dspark_confidence_observation()
    runner._verify_size_to_graph = {1: None, 4: None}
    return runner, seqs, lengths


@torch.no_grad()
def test_draft_graph_confidence_startup_reserves_two_slots_before_capture(monkeypatch):
    runner, _, _ = _confidence_prepared_graph_runner(monkeypatch)
    state = runner._mtp_async_state
    scores = runner._dspark_confidence_scratch
    assert scores.shape == (4, runner.speculative_num_draft_tokens)
    assert scores.dtype == runner._dspark_drafter.draft.confidence_head.proj.weight.dtype
    assert scores.is_cuda and runner._dspark_confidence_positions.is_cuda
    assert len(state._confidence_device) == len(state._confidence_host) == 2
    assert len(state._events) == 2 and state._busy == [False, False]
    assert state._slot_generations == [0, 0]
    assert all(tensor.is_pinned() for slot in state._confidence_host for tensor in slot)
    assert not runner._dspark_confidence_observer.records
    assert not hasattr(runner, "_dspark_draft_graphs")


@torch.no_grad()
def test_draft_graph_confidence_startup_profiles_actual_head_without_rng_or_rounds(monkeypatch):
    runner, _, _ = _confidence_prepared_graph_runner(monkeypatch)
    draft = runner._dspark_drafter.draft
    shapes = []
    hook = draft.confidence_head.proj.register_forward_pre_hook(
        lambda module, args: shapes.append(tuple(args[0].shape)))
    before_rng = torch.cuda.get_rng_state().clone()
    try:
        runner._profile_dspark_confidence()
    finally:
        hook.remove()
    expected = draft._confidence_from_proposals(
        torch.zeros((4, draft.block_size, draft.hidden_size), dtype=torch.bfloat16, device="cuda"),
        torch.zeros(4, dtype=torch.int64, device="cuda"),
        torch.zeros((4, draft.block_size), dtype=torch.int64, device="cuda"),
    )
    torch.testing.assert_close(runner._dspark_confidence_scratch, expected)
    assert shapes == [(4, draft.block_size, draft.hidden_size + draft.config.markov_rank)]
    assert torch.equal(torch.cuda.get_rng_state(), before_rng)
    assert not runner._dspark_confidence_observer.records
    assert runner._dspark_confidence_observer.active_requests == 0
    assert runner._mtp_async_state._busy == [False, False]


@pytest.mark.parametrize("sampled", [False, True])
@torch.no_grad()
def test_draft_graph_confidence_startup_auto_capture_uses_reserved_scratch(monkeypatch, sampled):
    from gllm.speculative.gpu_prep import META_CTX, META_X1

    runner, seqs, lengths = _confidence_prepared_graph_runner(monkeypatch)
    scratch = runner._dspark_confidence_scratch
    pointer = scratch.data_ptr()
    runner._capture_dspark_draft_graphs(torch.cuda.graph_pool_handle(), torch.cuda.Stream())
    assert runner._dspark_draft_confidence_out.data_ptr() == pointer
    assert runner._dspark_sampled_confidence_out.data_ptr() == pointer
    state = runner._mtp_async_state
    for count in (4, 1, 3):
        output = torch.empty_like(scratch[:count])
        proposals = _confidence_graph_propose(
            runner, seqs[:count], lengths[:count], sampled=sampled, confidence_out=output,
        )
        if sampled:
            proposals, _ = proposals
        bucket = 1 if count == 1 else 4
        gp = runner._mtp_gpu_prep
        draft = runner._dspark_drafter.draft
        hidden = draft.noise_hidden(
            gp._d_meta[:bucket, META_X1], gp._d_meta[:bucket, META_CTX],
            gp._d_pt[:bucket], runner._dspark_drafter.kv_views,
        )
        actual = (runner._dspark_sampled_drafts if sampled else runner._dspark_drafts)[:bucket]
        columns = iter(actual.unbind(1))
        ids, _, scores = draft.forward_head(
            hidden, gp._d_meta[:bucket, META_X1], sample=lambda logits: next(columns),
        )
        assert torch.equal(proposals, ids[:count, 1:])
        torch.testing.assert_close(output, scores[:count])
        assert runner._dspark_confidence_scratch.data_ptr() == pointer
        assert runner._mtp_async_state is state and not any(state._busy)
    assert not runner._dspark_confidence_observer.records


@torch.no_grad()
def test_draft_graph_confidence_startup_rejects_replacement_scratch_before_capture(monkeypatch):
    runner, _, _ = _confidence_prepared_graph_runner(monkeypatch)
    with pytest.raises(ValueError, match="startup-owned scratch"):
        runner._capture_dspark_draft_graphs(
            torch.cuda.graph_pool_handle(), torch.cuda.Stream(),
            confidence_out=torch.empty_like(runner._dspark_confidence_scratch),
        )
    assert not hasattr(runner, "_dspark_draft_graphs")


@pytest.mark.parametrize("sampled", [False, True])
@torch.no_grad()
def test_draft_graph_confidence_producer_snapshots_actual_positions_and_rows(monkeypatch, sampled):
    from gllm.speculative.gpu_prep import META_CTX

    runner, bases, lengths = _confidence_prepared_graph_runner(monkeypatch)
    runner._capture_dspark_draft_graphs(torch.cuda.graph_pool_handle(), torch.cuda.Stream())
    observer = runner._dspark_confidence_observer
    seqs = []
    for base, length in zip(bases, lengths):
        class Sequence:
            pass
        seq = Sequence()
        seq.__dict__.update(vars(base))
        seq.__dict__.update(_cache_epoch=0, raw_prompt_len=length, output_len=128,
                            finish_tokens=[127], ignore_eos=False, repetition_penalty=1.0)
        seqs.append(seq)
    for order in ([0], [3, 0, 2], [2, 1, 0, 3]):
        selected = [seqs[i] for i in order]
        contexts = [lengths[i] for i in order]
        n = len(selected)
        rows = observer.begin_async(
            selected, runner.speculative_num_draft_tokens, sampled=sampled, sparse=sampled,
            execution_signature=("pending_draft",),
        )
        runner._mtp_prep_epoch += 1
        anchors = [3 + seq.seq_id for seq in selected]
        positions = runner._dspark_confidence_positions[:n]
        output = torch.empty_like(runner._dspark_confidence_scratch[:n])
        result = runner._dspark_propose(
            selected, contexts, anchors, torch.tensor(anchors, device="cuda"), False,
            sampled=sampled, sparse=sampled, confidence_out=output,
            confidence_positions=positions, confidence_rows=rows,
        )
        proposals = result[0] if sampled else result
        assert proposals.shape == output.shape == (n, runner.speculative_num_draft_tokens)
        bucket = 1 if n == 1 else 4
        assert all(row.execution_signature == (
            "draft_graph", "sparse" if sampled else "greedy",
            bucket, n, runner.speculative_num_draft_tokens,
        ) for row in rows)
        assert [row.request_identity[1] for row in rows] == [seq.seq_id for seq in selected]
        assert positions.tolist() == contexts
        # Graph/Verify scratch is mutable; the caller-owned snapshot must not be.
        runner._mtp_gpu_prep._d_meta[:n, META_CTX].fill_(999)
        assert positions.tolist() == contexts
        assert not observer.records
        observer.discard_async_rows(rows)

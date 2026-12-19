"""Fixed-shape GDN and attention kernels used inside captured mixed buckets."""

from types import SimpleNamespace

import pytest
import torch

from gllm.layers.ops.fla.fused_recurrent import fused_recurrent_gdn_spec
from gllm.layers.ops.mamba.causal_conv1d_triton import (
    CONV_BLOCK_M,
    causal_conv1d_fn,
    causal_conv1d_update_paged,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _conv_table(lengths, programs):
    table = [(seq, chunk) for seq, length in enumerate(lengths)
             for chunk in range(-(-length // CONV_BLOCK_M))]
    table += [(-1, -1)] * (programs - len(table))
    return torch.tensor(table, dtype=torch.int32, device="cuda")


@torch.inference_mode()
def test_conv_program_table_matches_host_grid_at_absolute_offsets():
    torch.manual_seed(3)
    dim, bucket, prefix = 512, 160, 12
    packed = torch.randn(bucket, dim + 64, device="cuda", dtype=torch.bfloat16)
    x = packed[:, :dim]                      # strided token-major view
    weight = torch.randn(dim, 4, device="cuda", dtype=torch.bfloat16)
    lengths = [37, 1, 64]
    bounds = [prefix]
    for length in lengths:
        bounds.append(bounds[-1] + length)
    slots = [3, 5, 7]
    init = [True, False, True]
    states = torch.randn(9, dim, 3, device="cuda", dtype=torch.bfloat16)

    expected_states = states.clone()
    end = bounds[-1]
    expected = causal_conv1d_fn(
        x[prefix:end].T, weight, None,
        conv_states=expected_states,
        query_start_loc=torch.tensor([b - prefix for b in bounds], device="cuda", dtype=torch.int32),
        seq_lens_cpu=lengths,
        cache_indices=torch.tensor(slots, device="cuda", dtype=torch.int32),
        has_initial_state=torch.tensor(init, device="cuda"),
    ).T

    # Padded to four sequences: the pad is empty and uses dummy slot 0.
    actual = causal_conv1d_fn(
        x.T, weight, None,
        conv_states=states,
        query_start_loc=torch.tensor(bounds + [end], device="cuda", dtype=torch.int32),
        seq_lens_cpu=None,
        cache_indices=torch.tensor(slots + [0], device="cuda", dtype=torch.int32),
        has_initial_state=torch.tensor(init + [False], device="cuda", dtype=torch.int32),
        program_table=_conv_table(lengths, bucket // CONV_BLOCK_M + 4),
    ).T
    torch.testing.assert_close(actual[prefix:end], expected, atol=0, rtol=0)
    torch.testing.assert_close(states, expected_states, atol=0, rtol=0)


def _verify_inputs(rows, width, dim, pool):
    x = torch.randn(rows, width, dim, device="cuda", dtype=torch.bfloat16)
    table = torch.randperm(pool - 1, device="cuda")[: rows * width].view(rows, width) + 1
    accepted = torch.randint(1, width + 1, (rows,), device="cuda", dtype=torch.int32)
    return x, table.to(torch.int32), accepted


@torch.inference_mode()
def test_paged_conv_row_count_stops_at_the_device_count():
    torch.manual_seed(4)
    rows, live, width, dim = 6, 4, 4, 512
    weight = torch.randn(dim, 4, device="cuda", dtype=torch.bfloat16)
    x, table, accepted = _verify_inputs(rows, width, dim, 64)
    state = torch.randn(64, dim, 3, device="cuda", dtype=torch.bfloat16)

    expected_state = state.clone()
    expected = causal_conv1d_update_paged(
        x[:live].transpose(1, 2), expected_state, weight, table[:live], accepted[:live],
        activation="silu",
    )
    count = torch.tensor([live], device="cuda", dtype=torch.int32)
    actual = causal_conv1d_update_paged(
        x.transpose(1, 2), state, weight, table, accepted, activation="silu", row_count=count,
    )
    torch.testing.assert_close(actual[:live], expected, atol=0, rtol=0)
    torch.testing.assert_close(state, expected_state, atol=0, rtol=0)


@torch.inference_mode()
def test_spec_row_count_writes_only_live_rows_into_out():
    torch.manual_seed(5)
    rows, live, width, hk, hv, d, pool = 6, 2, 4, 2, 4, 128, 64
    tokens = rows * width
    q = torch.randn(rows, width, hk, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn(rows, width, hv, d, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(tokens, hv, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(tokens, hv, device="cuda", dtype=torch.bfloat16)
    a_log = torch.randn(hv, device="cuda")
    dt_bias = torch.randn(hv, device="cuda")
    _, table, accepted = _verify_inputs(rows, width, 1, pool)
    state = torch.randn(pool, hv, d, d, device="cuda") * 0.01

    def run(n, st, **kw):
        return fused_recurrent_gdn_spec(
            A_log=a_log, a=a[: n * width], b=b[: n * width], dt_bias=dt_bias,
            q=q[:n], k=k[:n], v=v[:n], scale=d ** -0.5, state_source=st,
            ssm_state_indices=table[:n], num_accepted_tokens=accepted[:n],
            use_qk_l2norm_in_kernel=True, **kw,
        )

    expected_state = state.clone()
    expected = run(live, expected_state).reshape(live * width, hv, d)
    out = torch.full((tokens, hv, d), 7.0, device="cuda", dtype=torch.bfloat16)
    count = torch.tensor([live], device="cuda", dtype=torch.int32)
    returned = run(rows, state, out=out, row_count=count)
    assert returned.data_ptr() == out.data_ptr()
    torch.testing.assert_close(out[: live * width], expected, atol=0, rtol=0)
    assert bool((out[live * width:] == 7.0).all())
    torch.testing.assert_close(state, expected_state, atol=0, rtol=0)


@torch.inference_mode()
def test_decode_kernels_row_count_match_the_exact_batch():
    from gllm.layers.ops.fla.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )
    from gllm.layers.ops.mamba.causal_conv1d_triton import causal_conv1d_update

    torch.manual_seed(6)
    rows, live, hk, hv, d, pool = 8, 3, 2, 4, 128, 32
    dim = (2 * hk + hv) * d
    packed = torch.randn(rows, dim + 32, device="cuda", dtype=torch.bfloat16)
    x = packed[:, :dim]
    a = torch.randn(rows, hv, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(rows, hv, device="cuda", dtype=torch.bfloat16)
    a_log = torch.randn(hv, device="cuda")
    dt_bias = torch.randn(hv, device="cuda")
    weight = torch.randn(dim, 4, device="cuda", dtype=torch.bfloat16)
    slots = (torch.randperm(pool - 1, device="cuda")[:rows] + 1).to(torch.int32)
    conv = torch.randn(pool, dim, 3, device="cuda", dtype=torch.bfloat16)
    ssm = torch.randn(pool, hv, d, d, device="cuda") * 0.01
    count = torch.tensor([live], device="cuda", dtype=torch.int32)

    def run(n, conv_state, ssm_state, out, **kw):
        mixed = causal_conv1d_update(
            x[:n], conv_state, weight, None, "silu", conv_state_indices=slots[:n], **kw
        )
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=mixed, a=a[:n], b=b[:n], A_log=a_log, dt_bias=dt_bias,
            scale=d ** -0.5, initial_state=ssm_state, out=out[:n],
            ssm_state_indices=slots[:n], use_qk_l2norm_in_kernel=True, **kw,
        )

    conv_ref, ssm_ref = conv.clone(), ssm.clone()
    expected = torch.zeros(rows, 1, hv, d, device="cuda", dtype=torch.bfloat16)
    run(live, conv_ref, ssm_ref, expected)
    actual = torch.full_like(expected, 7.0)
    run(rows, conv, ssm, actual, row_count=count)
    torch.testing.assert_close(actual[:live], expected[:live], atol=0, rtol=0)
    assert bool((actual[live:] == 7.0).all())
    torch.testing.assert_close(conv, conv_ref, atol=0, rtol=0)
    torch.testing.assert_close(ssm, ssm_ref, atol=0, rtol=0)


@torch.inference_mode()
def test_attention_layout_matches_the_eager_split():
    from gllm.layers.attention.qkv_backends import FlashInferAttentionBackend
    from gllm.runtime.mixed_graph import MixedGraphLayout

    width = 1
    torch.manual_seed(9)
    page, heads, kv_heads, dim, pool = 16, 8, 1, 128, 64
    backend = FlashInferAttentionBackend(model_max_length=4096, max_running_seqs=32)
    k_cache = torch.randn(pool, page, kv_heads, dim, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.randn_like(k_cache)
    # Two uniform rows, then prefills of 37 and 5 new tokens.
    prefix_kv, prefill_new, prefill_kv = [40, 70], [37, 5], [37, 90]
    R, P = len(prefix_kv), len(prefill_new)
    lengths = [width] * R + prefill_new
    qsl = [0]
    for n in lengths:
        qsl.append(qsl[-1] + n)
    tokens, bucket = qsl[-1], 128
    block_table = torch.zeros(32, 8, dtype=torch.int32, device="cuda")
    block_table[: R + P] = torch.randperm(pool, device="cuda")[: (R + P) * 8].view(R + P, 8).int()
    seq_lens = torch.zeros(32, dtype=torch.int32, device="cuda")
    seq_lens[: R + P] = torch.tensor(prefix_kv + prefill_kv, dtype=torch.int32)
    q = torch.randn(bucket, heads, dim, device="cuda", dtype=torch.bfloat16)

    cum_q = torch.tensor([0] + [qsl[R + i + 1] - qsl[R] for i in range(P)],
                         dtype=torch.int32, device="cuda")
    pages = [-(-n // page) for n in prefill_kv]
    cum_kv = torch.tensor([0, pages[0], sum(pages)], dtype=torch.int32, device="cuda")
    eager = SimpleNamespace(
        block_table=block_table[: R + P], seq_lens=seq_lens[: R + P], batch_size=R + P,
        fast_path_rows=R, fast_path_tokens=R * width, fast_q_len_per_req=width,
        context_max_query_len=max(prefill_new), cum_seq_lens_q=cum_q, cum_seq_lens_kv=cum_kv,
    )
    expected = backend.forward(q[:tokens], k_cache, v_cache, eager, dim ** -0.5)

    layout = MixedGraphLayout(max_tokens=512, max_rows=32, width=width, device="cuda",
                              gdn=False, attention=True, page_size=page,
                              block_table=block_table)
    data = SimpleNamespace(
        query_start_loc_cpu=torch.tensor(qsl, dtype=torch.int32),
        num_mtp_verify_rows=R if width > 1 else 0, num_decodes=R if width == 1 else 0,
        max_query_len=max(lengths), seq_lens=seq_lens,
    )
    assert layout.prepare(data, bucket)
    out = torch.full_like(q, 7.0)
    backend.forward_graph(q, k_cache, v_cache, layout.view(bucket).attention,
                          dim ** -0.5, out=out)
    torch.testing.assert_close(out[:tokens], expected, atol=0, rtol=0)



def test_second_forward_of_a_step_reuses_the_prepared_layout():
    from gllm.runtime.mixed_graph import MixedGraphLayout

    layout = MixedGraphLayout(max_tokens=512, max_rows=32, width=1, device="cuda",
                              gdn=False, attention=True, page_size=16,
                              block_table=torch.zeros(32, 8, dtype=torch.int32, device="cuda"))
    fills = []
    layout._gather = lambda *args: fills.append(args)

    def step():
        return SimpleNamespace(
            query_start_loc_cpu=torch.tensor([0, 1, 2, 40], dtype=torch.int32),
            num_mtp_verify_rows=0, num_decodes=2, max_query_len=38,
            seq_lens=torch.zeros(32, dtype=torch.int32, device="cuda"),
            forward_metadata_plan=object(),
        )

    data = step()
    assert layout.prepare(data, 64) and len(fills) == 1
    # The head's refresh right after the target: same plan, same bucket.
    assert layout.prepare(data, 64) and len(fills) == 1
    # Reused once only, and never across buckets, steps or captures.
    assert layout.prepare(data, 64) and len(fills) == 2
    assert layout.prepare(data, 128) and len(fills) == 3
    assert layout.prepare(step(), 128) and len(fills) == 4
    assert layout.prepare(data, 64, capture=True) and len(fills) == 5
    assert layout.prepare(data, 64) and len(fills) == 6


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="SM100 required",
)
@torch.inference_mode()
def test_block_sparse_route_plan_replays_new_layouts():
    """A fixed route capacity, padded with empty routes, matches the exact
    ragged plan and replays a captured graph over a different layout."""
    from flashinfer.attention.prims_ts import make_q_token_kv_block_sparse_qo_indptr

    from gllm.layers.attention.sparse.qsa import BlockSparsePlan, block_sparse_attention
    from test_sparse_attention_fused import _block_sparse_case, _plan_args

    page, bucket, capacity = 16, 256, 64
    layouts = [[(700, 1), (40, 1), (300, 90), (0, 37)], [(1200, 1), (5, 120), (900, 8)]]
    # One arena holds both layouts' requests; each step uses its own.
    union = _block_sparse_case(layouts[0] + layouts[1], layers=1, page=page)
    keys, values = union["keys"][:, 0], union["values"][:, 0]
    count, cols = union["count"], union["table"].shape[1]
    routes = torch.zeros(capacity + 1, dtype=torch.int32, device="cuda")
    query = torch.zeros(bucket, 16, 256, device="cuda", dtype=torch.bfloat16)
    ids = torch.full((bucket, count), -1, dtype=torch.int32, device="cuda")
    requests = torch.zeros(bucket, dtype=torch.int32, device="cuda")
    positions = torch.zeros(bucket, dtype=union["positions"].dtype, device="cuda")
    lengths = torch.zeros(8, dtype=torch.int32, device="cuda")
    table = torch.zeros(8, cols, dtype=torch.int32, device="cuda")

    def step(index):
        first = len(layouts[0]) if index else 0
        reqs = layouts[index]
        lo = sum(q for _, q in (layouts[0] if index else []))
        n = sum(q for _, q in reqs)
        starts = torch.tensor([0] + [q for _, q in reqs]).cumsum(0).int()
        case = dict(
            query=union["query"][lo: lo + n], block_ids=union["block_ids"][lo: lo + n],
            requests=union["requests"][lo: lo + n] - first,
            positions=union["positions"][lo: lo + n], starts=starts,
            lengths=union["lengths"][first: first + len(reqs)].contiguous(),
            table=union["table"][first: first + len(reqs)].contiguous(),
        )
        exact = make_q_token_kv_block_sparse_qo_indptr(starts, n, group_size=8, device="cpu")
        routes.fill_(n)
        routes[: exact.numel()] = exact.cuda()
        query.zero_(); ids.fill_(-1); requests.zero_(); positions.zero_(); lengths.zero_()
        query[:n], ids[:n], requests[:n], positions[:n] = (
            case["query"], case["block_ids"], case["requests"], case["positions"])
        lengths[: len(reqs)] = case["lengths"]
        table[: len(reqs)] = case["table"]
        return n, case

    args = _plan_args(dict(union, table=table), page)
    plan = BlockSparsePlan().prepare(None, lengths, routes=(routes, bucket), **args)
    scale = 256 ** -0.5
    run = lambda: block_sparse_attention(query, keys, values, table, ids, requests, positions,
                                         plan, page_size=page, ratio=4, scale=scale, layer=0)
    step(0)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        run()
        plan.captured = True
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = run()
    for index in (1, 0):
        n, case = step(index)
        graph.replay()
        exact = BlockSparsePlan().prepare(
            case["starts"], case["lengths"], **_plan_args(dict(union, table=case["table"]), page))
        expected = block_sparse_attention(
            case["query"], keys, values, case["table"], case["block_ids"], case["requests"],
            case["positions"], exact, page_size=page, ratio=4, scale=scale, layer=0)
        torch.testing.assert_close(out[:n], expected, atol=0, rtol=0)
        assert out[n:].abs().max().item() == 0

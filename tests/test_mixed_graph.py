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
def test_metadata_describes_a_mixed_step_and_refuses_misfits():
    from gllm.runtime.mixed_graph import MixedGraphLayout

    width = 4
    meta = MixedGraphLayout(max_tokens=512, max_rows=32, width=width, device="cuda",
                            max_prefills=4)
    meta.use_checkpoints = True
    bucket = 256
    verify, prefill = [9, 11], [130, 3]
    qsl = [0, 4, 8, 138, 141]
    checkpoints = torch.tensor([[-1, -1], [-1, -1], [128, 40], [-1, -1]], dtype=torch.int32)
    data = SimpleNamespace(
        query_start_loc_cpu=torch.tensor(qsl, dtype=torch.int32),
        num_mtp_verify_rows=2, num_decodes=2, max_query_len=130,
        recurrent_state_slot_per_seq_cpu=torch.tensor(verify + [21, 22], dtype=torch.int32),
        has_initial_state_per_seq_cpu=torch.tensor([True, True, True, False]),
        ssm_snapshot_write_slot_per_seq_cpu=torch.tensor([-1, -1, -1, 50], dtype=torch.int32),
        ssm_chunk_checkpoints=SimpleNamespace(_cpu_view=checkpoints),
    )
    assert meta.prepare(data, bucket)
    view = meta.view(bucket)
    assert view.verify_rows == min(bucket // width, 32)
    assert meta.verify_count.item() == 2
    assert view.cu.tolist() == [8, 138, 141, 141, 141]
    assert view.slots.tolist() == [21, 22, 0, 0]
    # Padding sequences read the dummy slot and store no final state.
    assert view.out_slots.tolist() == [21, 22, -1, -1]
    assert view.has_init.tolist() == [1, 0, 0, 0]
    table = view.conv_table.tolist()
    assert table[:18] == [[0, c] for c in range(17)] + [[1, 0]]
    assert all(row == [-1, -1] for row in table[18:])
    assert view.history.tolist() == [[128, 40], [-1, -1], [-1, -1], [-1, -1]]
    plan = view.checkpoint_plan
    assert plan["checkpoint_cu_starts"].tolist() == [0, 2, 2, 2, 2]
    assert plan["checkpoint_state_indices"].tolist()[:2] == [-1, 40]
    assert view.snap_src.tolist() == [22, -1, -1, -1]
    assert view.snap_dst.tolist() == [50, -1, -1, -1]

    # More prefill rows than the bucket launches, or a checkpoint off the
    # fixed interval, run eagerly.
    data.query_start_loc_cpu = torch.tensor([0, 4, 8, 9, 10, 11, 12, 13], dtype=torch.int32)
    assert not meta.prepare(data, bucket)
    data.query_start_loc_cpu = torch.tensor(qsl, dtype=torch.int32)
    checkpoints[2, 0] = 96
    assert not meta.prepare(data, bucket)
    # Plain decode rows without verify rows are not this graph's shape.
    checkpoints[2, 0] = 128
    data.num_mtp_verify_rows = 0
    assert not meta.prepare(data, bucket)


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
def test_metadata_decode_mode_takes_the_decode_prefix():
    from gllm.runtime.mixed_graph import MixedGraphLayout

    meta = MixedGraphLayout(max_tokens=512, max_rows=16, width=1, device="cuda")
    data = SimpleNamespace(
        query_start_loc_cpu=torch.tensor([0, 1, 2, 3, 70], dtype=torch.int32),
        num_mtp_verify_rows=0, num_decodes=3, max_query_len=67,
        recurrent_state_slot_per_seq_cpu=torch.tensor([4, 5, 6, 9], dtype=torch.int32),
        has_initial_state_per_seq_cpu=torch.tensor([True, True, True, True]),
        ssm_snapshot_write_slot_per_seq_cpu=torch.tensor([-1, -1, -1, -1], dtype=torch.int32),
        ssm_chunk_checkpoints=None,
    )
    assert meta.prepare(data, 128)
    assert meta.view(128).verify_rows == 16
    assert meta.verify_count.item() == 3
    assert meta.view(128).cu.tolist()[:2] == [3, 70]
    assert meta.view(128).slots.tolist()[:1] == [9]
    # A single-token batch without decode rows runs eagerly, as the eager
    # core would treat it as decode.
    data.num_decodes = 0
    data.max_query_len = 1
    data.query_start_loc_cpu = torch.tensor([0, 1], dtype=torch.int32)
    assert not meta.prepare(data, 128)


@pytest.mark.parametrize("width", [1, 4])
@torch.inference_mode()
def test_attention_layout_matches_the_eager_split(width):
    from gllm.layers.attention.qkv_backends import FlashInferAttentionBackend
    from gllm.runtime.mixed_graph import MixedGraphLayout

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

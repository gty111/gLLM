import pytest
import torch

from gllm.layers.ops.fla import chunk_gated_delta_rule


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_chunk_gdn_updates_arena_strided_state_in_place():
    torch.manual_seed(1)
    dtype = torch.bfloat16
    nseq, heads, key_dim, value_dim, seq_len = 2, 2, 16, 16, 64
    total = nseq * seq_len
    q = torch.randn(1, total, heads, key_dim, device="cuda", dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn(1, total, heads, value_dim, device="cuda", dtype=dtype)
    g = torch.nn.functional.logsigmoid(
        torch.randn(1, total, heads, device="cuda", dtype=dtype)
    )
    beta = torch.sigmoid(torch.randn_like(g))
    cu_seqlens = torch.tensor([0, seq_len, total], device="cuda", dtype=torch.int32)
    state_indices = torch.tensor([1, 3], device="cuda", dtype=torch.int32)

    compact = torch.zeros(
        5, heads, value_dim, key_dim, device="cuda", dtype=dtype
    )
    compact[1].normal_()
    compact[3].normal_()
    padded_stride = heads * value_dim * key_dim + 97
    backing = torch.zeros(5 * padded_stride, device="cuda", dtype=dtype)
    arena_state = torch.as_strided(
        backing,
        compact.shape,
        (padded_stride, value_dim * key_dim, key_dim, 1),
    )
    arena_state.copy_(compact)
    reference_state = compact.clone()

    reference_out = chunk_gated_delta_rule(
        q, k, v, g, beta,
        initial_state=reference_state,
        initial_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )[0]
    arena_out = chunk_gated_delta_rule(
        q, k, v, g, beta,
        initial_state=arena_state,
        initial_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )[0]

    torch.cuda.synchronize()
    assert torch.equal(reference_out, arena_out)
    assert torch.equal(
        reference_state[state_indices.long()], arena_state[state_indices.long()]
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_chunk_gdn_reads_strided_value_projection_bitwise_exact():
    torch.manual_seed(17)
    dtype = torch.bfloat16
    nseq, heads, key_dim, value_dim, seq_len = 2, 2, 16, 16, 64
    total = nseq * seq_len
    q = torch.randn(1, total, heads, key_dim, device="cuda", dtype=dtype)
    k = torch.randn_like(q)
    compact_v = torch.randn(
        1, total, heads, value_dim, device="cuda", dtype=dtype
    )
    # Mirror V as the trailing slice of a fused [Q, K, V, Z] projection: each
    # token row has extra columns while heads and value columns remain packed.
    row_width = heads * value_dim + 37
    fused = torch.empty(1, total, row_width, device="cuda", dtype=dtype)
    strided_v = fused[..., -heads * value_dim :].view(
        1, total, heads, value_dim
    )
    strided_v.copy_(compact_v)
    assert not strided_v.is_contiguous()

    g = torch.nn.functional.logsigmoid(
        torch.randn(1, total, heads, device="cuda", dtype=dtype)
    )
    beta = torch.sigmoid(torch.randn_like(g))
    cu_seqlens = torch.tensor(
        [0, seq_len, total], device="cuda", dtype=torch.int32
    )
    state_indices = torch.tensor([1, 3], device="cuda", dtype=torch.int32)
    reference_state = torch.randn(
        5, heads, value_dim, key_dim, device="cuda", dtype=dtype
    )
    strided_state = reference_state.clone()

    reference_out = chunk_gated_delta_rule(
        q,
        k,
        compact_v,
        g,
        beta,
        initial_state=reference_state,
        initial_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )[0]
    strided_out = chunk_gated_delta_rule(
        q,
        k,
        strided_v,
        g,
        beta,
        initial_state=strided_state,
        initial_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )[0]

    torch.cuda.synchronize()
    assert torch.equal(reference_out, strided_out)
    assert torch.equal(
        reference_state[state_indices.long()],
        strided_state[state_indices.long()],
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("qlen", [2, 4, 8])
@pytest.mark.parametrize("source_col", [0, 7])
@pytest.mark.parametrize("width", [2, 4])
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("through_layer", [False, True])
def test_dspark_verify_conv_resumes_physical_column_across_widths(
    qlen, source_col, width, graph, through_layer,
):
    """Read any physical K column while writing only this query's columns."""
    from types import SimpleNamespace
    from gllm.layers.ops.mamba.causal_conv1d_triton import (
        causal_conv1d_update, causal_conv1d_update_paged,
    )

    torch.manual_seed(37)
    batch, dim, capacity = 2, 257, 8
    slots = batch * capacity + 3
    x = torch.randn(batch, dim, qlen, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(dim, width, device="cuda", dtype=x.dtype)
    bias = torch.randn(dim, device="cuda", dtype=x.dtype)
    initial = torch.randn(slots, dim, width - 1, device="cuda", dtype=x.dtype)
    # Noncontiguous table columns, with disjoint per-request physical slots.
    table_storage = torch.zeros(batch, capacity * 2, device="cuda", dtype=torch.int32)
    table = table_storage[:, ::2]
    table.copy_(torch.arange(1, 1 + batch * capacity, device="cuda", dtype=torch.int32).view(batch, capacity))
    accepted = torch.full((batch,), source_col + 1, device="cuda", dtype=torch.int32)
    rows = torch.arange(batch, device="cuda")
    source = table[rows, accepted.long() - 1].long()

    # The former staged kernel is a separate numerical reference. Its gathered
    # source is chosen from the full table, independently of current qlen.
    scratch = torch.zeros(batch, dim, width - 1 + qlen - 1, device="cuda", dtype=x.dtype)
    scratch[:, :, :width - 1].copy_(initial.index_select(0, source))
    intermediate = torch.empty(batch, qlen, dim, width - 1, device="cuda", dtype=x.dtype)
    identity = torch.arange(batch, device="cuda", dtype=torch.int32)
    expected = causal_conv1d_update(
        x, scratch, weight, bias, "silu", conv_state_indices=identity,
        num_accepted_tokens=torch.ones(batch, device="cuda", dtype=torch.int32),
        intermediate_conv_window=intermediate, intermediate_state_indices=identity,
    )
    expected_state = initial.clone()
    expected_state[table[:, :qlen].long().reshape(-1)] = intermediate.reshape(
        batch * qlen, dim, width - 1)

    stride = dim * (width - 1) + 17
    storage = torch.full((slots * stride,), -7., device="cuda", dtype=x.dtype)
    actual_state = torch.as_strided(storage, initial.shape, (stride, width - 1, 1))
    actual_state.copy_(initial)
    if through_layer:
        from gllm.models.qwen3_5 import Qwen3_5GatedDeltaNet
        mixed = x.transpose(1, 2).reshape(batch * qlen, dim)
        def run():
            result = Qwen3_5GatedDeltaNet._verify_conv(
                SimpleNamespace(activation="silu"), None, mixed, actual_state,
                weight, bias, table, accepted, batch, qlen,
            )
            return result.reshape(batch, qlen, dim).transpose(1, 2)
    else:
        def run():
            return causal_conv1d_update_paged(
                x, actual_state, weight, table, accepted, bias=bias, activation="silu")

    if graph:
        run()  # Compile outside capture.
        actual_state.copy_(initial)
        torch.cuda.synchronize()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            actual = run()
        torch.cuda.synchronize()
        actual_state.copy_(initial)
        captured.replay()
    else:
        actual = run()
    torch.cuda.synchronize()
    assert torch.equal(actual, expected)
    assert torch.equal(actual_state, expected_state)
    assert torch.all(storage.view(slots, stride)[:, dim * (width - 1):] == -7)

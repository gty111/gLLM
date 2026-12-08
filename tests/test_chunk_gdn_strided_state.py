import pytest
import torch

from gllm.layers.ops.fla import chunk_gated_delta_rule
from gllm.layers.ops.state_snapshot import copy_prefill_history_checkpoints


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
def test_chunk_gdn_checkpoint_matches_separate_prefix_forward():
    torch.manual_seed(23)
    prefix, end, total = 256, 371, 489
    q, k, v = [
        torch.randn(1, total, 2, 128, device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    ]
    g = -torch.rand((1, total, 2), device="cuda") * 0.04
    beta = torch.rand_like(g)

    def metadata(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    backing = torch.randn(5, 2 * 128 * 128 + 32, device="cuda")
    state = backing[:, :2 * 128 * 128].view(5, 2, 128, 128)
    initial = state.clone()

    def forward(span, state, bounds, indices, checkpoints=None):
        return chunk_gated_delta_rule(
            q[:, span], k[:, span], v[:, span], g[:, span], beta[:, span],
            initial_state=state, initial_state_indices=metadata(indices),
            cu_seqlens=metadata(bounds), use_qk_l2norm_in_kernel=True,
            checkpoints=checkpoints,
        )[0]

    output = forward(slice(None), state, [0, end, total], [1, 3],
                     metadata([[prefix, 2], [-1, -1]]))
    expected_prefix = initial.clone()
    forward(slice(prefix), expected_prefix, [0, prefix], [1])
    torch.testing.assert_close(state[2], expected_prefix[1], atol=0, rtol=0)
    assert torch.equal(state[4], initial[4])

    expected_full = initial.clone()
    reference = forward(slice(None), expected_full, [0, end, total], [1, 3])
    assert torch.equal(output, reference)
    assert torch.equal(state[[1, 3]], expected_full[[1, 3]])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("layout", ["conv", "position_learning", "token_history"])
def test_in_chunk_checkpoint_copies_packed_history(layout):
    bounds = torch.tensor([0, 71, 149, 237], device="cuda", dtype=torch.int32)
    checkpoints = torch.tensor(
        [[64, 1], [-1, -1], [64, 4]], device="cuda", dtype=torch.int32,
    )
    inputs = torch.arange(237 * 20, device="cuda").reshape(237, 20)[:, :7]
    state = torch.full((6, 5, 3, 7), -1, device="cuda", dtype=inputs.dtype)[:, 2]
    if layout == "conv":
        state = torch.full((6, 7, 3), -1, device="cuda", dtype=inputs.dtype).transpose(1, 2)
    elif layout == "token_history":
        inputs = inputs[:, 0]
        state = state[:, :, 0]

    copy_prefill_history_checkpoints(inputs, state, bounds, checkpoints)
    assert torch.equal(state[1], inputs[61:64])
    assert torch.equal(state[4], inputs[210:213])
    assert (state[[0, 2, 3, 5]] == -1).all()

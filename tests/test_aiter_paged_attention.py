from types import SimpleNamespace

import pytest
import torch

from gllm.layers.attention.qkv_backends import (
    AiterAttentionBackend,
    SDPAAttentionBackend,
)


@pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(), reason="ROCm GPU required",
)
@pytest.mark.parametrize(
    ("query_lens", "context_lens"),
    [((1, 23, 7), (91, 35, 0)), ((1, 1, 1), (850, 703, 621))],
    ids=["decode-and-chunked-prefill", "long-decode"],
)
@torch.inference_mode()
def test_aiter_reads_strided_paged_kv(query_lens, context_lens):
    pytest.importorskip("aiter.ops.triton.attention.unified_attention")
    page_size = 16
    seq_lens = [q + ctx for q, ctx in zip(query_lens, context_lens)]
    pages = [(length + page_size - 1) // page_size for length in seq_lens]
    # Use non-consecutive pages, and layer views strided as in the shared arena.
    physical_pages = torch.randperm(sum(pages)).split(pages)
    block_table = torch.zeros((len(pages), max(pages)), dtype=torch.int32)
    for row, page_ids in enumerate(physical_pages):
        block_table[row, :len(page_ids)] = page_ids
    block_table = block_table.cuda()
    pool = torch.randn(sum(pages), 2, page_size, 2, 128, device="cuda", dtype=torch.bfloat16)
    k_cache, v_cache = pool.unbind(1)
    query = torch.randn(sum(query_lens), 4, 128, device="cuda", dtype=torch.bfloat16)
    query_starts = torch.tensor((0, *query_lens), dtype=torch.int32).cumsum(0, dtype=torch.int32)
    device_query_starts = query_starts.cuda()
    device_seq_lens = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    step = SimpleNamespace(
        get_block_table=lambda: block_table,
        get_query_start_loc=lambda: device_query_starts,
        get_seq_lens=lambda: device_seq_lens,
        query_start_loc_cpu=query_starts,
        row_ctx_cpu=torch.tensor(context_lens, dtype=torch.int32),
        max_seq_len=max(seq_lens),
    )
    plan = SimpleNamespace(batch_size=len(seq_lens), max_query_len=max(query_lens))
    reference = SDPAAttentionBackend(1024, 3)
    backend = AiterAttentionBackend(1024, 3)
    scale = 128**-0.5
    expected = reference.forward(query, k_cache, v_cache, reference.prepare_metadata(step, plan), scale)
    out = torch.empty_like(query)
    assert backend.forward(query, k_cache, v_cache, backend.prepare_metadata(step, plan), scale, out) is out
    torch.testing.assert_close(out, expected, rtol=0.02, atol=0.01)


@pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(), reason="ROCm GPU required",
)
@torch.inference_mode()
def test_aiter_decode_graph_replays_longer_context():
    pytest.importorskip("aiter.ops.triton.attention.unified_attention")
    page_size, max_length = 16, 2048
    pages = max_length // page_size
    k_cache = torch.randn(pages, page_size, 2, 128, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.randn_like(k_cache)
    query = torch.randn(1, 4, 128, device="cuda", dtype=torch.bfloat16)
    block_table = torch.arange(pages, dtype=torch.int32, device="cuda").view(1, -1)
    seq_lens = torch.full((1,), 2, dtype=torch.int32, device="cuda")
    query_starts = torch.arange(2, dtype=torch.int32, device="cuda")
    step = SimpleNamespace(
        get_block_table=lambda: block_table,
        get_query_start_loc=lambda: query_starts,
        get_seq_lens=lambda: seq_lens,
        max_seq_len=2,
    )
    plan = SimpleNamespace(batch_size=1, max_query_len=1)
    backend = AiterAttentionBackend(max_length, 1)
    metadata = backend.prepare_decode_graph_metadata(step, plan)
    scale = 128**-0.5
    out = torch.empty_like(query)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        backend.forward(query, k_cache, v_cache, metadata, scale, out)
        with torch.cuda.graph(graph, stream=stream):
            backend.forward(query, k_cache, v_cache, metadata, scale, out)
    torch.cuda.current_stream().wait_stream(stream)

    for length in (1025, 31, max_length):
        seq_lens.fill_(length)
        step.max_seq_len = length
        block_table.copy_(block_table.roll(3, dims=1))
        graph.replay()
        expected = backend.forward(
            query, k_cache, v_cache, backend.prepare_metadata(step, plan), scale,
        )
        torch.testing.assert_close(out, expected, rtol=0.02, atol=0.01)


@pytest.mark.parametrize(("hip", "expected"), [(None, "flashinfer"), ("7.17", "auto")])
def test_attention_default_matches_worker_cli(monkeypatch, hip, expected):
    from gllm.entrypoints.cli_args import engine_kwargs, engine_parser
    from gllm.runtime.config import EngineConfig

    monkeypatch.setattr(torch.version, "hip", hip)
    assert EngineConfig(model_path="/model").attention_backend == expected
    args = engine_parser().parse_args(["--model-path", "/model"])
    assert EngineConfig(**engine_kwargs(args)).attention_backend == expected


@pytest.mark.parametrize(
    ("requested", "available", "expected"),
    [
        ("auto", True, "aiter"),
        ("auto", False, "sdpa"),
        ("sdpa", True, "sdpa"),
        ("aiter", False, None),
    ],
)
def test_rocm_attention_selection(monkeypatch, requested, available, expected):
    from gllm.runtime import model_runner as runner_module
    from gllm.runtime.model_runner import ModelRunner

    def probe():
        if not available:
            raise RuntimeError("AITER probe failed")
        return SimpleNamespace(name="aiter")

    monkeypatch.setattr(torch.version, "hip", "7.17")
    monkeypatch.setattr(
        runner_module, "create_qkv_attention_backend",
        lambda name, *_: SimpleNamespace(name=name),
    )
    runner = ModelRunner.__new__(ModelRunner)
    runner.attention_backend = requested
    runner.disable_cuda_graph = True
    runner.config = SimpleNamespace(
        sleep_mode=False, nnodes=1, disagg_config=None,
    )
    runner.use_mm = runner.use_mla = runner.dspark_enabled = False
    runner.speculative_num_draft_tokens = 0
    runner.kv_cache_dtype = "auto"
    runner.page_size = 16
    runner.model_max_length = 128
    runner.max_running_seqs = 1
    runner.model_loader = SimpleNamespace(
        use_hybrid_state=False, quantization_config=None, config=SimpleNamespace(),
    )
    if requested == "sdpa":
        def probe():
            pytest.fail("Explicit SDPA should not probe AITER")
    monkeypatch.setattr(runner, "_probe_aiter_attention", probe)
    if expected is None:
        with pytest.raises(RuntimeError, match="AITER probe failed"):
            runner.verify_config()
    else:
        runner.verify_config()
        assert runner.attention_backend == expected
        assert runner.model_loader.config.attention_backend == expected

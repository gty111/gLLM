"""Shared factories for the scheduler/cache-pressure test scaffolding.

The fixtures below each return a factory function so tests can keep calling
them with arguments, e.g. ``make_seq(1, 64)``.
gLLM imports stay inside the factory bodies so collecting an unrelated test
module never pays for the runtime stack.
"""
from types import SimpleNamespace

import pytest


def _make_seq(seq_id, num_tokens, output=(999,), output_len=16):
    """A prompt of deterministic token ids waiting to be scheduled."""
    from gllm._worker import Request
    return Request(
        seq_id, list(range(num_tokens)), list(output), output_len=output_len
    )


def _make_mm_runner(uses_mrope, tuple_output):
    """A ModelRunner stub whose embedding table is a known arange weight."""
    import torch

    from gllm.multimodal.step_media import StepMedia
    from gllm.runtime.model_runner import ModelRunner

    runner = ModelRunner.__new__(ModelRunner)
    runner.uses_mrope = uses_mrope
    runner.hidden_size = 4
    runner.input_hidden_states = torch.empty((32, 4))
    # Prefill bound per sequence while an encoder's rows are on the way.
    runner.prefill_limits = {}
    # Media rows live in arena slots of 2 rows (``mm_slots.place`` fills them).
    runner.media = StepMedia(runner)
    runner.media.pool = torch.zeros((16, 2, 8))
    runner.media.rows_per_slot = 2
    runner.speculator = SimpleNamespace(enabled=False)
    runner.encodes, runner.plan_reads = (), {}
    runner.max_num_batched_tokens = 1 << 20
    runner.input_data = SimpleNamespace(tokens=None, mm_step=None)
    weight = torch.arange(128 * 4, dtype=torch.float32).reshape(128, 4)
    calls = []

    def embed(ids, media=None, mask=None):
        mask = torch.zeros_like(ids, dtype=torch.bool) if mask is None else mask
        calls.append(ids.clone())
        value = torch.nn.functional.embedding(ids.masked_fill(mask, 0), weight)
        deepstack = None
        if media is not None:
            rows = torch.cat(media)
            value[mask] = rows[:, :4]
            if rows.shape[1] > 4:
                deepstack = torch.zeros((1, ids.numel(), 4), dtype=value.dtype)
                deepstack[0, mask] = rows[:, 4:]
        return (value, deepstack) if tuple_output else value

    runner.model = SimpleNamespace(
        get_mm_placeholder_token_ids=lambda: [126, 127],
        embed_input_ids=embed,
        _set_deepstack_input_embeds=lambda rows: None,
        config=SimpleNamespace(
            image_token_id=126, video_token_id=127,
            vision_config=SimpleNamespace(spatial_merge_size=1, tokens_per_second=1.0)),
    )
    return runner, weight, calls


@pytest.fixture
def make_seq():
    return _make_seq


@pytest.fixture
def make_mm_runner():
    return _make_mm_runner


# ---- test tiers ----------------------------------------------------------
# ``pytest`` on the whole suite (no paths, or only directories) runs the
# ``core`` tests: fast checks of the engine's main contracts. ``--full``
# runs everything; naming test files or ids runs those in full, and an
# explicit ``-m`` expression wins over both.


def pytest_addoption(parser):
    parser.addoption("--full", action="store_true",
                     help="run every test, not only the core set")
    parser.addoption("--fuzz-seeds", type=int, default=0,
                     help="seeds for test_engine_core_fuzz.py (default: a few, more with --full)")


def pytest_configure(config):
    config.addinivalue_line("markers", "core: part of the default fast test set")


def pytest_collection_modifyitems(config, items):
    import os

    if config.getoption("--full") or config.getoption("-m"):
        return
    if any(os.path.isfile(a.split("::")[0]) for a in config.args):
        return
    keep = [item for item in items if item.get_closest_marker("core")]
    dropped = [item for item in items if not item.get_closest_marker("core")]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = keep

"""Ownership rules for the fused all-reduce + norm wiring.

The invariant these lock in: ``input_layernorm`` all-reduces only when its
*predecessor* left a per-rank partial behind. Keying it off the layer's own
``_fuse_mlp`` instead happens to work when every layer is configured alike and
PP is off, but reduces an already-reduced tensor at every pipeline stage
boundary -- scaling the hidden state by ``tp_size`` with no error raised.
"""

import importlib
import pkgutil
from types import SimpleNamespace

import pytest
import torch

from gllm import models
from gllm.layers.fused_allreduce_norm import link_fused_reduces
from gllm.models import qwen2

pytestmark = pytest.mark.core


def _stack(*deferred):
    return [SimpleNamespace(_fuse_mlp=flag) for flag in deferred]


def test_first_layer_never_owns_the_reduce():
    layers = _stack(True, True, True)
    link_fused_reduces(layers)
    # Layer 0's input is an embedding, or a tensor the previous stage reduced.
    assert layers[0]._fuse_input is False


def test_input_reduce_follows_the_predecessor():
    layers = _stack(True, True, True)
    tail = link_fused_reduces(layers)
    assert [layer._fuse_input for layer in layers] == [False, True, True]
    assert tail is True


def test_heterogeneous_stack_tracks_each_predecessor():
    # qwen3_5 mixes dense and MoE mlps via ``mlp_only_layers``; if one kind
    # cannot defer, only the layer after it must skip the fused path.
    layers = _stack(True, False, True, False)
    tail = link_fused_reduces(layers)
    assert [layer._fuse_input for layer in layers] == [False, True, False, True]
    assert tail is False


def test_no_deferral_anywhere_leaves_every_norm_plain():
    layers = _stack(False, False)
    assert link_fused_reduces(layers) is False
    assert [layer._fuse_input for layer in layers] == [False, False]


def test_empty_stack_reports_no_tail():
    assert link_fused_reduces([]) is False


def test_a_decoder_stack_gives_the_same_result_with_deferred_reduces(monkeypatch):
    """Each rank holds an equal share of what a layer adds, and the reduce sums
    the shares: the final norm must own the last one, and features added
    between layers must be counted once."""
    ranks = 2

    def norm(hidden, residual, _norm, deferred):
        return (ranks * hidden if deferred else hidden) + residual, None

    monkeypatch.setattr(qwen2, "maybe_fused_norm", norm)
    monkeypatch.setattr(qwen2, "is_first_pp_rank", lambda: True)
    monkeypatch.setattr(qwen2, "is_last_pp_rank", lambda: True)

    class Layer:
        def __init__(self, deferred):
            self._fuse_mlp = deferred

        def __call__(self, _input, hidden, residual):
            if residual is None:
                total = hidden
            else:
                total, _ = norm(hidden, residual, None, self._fuse_input)
            share = ranks if self._fuse_mlp else 1
            return (3 * total) / share, total

    def run(deferred):
        model = SimpleNamespace(
            layers=[Layer(deferred) for _ in range(3)], start_layer=0, norm=None
        )
        model._fuse_tail = link_fused_reduces(model.layers)
        deepstack = {f"deepstack_input_embeds_{i}": torch.full((4,), i + 1.0) for i in range(2)}
        return qwen2.Qwen2Model.forward(
            model, None, torch.arange(4.0), deepstack_input_embeds=deepstack
        )

    # ((x*4 + 1)*4 + 2)*4
    assert torch.equal(run(False), torch.arange(4.0) * 64 + 24)
    assert torch.equal(run(True), run(False))


def test_decoders_share_the_forward_that_handles_deferred_reduces():
    """A copy of the loop in a subclass misses the tail reduce silently, as the
    Qwen3-VL decoders did."""
    for module in pkgutil.iter_modules(models.__path__):
        importlib.import_module(f"gllm.models.{module.name}")

    def subclasses(cls):
        for sub in cls.__subclasses__():
            yield sub
            yield from subclasses(sub)

    found = set(subclasses(qwen2.Qwen2Model))
    assert found
    assert [c.__name__ for c in found if "forward" in vars(c)] == []

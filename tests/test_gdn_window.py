"""Speculative windows of the gated delta rule, against an FP64 recurrence."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

from gllm.layers.ops.fla.gdn_window import (
    SINGLE_KERNEL_ROWS,
    WindowRows,
    begin_windows,
    fold_windows,
    gdn_window,
    ring_size,
)
from gllm.layers.ops.mamba.causal_conv1d_triton import (
    causal_conv1d_update,
    causal_conv1d_update_window,
)

T, H, HV, D = 4, 4, 8, 128
SCALE = D ** -0.5
POOL = 40


def _ints(values):
    return torch.as_tensor(values, device="cuda", dtype=torch.int32)


class _Layers:
    """States and windows of ``layers`` layers in scattered slots, and the
    FP64 states they stand for."""

    def __init__(self, rows, layers=1, window=T):
        self.n, self.window, ring = rows, window, ring_size(window)
        self.a_log = torch.randn(HV, device="cuda") * 0.5
        self.dt_bias = torch.randn(HV, device="cuda") - 4
        self.state = torch.randn(layers, POOL, HV, D, D, device="cuda") * 0.01
        self.delta = torch.full((layers, POOL, HV, ring, D), float("nan"), device="cuda")
        self.key = torch.full((layers, POOL, H, ring, D), float("nan"), device="cuda", dtype=torch.bfloat16)
        self.decay = torch.full((layers, POOL, HV, ring), float("nan"), device="cuda")
        self.cursor = torch.full((POOL, 2), 7, device="cuda", dtype=torch.int32)
        self.slots = torch.randperm(POOL, device="cuda")[:rows].int()
        self.windows = torch.randperm(POOL, device="cuda")[:rows].int()
        self.exact = self.state[:, self.slots.long()].double()
        self.accepted = torch.zeros(rows, device="cuda", dtype=torch.int32)

    def rows(self, **kw):
        blank = torch.full_like(self.accepted, 99)
        return WindowRows(self.slots, self.windows, self.accepted, blank, blank.clone(), **kw)

    def inputs(self):
        tokens = self.n * self.window
        # A few more columns than the kernel reads: rows are strided.
        qkv = torch.randn(tokens, (2 * H + HV) * D + 32, device="cuda", dtype=torch.bfloat16)
        a, b = (torch.randn(tokens, HV, device="cuda", dtype=torch.bfloat16) for _ in "ab")
        return qkv, a, b

    def run(self, layer, rows, qkv, a, b, **kw):
        return gdn_window(
            rows, qkv, a, b, self.a_log, self.dt_bias, SCALE,
            self.state[layer], self.delta[layer], self.key[layer], self.decay[layer], **kw)

    def reference(self, layer, qkv, a, b, kept):
        """The FP64 outputs; the exact states move on by ``kept`` tokens."""
        n, T = self.n, self.window
        qkv = qkv.double().view(n, T, -1)
        unit = lambda x: x * (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        share = HV // H
        q = unit(qkv[..., : H * D].reshape(n, T, H, D)).repeat_interleave(share, 2) * SCALE
        k = unit(qkv[..., H * D: 2 * H * D].reshape(n, T, H, D)).repeat_interleave(share, 2)
        v = qkv[..., 2 * H * D: (2 * H + HV) * D].reshape(n, T, HV, D)
        softplus = torch.nn.functional.softplus(a.double() + self.dt_bias.double())
        g = (-self.a_log.double().exp() * softplus).view(n, T, HV)
        beta = b.double().sigmoid().view(n, T, HV)
        s, states, outs = self.exact[layer], [self.exact[layer]], []
        for t in range(T):
            s = s * g[:, t].exp()[..., None, None]
            d = beta[:, t, :, None] * (v[:, t] - torch.einsum("nhvk,nhk->nhv", s, k[:, t]))
            s = s + d[..., None] * k[:, t, :, None, :]
            outs.append(torch.einsum("nhvk,nhk->nhv", s, q[:, t]))
            states.append(s)
        self.exact[layer] = torch.stack(states, 1)[torch.arange(n), kept.long()]
        return torch.stack(outs, 1).reshape(n * T, HV, D)


@pytest.mark.parametrize("window", [2, 3, 4, 8])
@pytest.mark.parametrize("rows", [1, SINGLE_KERNEL_ROWS, SINGLE_KERNEL_ROWS + 1, 24])
@torch.inference_mode()
def test_windows_follow_the_exact_recurrence(rows, window):
    torch.manual_seed(rows + window)
    layers = _Layers(rows, layers=2, window=window)
    for step in range(40):
        kept = torch.randint(1, window + 1, (rows,), device="cuda", dtype=torch.int32)
        batch = layers.rows()
        begin_windows(batch, layers.cursor, window, ring_size(window))
        for layer in range(2):
            x = layers.inputs()
            out = layers.run(layer, batch, *x)
            expected = layers.reference(layer, *x, kept)
            assert (out.double() - expected).abs().max() < 2e-3, step
        layers.accepted = kept

    # Leaving speculation applies what is live in every layer.
    fold_windows(
        layers.slots, layers.windows, layers.accepted, layers.cursor,
        layers.state, layers.delta, layers.key, layers.decay)
    error = (layers.state[:, layers.slots.long()].double() - layers.exact).abs().max()
    assert error < 1e-5
    # And a request coming back starts from that state with an empty ring.
    layers.accepted = torch.zeros_like(layers.accepted)
    batch = layers.rows()
    begin_windows(batch, layers.cursor, window, ring_size(window))
    x = layers.inputs()
    out = layers.run(0, batch, *x)
    kept = torch.ones_like(layers.accepted)
    assert (out.double() - layers.reference(0, *x, kept)).abs().max() < 2e-3


@torch.inference_mode()
def test_rows_that_join_and_change_kernel_keep_their_states():
    """Batch sizes on both sides of the single kernel's limit share rings."""
    torch.manual_seed(3)
    full = SINGLE_KERNEL_ROWS + 3
    layers = _Layers(full)
    slots, windows, exact = layers.slots, layers.windows, layers.exact
    accepted = layers.accepted
    for step in range(30):
        n = [full, 2, SINGLE_KERNEL_ROWS][step % 3]
        layers.n = n
        layers.slots, layers.windows, layers.accepted = slots[:n], windows[:n], accepted[:n]
        layers.exact = exact[:, :n].clone()
        kept = torch.randint(1, T + 1, (n,), device="cuda", dtype=torch.int32)
        batch = layers.rows()
        begin_windows(batch, layers.cursor, T, ring_size(T))
        x = layers.inputs()
        out = layers.run(0, batch, *x)
        assert (out.double() - layers.reference(0, *x, kept)).abs().max() < 2e-3
        exact[:, :n] = layers.exact
        accepted[:n] = kept


@pytest.mark.parametrize("rows", [SINGLE_KERNEL_ROWS, 12])
@torch.inference_mode()
def test_row_count_leaves_the_other_rows_alone(rows):
    torch.manual_seed(5)
    layers, live = _Layers(rows), rows - 1
    for _ in range(6):
        batch = layers.rows(row_count=_ints([live]))
        idle = lambda: [
            t[int(slot)].clone().nan_to_num(5.0) for t, slot in (
                (layers.state[0], layers.slots[live]), (layers.delta[0], layers.windows[live]),
                (layers.key[0], layers.windows[live]), (layers.decay[0], layers.windows[live]),
                (layers.cursor, layers.windows[live]))]
        before = idle()
        begin_windows(batch, layers.cursor, T, ring_size(T))
        x = layers.inputs()
        out = torch.full((rows * T, HV, D), 7.0, device="cuda", dtype=torch.bfloat16)
        assert layers.run(0, batch, *x, out=out) is out
        kept = torch.full_like(layers.accepted, T)
        expected = layers.reference(0, *x, kept)
        assert (out[: live * T].double() - expected[: live * T]).abs().max() < 2e-3
        assert bool((out[live * T:] == 7.0).all())
        for x, y in zip(before, idle()):
            assert torch.equal(x, y)
        layers.accepted = kept


@torch.inference_mode()
def test_conv_window_continues_from_the_last_accepted_token():
    torch.manual_seed(6)
    rows, live, dim = 6, 5, 640
    weight = torch.randn(dim, 4, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(POOL, dim, 3, device="cuda", dtype=torch.bfloat16)
    windows = torch.randn(POOL, T, dim, 3, device="cuda", dtype=torch.bfloat16)
    slots, held = (torch.randperm(POOL, device="cuda")[:rows].int() for _ in "ab")
    accepted = _ints([0, 1, 2, 3, 4, 2])
    x = torch.randn(rows, dim, T, device="cuda", dtype=torch.bfloat16)

    # The same tokens one at a time, on a rolling history.
    rolling = torch.stack([
        windows[w, n - 1] if n else state[s]
        for s, w, n in zip(slots.tolist(), held.tolist(), accepted.tolist())])
    order = _ints(range(rows))
    outs, after = [], []
    for t in range(T):
        outs.append(causal_conv1d_update(x[..., t], rolling, weight, order))
        after.append(rolling.clone())
    expected_state, expected_windows = state.clone(), windows.clone()
    expected_windows[held[:live].long()] = torch.stack(after, 1)[:live]

    batch = WindowRows(slots, held, accepted, accepted, accepted, row_count=_ints([live]))
    out = causal_conv1d_update_window(x, state, windows, weight, batch)
    assert torch.equal(out[:live], torch.stack(outs, 2)[:live])
    assert torch.equal(state, expected_state)
    assert torch.equal(windows, expected_windows)

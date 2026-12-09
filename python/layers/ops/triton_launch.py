"""Cheaper host-side launches for Triton kernels on eager hot paths.

``kernel[grid](...)`` spends most of its host time outside the binder: it
rebuilds the compile-cache key (including ``str(options)``), resolves the
device and stream and canonicalizes the grid on every call.  Eager forward
segments launch hundreds of small kernels per step, so that overhead is
exposed directly on the GPU timeline.

``launcher(fn)`` keeps Triton's own binder, so every call is specialized
exactly as Triton would specialize it (argument dtypes, pointer alignment,
integer divisibility, constexpr values), and caches the compiled kernel under
that specialization.  A hit goes straight to the compiled launcher.  Callers
pass every kernel parameter, positionally or by name; launch options such as
``num_warps`` must be the same at every call of one launcher.
"""

from triton import knobs
from triton.runtime import driver
from triton.runtime.jit import JITFunction


class _Launcher:
    __slots__ = ("_fn", "_kernels", "_binders")

    def __init__(self, fn):
        if not isinstance(fn, JITFunction):
            raise TypeError(f"launcher() needs a plain @triton.jit kernel, got {type(fn).__name__}")
        self._fn = fn
        self._kernels = {}
        self._binders = {}

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self._launch(grid, args, kwargs)

    def _launch(self, grid, args, kwargs):
        hooks = knobs.runtime.launch_enter_hook
        if hooks is not None and getattr(hooks, "calls", True):
            # Installed launch hooks consume per-launch metadata the fast path
            # skips. (Recent Triton keeps an empty hook chain by default.)
            return self._fn[grid](*args, **kwargs)
        device = driver.active.get_current_device()
        binder = self._binders.get(device)
        if binder is None:
            binder = self._binders[device] = self._fn.device_caches[device][4]
        bound, specialization, _ = binder(*args, **kwargs)
        # A call site sees few specializations; comparing lists is far cheaper
        # than hashing one (tuples do not cache their hash).
        kernels = self._kernels.get(device)
        if kernels is None:
            kernels = self._kernels[device] = []
        for seen, kernel in kernels:
            if seen == specialization:
                break
        else:
            # Compile (or fetch from Triton's own cache) and launch normally.
            kernel = self._fn[grid](*args, **kwargs)
            kernels.append((specialization, kernel))
            return kernel
        grid_1 = grid[1] if len(grid) > 1 else 1
        grid_2 = grid[2] if len(grid) > 2 else 1
        kernel.run(
            grid[0], grid_1, grid_2,
            driver.active.get_current_stream(device),
            kernel.function, kernel.packed_metadata, None, None, None,
            *bound.values(),
        )
        return kernel


    def bound(self, grid, *args, **kwargs):
        """Launch now and return a callable that repeats this exact launch
        (same grid and arguments; tensors are passed by address) on the
        then-current stream, skipping the binder."""
        kernel = self._launch(grid, args, kwargs)
        hooks = knobs.runtime.launch_enter_hook
        if hooks is not None and getattr(hooks, "calls", True):
            return lambda: self._fn[grid](*args, **kwargs)
        device = driver.active.get_current_device()
        values = tuple(self._binders[device](*args, **kwargs)[0].values())
        grid_0 = grid[0]
        grid_1 = grid[1] if len(grid) > 1 else 1
        grid_2 = grid[2] if len(grid) > 2 else 1
        run, function, metadata = kernel.run, kernel.function, kernel.packed_metadata
        get_stream = driver.active.get_current_stream

        def launch():
            run(grid_0, grid_1, grid_2, get_stream(device), function, metadata,
                None, None, None, *values)
        return launch


def launcher(fn) -> _Launcher:
    """Wrap a ``@triton.jit`` kernel for cached launches (see module doc)."""
    return _Launcher(fn)

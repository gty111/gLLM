"""Per-request prompt-cache usage the core reports with a request's first
token: prompt tokens served from the prefix cache, and complete prompt pages
newly written to it."""
import pytest

from engine_core_sim import PAGE_SIZE, RustDriver, Spec, run
from gllm.distributed.wire import decode_output


class _Packages:
    """Forward to the core, reading its outputs as front-end messages."""

    def __init__(self, core):
        self._core = core
        self.usage = {}

    def __getattr__(self, name):
        return getattr(self._core, name)

    def take_outputs(self):
        outs = []
        for data, _ in self._core.take_output_packages():
            msg = decode_output(data)
            for sid, cache in msg.prompt_cache.items():
                assert sid not in self.usage, "prompt cache usage sent twice"
                assert sid in msg.act_schedule_ids, "usage without the first token"
                self.usage[sid] = tuple(cache)
            tokens = [t if isinstance(t, list) else [t] for t in msg.next_tokens]
            outs.append((msg.act_schedule_ids, tokens, msg.free_ids, list(msg.request_errors.items())))
        return outs


def _drive(prefix, spec_k=0):
    driver = RustDriver(pages=64, prefix=prefix, method="chunked_prefill", spec_k=spec_k)
    driver.core = _Packages(driver.core)
    prompt = list(range(3, 3 + 3 * PAGE_SIZE + 5))
    # The second request arrives after the first has filled the cache; the
    # third shares only the first page.
    specs = [Spec(1, prompt, 4, 0), Spec(2, prompt, 4, 40),
             Spec(3, prompt[:PAGE_SIZE] + [7] * (2 * PAGE_SIZE), 4, 80)]
    run(driver, specs)
    return driver.core.usage


@pytest.mark.parametrize("spec_k", [0, 3])
def test_prefix_hits_and_writes_are_reported_once(spec_k):
    usage = _drive(True, spec_k)
    assert usage[1] == (0, 3 * PAGE_SIZE)
    assert usage[2] == (3 * PAGE_SIZE, 0)
    assert usage[3] == (PAGE_SIZE, 2 * PAGE_SIZE)


def test_no_usage_without_a_prefix_cache():
    assert _drive(False) == {}

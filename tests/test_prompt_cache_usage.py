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
        self.prompts = {}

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
            for sid, prompt in msg.prompts.items():
                assert sid not in self.prompts, "prompt sent twice"
                assert sid in msg.act_schedule_ids, "prompt without the first token"
                self.prompts[sid] = prompt
            tokens = [t if isinstance(t, list) else [t] for t in msg.next_tokens]
            outs.append((msg.act_schedule_ids, tokens, msg.free_ids, list(msg.request_errors.items())))
        return outs


def _drive(prefix, spec_k=0, report_prompts=()):
    driver = RustDriver(pages=64, prefix=prefix, method="chunked_prefill", spec_k=spec_k)
    driver.report_prompts = set(report_prompts)
    driver.core = _Packages(driver.core)
    prompt = list(range(3, 3 + 3 * PAGE_SIZE + 5))
    # The second request arrives after the first has filled the cache; the
    # third shares only the first page.
    specs = [Spec(1, prompt, 4, 0), Spec(2, prompt, 4, 40),
             Spec(3, prompt[:PAGE_SIZE] + [7] * (2 * PAGE_SIZE), 4, 80)]
    run(driver, specs)
    return driver.core.usage, driver.core.prompts, specs


@pytest.mark.parametrize("spec_k", [0, 3])
def test_prefix_hits_and_writes_are_reported_once(spec_k):
    usage, _, _ = _drive(True, spec_k)
    assert usage[1] == (0, 3 * PAGE_SIZE)
    assert usage[2] == (3 * PAGE_SIZE, 0)
    assert usage[3] == (PAGE_SIZE, 2 * PAGE_SIZE)


def test_no_usage_without_a_prefix_cache():
    assert _drive(False)[0] == {}


@pytest.mark.parametrize("spec_k", [0, 3])
def test_expanded_prompts_are_sent_back_once(spec_k):
    # Only a request the front end submitted unexpanded reports its prompt.
    _, prompts, specs = _drive(True, spec_k, report_prompts={1, 3})
    assert prompts == {s.seq_id: s.prompt for s in specs if s.seq_id in (1, 3)}

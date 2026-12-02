"""Cancellation under overlap must retire a request exactly once.

A chunked prefill leaves one request object per scheduled chunk. Aborting
while one chunk is in flight and the next is prefetched used to retire a
stale copy: the live copy kept generating and later released the same pages
again.
"""
import pytest

from engine_core_sim import PyDriver, oracle, run, workload


@pytest.mark.parametrize("method", ["chunked_prefill", "split_pd", "token_throttling"])
@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("pages,seed", [(400, 11), (40, 12), (24, 13)])
def test_aborts_return_every_page_once(method, prefix, pages, seed):
    specs = workload(seed, abort_rate=0.4)
    driver = PyDriver(pages=pages, prefix=prefix, method=method)
    trace = run(driver, specs)
    for spec in specs:
        if spec.seq_id in trace.errors:
            continue
        got = trace.outputs.get(spec.seq_id, [])
        want = oracle(spec.prompt, spec.output_len)
        assert got == (want[:len(got)] if spec.abort is not None else want), spec.seq_id
    assert trace.finished == {s.seq_id for s in specs}
    assert driver.num_free_pages() == pages

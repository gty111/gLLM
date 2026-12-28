"""The Rust engine core on random configurations and workloads.

The replay tests pin the core to recorded traces on a fixed grid. Here each
seed draws its own configuration (schedule method, speculation, pipeline
depth, recurrent state, prefix cache, cache size, batch limits) and workload
(aborts, later turns, repeated prompts, images arriving late), with no
reference trace. Every tick the core's structural invariants must hold
(``EngineCore.check``); at the end every request must have finished with a
prefix of its greedy oracle (all of it unless aborted or rejected) and every
page must be free again.

``--fuzz-seeds N`` runs seeds ``0..N``; by default the core set runs a few
and ``--full`` runs a few hundred.
"""
import random

import pytest

from engine_core_sim import (
    RustDriver, followup_workload, mm_workload, oracle, repeat_workload, run, workload,
)

METHODS = ["chunked_prefill", "split_pd", "token_throttling"]
SPEC = [(0, 0), (3, 0), (2, 3), (1, 0)]
CORE_SEEDS = 6
FULL_SEEDS = 300


def config(seed):
    """Driver arguments and a workload for one seed."""
    rng = random.Random(seed)
    pp = rng.choice([1, 1, 1, 2, 3])
    spec = (0, 0) if pp > 1 else rng.choice(SPEC)
    kw = dict(method=rng.choice(METHODS), pp=pp, spec_k=spec[0], spec_max_batch=spec[1],
              prefix=rng.random() < 0.6, pages=rng.choice([10, 12, 16, 24, 40, 400]),
              maxd=rng.choice([1, 2, 4, 8, 16]), maxp=rng.choice([16, 32, 64, 128]))
    if pp > 1:
        # Drawn apart so the other seeds keep their configurations.
        kw["spec_k"], kw["spec_max_batch"] = random.Random(~seed).choice(SPEC)
    if rng.random() < 0.5:
        kw["state"] = rng.choice([1, 2])
        if rng.random() < 0.2:
            kw["state_kind"] = "compressor"
        elif kw["prefix"] and rng.random() < 0.3:
            kw.update(state=4, snapshot_alignment=8, maxp=128)
    kind = rng.choice(["plain", "heavy", "aborts", "followup", "repeat", "mm"])
    if kind in ("followup", "repeat"):
        kw["prefix"] = True
    s = rng.randrange(1 << 30)
    specs = {
        "plain": lambda: workload(s),
        "heavy": lambda: workload(s, num_requests=16, max_prompt=140, max_output=60),
        "aborts": lambda: workload(s, abort_rate=0.4),
        "followup": lambda: followup_workload(s),
        "repeat": lambda: repeat_workload(s),
        "mm": lambda: mm_workload(s, disagg_rate=rng.choice([0.0, 0.5])),
    }[kind]()
    if kind == "mm":
        # Drawn apart so the other seeds keep their configurations. With
        # late images an outside encoder fills the items.
        kw["mm_rows_per_slot"] = random.Random(~seed).choice([None, 4, 8, 16])
        kw["remote_media"] = any(spec.gates for spec in specs)
    return kw, specs


def pytest_generate_tests(metafunc):
    if "seed" not in metafunc.fixturenames:
        return
    opt = metafunc.config.getoption
    n = opt("--fuzz-seeds") or (FULL_SEEDS if opt("--full") else CORE_SEEDS)
    metafunc.parametrize("seed", [
        pytest.param(i, marks=[pytest.mark.core] if i < CORE_SEEDS else []) for i in range(n)
    ])


def test_random_configuration(seed):
    kw, specs = config(seed)
    free = RustDriver(**kw).num_free_pages()
    driver = RustDriver(**kw)
    trace = run(driver, specs)
    assert trace.finished == {s.seq_id for s in specs}, kw
    for spec in specs:
        if spec.seq_id in trace.errors:
            continue
        got = trace.outputs.get(spec.seq_id, [])
        want = oracle(spec.model_prompt, spec.output_len)
        if spec.abort is not None:
            assert got == want[:len(got)], (kw, spec.seq_id)
        else:
            assert got == want, (kw, spec.seq_id)
    assert driver.num_free_pages() == free, kw


@pytest.mark.core
@pytest.mark.parametrize("pp", [2, 3])
@pytest.mark.parametrize("state", [None, 2])
def test_pipeline_speculates(pp, state):
    """A pipeline verifies the drafts its last stage returned: fewer steps
    for the same tokens, with requests that report logprobs beside them."""
    specs = workload(5, num_requests=12, max_prompt=40, max_output=60)
    launched = {}
    for k in (0, 3):
        driver = RustDriver(pages=400, prefix=False, method="token_throttling", pp=pp,
                            spec_k=k, state=state, logprobs=[specs[0].seq_id])
        trace = run(driver, specs)
        for spec in specs:
            assert trace.outputs[spec.seq_id] == oracle(spec.model_prompt, spec.output_len)
        launched[k] = len(trace.plans)
        assert (driver.spec_steps > 0) == (k > 0)
    assert launched[3] < launched[0]

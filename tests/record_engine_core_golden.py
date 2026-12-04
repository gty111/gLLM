"""Record the replay tests' reference traces (``engine_core_golden.json.gz``).

usage: PYTHONPATH=tests python tests/record_engine_core_golden.py [driver]

Runs every replay test that compares against a reference with ``driver``
(``rust`` by default, or ``python`` while the Python scheduler existed)
recording its trace, then checks the core against what was recorded. Record
again only when a change to the core's steps is intended, and review the
replay diff that motivated it.
"""
import sys
from pathlib import Path

import pytest

import engine_core_sim as sim

TESTS = Path(__file__).with_name("test_engine_core_replay.py")


def main() -> int:
    driver = sys.argv[1] if len(sys.argv) > 1 else "rust"
    sim.RECORD = {"rust": sim.RustDriver, "python": getattr(sim, "PyDriver", None)}[driver]
    if sim.RECORD is None:
        raise SystemExit(f"no {driver} driver")
    code = pytest.main(["-q", "-p", "no:cacheprovider", str(TESTS)])
    if code != 0:
        return int(code)
    print(f"recorded {sim.save_reference()} traces in {sim.GOLDEN}")
    sim.RECORD = None
    sim._golden = None
    return int(pytest.main(["-q", "-p", "no:cacheprovider", str(TESTS)]))


if __name__ == "__main__":
    sys.exit(main())

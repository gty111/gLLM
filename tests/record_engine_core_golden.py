"""Record the replay tests' reference traces (``engine_core_golden.json.gz``).

usage: PYTHONPATH=tests python tests/record_engine_core_golden.py

The traces were first recorded from the Python scheduler the core replaced.
Running this records them again from the core itself, which blesses its
current steps: do it only for an intended change in scheduling, after
reviewing the replay failures that motivated it.
"""
import sys
from pathlib import Path

import pytest

import engine_core_sim as sim

TESTS = Path(__file__).with_name("test_engine_core_replay.py")


def main() -> int:
    sim.RECORD = sim.RustDriver
    code = pytest.main(["-q", "-p", "no:cacheprovider", str(TESTS)])
    if code != 0:
        return int(code)
    print(f"recorded {sim.save_reference()} traces in {sim.GOLDEN}")
    sim.RECORD = None
    sim._golden = None
    return int(pytest.main(["-q", "-p", "no:cacheprovider", str(TESTS)]))


if __name__ == "__main__":
    sys.exit(main())

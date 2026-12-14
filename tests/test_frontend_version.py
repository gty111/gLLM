import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.core

ROOT = Path(__file__).resolve().parents[1]


def test_rust_crates_report_the_package_version():
    setup = re.search(r'version="([^"]+)"', (ROOT / "setup.py").read_text())[1]
    workspace = (ROOT / "rust/Cargo.toml").read_text()
    assert re.search(r'^version = "([^"]+)"', workspace, re.M)[1] == setup
    for crate in ("frontend", "engine_core"):
        assert "version.workspace = true" in (ROOT / f"rust/{crate}/Cargo.toml").read_text()

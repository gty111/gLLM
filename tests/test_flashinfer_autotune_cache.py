"""The autotune cache path follows the environment FlashInfer checks."""
import pytest

pytestmark = pytest.mark.core

autotuner = pytest.importorskip("flashinfer.autotuner")

from gllm.runtime import flashinfer_autotune as fa  # noqa: E402


def test_path_changes_with_every_field_flashinfer_compares(monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text("{}")
    env = {"flashinfer_version": "1", "cudnn_version": "92000", "gpu": "x"}
    monkeypatch.setattr(fa, "_environment", lambda: dict(env))

    def path(**changed):
        monkeypatch.setattr(fa, "_environment", lambda: {**env, **changed})
        return fa._cache_path(str(tmp_path), 0, 1, 8192)

    paths = {path(), path(cudnn_version="92400"), path(flashinfer_version="2"), path(gpu="y")}
    assert len(paths) == 4 and path() == path()


def test_environment_is_what_flashinfer_records():
    """Pins the private helper: without it a library upgrade would again leave
    a stale file that every start tunes past."""
    recorded = fa._environment()
    assert {"flashinfer_version", "cudnn_version", "cublas_version", "gpu"} <= set(recorded)

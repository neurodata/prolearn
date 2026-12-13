"""Each language model's worker folder holds a locked environment, and its
worker script finds the models it imports, as on the cluster."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
from _helpers import ROOT


@pytest.mark.parametrize(
    ("folder", "vllm"), [("astra", False), ("qwen", True), ("gemma", True)]
)
def test_worker_environment_is_locked(folder: str, vllm: bool) -> None:
    """The lock file and worker are committed beside the project, and a vLLM
    worker pins the vLLM version, for Linux only."""
    path = ROOT / "baselines" / folder
    assert (path / "uv.lock").is_file()
    assert os.access(path / "worker.py", os.R_OK)
    if vllm:
        text = (path / "pyproject.toml").read_text()
        assert '"vllm==0.34.0"' in text
        assert "environments = [\"sys_platform == 'linux'\"]" in text


@pytest.mark.slow
@pytest.mark.parametrize(
    ("folder", "name"), [("qwen", "QwenModel"), ("gemma", "GemmaModel")]
)
def test_the_worker_imports_its_models(folder: str, name: str) -> None:
    """The worker script finds the models it imports in their own folders, as
    on the cluster, with only the worker package on the path."""
    worker = ROOT / "baselines" / folder / "worker.py"
    code = (
        "import runpy, sys; "
        f"names = runpy.run_path({str(worker)!r}, run_name='check'); "
        f"sys.stderr.write(names[{name!r}].__name__)"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "baselines" / "worker")},
        cwd=ROOT / "baselines" / folder,
    )
    assert done.stderr.strip().endswith(name)

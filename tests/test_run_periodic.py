"""Tests for the progress writers that experiments/run_periodic.py loads."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script() -> ModuleType:
    """The run script, imported from its file."""
    spec = importlib.util.spec_from_file_location(
        "run_periodic", ROOT / "experiments" / "run_periodic.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Writer:
    """Records what happens to it, as a progress writer."""

    def __init__(self, log: list[tuple[str, str]], name: str, **meta: Any) -> None:
        self.log, self.name, self.meta = log, name, meta
        log.append(("made", name))

    def __enter__(self) -> Any:
        """Start the run, and return its callback."""
        self.log.append(("entered", self.name))

        def callback(update: dict[str, Any]) -> None:
            self.log.append(("update", self.name))

        return callback

    def __exit__(self, kind: Any, error: Any, trace: Any) -> None:
        """End the run, noting how."""
        ended = "ok" if kind is None else kind.__name__
        self.log.append((ended, self.name))


def run_main(
    script: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fail_at: int | None = None,
) -> list[tuple[str, str]]:
    """Run main with every arm faked, and return the writers' events."""
    log: list[tuple[str, str]] = []
    calls = {"n": 0}

    def fake_run(setting: Any, slug: str, seed: int, git: Any, callback: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == fail_at:
            raise RuntimeError("diverged")
        callback({"step": 0})
        return {"algorithm": slug, "seed": seed}

    monkeypatch.setattr(script, "run", fake_run)

    def write_result(path: Path, result: Any) -> str:
        return str(path)

    def load_writer(spec: str) -> Any:
        def make(name: str, **meta: Any) -> Writer:
            return Writer(log, name, **meta)

        return make

    monkeypatch.setattr(script, "write_result", write_result)
    monkeypatch.setattr(script, "load_writer", load_writer)
    monkeypatch.setattr(script, "SEEDS", range(2))
    argv = ["run_periodic.py", "periodic-poisson", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*argv, "--progress", "any:writer"])
    if fail_at is None:
        script.main()
    else:
        with pytest.raises(RuntimeError, match="diverged"):
            script.main()
    return log


def test_load_writer(script: ModuleType) -> None:
    """MODULE:FUNCTION imports the function, and other forms are refused."""
    assert script.load_writer("json:dumps") is __import__("json").dumps
    for bad in ("json", ":dumps", "json:"):
        with pytest.raises(ValueError, match="MODULE:FUNCTION"):
            script.load_writer(bad)
    with pytest.raises(AttributeError):
        script.load_writer("json:nothing_here")


def test_writers_are_made_first_and_each_wraps_its_run(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every writer is made before any run, and each run enters its own."""
    log = run_main(script, monkeypatch, tmp_path)
    n_runs = len(script.SETTINGS["periodic-poisson"]["arms"]) * 2
    made = [name for event, name in log[:n_runs] if event == "made"]
    assert len(made) == n_runs
    assert made[0] == "periodic-poisson-batch-mlp-harmonic-seed0"
    for name in made:
        assert [e for e, n in log[n_runs:] if n == name] == ["entered", "update", "ok"]


def test_a_failed_run_leaves_later_runs_interrupted(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The failing run's writer sees the error, and the unstarted runs are
    left as interrupted, so none stays waiting."""
    log = run_main(script, monkeypatch, tmp_path, fail_at=2)
    ends = {
        name: event for event, name in log if event not in ("made", "entered", "update")
    }
    names = [name for event, name in log if event == "made"]
    assert ends[names[0]] == "ok"
    assert ends[names[1]] == "RuntimeError"
    assert all(ends[name] == "KeyboardInterrupt" for name in names[2:])

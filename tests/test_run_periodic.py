"""Tests for the progress writers that experiments/run_periodic.py loads."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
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
    n_runs = len(script.ARMS) * 2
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


def test_arms_start_a_file_when_there_is_none(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With --arms and no file yet, the runs start a new file for the setting,
    which records one sample per step for periodic-single."""
    written: dict[str, Any] = {}

    def fake_run(setting: Any, slug: str, seed: int, git: Any, callback: Any) -> Any:
        return {"algorithm": script.ARMS[slug][0], "seed": seed}

    def write_result(path: Path, result: Any) -> str:
        written.update(path=path, result=result)
        return str(path)

    monkeypatch.setattr(script, "run", fake_run)
    monkeypatch.setattr(script, "write_result", write_result)
    monkeypatch.setattr(script, "SEEDS", range(2))
    argv = ["run_periodic.py", "periodic-single", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*argv, "--arms", "batch-mlp,online-mlp"])
    script.main()
    result = written["result"]
    assert written["path"] == tmp_path / "periodic-single.json"
    assert result["setting"]["name"] == "periodic-single"
    assert result["setting"]["params"] == {
        "n_steps": 500,
        "period": 10,
        "samples_per_step": 1,
    }
    algorithms = [(run["algorithm"], run["seed"]) for run in result["runs"]]
    assert algorithms == [("MLP", 0), ("MLP", 1), ("OMLP", 0), ("OMLP", 1)]


def test_periodic_single_has_one_sample_per_step(script: ModuleType) -> None:
    """Each of the T + H steps of a periodic-single stream holds one sample,
    and each continuation of H steps holds H."""
    setting = script.SETTINGS["periodic-single"]
    _, _, t, futures = script.split_stream(setting, seed=0)
    assert np.array_equal(t, np.arange(1, setting["n_steps"] + 1))
    grid = script.checkpoints(setting)
    assert len(futures["t"]) == len(grid) * script.N_FUTURES * script.HORIZON
    for c in grid:
        for k in (0, script.N_FUTURES - 1):
            mask = (futures["checkpoint"] == c) & (futures["future"] == k)
            assert np.array_equal(
                futures["t"][mask], np.arange(c + 1, c + script.HORIZON + 1)
            )

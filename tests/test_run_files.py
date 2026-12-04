"""Tests for the run files the experiment scripts write for a results clone."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import run_files
from run_files import (
    RunFiles,
    export_result,
    finished,
    read_runs,
    read_status,
    shown,
    step_name,
    write_status,
)

from prolearn.results import _rounded

ROOT = Path(__file__).resolve().parents[1]
TINY = {
    "generator": None,  # set from the script
    "params": {"period": 10},
    "n_steps": 20,
    "samples_per_step": 1,
    "horizon": 5,
}
HEADER = {
    "setting": {"name": "tiny", "params": {"n_steps": 20}},
    "reference": {"bayes": {"value": 0.0}, "chance": {"value": 0.5}},
    "resources": {"git": {"sha": "a", "dirty": False}},
}
GIT = {"sha": "a", "dirty": False}


@pytest.fixture(scope="module")
def script() -> ModuleType:
    """The run script, imported from its file."""
    spec = importlib.util.spec_from_file_location(
        "run_settings", ROOT / "experiments" / "run_settings.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_settings"] = module
    spec.loader.exec_module(module)
    return module


class Stop(Exception):
    """Stands for a crash after a checkpoint is written."""


def stop_after(n: int) -> Any:
    """An on_checkpoint that raises once the run has n checkpoints."""

    def check(partial: dict[str, Any]) -> None:
        if len(partial["series"]) == n:
            raise Stop("stopped")

    return check


def test_step_names_have_eight_digits() -> None:
    """Step files sort by checkpoint, as the run folders' do."""
    assert step_name(250) == "step-00000250.json"


def test_a_run_reads_back_as_its_result_file_entry(
    script: ModuleType, tmp_path: Path
) -> None:
    """The files of a finished run hold its entry, rounded as a result file
    rounds it, with the extra fields, and the header of the setting."""
    setting = {**TINY, "generator": script.make_periodic}
    extra = {"environment": {"torch_threads": 1}}
    files = RunFiles(tmp_path, HEADER, "batch-gbt", 0, extra=extra)
    run = script.run(setting, "batch-gbt", 0, GIT, files=files)
    folder = tmp_path / "runs" / "tiny" / "batch-gbt" / "seed0"
    assert files.path == folder
    assert finished(folder)
    assert len(list(folder.glob("step-*.json"))) == len(run["checkpoints"])
    result = read_runs(tmp_path, "tiny")
    assert result["runs"] == [_rounded({**run, **extra})]
    assert result["setting"] == HEADER["setting"]
    assert result["resources"] == HEADER["resources"]


def test_a_crash_leaves_its_checkpoints_and_a_failure(
    script: ModuleType, tmp_path: Path
) -> None:
    """A run that raises keeps the checkpoints it wrote, names the error, and
    is not finished, so a reader leaves it out unless asked."""
    setting = {**TINY, "generator": script.make_periodic}
    files = RunFiles(tmp_path, HEADER, "batch-gbt", 0)
    with pytest.raises(Stop):
        script.run(
            setting, "batch-gbt", 0, GIT, on_checkpoint=stop_after(3), files=files
        )
    assert len(list(files.path.glob("step-*.json"))) == 3
    failure = json.loads((files.path / "failed.json").read_text())
    assert failure["error"] == "Stop: stopped"
    assert "host" in failure
    assert not finished(files.path)
    assert read_runs(tmp_path, "tiny")["runs"] == []
    partial = read_runs(tmp_path, "tiny", only_finished=False)["runs"]
    assert [len(run["series"]) for run in partial] == [3]


def test_a_resumed_run_keeps_its_checkpoints_and_clears_the_failure(
    script: ModuleType, tmp_path: Path
) -> None:
    """A run that resumes from its run folder writes the checkpoints it
    resumes from again, and ends finished, without the earlier failure."""
    setting = {**TINY, "generator": script.make_periodic}
    folder = tmp_path / "checkpoints"
    with pytest.raises(Stop):
        script.run(
            setting, "batch-gbt", 0, GIT,
            on_checkpoint=stop_after(4), folder=folder,
            files=RunFiles(tmp_path, HEADER, "batch-gbt", 0),
        )  # fmt: skip
    files = RunFiles(tmp_path, HEADER, "batch-gbt", 0)
    run = script.run(setting, "batch-gbt", 0, GIT, folder=folder, files=files)
    assert finished(files.path)
    assert not (files.path / "failed.json").exists()
    assert len(read_runs(tmp_path, "tiny")["runs"][0]["series"]) == len(
        run["checkpoints"]
    )


def test_a_rerun_replaces_the_run_before_it(tmp_path: Path) -> None:
    """Starting a run clears its folder, so nothing of the earlier run stays."""
    files = RunFiles(tmp_path, HEADER, "arm", 1)
    files.start({"checkpoints": [0, 10, 20], "seed": 1}, [])
    for t in (0, 10, 20):
        files.checkpoint({"t": t, "prospective_risk": 0.123456789})
    assert finished(files.path)
    stored = json.loads((files.path / step_name(10)).read_text())
    assert stored["prospective_risk"] == pytest.approx(0.1235)
    again = RunFiles(tmp_path, HEADER, "arm", 1)
    again.start({"checkpoints": [0, 10, 20], "seed": 1}, [{"t": 0}])
    assert sorted(p.name for p in files.path.iterdir()) == [
        "run.json",
        step_name(0),
    ]
    assert not finished(files.path)


def test_a_folder_without_its_entry_is_not_a_run(tmp_path: Path) -> None:
    """A folder with no run.json is not finished, and a setting with no runs
    reads as no runs."""
    assert not finished(tmp_path)
    assert read_runs(tmp_path, "none") == {"schema_version": 2, "runs": []}


def test_export_gives_each_run_its_files(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With --export, each run gets the files of its arm and seed in the
    clone, with the setting's header and the run's environment. Without it,
    runs get none."""
    seen: dict[tuple[str, int], Any] = {}

    def fake_run(
        setting: Any, slug: str, seed: int, git: Any, callback: Any, **kwargs: Any
    ) -> Any:
        seen[slug, seed] = kwargs["files"]
        return {"algorithm": slug, "seed": seed}

    monkeypatch.setattr(script, "run", fake_run)

    def add_runs(path: Path, *args: Any, **kwargs: Any) -> str:
        return str(path)

    monkeypatch.setattr(script, "add_runs", add_runs)
    monkeypatch.setattr(script, "SEEDS", range(1))
    for env in ("PROLEARN_PROGRESS", "PROLEARN_LIVE", "PROLEARN_RUNS"):
        monkeypatch.delenv(env, raising=False)
    argv = ["run_settings.py", "periodic-single", str(tmp_path / "out")]
    clone = tmp_path / "clone"
    monkeypatch.setattr(
        sys, "argv", [*argv, "--arms", "batch-mlp", "--export", str(clone)]
    )
    script.main()
    files = seen["batch-mlp", 0]
    assert files.path == clone / "runs" / "periodic-single" / "batch-mlp" / "seed0"
    assert files.header["setting"]["name"] == "periodic-single"
    assert "environment" not in files.header["resources"]
    assert "environment" in files.extra
    monkeypatch.setattr(sys, "argv", [*argv, "--arms", "batch-gbt"])
    script.main()
    assert seen["batch-gbt", 0] is None


def entry(seed: int, sha: str = "a", dirty: bool = False) -> dict[str, Any]:
    """A run's entry with two checkpoints."""
    return {
        "algorithm": "MLP",
        "seed": seed,
        "checkpoints": [0, 10],
        "git": {"sha": sha, "dirty": dirty},
        "series": [{"t": 0, "risk": 0.5}, {"t": 10, "risk": 0.25}],
    }


def test_a_result_file_exports_to_finished_runs(tmp_path: Path) -> None:
    """Each run of a result file becomes a finished run that reads back as it was."""
    result = {"schema_version": 2, **HEADER, "runs": [entry(0), entry(1)]}
    folders = export_result(result, tmp_path, lambda run: "batch-mlp")
    assert [f.name for f in folders] == ["seed0", "seed1"]
    assert all(finished(f) for f in folders)
    back = read_runs(tmp_path, "tiny")
    assert back == result


def test_read_runs_keeps_the_named_arms(tmp_path: Path) -> None:
    """``arms`` keeps only the runs of those arms."""
    result = {**HEADER, "runs": [entry(0)]}
    export_result(result, tmp_path, lambda run: "a")
    export_result(result, tmp_path, lambda run: "b")
    assert len(read_runs(tmp_path, "tiny")["runs"]) == 2
    assert len(read_runs(tmp_path, "tiny", arms={"b"})["runs"]) == 1
    assert read_runs(tmp_path, "tiny", arms=set())["runs"] == []


def test_status_reads_back_sorted(tmp_path: Path) -> None:
    """The status file lists each arm once, sorted, and reads back the same."""
    status = {"z-arm": "shown", "a-arm": 'dropped: fails "here", at both slopes'}
    write_status(tmp_path, "tiny", status)
    text = (tmp_path / "runs" / "tiny" / "status.toml").read_text()
    assert text.splitlines()[0].startswith('"a-arm" = ')
    assert read_status(tmp_path, "tiny") == status
    assert shown(tmp_path, "tiny") == {"z-arm"}


def test_no_status_file_leaves_every_arm_undecided(tmp_path: Path) -> None:
    """Without a status file, no arm is decided or shown."""
    assert read_status(tmp_path, "tiny") == {}
    assert shown(tmp_path, "tiny") == set()


@pytest.mark.parametrize("value", ["hidden", "dropped", "dropped:  "])
def test_a_status_must_be_shown_or_dropped_with_a_reason(
    tmp_path: Path, value: str
) -> None:
    """A status other than shown or dropped with a reason is refused."""
    with pytest.raises(ValueError, match="not shown or dropped"):
        write_status(tmp_path, "tiny", {"arm": value})
    assert not (tmp_path / "runs" / "tiny" / "status.toml").exists()


def test_a_run_that_failed_after_its_last_checkpoint_is_not_finished(
    tmp_path: Path,
) -> None:
    """failed.json marks a run unfinished, even with every step file."""
    (folder,) = export_result({**HEADER, "runs": [entry(0)]}, tmp_path, lambda r: "a")
    assert finished(folder)
    (folder / "failed.json").write_text("{}")
    assert not finished(folder)
    assert read_runs(tmp_path, "tiny")["runs"] == []


@pytest.mark.parametrize("push", [False, True])
def test_each_write_starts_a_push_only_with_push(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, push: bool
) -> None:
    """Start, each checkpoint, finish and a failure each start one push."""
    pushed: list[Path] = []
    monkeypatch.setattr(run_files, "spawn", pushed.append)
    files = RunFiles(tmp_path, HEADER, "arm", 1, push=push)
    files.start({"checkpoints": [0, 10], "seed": 1}, [{"t": 0}])
    files.checkpoint({"t": 10})
    files.finish({"checkpoints": [0, 10], "seed": 1})
    files.fail(RuntimeError("stop"))
    assert pushed == ([tmp_path] * 4 if push else [])

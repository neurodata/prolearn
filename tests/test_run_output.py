"""Tests for the run folders the experiment scripts write."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from result_folders import finished
from run_output import RunOutput

from prolearn.model_selection import _prospective_risk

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


def lines(path: Path) -> list[dict[str, Any]]:
    """The items of a JSON Lines file."""
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_a_run_writes_its_config_metrics_and_predictions(
    script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A finished run's folder names the run and the code's tree, holds its
    series as metrics, and holds predicted labels that give back each risk."""
    monkeypatch.setenv("RUNBOARD_TREE", "abc123")
    setting = {**TINY, "generator": script.make_periodic}
    extra = {"environment": {"torch_threads": 1}}
    output = RunOutput(tmp_path, HEADER, "batch-gbt", 0, extra=extra)
    run = script.run(
        setting, "batch-gbt", 0, GIT, folder=output.checkpoints, output=output
    )
    assert output.path == tmp_path / "tiny" / "batch-gbt" / "seed0"
    config = json.loads((output.path / "config.json").read_text())
    assert config["setting"] == HEADER["setting"]
    assert (config["arm"], config["seed"]) == ("batch-gbt", 0)
    assert config["tree"] == "abc123"
    assert config["run"] == {k: v for k, v in run.items() if k != "series"}
    assert config["environment"] == extra["environment"]
    assert config["resources"] == HEADER["resources"]
    assert lines(output.path / "metrics.jsonl") == run["series"]
    predictions = lines(output.path / "predictions.jsonl")
    assert [item["t"] for item in predictions] == run["checkpoints"]
    _, y, t, futures = script.split_stream(setting, 0)
    weights = np.full(setting["horizon"], 1 / setting["horizon"])
    for record, item in zip(run["series"], predictions, strict=True):
        rows = futures["checkpoint"] == record["t"]
        wrong = np.asarray(item["predictions"]) != futures["y"][rows]
        offset = futures["t"][rows] - record["t"]
        risk = _prospective_risk(wrong, offset, futures["future"][rows], weights)
        assert risk == pytest.approx(record["prospective_risk"])
        if record["instantaneous_risk"] is None:
            assert item["instantaneous"] is None
        else:
            step = y[t == record["t"]]
            share = np.mean(np.asarray(item["instantaneous"]) != step)
            assert share == pytest.approx(record["instantaneous_risk"])


def test_a_resumed_run_has_each_checkpoint_once(
    script: ModuleType, tmp_path: Path
) -> None:
    """A run stopped after a checkpoint resumes from its own folder, and ends
    with one line per checkpoint in each file, in order."""
    setting = {**TINY, "generator": script.make_periodic}

    def output() -> RunOutput:
        return RunOutput(tmp_path, HEADER, "batch-gbt", 0)

    first = output()
    with pytest.raises(Stop):
        script.run(
            setting, "batch-gbt", 0, GIT, on_checkpoint=stop_after(4),
            folder=first.checkpoints, output=first,
        )  # fmt: skip
    assert len(lines(first.path / "metrics.jsonl")) == 4
    again = output()
    run = script.run(
        setting, "batch-gbt", 0, GIT, folder=again.checkpoints, output=again
    )
    metrics = lines(again.path / "metrics.jsonl")
    assert [record["t"] for record in metrics] == run["checkpoints"]
    assert metrics[4:] == run["series"][4:]
    predictions = lines(again.path / "predictions.jsonl")
    assert [item["t"] for item in predictions] == run["checkpoints"]


def test_a_start_keeps_only_the_restored_checkpoints(tmp_path: Path) -> None:
    """A start keeps the lines of the checkpoints it resumes from, drops the
    rest and a line cut short, and a start with none drops every line."""
    output = RunOutput(tmp_path, HEADER, "arm", 1)
    output.start({"checkpoints": [0, 5, 10]}, [])
    for t in (0, 5, 10):
        output.checkpoint({"t": t, "prospective_risk": 0.5})
        output.predictions({"t": t, "predictions": [1], "instantaneous": None})
    with open(output.path / "predictions.jsonl", "a") as file:
        file.write('{"t": 15, "predi')
    output.start({"checkpoints": [0, 5, 10]}, [{"t": 0, "prospective_risk": 0.5}])
    assert lines(output.path / "metrics.jsonl") == [{"t": 0, "prospective_risk": 0.5}]
    assert [item["t"] for item in lines(output.path / "predictions.jsonl")] == [0]
    output.start({"checkpoints": [0, 5, 10]}, [])
    assert (output.path / "metrics.jsonl").read_text() == ""
    assert (output.path / "predictions.jsonl").read_text() == ""


def test_a_failed_run_names_its_error_until_it_starts_again(tmp_path: Path) -> None:
    """A run that raises writes failed.json with the error, and a later start
    removes it, so a rerun that finishes is not counted as failed."""
    output = RunOutput(tmp_path, HEADER, "arm", 1)
    output.start({"checkpoints": [0, 5]}, [])
    try:
        raise ValueError("diverged")
    except ValueError as error:
        output.fail(error)
    failed = json.loads((output.path / "failed.json").read_text())
    assert failed["error"] == "ValueError: diverged"
    assert "diverged" in failed["traceback"]
    output.start({"checkpoints": [0, 5]}, [])
    assert not (output.path / "failed.json").exists()


def test_a_crash_keeps_its_checkpoints_and_names_the_failure(
    script: ModuleType, tmp_path: Path
) -> None:
    """A run that raises keeps the lines it wrote, names the error and the
    host, and is not finished."""
    setting = {**TINY, "generator": script.make_periodic}
    output = RunOutput(tmp_path, HEADER, "batch-gbt", 0)
    with pytest.raises(Stop):
        script.run(
            setting, "batch-gbt", 0, GIT, on_checkpoint=stop_after(3), output=output
        )
    assert len(lines(output.path / "metrics.jsonl")) == 3
    failure = json.loads((output.path / "failed.json").read_text())
    assert failure["error"] == "Stop: stopped"
    assert "host" in failure
    assert not finished(output.path)


def test_a_resumed_run_keeps_the_first_attempts_provenance(
    script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run stopped under one tree and resumed under another keeps the first
    tree, resources and environment, and lists the second as resumed_tree."""
    setting = {**TINY, "generator": script.make_periodic}
    first_header = {**HEADER, "resources": {"git": {"sha": "a", "dirty": False}}}
    second_header = {**HEADER, "resources": {"git": {"sha": "b", "dirty": True}}}
    monkeypatch.setenv("RUNBOARD_TREE", "tree-a")
    first = RunOutput(tmp_path, first_header, "batch-gbt", 0, {"environment": "A"})
    with pytest.raises(Stop):
        script.run(
            setting, "batch-gbt", 0, GIT, on_checkpoint=stop_after(4),
            folder=first.checkpoints, output=first,
        )  # fmt: skip
    monkeypatch.setenv("RUNBOARD_TREE", "tree-b")
    again = RunOutput(tmp_path, second_header, "batch-gbt", 0, {"environment": "B"})
    script.run(setting, "batch-gbt", 0, GIT, folder=again.checkpoints, output=again)
    config = json.loads((again.path / "config.json").read_text())
    assert config["tree"] == "tree-a"
    assert config["resumed_tree"] == ["tree-b"]
    assert config["resources"] == first_header["resources"]
    assert config["environment"] == "A"
    fresh = RunOutput(tmp_path, second_header, "batch-gbt", 0, {"environment": "B"})
    fresh.start({"checkpoints": [0]}, [])
    config = json.loads((fresh.path / "config.json").read_text())
    assert (config["tree"], config["environment"]) == ("tree-b", "B")
    assert "resumed_tree" not in config


def test_a_restart_cut_short_keeps_no_old_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that starts over and stops as it writes its config leaves no
    lines of the run before it, so the folder is not finished."""
    import run_output
    from result_folders import finished

    output = run_output.RunOutput(tmp_path, HEADER, "a", 0)
    output.start({"checkpoints": [1]}, [])
    output.checkpoint({"t": 1, "prospective_risk": 0.5})
    assert finished(output.path)
    write = run_output._write

    def stop(path: Path, item: Any) -> None:
        write(path, item)
        raise KeyboardInterrupt

    monkeypatch.setattr(run_output, "_write", stop)
    with pytest.raises(KeyboardInterrupt):
        output.start({"checkpoints": [1]}, [])
    assert not finished(output.path)

"""Tests for run folders, which save a run at each checkpoint, and for the
meter state they hold."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from run_folder import RunFolder

from prolearn.resources import ResourceMeter

CONFIG = {"run": {"algorithm": "MLP", "seed": 0, "git": {"sha": "a"}}}


def test_saved_checkpoints_come_back_in_order_and_unrounded(tmp_path: Path) -> None:
    """Checkpoints come back oldest first, with every digit of each float."""
    with RunFolder(tmp_path / "run", CONFIG) as folder:
        folder.save(10, {"risk": 0.123456789012345})
        folder.save(0, {"risk": 1 / 3})
        assert folder.finished() == [{"risk": 1 / 3}, {"risk": 0.123456789012345}]
    assert json.loads((tmp_path / "run" / "config.json").read_text()) == CONFIG


def test_a_save_cut_short_is_skipped_and_a_retry_takes_a_new_name(
    tmp_path: Path,
) -> None:
    """A step folder without its marker is skipped. A retried save at that
    step takes the next attempt's name, and the latest attempt wins."""
    with RunFolder(tmp_path, CONFIG) as folder:
        first = folder.save(5, {"attempt": 0})
        (first / ".done").unlink()
        assert folder.finished() == []
        second = folder.save(5, {"attempt": 1})
        assert second.name == "step-00000005-1"
        assert first.exists()
        third = folder.save(5, {"attempt": 2})
        assert third.name == "step-00000005-2"
        assert folder.finished() == [{"attempt": 2}]


def test_a_later_attempt_keeps_the_first_git_state(tmp_path: Path) -> None:
    """The config is written once: a later attempt at other code may resume,
    and the config keeps the first attempt's git state."""
    with RunFolder(tmp_path, CONFIG):
        pass
    later = {"run": {**CONFIG["run"], "git": {"sha": "b"}}}
    with RunFolder(tmp_path, later) as folder:
        assert folder.config == CONFIG


def test_another_run_in_the_folder_is_refused(tmp_path: Path) -> None:
    """A folder whose config names another run is refused, unless fresh."""
    with RunFolder(tmp_path, CONFIG) as folder:
        folder.save(1, {"x": 1})
    other = {"run": {**CONFIG["run"], "seed": 1}}
    with (
        pytest.raises(ValueError, match="another run's checkpoints"),
        RunFolder(tmp_path, other),
    ):
        pass
    with RunFolder(tmp_path, other, fresh=True) as folder:
        assert folder.finished() == []
        assert folder.config == other


def test_two_jobs_cannot_run_one_run_at_once(tmp_path: Path) -> None:
    """The lock refuses a second job while the first holds the folder, and
    lets it in once the first is done."""
    with (
        RunFolder(tmp_path, CONFIG),
        pytest.raises(RuntimeError, match="another job"),
        RunFolder(tmp_path, CONFIG),
    ):
        pass
    with RunFolder(tmp_path, CONFIG):
        pass


def test_remove_deletes_the_folder(tmp_path: Path) -> None:
    """remove deletes the folder once the run is saved elsewhere."""
    path = tmp_path / "run"
    with RunFolder(path, CONFIG) as folder:
        folder.save(0, {})
    RunFolder(path, CONFIG).remove()
    assert not path.exists()


def test_meter_totals_survive_a_save_and_load() -> None:
    """A meter loaded from another's state, through JSON, reports the same
    training totals, and its later calls add to them."""
    meter = ResourceMeter()
    with meter.measure("learn"):
        meter.add_updates(3)
    meter.add_flops(1.5)
    with meter.measure("predict", n_samples=2):
        pass
    meter.snapshot()
    state = json.loads(json.dumps(meter.state_dict()))
    loaded = ResourceMeter()
    loaded.load_state_dict(state)
    assert loaded.totals() == meter.totals()
    assert loaded.state_dict() == meter.state_dict()
    with loaded.measure("learn"):
        loaded.add_updates(2)
    loaded.add_flops(0.5)
    readings = loaded.snapshot()
    assert readings["updates"]["value"] == 5
    assert readings["train_flops"] == {"value": 2.0, "status": "estimated"}


def test_meter_state_holds_a_call_not_yet_closed() -> None:
    """state_dict counts the last call, which stays open for FLOPs."""
    meter = ResourceMeter()
    with meter.measure("learn"):
        pass
    meter.add_flops(4.0)
    assert meter.state_dict()["train"]["flops"] == 4.0
    assert meter.state_dict()["train"]["n_calls"] == 1


def test_meter_state_loads_only_before_any_call() -> None:
    """Loading totals into a meter that has recorded a call is refused."""
    meter = ResourceMeter()
    with meter.measure("learn"):
        pass
    with pytest.raises(RuntimeError, match="before the meter's calls"):
        meter.load_state_dict(ResourceMeter().state_dict())

"""Tests for reading published run folders."""

from __future__ import annotations

import json
from pathlib import Path

from result_folders import CONFIG_NAME, METRICS_NAME, finished


def test_a_checkpoint_too_large_for_a_float_leaves_the_run_unfinished(
    tmp_path: Path,
) -> None:
    """A step of 10**400, which no float holds, is not a valid checkpoint, so
    neither a plan nor a record with it counts, and reading it does not raise."""
    huge = 10**400
    (tmp_path / CONFIG_NAME).write_text(json.dumps({"run": {"checkpoints": [huge]}}))
    (tmp_path / METRICS_NAME).write_text(json.dumps({"t": huge}) + "\n")
    assert not finished(tmp_path)
    (tmp_path / CONFIG_NAME).write_text(json.dumps({"run": {"checkpoints": [0]}}))
    (tmp_path / METRICS_NAME).write_text(
        json.dumps({"t": huge}) + "\n" + json.dumps({"t": 0}) + "\n"
    )
    assert finished(tmp_path)

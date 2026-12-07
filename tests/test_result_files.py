"""Every shown arm has finished runs and none failed, and every finished run is
valid."""

from __future__ import annotations

from pathlib import Path

import pytest
from result_folders import FAILED_NAME, FOLDER, finished, read_runs, shown

from prolearn.results import _validate

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / FOLDER
SETTINGS = sorted(p.name for p in BASE.iterdir() if p.is_dir()
                  and not p.name.startswith("_")) if BASE.is_dir() else []  # fmt: skip


@pytest.mark.parametrize("setting", SETTINGS)
@pytest.mark.slow
@pytest.mark.runs_data
def test_committed_runs(setting: str) -> None:
    """Each shown arm has a finished seed and no failed one, and the finished
    runs are valid.

    The docs draw only finished seeds, so a published arm may also hold an
    unfinished one. A setting that shows no arm holds no run.
    """
    base = BASE / setting
    for arm in shown(ROOT, setting):
        seeds = sorted((base / arm).glob("seed*"))
        assert any(finished(folder) for folder in seeds), arm
        assert not any((folder / FAILED_NAME).exists() for folder in seeds), arm
    # A new setting may have no finished run yet, and the schema needs one.
    result = read_runs(ROOT, setting)
    if result["runs"]:
        _validate(result)

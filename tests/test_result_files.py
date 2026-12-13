"""Every shown arm has finished runs and none failed, and every finished run is
valid."""

from __future__ import annotations

import pytest
from _helpers import ROOT
from result_folders import FAILED_NAME, FOLDER, finished, read_runs, shown

from prolearn.results import _validate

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
    # Each arm is its own result, as check_results reads it: two arms may
    # record the same algorithm and seeds. A new arm may have no finished run
    # yet, and the schema needs one.
    for arm in sorted(p.name for p in base.iterdir() if p.is_dir()):
        result = read_runs(ROOT, setting, arms=[arm])
        if result["runs"]:
            _validate(result)

"""Every shown arm's runs are finished, and every finished run is valid."""

from __future__ import annotations

from pathlib import Path

import pytest
from run_files import finished, read_runs, shown

from prolearn.results import _validate

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = sorted(p.name for p in (ROOT / "runs").iterdir() if p.is_dir()
                  and not p.name.startswith("_"))  # fmt: skip


@pytest.mark.parametrize("setting", SETTINGS)
@pytest.mark.slow
def test_committed_runs(setting: str) -> None:
    """Each seed of a shown arm is finished, and the finished runs are valid.

    The pushers commit runs as they go, so a run may be unfinished, and its
    arm undecided, while it runs.
    """
    base = ROOT / "runs" / setting
    assert sorted(base.glob("*/seed*"))
    for arm in shown(ROOT, setting):
        seeds = sorted((base / arm).glob("seed*"))
        assert seeds, arm
        assert all(finished(folder) for folder in seeds), arm
    # A new setting may have no finished run yet, and the schema needs one.
    result = read_runs(ROOT, setting)
    if result["runs"]:
        _validate(result)

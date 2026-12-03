"""Every committed run is finished and valid, and every arm is decided."""

from __future__ import annotations

from pathlib import Path

import pytest
from run_files import finished, read_runs, read_status

from prolearn.results import _validate

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = sorted(p.name for p in (ROOT / "runs").iterdir() if p.is_dir()
                  and not p.name.startswith("_"))  # fmt: skip


@pytest.mark.parametrize("setting", SETTINGS)
@pytest.mark.slow
def test_committed_runs(setting: str) -> None:
    """Each run is finished, its arm is decided, and the setting is valid."""
    base = ROOT / "runs" / setting
    folders = sorted(base.glob("*/seed*"))
    assert folders
    assert all(finished(folder) for folder in folders)
    status = read_status(ROOT, setting)
    assert {folder.parent.name for folder in folders} <= set(status)
    _validate(read_runs(ROOT, setting))

"""Every committed run reads and validates, and every shown arm is finished.

Runs land on ``main`` as they go, so an arm not yet shown or dropped may hold
an unfinished or failed run, such as a pilot's.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from run_files import SHOWN, finished, read_runs, read_status

from prolearn.results import _validate

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = sorted(p.name for p in (ROOT / "runs").iterdir() if p.is_dir()
                  and not p.name.startswith("_"))  # fmt: skip


@pytest.mark.parametrize("setting", SETTINGS)
@pytest.mark.slow
def test_committed_runs(setting: str) -> None:
    """Each run of a shown arm is finished, and the setting is valid."""
    base = ROOT / "runs" / setting
    folders = sorted(base.glob("*/seed*"))
    assert folders
    status = read_status(ROOT, setting)
    shown = [folder for folder in folders if status.get(folder.parent.name) == SHOWN]
    assert all(finished(folder) for folder in shown)
    _validate(read_runs(ROOT, setting))

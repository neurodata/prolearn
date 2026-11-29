"""Every committed result file is valid."""

from __future__ import annotations

from pathlib import Path

import pytest

from prolearn.results import read_result

RESULTS = Path(__file__).resolve().parents[1] / "docs" / "experiments" / "results"
FILES = sorted(RESULTS.glob("*/*.json"))


@pytest.mark.parametrize(
    "path", FILES, ids=[str(p.relative_to(RESULTS)) for p in FILES]
)
def test_committed_result_file(path: Path) -> None:
    """A committed result file passes the schema."""
    read_result(path)


def test_result_files_live_in_setting_folders() -> None:
    """Result files sit one folder deep, named for their setting."""
    if not RESULTS.exists():
        return
    stray = [p for p in RESULTS.rglob("*.json") if p.parent.parent != RESULTS]
    assert stray == []

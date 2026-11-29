"""Every committed result file is valid."""

from __future__ import annotations

from pathlib import Path

import pytest

from prolearn.results import read_result

RESULTS = Path(__file__).resolve().parents[1] / "docs" / "experiments" / "results"
FILES = sorted(RESULTS.glob("*.json"))


@pytest.mark.parametrize(
    "path", FILES, ids=[str(p.relative_to(RESULTS)) for p in FILES]
)
def test_committed_result_file(path: Path) -> None:
    """A committed result file passes the schema."""
    read_result(path)


def test_one_file_per_setting() -> None:
    """Each setting has one file, named for it, directly in the folder."""
    if not RESULTS.exists():
        return
    stray = [p for p in RESULTS.rglob("*.json") if p.parent != RESULTS]
    assert stray == []
    for path in FILES:
        assert read_result(path)["setting"]["name"] == path.stem

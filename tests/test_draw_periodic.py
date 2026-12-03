"""Tests for how the figure script picks and orders the runs it draws."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from run_files import export_result, write_status

NOTHING: dict[str, Any] = {}
HEADER: dict[str, Any] = {
    "setting": {"name": "periodic-poisson", "params": NOTHING},
    "reference": NOTHING,
    "resources": NOTHING,
}


@pytest.fixture(scope="module")
def draw_periodic() -> ModuleType:
    """The figure script, imported by the tests that use it, since it loads
    matplotlib and scipy."""
    import draw_periodic

    return draw_periodic


def entry(algorithm: str, mode: str, features: str | None, seed: int) -> dict[str, Any]:
    """A finished run's entry of one arm."""
    return {
        "algorithm": algorithm,
        "mode": mode,
        "time_features": features,
        "seed": seed,
        "checkpoints": [0],
        "series": [{"t": 0}],
    }


def test_runs_follow_the_settings_arm_order(draw_periodic: ModuleType) -> None:
    """Runs sort by the setting's arms, then seed, and unknown arms go last."""
    runs = [
        entry("Unknown", "batch", None, 0),
        entry("MLP", "batch", None, 1),
        entry("Pro-MLP", "batch", "harmonic", 0),
        entry("MLP", "batch", None, 0),
    ]
    ordered = draw_periodic.in_order("periodic-poisson", {"runs": runs})["runs"]
    names = [(r["algorithm"], r["seed"]) for r in ordered]
    assert names == [("Pro-MLP", 0), ("MLP", 0), ("MLP", 1), ("Unknown", 0)]


def test_only_shown_arms_are_drawn(draw_periodic: ModuleType, tmp_path: Path) -> None:
    """Runs of arms not marked shown are left out."""
    result = {**HEADER, "runs": [entry("MLP", "batch", None, 0)]}
    export_result(result, tmp_path, lambda run: "batch-mlp")
    pro = {**HEADER, "runs": [entry("Pro-MLP", "batch", "harmonic", 0)]}
    export_result(pro, tmp_path, lambda run: "batch-mlp-harmonic")
    write_status(tmp_path, "periodic-poisson", {"batch-mlp": "dropped: no"})
    with pytest.raises(ValueError, match="no finished run to show"):
        draw_periodic.shown_runs(tmp_path, "periodic-poisson")
    write_status(tmp_path, "periodic-poisson", {"batch-mlp-harmonic": "shown"})
    runs = draw_periodic.shown_runs(tmp_path, "periodic-poisson")["runs"]
    assert [r["algorithm"] for r in runs] == ["Pro-MLP"]


def test_all_draws_each_setting_with_a_shown_arm(
    draw_periodic: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--all draws the settings with a shown arm, and skips the rest."""
    for name, value in (("a", "shown"), ("b", "dropped: no")):
        setting = {"name": name, "params": NOTHING}
        result = {
            **HEADER,
            "setting": setting,
            "runs": [entry("MLP", "batch", None, 0)],
        }
        export_result(result, tmp_path, lambda run: "batch-mlp")
        write_status(tmp_path, name, {"batch-mlp": value})
    drawn: list[str] = []

    def draw(name: str, result: dict[str, Any], out: Path) -> None:
        drawn.append(name)

    monkeypatch.setattr(draw_periodic, "draw", draw)
    argv = ["draw_periodic.py", "--all", "--runs", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    draw_periodic.main()
    assert drawn == ["a"]

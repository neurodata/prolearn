"""Tests for how the figure script picks and orders the runs it draws."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from result_folders import export_result

NOTHING: dict[str, Any] = {}
HEADER: dict[str, Any] = {
    "setting": {"name": "periodic-poisson", "params": NOTHING},
    "reference": NOTHING,
    "resources": NOTHING,
}


@pytest.fixture(scope="module")
def draw_settings() -> ModuleType:
    """The figure script, imported by the tests that use it, since it loads
    matplotlib and scipy."""
    import draw_settings

    return draw_settings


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


def test_runs_follow_the_settings_arm_order(draw_settings: ModuleType) -> None:
    """Runs sort by the setting's arms, then seed, and unknown arms go last."""
    runs = [
        entry("Unknown", "batch", None, 0),
        entry("MLP", "batch", None, 1),
        entry("Pro-MLP", "batch", "harmonic", 0),
        entry("MLP", "batch", None, 0),
    ]
    ordered = draw_settings.in_order("periodic-poisson", {"runs": runs})["runs"]
    names = [(r["algorithm"], r["seed"]) for r in ordered]
    assert names == [("Pro-MLP", 0), ("MLP", 0), ("MLP", 1), ("Unknown", 0)]


def test_every_published_arm_is_drawn(
    draw_settings: ModuleType, tmp_path: Path
) -> None:
    """Each arm under results/ is drawn, and a setting with none raises."""
    with pytest.raises(ValueError, match="no finished run to show"):
        draw_settings.shown_runs(tmp_path, "periodic-poisson")
    pro = {**HEADER, "runs": [entry("Pro-MLP", "batch", "harmonic", 0)]}
    export_result(pro, tmp_path, lambda run: "batch-mlp-harmonic")
    result = {**HEADER, "runs": [entry("MLP", "batch", None, 0)]}
    export_result(result, tmp_path, lambda run: "batch-mlp")
    runs = draw_settings.shown_runs(tmp_path, "periodic-poisson")["runs"]
    assert [r["algorithm"] for r in runs] == ["Pro-MLP", "MLP"]


def test_all_draws_each_setting_with_a_shown_arm(
    draw_settings: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--all draws the settings with a published arm, and skips the rest."""
    setting = {"name": "a", "params": NOTHING}
    result = {**HEADER, "setting": setting, "runs": [entry("MLP", "batch", None, 0)]}
    export_result(result, tmp_path, lambda run: "batch-mlp")
    (tmp_path / "results" / "b").mkdir()
    drawn: list[str] = []

    def draw(name: str, result: dict[str, Any], out: Path) -> None:
        drawn.append(name)

    monkeypatch.setattr(draw_settings, "draw", draw)
    argv = ["draw_settings.py", "--all", "--runs", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    draw_settings.main()
    assert drawn == ["a"]


def test_all_with_no_results_draws_nothing(
    draw_settings: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--all on a clone with no results/ draws nothing and does not raise."""
    drawn: list[str] = []

    def draw(name: str, result: dict[str, Any], out: Path) -> None:
        drawn.append(name)

    monkeypatch.setattr(draw_settings, "draw", draw)
    argv = ["draw_settings.py", "--all", "--runs", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    draw_settings.main()
    assert drawn == []


def partial(entry_: dict[str, Any], reached: int) -> dict[str, Any]:
    """An entry planned to four checkpoints that reached ``reached``."""
    return {
        **entry_,
        "family": entry_["algorithm"],
        "checkpoints": [0, 1, 2, 3],
        "series": [{"t": t} for t in range(reached)],
    }


def test_so_far_draws_unfinished_seeds(
    draw_settings: ModuleType, tmp_path: Path
) -> None:
    """Unfinished seeds join their arm, cut to the checkpoints all reached.

    A seed with no checkpoint yet is left out.
    """
    mlp = entry("MLP", "batch", None, 0)
    runs = {
        "batch-mlp": [partial(mlp, 4), partial({**mlp, "seed": 1}, 2)],
        "batch-mlp-harmonic": [partial(entry("Pro-MLP", "batch", "harmonic", 0), 3)],
        "batch-gbt": [partial(entry("Forest", "batch", None, 0), 4)],
        "online-mlp": [partial(entry("OMLP", "online", None, 0), 0)],
    }
    for arm, entries in runs.items():
        export_result({**HEADER, "runs": entries}, tmp_path, lambda run, a=arm: a)
    drawn = draw_settings.so_far(tmp_path, "periodic-poisson")["runs"]
    got = {(r["algorithm"], r["seed"]): r["checkpoints"] for r in drawn}
    assert got == {
        ("MLP", 0): [0, 1],
        ("MLP", 1): [0, 1],
        ("Pro-MLP", 0): [0, 1, 2],
        ("Forest", 0): [0, 1, 2, 3],
    }
    assert all(len(r["series"]) == len(r["checkpoints"]) for r in drawn)


def test_so_far_keeps_only_the_named_arms(
    draw_settings: ModuleType, tmp_path: Path
) -> None:
    """``only`` keeps the named arms."""
    for arm, algorithm in (("batch-mlp", "MLP"), ("batch-gbt", "Forest")):
        result = {**HEADER, "runs": [entry(algorithm, "batch", None, 0)]}
        export_result(result, tmp_path, lambda run, a=arm: a)
    runs = draw_settings.so_far(tmp_path, "periodic-poisson", only={"batch-mlp"})
    assert [r["algorithm"] for r in runs["runs"]] == ["MLP"]
    with pytest.raises(ValueError, match="no run with a checkpoint"):
        draw_settings.so_far(tmp_path, "periodic-poisson", only={"online-mlp"})


def test_draw_lists_its_figures_and_removes_old_ones(
    draw_settings: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each draw lists what it made, and removes what only the last draw made."""
    import matplotlib.pyplot as plt

    stems = ["s-risk", "s-flops", "s-no-time"]

    def figures(name: str, result: dict[str, Any]) -> Any:
        for stem in stems:
            yield stem, plt.figure(), f"caption of {stem}"

    monkeypatch.setattr(draw_settings, "figures", figures)
    stray = tmp_path / "other-risk.svg"
    stray.write_text("<svg/>")
    draw_settings.draw("s", {"runs": [{}, {}]}, tmp_path)
    stems = ["s-risk", "s-flops"]
    draw_settings.draw("s", {"runs": [{}]}, tmp_path)
    assert sorted(p.name for p in tmp_path.glob("*.svg")) == [
        "other-risk.svg",
        "s-flops.svg",
        "s-risk.svg",
    ]
    listed = json.loads((tmp_path / "s-figures.json").read_text())
    assert listed["runs"] == 1
    assert listed["figures"] == [
        {"name": "s-risk.svg", "caption": "caption of s-risk"},
        {"name": "s-flops.svg", "caption": "caption of s-flops"},
    ]


def test_the_small_deepar_joins_the_forecaster_figures(
    draw_settings: ModuleType,
) -> None:
    """The small DeepAR leaves the setting's own figures for the forecaster
    figures, in DeepAR's color."""
    run = {"algorithm": "DeepAR (small)", "family": "batch DeepAR"}
    assert not draw_settings.in_setting_figures(run)
    assert "DeepAR (small)" in draw_settings.forecaster_arms("periodic-single")
    colors = draw_settings.FORECASTER_COLORS
    assert colors["DeepAR (small)"] == colors["DeepAR"]


def test_all_draws_the_other_settings_when_one_raises(
    draw_settings: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--all`` draws every setting it can, and names the ones that raised."""
    for name in ("a", "b", "c"):
        (tmp_path / "results" / name / "batch-mlp").mkdir(parents=True)
    drawn = []

    def draw(name: str, result: Any, out: Path) -> None:
        if name == "b":
            raise ValueError("bad run")
        drawn.append(name)

    def shown_runs(root: Path, name: str) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(draw_settings, "draw", draw)
    monkeypatch.setattr(draw_settings, "shown_runs", shown_runs)
    monkeypatch.setattr(
        sys, "argv", ["draw_settings", "--all", "--runs", str(tmp_path)]
    )
    with pytest.raises(SystemExit, match="not drawn: b"):
        draw_settings.main()
    assert drawn == ["a", "c"]
    assert "b: not drawn" in capsys.readouterr().err

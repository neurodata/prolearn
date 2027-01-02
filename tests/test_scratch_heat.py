"""Tests of the scratch heat map: reading runs and laying out cells."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import scratch_heat
from scratch_heat import Arm, gap, panels, read_arms


def write_run(
    root: Path,
    arm: str,
    seed: int,
    params: dict[str, Any],
    risk: float | None,
    *,
    family: str = "batch GBT",
    setting: str = "s",
) -> None:
    """A run scored at t = 500, finished unless ``risk`` is None."""
    folder = root / setting / arm / f"seed{seed}"
    folder.mkdir(parents=True)
    run = {
        "algorithm": arm,
        "family": family,
        "seed": seed,
        "checkpoints": [500],
        "git": {"sha": "x", "dirty": False},
        **params,
    }
    config = {
        "arm": arm,
        "seed": seed,
        "reference": {"bayes": {"value": 0.1}, "chance": {"value": 0.5}},
        "run": run,
    }
    (folder / "config.json").write_text(json.dumps(config))
    if risk is not None:
        record = {"t": 500, "prospective_risk": risk}
        (folder / "metrics.jsonl").write_text(json.dumps(record) + "\n")


def test_read_arms_keeps_finished_seeds_once(tmp_path: Path) -> None:
    """An unfinished seed is skipped, a seed in two roots counts from the
    first, and the reference levels are read."""
    first, second = tmp_path / "mac", tmp_path / "mirror"
    write_run(first, "a", 0, {"learning_rate": 0.1}, 0.3)
    write_run(second, "a", 0, {"learning_rate": 0.1}, 0.9)
    write_run(second, "a", 1, {"learning_rate": 0.1}, 0.4)
    write_run(second, "a", 2, {"learning_rate": 0.1}, None)
    arms, reference = read_arms([first, second], "s")
    (arm,) = arms
    assert arm.risks == {0: 0.3, 1: 0.4}
    assert arm.params == {"learning_rate": 0.1}
    assert reference == {"bayes": 0.1, "chance": 0.5}


def test_read_arms_filters_by_pattern(tmp_path: Path) -> None:
    """Only arms matching a pattern are read."""
    write_run(tmp_path, "batch-gbt-1", 0, {}, 0.3)
    write_run(tmp_path, "batch-gru-1", 0, {}, 0.3)
    arms, _ = read_arms([tmp_path], "s", ["batch-gbt-*"])
    assert [a.name for a in arms] == ["batch-gbt-1"]


def test_gap_pairs_by_seed() -> None:
    """The gap is the mean of seed-paired differences, with its SE."""
    arm = Arm("a", "f", {}, {0: 0.3, 1: 0.5, 2: 0.4})
    best = Arm("b", "f", {}, {0: 0.2, 1: 0.3})
    mean_gap, se, n = gap(arm, best)
    assert n == 2
    assert mean_gap == pytest.approx(0.15)
    assert se == pytest.approx(0.05)
    assert gap(arm, Arm("c", "f", {}, {9: 0.1}))[2] == 0


def grid(values: dict[str, list[Any]]) -> list[Arm]:
    """One arm per combination of the values, with made-up risks."""
    combos: list[dict[str, Any]] = [{}]
    for key, options in values.items():
        combos = [{**c, key: v} for c in combos for v in options]
    return [
        Arm(f"arm{i}", "batch GBT", {"fixed": 1, **c}, {0: 0.2 + 0.01 * i})
        for i, c in enumerate(combos)
    ]


def test_two_varying_parameters_make_rows_and_columns() -> None:
    """The parameter with more values gives the columns."""
    (panel,) = panels(grid({"rate": [0.01, 0.1, 1.0], "leaves": [7, 31]}))
    assert panel.col_key == "rate"
    assert panel.row_key == "leaves"
    assert panel.cols == [0.01, 0.1, 1.0]
    assert panel.rows == [7, 31]
    assert len(panel.cells) == 6
    assert panel.best.name == "arm0"


def test_a_third_varying_parameter_splits_panels() -> None:
    """Each value of a third parameter gets its own panel, and all share
    the learner's best cell."""
    laid = panels(
        grid({"rate": [0.01, 0.1, 1.0], "leaves": [7, 31], "loss": ["a", "b"]})
    )
    assert [p.title for p in laid] == ["batch GBT: loss = a", "batch GBT: loss = b"]
    assert {p.best.name for p in laid} == {"arm0"}
    assert all(len(p.cells) == 6 for p in laid)


def test_one_varying_parameter_is_one_row() -> None:
    """A single varying parameter gives one row, one cell per value."""
    (panel,) = panels(grid({"template": ["default", "rank1"]}))
    assert panel.row_key is None
    assert panel.rows == [None]
    assert panel.cols == ["default", "rank1"]


def test_no_varying_parameter_gives_one_cell_per_arm() -> None:
    """Arms that differ in no recorded parameter are one row of arms."""
    arms = [Arm(n, "batch GBT", {"fixed": 1}, {0: 0.3}) for n in ("x", "y")]
    (panel,) = panels(arms)
    assert panel.col_key is None
    assert panel.cols == ["x", "y"]
    assert set(panel.cells) == {(None, "x"), (None, "y")}


def test_learners_with_other_parameters_get_their_own_panel() -> None:
    """Arms of one family that record different parameter names, such as
    two tree packages, are separate learners."""
    arms = [
        Arm("hgb", "batch GBT", {"learning_rate": 0.1}, {0: 0.4}),
        Arm("ydf", "batch GBT", {"template": "x"}, {0: 0.3}),
        Arm("gru", "batch GRU", {"learning_rate": 0.1}, {0: 0.2}),
    ]
    laid = panels(arms)
    assert len(laid) == 3
    assert {p.best.name for p in laid} == {"hgb", "ydf", "gru"}


def test_cell_text_marks_the_best_and_the_gap() -> None:
    """The best cell says so, and others give the gap and its SE."""
    best = Arm("b", "f", {}, {0: 0.2, 1: 0.3})
    other = Arm("a", "f", {}, {0: 0.3, 1: 0.5})
    assert scratch_heat.cell_text(best, best) == "25.0\nbest\nn=2"
    assert scratch_heat.cell_text(other, best) == "40.0\n+15.0 (5.0)\nn=2"


def test_read_arms_skips_a_failed_run(tmp_path: Path) -> None:
    """A run with ``failed.json`` is not finished."""
    write_run(tmp_path, "a", 0, {}, 0.3)
    write_run(tmp_path, "a", 1, {}, 0.4)
    (tmp_path / "s" / "a" / "seed1" / "failed.json").write_text("{}")
    (arm,), _ = read_arms([tmp_path], "s")
    assert arm.risks == {0: 0.3}


def test_main_refuses_roots_with_no_runs(tmp_path: Path) -> None:
    """With no finished runs there is nothing to draw."""
    with pytest.raises(SystemExit):
        scratch_heat.main(["s", str(tmp_path), "--out", str(tmp_path / "m")])


def test_main_draws_png_and_svg(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The map is saved as PNG and SVG at the stem, and each cell is printed
    (draws with matplotlib)."""
    for i, rate in enumerate([0.1, 1.0]):
        for seed in range(2):
            write_run(tmp_path, f"a{i}", seed, {"learning_rate": rate}, 0.3 + i / 10)
    stem = tmp_path / "out" / "heat-s"
    assert scratch_heat.main(["s", str(tmp_path), "--out", str(stem)]) == 0
    assert stem.with_suffix(".png").is_file()
    assert stem.with_suffix(".svg").is_file()
    out = capsys.readouterr().out
    assert "a0 | n=2" in out
    assert not math.isnan(float(out.split("gap ")[2].split()[0]))


def test_control_arms_vary_by_their_layers_and_show_costs(tmp_path: Path) -> None:
    """Where an agent went is no parameter, a list of layers can be an axis,
    and costs are drawn as they are, not in percent."""
    for name, layers, cost in (("a", [32, 32], -1.25), ("b", [64], -1.0)):
        write_run(
            tmp_path, name, 0, {"hidden_layer_sizes": layers, "positions": layers}, cost
        )
        path = tmp_path / "s" / name / "seed0" / "config.json"
        config = json.loads(path.read_text())
        config["setting"] = {"name": "s", "loss": "cost"}
        config["reference"] = {"bayes": {"value": -2.4}, "chance": {"value": -0.35}}
        path.write_text(json.dumps(config))
    arms, reference = read_arms([tmp_path], "s")
    (panel,) = panels(arms)
    assert panel.col_key == "hidden_layer_sizes"
    assert panel.row_key is None
    assert panel.cols == [(32, 32), (64,)]
    best, other = arms
    assert scratch_heat.cell_text(best, best) == "-1.25\nbest\nn=1"
    assert scratch_heat.cell_text(other, best) == "-1.00\n+0.25\nn=1"
    scratch_heat.draw([panel], reference, tmp_path / "heat")

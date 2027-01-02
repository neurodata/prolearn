"""Tests for the script that draws the result pages from one map of arms."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pages() -> ModuleType:
    """The page script, imported by the tests that use it, since it loads
    matplotlib and scipy."""
    import draw_pages

    return draw_pages


def run(**fields: Any) -> dict[str, Any]:
    """A run's entry with the fields a test sets."""
    return {"time_features": None, **fields}


def looking_up(found: dict[str, Any]) -> Any:
    """An ``arm_result`` that returns each arm's result from ``found``."""

    def arm_result(root: Path, setting: str, arm: str) -> Any:
        return found.get(arm)

    return arm_result


def test_midway_boundary_risk_on_steep_drift(pages: ModuleType) -> None:
    """A boundary fixed at the checkpoint misplaces the lower class from 26
    steps ahead: 0.4 and 0.8 of it at 26 and 27, all of it from 28 to 50."""
    assert pages.midway_risk(0.4, 50) == pytest.approx(0.5 * (0.4 + 0.8 + 23) / 50)
    assert pages.midway_risk(0.1, 50) == 0.0


@pytest.mark.parametrize(
    ("fields", "count"),
    [
        ({"family": "batch MLP", "hidden_layer_sizes": [32, 32]}, 1186),
        (
            {
                "family": "batch MLP",
                "hidden_layer_sizes": [32, 32],
                "time_features": "harmonic",
            },
            2786,
        ),
        (
            {
                "family": "online MLP",
                "hidden_layer_sizes": [32, 32],
                "time_features": "polynomial",
                "time_feature_params": {"degree": 4},
            },
            1314,
        ),
        (
            {
                "family": "batch Transformer",
                "d_model": 64,
                "num_layers": 2,
                "dim_feedforward": 256,
            },
            98692,
        ),
        (
            {
                "family": "batch Transformer",
                "d_model": 64,
                "num_layers": 2,
                "dim_feedforward": 256,
                "time_features": "harmonic",
            },
            101892,
        ),
        (
            {
                "family": "batch Transformer",
                "d_model": 16,
                "num_layers": 1,
                "dim_feedforward": 32,
                "time_features": "harmonic",
            },
            2946,
        ),
        (
            {
                "family": "online GRU",
                "hidden_size": 64,
                "num_layers": 2,
                "horizon": 50,
            },
            49858,
        ),
    ],
)
def test_weight_counts_from_the_architecture(
    pages: ModuleType, fields: dict[str, Any], count: int
) -> None:
    """Each count matches what the meter recorded for runs of that shape."""
    assert pages.weight_count(run(**fields)) == count


def test_trees_and_forecasters_have_no_weight_count(pages: ModuleType) -> None:
    """Only the networks are counted from their architecture."""
    assert pages.weight_count(run(family="batch GBT")) is None
    assert pages.weight_count(run(family="batch DeepAR")) is None
    for family in ("online ARF", "batch YDF"):
        tree = run(family=family, series=[{"parameters": {"value": 7}}])
        assert pages.size_of(tree, "periodic-single") == (7.0, True)


@pytest.mark.slow
def test_weight_counts_match_every_recorded_count(pages: ModuleType) -> None:
    """Wherever a committed network run recorded its weights, the count from
    its architecture agrees."""
    checked = 0
    for stored in sorted((ROOT / "results").glob("*/*/seed*/config.json")):
        metrics = stored.parent / "metrics.jsonl"
        lines = metrics.read_text().splitlines() if metrics.exists() else []
        if not lines:
            continue
        last = max((json.loads(line) for line in lines), key=lambda r: r["t"])
        recorded = (last.get("parameters") or {}).get("value")
        config = json.loads(stored.read_text())
        count = pages.weight_count(config["run"], config["setting"]["name"])
        if recorded is None or count is None:
            continue
        assert count == recorded, stored
        checked += 1
    assert checked


def test_a_page_lists_only_the_arms_it_draws(
    pages: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An arm the map names but no shown run backs is neither drawn nor in
    the reproduce commands."""
    found = {"batch-mlp": {"runs": [run(algorithm="MLP")]}}
    monkeypatch.setattr(pages, "arm_result", looking_up(found))
    panel = pages.Panel("periodic-single", ("batch-mlp", "batch-mlp-harmonic"))
    result, drawn = pages.panel_result(Path("."), panel)
    assert drawn == ["batch-mlp"]
    assert [r["algorithm"] for r in result["runs"]] == ["MLP"]
    commands = pages.reproduce({"periodic-single": drawn, "periodic-poisson": []})
    expected = "run_settings.py periodic-single --arms batch-mlp --folders reproduced"
    assert expected in commands
    assert "batch-mlp-harmonic" not in commands
    assert "periodic-poisson" not in commands


def test_harmonic_arms_are_named_fourier_beside_polynomial_ones(
    pages: ModuleType,
) -> None:
    """A figure with a polynomial arm names its harmonic arms by their basis."""
    both = pages.RiskFigure(
        "s",
        (pages.Panel("x", ("batch-mlp-harmonic", "batch-mlp-monomial-ahead")),),
        "",
        "",
    )
    alone = pages.RiskFigure("s", (pages.Panel("x", ("batch-mlp-harmonic",)),), "", "")
    assert pages.figure_names(both)["Pro-MLP"] == "Pro-MLP (Fourier)"
    assert pages.figure_names(alone) == {}


def test_the_map_names_known_arms_and_settings(pages: ModuleType) -> None:
    """Every arm of the map is one run_settings.py knows, on a setting it
    knows and with a title."""
    from run_settings import ARMS, SETTINGS

    for _, setting, arm in pages.pages_and_arms():
        assert arm in ARMS
        assert setting in pages.SETTING_TITLES
        assert setting in SETTINGS


def test_contrast_styles_mark_family_contrast_and_size(pages: ModuleType) -> None:
    """Color is the family's, unshaded. The figure's dashed arms are dashed,
    its thin arms thin and the rest thick, and only arms that share all three
    take a marker."""
    from prolearn import _draw

    def arm(name: str, family: str, features: str | None, mode: str) -> Any:
        return _draw.Arm(name, family, features, mode, (0,), ())

    arms = [
        arm("Pro-Transformer (large)", "batch Transformer", "harmonic", "batch"),
        arm("Transformer (large)", "batch Transformer", "rotary", "batch"),
        arm("Transformer (large, no query place)", "batch Transformer", None, "batch"),
        arm("Pro-Transformer", "batch Transformer", "harmonic", "batch"),
    ]
    spec = pages.RiskFigure(
        "x",
        (),
        "",
        "",
        dashed=("batch-transformer",),
        thin=("batch-transformer-small-harmonic",),
    )
    styles, _, widths = pages.contrast_styles(arms, spec, {})
    look = {
        a.algorithm: (*styles[pages.arm_key(a)], widths[pages.arm_key(a)]) for a in arms
    }
    green = _draw.FAMILY_COLORS["batch Transformer"]
    assert {color for color, *_ in look.values()} == {green}
    assert look["Transformer (large, no query place)"][1] == "--"
    assert {
        look[n][1]
        for n in (
            "Pro-Transformer (large)",
            "Transformer (large)",
            "Pro-Transformer",
        )
    } == {"-"}
    assert look["Pro-Transformer"][3] == pages.THIN
    assert (
        look["Pro-Transformer (large)"][3]
        == look["Transformer (large, no query place)"][3]
        == pages.THICK
    )
    # The two large arms share color, style and width, so one takes a marker.
    assert look["Pro-Transformer (large)"][2] == ""
    assert look["Transformer (large)"][2] != ""
    assert look["Transformer (large, no query place)"][2] == ""
    assert look["Pro-Transformer"][2] == ""


def test_contrast_styles_refuse_more_arms_than_markers(pages: ModuleType) -> None:
    """Arms that share color, line style and width each need a marker of their
    own, so one more arm than there are markers is an error, not a reused
    marker."""
    from prolearn import _draw
    from prolearn.plotting import MARKERS

    arms = [
        _draw.Arm(
            f"Pro-Transformer {i}", "batch Transformer", "harmonic", "batch", (0,), ()
        )
        for i in range(len(MARKERS) + 1)
    ]
    spec = pages.RiskFigure("x", (), "", "")
    with pytest.raises(ValueError, match="share color"):
        pages.contrast_styles(arms, spec, {})


def test_pages_json_lists_every_page_in_order(
    pages: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every page of the map is listed, in map order, with what it drew."""

    def draw_page(*args: Any) -> Any:
        page = args[1]
        return None, [{"stem": spec.stem} for spec in page.figures]

    monkeypatch.setattr(pages, "draw_page", draw_page)
    pages.draw_all(tmp_path, tmp_path)
    listed = json.loads((tmp_path / "pages.json").read_text())
    assert [p["slug"] for p in listed["pages"]] == [p.slug for p in pages.PAGES]
    assert listed["pages"][0]["figures"][0]["stem"] == pages.PAGES[0].figures[0].stem


@pytest.mark.parametrize(
    ("setting", "n", "shaded"),
    [("periodic-poisson", 2, True), ("linear-drift-steep", 1, False)],
)
def test_stream_panel_draws_any_setting_above_its_risk_panels(
    pages: ModuleType, setting: str, n: int, shaded: bool
) -> None:
    """Each of ``n`` risk panels has a stream panel above it. A stream panel
    draws seed 0's stream of a setting, and shades task B's steps only on a
    switching setting. On steep drift it draws every fifth step."""
    import matplotlib.pyplot as plt

    figure, risks, samples = pages.task_grid(n)
    assert len(risks) == len(samples) == n
    ax = samples[0]
    pages.draw_tasks(ax, setting)
    for risk in risks:
        pages.shade_switching(risk, setting)
    drawn = sum(len(c.get_offsets()) for c in ax.collections)
    spec = pages.SETTINGS[setting]
    _, _, t = spec["generator"](
        spec["n_steps"],
        **spec["params"],
        samples_per_step=spec["samples_per_step"],
        random_state=0,
    )
    every = pages.DRIFT_EVERY if setting in pages.DRIFT else 1
    assert drawn == int(np.sum(t % every == 0))
    for axes in (ax, *risks):
        assert bool(axes.patches) is shaded
    plt.close(figure)


def test_the_risk_axis_follows_the_chance_level(pages: ModuleType) -> None:
    """The axis ends at 1.2 times chance: 0.6 for the 0-1 loss, and 1.2 for
    regression, whose chance level is 1. A Bayes level near 0 gets no tick."""
    import matplotlib.pyplot as plt

    cases = (
        (0.5, 0.1, 0.6, [0, 0.1, 0.5]),
        (0.5, 0.02275, 0.6, [0, 0.02275, 0.5]),
        (1.0, 0.01, 1.2, [0, 1]),
    )
    for chance, bayes, top, ticks in cases:
        figure, ax = plt.subplots()
        reference = {"chance": {"value": chance}, "bayes": {"value": bayes}}
        pages.risk_axis(ax, pages.reference_lines(ax, reference))
        assert ax.get_ylim() == pytest.approx((0, top))
        assert list(ax.get_yticks()) == ticks
        plt.close(figure)


def test_a_regression_stream_panel_draws_targets(pages: ModuleType) -> None:
    """The stream panel's height is the target, filled by the input's sign,
    and the targets of each sign center on its line."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import StepPatch

    spec = pages.SETTINGS["periodic-regression"]
    X, y, t = spec["generator"](spec["n_steps"], **spec["params"], random_state=0)
    figure, ax = plt.subplots()
    pages.draw_tasks(ax, "periodic-regression")
    hollow, filled = (np.asarray(c.get_offsets())[:, 1] for c in ax.collections)
    np.testing.assert_allclose(filled, y[X[:, 0] > 0])
    np.testing.assert_allclose(hollow, y[X[:, 0] < 0])
    assert ax.get_ylabel() == "Target"
    lines = [p for p in ax.patches if isinstance(p, StepPatch)]
    signs = np.where((t - 1) // 10 % 2, -1, 1)
    for line, side in zip(lines, (-1, 1), strict=True):
        keep = X[:, 0] * side > 0
        values, edges, _ = line.get_data()
        drawn = values[np.searchsorted(edges, t[keep]) - 1]
        np.testing.assert_allclose(drawn, side * signs[keep] * 1.5 * 0.6514)
        gaps = y[keep] - drawn
        # Each gap has a standard deviation of about 0.2, so the mean's is 0.015.
        assert abs(gaps.mean()) < 0.06
    assert ax.patches
    plt.close(figure)


def test_size_labels_name_parameters_or_tree_values(pages: ModuleType) -> None:
    """A legend size reads in thousands, as parameters for a network and as
    tree values for a forest."""
    assert pages.size_label(2786, False) == "3k parameters"
    assert pages.size_label(101892, False) == "100k parameters"
    assert pages.size_label(5124, True) == "5k tree values"


def test_weight_counts_read_the_settings_inputs(pages: ModuleType) -> None:
    """The hierarchical Markov setting's samples have two inputs, so its MLP's
    first layer is one input wider than on the other settings."""
    mlp = run(family="batch MLP", hidden_layer_sizes=[52])
    assert pages.weight_count(mlp) == 2 * 52 + 53 * 2
    assert pages.weight_count(mlp, "hierarchical-markov") == 3 * 52 + 53 * 2


def test_a_size_reads_the_settings_outputs(pages: ModuleType) -> None:
    """A size figure counts a regressor's one output, as its runs record."""
    mlp = run(family="batch MLP", hidden_layer_sizes=[32, 32])
    assert pages.size_of(mlp, "periodic-regression") == (1153.0, False)
    assert pages.size_of(mlp, "periodic-single") == (1186.0, False)


def test_hierarchical_markov_is_not_shaded(pages: ModuleType) -> None:
    """The setting has a period but three tasks, so no task B is shaded."""
    import matplotlib.pyplot as plt

    figure, ax = plt.subplots()
    pages.shade_switching(ax, "hierarchical-markov")
    assert not ax.patches
    plt.close(figure)


def test_the_hierarchical_figure_draws_its_stream_and_time_blind_line(
    pages: ModuleType,
) -> None:
    """The hierarchical Markov figure draws one stream, by quadrant, and the
    Bayes risk of a rule that does not read the step, ticked on the axis."""
    import matplotlib.pyplot as plt

    (page,) = [p for p in pages.PAGES if p.slug == "hierarchical-markov"]
    (spec,) = page.figures
    assert spec.tasks
    figure, _, drawn = pages.draw_risk(ROOT, spec)
    assert drawn == {"hierarchical-markov": list(spec.panels[0].arms)}
    (samples,) = [a for a in figure.axes if a.get_ylabel() == "Quadrant"]
    assert sum(len(dots.get_offsets()) for dots in samples.collections) == 500
    (ax,) = [a for a in figure.axes if a.get_lines()]
    labels = [line.get_label() for line in ax.get_lines()]
    assert pages.BLIND_LABEL in labels
    assert spec.blind in ax.get_yticks()
    plt.close(figure)


def test_architecture_figures_match_their_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The committed schematics are what experiments/draw_architectures.py
    draws, so a change to the script redraws them. Each file embeds the glyphs
    its text uses, and no font lacks one."""
    import importlib.util

    from fontTools.ttLib import TTFont

    from prolearn import _draw

    path = ROOT / "experiments" / "draw_architectures.py"
    spec = importlib.util.spec_from_file_location("draw_architectures", path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "HERE", tmp_path)
    committed = ROOT / "docs" / "algorithms" / "architectures"
    names = sorted(p.stem for p in committed.glob("*.svg"))
    assert names

    def without_fonts(path: Path) -> str:
        # zlib builds compress the embedded fonts to different bytes.
        return re.sub(r"base64,[^)]*", "", path.read_text())

    glyphs = {
        family: {chr(code) for code in TTFont(path).getBestCmap() or ()}
        for family, path in _draw.FONT_FILES.items()
    }
    for name in names:
        getattr(module, name)()
        drawn, kept = tmp_path / f"{name}.svg", committed / f"{name}.svg"
        assert without_fonts(drawn) == without_fonts(kept), name
        used = _draw.drawn_characters(kept.read_text())
        assert _draw.BODY_FAMILY in used, name
        for family, characters in used.items():
            assert characters <= glyphs[family], (name, characters - glyphs[family])


def test_the_legend_fits_the_figure_with_its_sizes(pages: ModuleType) -> None:
    """The legend is measured with each label's size written in, so long
    names with sizes fold into fewer columns and stay inside the figure."""
    from matplotlib.lines import Line2D

    from prolearn import _draw

    names = [f"A learner with a long name {i}" for i in range(4)]
    with _draw.style():
        figure = pages.plt.figure(figsize=(7, 3), layout="constrained")
    pages.fitted_legend(
        figure,
        {name: Line2D([], []) for name in names},
        [[name] for name in names],
        sizes=dict.fromkeys(names, "100k parameters"),
    )
    (box,) = figure.legends
    figure.canvas.draw()
    assert box.get_window_extent().width <= figure.bbox.width
    texts = {text.get_text() for text in box.get_texts()}
    assert {f"{name}, 100k parameters" for name in names} <= texts
    pages.plt.close(figure)


def test_quadrant_height_orders_the_generators_quadrants(pages: ModuleType) -> None:
    """Each quadrant fills its own band, in the generator's order, so task
    ``k`` gives band ``k`` label 0 and band ``k + 1`` label 1."""
    X = [[-1.5, 1.2], [-1.2, -1.5], [1.5, -1.2], [1.2, 1.5]]
    assert np.floor(pages.quadrant_height(np.array(X))).tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("order", [(0, 1, 2), (1, 2, 0)])
def test_the_control_figure_draws_the_middle_seed_and_the_levels(
    pages: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    order: tuple[int, ...],
) -> None:
    """The control figure draws the best policy's path, the path of the seed in
    the middle by loss after the warm-up, and the median loss as the runs hold
    it, with the three levels."""
    import matplotlib.pyplot as plt

    n_steps, grid = 1000, [100, 500, 1000]
    # Seed 1 is in the middle only by mean loss after the warm-up. Seed 0 is by
    # the mean over every checkpoint, and seed 2 by the first or the last one.
    losses = ((0.0, -0.6, -0.4), (9.0, -0.2, -1.8), (0.5, -1.6, -1.4))
    runs = [
        {
            "algorithm": "DQN",
            "family": "online MLP",
            "seed": seed,
            "checkpoints": grid,
            "positions": [seed] * n_steps,
            "series": [
                {"t": t, "prospective_risk": risk}
                for t, risk in zip(grid, risks, strict=True)
            ],
        }
        for seed, risks in ((seed, losses[seed]) for seed in order)
    ]
    reference = {"bayes": {"value": -2.4}, "chance": {"value": -0.35}}

    def arm_result(root: Path, setting: str, arm: str) -> dict[str, Any]:
        return {"runs": runs, "reference": reference}

    monkeypatch.setattr(pages, "arm_result", arm_result)
    (page,) = [p for p in pages.PAGES if p.slug == "control"]
    figure, note, drawn = pages.draw_control(tmp_path, page.figures[0])
    assert drawn == {"foraging": ["dqn"]}
    assert "3 seeds" in note
    top, middle, bottom = figure.axes
    best = list(top.get_lines()[0].get_ydata())
    assert best[0] == 1
    assert set(best[:40]) == {1, 2, 3, 4, 5}
    assert set(middle.get_lines()[0].get_ydata()) == {1}
    *levels, curve = bottom.get_lines()
    assert [line.get_ydata()[0] for line in levels] == pytest.approx(
        [-0.35, -1.2424, -2.4], abs=1e-4
    )
    assert list(curve.get_ydata()) == [0.5, -0.6, -1.4]
    plt.close(figure)


def test_a_control_figure_with_no_runs_is_not_drawn(
    pages: ModuleType, tmp_path: Path
) -> None:
    """Before its runs land, a control figure is absent and its page says so."""
    (page,) = [p for p in pages.PAGES if p.slug == "control"]
    assert pages.draw_control(tmp_path, page.figures[0]) == (None, "", {"foraging": []})

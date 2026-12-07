"""Tests for the script that draws the result pages from one map of arms."""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType
from typing import Any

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

    def arm_result(root: Path, setting: str, arm: str, candidate: bool = False) -> Any:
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
    tree = run(family="online ARF", series=[{"parameters": {"value": 7}}])
    assert pages.size_of(tree) == (7.0, True)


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
        entry = json.loads(stored.read_text())["run"]
        count = pages.weight_count(entry)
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


def test_generality_cells(pages: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cell says cannot run, not run, fails, or works with the encodings
    that work."""
    late = {"works": 0.0, "fails": 0.5}

    def result(kind: str) -> dict[str, Any]:
        runs = [
            {"series": [{"t": 10, "prospective_risk": late[kind] + 0.01 * s}]}
            for s in range(3)
        ]
        return {"runs": runs, "reference": {"chance": {"value": 0.5}}}

    found = {
        "batch-mlp-harmonic": result("fails"),
        "batch-mlp-monomial-ahead": result("works"),
        "batch-gbt-harmonic": result("fails"),
    }
    monkeypatch.setattr(pages, "arm_result", looking_up(found))
    rows = {
        f"{section} {label}": (batch,)
        for section, table in pages.GENERALITY_SECTIONS
        for label, batch, _ in table
    }
    rows["DeepAR"] = rows["Forecasters DeepAR"]
    rows["Pro-Forest (Fourier)"] = rows["Forests Fourier"]
    rows["Pro-MLP (Fourier)"] = rows["MLPs Fourier"]
    rows["Pro-MLP (monomial)"] = rows["MLPs monomial"]
    here = Path(".")
    assert pages.verdict(here, "periodic-poisson", rows["DeepAR"]) == "cannot run"
    assert pages.verdict(here, "periodic-single", rows["DeepAR"]) == "not run"
    assert pages.verdict(here, "periodic-single", rows["Pro-Forest (Fourier)"]) == (
        "fails"
    )
    assert pages.verdict(here, "periodic-single", rows["Pro-MLP (monomial)"]) == (
        "works"
    )
    # A learner of several arms names the encodings that work.
    both = rows["Pro-MLP (Fourier)"] + rows["Pro-MLP (monomial)"]
    assert pages.verdict(here, "periodic-single", both) == "works (monomial)"


def test_the_map_names_known_arms_and_settings(pages: ModuleType) -> None:
    """Every arm of the map is one run_settings.py knows, on a setting with a title,
    and the one-sample settings agree with the run script's."""
    from run_settings import ARMS, SETTINGS

    for _, setting, arm in pages.pages_and_arms():
        assert arm in ARMS
        assert setting in pages.SETTING_TITLES
    for name, one in pages.ONE_SAMPLE.items():
        if name in SETTINGS:
            assert (SETTINGS[name]["samples_per_step"] == 1) == one


def test_generality_marks(pages: ModuleType) -> None:
    """Each verdict becomes its colored mark, keeping the encodings named."""
    assert pages.mark("works (monomial, Legendre)") == "🟢 monomial, Legendre"
    assert pages.mark("works") == "🟢"
    assert pages.mark("fails") == "🔴"
    assert pages.mark("cannot run") == "\u2013"
    assert pages.mark("not run") == "\u2013"


def test_the_bar_is_chance_on_switching_and_the_midway_boundary_on_drift(
    pages: ModuleType,
) -> None:
    """On drift, a learner without time tracks the classes, so the bar is the
    risk of a boundary fitted midway, not chance."""
    switching = {"reference": {"chance": {"value": 0.5}}}
    drift = {
        "reference": {"chance": {"value": 0.5}},
        "setting": {"params": {"slope": 0.4}},
        "runs": [{"horizon": 50}],
    }
    assert pages.bar("periodic-poisson", switching) == 0.5
    assert pages.bar("linear-drift-steep", drift) == pytest.approx(0.242)


def test_contrast_styles_mark_family_contrast_and_size(pages: ModuleType) -> None:
    """Color is the family's, unshaded. The figure's dashed arms are dashed,
    its thin arms thin and the rest thick, and only arms that share all three
    take a marker."""
    from prolearn import _draw

    def arm(name: str, family: str, features: str | None, mode: str) -> Any:
        return _draw.Arm(name, family, features, mode, (0,), ())

    arms = [
        arm("Pro-TF", "batch Transformer", "harmonic", "batch"),
        arm("RoPE-TF", "batch Transformer", "rotary", "batch"),
        arm("TF", "batch Transformer", None, "batch"),
        arm("Pro-TF (small)", "batch Transformer", "harmonic", "batch"),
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
    assert look["TF"][1] == "--"
    assert {look[n][1] for n in ("Pro-TF", "RoPE-TF", "Pro-TF (small)")} == {"-"}
    assert look["Pro-TF (small)"][3] == pages.THIN
    assert look["Pro-TF"][3] == look["TF"][3] == pages.THICK
    # Pro-TF and RoPE-TF share color, style and width, so one takes a marker.
    assert look["Pro-TF"][2] == ""
    assert look["RoPE-TF"][2] != ""
    assert look["TF"][2] == ""
    assert look["Pro-TF (small)"][2] == ""


def test_contrast_styles_refuse_more_arms_than_markers(pages: ModuleType) -> None:
    """Arms that share color, line style and width each need a marker of their
    own, so one more arm than there are markers is an error, not a reused
    marker."""
    from prolearn import _draw
    from prolearn.plotting import MARKERS

    arms = [
        _draw.Arm(f"Pro-TF {i}", "batch Transformer", "harmonic", "batch", (0,), ())
        for i in range(len(MARKERS) + 1)
    ]
    spec = pages.RiskFigure("x", (), "", "")
    with pytest.raises(ValueError, match="share color"):
        pages.contrast_styles(arms, spec, {})


def planned(algorithm: str, seed: int, reached: int) -> dict[str, Any]:
    """A run's entry planned to four checkpoints, that reached ``reached``."""
    return {
        "algorithm": algorithm,
        "family": algorithm,
        "mode": "batch",
        "time_features": None,
        "seed": seed,
        "checkpoints": [0, 1, 2, 3],
        "series": [{"t": t} for t in range(reached)],
    }


def test_a_candidate_draws_arms_not_dropped_with_seeds_so_far(
    pages: ModuleType, tmp_path: Path
) -> None:
    """The published draw takes shown arms' finished seeds. The candidate
    takes every arm not dropped, unfinished seeds too, cut to the checkpoints
    all its seeds reached, and lists which seeds finished."""
    from result_folders import export_result, write_status

    nothing: dict[str, Any] = {}
    header = {
        "setting": {"name": "periodic-poisson", "params": nothing},
        "reference": nothing,
        "resources": nothing,
    }
    arms = {
        "batch-mlp": [planned("MLP", 0, 4), planned("MLP", 1, 2)],
        "batch-gbt": [planned("Forest", 0, 4)],
        "batch-mlp-harmonic": [planned("Pro-MLP", 0, 4)],
    }
    for arm, runs in arms.items():
        export_result({**header, "runs": runs}, tmp_path, lambda run, a=arm: a)
    write_status(
        tmp_path,
        "periodic-poisson",
        {"batch-mlp": "shown", "batch-gbt": "dropped: no"},
    )
    setting = "periodic-poisson"
    published = pages.arm_seeds(tmp_path, setting, "batch-mlp")
    assert published == {"seeds": [0], "finished": [0], "reached": 3}
    assert pages.arm_seeds(tmp_path, setting, "batch-mlp-harmonic") is None
    candidate = pages.arm_seeds(tmp_path, setting, "batch-mlp", candidate=True)
    assert candidate == {"seeds": [0, 1], "finished": [0], "reached": 1}
    assert pages.arm_seeds(tmp_path, setting, "batch-gbt", candidate=True) is None
    assert pages.arm_seeds(tmp_path, setting, "batch-mlp-harmonic", candidate=True)
    assert pages.arm_seeds(tmp_path, "linear-drift-steep", "batch-mlp", True) is None
    # The map names batch-mlp and batch-mlp-harmonic on periodic-poisson, so
    # only an arm it does not name is unplaced.
    export_result(
        {**header, "runs": [planned("Mystery", 0, 4)]}, tmp_path, lambda run: "zz"
    )
    assert pages.unplaced(tmp_path) == {
        setting: {"zz": {"seeds": [0], "finished": [0], "reached": 3}}
    }
    pages.arm_result.cache_clear()


def test_a_figure_the_site_draws_the_same_is_not_drawn_again(
    pages: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A candidate figure whose arms and seeds match the published one keeps
    the published file, and a stale candidate of it is removed. One that
    differs is drawn, and pages.json lists both, in page order."""
    import matplotlib.pyplot as plt

    seeds = {"seeds": [0], "finished": [0], "reached": 3}
    panels = {
        "same": [{"setting": "s", "arms": {"batch-mlp": seeds}}],
        "new": [{"setting": "s", "arms": {"batch-mlp": seeds, "batch-gbt": seeds}}],
    }
    drawn: list[str] = []

    def figure_panels(root: Path, spec: Any, candidate: bool = False) -> Any:
        return panels[spec.stem]

    def draw_risk(root: Path, spec: Any, candidate: bool = False) -> Any:
        drawn.append(spec.stem)
        return plt.figure(), "Curves show 1 seed.", {"s": ["batch-mlp"]}

    monkeypatch.setattr(pages, "figure_panels", figure_panels)
    monkeypatch.setattr(pages, "draw_risk", draw_risk)
    panel = pages.Panel("s", ("batch-mlp",))
    page = pages.Page(
        "p",
        (
            pages.RiskFigure("same", (panel,), "Same.", ""),
            pages.RiskFigure("new", (panel,), "New.", ""),
        ),
    )
    site = tmp_path / "site.json"
    site.write_text(
        json.dumps(
            {
                "pages": [
                    {
                        "slug": "p",
                        "figures": [
                            {
                                "stem": "same",
                                "file": "same.svg",
                                "caption": "Same. Curves show 1 seed.",
                                "panels": panels["same"],
                            }
                        ],
                    }
                ]
            }
        )
    )
    (tmp_path / "same.svg").write_text("<svg/>")
    published = pages.published_figures(site)
    _, entries = pages.draw_page(tmp_path, page, tmp_path, True, published)
    assert drawn == ["new"]
    assert not (tmp_path / "same.svg").exists()
    assert (tmp_path / "new.svg").exists()
    assert entries == [
        {
            "stem": "same",
            "panels": panels["same"],
            "file": "same.svg",
            "caption": "Same. Curves show 1 seed.",
            "same": True,
        },
        {
            "stem": "new",
            "panels": panels["new"],
            "file": "new.svg",
            "caption": "New. Curves show 1 seed.",
            "same": False,
        },
    ]


def test_pages_json_lists_every_page_in_order(
    pages: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every page of the map is listed, in map order, with what it drew."""

    def draw_page(*args: Any) -> Any:
        page = args[1]
        return None, [{"stem": spec.stem} for spec in page.figures]

    def generality(root: Path, candidate: bool = False) -> str:
        return ""

    monkeypatch.setattr(pages, "draw_page", draw_page)
    monkeypatch.setattr(pages, "generality", generality)
    pages.draw_all(tmp_path, tmp_path, candidate=True)
    listed = json.loads((tmp_path / "pages.json").read_text())
    assert listed["candidate"] is True
    assert [p["slug"] for p in listed["pages"]] == [p.slug for p in pages.PAGES]
    assert listed["pages"][0]["figures"][0]["stem"] == pages.PAGES[0].figures[0].stem


def test_a_candidate_never_draws_into_the_docs_figures(
    pages: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--candidate without its own --out stops before drawing, since it
    removes the figures it matches."""
    import sys

    monkeypatch.setattr(sys, "argv", ["draw_pages.py", "--candidate"])

    def draw_all(*args: Any) -> None:
        pytest.fail("drew")

    monkeypatch.setattr(pages, "draw_all", draw_all)
    with pytest.raises(SystemExit):
        pages.main()

"""Tests for drawing figures from result files.

Every figure is drawn from synthetic files written with ``write_result``, and
the tests read the drawn artists, not pixels.
"""

from __future__ import annotations

import base64
import builtins
import io
import itertools
import json
import logging
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
from fontTools.ttLib import TTFont
from hypothesis import given, settings
from hypothesis import strategies as st
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_hex, to_rgb
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.text import Text
from numpy.typing import NDArray

from prolearn import plotting
from prolearn.plotting import (
    FAMILY_COLORS,
    MARKERS,
    MODE_STYLES,
    SINGLE_FAMILY_COLOR,
    VARIANT_TINT,
    save_svg,
)
from prolearn.plotting import plot_paired_differences as plot_paired_file
from prolearn.plotting import plot_risk as plot_risk_file
from prolearn.resources import ResourceMeter
from prolearn.results import read_result, write_result

BACKGROUND = "#05070b"
INK = "#f4f7fb"
MUTED = "#a6b2c4"
SVG = "{http://www.w3.org/2000/svg}"
FONT_FACE = re.compile(
    r"@font-face \{font-family: '([^']+)'; font-weight: (\d+); "
    r"src: url\(data:font/woff;base64,([A-Za-z0-9+/=]+)\) format\('woff'\);\}"
)
LOG_CHECKPOINTS = (20, 50, 100, 500, 1000)
STEP_CHECKPOINTS = (1, 2, 3, 4, 5)


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    """Close figures."""
    yield
    plt.close("all")


@pytest.fixture(autouse=True)
def _validate_each_result_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate each distinct result once per process, not at every draw.

    Most tests draw the same synthetic results, and a check against the
    schema takes about 40 ms. A result that fails is checked every time, so
    each refusal still raises.
    """
    from prolearn import _draw, results

    check = results._validate

    def validate(result: dict[str, Any]) -> None:
        key = json.dumps(result, sort_keys=True, default=repr)
        if key not in _VALID:
            check(result)
            _VALID.add(key)

    monkeypatch.setattr(_draw, "_validate", validate)
    monkeypatch.setattr(results, "_validate", validate)


_VALID: set[str] = set()
"""The results :func:`_validate_each_result_once` has found valid."""


@pytest.fixture(scope="module")
def resources() -> dict[str, Any]:
    """A resources block, fixed, since no test here reads what it measured."""
    return {
        "energy": {
            "source": None,
            "idle_watts": {"value": None, "status": "absent"},
            "other_load": True,
        },
        "hardware": {"chip": "test", "gpu": None, "memory_bytes": 1, "os": "test"},
        "versions": {
            "python": "3",
            "prolearn": "0",
            "numpy": "2",
            "scikit-learn": "1",
            "torch": None,
            "jsonschema": "4",
            "zeus": None,
        },
        "git": {"sha": "0" * 40, "dirty": False},
        "environment": {"torch_threads": 1, "uv_lock_sha256": "0" * 64},
    }


def reading(value: float | None) -> dict[str, Any]:
    """Reading."""
    return {"value": value, "status": "absent" if value is None else "measured"}


def make(
    resources: dict[str, Any],
    *,
    algorithm: str = "with time",
    family: str = "batch MLP",
    time_features: str | None = "harmonic",
    mode: str = "batch",
    seed: int = 0,
    checkpoints: Sequence[int] = LOG_CHECKPOINTS,
    risks: Sequence[float] | None = None,
    instantaneous: Sequence[float | None] | None = None,
    flops: Sequence[float | None] | None = None,
    chance: float | None = 0.5,
    bayes: float | None = 0.1,
    setting: str = "synthetic",
    spacing: str | None = None,
) -> dict[str, Any]:
    """One synthetic result file."""
    n = len(checkpoints)
    risks = risks if risks is not None else [0.4 - 0.01 * seed] * n
    instantaneous = instantaneous if instantaneous is not None else risks
    flops = flops if flops is not None else [1e6 * (i + 1) for i in range(n)]
    series = []
    for i, t in enumerate(checkpoints):
        record: dict[str, Any] = {
            "t": t,
            "prospective_risk": risks[i],
            "instantaneous_risk": instantaneous[i],
        }
        for key in (
            "train_seconds",
            "updates",
            "inference_flops",
            "inference_seconds",
            "peak_memory_bytes",
            "state_bytes",
        ):
            record[key] = reading(1.0)
        for key in (
            "train_joules",
            "inference_joules",
            "device_peak_memory_bytes",
            "python_peak_memory_bytes",
        ):
            record[key] = reading(None)
        record["train_flops"] = reading(flops[i])
        series.append(record)

    def level(value: float | None) -> dict[str, Any]:
        """Level."""
        return (
            {"value": value}
            if value is not None
            else {"value": None, "reason": "no closed form on this setting"}
        )

    return {
        "schema_version": 1,
        "run": {
            "setting": {"name": setting, "params": {}},
            "algorithm": algorithm,
            "family": family,
            "time_features": time_features,
            "mode": mode,
            "seed": seed,
            "checkpoints": list(checkpoints),
            **({"checkpoint_spacing": spacing} if spacing is not None else {}),
        },
        "series": series,
        "reference": {"bayes": level(bayes), "chance": level(chance)},
        "resources": resources,
    }


def bundle(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One setting's file from single runs, with the first run's setting."""
    if not results:
        return {"schema_version": 2, "runs": []}
    first = results[0]
    return {
        "schema_version": 2,
        "setting": first["run"]["setting"],
        "reference": first["reference"],
        "resources": first["resources"],
        "runs": [
            {
                **{k: v for k, v in r["run"].items() if k != "setting"},
                "series": r["series"],
            }
            for r in results
        ],
    }


def as_file(results: Any) -> Mapping[str, Any]:
    """A setting's file as is, or one made from single runs."""
    return results if isinstance(results, Mapping) else bundle(results)


def plot_risk(results: Any, **kwargs: Any) -> tuple[Figure, str]:
    """Draw risk from a setting's file or from single runs."""
    return plot_risk_file(as_file(results), **kwargs)


def plot_paired_differences(results: Any, **kwargs: Any) -> tuple[Figure, str]:
    """Draw paired differences from a setting's file or from single runs."""
    return plot_paired_file(as_file(results), **kwargs)


def through_files(tmp_path: Path, results: list[dict[str, Any]]) -> dict[str, Any]:
    """Write and read the setting's file, as a real figure would get it."""
    return read_result(write_result(tmp_path / "setting.json", bundle(results)))


def two_arms(
    resources: dict[str, Any], n_seeds: int = 5, **kwargs: Any
) -> list[dict[str, Any]]:
    """Seeds of a time arm and its time-ablated twin, in one family."""
    return [make(resources, seed=s, **kwargs) for s in range(n_seeds)] + [
        make(
            resources,
            algorithm="without time",
            time_features=None,
            seed=s,
            risks=[0.45] * len(kwargs.get("checkpoints", LOG_CHECKPOINTS)),
            **{k: v for k, v in kwargs.items() if k != "risks"},
        )
        for s in range(n_seeds)
    ]


def data(line: Line2D, which: str) -> NDArray[np.float64]:
    """A line's x or y data as a float array."""
    values = line.get_xdata() if which == "x" else line.get_ydata()
    return np.asarray(values, dtype=float)


def curves(ax: Axes) -> dict[str, Line2D]:
    """The labeled median lines of a panel, by label."""
    return {
        str(line.get_label()): line
        for line in ax.get_lines()
        if not str(line.get_label()).startswith("_")
    }


def unlabeled(ax: Axes) -> list[Line2D]:
    """Unlabeled."""
    return [line for line in ax.get_lines() if str(line.get_label()).startswith("_")]


def bands(ax: Axes) -> list[PolyCollection]:
    """Bands."""
    return [c for c in ax.collections if isinstance(c, PolyCollection)]


def tick_values(ax: Axes, which: str) -> list[float]:
    """Tick values."""
    axis = ax.xaxis if which == "x" else ax.yaxis
    return [float(v) for v in axis.get_majorticklocs()]


@pytest.mark.slow
def test_risk_has_two_panels_with_shared_y(
    tmp_path: Path, resources: dict[str, Any]
) -> None:
    """Prospective and instantaneous risk sit side by side on one y scale."""
    figure, _ = plot_risk(through_files(tmp_path, two_arms(resources)))
    left, right = figure.axes
    assert left.get_title() == "Prospective risk"
    assert right.get_title() == "Instantaneous risk"
    assert left.get_ylim() == right.get_ylim()
    assert left.get_shared_y_axes().joined(left, right)


def test_risk_without_instantaneous_has_one_panel(resources: dict[str, Any]) -> None:
    """With instantaneous=False, one panel draws prospective risk over time."""
    risks = [0.5, 0.4, 0.3, 0.2, 0.1]
    run = make(resources, risks=risks, instantaneous=[0.9] * 5)
    figure, _ = plot_risk([run], instantaneous=False)
    (ax,) = figure.axes
    assert ax.get_ylabel() == "Prospective risk"
    assert ax.get_xscale() == "linear"
    np.testing.assert_allclose(data(curves(ax)["with time"], "y"), risks)
    _, given = plt.subplots()
    figure, _ = plot_risk([run], instantaneous=False, ax=given)
    assert figure.axes == [given]
    with pytest.raises(ValueError, match="1 axes"):
        plot_risk([run], instantaneous=False, ax=plt.subplots(1, 2)[1])


def test_single_model_is_red_and_markers_tell_arms_apart(
    resources: dict[str, Any],
) -> None:
    """With one model, both arms are red, and the second has the first marker."""
    figure, _ = plot_risk(two_arms(resources))
    lines = curves(figure.axes[0])
    assert to_hex(lines["with time"].get_color()) == SINGLE_FAMILY_COLOR.lower()
    assert to_hex(lines["without time"].get_color()) == SINGLE_FAMILY_COLOR.lower()
    assert lines["with time"].get_marker() in ("None", None, "")
    assert lines["without time"].get_marker() == "x"


def test_families_keep_fixed_colors(resources: dict[str, Any]) -> None:
    """Across families, each family takes its color from the table."""
    results = [
        make(resources, algorithm=family, family=family, seed=0)
        for family in FAMILY_COLORS
    ]
    figure, _ = plot_risk(results)
    lines = curves(figure.axes[0])
    for family, color in FAMILY_COLORS.items():
        assert to_hex(lines[family].get_color()) == color.lower()


def test_palette_replaces_family_colors_by_algorithm(
    resources: dict[str, Any],
) -> None:
    """A palette colors the arms it names and leaves the line style alone."""
    from prolearn import _draw

    results = [
        make(resources, algorithm="a", mode="batch", time_features=None),
        make(resources, algorithm="b", mode="online", time_features=None),
    ]
    figure, _ = _draw.plot_risk(
        as_file(results),
        against="t",
        instantaneous=False,
        ax=None,
        palette={"a": "#123456"},
    )
    lines = curves(figure.axes[0])
    assert to_hex(lines["a"].get_color()) == "#123456"
    assert to_hex(lines["b"].get_color()) == SINGLE_FAMILY_COLOR.lower()
    assert lines["a"].get_linestyle() == "--"
    assert lines["a"].get_marker() in ("None", None, "")
    assert lines["b"].get_linestyle() == "-"


def test_batch_and_online_share_a_color() -> None:
    """Each online family follows its batch counterpart, in its color.

    A model may have a batch family alone, as a pretrained forecaster does,
    and each model has a color of its own.
    """
    families = list(FAMILY_COLORS)
    batches = [f for f in families if f.split()[0] == "batch"]
    for i, family in enumerate(families):
        assert family.split()[0] in ("batch", "online")
        if family.split()[0] == "online":
            assert families[i - 1].split()[0] == "batch"
            assert FAMILY_COLORS[family] == FAMILY_COLORS[families[i - 1]]
    assert len(set(FAMILY_COLORS.values())) == len(batches)


@pytest.mark.parametrize(("mode", "style"), [("batch", "--"), ("online", "-")])
def test_mode_sets_line_style(mode: str, style: str, resources: dict[str, Any]) -> None:
    """Batch arms are dashed and online arms solid, the seeds' lines too."""
    assert MODE_STYLES[mode] == style
    figure, _ = plot_risk([make(resources, mode=mode, seed=s) for s in range(2)])
    ax = figure.axes[0]
    assert curves(ax)["with time"].get_linestyle() == style
    seeds = [ln for ln in unlabeled(ax) if ln.get_linewidth() < 1]
    assert len(seeds) == 2
    assert {ln.get_linestyle() for ln in seeds} == {style}


@pytest.mark.parametrize("features", ["harmonic", None, "rotary", "polynomial"])
def test_time_features_set_no_marker(
    features: str | None, resources: dict[str, Any]
) -> None:
    """An arm alone in its color and line style has no marker, whatever its
    time features."""
    results = [make(resources, time_features=features, seed=s) for s in range(2)]
    figure, _ = plot_risk(results)
    ax = figure.axes[0]
    assert curves(ax)["with time"].get_marker() in ("None", None, "")
    seeds = [ln for ln in unlabeled(ax) if ln.get_linewidth() < 1]
    assert len(seeds) == 2
    assert all(ln.get_marker() in ("None", None, "") for ln in seeds)


def test_markers_mark_only_shared_styles(resources: dict[str, Any]) -> None:
    """Markers go to the second and later arms of a shared color and line
    style, in order, on the mean curve alone."""
    results = [
        make(resources, algorithm=name, time_features=features, seed=s)
        for name, features in (("a", None), ("b", "harmonic"), ("c", None))
        for s in range(2)
    ]
    figure, _ = plot_risk(results)
    ax = figure.axes[0]
    lines = curves(ax)
    assert [lines[n].get_marker() for n in "abc"] == ["None", "x", "o"]
    seeds = [ln for ln in unlabeled(ax) if ln.get_linewidth() < 1]
    assert all(ln.get_marker() in ("None", None, "") for ln in seeds)


def test_markers_and_styles_leave_dotted_to_chance() -> None:
    """No mode is dotted, which the chance line uses, and markers differ."""
    assert ":" not in MODE_STYLES.values()
    assert MARKERS[0] == ""
    assert len(set(MARKERS)) == len(MARKERS)


def test_mean_and_interval_from_ten_seeds(resources: dict[str, Any]) -> None:
    """From 10 seeds, each curve is the mean with its 95% interval as a band."""
    rng = np.random.default_rng(0)
    risks = rng.uniform(0.1, 0.5, size=(10, len(LOG_CHECKPOINTS)))
    results = [
        make(resources, seed=s, risks=list(map(float, risks[s]))) for s in range(10)
    ]
    figure, caption = plot_risk(results)
    ax = figure.axes[0]
    line = curves(ax)["with time"]
    np.testing.assert_allclose(data(line, "y"), risks.mean(axis=0))
    np.testing.assert_allclose(data(line, "x"), LOG_CHECKPOINTS)
    assert line.get_linewidth() > mpl.rcParamsDefault["lines.linewidth"]
    (band,) = bands(ax)
    vertices = np.asarray(band.get_paths()[0].vertices, dtype=float)
    half = 1.96 * risks.std(axis=0, ddof=1) / np.sqrt(len(risks))
    low, high = risks.mean(axis=0) - half, risks.mean(axis=0) + half
    for t, lo, hi in zip(LOG_CHECKPOINTS, low, high, strict=True):
        at_t = vertices[np.isclose(vertices[:, 0], t), 1]
        assert np.isclose(at_t.min(), lo)
        assert np.isclose(at_t.max(), hi)
    assert band.get_alpha() == pytest.approx(0.2)
    assert not [ln for ln in unlabeled(ax) if ln.get_color() == line.get_color()]
    assert "mean over 10 seeds per arm" in caption
    assert "95% interval" in caption


@pytest.mark.parametrize("n_seeds", [1, 2, 5, 9])
def test_mean_and_thin_seed_lines_below_ten(
    n_seeds: int, resources: dict[str, Any]
) -> None:
    """Below 10 seeds, the mean comes with each seed as a thin line."""
    rng = np.random.default_rng(n_seeds)
    risks = rng.choice([0.2, 0.8], size=(n_seeds, len(LOG_CHECKPOINTS)))
    results = [
        make(resources, seed=s, risks=list(map(float, risks[s])))
        for s in range(n_seeds)
    ]
    figure, caption = plot_risk(results)
    ax = figure.axes[0]
    median = curves(ax)["with time"]
    np.testing.assert_allclose(data(median, "y"), risks.mean(axis=0))
    assert f"the mean over {n_seeds} seeds" in caption
    seeds = [
        ln
        for ln in unlabeled(ax)
        if ln.get_color() == median.get_color() and ln.get_linestyle() == "--"
    ]
    assert len(seeds) == n_seeds
    assert all(ln.get_linewidth() < median.get_linewidth() for ln in seeds)
    assert not bands(ax)
    assert "Thin lines show each seed" in caption


def test_reference_lines(resources: dict[str, Any]) -> None:
    """Chance is thin muted gray dotted, Bayes thin dashed in the ink."""
    figure, caption = plot_risk([make(resources)])
    for ax in figure.axes:
        lines = curves(ax)
        chance, bayes = lines["Chance"], lines["Bayes-optimal"]
        assert list(data(chance, "y")) == [0.5, 0.5]
        assert to_hex(chance.get_color()) == MUTED
        assert chance.get_linestyle() == ":"
        assert list(data(bayes, "y")) == [0.1, 0.1]
        assert to_hex(bayes.get_color()) == INK
        assert bayes.get_linestyle() == "--"
    assert "Bayes" not in caption


def test_missing_bayes_goes_in_caption(resources: dict[str, Any]) -> None:
    """Missing bayes goes in caption."""
    figure, caption = plot_risk([make(resources, bayes=None)])
    assert "Bayes-optimal" not in curves(figure.axes[0])
    assert caption.endswith("Bayes level not shown: no closed form on this setting.")


def test_refuses_without_chance(resources: dict[str, Any]) -> None:
    """Refuses without chance."""
    with pytest.raises(ValueError, match="chance level"):
        plot_risk([make(resources, chance=None)])
    with pytest.raises(ValueError, match="chance level"):
        plot_paired_differences(two_arms(resources, chance=None))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"family": "forest"}, "no fixed color"),
        ({"time_features": "wavelet"}, "no fixed shade"),
        ({"mode": "frozen"}, "no line style"),
    ],
)
def test_refusals(
    change: dict[str, Any], message: str, resources: dict[str, Any]
) -> None:
    """Refusals."""
    results = [make(resources), make(resources, seed=1, **change)]
    with pytest.raises(ValueError, match=message):
        plot_risk(results)


def test_refuses_seeds_with_other_checkpoints(resources: dict[str, Any]) -> None:
    """Refuses seeds with other checkpoints."""
    results = [
        make(resources),
        make(resources, seed=1, checkpoints=(20, 50, 100, 500, 2000)),
    ]
    with pytest.raises(ValueError, match="other checkpoints"):
        plot_risk(results)


def test_refuses_repeated_seed(resources: dict[str, Any]) -> None:
    """Refuses repeated seed."""
    with pytest.raises(ValueError, match="repeats the arm and seed"):
        plot_risk([make(resources), make(resources)])


def test_refuses_invalid_file(resources: dict[str, Any]) -> None:
    """Refuses invalid file."""
    result = bundle([make(resources)])
    del result["resources"]
    with pytest.raises(ValueError, match="invalid result"):
        plot_risk(result)
    with pytest.raises(ValueError, match="invalid result"):
        plot_risk([])
    with pytest.raises(ValueError, match="against must be one of"):
        plot_risk([make(resources)], against="seconds")


def test_log_spaced_checkpoints_draw_a_linear_time_axis(
    resources: dict[str, Any],
) -> None:
    """Time is on a linear axis, whatever the checkpoints' spacing."""
    for spacing in ("log", None):
        results = [make(resources, spacing=spacing)]
        for figure in (
            plot_risk(results)[0],
            plot_paired_differences(two_arms(resources))[0],
        ):
            for ax in figure.axes:
                assert ax.get_xscale() == "linear"
            plt.close(figure)


def test_every_step_axis_is_linear(resources: dict[str, Any]) -> None:
    """Every step axis is linear."""
    figure, _ = plot_risk([make(resources, checkpoints=STEP_CHECKPOINTS)])
    ax = figure.axes[0]
    assert ax.get_xscale() == "linear"
    assert tick_values(ax, "x") == [1.0, 5.0]
    assert ax.get_xlabel() == "Time step"


def test_y_axis_reaches_the_highest_curve(resources: dict[str, Any]) -> None:
    """Y axis reaches the highest curve."""
    figure, _ = plot_risk([make(resources, risks=[0.9, 0.8, 0.7, 0.6, 0.5])])
    assert figure.axes[0].get_ylim() == (0.0, 0.9)


def test_null_instantaneous_risk_is_a_gap(resources: dict[str, Any]) -> None:
    """Null instantaneous risk is a gap."""
    figure, _ = plot_risk([make(resources, instantaneous=[None, 0.3, 0.3, 0.3, 0.3])])
    line = curves(figure.axes[1])["with time"]
    assert math.isnan(data(line, "y")[0])


def test_against_flops(resources: dict[str, Any]) -> None:
    """One panel, prospective risk against the median cumulative FLOPs."""
    results = [
        make(resources, seed=s, flops=[1e6 * (i + 1) * (s + 1) for i in range(5)])
        for s in range(5)
    ]
    figure, _ = plot_risk(results, against="train_flops")
    (ax,) = figure.axes
    assert ax.get_xscale() == "log"
    assert ax.get_ylabel() == "Prospective risk"
    assert ax.get_xlabel() == "Cumulative training FLOPs, log scale"
    line = curves(ax)["with time"]
    np.testing.assert_allclose(data(line, "x"), 3e6 * np.arange(1, 6))
    assert tick_values(ax, "x") == [1e6, 1e7]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1M", "10M"]


@pytest.mark.parametrize(
    ("exponent", "label"),
    [
        (-7, "1e-7"),
        (-6, "1µ"),
        (-2, "10m"),
        (0, "1"),
        (2, "100"),
        (3, "1k"),
        (4, "10k"),
        (6, "1M"),
        (9, "1G"),
        (14, "100T"),
        (18, "1E"),
        (21, "1e21"),
    ],
)
def test_decade_names(exponent: int, label: str) -> None:
    """Decades are named with SI prefixes, at most four characters."""
    from prolearn._draw import decade_label

    assert decade_label(exponent) == label


@pytest.mark.parametrize(
    ("value", "label"),
    [
        (2e6, "2M"),
        (2.5e4, "25k"),
        (8e-3, "8m"),
        (1.234e5, "123k"),
        (999_700.0, "1M"),
        (0.99996, "1"),
        (9.9996e-4, "1m"),
    ],
)
def test_si_numbers(value: float, label: str) -> None:
    """A number between decades keeps three significant digits and a prefix."""
    from prolearn._draw import si_number

    assert si_number(value) == label


def test_many_decades_label_every_decade(resources: dict[str, Any]) -> None:
    """Across many decades, every decade is ticked and labeled."""
    flops = [10.0**k for k in (3, 5, 7, 9, 11)]
    figure, _ = plot_risk([make(resources, flops=flops)], against="train_flops")
    ax = figure.axes[0]
    assert tick_values(ax, "x") == [10.0**k for k in range(3, 12)]
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == ["1k", "10k", "100k", "1M", "10M", "100M", "1G", "10G", "100G"]


def label_boxes(figure: Figure, ax: Axes) -> list[Any]:
    """The drawn boxes of an axes's non-empty x tick labels."""
    figure.canvas.draw()
    return [
        t.get_window_extent()
        for t in ax.get_xticklabels()
        if t.get_text() and t.get_visible()
    ]


@pytest.mark.parametrize("width", [4.8, 7.2])
def test_decade_labels_do_not_touch(width: float, resources: dict[str, Any]) -> None:
    """Nine labeled decades fit side by side at the figures' widths."""
    flops = [1e4, 1e6, 1e8, 1e10, 1e12]
    figure, ax = plt.subplots(figsize=(width, 3.0), layout="constrained")
    plot_risk([make(resources, flops=flops)], against="train_flops", ax=ax)
    boxes = label_boxes(figure, ax)
    assert len(boxes) == 9
    for left, right in itertools.pairwise(boxes):
        assert left.x1 < right.x0


def test_log_axis_without_a_decade(resources: dict[str, Any]) -> None:
    """With no decade in range, a log axis is ticked and labeled at its ends."""
    figure, _ = plot_risk(
        [make(resources, flops=[2e6, 3e6, 4e6, 5e6, 8e6])], against="train_flops"
    )
    ax = figure.axes[0]
    assert tick_values(ax, "x") == [2e6, 8e6]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["2M", "8M"]


def test_refuses_absent_computation(resources: dict[str, Any]) -> None:
    """Refuses absent computation."""
    with pytest.raises(ValueError, match="no train_joules reading"):
        plot_risk([make(resources)], against="train_joules")
    with pytest.raises(ValueError, match="no train_flops reading"):
        plot_risk([make(resources, flops=[None, 1, 2, 3, 4])], against="train_flops")


def test_zero_on_a_log_axis(resources: dict[str, Any]) -> None:
    """0 is drawn left of an axis break, ticked and labeled 0."""
    flops = [0.0, 1e3, 1e4, 1e5, 1e6]
    figure, _ = plot_risk([make(resources, flops=flops)], against="train_flops")
    ax = figure.axes[0]
    figure.canvas.draw()
    line = curves(ax)["with time"]
    stand_in = 1e3 / 10**0.75
    np.testing.assert_allclose(data(line, "x"), [stand_in, *flops[1:]])
    ticks = tick_values(ax, "x")
    assert any(np.isclose(ticks, stand_in))
    labels = {t.get_text() for t in ax.get_xticklabels()}
    assert "0" in labels
    cut = stand_in * 10**0.4
    assert not [t for t in ticks if stand_in * 1.001 < t < cut]
    assert [t for t in ax.texts if t.get_text() == "//"]


def test_time_zero_on_a_linear_axis(resources: dict[str, Any]) -> None:
    """On a linear time axis, t = 0 is an ordinary point, with no break."""
    results = [
        make(resources, checkpoints=[0, 1, 2, 3, 4], spacing="linear", seed=s)
        for s in range(2)
    ]
    figure, _ = plot_risk(results)
    ax = figure.axes[0]
    line = curves(ax)["with time"]
    np.testing.assert_allclose(data(line, "x"), [0, 1, 2, 3, 4])
    assert not ax.texts


def test_draws_into_given_axes(resources: dict[str, Any]) -> None:
    """Draws into given axes."""
    figure, axes = plt.subplots(1, 2)
    drawn, _ = plot_risk([make(resources)], ax=axes)
    assert drawn is figure
    assert curves(axes[0])["with time"]
    with pytest.raises(ValueError, match="needs 2 axes"):
        plot_risk([make(resources)], ax=axes[0])
    figure, ax = plt.subplots()
    plot_risk([make(resources)], against="train_flops", ax=ax)
    assert curves(ax)["with time"]


def test_legend_below_the_panels(resources: dict[str, Any]) -> None:
    """Legend below the panels."""
    figure, _ = plot_risk(two_arms(resources))
    (legend,) = figure.legends
    assert [t.get_text() for t in legend.get_texts()] == [
        "with time",
        "without time",
        "Chance",
        "Bayes-optimal",
    ]
    assert all(ax.get_legend() is None for ax in figure.axes)
    figure.canvas.draw()
    legend_top = legend.get_window_extent().y1
    assert all(legend_top <= ax.get_window_extent().y0 for ax in figure.axes)


def test_size_fonts_and_spines(resources: dict[str, Any]) -> None:
    """Figures are 7.2 inches wide or less, with text of 10 pt or more."""
    for figure in (
        plot_risk(two_arms(resources))[0],
        plot_risk(two_arms(resources), against="train_flops")[0],
        plot_paired_differences(two_arms(resources))[0],
    ):
        assert figure.get_figwidth() <= 7.2
        texts = [t for t in figure.findobj(Text) if t.get_text()]
        assert texts
        assert all(float(t.get_fontsize()) >= 10 for t in texts)
        scaled = max(10.0, 12 * figure.get_figwidth() / 6.5)
        for ax in figure.axes:
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                assert float(label.get_fontsize()) == pytest.approx(scaled)
        for ax in figure.axes:
            assert not ax.spines["top"].get_visible()
            assert not ax.spines["right"].get_visible()
            assert not any(g.get_visible() for g in ax.get_xgridlines())


@pytest.mark.parametrize("against", ["t", "train_flops"])
def test_legend_fits_the_figure(against: str, resources: dict[str, Any]) -> None:
    """With four arms, the legend stays inside the figure's width."""
    results = [
        make(
            resources,
            algorithm=f"{mode} MLP {kind}",
            family=f"{mode} MLP",
            mode=mode,
            time_features="harmonic" if kind == "with time" else None,
            seed=s,
        )
        for mode in ("batch", "online")
        for kind in ("with time", "without time")
        for s in range(2)
    ]
    figure, _ = plot_risk(results, against=against)
    figure.canvas.draw()
    (legend,) = figure.legends
    box = legend.get_window_extent()
    assert box.x0 >= 0
    assert box.x1 <= figure.bbox.width


def family_arms(
    resources: dict[str, Any], families: Sequence[str], **kwargs: Any
) -> list[dict[str, Any]]:
    """Two seeds of an arm without and an arm with time features per family.

    The arm without time features comes first in the file, so the legend
    must reorder it.
    """
    return [
        make(
            resources,
            algorithm=f"{family} {kind}",
            family=family,
            mode=family.split()[0],
            time_features="harmonic" if kind == "with" else None,
            seed=s,
            **kwargs,
        )
        for family in families
        for kind in ("without", "with")
        for s in range(2)
    ]


def legend_columns(figure: Figure) -> list[list[str]]:
    """The legend's entry names, column by column, as drawn.

    Entries are grouped by their drawn left edge, left to right, and each
    column is read top to bottom.
    """
    (legend,) = figure.legends
    figure.canvas.draw()
    columns: dict[float, list[tuple[float, str]]] = {}
    for text in legend.get_texts():
        box = text.get_window_extent()
        columns.setdefault(round(box.x0), []).append((-box.y0, text.get_text()))
    return [[name for _, name in sorted(columns[x])] for x in sorted(columns)]


@pytest.mark.parametrize(
    ("families", "expected"),
    [
        (
            ["batch MLP"],
            [
                ["batch MLP with", "batch MLP without"],
                ["Chance", "Bayes-optimal"],
            ],
        ),
        (
            ["batch MLP", "online MLP"],
            [
                [
                    "batch MLP with",
                    "online MLP with",
                    "batch MLP without",
                    "online MLP without",
                ],
                ["Chance", "Bayes-optimal", "", ""],
            ],
        ),
        (
            ["batch MLP", "batch GBT"],
            [
                ["batch MLP with", "batch MLP without"],
                ["batch GBT with", "batch GBT without"],
                ["Chance", "Bayes-optimal"],
            ],
        ),
        (
            ["batch MLP", "online MLP", "batch GBT"],
            [
                [
                    "batch MLP with",
                    "online MLP with",
                    "batch MLP without",
                    "online MLP without",
                ],
                ["batch GBT with", "", "batch GBT without", ""],
                ["Chance", "Bayes-optimal", "", ""],
            ],
        ),
    ],
)
def test_legend_column_per_family_pair(
    families: list[str], expected: list[list[str]], resources: dict[str, Any]
) -> None:
    """Each model has a column, rows aligned by time features then mode."""
    figure, _ = plot_risk(family_arms(resources, families))
    (legend,) = figure.legends
    assert legend_columns(figure) == expected
    box = legend.get_window_extent()
    assert box.x0 >= 0
    assert box.x1 <= figure.bbox.width


def test_rotary_arms_take_a_lighter_shade(resources: dict[str, Any]) -> None:
    """A rotary arm is its model's color moved half way toward white."""
    arms = [
        ("Pro", "batch Transformer", "harmonic"),
        ("RoPE", "batch Transformer", "rotary"),
        ("MLP", "batch MLP", "harmonic"),
    ]
    results = [
        make(
            resources,
            algorithm=name,
            family=family,
            mode="batch",
            time_features=features,
            seed=s,
        )
        for name, family, features in arms
        for s in range(2)
    ]
    figure, _ = plot_risk(results)
    lines = curves(figure.axes[0])
    r, g, b = to_rgb(FAMILY_COLORS["batch Transformer"])
    assert VARIANT_TINT == 0.5
    assert to_hex(lines["Pro"].get_color()) == to_hex((r, g, b))
    lighter = (r + (1 - r) / 2, g + (1 - g) / 2, b + (1 - b) / 2)
    assert to_hex(lines["RoPE"].get_color()) == to_hex(lighter)


def test_rotary_arms_take_their_own_column(resources: dict[str, Any]) -> None:
    """Rotary arms sit in a column beside their model's, rows aligned."""
    results = [
        make(
            resources,
            algorithm=f"{mode} {features}",
            family=f"{mode} Transformer",
            mode=mode,
            time_features=features,
            seed=s,
        )
        for mode in ("batch", "online")
        for features in ("harmonic", "rotary")
        for s in range(2)
    ]
    figure, _ = plot_risk(results)
    assert legend_columns(figure) == [
        ["batch harmonic", "online harmonic"],
        ["batch rotary", "online rotary"],
        ["Chance", "Bayes-optimal"],
    ]


def test_legend_columns_follow_palette(resources: dict[str, Any]) -> None:
    """Families listed out of palette order still take the palette's columns."""
    families = ["batch GBT", "online MLP", "batch MLP"]
    assert [f for f in FAMILY_COLORS if f in families] != families
    figure, _ = plot_risk(family_arms(resources, families))
    assert legend_columns(figure) == [
        [
            "batch MLP with",
            "online MLP with",
            "batch MLP without",
            "online MLP without",
        ],
        ["batch GBT with", "", "batch GBT without", ""],
        ["Chance", "Bayes-optimal", "", ""],
    ]


def test_legend_pads_short_columns(resources: dict[str, Any]) -> None:
    """A short column is padded with blank entries that draw nothing."""
    results = family_arms(resources, ["batch MLP"]) + [
        make(
            resources,
            algorithm="polynomial",
            family="batch MLP",
            time_features="polynomial",
            seed=s,
        )
        for s in range(2)
    ]
    figure, _ = plot_risk(results)
    assert legend_columns(figure) == [
        ["batch MLP with", "batch MLP without"],
        ["polynomial", ""],
        ["Chance", "Bayes-optimal"],
    ]
    (legend,) = figure.legends
    handles = legend.legend_handles
    texts = legend.get_texts()
    blanks = [
        (handle, text)
        for handle, text in zip(handles, texts, strict=True)
        if not text.get_text()
    ]
    assert len(blanks) == 1
    figure.canvas.draw()
    for handle, text in blanks:
        assert handle is not None
        assert not handle.get_visible()
        assert text.get_window_extent().width == 0
    drawn = [h for h, t in zip(handles, texts, strict=True) if t.get_text()]
    assert all(h is not None and h.get_visible() for h in drawn)


def test_arms_without_time_take_free_harmonic_rows(
    resources: dict[str, Any],
) -> None:
    """With no harmonic arm, an arm without time takes the first rows."""
    arms = [
        ("poly batch", "batch MLP", "batch", "polynomial"),
        ("poly online", "online MLP", "online", "polynomial"),
        ("OMLP", "online MLP", "online", None),
    ]
    results = [
        make(
            resources,
            algorithm=name,
            family=family,
            mode=mode,
            time_features=features,
            seed=s,
        )
        for name, family, mode, features in arms
        for s in range(2)
    ]
    figure, _ = plot_risk(results)
    assert legend_columns(figure) == [
        ["", "OMLP"],
        ["poly batch", "poly online"],
        ["Chance", "Bayes-optimal"],
    ]


def test_legend_without_bayes_pads_references(resources: dict[str, Any]) -> None:
    """Without a Bayes level, chance alone tops the last column."""
    results = family_arms(resources, ["batch MLP", "online MLP"], bayes=None)
    figure, _ = plot_risk(results)
    assert legend_columns(figure)[-1] == ["Chance", "", "", ""]


@pytest.mark.slow
def test_legend_fits_every_family(resources: dict[str, Any]) -> None:
    """Every family of the palette, named as the experiments name arms, fits.

    Names run to eight characters, as long as RoPE-OTF, the longest on the
    experiments pages.
    """
    results = [
        make(
            resources,
            algorithm=f"{prefix}Arm{i}",
            family=family,
            mode=family.split()[0],
            time_features=features,
            seed=s,
        )
        for i, family in enumerate(FAMILY_COLORS)
        for prefix, features in (("Pro-", "harmonic"), ("", None))
        for s in range(2)
    ]
    figure, _ = plot_risk(results)
    (legend,) = figure.legends
    # The forecasters and the language models, batch families alone, share
    # one column.
    alone = 3
    columns = legend_columns(figure)
    assert len(columns) == len(set(FAMILY_COLORS.values())) - alone + 2
    assert any({"Arm10", "Arm11", "Arm12"} <= set(c) for c in columns)
    box = legend.get_window_extent()
    assert box.x0 >= 0
    assert box.x1 <= figure.bbox.width


def test_y_axis_ticks_chance_and_bayes(resources: dict[str, Any]) -> None:
    """The risk axis is ticked and labeled at the chance and Bayes levels."""
    for against in ("t", "train_flops"):
        figure, _ = plot_risk([make(resources, bayes=0.1, chance=0.5)], against=against)
        figure.canvas.draw()
        for ax in figure.axes:
            ticks = tick_values(ax, "y")
            assert any(np.isclose(ticks, 0.5))
            assert any(np.isclose(ticks, 0.1))
        labels = {t.get_text() for t in figure.axes[0].get_yticklabels()}
        assert {"0.1", "0.5"} <= labels
        plt.close(figure)


def test_settings_do_not_leak(resources: dict[str, Any]) -> None:
    """Settings do not leak."""
    before = dict(mpl.rcParams)
    plot_risk([make(resources)])
    assert dict(mpl.rcParams) == before


def test_paired_differences_by_default(resources: dict[str, Any]) -> None:
    """Each arm with time features is paired with its time-ablated twin."""
    rng = np.random.default_rng(1)
    a = rng.uniform(0.1, 0.5, size=(10, 5))
    b = rng.uniform(0.1, 0.5, size=(10, 5))
    results = [
        make(resources, seed=s, risks=list(map(float, a[s]))) for s in range(10)
    ] + [
        make(
            resources,
            algorithm="without time",
            time_features=None,
            seed=s,
            risks=list(map(float, b[s])),
        )
        for s in range(10)
    ]
    figure, caption = plot_paired_differences(results)
    (ax,) = figure.axes
    assert ax.get_title() == "with time minus without time"
    median = next(ln for ln in ax.get_lines() if ln.get_linewidth() == 2.0)
    np.testing.assert_allclose(data(median, "y"), (a - b).mean(axis=0))
    zero = next(ln for ln in ax.get_lines() if list(data(ln, "y")) == [0, 0])
    assert to_hex(zero.get_color()) == INK
    assert bands(ax)
    low, high = ax.get_ylim()
    assert low <= 0 <= high
    assert 0.0 in tick_values(ax, "y")
    assert "per pair" in caption


def test_paired_differences_pair_by_seed(resources: dict[str, Any]) -> None:
    """Files given in any order pair by ``run.seed``."""
    first = [make(resources, seed=s, risks=[0.1 * s] * 5) for s in range(3)]
    second = [
        make(
            resources,
            algorithm="without time",
            time_features=None,
            seed=s,
            risks=[0.05 * s] * 5,
        )
        for s in reversed(range(3))
    ]
    figure, _ = plot_paired_differences(first + second)
    median = next(ln for ln in figure.axes[0].get_lines() if ln.get_linewidth() == 2.0)
    np.testing.assert_allclose(data(median, "y"), [0.05] * 5)


def test_paired_differences_named_pairs(resources: dict[str, Any]) -> None:
    """Paired differences named pairs."""
    results = two_arms(resources) + [
        make(resources, algorithm="other", family="online MLP", mode="online", seed=s)
        for s in range(5)
    ]
    figure, _ = plot_paired_differences(
        results, pairs=[("with time", "without time"), ("other", "without time")]
    )
    assert [ax.get_title() for ax in figure.axes] == [
        "with time minus without time",
        "other minus without time",
    ]
    assert figure.get_figwidth() == pytest.approx(7.2)
    assert figure.axes[0].get_ylabel()
    assert not figure.axes[1].get_ylabel()


def test_paired_differences_refusals(resources: dict[str, Any]) -> None:
    """Paired differences refusals."""
    with pytest.raises(ValueError, match="no arm with time features"):
        plot_paired_differences([make(resources)])
    with pytest.raises(ValueError, match="names 0 arms"):
        plot_paired_differences(two_arms(resources), pairs=[("with time", "x")])
    with pytest.raises(ValueError, match="names no pair"):
        plot_paired_differences(two_arms(resources), pairs=[])
    missing = two_arms(resources)[:-1]
    with pytest.raises(ValueError, match=r"do not share seeds \[4\]"):
        plot_paired_differences(missing)
    other = [
        make(resources, seed=0),
        make(
            resources,
            algorithm="without time",
            time_features=None,
            seed=0,
            checkpoints=(20, 50, 100, 500, 2000),
        ),
    ]
    with pytest.raises(ValueError, match="different checkpoints"):
        plot_paired_differences(other)


@pytest.mark.slow
def test_save_svg_keeps_text(tmp_path: Path, resources: dict[str, Any]) -> None:
    """The SVG holds its labels as text elements, not paths."""
    figure, _ = plot_risk(two_arms(resources))
    path = save_svg(figure, tmp_path / "figures" / "risk.svg")
    root = ET.parse(path).getroot()
    texts = {
        "".join(t.itertext()).strip()
        for t in root.iter("{http://www.w3.org/2000/svg}text")
    }
    assert {"Prospective risk", "Instantaneous risk", "with time"} <= texts
    width = root.attrib["width"]
    assert width.endswith("pt")
    assert float(width[:-2]) <= 7.2 * 72


@pytest.mark.slow
def test_save_svg_has_no_trailing_whitespace(
    tmp_path: Path, resources: dict[str, Any]
) -> None:
    """No line of the SVG ends in whitespace, and the file ends in one newline.

    pre-commit's whitespace hooks then leave a redrawn figure unchanged.
    """
    figure, _ = plot_risk(two_arms(resources))
    text = save_svg(figure, tmp_path / "risk.svg").read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert not text.endswith("\n\n")
    assert not [line for line in text.split("\n") if line != line.rstrip()]
    ET.fromstring(text)


@pytest.mark.parametrize(
    ("text", "stripped"),
    [
        ("a \nb\t\r\n\n", "a\nb\n"),
        ("a\u00a0\nb\u2028c", "a\u00a0\nb\u2028c\n"),
        ("", "\n"),
    ],
)
def test_strip_line_ends_strips_only_ascii(text: str, stripped: str) -> None:
    """Only ASCII whitespace is stripped, and only newlines split lines."""
    from prolearn._draw import strip_line_ends

    assert strip_line_ends(text) == stripped


def test_dark_page_colors(resources: dict[str, Any]) -> None:
    """Figures are drawn for a dark page: an opaque background and light ink."""
    for figure in (
        plot_risk(two_arms(resources))[0],
        plot_risk(two_arms(resources), against="train_flops")[0],
        plot_paired_differences(two_arms(resources))[0],
    ):
        assert to_hex(figure.get_facecolor(), keep_alpha=True) == BACKGROUND + "ff"
        for ax in figure.axes:
            assert to_hex(ax.get_facecolor()) == BACKGROUND
            for spine in ("left", "bottom"):
                assert to_hex(ax.spines[spine].get_edgecolor()) == INK
            ticks = ax.get_xticklabels() + ax.get_yticklabels()
            labels = [ax.xaxis.label, ax.yaxis.label, ax.title]
            for text in ticks + labels:
                if text.get_text():
                    assert to_hex(text.get_color()) == INK
        for text in figure.legends[0].get_texts() if figure.legends else []:
            assert to_hex(text.get_color()) == INK


def test_theme_faces(resources: dict[str, Any]) -> None:
    """Labels, ticks and legends are in the body face, panel titles in the sans."""
    figure, _ = plot_risk(two_arms(resources))
    figure.canvas.draw()
    for ax in figure.axes:
        assert ax.title.get_fontfamily()[0] == "NewComputerModern Sans"
        resolved = fontManager.findfont(ax.title.get_fontproperties())
        assert Path(resolved).name == "NewCMSans10-Bold.otf"
        assert ax.title.get_fontweight() in ("bold", 700)
        for text in [ax.xaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]:
            assert text.get_fontfamily()[0] == "NewComputerModern"
    for text in figure.legends[0].get_texts():
        assert text.get_fontfamily()[0] == "NewComputerModern"
        resolved = fontManager.findfont(text.get_fontproperties())
        assert Path(resolved).name == "NewCM10-Book.otf"


@pytest.mark.parametrize(
    ("style", "family"),
    [
        (
            "font-size: 10px; font-family: 'NewComputerModern'; text-anchor: middle",
            "NewComputerModern",
        ),
        ("font-family: 'NewComputerModern', 'DejaVu Sans'", "NewComputerModern"),
        (
            "font: bold 10px 'NewComputerModern Sans'; text-anchor: start",
            "NewComputerModern Sans",
        ),
        ("font: 12px 'NewComputerModern', 'DejaVu Sans'", "NewComputerModern"),
        ("text-anchor: middle", None),
    ],
)
def test_font_family_reads_both_svg_forms(style: str, family: str | None) -> None:
    """The family is read from ``font-family`` and from the ``font`` shorthand."""
    from prolearn._draw import font_family

    assert font_family(style) == family


def test_font_subset_is_stable() -> None:
    """The same characters give the same subset bytes, so redraws do not churn."""
    from prolearn._draw import BODY_FONT, font_subset

    assert font_subset(BODY_FONT, set("abc")) == font_subset(BODY_FONT, set("cba"))


def test_font_subset_leaves_logging_alone() -> None:
    """Cutting a subset leaves fontTools' logger at its level."""
    from prolearn._draw import BODY_FONT, font_subset

    logger = logging.getLogger("fontTools.subset")
    logger.setLevel(logging.INFO)
    try:
        font_subset(BODY_FONT, set("abc"))
        assert logger.level == logging.INFO
    finally:
        logger.setLevel(logging.NOTSET)


def test_fonts_ship_with_license() -> None:
    """The two OpenType faces ship in the package beside their license."""
    fonts = Path(plotting.__file__).parent / "fonts"
    assert {p.name for p in fonts.iterdir()} >= {
        "NewCM10-Book.otf",
        "NewCMSans10-Bold.otf",
        "LICENSE-NewCM.txt",
    }
    assert "GUST Font License" in (fonts / "LICENSE-NewCM.txt").read_text()


@pytest.mark.slow
def test_save_svg_embeds_font_subsets(
    tmp_path: Path, resources: dict[str, Any]
) -> None:
    """Each face the SVG's text uses is embedded, holding only its characters."""
    figure, _ = plot_risk(two_arms(resources))
    path = save_svg(figure, tmp_path / "risk.svg")
    svg = path.read_text()
    root = ET.fromstring(svg)
    drawn: dict[str, set[str]] = {}
    for text in root.iter(f"{SVG}text"):
        family = re.search(r"font-family: '([^']+)'", text.get("style", ""))
        assert family is not None
        drawn.setdefault(family.group(1), set()).update("".join(text.itertext()))
    assert set(drawn) == {"NewComputerModern", "NewComputerModern Sans"}
    faces = {m.group(1): m for m in FONT_FACE.finditer(svg)}
    assert set(faces) == set(drawn)
    assert faces["NewComputerModern"].group(2) == "400"
    assert faces["NewComputerModern Sans"].group(2) == "700"
    for family, characters in drawn.items():
        font = TTFont(io.BytesIO(base64.b64decode(faces[family].group(3))))
        assert font.flavor == "woff"
        cmap = font.getBestCmap()
        assert cmap is not None
        mapped = {chr(code) for code in cmap}
        assert characters - {" "} <= mapped
        assert len(mapped) <= len(characters) + 2
    assert len(svg) < 120_000


def test_missing_matplotlib(
    monkeypatch: pytest.MonkeyPatch, resources: dict[str, Any]
) -> None:
    """Without matplotlib, a plotting call names the extra to install."""
    import sys

    import prolearn

    monkeypatch.delitem(sys.modules, "prolearn._draw", raising=False)
    monkeypatch.delattr(prolearn, "_draw", raising=False)
    real_import = builtins.__import__

    def refuse(name: str, *args: Any, **kwargs: Any) -> Any:
        """Refuse."""
        if name.startswith("matplotlib"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(ImportError, match=r"prolearn\[plot\]"):
        plotting.plot_risk(bundle([make(resources)]))


@settings(max_examples=25, deadline=None)
@given(
    st.lists(st.lists(st.floats(0, 1), min_size=5, max_size=5), min_size=1, max_size=12)
)
@pytest.mark.slow
def test_center_matches_numpy(risks: list[list[float]]) -> None:
    """The drawn curve is numpy's mean over seeds, whatever their number."""
    with ResourceMeter() as meter:
        block = meter.resources()
    results = [make(block, seed=s, risks=r) for s, r in enumerate(risks)]
    figure, _ = plot_risk(results)
    line = curves(figure.axes[0])["with time"]
    array = np.array(risks)
    np.testing.assert_allclose(data(line, "y"), array.mean(axis=0))
    if len(risks) >= 10:
        half = 1.96 * array.std(axis=0, ddof=1) / np.sqrt(len(risks))
        top = array.mean(axis=0) + half
    else:
        top = array
    low, high = figure.axes[0].get_ylim()
    assert low == 0.0
    assert high == pytest.approx(max(0.5, float(np.max(top))))
    plt.close(figure)


def test_figure_type(resources: dict[str, Any]) -> None:
    """Figure type."""
    figure, caption = plot_risk([make(resources)])
    assert isinstance(figure, Figure)
    assert isinstance(caption, str)


@pytest.mark.parametrize(
    ("height", "low", "high", "ticks"),
    [
        (2.8, -0.19, 0.0149, [-0.19, 0.0]),
        (10.0, -0.19, 0.0149, [-0.19, 0.0, 0.0149]),
        (2.8, -0.005, 0.2, [0.0, 0.2]),
        (2.8, -0.2, 0.2, [-0.2, 0.0, 0.2]),
        (2.8, 0.0, 0.5, [0.0, 0.5]),
    ],
)
def test_end_ticks_near_zero_are_dropped(
    height: float, low: float, high: float, ticks: list[float]
) -> None:
    """An end tick within 1.5 label heights of zero gives way to zero.

    The same values keep the tick on a tall axis, where it has room.
    """
    from prolearn._draw import bound

    _, ax = plt.subplots(figsize=(4.8, height))
    bound(ax, "y", low, high, log=False)
    assert tick_values(ax, "y") == pytest.approx(ticks)


def test_near_zero_cutoff_in_label_heights() -> None:
    """The cutoff is 1.5 tick-label heights, measured on the drawn axis.

    With ends at -1 and h, the top tick stays when h is at least
    k (1 + h), where k is 1.5 label heights over the axis length, so the
    threshold is h = k / (1 - k).
    """
    from prolearn._draw import EndTicks, bound

    figure, ax = plt.subplots(figsize=(4.8, 4.0))
    bound(ax, "y", -1.0, 0.1, log=False)
    locator = ax.yaxis.get_major_locator()
    assert isinstance(locator, EndTicks)
    length = ax.get_window_extent().height * 72 / figure.dpi
    k = 1.5 * locator.label_points / length
    threshold = k / (1 - k)
    for factor, kept in ((0.99, False), (1.01, True)):
        ax.set_ylim(-1.0, threshold * factor)
        expected = [-1.0, 0.0] + ([threshold * factor] if kept else [])
        assert tick_values(ax, "y") == pytest.approx(expected)
    assert EndTicks(-1.0, 0.001, 10).tick_values(-1.0, 0.001) == [-1.0, 0.0, 0.001]


def test_end_ticks_follow_new_limits(resources: dict[str, Any]) -> None:
    """After a caller changes the limits, the end ticks sit at the new ends.

    The Bayes level, 0.1, is in view and keeps its tick. Chance, 0.5, is not.
    """
    figure, _ = plot_risk([make(resources)])
    ax = figure.axes[0]
    ax.set_ylim(0.0, 0.3)
    assert tick_values(ax, "y") == pytest.approx([0.0, 0.1, 0.3])


def test_labels_tell_families_apart(resources: dict[str, Any]) -> None:
    """Arms that share an algorithm name get labels that say how they differ."""
    results = [
        make(resources, algorithm="prospective", family="batch MLP"),
        make(resources, algorithm="prospective", family="batch GBT"),
    ]
    figure, _ = plot_risk(results)
    (legend,) = figure.legends
    texts = [t.get_text() for t in legend.get_texts() if t.get_text()]
    assert texts[:2] == ["prospective, batch MLP", "prospective, batch GBT"]


def test_labels_name_every_differing_field(resources: dict[str, Any]) -> None:
    """Mode and time features join the label only where they differ."""
    results = [
        make(resources, algorithm="a", family="batch MLP", mode="batch"),
        make(
            resources,
            algorithm="a",
            family="batch MLP",
            mode="online",
            time_features=None,
        ),
    ]
    figure, _ = plot_risk(results)
    texts = [t.get_text() for t in figure.legends[0].get_texts()]
    assert texts[:2] == ["a, batch, harmonic", "a, online, no time"]


@pytest.mark.parametrize("name", ["Chance", "Bayes-optimal"])
def test_refuses_reference_label_as_algorithm(
    name: str, resources: dict[str, Any]
) -> None:
    """An algorithm named like a reference line is refused."""
    with pytest.raises(ValueError, match="reference line's label"):
        plot_risk([make(resources, algorithm=name)])


def test_paired_titles_and_caption(resources: dict[str, Any]) -> None:
    """Panel titles use the unique labels, and the caption places the levels."""
    results = [
        make(resources, algorithm="p", family=family, seed=s)
        for family in ("batch MLP", "batch GBT")
        for s in range(2)
    ] + [
        make(resources, algorithm="q", family=family, time_features=None, seed=s)
        for family in ("batch MLP", "batch GBT")
        for s in range(2)
    ]
    figure, caption = plot_paired_differences(results)
    assert [ax.get_title() for ax in figure.axes] == [
        "p, batch MLP minus q, batch MLP",
        "p, batch GBT minus q, batch GBT",
    ]
    assert "chance and Bayes-optimal levels" in caption
    assert "zero line" in caption


def test_axes_grid_is_flattened(resources: dict[str, Any]) -> None:
    """A 2 by 2 grid of axes from plt.subplots serves four pairs."""
    _, axes = plt.subplots(2, 2)
    pair = ("with time", "without time")
    figure, _ = plot_paired_differences(two_arms(resources), pairs=[pair] * 4, ax=axes)
    assert all(ax.get_title() == "with time minus without time" for ax in axes.ravel())
    assert figure is axes[0, 0].get_figure()


def test_a_batch_only_model_keeps_the_columns_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model with a batch family alone takes one column, before a pair."""
    from prolearn import _draw

    palette = {
        "batch MLP": "#000001",
        "online MLP": "#000001",
        "batch Chronos-2": "#000002",
        "batch GRU": "#000003",
        "online GRU": "#000003",
    }
    monkeypatch.setattr(_draw, "FAMILY_COLORS", palette)

    def arm(name: str, family: str, features: str | None) -> Any:
        return _draw.Arm(name, family, features, family.split()[0], (), ())

    arms = [
        arm("Pro-MLP", "batch MLP", "harmonic"),
        arm("Pro-OMLP", "online MLP", "harmonic"),
        arm("Chronos-2", "batch Chronos-2", None),
        arm("GRU", "batch GRU", None),
        arm("OGRU", "online GRU", None),
    ]
    names = {a: a.algorithm for a in arms}
    columns = _draw.legend_columns(arms, names)
    assert columns == [
        ["Pro-MLP", "Pro-OMLP", None, None],
        [None, None, "Chronos-2", None],
        [None, None, "GRU", "OGRU"],
    ]


def test_arms_that_share_a_style_take_markers_in_turn(
    resources: dict[str, Any],
) -> None:
    """Arms alike in family, mode and features share a shade, and differ by
    marker, in the order of MARKERS."""
    names = ("Pro-MLP (a)", "Pro-MLP (b)", "Pro-MLP (c)")
    results = [
        make(resources, algorithm=name, time_features="polynomial", seed=0)
        for name in names
    ]
    figure, _ = plot_risk(results)
    lines = curves(figure.axes[0])
    shades = {to_hex(lines[name].get_color()) for name in names}
    assert len(shades) == 1
    assert [lines[name].get_marker() for name in names] == ["None", "x", "o"]


def test_arms_that_share_a_style_each_keep_a_legend_row(
    resources: dict[str, Any],
) -> None:
    """Arms alike in family, mode and features each keep their own legend
    entry, in their column, above none of the reference lines."""
    names = ("Pro-MLP (a)", "Pro-MLP (b)", "Pro-MLP (c)")
    results = [
        make(resources, algorithm=name, time_features="polynomial", seed=0)
        for name in names
    ]
    figure, _ = plot_risk(results)
    (legend,) = figure.legends
    texts = [text.get_text() for text in legend.get_texts()]
    for name in names:
        assert texts.count(name) == 1
    # The three fill their one column from the top, before the references.
    assert texts[:3] == list(names)


def test_shared_arms_fill_free_rows_of_their_column() -> None:
    """A variant's extra arms take its column's free rows, so the other
    columns keep their rows aligned, with no blank rows between."""
    from prolearn._draw import Arm, legend_columns

    def arm(name: str, mode: str, features: str | None) -> Arm:
        return Arm(name, f"{mode} MLP", features, mode, (0,), ())

    arms = [
        arm("Pro-MLP", "batch", "harmonic"),
        arm("Pro-OMLP", "online", "harmonic"),
        arm("MLP", "batch", None),
        arm("OMLP", "online", None),
        arm("fit", "batch", "polynomial"),
        arm("mono", "batch", "polynomial"),
        arm("legendre", "batch", "polynomial"),
    ]
    columns = legend_columns(arms, {a: a.algorithm for a in arms})
    assert columns == [
        ["Pro-MLP", "Pro-OMLP", "MLP", "OMLP"],
        ["fit", "mono", "legendre", None],
    ]


def test_shared_arms_go_below_their_first() -> None:
    """Extra arms take free rows below their slot's first arm, never above."""
    from prolearn._draw import Arm, legend_columns

    def arm(name: str, family: str, mode: str, features: str | None) -> Arm:
        return Arm(name, family, features, mode, (0,), ())

    arms = [
        arm("Pro-MLP", "batch MLP", "batch", "harmonic"),
        arm("Pro-OMLP", "online MLP", "online", "harmonic"),
        arm("MLP", "batch MLP", "batch", None),
        arm("OMLP", "online MLP", "online", None),
        arm("fit", "online MLP", "online", "polynomial"),
        arm("mono", "online MLP", "online", "polynomial"),
        arm("legendre", "online MLP", "online", "polynomial"),
    ]
    columns = legend_columns(arms, {a: a.algorithm for a in arms})
    assert columns == [
        ["Pro-MLP", "Pro-OMLP", "MLP", "OMLP"],
        [None, "fit", "mono", "legendre"],
    ]


def test_arms_that_differ_only_in_mode_keep_both_entries() -> None:
    """Two arms that map to one slot both stay in their column."""
    from prolearn._draw import Arm, legend_columns

    arms = [
        Arm("a", "batch MLP", "harmonic", "batch", (0,), ()),
        Arm("b", "batch MLP", "harmonic", "online", (0,), ()),
    ]
    assert legend_columns(arms, {a: a.algorithm for a in arms}) == [["a", "b"]]


@given(
    st.sampled_from(sorted(set(FAMILY_COLORS.values()))),
    st.floats(min_value=0.0, max_value=1.0),
)
def test_tint_matches_matplotlib(color: str, amount: float) -> None:
    """The tracker-side tint rounds as matplotlib's to_hex does."""
    r, g, b = (c + (1.0 - c) * amount for c in to_rgb(color))
    expected = to_hex((r, g, b))
    assert plotting._tint(color, amount) == expected


def test_arm_styles_match_the_figures() -> None:
    """arm_styles gives each arm the color, line and marker a figure draws."""
    arms = [
        {"algorithm": "Pro-MLP", "family": "batch MLP", "mode": "batch",
         "time_features": "harmonic"},
        {"algorithm": "OMLP", "family": "online MLP", "mode": "online",
         "time_features": None},
        {"algorithm": "mono", "family": "batch MLP", "mode": "batch",
         "time_features": "polynomial"},
        {"algorithm": "Legendre", "family": "batch MLP", "mode": "batch",
         "time_features": "polynomial"},
        {"algorithm": "RoPE-TF", "family": "batch Transformer", "mode": "batch",
         "time_features": "rotary"},
    ]  # fmt: skip
    styles = plotting.arm_styles(arms)
    mlp = FAMILY_COLORS["batch MLP"]
    assert styles[0] == {"color": mlp.lower(), "dash": "--", "marker": ""}
    assert styles[1] == {"color": mlp.lower(), "dash": "-", "marker": ""}
    # Two polynomial arms share color and line style: markers in turn.
    lighter = plotting._tint(mlp, VARIANT_TINT)
    assert styles[2] == {"color": lighter, "dash": "--", "marker": ""}
    assert styles[3] == {"color": lighter, "dash": "--", "marker": "x"}
    assert styles[4]["marker"] == ""
    # One family alone is drawn red, and a palette overrides by algorithm.
    alone = plotting.arm_styles(arms[:2])
    assert alone[0]["color"] == SINGLE_FAMILY_COLOR.lower()
    swapped = plotting.arm_styles(arms, {"OMLP": "#009E73"})
    assert swapped[1] == {**styles[1], "color": "#009E73"}
    assert swapped[0] == styles[0]
    with pytest.raises(ValueError, match="no fixed color"):
        plotting.arm_styles([{**arms[0], "family": "batch SVM"}])
    with pytest.raises(ValueError, match="no line style"):
        plotting.arm_styles([{**arms[0], "mode": "streaming"}])
    with pytest.raises(ValueError, match="no fixed shade"):
        plotting.arm_styles([{**arms[0], "time_features": "wavelet"}])
    # A palette color that matches another arm's shares its markers.
    clash = plotting.arm_styles(arms[:1] + arms[2:3], {"mono": SINGLE_FAMILY_COLOR})
    assert [style["marker"] for style in clash] == ["", "x"]
    with pytest.raises(ValueError, match="share color"):
        plotting.arm_styles([arms[0]] * (len(MARKERS) + 1))


def test_tuck_references_fills_the_last_columns_blank_rows() -> None:
    """The reference lines move under the last model column when it has room,
    and stay in their own column when it does not."""
    from prolearn import _draw

    groups: list[list[str | None]] = [["a", "b", "c"], ["d", None, None]]
    assert _draw.tuck_references(groups, ["Chance", "Bayes"]) == [
        ["a", "b", "c"],
        ["d", "Chance", "Bayes"],
    ]
    assert _draw.tuck_references([["a", "b"], ["d", None]], ["Chance", "Bayes"]) is None


def test_wide_legend_tucks_references(resources: dict[str, Any]) -> None:
    """A legend wider than the figure moves the reference lines into the
    blank rows of the last model column."""
    arms = [
        (family, mode, prefix, features)
        for family, mode in [("batch MLP", "batch"), ("batch Transformer", "batch")]
        for prefix, features in [
            ("Pro-", "harmonic"),
            ("", None),
            ("Poly-", "polynomial"),
        ]
    ] + [
        ("batch Transformer", "batch", "RoPE-", "rotary"),
        ("online Transformer", "online", "Pro-O", "harmonic"),
    ]
    results = [
        make(
            resources,
            algorithm=f"{prefix}A long arm name {i}",
            family=family,
            mode=mode,
            time_features=features,
            seed=s,
        )
        for i, (family, mode, prefix, features) in enumerate(arms)
        for s in range(2)
    ]
    figure, _ = plot_risk(results)
    columns = legend_columns(figure)
    assert "Chance" in columns[-1]
    assert columns[-1][0] not in ("Chance", "Bayes-optimal", "")

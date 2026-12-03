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


@pytest.mark.slow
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


@pytest.mark.slow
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


def test_markers_and_styles_leave_dotted_to_chance() -> None:
    """No mode is dotted, which the chance line uses, and markers differ."""
    assert ":" not in MODE_STYLES.values()
    assert MARKERS[0] == ""
    assert len(set(MARKERS)) == len(MARKERS)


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


def label_boxes(figure: Figure, ax: Axes) -> list[Any]:
    """The drawn boxes of an axes's non-empty x tick labels."""
    figure.canvas.draw()
    return [
        t.get_window_extent()
        for t in ax.get_xticklabels()
        if t.get_text() and t.get_visible()
    ]


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


# The shared figures. The fast tests draw four figures, one of each kind the
# docs show, and check every rule they can on those. Each test process draws
# the ones its tests use. The tests above that
# need input of their own are marked slow.


def drawn(figure: Figure) -> Figure:
    """``figure``, drawn once, so its layout holds after pyplot closes it."""
    figure.canvas.draw()
    return figure


SHARED_ARMS = (
    ("Pro-MLP", "batch MLP", "batch", "harmonic"),
    ("MLP", "batch MLP", "batch", None),
    ("Pro-OMLP", "online MLP", "online", "harmonic"),
    ("OMLP", "online MLP", "online", None),
    ("Pro-TF", "batch Transformer", "batch", "harmonic"),
    ("RoPE-TF", "batch Transformer", "batch", "rotary"),
    ("Poly-a", "batch MLP", "batch", "polynomial"),
    ("Poly-b", "batch MLP", "batch", "polynomial"),
    ("Poly-c", "batch MLP", "batch", "polynomial"),
)
"""Arms of three models, batch and online, with every kind of time feature
and three arms that share a color and line style."""

HIGHEST = 0.9
"""The highest risk any seed of the shared risk figure reaches."""

FLOPS = (0.0, 1e3, 1e5, 1e7, 1e9)
"""The first seed's cumulative FLOPs. Seed ``s`` spends ``s + 1`` times as
many, so the median seed spends three times these."""


def shared_risks(i: int, seed: int) -> list[float]:
    """Arm ``i``'s risks at the five checkpoints, by seed."""
    return [0.2 + 0.03 * i + 0.01 * seed, 0.3, 0.25, 0.2, 0.15 + 0.01 * seed]


def seed_risks(i: int) -> list[list[float]]:
    """Arm ``i``'s two seeds' risks, as the shared risk figure draws them."""
    seeds = [shared_risks(i, s) for s in range(2)]
    if SHARED_ARMS[i][0] == "OMLP":
        seeds[1][1] = HIGHEST
    return seeds


@pytest.fixture(scope="module")
def over_time(resources: dict[str, Any]) -> tuple[Figure, str, list[Any], bool]:
    """Risk over time, two panels, for every shared arm, two seeds each.

    Pro-MLP's first instantaneous risk is missing, and OMLP's second seed
    reaches :data:`HIGHEST`. Also returns the arms' results and whether
    the rc settings came back as they were.
    """
    results = []
    for i, (name, family, mode, features) in enumerate(SHARED_ARMS):
        for seed in range(2):
            risks = shared_risks(i, seed)
            if name == "OMLP" and seed == 1:
                risks[1] = HIGHEST
            instantaneous: list[float | None] = list(risks)
            if name == "Pro-MLP":
                instantaneous[0] = None
            results.append(
                make(
                    resources,
                    algorithm=name,
                    family=family,
                    mode=mode,
                    time_features=features,
                    seed=seed,
                    risks=risks,
                    instantaneous=instantaneous,
                    spacing="log",
                )
            )
    before = dict(mpl.rcParams)
    figure, caption = plot_risk(results)
    unchanged = dict(mpl.rcParams) == before
    return drawn(figure), caption, results, unchanged


@pytest.fixture(scope="module")
def against_flops(resources: dict[str, Any]) -> tuple[Figure, str]:
    """Risk against FLOPs, from zero across six decades, five seeds of one
    arm, on a setting with no Bayes level."""
    results = [
        make(resources, seed=s, bayes=None, flops=[f * (s + 1) for f in FLOPS])
        for s in range(5)
    ]
    figure, caption = plot_risk(results, against="train_flops")
    return drawn(figure), caption


@pytest.fixture(scope="module")
def one_panel(resources: dict[str, Any]) -> tuple[Figure, str, NDArray[np.float64]]:
    """Prospective risk alone, ten seeds of one arm at every step 1 to 5.

    Also returns the seeds' risks, a row per seed.
    """
    risks = np.random.default_rng(0).uniform(0.1, 0.5, size=(10, 5))
    results = [
        make(
            resources,
            seed=s,
            risks=list(map(float, risks[s])),
            instantaneous=[0.9] * 5,
            checkpoints=STEP_CHECKPOINTS,
        )
        for s in range(10)
    ]
    figure, caption = plot_risk(results, instantaneous=False)
    return drawn(figure), caption, risks


@pytest.fixture(scope="module")
def paired(
    resources: dict[str, Any],
) -> tuple[Figure, str, NDArray[np.float64]]:
    """Paired differences of an arm and its time-ablated twin, ten seeds,
    the twin's files in reverse seed order. Also returns the differences."""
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
        for s in reversed(range(10))
    ]
    figure, caption = plot_paired_differences(results)
    return drawn(figure), caption, a - b


@pytest.fixture(scope="module")
def shared_figures(
    over_time: tuple[Any, ...],
    against_flops: tuple[Any, ...],
    one_panel: tuple[Any, ...],
    paired: tuple[Any, ...],
) -> list[Figure]:
    """The four shared figures."""
    return [over_time[0], against_flops[0], one_panel[0], paired[0]]


def no_marker(line: Line2D) -> bool:
    """Whether a line has no marker."""
    return line.get_marker() in ("None", None, "")


def test_risk_over_time_has_two_panels(over_time: tuple[Any, ...]) -> None:
    """Prospective and instantaneous risk sit side by side on one y scale,
    over linear time, whatever the checkpoints' spacing."""
    figure, caption, _, _ = over_time
    assert isinstance(figure, Figure)
    assert isinstance(caption, str)
    left, right = figure.axes
    assert left.get_title() == "Prospective risk"
    assert right.get_title() == "Instantaneous risk"
    assert left.get_shared_y_axes().joined(left, right)
    for ax in figure.axes:
        assert ax.get_xscale() == "linear"
        np.testing.assert_allclose(data(curves(ax)["MLP"], "x"), LOG_CHECKPOINTS)


def test_models_keep_their_colors_and_modes_their_styles(
    over_time: tuple[Any, ...],
) -> None:
    """Each model takes its family's color, batch and online alike. Batch arms
    are dashed and online arms solid, their seeds' lines too. Rotary and
    polynomial arms take their model's color half way toward white."""
    figure, _, _, _ = over_time
    ax = figure.axes[0]
    lines = curves(ax)
    for name, family, mode, features in SHARED_ARMS:
        color = FAMILY_COLORS[family]
        if features in ("rotary", "polynomial"):
            r, g, b = to_rgb(color)
            color = to_hex((r + (1 - r) / 2, g + (1 - g) / 2, b + (1 - b) / 2))
        assert to_hex(lines[name].get_color()) == color.lower()
        assert lines[name].get_linestyle() == MODE_STYLES[mode]
    thin = [ln for ln in unlabeled(ax) if ln.get_linewidth() < 1]
    for i, (name, _, mode, _) in enumerate(SHARED_ARMS):
        seeds = [
            ln
            for ln in thin
            if any(np.allclose(data(ln, "y"), risks) for risks in seed_risks(i))
        ]
        assert len(seeds) == 2
        assert all(ln.get_linestyle() == MODE_STYLES[mode] for ln in seeds)
        assert all(ln.get_color() == lines[name].get_color() for ln in seeds)
    assert VARIANT_TINT == 0.5


def test_markers_mark_only_shared_styles(over_time: tuple[Any, ...]) -> None:
    """An arm alone in its color and line style has no marker. Arms that share
    them take markers in turn, on the mean curve alone."""
    figure, _, _, _ = over_time
    ax = figure.axes[0]
    lines = curves(ax)
    for name in ("Pro-MLP", "Pro-OMLP", "Pro-TF", "RoPE-TF", "Poly-a"):
        assert no_marker(lines[name])
    assert [lines[n].get_marker() for n in ("Poly-a", "Poly-b", "Poly-c")] == [
        "None",
        "x",
        "o",
    ]
    assert lines["MLP"].get_marker() == "x"
    assert lines["OMLP"].get_marker() == "x"
    assert all(no_marker(ln) for ln in unlabeled(ax) if ln.get_linewidth() < 1)


def test_mean_and_thin_seed_lines_below_ten(over_time: tuple[Any, ...]) -> None:
    """Below 10 seeds, each curve is the mean, with each seed as a thin line."""
    figure, caption, _, _ = over_time
    ax = figure.axes[0]
    lines = curves(ax)
    for i, (name, *_) in enumerate(SHARED_ARMS):
        seeds = np.array(seed_risks(i))
        np.testing.assert_allclose(data(lines[name], "y"), seeds.mean(axis=0))
    thin = [ln for ln in unlabeled(ax) if ln.get_linewidth() < 1]
    assert len(thin) == 2 * len(SHARED_ARMS)
    assert not bands(ax)
    assert "the mean over 2 seeds per arm" in caption
    assert "Thin lines show each seed" in caption


def test_reference_lines_and_their_ticks(over_time: tuple[Any, ...]) -> None:
    """Chance is thin muted gray dotted, Bayes thin dashed in the ink, and the
    risk axis is ticked and labeled at both. It reaches the highest seed."""
    figure, caption, _, _ = over_time
    figure.canvas.draw()
    for ax in figure.axes:
        lines = curves(ax)
        chance, bayes = lines["Chance"], lines["Bayes-optimal"]
        assert list(data(chance, "y")) == [0.5, 0.5]
        assert to_hex(chance.get_color()) == MUTED
        assert chance.get_linestyle() == ":"
        assert list(data(bayes, "y")) == [0.1, 0.1]
        assert to_hex(bayes.get_color()) == INK
        assert bayes.get_linestyle() == "--"
        ticks = tick_values(ax, "y")
        assert any(np.isclose(ticks, 0.5))
        assert any(np.isclose(ticks, 0.1))
        assert ax.get_ylim() == (0.0, HIGHEST)
    labels = {t.get_text() for t in figure.axes[0].get_yticklabels()}
    assert {"0.1", "0.5"} <= labels
    assert "Bayes" not in caption


def test_null_instantaneous_risk_is_a_gap(over_time: tuple[Any, ...]) -> None:
    """A missing instantaneous risk leaves a gap in that panel alone."""
    figure, _, _, _ = over_time
    assert math.isnan(data(curves(figure.axes[1])["Pro-MLP"], "y")[0])
    assert not np.isnan(data(curves(figure.axes[0])["Pro-MLP"], "y")).any()


def test_legend_columns(over_time: tuple[Any, ...]) -> None:
    """The legend sits below the panels, inside the figure, a column per
    model and variant, rows aligned by mode then time features. Short columns
    are padded with blank entries that draw nothing."""
    figure, _, _, _ = over_time
    assert legend_columns(figure) == [
        ["Pro-MLP", "Pro-OMLP", "MLP", "OMLP"],
        ["Poly-a", "Poly-b", "Poly-c", ""],
        ["Pro-TF", "", "", ""],
        ["RoPE-TF", "", "", ""],
        ["Chance", "Bayes-optimal", "", ""],
    ]
    (legend,) = figure.legends
    assert all(ax.get_legend() is None for ax in figure.axes)
    box = legend.get_window_extent()
    assert all(box.y1 <= ax.get_window_extent().y0 for ax in figure.axes)
    assert box.x0 >= 0
    assert box.x1 <= figure.bbox.width
    for handle, text in zip(legend.legend_handles, legend.get_texts(), strict=True):
        assert handle is not None
        if text.get_text():
            assert handle.get_visible()
        else:
            assert not handle.get_visible()
            assert text.get_window_extent().width == 0


def test_settings_do_not_leak(over_time: tuple[Any, ...]) -> None:
    """Drawing leaves matplotlib's rc settings as they were."""
    assert over_time[3]


def test_against_flops(against_flops: tuple[Figure, str]) -> None:
    """One panel, prospective risk against the median cumulative FLOPs on a
    log axis. Every decade is ticked and labeled, and zero is drawn left of
    an axis break, ticked and labeled 0."""
    figure, _ = against_flops
    (ax,) = figure.axes
    figure.canvas.draw()
    assert ax.get_xscale() == "log"
    assert ax.get_ylabel() == "Prospective risk"
    assert ax.get_xlabel() == "Cumulative training FLOPs, log scale"
    stand_in = 1e3 / 10**0.75
    line = curves(ax)["with time"]
    np.testing.assert_allclose(data(line, "x"), [stand_in, *(3 * f for f in FLOPS[1:])])
    ticks = tick_values(ax, "x")
    assert ticks[0] == pytest.approx(stand_in)
    assert ticks[1:] == [10.0**k for k in range(3, 10)]
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == ["0", "1k", "10k", "100k", "1M", "10M", "100M", "1G"]
    assert [t for t in ax.texts if t.get_text() == "//"]
    assert any(np.isclose(tick_values(ax, "y"), 0.5))


def test_without_bayes(against_flops: tuple[Figure, str]) -> None:
    """With no Bayes level, the caption says why, and chance alone tops the
    references' column."""
    figure, caption = against_flops
    assert "Bayes-optimal" not in curves(figure.axes[0])
    assert caption.endswith("Bayes level not shown: no closed form on this setting.")
    assert legend_columns(figure)[-1][0] == "Chance"
    assert not any("Bayes-optimal" in column for column in legend_columns(figure))


def test_one_panel_mean_and_interval(one_panel: tuple[Any, ...]) -> None:
    """With instantaneous=False, one panel draws prospective risk over time.
    From 10 seeds, each curve is the mean with its 95% interval as a band.
    Every step is on a linear axis ticked at its ends. One model is red."""
    figure, caption, risks = one_panel
    (ax,) = figure.axes
    assert ax.get_ylabel() == "Prospective risk"
    assert ax.get_xscale() == "linear"
    assert ax.get_xlabel() == "Time step"
    assert tick_values(ax, "x") == [1.0, 5.0]
    line = curves(ax)["with time"]
    assert to_hex(line.get_color()) == SINGLE_FAMILY_COLOR.lower()
    np.testing.assert_allclose(data(line, "y"), risks.mean(axis=0))
    np.testing.assert_allclose(data(line, "x"), STEP_CHECKPOINTS)
    assert line.get_linewidth() > mpl.rcParamsDefault["lines.linewidth"]
    (band,) = bands(ax)
    vertices = np.asarray(band.get_paths()[0].vertices, dtype=float)
    half = 1.96 * risks.std(axis=0, ddof=1) / np.sqrt(len(risks))
    low, high = risks.mean(axis=0) - half, risks.mean(axis=0) + half
    for t, lo, hi in zip(STEP_CHECKPOINTS, low, high, strict=True):
        at_t = vertices[np.isclose(vertices[:, 0], t), 1]
        assert np.isclose(at_t.min(), lo)
        assert np.isclose(at_t.max(), hi)
    assert band.get_alpha() == pytest.approx(0.2)
    assert not [ln for ln in unlabeled(ax) if ln.get_color() == line.get_color()]
    assert "mean over 10 seeds per arm" in caption
    assert "95% interval" in caption


def test_end_ticks_follow_new_limits(one_panel: tuple[Any, ...]) -> None:
    """After a caller changes the limits, the end ticks sit at the new ends.

    The Bayes level, 0.1, is in view and keeps its tick. Chance, 0.5, is not.
    """
    (ax,) = one_panel[0].axes
    limits = ax.get_ylim()
    try:
        ax.set_ylim(0.0, 0.3)
        assert tick_values(ax, "y") == pytest.approx([0.0, 0.1, 0.3])
    finally:
        ax.set_ylim(*limits)


def test_given_axes_must_match_the_panels(resources: dict[str, Any]) -> None:
    """A figure drawn into given axes needs one axes per panel."""
    run = make(resources)
    with pytest.raises(ValueError, match="1 axes"):
        plot_risk([run], instantaneous=False, ax=plt.subplots(1, 2)[1])
    with pytest.raises(ValueError, match="needs 2 axes"):
        plot_risk([run], ax=plt.subplots()[1])


def test_paired_differences(paired: tuple[Any, ...]) -> None:
    """Each arm with time features is paired, by seed, with its time-ablated
    twin. The curve is the mean difference with its interval, over linear
    time, about a zero line in the ink."""
    figure, caption, differences = paired
    (ax,) = figure.axes
    assert ax.get_title() == "with time minus without time"
    assert ax.get_xscale() == "linear"
    median = next(ln for ln in ax.get_lines() if ln.get_linewidth() == 2.0)
    np.testing.assert_allclose(data(median, "y"), differences.mean(axis=0))
    zero = next(ln for ln in ax.get_lines() if list(data(ln, "y")) == [0, 0])
    assert to_hex(zero.get_color()) == INK
    assert bands(ax)
    low, high = ax.get_ylim()
    assert low <= 0 <= high
    assert 0.0 in tick_values(ax, "y")
    assert "per pair" in caption


def test_size_fonts_and_spines(shared_figures: list[Figure]) -> None:
    """Figures are 7.2 inches wide or less, with text of 10 pt or more, and no
    top or right spine or grid."""
    for figure in shared_figures:
        assert figure.get_figwidth() <= 7.2
        texts = [t for t in figure.findobj(Text) if t.get_text()]
        assert texts
        assert all(float(t.get_fontsize()) >= 10 for t in texts)
        scaled = max(10.0, 12 * figure.get_figwidth() / 6.5)
        for ax in figure.axes:
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                assert float(label.get_fontsize()) == pytest.approx(scaled)
            assert not ax.spines["top"].get_visible()
            assert not ax.spines["right"].get_visible()
            assert not any(g.get_visible() for g in ax.get_xgridlines())


def test_dark_page_colors(shared_figures: list[Figure]) -> None:
    """Figures are drawn for a dark page: an opaque background and light ink."""
    for figure in shared_figures:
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


def test_theme_faces(over_time: tuple[Any, ...]) -> None:
    """Labels, ticks and legends are in the body face, panel titles in the sans."""
    figure = over_time[0]
    figure.canvas.draw()
    for ax in figure.axes:
        assert ax.title.get_fontfamily()[0] == "NewComputerModern Sans"
        resolved = fontManager.findfont(ax.title.get_fontproperties())
        assert Path(resolved).name == "NewCMSans10-Bold.otf"
        assert ax.title.get_fontweight() in ("bold", 700)
        for text in [ax.xaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]:
            assert text.get_fontfamily()[0] == "NewComputerModern"
    for text in figure.legends[0].get_texts():
        if text.get_text():
            assert text.get_fontfamily()[0] == "NewComputerModern"
            resolved = fontManager.findfont(text.get_fontproperties())
            assert Path(resolved).name == "NewCM10-Book.otf"

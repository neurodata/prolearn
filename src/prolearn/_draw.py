"""The drawing code behind :mod:`prolearn.plotting`.

It imports matplotlib and numpy at the top, so :mod:`prolearn.plotting`
imports it only when a function is called.
"""

from __future__ import annotations

import base64
import io
import logging
import math
import warnings
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from fontTools import subset
from fontTools.ttLib import TTFont
from matplotlib.axes import Axes
from matplotlib.axis import Axis as MplAxis
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.patches import Rectangle
from matplotlib.ticker import (
    FixedLocator,
    Formatter,
    FuncFormatter,
    Locator,
    LogLocator,
    NullFormatter,
    NullLocator,
)
from numpy.typing import NDArray

from prolearn.plotting import _TIME_FEATURES, FAMILY_COLORS, arm_styles
from prolearn.results import _validate

FONTS = Path(__file__).parent / "fonts"
BODY_FONT = FONTS / "NewCM10-Book.otf"
TITLE_FONT = FONTS / "NewCMSans10-Bold.otf"
for _font in (BODY_FONT, TITLE_FONT):
    fontManager.addfont(str(_font))
BODY_FAMILY = FontProperties(fname=BODY_FONT).get_name()
TITLE_FAMILY = FontProperties(fname=TITLE_FONT).get_name()
FONT_FILES: Mapping[str, Path] = {BODY_FAMILY: BODY_FONT, TITLE_FAMILY: TITLE_FONT}
TITLE_WEIGHT = "bold"
BACKGROUND = "#05070b"
INK = "#f4f7fb"
MUTED = "#a6b2c4"
SVG_NS = "http://www.w3.org/2000/svg"
MAX_WIDTH = 7.2
FONT_SIZE = 10
TICK_SIZE = 12
TICK_WIDTH = 6.5
MAJOR_TICK = 6.0
MINOR_TICK = 3.0
SI_PREFIXES: Mapping[int, str] = {
    -6: "µ",
    -3: "m",
    0: "",
    3: "k",
    6: "M",
    9: "G",
    12: "T",
    15: "P",
    18: "E",
}
MEDIAN_WIDTH = 2.0
SEED_WIDTH = 0.8
MARKER_SIZE = 5.0
REFERENCE_WIDTH = 1.0
BAND_ALPHA = 0.2
BAND_FROM = 10
INTERVAL_Z = 1.96
ZERO_DECADES = 0.75
BREAK_DECADES = 0.4
BREAK_MARK = "//"
PANEL_GAP = 0.12
LEVEL_TOLERANCE = 1e-9
NEAR_ZERO_LABELS = 1.5
CHANCE_LABEL = "Chance"
BAYES_LABEL = "Bayes-optimal"
REFERENCE_LABELS = (CHANCE_LABEL, BAYES_LABEL)
DIFFERENCE_LEVELS_NOTE = (
    "Both arms share the chance and Bayes-optimal levels, so on a difference "
    "both fall on the zero line."
)
BAYES_STYLE: Mapping[str, Any] = {
    "color": INK,
    "linestyle": "--",
    "linewidth": REFERENCE_WIDTH,
}
CHANCE_STYLE: Mapping[str, Any] = {
    "color": MUTED,
    "linestyle": ":",
    "linewidth": REFERENCE_WIDTH,
}
ZERO_STYLE: Mapping[str, Any] = {
    "color": INK,
    "linestyle": "-",
    "linewidth": REFERENCE_WIDTH,
}
RC: Mapping[str, Any] = {
    "font.size": FONT_SIZE,
    "axes.titlesize": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE,
    "font.family": [BODY_FAMILY, "DejaVu Sans"],
    "svg.fonttype": "none",
    "figure.facecolor": BACKGROUND,
    "axes.facecolor": BACKGROUND,
    "savefig.facecolor": BACKGROUND,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
}
X_LABELS: Mapping[str, str] = {
    "t": "Time step",
    "train_flops": "Cumulative training FLOPs",
    "train_joules": "Cumulative training energy (joules)",
}

Array = NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class Arm:
    """The seeds of one arm, sorted by seed."""

    algorithm: str
    family: str
    time_features: str | None
    mode: str
    checkpoints: tuple[int, ...]
    results: tuple[Mapping[str, Any], ...]

    @property
    def seeds(self) -> tuple[int, ...]:
        """The seeds, in order."""
        return tuple(result["run"]["seed"] for result in self.results)

    def name(self) -> str:
        """Describe the arm in an error message."""
        return (
            f"arm {self.algorithm!r} (family {self.family!r}, "
            f"mode {self.mode!r}, time features {self.time_features!r})"
        )


@contextmanager
def style() -> Generator[None]:
    """Draw with the package's settings, leaving the user's untouched."""
    with mpl.rc_context(dict(RC)):
        yield


def set_title(ax: Axes, text: str, **kwargs: Any) -> None:
    """Title a panel in the title face, New Computer Modern Sans Bold."""
    ax.set_title(text, fontfamily=TITLE_FAMILY, fontweight=TITLE_WEIGHT, **kwargs)


def expand(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Validate a setting's file and view each run on its own.

    Each view has ``run``, the run's fields with the setting, ``series`` and
    ``reference``.
    """
    _validate(dict(result))
    return [
        {
            "run": {
                **{key: value for key, value in run.items() if key != "series"},
                "setting": result["setting"],
            },
            "series": run["series"],
            "reference": result["reference"],
        }
        for run in result["runs"]
    ]


def group(results: Sequence[Mapping[str, Any]]) -> list[Arm]:
    """Group the runs into arms, in order of appearance."""
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for result in results:
        run = result["run"]
        key = (run["algorithm"], run["family"], run["time_features"], run["mode"])
        groups.setdefault(key, []).append(result)
    arms = []
    for (algorithm, family, time_features, mode), files in groups.items():
        files = sorted(files, key=lambda r: r["run"]["seed"])
        arm = Arm(
            algorithm,
            family,
            time_features,
            mode,
            tuple(files[0]["run"]["checkpoints"]),
            tuple(files),
        )
        seeds = arm.seeds
        if len(set(seeds)) < len(seeds):
            raise ValueError(f"{arm.name()} has a seed more than once")
        for result in files:
            if tuple(result["run"]["checkpoints"]) != arm.checkpoints:
                raise ValueError(
                    f"{arm.name()}: seed {result['run']['seed']} has other "
                    f"checkpoints than seed {seeds[0]}"
                )
        arms.append(arm)
    return arms


def levels(results: Sequence[Mapping[str, Any]]) -> tuple[float, float | None, str]:
    """Read the chance and Bayes levels of the setting's file.

    Returns the chance level, the Bayes level or ``None``, and a caption note
    for a missing Bayes level.
    """
    reference = results[0]["reference"]
    chance = reference["chance"]["value"]
    if chance is None:
        reason = reference["chance"]["reason"].rstrip(".")
        raise ValueError(
            "every results figure draws the chance level, and this file has "
            f"none: {reason}."
        )
    bayes = reference["bayes"]["value"]
    note = (
        ""
        if bayes is not None
        else f"Bayes level not shown: {reference['bayes']['reason'].rstrip('.')}."
    )
    return chance, bayes, note


def colors(
    arms: Sequence[Arm], palette: Mapping[str, str] | None = None
) -> dict[Arm, tuple[str, str, str]]:
    """Pick each arm's color, line style and marker, by :func:`arm_styles`.

    ``palette`` maps an arm's algorithm to a color that replaces its
    family's. Line style still follows the mode, and markers tell apart the
    arms that share a color and line style.
    """
    styles = arm_styles(
        [
            {
                "algorithm": arm.algorithm,
                "family": arm.family,
                "mode": arm.mode,
                "time_features": arm.time_features,
            }
            for arm in arms
        ],
        palette,
    )
    return {
        arm: (style["color"], style["dash"], style["marker"])
        for arm, style in zip(arms, styles, strict=True)
    }


def labels(arms: Sequence[Arm]) -> dict[Arm, str]:
    """Label each arm by its algorithm, unique within the figure.

    Arms that share an algorithm name add the fields that tell them apart:
    family, mode or time features. An algorithm named like a reference line
    is refused, since the legend could not tell them apart.
    """
    for arm in arms:
        if arm.algorithm in REFERENCE_LABELS:
            raise ValueError(
                f"{arm.name()}: {arm.algorithm!r} is a reference line's label"
            )
    shared: dict[str, list[Arm]] = {}
    for arm in arms:
        shared.setdefault(arm.algorithm, []).append(arm)
    names = {}
    for algorithm, group_arms in shared.items():
        fields = [
            field
            for field in ("family", "mode", "time_features")
            if len({getattr(arm, field) for arm in group_arms}) > 1
        ]
        for arm in group_arms:
            parts = [
                getattr(arm, field)
                or ("no time" if field == "time_features" else "none")
                for field in fields
            ]
            names[arm] = ", ".join([algorithm, *parts])
    return names


def values(arm: Arm, key: str) -> Array:
    """Read one value per seed and checkpoint, as a seeds by checkpoints array.

    A null risk becomes NaN. An absent reading is an error.
    """
    if key == "t":
        return np.array([arm.checkpoints] * len(arm.results), dtype=float)
    rows = []
    for result in arm.results:
        row = []
        for record in result["series"]:
            value = record[key]
            if isinstance(value, Mapping):
                if value["value"] is None:
                    raise ValueError(
                        f"{arm.name()}: seed {result['run']['seed']} has no "
                        f"{key} reading at t = {record['t']}"
                    )
                value = value["value"]
            row.append(math.nan if value is None else value)
        rows.append(row)
    return np.array(rows, dtype=float)


def summarize(data: Array) -> tuple[Array, Array, Array]:
    """The mean over seeds and its 95% interval, ignoring NaN.

    The interval is the mean plus or minus ``INTERVAL_Z`` standard errors.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(data, axis=0)
        count = np.sum(~np.isnan(data), axis=0)
        spread = np.nanstd(data, axis=0, ddof=1) if len(data) > 1 else 0 * mean
        half = INTERVAL_Z * np.nan_to_num(spread) / np.sqrt(np.maximum(count, 1))
    return mean, mean - half, mean + half


def draw_curve(
    ax: Axes,
    x: Array,
    y: Array,
    *,
    color: str,
    linestyle: str,
    label: str | None,
    marker: str = "",
) -> list[float]:
    """Draw a center curve and its spread. Returns the y values drawn.

    The curve is the mean over seeds, with ``marker`` at each checkpoint.
    From ``BAND_FROM`` seeds a band shows its 95% interval. Below, each seed
    is a thin line without markers.
    """
    x_center = summarize(x)[0]
    center, low, high = summarize(y)
    drawn = [center]
    if len(y) >= BAND_FROM:
        ax.fill_between(x_center, low, high, color=color, alpha=BAND_ALPHA, linewidth=0)
        drawn += [low, high]
    else:
        for x_seed, y_seed in zip(x, y, strict=True):
            ax.plot(
                x_seed,
                y_seed,
                color=color,
                linestyle=linestyle,
                linewidth=SEED_WIDTH,
            )
        drawn.append(y)
    ax.plot(
        x_center,
        center,
        color=color,
        linestyle=linestyle,
        linewidth=MEDIAN_WIDTH,
        marker=marker or None,
        markersize=MARKER_SIZE,
        label=label,
    )
    return [
        float(v)
        for v in np.concatenate([np.ravel(d) for d in drawn])
        if not math.isnan(v)
    ]


def number(value: float) -> str:
    """Format a tick label."""
    if value == 0:
        return "0"
    if float(value).is_integer() and abs(value) < 1e5:
        return str(int(value))
    text = f"{value:.3g}"
    if "e" in text:
        mantissa, exponent = text.split("e")
        return f"{mantissa}e{int(exponent)}"
    return text


def tick_label(value: float, _position: int | None = None) -> str:
    """Format a tick label, as matplotlib's formatter calls it."""
    return number(value)


def tick_size(ax: Axes) -> float:
    """Tick label size: 12 pt on a 6.5-inch figure, scaled to this one's width.

    It never drops below the 10 pt every figure keeps.
    """
    figure = ax.get_figure()
    width = figure.get_figwidth() if isinstance(figure, Figure) else TICK_WIDTH
    return max(FONT_SIZE, TICK_SIZE * width / TICK_WIDTH)


def si_number(value: float) -> str:
    """Write a positive number with an SI prefix, such as "20k" or "5m".

    Outside the prefixes' range it falls back to scientific notation.
    """
    group = 3 * math.floor(math.log10(value) / 3 + 1e-9)
    if group not in SI_PREFIXES:
        return number(value)
    mantissa = float(f"{value / 10.0**group:.3g}")
    if mantissa >= 1000 and group + 3 in SI_PREFIXES:
        # Rounding can carry into the next prefix, as 999,700 to 1M.
        group += 3
        mantissa = float(f"{value / 10.0**group:.3g}")
    text = str(int(mantissa)) if mantissa.is_integer() else f"{mantissa:g}"
    return text + SI_PREFIXES[group]


def decade_label(exponent: int) -> str:
    """Name a power of ten with an SI prefix, such as "10k" or "1M"."""
    return si_number(10.0**exponent)


def decades(low: float, high: float) -> list[int]:
    """The exponents of the powers of ten from ``low`` to ``high``."""
    first = math.ceil(math.log10(low) - 1e-9)
    last = math.floor(math.log10(high) + 1e-9)
    return list(range(first, last + 1))


def log_ticks(axis: Any, low: float, high: float) -> None:
    """A long tick at each decade and short ones at 2 to 9 within it.

    Every decade is labeled, by :class:`DecadeLabels`. With no decade in
    range, the ends are ticked and labeled instead.
    """
    exponents = decades(low, high)
    if not exponents:
        axis.set_major_locator(FixedLocator([low, high]))
        axis.set_major_formatter(FuncFormatter(log_end_label))
    else:
        axis.set_major_locator(FixedLocator([10.0**e for e in exponents]))
        axis.set_major_formatter(DecadeLabels(exponents))
    axis.set_minor_locator(LogLocator(base=10, subs=tuple(range(2, 10))))
    axis.set_minor_formatter(NullFormatter())


def axis_points(axis: object) -> float:
    """An axis's drawn length in points, or 0 before it has one."""
    if not isinstance(axis, MplAxis):
        return 0.0
    ax = axis.axes
    figure = ax.get_figure()
    if not isinstance(figure, Figure):
        return 0.0
    box = ax.get_window_extent()
    pixels = box.height if axis is ax.yaxis else box.width
    return float(pixels) * 72 / float(figure.dpi)


def view(axis: object, low: float, high: float) -> tuple[float, float]:
    """An axis's current view limits, or ``low`` and ``high`` without one."""
    if not isinstance(axis, MplAxis):
        return low, high
    vmin, vmax = axis.get_view_interval()
    return float(min(vmin, vmax)), float(max(vmin, vmax))


class DecadeLabels(Formatter):
    """Label every decade with an SI prefix, and nothing between decades."""

    def __init__(self, exponents: Sequence[int]) -> None:
        self.exponents = list(exponents)

    def __call__(self, x: float, pos: int | None = None) -> str:
        """The label of the decade at ``x``, or nothing off a decade."""
        if x <= 0:
            return ""
        exponent = round(math.log10(x))
        if exponent not in self.exponents or not math.isclose(x, 10.0**exponent):
            return ""
        return decade_label(exponent)


def log_end_label(value: float, _position: int | None = None) -> str:
    """Label a log axis's end tick with an SI prefix, as matplotlib calls it."""
    return si_number(value) if value > 0 else number(value)


class EndTicks(Locator):
    """Ticks at a linear axis's ends, and at zero when the axis includes it.

    The ends are the axis's view limits, so the ticks follow a later
    ``set_ylim``. An end tick closer to zero than 1.5 tick-label heights is
    dropped, so its label does not touch the zero label. The distance is
    read from the axis's drawn length each time the axis is drawn.
    """

    def __init__(self, low: float, high: float, label_points: float) -> None:
        self.low = low
        self.high = high
        self.label_points = label_points

    def __call__(self) -> Sequence[float]:
        """Return the ticks for the axis as it is drawn now."""
        return self.tick_values(*view(self.axis, self.low, self.high))

    def tick_values(self, vmin: float, vmax: float) -> Sequence[float]:
        """The ends, and zero, without an end that crowds zero."""
        ticks = [vmin, vmax]
        if vmin < 0 < vmax:
            length = axis_points(self.axis)
            if length > 0:
                near = NEAR_ZERO_LABELS * self.label_points / length * (vmax - vmin)
                ticks = [tick for tick in ticks if abs(tick) >= near]
            ticks.append(0.0)
        return sorted(ticks)


class WithLevels(Locator):
    """Another locator's ticks, plus ticks at the reference levels.

    A tick of the other locator closer to a level than 1.5 tick-label
    heights is dropped, so the level's label stays readable.
    """

    def __init__(self, inner: Locator, levels: Sequence[float], label_points: float):
        self.inner = inner
        self.levels = list(levels)
        self.label_points = label_points

    def set_axis(self, axis: Any) -> None:
        """Share the axis with the inner locator."""
        super().set_axis(axis)
        self.inner.set_axis(axis)

    def __call__(self) -> Sequence[float]:
        """Return the ticks for the axis as it is drawn now."""
        vmin, vmax = view(self.axis, min(self.levels), max(self.levels))
        return self.tick_values(vmin, vmax)

    def tick_values(self, vmin: float, vmax: float) -> Sequence[float]:
        """The inner ticks away from the levels, and the levels in view."""
        levels = [v for v in self.levels if vmin <= v <= vmax]
        length = axis_points(self.axis)
        near = (
            NEAR_ZERO_LABELS * self.label_points / length * (vmax - vmin)
            if length > 0
            else 0.0
        )
        inner = [
            v
            for v in self.inner.tick_values(vmin, vmax)
            if all(abs(v - level) >= near for level in levels)
        ]
        return sorted(set(inner) | set(levels))


def bound(ax: Axes, which: str, low: float, high: float, *, log: bool) -> None:
    """Fix an axis to its data range and tick it.

    A linear axis is ticked at its ends and at zero, by :class:`EndTicks`.
    A log axis is ticked at each decade, with minor ticks between.
    """
    if high <= low:
        high = low * 10 if log else low + 1
    axis = ax.xaxis if which == "x" else ax.yaxis
    if which == "x":
        ax.set_xscale("log" if log else "linear")
        ax.set_xlim(low, high)
    else:
        ax.set_yscale("log" if log else "linear")
        ax.set_ylim(low, high)
    if log:
        log_ticks(axis, low, high)
    else:
        axis.set_major_locator(EndTicks(low, high, tick_size(ax)))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FuncFormatter(tick_label))
    axis.set_tick_params(which="major", length=MAJOR_TICK)
    axis.set_tick_params(which="minor", length=MINOR_TICK)
    axis.set_tick_params(which="both", labelsize=tick_size(ax))


def zero_stand_in(x: Array) -> float | None:
    """Where a log axis draws 0: ``ZERO_DECADES`` below the least positive value.

    Returns None when ``x`` has no zero.
    """
    finite = x[np.isfinite(x)]
    if not np.any(finite == 0):
        return None
    positive = finite[finite > 0]
    least = float(positive.min()) if positive.size else 1.0
    return least / 10**ZERO_DECADES


def with_stand_in(x: Array, zero: float | None) -> Array:
    """``x`` with each 0 moved to the stand-in position."""
    return x if zero is None else np.where(x == 0, zero, x)


class AboveBreak(Locator):
    """Another locator's ticks, without those left of the axis break."""

    def __init__(self, inner: Locator, low: float, extra: Sequence[float]) -> None:
        self.inner = inner
        self.low = low
        self.extra = list(extra)

    def set_axis(self, axis: Any) -> None:
        """Share the axis with the inner locator."""
        super().set_axis(axis)
        self.inner.set_axis(axis)

    def __call__(self) -> Sequence[float]:
        """The inner ticks at or right of the break, plus the extra ones."""
        return sorted([v for v in self.inner() if v >= self.low] + self.extra)

    def tick_values(self, vmin: float, vmax: float) -> Sequence[float]:
        """The inner ticks in the range, at or right of the break."""
        inner = self.inner.tick_values(vmin, vmax)
        return sorted([v for v in inner if v >= self.low] + self.extra)


def mark_zero(ax: Axes, zero: float) -> None:
    """Tick and label 0 at its stand-in position, past an axis break.

    The break sits ``BREAK_DECADES`` right of the stand-in. Ticks between
    the two are dropped, since the axis there is not to scale.
    """
    axis = ax.xaxis
    cut = zero * 10**BREAK_DECADES
    labels = axis.get_major_formatter()

    def label(value: float, pos: int | None = None) -> str:
        return "0" if math.isclose(value, zero) else labels(value, pos)

    axis.set_major_locator(AboveBreak(axis.get_major_locator(), cut, [zero]))
    axis.set_major_formatter(FuncFormatter(label))
    axis.set_minor_locator(AboveBreak(axis.get_minor_locator(), cut, []))
    ax.text(
        (cut * zero) ** 0.5,
        0.0,
        BREAK_MARK,
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="center",
        fontsize=tick_size(ax),
        clip_on=False,
        bbox={"facecolor": BACKGROUND, "edgecolor": "none", "pad": 0.0},
    )


def x_label(against: str, *, log: bool) -> str:
    """The x axis label, saying log on a log axis."""
    return X_LABELS[against] + (", log scale" if log else "")


def seeds_note(counts: Sequence[int], what: str, unit: str) -> str:
    """Say how many seeds each curve averages and what the spread shows."""
    low, high = min(counts), max(counts)
    seeds = f"{low} seeds" if low == high else f"{low} to {high} seeds"
    sentences = [f"{what} the mean over {seeds} per {unit}."]
    if high >= BAND_FROM:
        sentences.append("Bands show the mean's 95% interval.")
    if low < BAND_FROM:
        sentences.append("Thin lines show each seed.")
    return " ".join(sentences)


def new_axes(n: int, *, sharey: bool) -> list[Axes]:
    """Make a figure 7.2 inches wide with ``n`` panels, two per row."""
    columns = min(n, 2)
    rows = math.ceil(n / columns)
    width = MAX_WIDTH
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(width, 2.8 * rows + 0.6),
        sharey=sharey,
        layout="constrained",
        squeeze=False,
    )
    engine = figure.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(wspace=PANEL_GAP)
    flat = list(axes.ravel())
    for extra in flat[n:]:
        figure.delaxes(extra)
    return flat[:n]


def as_axes(ax: Axes | Sequence[Axes], n: int) -> list[Axes]:
    """Check that the caller gave ``n`` axes."""
    given = (
        [ax] if isinstance(ax, Axes) else list(np.ravel(np.asarray(ax, dtype=object)))
    )
    if len(given) != n:
        raise ValueError(f"this figure draws {n} panels, so ax needs {n} axes")
    return given


def legend_columns(
    arms: Sequence[Arm], names: Mapping[Arm, str]
) -> list[list[str | None]]:
    """Lay the arms' labels out in legend columns, one per model and variant.

    :data:`FAMILY_COLORS` gives each model one color, shared by its batch
    family and its online counterpart, such as batch MLP and online MLP, or
    batch GBT and online ARF, and a column holds one model. A model may have
    a batch family alone, as a forecaster does. The models with a batch
    family alone share one column, one model to a row, in the palette's
    order, as an online family sits below its batch family. The arms with
    harmonic features and the arms without share their model's column. Each
    other kind of time features, such as rotary steps, takes a column of its
    own beside it.
    Rows line up across columns, batch above online: harmonic features
    first, then none. Without a harmonic arm, the arms without time take
    the first rows. Arms that share a family, mode and time features, such
    as polynomial features on different windows, fill their column's free
    rows in order of appearance, below the first of them. ``None`` marks a
    row a column has no arm for.
    """
    # Arms without time sit below the harmonic arms of their model. With no
    # harmonic arm in the figure, they take its rows instead of leaving them
    # blank.
    harmonic = any(arm.time_features == "harmonic" for arm in arms)
    rank = {"harmonic": 0, None: int(harmonic)}
    for features in _TIME_FEATURES:
        rank.setdefault(features, len(rank))
    colors = list(dict.fromkeys(FAMILY_COLORS.values()))
    model = {f: colors.index(c) for f, c in FAMILY_COLORS.items()}
    online = {f: int(f.split(maxsplit=1)[0] == "online") for f in FAMILY_COLORS}
    # The families with no online counterpart share the first one's column,
    # each a row below the last.
    shared = Counter(FAMILY_COLORS.values())
    alone = [f for f, c in FAMILY_COLORS.items() if shared[c] == 1]
    for i, family in enumerate(alone):
        model[family] = model[alone[0]]
        online[family] = i

    def column(arm: Arm) -> tuple[int, int]:
        kind = rank[arm.time_features]
        return model[arm.family], kind if kind > 1 else 0

    def row(arm: Arm) -> tuple[int, int]:
        kind = rank[arm.time_features]
        return kind if kind <= 1 else 0, online[arm.family]

    # Each arm's place among the arms that would take its legend slot, so
    # that no arm takes another's.
    seen: dict[tuple[tuple[int, int], tuple[int, int]], int] = {}
    place: dict[Arm, int] = {}
    for arm in arms:
        key = (column(arm), row(arm))
        place[arm] = seen.get(key, 0)
        seen[key] = place[arm] + 1

    first = [arm for arm in arms if place[arm] == 0]
    rows = sorted({row(arm) for arm in first})
    columns: dict[tuple[int, int], dict[tuple[int, int], str]] = {}
    for arm in first:
        columns.setdefault(column(arm), {})[row(arm)] = names[arm]
    for arm in arms:
        if place[arm] == 0:
            continue
        slots = columns[column(arm)]
        free = [r for r in rows if r > row(arm) and r not in slots]
        if not free:
            # A row below every other, which no other column fills.
            free = [(rows[-1][0] + 1, 0)]
            rows.append(free[0])
        slots[free[0]] = names[arm]
    return [[columns[key].get(r) for r in rows] for key in sorted(columns)]


def blank() -> Rectangle:
    """A legend entry that draws nothing, to pad a short column."""
    return Rectangle((0, 0), 0, 0, fill=False, edgecolor="none", visible=False)


def tuck_references(
    groups: list[list[str | None]], references: list[str | None]
) -> list[list[str | None]] | None:
    """Put the reference lines in the blank rows of the last model column.

    The labels fill that column's blank rows from the top, after its last
    label. ``None`` when the column has too few blank rows for them.
    """
    if not groups:
        return None
    height = max(len(column) for column in groups)
    last = list(groups[-1]) + [None] * (height - len(groups[-1]))
    used = max(i for i, name in enumerate(last) if name is not None)
    free = len(last) - used - 1
    labels = [name for name in references if name is not None]
    if len(labels) > free:
        return None
    last[used + 1 : used + 1 + len(labels)] = labels
    return [*groups[:-1], last]


def add_legend(
    figure: Figure, axes: Sequence[Axes], columns: Sequence[Sequence[str | None]]
) -> None:
    """Put one legend below the panels, with a column per model.

    ``columns`` lists each column's labels, top to bottom, with ``None`` for
    a blank row. The reference lines, and any other labeled artist, share a
    last column. When that legend is wider than the figure, they move into
    the blank rows of the last model column instead, if it has room, by
    :func:`tuck_references`. Matplotlib fills a legend column by column, so
    short columns are padded with blank entries.
    """
    entries: dict[str, Any] = {}
    for ax in axes:
        handles, names = ax.get_legend_handles_labels()
        for handle, name in zip(handles, names, strict=True):
            entries.setdefault(name, handle)
    placed = {name for column in columns for name in column}
    rest: list[str | None] = [name for name in entries if name not in placed]
    models = [
        [name if name in entries else None for name in column] for column in columns
    ]
    models = [column for column in models if any(column)]
    groups = [column for column in [*models, rest] if any(column)]
    legend = draw_legend(figure, entries, groups)
    if legend.get_window_extent().width <= figure.bbox.width:
        return
    tucked = tuck_references(models, rest) if any(rest) else None
    if tucked is not None:
        legend.remove()
        draw_legend(figure, entries, tucked)


def draw_legend(
    figure: Figure, entries: Mapping[str, Any], groups: Sequence[Sequence[str | None]]
) -> Any:
    """Draw the legend's columns, padding the short ones with blank entries."""
    height = max(len(column) for column in groups)
    handles: list[Any] = []
    names: list[str] = []
    for column in groups:
        padded = list(column) + [None] * (height - len(column))
        handles += [blank() if name is None else entries[name] for name in padded]
        names += ["" if name is None else name for name in padded]
    return figure.legend(
        handles,
        names,
        loc="outside lower center",
        ncol=len(groups),
        frameon=False,
        # Narrower than matplotlib's 2, 2 and 0.8, so a column per model fits
        # every family of the palette across the figure.
        handlelength=1.2,
        columnspacing=0.8,
        handletextpad=0.5,
    )


def plot_risk(
    result: Mapping[str, Any],
    *,
    against: str,
    instantaneous: bool,
    ax: Axes | Sequence[Axes] | None,
    palette: Mapping[str, str] | None = None,
) -> tuple[Figure, str]:
    """Draw risk; see :func:`prolearn.plotting.plot_risk`.

    ``palette`` maps an arm's algorithm to its color, as in :func:`colors`.
    """
    results = expand(result)
    arms = group(results)
    chance, bayes, note = levels(results)
    styles = colors(arms, palette)
    names = labels(arms)
    keys = (
        ["prospective_risk", "instantaneous_risk"]
        if against == "t" and instantaneous
        else ["prospective_risk"]
    )
    xs = {arm: values(arm, against) for arm in arms}
    log = against != "t"
    zero = (
        zero_stand_in(np.concatenate([np.ravel(x) for x in xs.values()]))
        if log
        else None
    )
    xs = {arm: with_stand_in(x, zero) for arm, x in xs.items()}
    with style():
        axes = (
            new_axes(len(keys), sharey=True) if ax is None else as_axes(ax, len(keys))
        )
        drawn = [chance] + ([bayes] if bayes is not None else [])
        for panel, key in zip(axes, keys, strict=True):
            for arm in arms:
                color, linestyle, marker = styles[arm]
                drawn += draw_curve(
                    panel,
                    xs[arm],
                    values(arm, key),
                    color=color,
                    linestyle=linestyle,
                    marker=marker,
                    label=names[arm],
                )
            panel.axhline(chance, label=CHANCE_LABEL, **CHANCE_STYLE)
            if bayes is not None:
                panel.axhline(bayes, label=BAYES_LABEL, **BAYES_STYLE)
        x_all = np.concatenate([np.ravel(x) for x in xs.values()])
        for i, (panel, key) in enumerate(zip(axes, keys, strict=True)):
            bound(panel, "x", float(np.nanmin(x_all)), float(np.nanmax(x_all)), log=log)
            if zero is not None:
                mark_zero(panel, zero)
            bound(panel, "y", 0.0, max(drawn), log=False)
            panel.yaxis.set_major_locator(
                WithLevels(
                    panel.yaxis.get_major_locator(),
                    [chance] + ([bayes] if bayes is not None else []),
                    tick_size(panel),
                )
            )
            panel.set_xlabel(x_label(against, log=log))
            title = (
                "Prospective risk"
                if key == "prospective_risk"
                else ("Instantaneous risk")
            )
            if len(keys) == 1:
                panel.set_ylabel(title)
            else:
                set_title(panel, title)
                if i == 0:
                    panel.set_ylabel("Risk")
        figure = axes[0].get_figure()
        assert isinstance(figure, Figure)
        add_legend(figure, axes, legend_columns(arms, names))
    caption = seeds_note([len(arm.results) for arm in arms], "Curves show", "arm")
    return figure, " ".join(filter(None, [caption, note]))


def find_arm(arms: Sequence[Arm], algorithm: str) -> Arm:
    """The one arm with this algorithm name."""
    found = [arm for arm in arms if arm.algorithm == algorithm]
    if len(found) != 1:
        raise ValueError(
            f"{algorithm!r} names {len(found)} arms, and a pair needs exactly one"
        )
    return found[0]


def twins(arms: Sequence[Arm]) -> list[tuple[Arm, Arm]]:
    """Pair each arm that has time features with its time-ablated twin."""
    pairs = []
    for arm in arms:
        if arm.time_features is None:
            continue
        found = [
            other
            for other in arms
            if other.time_features is None
            and (other.family, other.mode) == (arm.family, arm.mode)
        ]
        if len(found) > 1:
            raise ValueError(f"{arm.name()} has {len(found)} time-ablated twins")
        if found:
            pairs.append((arm, found[0]))
    if not pairs:
        raise ValueError(
            "no arm with time features has a time-ablated twin, so name the pairs"
        )
    return pairs


def differences(first: Arm, second: Arm) -> Array:
    """Per-seed differences in prospective risk, paired by seed."""
    if first.checkpoints != second.checkpoints:
        raise ValueError(
            f"{first.name()} and {second.name()} have different checkpoints"
        )
    if set(first.seeds) != set(second.seeds):
        missing = sorted(set(first.seeds) ^ set(second.seeds))
        raise ValueError(
            f"{first.name()} and {second.name()} do not share seeds {missing}"
        )
    return values(first, "prospective_risk") - values(second, "prospective_risk")


def plot_paired_differences(
    result: Mapping[str, Any],
    *,
    pairs: Sequence[tuple[str, str]] | None,
    ax: Sequence[Axes] | None,
) -> tuple[Figure, str]:
    """Draw paired differences; see the public function."""
    results = expand(result)
    arms = group(results)
    levels(results)
    chosen = (
        twins(arms)
        if pairs is None
        else [(find_arm(arms, a), find_arm(arms, b)) for a, b in pairs]
    )
    if not chosen:
        raise ValueError("pairs names no pair")
    paired = list(dict.fromkeys(arm for pair in chosen for arm in pair))
    styles = colors(paired)
    names = labels(paired)
    data = [differences(first, second) for first, second in chosen]
    with style():
        axes = (
            new_axes(len(chosen), sharey=True)
            if ax is None
            else as_axes(ax, len(chosen))
        )
        drawn = [0.0]
        for panel, (first, second), diff in zip(axes, chosen, data, strict=True):
            x = values(first, "t")
            drawn += draw_curve(
                panel, x, diff, color=styles[first][0], linestyle="-", label=None
            )
            panel.axhline(0.0, **ZERO_STYLE)
            set_title(panel, f"{names[first]} minus {names[second]}")
        low, high = min(drawn), max(drawn)
        columns = min(len(axes), 2) if ax is None else len(axes)
        for i, (panel, (first, _)) in enumerate(zip(axes, chosen, strict=True)):
            checkpoints = first.checkpoints
            bound(panel, "x", checkpoints[0], checkpoints[-1], log=False)
            bound(panel, "y", low, high, log=False)
            panel.set_xlabel(x_label("t", log=False))
            if i % columns == 0:
                panel.set_ylabel("Difference in prospective risk")
        figure = axes[0].get_figure()
        assert isinstance(figure, Figure)
    counts = [len(first.results) for first, _ in chosen]
    return figure, " ".join(
        [seeds_note(counts, "Each panel shows", "pair"), DIFFERENCE_LEVELS_NOTE]
    )


def save_svg(figure: Figure, path: str | Path) -> Path:
    """Save as SVG; see :func:`prolearn.plotting.save_svg`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with style():
        buffer = io.StringIO()
        figure.savefig(buffer, format="svg")
    path.write_text(strip_line_ends(embed_fonts(buffer.getvalue())), encoding="utf-8")
    return path


ASCII_SPACE = " \t\r\f\v"


def strip_line_ends(text: str) -> str:
    """Strip ASCII whitespace from each line's end, and end with one newline.

    matplotlib ends path-data lines with a space. Stripping it lets
    pre-commit's whitespace hooks leave a redrawn figure unchanged. Only ASCII
    whitespace is stripped, as those hooks do, so a drawn no-break space stays.
    """
    lines = [line.rstrip(ASCII_SPACE) for line in text.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines) + "\n"


def font_family(style_text: str) -> str | None:
    """The first font family an SVG element's ``style`` names, if any.

    matplotlib 3.10 and later write ``font-family``. Earlier versions write
    the ``font`` shorthand, whose families follow the size in ``px``.
    """
    for part in style_text.split(";"):
        key, _, value = part.partition(":")
        key = key.strip()
        if key == "font":
            _, _, value = value.partition("px ")
        elif key != "font-family":
            continue
        family = value.split(",")[0].strip().strip("'\"")
        return family or None
    return None


def drawn_characters(svg: str) -> dict[str, set[str]]:
    """The characters each of the package's font families draws in an SVG."""
    used: dict[str, set[str]] = {}
    for element in ET.fromstring(svg).iter(f"{{{SVG_NS}}}text"):
        family = font_family(element.get("style", ""))
        if family in FONT_FILES:
            used.setdefault(family, set()).update("".join(element.itertext()))
    return used


def font_subset(path: Path, characters: set[str]) -> bytes:
    """A WOFF subset of a font, holding only ``characters``."""
    options = subset.Options()
    options.flavor = "woff"
    # Keep the font's own timestamp, so redrawing a figure gives the same bytes.
    font = TTFont(path, recalcTimestamp=False)
    subsetter = subset.Subsetter(options)
    subsetter.populate(text="".join(sorted(characters)))
    # fontTools notes each table it cannot subset. They carry no glyphs.
    logger = logging.getLogger("fontTools.subset")
    level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        subsetter.subset(font)
    finally:
        logger.setLevel(level)
    buffer = io.BytesIO()
    font.flavor = "woff"
    font.save(buffer)
    return buffer.getvalue()


def embed_fonts(svg: str) -> str:
    """Embed in an SVG a subset of each package face its text uses.

    Each face becomes an ``@font-face`` rule with a base64 WOFF subset that
    holds only the characters drawn in it, so text stays text and renders the
    same wherever the file is opened.
    """
    rules = []
    for family, characters in sorted(drawn_characters(svg).items()):
        data = base64.b64encode(font_subset(FONT_FILES[family], characters))
        weight = 700 if family == TITLE_FAMILY else 400
        rules.append(
            f"@font-face {{font-family: '{family}'; font-weight: {weight}; "
            f"src: url(data:font/woff;base64,{data.decode('ascii')}) "
            "format('woff');}"
        )
    if not rules:
        return svg
    style_element = (
        '<defs><style type="text/css">' + "\n".join(rules) + "</style></defs>"
    )
    start = svg.index("<svg")
    end = svg.index(">", start) + 1
    return svg[:end] + "\n " + style_element + svg[end:]

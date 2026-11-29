"""The drawing code behind :mod:`prolearn.plotting`.

It imports matplotlib and numpy at the top, so :mod:`prolearn.plotting`
imports it only when a function is called.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.axis import Axis as MplAxis
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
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

from prolearn.plotting import FAMILY_COLORS, LINE_STYLES, SINGLE_FAMILY_COLOR
from prolearn.results import _validate

MAX_WIDTH = 7.2
FONT_SIZE = 10
TICK_SIZE = 12
TICK_WIDTH = 6.5
MAJOR_TICK = 6.0
MINOR_TICK = 3.0
DECADE_WORDS: Mapping[int, str] = {
    4: "10 thousand",
    5: "100 thousand",
    6: "1 million",
    7: "10 million",
    8: "100 million",
    9: "1 billion",
    10: "10 billion",
    11: "100 billion",
    12: "1 trillion",
    13: "10 trillion",
    14: "100 trillion",
}
MEDIAN_WIDTH = 2.0
SEED_WIDTH = 0.8
REFERENCE_WIDTH = 1.0
BAND_ALPHA = 0.2
MEDIAN_FROM = 10
ZERO_DECADES = 0.75
BREAK_DECADES = 0.4
BREAK_MARK = "//"
PANEL_GAP = 0.12
LEVEL_TOLERANCE = 1e-9
NEAR_ZERO_LABELS = 1.5
LOG_GAP_RATIO = 4
SPACINGS = ("log", "linear")
CHANCE_LABEL = "Chance"
BAYES_LABEL = "Bayes-optimal"
REFERENCE_LABELS = (CHANCE_LABEL, BAYES_LABEL)
DIFFERENCE_LEVELS_NOTE = (
    "Both arms share the chance and Bayes-optimal levels, so on a difference "
    "both fall on the zero line."
)
CHAR_WIDTH = 0.6
LEGEND_SAMPLE_EMS = 4.0
LABEL_GAP = 1.3
BAYES_STYLE: Mapping[str, Any] = {
    "color": "black",
    "linestyle": "--",
    "linewidth": REFERENCE_WIDTH,
}
CHANCE_STYLE: Mapping[str, Any] = {
    "color": "#808080",
    "linestyle": ":",
    "linewidth": REFERENCE_WIDTH,
}
ZERO_STYLE: Mapping[str, Any] = {
    "color": "black",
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
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "svg.fonttype": "none",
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


def colors(arms: Sequence[Arm]) -> dict[Arm, tuple[str, str]]:
    """Pick each arm's color and line style."""
    for arm in arms:
        if arm.family not in FAMILY_COLORS:
            raise ValueError(
                f"{arm.name()}: family {arm.family!r} has no fixed color. "
                f"Known families: {', '.join(FAMILY_COLORS)}"
            )
        if arm.time_features not in LINE_STYLES:
            raise ValueError(
                f"{arm.name()}: time features {arm.time_features!r} have no "
                "fixed line style"
            )
    single = len({arm.family for arm in arms}) == 1
    return {
        arm: (
            SINGLE_FAMILY_COLOR if single else FAMILY_COLORS[arm.family],
            LINE_STYLES[arm.time_features],
        )
        for arm in arms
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
    """The center and quartiles over seeds, ignoring NaN.

    The center is the median from ``MEDIAN_FROM`` seeds, and the mean below,
    where a median of a few seeds jumps between their values.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        center = (
            np.nanmedian(data, axis=0)
            if len(data) >= MEDIAN_FROM
            else np.nanmean(data, axis=0)
        )
        low, high = np.nanpercentile(data, [25, 75], axis=0)
    return center, low, high


def draw_curve(
    ax: Axes,
    x: Array,
    y: Array,
    *,
    color: str,
    linestyle: str,
    label: str | None,
) -> list[float]:
    """Draw a center curve and its spread. Returns the y values drawn.

    From ``MEDIAN_FROM`` seeds the curve is the median with an interquartile
    band. Below, it is the mean, with each seed as a thin line.
    """
    x_median = summarize(x)[0]
    median, low, high = summarize(y)
    drawn = [median]
    if len(y) >= MEDIAN_FROM:
        ax.fill_between(x_median, low, high, color=color, alpha=BAND_ALPHA, linewidth=0)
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
        x_median,
        median,
        color=color,
        linestyle=linestyle,
        linewidth=MEDIAN_WIDTH,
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


def decade_label(exponent: int) -> str:
    """Name a power of ten in plain numbers or words, such as "1 million"."""
    if 0 <= exponent <= 3:
        return str(10**exponent)
    if exponent in DECADE_WORDS:
        return DECADE_WORDS[exponent]
    return f"1e{exponent}"


def decades(low: float, high: float) -> list[int]:
    """The exponents of the powers of ten from ``low`` to ``high``."""
    first = math.ceil(math.log10(low) - 1e-9)
    last = math.floor(math.log10(high) + 1e-9)
    return list(range(first, last + 1))


def label_step(n_decades: int) -> int:
    """Label every decade, or every second or third when there are many."""
    if n_decades <= 5:
        return 1
    return 2 if n_decades <= 10 else 3


def log_ticks(axis: Any, low: float, high: float, label_points: float) -> None:
    """A long tick at each decade and short ones at 2 to 9 within it.

    A regular subset of decades is labeled, by :class:`DecadeLabels`. With no
    decade in range, the ends are ticked and labeled instead.
    """
    exponents = decades(low, high)
    if not exponents:
        axis.set_major_locator(FixedLocator([low, high]))
        axis.set_major_formatter(FuncFormatter(tick_label))
    else:
        axis.set_major_locator(FixedLocator([10.0**e for e in exponents]))
        axis.set_major_formatter(DecadeLabels(exponents, label_points))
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
    """Label a regular subset of decades, spaced so the labels do not touch.

    Every decade is labeled when there is room, otherwise every second,
    third or more. The step is read from the axis's drawn length and an
    estimate of the widest label each time the axis is drawn.
    """

    def __init__(self, exponents: Sequence[int], label_points: float) -> None:
        self.exponents = list(exponents)
        self.label_points = label_points

    def step(self) -> int:
        """How many decades apart the labels sit."""
        least = label_step(len(self.exponents))
        length = axis_points(self.axis)
        low, high = view(
            self.axis, 10.0 ** self.exponents[0], 10.0 ** self.exponents[-1]
        )
        span = math.log10(high / low) if low > 0 and high > low else 0.0
        if length <= 0 or span <= 0:
            return least
        widest = max(len(decade_label(e)) for e in self.exponents)
        needed = LABEL_GAP * widest * CHAR_WIDTH * self.label_points
        return max(least, math.ceil(needed / (length / span)))

    def __call__(self, x: float, pos: int | None = None) -> str:
        """The label of the decade at ``x``, or nothing between labels."""
        if x <= 0:
            return ""
        exponent = round(math.log10(x))
        if exponent not in self.exponents or not math.isclose(x, 10.0**exponent):
            return ""
        if (exponent - self.exponents[0]) % self.step():
            return ""
        return decade_label(exponent)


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
        log_ticks(axis, low, high, tick_size(ax))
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
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.0},
    )


def is_log_time(result: Mapping[str, Any]) -> bool:
    """Whether a file's checkpoints are drawn on a log time axis.

    ``run.checkpoint_spacing`` says so when the file records it. Otherwise
    the checkpoints are log-spaced when the last gap between them is at
    least 4 times the first.
    """
    run = result["run"]
    declared = run.get("checkpoint_spacing")
    if declared is not None:
        if declared not in SPACINGS:
            raise ValueError(
                f"run/checkpoint_spacing must be one of {SPACINGS}, not {declared!r}"
            )
        return declared == "log"
    gaps = [b - a for a, b in itertools.pairwise(run["checkpoints"])]
    return bool(gaps) and gaps[-1] >= LOG_GAP_RATIO * gaps[0]


def time_is_log(arms: Sequence[Arm]) -> bool:
    """Whether the arms' time axis is log. All their files must agree."""
    found = {is_log_time(result) for arm in arms for result in arm.results}
    if len(found) > 1:
        raise ValueError("the files mix log and linear checkpoint spacing")
    return found.pop()


def x_label(against: str, *, log: bool) -> str:
    """The x axis label, saying log on a log axis."""
    return X_LABELS[against] + (", log scale" if log else "")


def seeds_note(counts: Sequence[int], what: str, unit: str) -> str:
    """Say how many seeds each curve summarizes and what the spread shows."""
    low, high = min(counts), max(counts)
    seeds = f"{low} seeds" if low == high else f"{low} to {high} seeds"
    if low >= MEDIAN_FROM:
        center = "the median"
    elif high < MEDIAN_FROM:
        center = "the mean"
    else:
        center = f"the median, or the mean below {MEDIAN_FROM} seeds,"
    sentences = [f"{what} {center} over {seeds} per {unit}."]
    if high >= MEDIAN_FROM:
        sentences.append("Bands show the interquartile range.")
    if low < MEDIAN_FROM:
        sentences.append("Thin lines show each seed.")
    return " ".join(sentences)


def new_axes(n: int, *, sharey: bool) -> list[Axes]:
    """Make a figure 7.2 inches wide or less with ``n`` panels, two per row."""
    columns = min(n, 2)
    rows = math.ceil(n / columns)
    width = MAX_WIDTH if columns == 2 else MAX_WIDTH * 2 / 3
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


def legend_columns(figure: Figure, names: Sequence[str]) -> int:
    """At most 3 legend columns, and only as many as the figure's width fits.

    Each entry is taken as wide as the longest name plus its line sample.
    """
    width = float(figure.get_figwidth()) * 72
    longest = max((len(name) for name in names), default=1)
    entry = (longest * CHAR_WIDTH + LEGEND_SAMPLE_EMS) * FONT_SIZE
    return max(1, min(len(names), 3, int(width // entry)))


def add_legend(figure: Figure, axes: Sequence[Axes]) -> None:
    """Put one legend in rows below the panels, no wider than the figure."""
    entries: dict[str, Any] = {}
    for ax in axes:
        handles, names = ax.get_legend_handles_labels()
        for handle, name in zip(handles, names, strict=True):
            entries.setdefault(name, handle)
    figure.legend(
        list(entries.values()),
        list(entries),
        loc="outside lower center",
        ncol=legend_columns(figure, list(entries)),
        frameon=False,
    )


def plot_risk(
    result: Mapping[str, Any],
    *,
    against: str,
    ax: Axes | Sequence[Axes] | None,
) -> tuple[Figure, str]:
    """Draw risk; see :func:`prolearn.plotting.plot_risk`."""
    results = expand(result)
    arms = group(results)
    chance, bayes, note = levels(results)
    styles = colors(arms)
    names = labels(arms)
    keys = (
        ["prospective_risk", "instantaneous_risk"]
        if against == "t"
        else ["prospective_risk"]
    )
    xs = {arm: values(arm, against) for arm in arms}
    log = time_is_log(arms) if against == "t" else True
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
                color, linestyle = styles[arm]
                drawn += draw_curve(
                    panel,
                    xs[arm],
                    values(arm, key),
                    color=color,
                    linestyle=linestyle,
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
            panel.set_xlabel(x_label(against, log=log))
            title = (
                "Prospective risk"
                if key == "prospective_risk"
                else ("Instantaneous risk")
            )
            if len(keys) == 1:
                panel.set_ylabel(title)
            else:
                panel.set_title(title)
                if i == 0:
                    panel.set_ylabel("Risk")
        figure = axes[0].get_figure()
        assert isinstance(figure, Figure)
        add_legend(figure, axes)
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
            if time_is_log([first, second]):
                x = with_stand_in(x, zero_stand_in(x))
            drawn += draw_curve(
                panel, x, diff, color=styles[first][0], linestyle="-", label=None
            )
            panel.axhline(0.0, **ZERO_STYLE)
            panel.set_title(f"{names[first]} minus {names[second]}")
        low, high = min(drawn), max(drawn)
        columns = min(len(axes), 2) if ax is None else len(axes)
        for i, (panel, (first, second)) in enumerate(zip(axes, chosen, strict=True)):
            log = time_is_log([first, second])
            checkpoints = np.array(first.checkpoints, dtype=float)
            zero = zero_stand_in(checkpoints) if log else None
            ends = with_stand_in(checkpoints, zero)
            bound(panel, "x", float(ends[0]), float(ends[-1]), log=log)
            if zero is not None:
                mark_zero(panel, zero)
            bound(panel, "y", low, high, log=False)
            panel.set_xlabel(x_label("t", log=log))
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
        figure.savefig(path, format="svg")
    return path

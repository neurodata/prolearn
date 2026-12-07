"""Draw the figures of the experiments that ``run_settings.py`` runs.

Writes SVGs under ``docs/experiments/figures/``. The periodic setting's risk
figure follows the layout of Fig. 2 in De Silva et al. (NeurIPS 2024). The two
tasks are on the left. On the right, a strip of the active task sits above
prospective risk, on one time axis. The linear-drift setting's risk figures
are one panel each. In each setting, the arms whose risk ends significantly
below chance get figures of their own, apart from the rest. Once runs record
their model's size, a bar chart gives each arm's parameters at its last
checkpoint. Run from the
repo root after ``run_settings.py``, naming the setting:

    uv run --extra plot python experiments/draw_settings.py periodic-poisson
    uv run --extra plot python experiments/draw_settings.py linear-drift-steep
    uv run --extra plot python experiments/draw_settings.py periodic-single

The figures draw the finished runs under ``results/<setting>/`` of the arms that
``results/<setting>/status.toml`` marks shown. ``--all`` draws every setting
with a shown arm, as the docs build does. ``--runs`` reads ``results/`` from
another clone, such as the results clone. ``--result`` and ``--out`` draw a
result file into another folder.

``--unfinished`` draws every run so far, finished or not, of each arm not
marked dropped, as a dashboard that watches the results clone does at each
new checkpoint. An arm with an unfinished seed is cut to the checkpoints all
its seeds reached, so its seeds share checkpoints. Runs that raised are left
out. A retired setting, whose every arm is dropped, has nothing to draw: the
script stops with an error and its last figures stay as they are.

Each draw writes ``<setting>-figures.json`` beside the figures: when it drew,
from how many runs, and each figure's file and caption, in page order. A
figure the last draw made and this one does not is removed, so a folder
holds only the figures of its latest draw.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from collections.abc import Collection, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import run_settings
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from result_folders import read_runs, read_status, shown
from run_settings import ARMS, PALETTES, SETTINGS, with_running
from scipy import stats

from prolearn import _draw
from prolearn.datasets import make_periodic
from prolearn.plotting import plot_risk, save_svg
from prolearn.results import read_result

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "experiments"
WIDTH = 7.2
LABEL_COLORS = {0: "#BBBBBB", 1: "#555555"}
TASK_NAMES = ("Task A", "Task B")
# Risk above chance, 0.5, is worse than a coin, so the risk axes stop a little
# above it. Single seeds above this are cut off at the top.
RISK_TOP = 0.6


def draw_task(ax: Axes, task: int) -> None:
    """Shade each input interval by the label the task gives it."""
    for low, high in ((-2.0, -1.0), (1.0, 2.0)):
        label = int(high > 0) ^ task
        ax.add_patch(
            Rectangle((low, 0), high - low, 1, color=LABEL_COLORS[label], lw=0)
        )
        ax.text((low + high) / 2, 1.05, f"y = {label}", ha="center", va="bottom")
    ax.set_xlim(-2.3, 2.3)
    ax.set_ylim(0, 1.45)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Input x")
    _draw.set_title(ax, TASK_NAMES[task], loc="left")


def draw_strip(ax: Axes, n_steps: int, period: int) -> None:
    """Draw the active task at each step, read back from the generator's labels."""
    X, y, t = make_periodic(n_steps, period, random_state=0)
    task = y ^ (X[:, 0] > 0).astype(np.int64)
    ax.step(np.r_[0, t], np.r_[task[0], task], where="pre", color=_draw.INK, lw=0.8)
    ax.set_ylim(1.4, -0.4)
    ax.set_yticks([0, 1], TASK_NAMES)
    ax.tick_params(axis="x", labelbottom=False, length=0)
    ax.tick_params(axis="y", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def risk_figure(result: dict[str, Any]) -> tuple[Figure, str]:
    """The tasks, the task strip and prospective risk, in one figure."""
    params = result["setting"]["params"]
    # The package's figure style, so the added panels match its panel.
    with _draw.style():
        figure = plt.figure(figsize=(WIDTH, 4.4), layout="constrained")
        outer = figure.add_gridspec(1, 2, width_ratios=(1, 3))
        left = outer[0].subgridspec(2, 1)
        right = outer[1].subgridspec(2, 1, height_ratios=(1, 5))
        for row, task in enumerate((0, 1)):
            draw_task(figure.add_subplot(left[row]), task)
        risk = figure.add_subplot(right[1])
        strip = figure.add_subplot(right[0], sharex=risk)
        draw_strip(strip, params["n_steps"], params["period"])
    _, caption = plot_risk(result, instantaneous=False, ax=risk)
    risk_axis(risk, result)
    return figure, caption


def risk_axis(ax: Axes, result: dict[str, Any]) -> None:
    """Stop the risk axis a little above chance, ticked at Bayes and chance.

    The top is left unlabeled, since it marks no level of its own.
    """
    ax.set_ylim(top=RISK_TOP)
    levels = [result["reference"][k].get("value") for k in ("bayes", "chance")]
    ax.set_yticks(sorted({0.0, *(v for v in levels if v is not None)}))


def counted(result: dict[str, Any]) -> dict[str, Any]:
    """The result without the runs whose training FLOPs are absent or zero.

    A pretrained forecaster trains on nothing, so it has no place on a log
    axis of training FLOPs.
    """
    runs = [
        run
        for run in result["runs"]
        if all(r["train_flops"]["status"] != "absent" for r in run["series"])
        and any(r["train_flops"]["value"] for r in run["series"])
    ]
    return {**result, "runs": runs}


# An arm beats chance when its prospective risk over the last quarter of its
# run is below chance by a one-sided t-test over seeds at this level, and its
# mean there is at least this margin below chance. Each seed gives its mean
# over the checkpoints in that quarter, so one noisy checkpoint does not
# decide. The margin keeps out arms at chance whose seeds happen to agree
# closely, such as 0.497 to 0.498.
ALPHA = 0.05
MARGIN = 0.05
LAST_SHARE = 0.25


def late_risk(run: dict[str, Any]) -> float | None:
    """A run's mean prospective risk over the last quarter of its checkpoints.

    The quarter runs from three quarters of the run's last checkpoint step
    on. Checkpoints with no reading are skipped. A run with no reading there
    has none.
    """
    last = run["series"][-1]["t"]
    values = [
        r["prospective_risk"]
        for r in run["series"]
        if r["t"] >= (1 - LAST_SHARE) * last and r["prospective_risk"] is not None
    ]
    return float(np.mean(values)) if values else None


def beats_chance(runs: list[dict[str, Any]], chance: float) -> bool:
    """Whether one arm's seeds end significantly below chance.

    Each run gives one reading, its :func:`late_risk`. An arm with fewer than
    two seeds, or with a run that has no reading, does not beat chance.
    """
    readings = [late_risk(run) for run in runs]
    late = [value for value in readings if value is not None]
    if len(late) < 2 or len(late) < len(readings):
        return False
    if np.mean(late) > chance - MARGIN:
        return False
    if np.ptp(late) == 0:
        return True
    return bool(stats.ttest_1samp(late, chance, alternative="less").pvalue < ALPHA)


def split(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The result's arms that beat chance over the last quarter, and the rest.

    :func:`beats_chance` decides each arm, from all of its seeds. The arms
    that beat chance go in the main figure, and the rest in ``-fails``.
    """
    chance = result["reference"]["chance"]["value"]
    keys = ("algorithm", "family", "mode", "time_features")
    arms: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for run in result["runs"]:
        arms.setdefault(tuple(run.get(k) for k in keys), []).append(run)
    works = {key for key, runs in arms.items() if beats_chance(runs, chance)}
    parts: dict[str, list[dict[str, Any]]] = {"": [], "-fails": []}
    for run in result["runs"]:
        key = tuple(run.get(k) for k in keys)
        parts["" if key in works else "-fails"].append(run)
    return {suffix: {**result, "runs": runs} for suffix, runs in parts.items()}


def sized(result: dict[str, Any]) -> dict[str, Any]:
    """The result without the runs whose last checkpoint has no positive
    parameter count.

    Runs recorded before the meter counted parameters have no ``parameters``
    reading, and a learner that reports no size has an absent one. A model
    with no parameters, such as boosted trees fit on one label, has no length
    on a log axis, so it is left out too.
    """
    runs = [
        run
        for run in result["runs"]
        if run["series"]
        and ((run["series"][-1].get("parameters") or {}).get("value") or 0) > 0
    ]
    return {**result, "runs": runs}


# An online arm's bar is a lighter fill with a dashed edge, as its curves are
# dashed, and a batch arm's is solid.
BAR_FILL = {"batch": 0.85, "online": 0.3}
BAR_HEIGHT = 0.6


def parameters_figure(
    result: dict[str, Any], palette: dict[str, str] | None = None
) -> tuple[Figure, str]:
    """Each arm's parameters at its last checkpoint, as bars on a log axis.

    Each bar reaches the median over the arm's seeds, with the time features'
    marker at its end. A line spans the interquartile range over seeds
    when it is not empty, as a forest's is. The arms take their colors from
    :func:`prolearn.plotting.arm_styles`, largest at the top.
    """
    arms = _draw.group(_draw.expand(result))
    styles = _draw.colors(arms, palette)
    names = _draw.labels(arms)
    # Only the last checkpoint is read, since a run resumed after the meter
    # counted parameters has earlier checkpoints without the count.
    last = {
        arm: np.array(
            [run["series"][-1]["parameters"]["value"] for run in arm.results],
            dtype=float,
        )
        for arm in arms
    }
    order = sorted(arms, key=lambda arm: float(np.median(last[arm])))
    with _draw.style():
        figure, ax = plt.subplots(
            figsize=(WIDTH, 0.8 + 0.3 * len(order)), layout="constrained"
        )
        for row, arm in enumerate(order):
            color, dash, marker = styles[arm]
            counts = last[arm]
            median = float(np.median(counts))
            ax.barh(
                row,
                median,
                height=BAR_HEIGHT,
                color=color,
                alpha=BAR_FILL[arm.mode],
                lw=0,
            )
            ax.barh(
                row,
                median,
                height=BAR_HEIGHT,
                fill=False,
                edgecolor=color,
                linestyle=dash,
                lw=_draw.SEED_WIDTH,
            )
            low_q, high_q = np.percentile(counts, [25, 75])
            if low_q < high_q:
                ax.hlines(row, low_q, high_q, color=_draw.INK, lw=0.8)
            ax.plot(
                median,
                row,
                marker=marker,
                color=color,
                markersize=_draw.MARKER_SIZE,
                mfc="none" if marker == "o" else color,
                linestyle="none",
            )
        values = np.concatenate([last[arm] for arm in order])
        low, high = float(values.min()), float(values.max())
        ax.set_xscale("log")
        # The axis starts at the decade below the smallest bar, so every bar
        # has length.
        ax.set_xlim(10.0 ** np.floor(np.log10(0.99 * low)), high * 2.0)
        _draw.log_ticks(ax.xaxis, *ax.get_xlim())
        ax.set_yticks(range(len(order)), [names[arm] for arm in order])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xlabel("Parameters at the last checkpoint")
    checkpoints = sorted({arm.checkpoints[-1] for arm in arms})
    counts = sorted({len(arm.results) for arm in arms})
    seeds = " to ".join(str(n) for n in (counts[0], counts[-1])[: len(counts)])
    caption = (
        "Parameters, the learned numbers prediction reads, at "
        + ", ".join(f"t = {c}" for c in checkpoints)
        + f". Bars reach the median over {seeds} seeds per arm, and a line "
        "spans the interquartile range over seeds."
    )
    return figure, caption


DRIFT_SETTINGS = ("linear-drift", "linear-drift-steep", "linear-drift-steep-single")
# On the drift pages several kinds of time features compete, so the arms
# with harmonic features name theirs. The result files keep the bare names,
# which the periodic settings share.
DRIFT_LABELS = {
    "Pro-MLP": "Pro-MLP (Fourier)",
    "Pro-OMLP": "Pro-OMLP (Fourier)",
    "Pro-TF": "Pro-TF (Fourier)",
    "Pro-TF (small)": "Pro-TF (Fourier, small)",
}
# Both drift settings share one palette, from the run script, under the
# drift labels.
DRIFT_COLORS = {
    DRIFT_LABELS.get(arm, arm): color
    for arm, color in PALETTES["linear-drift-steep"].items()
}


def drift_parts(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The drift result split for its figures, under the drift labels.

    The arms split as :func:`split` says.
    """
    runs = [
        {**run, "algorithm": DRIFT_LABELS.get(run["algorithm"], run["algorithm"])}
        for run in result["runs"]
    ]
    return split({**result, "runs": runs})


def drift_risk(
    result: dict[str, Any],
    against: str,
    palette: dict[str, str] | None = None,
    order: tuple[str, ...] | None = None,
) -> tuple[Figure, str]:
    """Prospective risk in one panel, each arm in its own color.

    ``palette`` maps an arm to its color, the drift palette by default.
    With ``order``, the legend lists the arms in that order, as by
    :func:`flat_legend`.
    """
    if against != "t":
        result = counted(result)
    figure, caption = _draw.plot_risk(
        result,
        against=against,
        instantaneous=False,
        ax=None,
        palette=DRIFT_COLORS if palette is None else palette,
    )
    if against == "t":
        risk_axis(figure.axes[0], result)
    if order is not None:
        flat_legend(figure, order)
    fit_legend(figure)
    return figure, caption


def flat_legend(figure: Figure, order: tuple[str, ...]) -> None:
    """Replace the legend with one that lists the arms in ``order``, down
    at most three columns, then the reference lines in a column of their
    own.

    The family columns of the house legend leave gaps when each arm has a
    color of its own, so an arm can sit rows below the others.
    """
    entries: dict[str, Any] = {}
    for ax in figure.axes:
        for handle, name in zip(*ax.get_legend_handles_labels(), strict=True):
            entries.setdefault(name, handle)
    names = [n for n in order if n in entries]
    rest = [n for n in entries if n not in names]
    rows = max(-(-len(names) // 3), len(rest))
    columns = [names[k : k + rows] for k in range(0, len(names), rows)]
    columns.append(rest)
    figure.legends[0].remove()
    # The house style, so the legend's text matches the house legend's.
    with _draw.style():
        _draw.draw_legend(figure, entries, columns)


def fit_legend(figure: Figure) -> None:
    """Widen the figure until its legend fits across it.

    The drift figures can hold a dozen arms, and their legend can run past
    the figure's edges.
    """
    figure.canvas.draw()
    width = figure.legends[0].get_window_extent().width / figure.dpi
    margin = 0.2
    if width + margin > figure.get_figwidth():
        figure.set_size_inches(width + margin, figure.get_figheight())


# The small Transformers have figures of their own, beside the MLPs and the
# default batch Transformers (#180), and stay out of the setting's figures.
# RoPE-TF (small, context 64) runs only on the periodic task with one sample
# per step.
SMALL_TF = (
    "TF (small)",
    "Pro-TF (small)",
    "RoPE-TF (small)",
    "RoPE-TF (small, context 64)",
    "Pro-TF (small, monomial)",
)
SMALL_TF_PEERS = (
    "MLP",
    "Pro-MLP",
    "TF",
    "Pro-TF",
    "RoPE-TF",
    "Pro-TF (monomial)",
    *SMALL_TF,
)
# The legend sets each small Transformer beside its default one.
SMALL_TF_ORDER = (
    "MLP",
    "Pro-MLP",
    "TF",
    "TF (small)",
    "Pro-TF",
    "Pro-TF (small)",
    "RoPE-TF",
    "RoPE-TF (small)",
    "RoPE-TF (small, context 64)",
    "Pro-TF (monomial)",
    "Pro-TF (small, monomial)",
)
# Each arm of the small Transformers' figures has a color of its own, since
# six of them are Transformers. The MLPs keep the drift pages' blue and
# yellow. Each default Transformer and its small one take a dark and a light
# hue of one kind: green and olive, red and orange, wine and pink. RoPE-TF
# (small, context 64) takes indigo. The colors are from Paul Tol's schemes
# and the Okabe-Ito palette.
SMALL_TF_COLORS = {
    "MLP": "#56B4E9",
    "Pro-MLP": "#F0E442",
    "TF": "#117733",
    "TF (small)": "#999933",
    "Pro-TF": "#CC3311",
    "Pro-TF (small)": "#EE7733",
    "RoPE-TF": "#882255",
    "RoPE-TF (small)": "#CC79A7",
    "RoPE-TF (small, context 64)": "#332288",
    "Pro-TF (monomial)": "#44AA99",
    "Pro-TF (small, monomial)": "#88CCEE",
}
SMALL_TF_COLORS |= {
    DRIFT_LABELS[arm]: color
    for arm, color in SMALL_TF_COLORS.items()
    if arm in DRIFT_LABELS
}


def keep(
    result: dict[str, Any], names: tuple[str, ...], *, drop: bool
) -> dict[str, Any]:
    """The result with only the named arms, or without them when ``drop``."""
    runs = [r for r in result["runs"] if (r["algorithm"] in names) != drop]
    return {**result, "runs": runs}


def small_tf(name: str, result: dict[str, Any]) -> Iterator[tuple[str, Figure, str]]:
    """Risk against the step and against training FLOPs, in one panel each,
    for the small Transformers beside the MLPs and the default Transformers.

    Nothing is drawn when the result has no small Transformer run.
    """
    if not any(r["algorithm"] in SMALL_TF for r in result["runs"]):
        return
    yield from pair(
        f"{name}-small-tf",
        labelled(name, keep(result, SMALL_TF_PEERS, drop=False)),
        SMALL_TF_COLORS,
        ordered(name, SMALL_TF_ORDER),
    )


# The context learners, the Transformers and the GRUs, have a page of their
# own (#199), and so do the forecasters, which read past values but are not
# prospective learners. Both stay out of each setting's figures.
CONTEXT_FAMILIES = (
    "batch Transformer",
    "online Transformer",
    "batch GRU",
    "online GRU",
)
FORECASTERS = ("DeepAR", "DeepAR (small)", "Chronos-2")
# Each mode's context learners and the MLPs beside them. Arms a setting did
# not run are left out.
CONTEXT_ARMS = {
    "batch": (
        "MLP",
        "Pro-MLP",
        "Pro-MLP (monomial)",
        "TF",
        "Pro-TF",
        "Pro-TF (monomial)",
        "RoPE-TF",
        "GRU",
    ),
    "online": (
        "OMLP",
        "Pro-OMLP",
        "Pro-OMLP (monomial)",
        "OTF",
        "Pro-OTF",
        "Pro-OTF (monomial)",
        "RoPE-OTF",
        "OGRU",
    ),
}
# Each context figure gives every arm a color of its own, the online arm the
# color of its batch arm. The MLPs keep the drift palette's blue, yellow and
# light gray. The Transformers take the small Transformers' green, red and
# wine, Pro-TF (monomial) teal, and the GRUs their family's orange.
CONTEXT_COLORS = {
    **{arm: run_settings.DRIFT_COLORS[arm] for arm in run_settings.DRIFT_COLORS},
    "TF": "#117733",
    "OTF": "#117733",
    "Pro-TF": "#CC3311",
    "Pro-OTF": "#CC3311",
    "Pro-TF (monomial)": "#44AA99",
    "Pro-OTF (monomial)": "#44AA99",
    "RoPE-TF": "#882255",
    "RoPE-OTF": "#882255",
    "GRU": "#E69F00",
    "OGRU": "#E69F00",
}
CONTEXT_COLORS |= {
    DRIFT_LABELS[arm]: color
    for arm, color in CONTEXT_COLORS.items()
    if arm in DRIFT_LABELS
}
# The forecasters beside the MLPs. Chronos-2 leaves its family's yellow to
# Pro-MLP and takes orange. On drift they also sit beside the online MLP and
# the MLPs with monomial features, in the drift palette's colors.
FORECASTER_ARMS = ("MLP", "Pro-MLP", "DeepAR", "DeepAR (small)", "Chronos-2")
DRIFT_FORECASTER_ARMS = (
    "MLP",
    "OMLP",
    "Pro-MLP",
    "Pro-MLP (monomial)",
    "Pro-OMLP (monomial)",
    "DeepAR",
    "Chronos-2",
)
FORECASTER_COLORS = {
    "MLP": "#56B4E9",
    "OMLP": "#56B4E9",
    "Pro-MLP": "#F0E442",
    "Pro-MLP (monomial)": "#DDDDDD",
    "Pro-OMLP (monomial)": "#DDDDDD",
    "DeepAR": "#6A3D9A",
    "DeepAR (small)": "#6A3D9A",
    "Chronos-2": "#EE7733",
}
FORECASTER_COLORS |= {
    DRIFT_LABELS[arm]: color
    for arm, color in FORECASTER_COLORS.items()
    if arm in DRIFT_LABELS
}


def forecaster_arms(name: str) -> tuple[str, ...]:
    """The arms of a setting's forecaster figure: the forecasters and the
    MLPs beside them."""
    return DRIFT_FORECASTER_ARMS if name in DRIFT_SETTINGS else FORECASTER_ARMS


def in_setting_figures(run: dict[str, Any]) -> bool:
    """Whether a run belongs in its setting's own figures: not a context
    learner, a small Transformer or a forecaster."""
    return (
        run["family"] not in CONTEXT_FAMILIES
        and run["algorithm"] not in FORECASTERS
        and run["algorithm"] not in SMALL_TF
    )


def labelled(name: str, result: dict[str, Any]) -> dict[str, Any]:
    """The result under the drift labels, on a drift setting."""
    if name not in DRIFT_SETTINGS:
        return result
    runs = [
        {**r, "algorithm": DRIFT_LABELS.get(r["algorithm"], r["algorithm"])}
        for r in result["runs"]
    ]
    return {**result, "runs": runs}


def pair(
    stem: str, part: dict[str, Any], palette: dict[str, str], order: tuple[str, ...]
) -> Iterator[tuple[str, Figure, str]]:
    """Risk against the step, then against training FLOPs, in one panel
    each, the legend in ``order``. The FLOPs figure is left out while no run
    has trained."""
    if not part["runs"]:
        return
    yield f"{stem}-risk", *drift_risk(part, "t", palette, order)
    if counted(part)["runs"]:
        yield f"{stem}-flops", *drift_risk(part, "train_flops", palette, order)


def ordered(name: str, arms: tuple[str, ...]) -> tuple[str, ...]:
    """The arms' legend order, under the drift labels on a drift setting."""
    if name not in DRIFT_SETTINGS:
        return arms
    return tuple(DRIFT_LABELS.get(a, a) for a in arms)


# The settings the context learners' page reports. With one sample per step
# the default context learners do as with Poisson samples, so that setting
# draws only the small Transformers.
CONTEXT_SETTINGS = ("periodic-poisson", "linear-drift-steep")


def context(name: str, result: dict[str, Any]) -> Iterator[tuple[str, Figure, str]]:
    """Each mode's context learners beside its MLPs, against the step and
    against training FLOPs, on the settings of :data:`CONTEXT_SETTINGS`. A
    mode with no context learner is not drawn."""
    if name not in CONTEXT_SETTINGS:
        return
    for mode, arms in CONTEXT_ARMS.items():
        part = keep(result, arms, drop=False)
        if any(r["family"] in CONTEXT_FAMILIES for r in part["runs"]):
            yield from pair(
                f"{name}-context-{mode}",
                labelled(name, part),
                CONTEXT_COLORS,
                ordered(name, arms),
            )


def forecasters(name: str, result: dict[str, Any]) -> Iterator[tuple[str, Figure, str]]:
    """The forecasters beside the MLPs, when the setting ran any, under the
    drift labels on a drift setting."""
    if any(r["algorithm"] in FORECASTERS for r in result["runs"]):
        arms = forecaster_arms(name)
        yield from pair(
            f"{name}-forecasters",
            labelled(name, keep(result, arms, drop=False)),
            FORECASTER_COLORS,
            ordered(name, arms),
        )


def figures(name: str, result: dict[str, Any]) -> Iterator[tuple[str, Figure, str]]:
    """Each figure and its caption, with its file stem, in page order.

    In each setting, the arms that beat chance come first, then the rest, as
    :func:`split` says. The context learners, the small Transformers and the
    forecasters are left out of those. Then come the context learners'
    figures, the small Transformers' and the forecasters', each with the
    MLPs beside them.
    The linear-drift settings have no task strip, so their risk figures are one
    panel each. Each figure is drawn only when
    reached, so the docs gallery draws only the first. A FLOPs figure is left
    out while no run of its part has trained, as at a live sweep's first
    checkpoint, t = 0, since :func:`counted` keeps no run to draw. The
    parameters figure, of all the arms, comes last, and is left out while no
    run has a parameter count, since :func:`sized` keeps none.
    """
    full = result
    result = {**result, "runs": [r for r in result["runs"] if in_setting_figures(r)]}
    if name in DRIFT_SETTINGS:
        for suffix, part in drift_parts(result).items():
            if part["runs"]:
                yield f"{name}-risk{suffix}", *drift_risk(part, "t")
            if counted(part)["runs"]:
                yield f"{name}-flops{suffix}", *drift_risk(part, "train_flops")
    else:
        for suffix, part in split(result).items():
            if part["runs"]:
                yield f"{name}-risk{suffix}", *risk_figure(part)
            if counted(part)["runs"]:
                yield (
                    f"{name}-flops{suffix}",
                    *plot_risk(counted(part), against="train_flops"),
                )
    yield from context(name, full)
    yield from small_tf(name, full)
    yield from forecasters(name, full)
    # The parameters figure holds every arm, the context learners and
    # forecasters too.
    every = sized(labelled(name, full))
    if every["runs"]:
        palette = DRIFT_COLORS if name in DRIFT_SETTINGS else None
        yield f"{name}-parameters", *parameters_figure(every, palette)


def shown_runs(root: Path, name: str) -> dict[str, Any]:
    """The finished runs of a setting's shown arms, as a result file holds them.

    Raises
    ------
    ValueError
        If the setting has no finished run of a shown arm.
    """
    result = read_runs(root, name, arms=shown(root, name))
    if not result["runs"]:
        raise ValueError(f"{root / 'runs' / name} has no finished run to show")
    return in_order(name, result)


def so_far(
    root: Path, name: str, only: Collection[str] | None = None
) -> dict[str, Any]:
    """Every run so far of a setting's arms not marked dropped, as one figure
    shows them. ``only`` keeps just the named arms.

    Runs that raised are left out. An unfinished run keeps the checkpoints it
    reached. It then joins its arm by `run_settings.with_running`, longest
    first, so an arm with an unfinished seed is cut to the checkpoints all its
    seeds reached.

    Raises
    ------
    ValueError
        If the setting has no run with a checkpoint.
    """
    base = Path(root) / "results" / name
    status = read_status(root, name)
    dropped = {
        arm for arm, v in status.items() if v.partition(":")[0].strip() == "dropped"
    }
    arms = {p.name for p in base.iterdir() if p.is_dir()} - dropped
    if only is not None:
        arms &= set(only)
    result = read_runs(root, name, only_finished=False, with_failed=False, arms=arms)
    done: list[dict[str, Any]] = []
    going: list[dict[str, Any]] = []
    for run_ in result["runs"]:
        reached = len(run_["series"])
        if reached == len(run_["checkpoints"]):
            done.append(run_)
        elif reached:
            going.append({**run_, "checkpoints": run_["checkpoints"][:reached]})
    runs = done
    for run_ in sorted(going, key=lambda r: -len(r["checkpoints"])):
        runs = with_running(runs, run_)
    if not runs:
        raise ValueError(f"{base} has no run with a checkpoint")
    return in_order(name, {**result, "runs": runs})


def in_order(name: str, result: dict[str, Any]) -> dict[str, Any]:
    """The result with its runs in the order of the setting's arms, then seed.

    Each arm's style follows from where its runs first appear, so this order
    keeps a figure the same however its runs arrived. Arms the setting no
    longer lists come last, by name.
    """
    arms = list(SETTINGS[name]["arms"]) if name in SETTINGS else []
    where = {tuple(ARMS[arm][i] for i in (0, 2, 3)): arms.index(arm) for arm in arms}

    def key(run: dict[str, Any]) -> tuple[Any, ...]:
        fields = (run["algorithm"], run["mode"], run["time_features"])
        return where.get(fields, len(arms)), str(fields), run["seed"]

    return {**result, "runs": sorted(result["runs"], key=key)}


def draw(name: str, result: dict[str, Any], out: Path) -> None:
    """Draw a setting's figures into ``out``, each written whole, then moved.

    Then write ``<name>-figures.json`` beside them, and remove each figure the
    last draw listed there that this draw did not make.
    """
    out.mkdir(parents=True, exist_ok=True)
    listed = out / f"{name}-figures.json"
    try:
        before = {f["name"] for f in json.loads(listed.read_text())["figures"]}
    except (OSError, ValueError, KeyError, TypeError):
        before = set()
    made: list[dict[str, str]] = []
    for stem, figure, caption in figures(name, result):
        path = out / f"{stem}.svg"
        # Each draw has a temporary file of its own, since the live jobs of
        # one setting, on one host or several, may draw into one folder at once.
        partial = save_svg(
            figure, path.with_name(f".{stem}.svg.{uuid.uuid4().hex}.tmp")
        )
        plt.close(figure)
        os.replace(partial, path)
        made.append({"name": path.name, "caption": caption})
        print(path, caption)
    for old in before - {f["name"] for f in made}:
        # Only a bare file name, so a bad list cannot reach outside ``out``.
        if Path(old).name == old and old.endswith(".svg"):
            (out / old).unlink(missing_ok=True)
    drawn = {
        "setting": name,
        "drawn": datetime.now(UTC).isoformat(timespec="seconds"),
        "runs": len(result["runs"]),
        "figures": made,
    }
    partial = listed.with_name(f".{listed.name}.{uuid.uuid4().hex}.tmp")
    partial.write_text(json.dumps(drawn, indent=1) + "\n")
    os.replace(partial, listed)


def main() -> None:
    """Draw the named setting's risk and FLOPs figures.

    With ``--all``, a setting that raises is reported and skipped, the rest
    are drawn, and the script then exits with an error naming it.

    The arms that beat chance and the rest get figures of their own, as
    ``{name}-risk.svg`` and ``{name}-risk-fails.svg``, and the same for
    FLOPs. Each file is written whole and then moved into place, so a reader
    never sees half a figure.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("setting", nargs="?", default="periodic-poisson")
    parser.add_argument(
        "--all", action="store_true", help="draw every setting with a shown arm"
    )
    parser.add_argument(
        "--runs", type=Path, default=ROOT, help="the clone whose results/ to draw"
    )
    parser.add_argument("--result", type=Path, help="the result file to draw")
    parser.add_argument("--out", type=Path, default=DOCS / "figures")
    parser.add_argument(
        "--unfinished",
        action="store_true",
        help="draw every run so far of each arm not marked dropped",
    )
    args = parser.parse_args()
    if args.unfinished and (args.all or args.result):
        parser.error("--unfinished draws one setting from --runs")
    if args.all:
        # Each setting is drawn on its own, so the runs of one cannot stop
        # the others' figures, or the docs that show them.
        failed = []
        for status in sorted((args.runs / "results").glob("*/status.toml")):
            name = status.parent.name
            if not shown(args.runs, name):
                continue
            try:
                draw(name, shown_runs(args.runs, name), args.out)
            except Exception as error:
                print(f"{name}: not drawn: {error!r}", file=sys.stderr)
                failed.append(name)
        if failed:
            raise SystemExit(f"not drawn: {', '.join(failed)}")
        return
    name = args.setting
    if args.result:
        result = read_result(args.result)
    elif args.unfinished:
        result = so_far(args.runs, name)
    else:
        result = shown_runs(args.runs, name)
    draw(name, result, args.out)


if __name__ == "__main__":
    main()

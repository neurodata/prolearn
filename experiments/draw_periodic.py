"""Draw the figures of the experiments that ``run_periodic.py`` runs.

Writes SVGs under ``docs/experiments/figures/``. The periodic setting's risk
figure follows the layout of Fig. 2 in De Silva et al. (NeurIPS 2024). The two
tasks are on the left. On the right, a strip of the active task sits above
prospective risk, on one time axis. The linear-drift setting's risk figures
are one panel each. In each setting, the arms whose risk ends significantly
below chance get figures of their own, apart from the rest. Once runs record
their model's size, a bar chart gives each arm's parameters at its last
checkpoint. Run from the
repo root after ``run_periodic.py``, naming the setting:

    uv run --extra plot python experiments/draw_periodic.py periodic-poisson
    uv run --extra plot python experiments/draw_periodic.py linear-drift
    uv run --extra plot python experiments/draw_periodic.py periodic-single

``--result`` and ``--out`` draw another file into another folder, as
``run_periodic.py --live`` does after each run.
"""

from __future__ import annotations

import argparse
import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from run_periodic import PALETTES
from scipy import stats

from prolearn import _draw
from prolearn.datasets import make_periodic
from prolearn.plotting import plot_risk, save_svg
from prolearn.results import read_result

DOCS = Path(__file__).resolve().parents[1] / "docs" / "experiments"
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
    """The result without the runs whose last checkpoint has no parameter count.

    Runs recorded before the meter counted parameters have no ``parameters``
    reading, and a learner that reports no size has an absent one.
    """
    runs = [
        run
        for run in result["runs"]
        if run["series"]
        and (run["series"][-1].get("parameters") or {}).get("value") is not None
    ]
    return {**result, "runs": runs}


# A batch arm's bar is a lighter fill with a dashed edge, as its curves are
# dashed, and an online arm's is solid.
BAR_FILL = {"batch": 0.3, "online": 0.85}
BAR_HEIGHT = 0.6


def parameters_figure(
    result: dict[str, Any], palette: dict[str, str] | None = None
) -> tuple[Figure, str]:
    """Each arm's parameters at its last checkpoint, as bars on a log axis.

    Each bar reaches the median over the arm's seeds, with the time features'
    marker at its end. A line spans the seeds when they differ, as a
    forest's do. The arms take their colors from
    :func:`prolearn.plotting.arm_styles`, largest at the top.
    """
    arms = _draw.group(_draw.expand(result))
    styles = _draw.colors(arms, palette)
    names = _draw.labels(arms)
    last = {arm: _draw.values(arm, "parameters")[:, -1] for arm in arms}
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
            if counts.min() < counts.max():
                ax.hlines(row, counts.min(), counts.max(), color=_draw.INK, lw=0.8)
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
        "spans the seeds when they differ."
    )
    return figure, caption


DRIFT_SETTINGS = ("linear-drift", "linear-drift-steep")
# On the drift pages several kinds of time features compete, so the arms
# with harmonic features name theirs. The result files keep the bare names,
# which the periodic settings share.
# The polynomial arms drawn all read a window that reaches H steps past the
# latest step, so their labels name the basis alone.
DRIFT_LABELS = {
    "Pro-MLP": "Pro-MLP (Fourier)",
    "Pro-OMLP": "Pro-OMLP (Fourier)",
    "Pro-MLP (mono, fit + H)": "Pro-MLP (monomial)",
    "Pro-OMLP (mono, fit + H)": "Pro-OMLP (monomial)",
    "Pro-MLP (Legendre, fit + H)": "Pro-MLP (Legendre)",
    "Pro-TF": "Pro-TF (Fourier)",
    "Pro-TF (mono, fit + H)": "Pro-TF (monomial)",
}
# Drift arms left out of every figure. Their runs stay in the result files.
# Pro-MLP (Legendre) reads a fixed window, and its label goes to the arm on
# the window that reaches H steps ahead.
DRIFT_DROPPED = ("Pro-MLP (Legendre)",)
# Both drift settings share one palette, from the run script, under the
# drift labels.
DRIFT_COLORS = {
    DRIFT_LABELS.get(arm, arm): color
    for arm, color in PALETTES["linear-drift"].items()
    if arm not in DRIFT_DROPPED
}


def drift_parts(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The drift result split for its figures, under the drift labels.

    The arms split as :func:`split` says, after the dropped arms are left out.
    """
    runs = [
        {**run, "algorithm": DRIFT_LABELS.get(run["algorithm"], run["algorithm"])}
        for run in result["runs"]
        if run["algorithm"] not in DRIFT_DROPPED
    ]
    return split({**result, "runs": runs})


def drift_risk(result: dict[str, Any], against: str) -> tuple[Figure, str]:
    """Prospective risk in one panel, each arm in its own color."""
    if against != "t":
        result = counted(result)
    figure, caption = _draw.plot_risk(
        result,
        against=against,
        instantaneous=False,
        ax=None,
        palette=DRIFT_COLORS,
    )
    if against == "t":
        risk_axis(figure.axes[0], result)
    fit_legend(figure)
    return figure, caption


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


def figures(name: str, result: dict[str, Any]) -> Iterator[tuple[str, Figure, str]]:
    """Each figure and its caption, with its file stem, in page order.

    In each setting, the arms that beat chance come first, then the rest, as
    :func:`split` says.
    The linear-drift settings have no task strip, so their risk figures are one
    panel each. Each figure is drawn only when
    reached, so the docs gallery draws only the first. A FLOPs figure is left
    out while no run of its part has trained, as at a live sweep's first
    checkpoint, t = 0, since :func:`counted` keeps no run to draw. The
    parameters figure, of all the arms, comes last, and is left out while no
    run has a parameter count, since :func:`sized` keeps none.
    """
    if name in DRIFT_SETTINGS:
        for suffix, part in drift_parts(result).items():
            if part["runs"]:
                yield f"{name}-risk{suffix}", *drift_risk(part, "t")
            if counted(part)["runs"]:
                yield f"{name}-flops{suffix}", *drift_risk(part, "train_flops")
        runs = [run for part in drift_parts(result).values() for run in part["runs"]]
        if sized({**result, "runs": runs})["runs"]:
            yield (
                f"{name}-parameters",
                *parameters_figure(sized({**result, "runs": runs}), DRIFT_COLORS),
            )
        return
    for suffix, part in split(result).items():
        if part["runs"]:
            yield f"{name}-risk{suffix}", *risk_figure(part)
        if counted(part)["runs"]:
            yield (
                f"{name}-flops{suffix}",
                *plot_risk(counted(part), against="train_flops"),
            )
    if sized(result)["runs"]:
        yield f"{name}-parameters", *parameters_figure(sized(result))


def main() -> None:
    """Draw the named setting's risk and FLOPs figures.

    The arms that beat chance and the rest get figures of their own, as
    ``{name}-risk.svg`` and ``{name}-risk-fails.svg``, and the same for
    FLOPs. Each file is written whole and then moved into place, so a reader
    never sees half a figure.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("setting", nargs="?", default="periodic-poisson")
    parser.add_argument("--result", type=Path, help="the result file to draw")
    parser.add_argument("--out", type=Path, default=DOCS / "figures")
    args = parser.parse_args()
    name = args.setting
    result = read_result(args.result or DOCS / "results" / f"{name}.json")
    for stem, figure, caption in figures(name, result):
        path = args.out / f"{stem}.svg"
        # Each draw has a temporary file of its own, since the live jobs of
        # one setting, on one host or several, may draw into one folder at once.
        partial = save_svg(
            figure, path.with_name(f".{stem}.svg.{uuid.uuid4().hex}.tmp")
        )
        plt.close(figure)
        os.replace(partial, path)
        print(path, caption)


if __name__ == "__main__":
    main()

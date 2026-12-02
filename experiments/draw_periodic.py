"""Draw the figures of the experiments that ``run_periodic.py`` runs.

Writes SVGs under ``docs/experiments/figures/``. The periodic setting's risk
figure follows the layout of Fig. 2 in De Silva et al. (NeurIPS 2024). The two
tasks are on the left. On the right, a strip of the active task sits above
prospective risk, on one time axis. The linear-drift setting's risk figures
are one panel each. In each setting, the arms with time features or rotary
steps get figures of their own, apart from the arms without. Run from the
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
from run_periodic import PALETTES, figure_part

from prolearn import _draw
from prolearn.datasets import make_periodic
from prolearn.plotting import plot_risk, save_svg
from prolearn.results import read_result

DOCS = Path(__file__).resolve().parents[1] / "docs" / "experiments"
WIDTH = 7.2
LABEL_COLORS = {0: "#BBBBBB", 1: "#555555"}
TASK_NAMES = ("Task A", "Task B")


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
    # Risk is at most 1, so a spike above chance shows against the full range.
    risk.set_ylim(top=1)
    return figure, caption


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


def split(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The result's arms with time, by features or rotary steps, and without.

    Each run goes to the figure :func:`run_periodic.figure_part` names. The
    pretrained forecasters stay at chance, so they are drawn with the arms
    without time, and only when there are such arms. DeepAR, a trained
    forecaster, learns the task, so it is drawn with the arms with time.
    """
    parts: dict[str, list[dict[str, Any]]] = {"": [], "-no-time": []}
    for run in result["runs"]:
        parts[figure_part(run)].append(run)
    learners = [r for r in parts["-no-time"] if "worker" not in r]
    shared = [r for r in parts["-no-time"] if "worker" in r]
    return {
        "": {**result, "runs": parts[""]},
        "-no-time": {**result, "runs": learners + shared if learners else []},
    }


DRIFT_SETTINGS = ("linear-drift", "linear-drift-steep")
# On the drift pages several kinds of time features compete, so the arms
# with harmonic features name theirs. The result files keep the bare names,
# which the periodic settings share.
DRIFT_LABELS = {"Pro-MLP": "Pro-MLP (Fourier)", "Pro-OMLP": "Pro-OMLP (Fourier)"}
# Both drift settings share one palette, from the run script, under the
# drift labels.
DRIFT_COLORS = {
    DRIFT_LABELS.get(arm, arm): color for arm, color in PALETTES["linear-drift"].items()
}
# The drift arms with time that fail to forecast the drift, drawn apart from
# the rest. Their figures also draw OMLP, which reads no time, as the level
# to beat.
DRIFT_FAILS = ("Pro-MLP (Fourier)", "Pro-OMLP (Fourier)", "Pro-MLP (Legendre, fit + H)")
# Arms that fail on one drift setting alone. RoPE-TF recovers at slope 0.1 but
# swings to chance at 0.4. The trees and online Transformers with time run at
# 0.4 alone, where none forecasts the drift.
DRIFT_FAILS_ON = {
    "linear-drift-steep": (
        "RoPE-TF",
        "Pro-Forest",
        "Pro-OForest",
        "Pro-OTF",
        "RoPE-OTF",
    )
}
DRIFT_BASELINE = "OMLP"
# Drift arms left out of every figure. Their runs stay in the result files.
DRIFT_DROPPED = ("Pro-MLP (Legendre)",)


def drift_parts(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The drift result split for its figures, under the drift labels.

    The arms with time that work go in the main figure, those that fail in
    ``-fails``, and the arms without time in ``-no-time``. OMLP joins the
    first two as their baseline.
    """
    runs = [
        {**run, "algorithm": DRIFT_LABELS.get(run["algorithm"], run["algorithm"])}
        for run in result["runs"]
        if run["algorithm"] not in DRIFT_DROPPED
    ]
    parts = split({**result, "runs": runs})
    timed, untimed = parts[""]["runs"], parts["-no-time"]["runs"]
    baseline = [r for r in untimed if r["algorithm"] == DRIFT_BASELINE]
    failing = DRIFT_FAILS + DRIFT_FAILS_ON.get(result["setting"]["name"], ())
    works = [r for r in timed if r["algorithm"] not in failing]
    fails = [r for r in timed if r["algorithm"] in failing]
    return {
        "": {**result, "runs": works + baseline if works else []},
        "-fails": {**result, "runs": fails + baseline if fails else []},
        "-no-time": parts["-no-time"],
    }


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
        figure.axes[0].set_ylim(top=1)
    fit_legend(figure)
    return figure, caption


def fit_legend(figure: Figure) -> None:
    """Widen the figure until its legend fits across it.

    The failing drift arms have long names, such as Pro-MLP (Legendre,
    fit + H), and their legend can run past the figure's edges.
    """
    figure.canvas.draw()
    width = figure.legends[0].get_window_extent().width / figure.dpi
    margin = 0.2
    if width + margin > figure.get_figwidth():
        figure.set_size_inches(width + margin, figure.get_figheight())


def figures(name: str, result: dict[str, Any]) -> Iterator[tuple[str, Figure, str]]:
    """Each figure and its caption, with its file stem, in page order.

    In each setting, the arms with time come first, then the arms without.
    The linear-drift settings have no task strip, so their risk figures are one
    panel each, and their arms with time split into those that work and those
    that fail, as :func:`drift_parts` says. Each figure is drawn only when
    reached, so the docs gallery draws only the first. A FLOPs figure is left
    out while no run of its part has trained, as at a live sweep's first
    checkpoint, t = 0, since :func:`counted` keeps no run to draw.
    """
    if name in DRIFT_SETTINGS:
        for suffix, part in drift_parts(result).items():
            if part["runs"]:
                yield f"{name}-risk{suffix}", *drift_risk(part, "t")
            if counted(part)["runs"]:
                yield f"{name}-flops{suffix}", *drift_risk(part, "train_flops")
        return
    for suffix, part in split(result).items():
        if part["runs"]:
            yield f"{name}-risk{suffix}", *risk_figure(part)
        if counted(part)["runs"]:
            yield (
                f"{name}-flops{suffix}",
                *plot_risk(counted(part), against="train_flops"),
            )


def main() -> None:
    """Draw the named setting's risk and FLOPs figures.

    The arms with time and the arms without get figures of their own, as
    ``{name}-risk.svg`` and ``{name}-risk-no-time.svg``, and the same for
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

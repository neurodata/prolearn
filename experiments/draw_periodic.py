"""Draw the figures of the periodic-task experiments from their result files.

Writes SVGs under ``docs/experiments/figures/``. Each setting's risk figure
follows the layout of Fig. 2 in De Silva et al. (NeurIPS 2024). The two tasks
are on the left. On the right, a strip of the active task sits above
prospective risk, on one time axis. Run from the repo root after ``run_periodic.py``,
naming the setting:

    uv run --extra plot python experiments/draw_periodic.py periodic-poisson
    uv run --extra plot python experiments/draw_periodic.py periodic-single
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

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

    The pretrained forecasters are baselines for both, so both include them.
    """
    runs = result["runs"]
    shared = [r for r in runs if "worker" in r]
    learners = [r for r in runs if "worker" not in r]
    timed = [r for r in learners if r["time_features"] is not None]
    untimed = [r for r in learners if r["time_features"] is None]
    return {
        "": {**result, "runs": timed + shared if timed else []},
        "-no-time": {**result, "runs": untimed + shared if untimed else []},
    }


def figures(name: str, result: dict[str, Any]) -> Iterator[tuple[str, Figure, str]]:
    """Each figure and its caption, with its file stem, in page order.

    The arms with time come first, then the arms without. Each figure is drawn
    only when reached, so the docs gallery draws only the first.
    """
    for suffix, part in split(result).items():
        if not part["runs"]:
            continue
        yield f"{name}-risk{suffix}", *risk_figure(part)
        yield f"{name}-flops{suffix}", *plot_risk(counted(part), against="train_flops")


def main() -> None:
    """Draw the named setting's risk and FLOPs figures.

    The arms with time and the arms without get figures of their own, as
    ``{name}-risk.svg`` and ``{name}-risk-no-time.svg``, and the same for
    FLOPs.
    """
    name = sys.argv[1] if len(sys.argv) > 1 else "periodic-poisson"
    result = read_result(DOCS / "results" / f"{name}.json")
    for stem, figure, caption in figures(name, result):
        print(save_svg(figure, DOCS / "figures" / f"{stem}.svg"), caption)


if __name__ == "__main__":
    main()

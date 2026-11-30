"""Draw the figures of the periodic-task experiment from its result file.

Writes SVGs under ``docs/experiments/figures/``. The risk figure follows the
layout of Fig. 2 in De Silva et al. (NeurIPS 2024): the two tasks on the left,
and on the right a strip of the active task above prospective risk, on one
time axis. Run from the repo root after ``run_periodic.py``:

    uv run --extra plot python experiments/draw_periodic.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from prolearn.datasets import make_periodic
from prolearn.plotting import plot_risk, save_svg
from prolearn.results import read_result

DOCS = Path(__file__).resolve().parents[1] / "docs" / "experiments"
SETTING = "periodic"
WIDTH = 7.2
# The package's figure text settings, so the added panels match its panel.
RC = {
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "svg.fonttype": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
}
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
    ax.set_title(TASK_NAMES[task], loc="left")


def draw_strip(ax: Axes, n_steps: int, period: int) -> None:
    """Draw the active task at each step, read back from the generator's labels."""
    X, y, t = make_periodic(n_steps, period, random_state=0)
    task = y ^ (X[:, 0] > 0).astype(np.int64)
    ax.step(np.r_[0, t], np.r_[task[0], task], where="pre", color="black", lw=0.8)
    ax.set_ylim(1.4, -0.4)
    ax.set_yticks([0, 1], TASK_NAMES)
    ax.tick_params(axis="x", labelbottom=False, length=0)
    ax.tick_params(axis="y", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def risk_figure(result: dict[str, Any]) -> tuple[Figure, str]:
    """The tasks, the task strip and prospective risk, in one figure."""
    params = result["setting"]["params"]
    with mpl.rc_context(RC):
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


def main() -> None:
    """Draw the setting's figures."""
    result = read_result(DOCS / "results" / f"{SETTING}.json")
    drawn = {
        "risk": risk_figure(result),
        "flops": plot_risk(result, against="train_flops"),
    }
    for name, (figure, caption) in drawn.items():
        print(save_svg(figure, DOCS / "figures" / f"{SETTING}-{name}.svg"), caption)


if __name__ == "__main__":
    main()

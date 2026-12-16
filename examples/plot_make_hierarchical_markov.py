"""
Tasks that switch by a hierarchical Markov process
==================================================

Draw one stream from :func:`prolearn.datasets.make_hierarchical_markov`. Each
task gives two neighboring quadrants the labels 0 and 1. The top row plots the
samples of each task. The bottom row plots each sample's quadrant against its
time step, with the steps of task 1 shaded. Task 1 holds the second half of
each block of 20 steps. The first half starts on task 0 and may jump to task 2.
"""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from numpy.typing import NDArray

from prolearn import _draw
from prolearn.datasets import make_hierarchical_markov

n_steps, period = 100, 20
X, y, t = make_hierarchical_markov(n_steps, period, samples_per_step=3, random_state=0)

# The quadrants go around the square, in the generator's order. Task k labels
# quadrant k as 0 and the next one as 1, so a sample's quadrant and label give
# its task.
QUADRANTS = (
    "\N{MINUS SIGN} +",
    "\N{MINUS SIGN} \N{MINUS SIGN}",
    "+ \N{MINUS SIGN}",
    "+ +",
)
angle = (np.arctan2(X[:, 1], X[:, 0]) / (np.pi / 2) - 1) % 4
task = (angle.astype(int) - y) % 4

LABEL_STYLES = ((0, "#8a8f99", "none"), (1, _draw.INK, _draw.INK))


def scatter(
    ax: Axes, across: NDArray[Any], up: NDArray[Any], labels: NDArray[Any]
) -> None:
    """Plot one circle per sample: hollow for y = 0, filled for y = 1."""
    for label, color, face in LABEL_STYLES:
        keep = labels == label
        ax.scatter(
            across[keep],
            up[keep],
            s=14,
            edgecolors=color,
            facecolors=face,
            marker="o",
            linewidths=1.0,
            label=f"y = {label}",
        )


with _draw.style():
    figure = plt.figure(figsize=(7.2, 4.9), layout="constrained")
    rows = figure.add_gridspec(2, 3, height_ratios=(5, 4))
    for column, k in enumerate((0, 2, 1)):
        ax = figure.add_subplot(rows[0, column])
        keep = task == k
        scatter(ax, X[keep, 0], X[keep, 1], y[keep])
        ax.axhline(0, color=_draw.MUTED, lw=0.6)
        ax.axvline(0, color=_draw.MUTED, lw=0.6)
        ax.set_aspect("equal")
        ax.set_xlim(-2.3, 2.3)
        ax.set_ylim(-2.3, 2.3)
        ax.set_xticks([-2, 0, 2])
        ax.set_yticks([-2, 0, 2])
        ax.set_xlabel("First coordinate")
        if column == 0:
            ax.set_ylabel("Second coordinate")
        _draw.set_title(ax, f"Task {k}", loc="left")
    ax = figure.add_subplot(rows[1, :])
    for start in range(period // 2, n_steps, period):
        ax.axvspan(
            start + 0.5, start + period // 2 + 0.5, color=_draw.INK, alpha=0.15, lw=0
        )
    for start in range(0, n_steps, period // 2):
        here = task[(t > start) & (t <= start + period // 2)]
        names = " to ".join(str(k) for k in (0, 2, 1) if k in here)
        ax.text(start + period / 4 + 0.5, 4.15, names, ha="center")
    scatter(ax, t, angle, y)
    ax.set_xlim(0.5, n_steps + 0.5)
    ax.set_ylim(0, 4.8)
    ax.set_xticks([1, n_steps])
    ax.set_yticks([0.5, 1.5, 2.5, 3.5], QUADRANTS)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Quadrant")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=2, frameon=False)
    _draw.set_title(ax, "The task at each step", loc="left")
print(f"{len(y)} samples, {np.mean(y):.2f} of them labeled 1")
plt.show()

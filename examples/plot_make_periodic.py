"""
A stream whose label rule flips
===============================

Draw one stream from :func:`prolearn.datasets.make_periodic` and plot each
sample's input against its time step. The label is the sign of x in task A
and its opposite in task B, and the task switches every 10 steps. The shaded
blocks are task B. In each block, the class above zero and the class below
it trade places.
"""

import matplotlib.pyplot as plt
import numpy as np

from prolearn import _draw
from prolearn.datasets import make_periodic

n_steps, period = 60, 10
X, y, t = make_periodic(n_steps, period, samples_per_step=3, random_state=0)

# The dark background comes from the package style, so the classes are drawn
# in its ink and a mid gray rather than black and gray.
# Both classes are circles of one size: y = 0 hollow in mid gray, y = 1
# filled in the ink.
LABEL_STYLES = ((0, "#8a8f99", "none"), (1, _draw.INK, _draw.INK))

with _draw.style():
    figure, ax = plt.subplots(figsize=(7.2, 3.0), layout="constrained")
    for start in range(period, n_steps, 2 * period):
        ax.axvspan(start + 0.5, start + period + 0.5, color=_draw.INK, alpha=0.08)
    for block, start in enumerate(range(0, n_steps, period)):
        ax.text(start + period / 2 + 0.5, 2.25, "AB"[block % 2], ha="center")
    for label, color, face in LABEL_STYLES:
        keep = y == label
        ax.scatter(
            t[keep],
            X[keep, 0],
            s=14,
            edgecolors=color,
            facecolors=face,
            marker="o",
            linewidths=1.0,
            label=f"y = {label}",
        )
    ax.set_xlim(0.5, n_steps + 0.5)
    ax.set_ylim(-2.2, 2.5)
    ax.set_xticks([1, n_steps])
    ax.set_yticks([-2, 0, 2])
    ax.set_xlabel("Time step")
    ax.set_ylabel("Input x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=2, frameon=False)
    _draw.set_title(ax, "Task A and task B alternate every 10 steps", loc="left")
print(f"{len(y)} samples, {np.mean(y):.2f} of them labeled 1")
plt.show()

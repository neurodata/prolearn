"""
A stream whose classes drift and whose labels flip
==================================================

Draw one stream from :func:`prolearn.datasets.make_periodic_drift` and plot
each sample's input against its time step. Each side is a unit-variance
Gaussian 2 above or below the boundary ``slope * t``, drawn as a line. The
task switches every 10 steps, and the shaded blocks are task B, where the
labels of the two sides trade places.
"""

import matplotlib.pyplot as plt
import numpy as np

from prolearn import _draw
from prolearn.datasets import make_periodic_drift

n_steps, slope, period = 60, 0.1, 10
X, y, t = make_periodic_drift(
    n_steps, slope, period, samples_per_step=3, random_state=0
)

# Both classes are circles of one size: y = 0 hollow in mid gray, y = 1
# filled in the ink.
LABEL_STYLES = ((0, "#8a8f99", "none"), (1, _draw.INK, _draw.INK))

with _draw.style():
    figure, ax = plt.subplots(figsize=(7.2, 3.0), layout="constrained")
    for start in range(period, n_steps, 2 * period):
        ax.axvspan(start + 0.5, start + period + 0.5, color=_draw.INK, alpha=0.08)
    steps = np.array([0.5, n_steps + 0.5])
    ax.plot(steps, slope * steps, color=_draw.MUTED, linestyle="--", lw=1.0)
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
    ax.set_xticks([1, n_steps])
    ax.set_xlabel("Time step")
    ax.set_ylabel("Input x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=2, frameon=False)
    _draw.set_title(ax, "The boundary rises, and the labels flip", loc="left")
print(f"{len(y)} samples, {np.mean(y):.2f} of them labeled 1")
plt.show()

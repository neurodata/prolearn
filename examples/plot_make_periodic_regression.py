"""
A regression stream whose slope flips
=====================================

Draw one stream from :func:`prolearn.datasets.make_periodic_regression` and
plot each sample's target against its time step. The target is a multiple of
the input x plus noise, and the multiple changes sign every 10 steps. The
shaded blocks are task B. In each block, the targets of positive inputs and
those of negative inputs trade places. Each line is the true mean target
of one sign of x: the slope times the mean input, 1.5 or -1.5.
"""

import matplotlib.pyplot as plt
import numpy as np

from prolearn import _draw
from prolearn.datasets import make_periodic_regression

n_steps, period, slope = 60, 10, 0.6514
X, y, t = make_periodic_regression(
    n_steps, period, slope, samples_per_step=3, random_state=0
)
edges = np.arange(0, n_steps + 1, period) + 0.5
slopes = [slope if block % 2 == 0 else -slope for block in range(n_steps // period)]

# Circles of one size: negative inputs hollow in mid gray, positive ones
# filled in the ink.
SIGN_STYLES = (
    (False, "x < 0", "#8a8f99", "none"),
    (True, "x > 0", _draw.INK, _draw.INK),
)

with _draw.style():
    figure, ax = plt.subplots(figsize=(7.2, 3.0), layout="constrained")
    for start in range(period, n_steps, 2 * period):
        ax.axvspan(start + 0.5, start + period + 0.5, color=_draw.INK, alpha=0.22)
    for block, start in enumerate(range(0, n_steps, period)):
        ax.text(start + period / 2 + 0.5, 2.55, "AB"[block % 2], ha="center")
    for positive, label, color, face in SIGN_STYLES:
        keep = (X[:, 0] > 0) == positive
        ax.scatter(
            t[keep],
            y[keep],
            s=14,
            edgecolors=color,
            facecolors=face,
            marker="o",
            linewidths=1.0,
            label=label,
        )
        # |x| is uniform on [1, 2], so its mean is 1.5.
        means = np.array(slopes) * (1.5 if positive else -1.5)
        ax.stairs(
            means,
            edges,
            baseline=None,
            color=color,
            lw=1.5,
            label=f"true mean, {label}",
        )
    ax.set_xlim(0.5, n_steps + 0.5)
    ax.set_ylim(-2.5, 2.9)
    ax.set_xticks([1, n_steps])
    ax.set_yticks([-2, 0, 2])
    ax.set_xlabel("Time step")
    ax.set_ylabel("Target y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=4, frameon=False)
    _draw.set_title(ax, "The slope changes sign every 10 steps", loc="left")
print(f"{len(y)} samples, with targets of variance {np.var(y):.2f}")
plt.show()

"""
A stream whose classes drift
============================

Draw one stream from :func:`prolearn.datasets.make_linear_drift` and plot each
sample's input against its time step. The two classes sit on unit intervals
10 above and 10 below the boundary ``slope * t``, drawn as a line. Both
intervals and the boundary rise at the same rate and never come back, so a
rule fit to early steps misclassifies later ones.
"""

import matplotlib.pyplot as plt
import numpy as np

from prolearn import _draw
from prolearn.datasets import make_linear_drift

n_steps, slope = 60, 0.1
X, y, t = make_linear_drift(n_steps, slope, samples_per_step=3, random_state=0)

# The dark background comes from the package style, so the classes are drawn
# in its ink and a mid gray rather than black and gray.
# Both classes are circles of one size: y = 0 hollow in mid gray, y = 1
# filled in the ink.
LABEL_STYLES = ((0, "#8a8f99", "none"), (1, _draw.INK, _draw.INK))

with _draw.style():
    figure, ax = plt.subplots(figsize=(7.2, 3.0), layout="constrained")
    steps = np.array([0.5, n_steps + 0.5])
    ax.plot(steps, slope * steps, color=_draw.MUTED, linestyle="--", lw=1.0)
    ax.text(n_steps + 1, slope * n_steps, "boundary", va="center")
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
    low, high = np.floor(X.min()), np.ceil(X.max())
    ax.set_xlim(0.5, n_steps + 0.5)
    ax.set_ylim(low, high)
    ax.set_xticks([1, n_steps])
    ax.set_yticks([low, 0, high])
    ax.set_xlabel("Time step")
    ax.set_ylabel("Input x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=2, frameon=False)
    _draw.set_title(ax, f"Both classes rise by {slope} per step", loc="left")
print(f"{len(y)} samples, {np.mean(y):.2f} of them labeled 1")
plt.show()

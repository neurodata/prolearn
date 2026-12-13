"""
XOR Trunk samples
=================

Draw samples from :func:`prolearn.datasets.make_xor_trunk` and plot the first
two coordinates of each, before the rotation that mixes all 51. Class 0 sits
near plus or minus the Trunk mean, and class 1 near plus or minus the mean
with its odd coordinates flipped, so the classes fill opposite quadrants, as
in XOR. These two coordinates carry the most signal. The rest add a little
each.
"""

import matplotlib.pyplot as plt
import numpy as np

from prolearn import _draw
from prolearn.datasets import make_xor_trunk
from prolearn.datasets._synthetic import _haar_rotation

n_features = 51
X, y, t = make_xor_trunk(400, n_features, random_state=0)
# Undo the rotation, whose seed make_xor_trunk fixes at 999 by default.
Z = X @ _haar_rotation(n_features, 999)

LABEL_STYLES = ((0, "#8a8f99", "none"), (1, _draw.INK, _draw.INK))

with _draw.style():
    figure, ax = plt.subplots(figsize=(4.0, 4.0), layout="constrained")
    for label, color, face in LABEL_STYLES:
        keep = y == label
        ax.scatter(
            Z[keep, 0],
            Z[keep, 1],
            s=12,
            edgecolors=color,
            facecolors=face,
            marker="o",
            linewidths=0.8,
            label=f"y = {label}",
        )
    ax.axhline(0, color=_draw.MUTED, lw=0.6)
    ax.axvline(0, color=_draw.MUTED, lw=0.6)
    ax.set_aspect("equal")
    ax.set_xlabel("First coordinate")
    ax.set_ylabel("Second coordinate")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2, frameon=False)
    _draw.set_title(ax, "The classes fill opposite quadrants", loc="left")
print(f"{len(y)} samples, {np.mean(y):.2f} of them labeled 1")
plt.show()

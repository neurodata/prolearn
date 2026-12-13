"""
Block parity samples
====================

Draw samples from :func:`prolearn.datasets.make_block_parity` and plot the
two coordinates of its smallest block. Each coordinate is a random sign times
2 plus standard normal noise, and the two signs multiply to the label, written
as plus or minus 1. So the classes fill opposite quadrants, and neither
coordinate alone says anything of the label.
"""

import matplotlib.pyplot as plt
import numpy as np

from prolearn import _draw
from prolearn.datasets import make_block_parity

X, y, t = make_block_parity(400, random_state=0)

LABEL_STYLES = ((0, "#8a8f99", "none"), (1, _draw.INK, _draw.INK))

with _draw.style():
    figure, ax = plt.subplots(figsize=(4.0, 4.0), layout="constrained")
    for label, color, face in LABEL_STYLES:
        keep = y == label
        ax.scatter(
            X[keep, 0],
            X[keep, 1],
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
    ax.set_xlabel("First coordinate of the size-2 block")
    ax.set_ylabel("Second coordinate")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2, frameon=False)
    _draw.set_title(ax, "The signs multiply to the label", loc="left")
print(f"{len(y)} samples, {np.mean(y):.2f} of them labeled 1")
plt.show()

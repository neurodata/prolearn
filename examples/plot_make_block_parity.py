"""
Block parity samples
====================

Draw samples from :func:`prolearn.datasets.make_block_parity` and plot the
coordinates of its two smallest blocks against each other. Each coordinate is a
random sign times 2 plus standard normal noise, and the signs of a block
multiply to the label, written as plus or minus 1. So the size-2 block, its
first two coordinates, puts the classes in opposite quadrants. No other pair
tells them apart: the size-3 block shows the label only when its three
coordinates are read together.
"""

import matplotlib.pyplot as plt
import numpy as np

from prolearn import _draw
from prolearn.datasets import make_block_parity

X, y, t = make_block_parity(200, random_state=0)

LABEL_STYLES = ((0, "#8a8f99", "none"), (1, _draw.INK, _draw.INK))
# The first two coordinates are the size-2 block, and the next three the
# size-3 block.
COORDINATES = 5
BLOCK_OF = (2, 2, 3, 3, 3)

with _draw.style():
    figure, axes = plt.subplots(
        COORDINATES,
        COORDINATES,
        figsize=(7.2, 7.2),
        sharex=True,
        layout="constrained",
    )
    for (row, column), ax in np.ndenumerate(axes):
        if column > row:
            ax.axis("off")
            continue
        for label, color, face in LABEL_STYLES:
            keep = y == label
            if row == column:
                ax.hist(
                    X[keep, row],
                    bins=np.linspace(-5, 5, 21),
                    histtype="step",
                    color=color,
                    linewidth=1.0,
                )
            else:
                ax.scatter(
                    X[keep, column],
                    X[keep, row],
                    s=10,
                    edgecolors=color,
                    facecolors=face,
                    marker="o",
                    linewidths=0.8,
                    label=f"y = {label}",
                )
        ax.set_xlim(-5, 5)
        ax.set_xticks([-4, 0, 4])
        if row == column:
            ax.set_yticks([])
        else:
            ax.axhline(0, color=_draw.MUTED, lw=0.6)
            ax.axvline(0, color=_draw.MUTED, lw=0.6)
            ax.set_ylim(-5, 5)
            ax.set_yticks([-4, 0, 4])
            ax.tick_params(axis="y", labelleft=column == 0)
        if column == 0:
            ax.set_ylabel(f"$\\mathregular{{x_{row + 1}}}$, size-{BLOCK_OF[row]} block")
        if row == COORDINATES - 1:
            ax.set_xlabel(
                f"$\\mathregular{{x_{column + 1}}}$, size-{BLOCK_OF[column]} block"
            )
    handles, labels = axes[1, 0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="upper right", bbox_to_anchor=(0.98, 0.97), frameon=False
    )
    _draw.set_title(axes[1, 0], "This pair shows the label", loc="left")
print(f"{len(y)} samples, {np.mean(y):.2f} of them labeled 1")
plt.show()

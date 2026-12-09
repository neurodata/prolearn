"""
A stream of noisy binary labels
===============================

Draw two streams from :func:`prolearn.datasets.make_bernoulli` and plot each
sample's label against its time step, jittered so the samples at a step do not
overlap. The input is 1 at every step, so only the time step informs the
label. The dashed line is the probability of label 1. In the IID stream it
stays at p = 0.2. In the alternating stream it switches between p and 1 - p
from step to step. Either way, the Bayes risk is 0.2, the floor no learner
can beat.
"""

import matplotlib.pyplot as plt
import numpy as np

from prolearn import _draw
from prolearn.datasets import make_bernoulli

n_steps, p, per_step = 30, 0.2, 5

# The dark background comes from the package style, so the classes are drawn
# in its ink and a mid gray rather than black and gray.
# Both classes are circles of one size: y = 0 hollow in mid gray, y = 1
# filled in the ink.
LABEL_STYLES = ((0, "#8a8f99", "none"), (1, _draw.INK, _draw.INK))

with _draw.style():
    figure, axes = plt.subplots(
        2, 1, figsize=(7.2, 4.2), sharex=True, layout="constrained"
    )
    jitter = np.random.default_rng(1)
    for ax, alternating in zip(axes, (False, True), strict=True):
        _, y, t = make_bernoulli(
            n_steps,
            p,
            alternating=alternating,
            samples_per_step=per_step,
            random_state=0,
        )
        steps = np.arange(1, n_steps + 1)
        chance = np.where(alternating & (steps % 2 == 0), 1 - p, p)
        ax.step(
            steps,
            chance,
            where="mid",
            color=_draw.MUTED,
            linestyle="--",
            lw=1.0,
            label="P(y = 1)",
        )
        height = y + jitter.uniform(-0.12, 0.12, y.size)
        for label, color, face in LABEL_STYLES:
            keep = y == label
            ax.scatter(
                t[keep],
                height[keep],
                s=14,
                edgecolors=color,
                facecolors=face,
                marker="o",
                linewidths=1.0,
                label=f"y = {label}",
            )
        ax.set_xlim(0.5, n_steps + 0.5)
        ax.set_ylim(-0.2, 1.2)
        ax.set_yticks([0, 1])
        ax.set_ylabel("Label y")
        title = "Alternating: p and 1 - p by turns" if alternating else "IID: p = 0.2"
        _draw.set_title(ax, title, loc="left")
    axes[1].set_xticks([1, n_steps])
    axes[1].set_xlabel("Time step")
    axes[0].tick_params(axis="x", length=0)
    handles, names = axes[1].get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncols=3, frameon=False)
plt.show()

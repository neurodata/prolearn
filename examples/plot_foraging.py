"""
Foraging: food that moves between two patches
=============================================

Draw the task of :class:`prolearn.environments.Foraging`, then follow two
policies in it.
"""

import matplotlib.pyplot as plt
import numpy as np

from prolearn import _draw
from prolearn.environments import Foraging

# %%
# An agent moves along a row of cells. Patches A and B take turns paying a
# reward, which shrinks at each step of the turn.

env = Foraging()
n_steps = 40
steps = np.arange(1, n_steps + 1)
# Patch A is filled in the ink, and patch B hollow in a mid gray.
PATCH_STYLES = ((_draw.INK, _draw.INK), ("#8a8f99", _draw.BACKGROUND))

with _draw.style():
    figure, (row, ax) = plt.subplots(
        2, 1, figsize=(7.2, 4.0), layout="constrained", height_ratios=(1, 2.2)
    )
    for cell in range(env.n_cells):
        row.add_patch(plt.Rectangle((cell - 0.5, 0), 1, 1, fill=False, ec=_draw.MUTED))
        row.text(cell, -0.12, str(cell), ha="center", va="top", color=_draw.MUTED)
    for cell, name, (edge, _) in zip(env.patches, "AB", PATCH_STYLES, strict=True):
        row.add_patch(plt.Rectangle((cell - 0.5, 0), 1, 1, fc=edge, alpha=0.25))
        row.text(cell + 0.42, 0.06, name, ha="right", va="bottom")
    row.plot(env.start, 0.5, "o", ms=13, color=_draw.INK)
    for side in (-1, 1):
        row.annotate(
            "",
            (env.start + side * 0.95, 0.5),
            (env.start + side * 0.2, 0.5),
            arrowprops={"arrowstyle": "->", "color": _draw.INK},
        )
    row.set_xlim(-0.55, env.n_cells - 0.45)
    row.set_ylim(-0.4, 1.05)
    row.set_aspect("equal")
    row.axis("off")
    _draw.set_title(row, "The agent steps left or right, or stays", loc="left")

    for turn, start in enumerate(range(0, n_steps, env.window)):
        cell, (edge, face) = env.patches[turn % 2], PATCH_STYLES[turn % 2]
        on = steps[start : start + env.window]
        pays = [-env.cost(cell, int(t)) for t in on]
        ax.axvspan(start + 0.5, start + env.window + 0.5, 0.9, color=edge, alpha=0.25)
        ax.text(start + env.window / 2 + 0.5, 11.4, "AB"[turn % 2], ha="center",
                va="center")  # fmt: skip
        ax.vlines(on, 0, pays, color=edge, lw=1)
        ax.plot(on, pays, "o", ms=5, mec=edge, mfc=face)
    ax.set_xlim(0.5, n_steps + 0.5)
    ax.set_ylim(0, 12)
    ax.set_xticks([1, 11, 21, 31, n_steps])
    ax.set_yticks([0, 5, 10])
    ax.set_xlabel("Time step")
    ax.set_ylabel("Reward")
    _draw.set_title(ax, "The patches pay in turn, less at each step", loc="left")

# %%
# The best policy leaves a patch before its turn ends, so that it reaches the
# other one as that starts to pay. The best policy that ignores time stays on
# one patch.

n_steps, horizon = 60, 100
steps = np.arange(1, n_steps + 1)

x = [env.start]
for t in steps[:-1]:
    x.append(env.move(x[-1], env.best_action(x[-1], int(t), horizon)))
rewards = np.array([[-env.cost(c, int(t)) for t in steps] for c in range(env.n_cells)])

with _draw.style():
    figure, ax = plt.subplots(figsize=(7.2, 2.8), layout="constrained")
    for cell in env.patches:
        ax.bar(
            steps,
            0.9 * rewards[cell] / env.reward,
            bottom=cell - 0.45,
            width=1.0,
            color=_draw.INK,
            alpha=0.3,
            label="Reward, by height" if cell == env.patches[0] else None,
        )
    ax.plot(steps, x, color=_draw.INK, lw=1.5, label="Best policy")
    ax.plot(
        steps, [env.start] * n_steps, color=_draw.INK, lw=1.2, ls="--",
        label="Best policy without time",
    )  # fmt: skip
    ax.set_xlim(0.5, n_steps + 0.5)
    ax.set_ylim(-0.5, env.n_cells - 0.5)
    ax.set_xticks([1, n_steps])
    ax.set_yticks(env.patches, ["A", "B"])
    ax.set_xlabel("Time step")
    ax.set_ylabel("Patch")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=3, frameon=False)
    _draw.set_title(ax, "The best policy moves before the food does", loc="left")
print(f"Reward per step: {-np.mean([env.cost(c, t) for t, c in enumerate(x, 1)]):.2f}")
plt.show()

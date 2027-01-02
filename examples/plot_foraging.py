"""
Foraging: food that moves between two patches
=============================================

Draw the task of :class:`prolearn.environments.Foraging`, and follow two
policies in it. An agent moves along a row of cells. Patches A and B take turns
paying a reward, which shrinks at each step of the turn. The best policy leaves
a patch before its turn ends, so that it reaches the other one as that starts
to pay. The best policy that sees only its position stays on one patch.
"""

import matplotlib.pyplot as plt
import numpy as np

from prolearn import _draw
from prolearn.environments import Foraging

env = Foraging()
n_steps, horizon = 60, 100
steps = np.arange(1, n_steps + 1)
# Patch A is filled in the ink, and patch B hollow in a mid gray.
PATCH_STYLES = ((_draw.INK, _draw.INK), ("#8a8f99", _draw.BACKGROUND))

x = [env.start]
for t in steps[:-1]:
    x.append(env.move(x[-1], env.best_action(x[-1], int(t), horizon)))

with _draw.style():
    figure = plt.figure(figsize=(7.2, 6.0), layout="constrained")
    grid = figure.add_gridspec(3, 1, height_ratios=(1, 2, 2))
    row = figure.add_subplot(grid[0])
    pay = figure.add_subplot(grid[1])
    path = figure.add_subplot(grid[2], sharex=pay)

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
        rewards = [-env.cost(cell, int(t)) for t in on]
        span = (start + 0.5, start + env.window + 0.5)
        pay.axvspan(*span, 0.9, color=edge, alpha=0.25, lw=0)
        pay.text(np.mean(span), 11.4, "AB"[turn % 2], ha="center", va="center")
        pay.vlines(on, 0, rewards, color=edge, lw=1)
        pay.plot(on, rewards, "o", ms=4, mec=edge, mfc=face)
    pay.set_ylim(0, 12)
    pay.set_yticks([0, 5, 10])
    pay.set_ylabel("Reward")
    pay.tick_params(labelbottom=False)
    _draw.set_title(pay, "The patches pay in turn, less at each step", loc="left")

    path.axhline(
        env.start, color=_draw.INK, lw=1.2, ls="--", label="Best policy without time"
    )
    # A flat line for each stay on a patch, and a gap while the agent crosses.
    for k, stay in enumerate(np.split(steps, np.flatnonzero(np.diff(x)) + 1)):
        cell = x[stay[0] - 1]
        if cell in env.patches:
            path.hlines(
                cell,
                stay[0] - 0.5,
                stay[-1] + 0.5,
                color=_draw.INK,
                lw=4,
                label="_nolegend_" if k else "Best policy",
            )
    path.set_xlim(0.5, n_steps + 0.5)
    path.set_ylim(-0.5, env.n_cells - 0.5)
    path.set_xticks([*range(1, n_steps, env.window), n_steps])
    path.set_yticks(
        env.patches, [f"{c} ({n})" for c, n in zip(env.patches, "AB", strict=True)]
    )
    path.set_xlabel("Time step")
    path.set_ylabel("Cell")
    path.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncols=2, frameon=False)
    _draw.set_title(path, "The best policy moves before the food does", loc="left")
print(f"Reward per step: {-np.mean([env.cost(c, t) for t, c in enumerate(x, 1)]):.2f}")
plt.show()

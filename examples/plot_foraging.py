"""
Foraging: food that moves between two patches
=============================================

Draw the task of :class:`prolearn.environments.Foraging`, and compare its best
policy with staying on patch A. An agent moves along a row of cells. Patches A
and B take turns paying a reward, which shrinks at each step of the turn. The
best policy leaves a patch before its turn ends, so that it reaches the other
one as that starts to pay. The best policy that sees only its position stays on
one patch.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple

from prolearn import _draw
from prolearn.environments import Foraging

env = Foraging()
n_steps, horizon = 60, 100
steps = np.arange(1, n_steps + 1)
# One color per patch, the same in every row: the ink for A, a mid gray for B.
COLORS = dict(zip(env.patches, (_draw.INK, "#8a8f99"), strict=True))
DARK = _draw.BACKGROUND
NAMES = dict(zip(env.patches, "AB", strict=True))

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
    for cell, color in COLORS.items():
        row.add_patch(plt.Rectangle((cell - 0.5, 0), 1, 1, color=color))
        row.text(cell + 0.42, 0.06, NAMES[cell], ha="right", va="bottom", color=DARK)
    row.plot(env.start, 0.5, "o", ms=13, color=DARK)
    for side in (-1, 1):
        row.annotate(
            "",
            (env.start + side * 1.1, 0.5),
            (env.start + side * 0.5, 0.5),
            arrowprops={"arrowstyle": "->", "color": _draw.INK},
        )
    row.set_xlim(-0.55, env.n_cells - 0.45)
    row.set_ylim(-0.4, 1.05)
    row.set_aspect("equal")
    row.axis("off")
    _draw.set_title(row, "The agent steps left or right, or stays", loc="left")

    for turn, start in enumerate(range(0, n_steps, env.window)):
        cell = env.patches[turn % 2]
        color = COLORS[cell]
        on = steps[start : start + env.window]
        rewards = [-env.cost(cell, int(t)) for t in on]
        span = (start + 0.5, start + env.window + 0.5)
        pay.axvspan(*span, 0.9, color=color, lw=0)
        pay.text(np.mean(span), 11.4, NAMES[cell], ha="center", va="center", color=DARK)
        pay.vlines(on, 0, rewards, color=color, lw=1)
        pay.plot(on, rewards, "o", ms=4, color=color)
    pay.set_ylim(0, 12)
    pay.set_yticks([0, 5, 10])
    pay.set_ylabel("Reward")
    pay.tick_params(labelbottom=False)
    _draw.set_title(pay, "The patches pay in turn, less at each step", loc="left")

    alone = path.axhline(env.start, color=COLORS[env.start], lw=1.2, ls="--")
    # A flat line for each stay on a patch, and a gap while the agent crosses.
    stays = {}
    for stay in np.split(steps, np.flatnonzero(np.diff(x)) + 1):
        cell = x[stay[0] - 1]
        if cell in COLORS:
            ends = (stay[0] - 0.5, stay[-1] + 0.5)
            stays[cell] = path.hlines(cell, *ends, color=COLORS[cell], lw=4)
    path.set_xlim(0.5, n_steps + 0.5)
    path.set_ylim(-0.5, env.n_cells - 0.5)
    path.set_xticks([*range(1, n_steps, env.window), n_steps])
    path.set_yticks(env.patches, [f"{cell} ({NAMES[cell]})" for cell in env.patches])
    path.set_xlabel("Time step")
    path.set_ylabel("Cell")
    path.legend(
        [tuple(stays.values()), alone],
        ["Best policy", "Best policy without time"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
        loc="upper center",
        bbox_to_anchor=(0.5, -0.3),
        ncols=2,
        frameon=False,
    )
    _draw.set_title(path, "The best policy moves before the food does", loc="left")
print(f"Reward per step: {-np.mean([env.cost(c, t) for t, c in enumerate(x, 1)]):.2f}")
plt.show()

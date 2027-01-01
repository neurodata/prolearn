"""
Foraging: food that moves between two patches
=============================================

Follow two policies in :class:`prolearn.environments.Foraging`. Two patches
take turns paying a reward that shrinks at each step of the turn. The best
policy leaves a patch before its turn ends, so that it reaches the other one
as that starts to pay. The best policy that ignores time stays on one patch.
"""

import matplotlib.pyplot as plt
import numpy as np

from prolearn import _draw
from prolearn.environments import Foraging

env = Foraging()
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
    ax.set_yticks([0, *env.patches, env.n_cells - 1])
    ax.set_xlabel("Time step")
    ax.set_ylabel("Cell")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=3, frameon=False)
    _draw.set_title(ax, "The best policy moves before the food does", loc="left")
print(f"Reward per step: {-np.mean([env.cost(c, t) for t, c in enumerate(x, 1)]):.2f}")
plt.show()

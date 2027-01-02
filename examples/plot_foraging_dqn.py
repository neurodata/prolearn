"""
DQN without time on the foraging task
=====================================

Follow the best policy and one seed of DQN through
:class:`prolearn.environments.Foraging`, and draw DQN's prospective loss over
all five seeds. DQN sees its cell but not the time. The runs are those
published in ``results/foraging/dqn/``.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import prolearn
from prolearn import _draw
from prolearn.environments import Foraging

env = Foraging()
n_steps, horizon = 1000, 100
steps = np.arange(1, n_steps + 1)
RUNS = Path(prolearn.__file__).parents[2] / "results" / "foraging" / "dqn"
DQN = _draw.FAMILY_COLORS["online MLP"]


def at_random(x: int, t: int) -> np.ndarray:
    """Each action with the same probability."""
    return np.full(env.n_actions, 1 / env.n_actions)


def stay(x: int, t: int) -> np.ndarray:
    """Stay in place, the best a policy can do without time once on a patch."""
    return np.array([0.0, 1.0, 0.0])


runs = [
    json.loads((folder / "config.json").read_text())["run"]
    | {"series": [json.loads(s) for s in (folder / "metrics.jsonl").open()]}
    for folder in sorted(RUNS.glob("seed*"))
]
at = np.array(runs[0]["checkpoints"])
# The runs hold prospective regret, the loss above the best policy's.
loss = np.array(
    [
        [
            record["prospective_risk"]
            + env.best_cost(run["positions"][record["t"] - 1], record["t"], horizon)
            / horizon
            for record in run["series"]
        ]
        for run in runs
    ]
)
# The seed in the middle by mean loss after the random steps.
learning = at > runs[0]["n_warm_up"]
example = int(np.argsort(loss[:, learning].mean(axis=1))[len(loss) // 2])

x = [env.start]
for t in steps[:-1]:
    x.append(env.move(x[-1], env.best_action(x[-1], int(t), horizon)))

# Each level is the mean over every cell and phase, except that the policy
# without time starts on its patch.
starts = [(c, t) for c in range(env.n_cells) for t in range(1, env.period + 1)]
levels = {
    "Random": np.mean([env.policy_cost(at_random, *s, horizon) for s in starts]),
    "Optimal without time": env.policy_cost(stay, env.start, env.period, horizon),
    "Optimal": np.mean([env.best_cost(*s, horizon) for s in starts]),
}

with _draw.style():
    figure, (top, middle, bottom) = plt.subplots(
        3, 1, figsize=(7.2, 6.2), sharex=True, layout="constrained",
        height_ratios=(1, 1, 1.9),
    )  # fmt: skip
    for ax, cells, color, title in (
        (top, x, _draw.INK, "Optimal"),
        (middle, runs[example]["positions"], DQN, "DQN without time, one seed"),
    ):
        ax.plot(steps, cells, color=color, lw=1)
        ax.set_ylim(-0.5, env.n_cells - 0.5)
        ax.set_yticks(
            env.patches, [f"{c} ({n})" for c, n in zip(env.patches, "AB", strict=True)]
        )
        ax.set_ylabel("Cell")
        _draw.set_title(ax, title, loc="left")
    for (name, level), line in zip(levels.items(), (":", "--", "-"), strict=True):
        below = name == "Optimal without time"
        bottom.axhline(level / horizon, color=_draw.INK, lw=1.1, ls=line)
        bottom.text(
            n_steps - 10, level / horizon + (-0.06 if below else 0.05), name,
            ha="right", va="top" if below else "bottom", color=_draw.INK,
        )  # fmt: skip
    median, low, high = _draw.summarize(loss)
    bottom.fill_between(at, low, high, color=DQN, alpha=_draw.BAND_ALPHA, lw=0)
    bottom.plot(at, median, color=DQN, lw=2)
    bottom.text(300, -0.95, "DQN without time", color=DQN, va="bottom")
    bottom.set_xlim(1, n_steps)
    bottom.set_xticks([1, *range(200, n_steps + 1, 200)])
    bottom.set_ylim(-2.6, 0.1)
    bottom.set_yticks([0, -1, -2])
    bottom.set_xlabel("Time step")
    bottom.set_ylabel("Loss per step")
    _draw.set_title(
        bottom, f"Prospective loss, median of {len(loss)} seeds", loc="left"
    )
    figure.align_ylabels()
plt.show()

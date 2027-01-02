"""Can an agent plan from its next action alone, with random moves after it?

Prints the regret of acting on those values, first exact, then learned by an
MLP from random steps. One seed.

    uv run python drafts/pluc/one_action_test.py
"""

import numpy as np
import torch

from prolearn.control import control_over_time, prospective_regret
from prolearn.environments import Foraging
from prolearn.nn import TorchMLPRegressor
from prolearn.preprocessing import SinusoidalTimeFeatures

torch.set_num_threads(2)
env = Foraging()
starts = [(cell, 1000 + j) for cell in (1, 3, 5) for j in (0, 7, 13)]


def at_random(x, t):
    """Every action is as likely."""
    return np.full(3, 1 / 3)


def regret_of(values):
    """The mean regret of taking the action with the least value."""
    memo = {}

    def policy(x, t):
        if (x, t) not in memo:
            best = int(np.argmin(np.round(values(x, t), 9)))
            memo[x, t] = np.eye(3)[best]
        return memo[x, t]

    return np.mean([prospective_regret(env, policy, x, t) for x, t in starts])


def exact(horizon):
    """The true cost of each action over the horizon, moving at random after it."""

    def values(x, t):
        cells = [env.move(x, action) for action in range(3)]
        return [
            env.cost(c, t + 1) + env.policy_cost(at_random, c, t + 1, horizon - 1)
            for c in cells
        ]

    return values


def learned(n, horizon):
    """The same costs, as an MLP predicts them after n random steps."""
    run = control_over_time(None, env, n_steps=n, random_state=0)
    x, a = run["positions"], run["actions"]
    total = np.r_[0, np.cumsum(run["costs"])]
    s = np.arange(1, n - horizon + 1)
    target = total[s + horizon] - total[s]

    def inputs(x, a, t):
        phase = SinusoidalTimeFeatures().fit_transform(np.asarray(t, float))
        return np.c_[np.eye(7)[x], np.eye(3)[a], np.asarray(phase)]

    network = TorchMLPRegressor(
        solver="adamw",
        learning_rate_init=3e-3,
        hidden_layer_sizes=(64, 64),
        batch_size=64,
        max_iter=150,
        n_iter_no_change=150,
        random_state=0,
    )
    scaled = (target - target.mean()) / target.std()
    network.fit(inputs(x[s - 1], a[s - 1], s), scaled)
    return lambda x, t: network.predict(inputs([x] * 3, [0, 1, 2], [t] * 3))


for horizon in (3, 5, 10, 20, 40):
    print(f"exact H={horizon} regret={regret_of(exact(horizon)):.2f}", flush=True)
for n in (1000, 3000):
    for horizon in (5, 10):
        regret = regret_of(learned(n, horizon))
        print(f"learned steps={n} H={horizon} regret={regret:.2f}", flush=True)

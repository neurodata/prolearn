"""Does the draft agent fail because it must learn where its moves lead?

Fits it on random steps, as it is and with the true position each action
sequence leads to, and prints the regret of its plans. One seed.

    uv run python drafts/pluc/map_test.py {no-map,true-map} {time,none}
"""

import sys

import numpy as np
import torch
from controller import ProspectiveController

from prolearn.control import control_over_time, prospective_regret
from prolearn.environments import Foraging
from prolearn.nn import TorchMLPRegressor
from prolearn.preprocessing import SinusoidalTimeFeatures


class TrueMap(ProspectiveController):
    """Sees the position each action sequence leads to, not the actions."""

    def _inputs(self, x, actions):
        cell = np.asarray(x).copy()
        for k in range(actions.shape[1]):
            moved = np.clip(cell + actions[:, k] - 1, 0, self.n_positions - 1)
            cell = np.where(actions[:, k] >= 0, moved, cell)
        return np.eye(self.n_positions)[cell]


torch.set_num_threads(1)
which, time = sys.argv[1:]
agent_class = {"no-map": ProspectiveController, "true-map": TrueMap}[which]
env = Foraging()
run = control_over_time(None, env, n_steps=1400, random_state=0)
x, a, y = run["positions"], run["actions"], run["costs"]
for n in (400, 1000):
    network = TorchMLPRegressor(
        solver="adamw",
        learning_rate_init=3e-3,
        hidden_layer_sizes=(64, 64),
        batch_size=64,
        max_iter=150,
        n_iter_no_change=150,
        random_state=0,
    )
    agent = agent_class(network, SinusoidalTimeFeatures() if time == "time" else None)
    agent.fit(x[:n], a[: n - 1], y[:n])
    starts = [(cell, n + j) for cell in (1, 3, 5) for j in (0, 7, 13)]
    regret = np.mean([prospective_regret(env, agent.policy, c, t) for c, t in starts])
    print(f"{which} {time} steps={n} regret={regret:.2f}", flush=True)

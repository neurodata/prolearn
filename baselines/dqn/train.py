"""Stable-Baselines3's DQN on the foraging task, without time as an input.

DQN (Mnih et al. 2013) learns the value of each action in each cell with a
network, from replayed experience. This runs the package's own code, and only
wraps the environment, scores the policy and meters its cost.
``experiments/run_settings.py foraging`` runs this script in its own
environment, and writes its output as a run folder.

The package starts to learn one step later than
:func:`prolearn.control.control_over_time` does. Its first action after the
random ones comes from the untrained network.
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import stable_baselines3
import torch
from numpy.typing import NDArray
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from prolearn.control import ControlResult, prospective_loss, prospective_regret
from prolearn.environments import Foraging
from prolearn.resources import ResourceMeter

# What differs from the package's defaults. The step size is the
# best of three on 20 seeds from 200, which no figure uses. At the package's
# 1e-4, half of them were stuck on a poor policy at step 1000. The package
# copies the target network every 10,000 steps, which a run of 1000 never
# reaches. The discount and the layers are those of the agent DQN is compared
# with, which also learns at every step and takes no random actions.
SETTINGS: dict[str, Any] = {
    "learning_rate": 1e-3,
    "gamma": 0.9,
    "policy_kwargs": {"net_arch": [32, 32]},
    "target_update_interval": 50,
    "train_freq": 1,
    "exploration_initial_eps": 0.0,
    "exploration_final_eps": 0.0,
}


class ForagingEnv(gym.Env[NDArray[np.float32], np.int64]):
    """The foraging task as Gymnasium has it: one life, which never ends.

    The observation is the cell, one-hot. The reward is the negative cost.
    """

    def __init__(self, task: Foraging) -> None:
        self.task = task
        self.observation_space = gym.spaces.Box(0.0, 1.0, (task.n_cells,), np.float32)
        self.action_space = gym.spaces.Discrete(task.n_actions)
        self._begin()

    def _begin(self) -> None:
        self.positions = [self.task.start]
        self.actions: list[int] = []
        self.costs = [self.task.cost(self.task.start, 1)]

    def _observe(self) -> NDArray[np.float32]:
        return np.eye(self.task.n_cells, dtype=np.float32)[self.positions[-1]]

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        """Go back to step 1."""
        super().reset(seed=seed)
        self._begin()
        return self._observe(), {}

    def step(
        self, action: np.int64
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        """Move, and take the reward of the cell it leads to."""
        self.actions.append(int(action))
        self.positions.append(self.task.move(self.positions[-1], int(action)))
        self.costs.append(self.task.cost(self.positions[-1], len(self.positions)))
        return self._observe(), -self.costs[-1], False, False, {}


class MeteredDQN(DQN):
    """The package's DQN, which meters each round of learning."""

    meter: ResourceMeter

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        """Learn from ``gradient_steps`` batches, as the package does."""
        with self.meter.measure("learn"):
            super().train(gradient_steps, batch_size)
            self.meter.add_updates(gradient_steps)


class _Size:
    """What the meter reads a learner's size from."""

    def __init__(self, model: DQN) -> None:
        network = model.q_net.state_dict()
        self.parameters_ = sum(v.numel() for v in network.values())
        self.model_bytes_ = sum(v.numel() * v.element_size() for v in network.values())
        state = (
            network,
            model.q_net_target.state_dict(),
            model.policy.optimizer.state_dict(),
            model.replay_buffer,
        )
        self.state_bytes_ = len(pickle.dumps(state))


class Score(BaseCallback):
    """Scores the greedy policy at each checkpoint, after that step's learning.

    Until the warm-up ends, it scores the random policy.
    """

    def __init__(
        self,
        env: ForagingEnv,
        checkpoints: list[int],
        n_warm_up: int,
        horizon: int,
        meter: ResourceMeter,
        on_checkpoint: Callable[[dict[str, Any]], object] | None = None,
    ) -> None:
        super().__init__()
        self.env = env
        self.checkpoints = checkpoints
        self.n_warm_up = n_warm_up
        self.horizon = horizon
        self.meter = meter
        self.on_checkpoint = on_checkpoint
        self.losses: list[float] = []
        self.regrets: list[float] = []

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        # The package takes one action per rollout and learns after each, so
        # here it has learned from every step so far.
        self._score()

    def _on_training_end(self) -> None:
        self._score()

    def _score(self) -> None:
        task, t = self.env.task, len(self.env.positions)
        if t not in self.checkpoints:
            return
        if t <= self.n_warm_up:
            chances = np.full((task.n_cells, task.n_actions), 1 / task.n_actions)
        else:
            cells = np.eye(task.n_cells, dtype=np.float32)
            with self.meter.measure("decide", n_samples=task.n_cells):
                greedy, _ = self.model.predict(cells, deterministic=True)
            chances = np.eye(task.n_actions)[greedy]
        start = (task, lambda x, _: chances[x], self.env.positions[-1], t, self.horizon)
        self.losses.append(prospective_loss(*start))
        self.regrets.append(prospective_regret(*start))
        if self.on_checkpoint is not None:
            self.on_checkpoint(
                {
                    "t": t,
                    "prospective_risk": self.losses[-1],
                    "instantaneous_risk": None,
                    "prospective_regret": self.regrets[-1],
                    **self.meter.snapshot(_Size(self.model)),
                }
            )


def run(
    seed: int,
    *,
    n_steps: int = 1000,
    n_warm_up: int = 200,
    checkpoints: Iterable[int] = range(50, 1001, 50),
    horizon: int = 100,
    meter: ResourceMeter | None = None,
    on_checkpoint: Callable[[dict[str, Any]], object] | None = None,
) -> ControlResult:
    """Run DQN on the foraging task, and score it at each checkpoint.

    Parameters
    ----------
    seed : int
        Seeds the network, its batches and the random actions.
    n_steps : int, default=1000
        The steps, at least 2.
    n_warm_up : int, default=200
        The steps of random actions at the start.
    checkpoints : iterable of int, default=range(50, 1001, 50)
        The steps at which it is scored.
    horizon : int, default=100
        The steps ahead that the score counts.
    meter : ResourceMeter, optional
        Meters the learning, and the choice of actions at each checkpoint.
    on_checkpoint : callable, optional
        Gets each checkpoint's record, as a run's ``metrics.jsonl`` holds it.

    Returns
    -------
    dict
        As :func:`prolearn.control.control_over_time` returns.
    """
    if n_steps < 2:
        raise ValueError(f"n_steps must be at least 2, got {n_steps}")
    grid = sorted(set(checkpoints))
    if grid and not 1 <= grid[0] <= grid[-1] <= n_steps:
        raise ValueError("checkpoints must be between 1 and n_steps")
    env = ForagingEnv(Foraging())
    meter = ResourceMeter() if meter is None else meter
    model = MeteredDQN(
        "MlpPolicy",
        env,
        learning_starts=n_warm_up,
        buffer_size=n_steps,
        seed=seed,
        device="cpu",
        **SETTINGS,
    )
    model.meter = meter
    score = Score(env, grid, n_warm_up, horizon, meter, on_checkpoint)
    # Step 1 is the start, so n_steps steps take one action fewer.
    model.learn(n_steps - 1, callback=score)
    return {
        "checkpoints": grid,
        "prospective_loss": score.losses,
        "prospective_regret": score.regrets,
        "positions": np.array(env.positions),
        "actions": np.array(env.actions, dtype=np.int64),
        "costs": np.array(env.costs),
    }


def main() -> None:
    """Run one seed, and write its run as JSON.

    The file holds the ``run``, with its hyperparameters and positions, the
    ``series`` of records, one per checkpoint, and the ``resources``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-steps", type=int, required=True)
    parser.add_argument("--n-warm-up", type=int, required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--checkpoints", required=True, help="comma-separated steps")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    series: list[dict[str, Any]] = []
    with ResourceMeter(torch_flops=True) as meter:
        result = run(
            args.seed,
            n_steps=args.n_steps,
            n_warm_up=args.n_warm_up,
            checkpoints=[int(t) for t in args.checkpoints.split(",")],
            horizon=args.horizon,
            meter=meter,
            on_checkpoint=series.append,
        )
        resources = meter.resources()
    resources["versions"]["stable-baselines3"] = stable_baselines3.__version__
    params = {key: value for key, value in SETTINGS.items() if key != "policy_kwargs"}
    args.out.write_text(
        json.dumps(
            {
                "run": {
                    **params,
                    "hidden_layer_sizes": SETTINGS["policy_kwargs"]["net_arch"],
                    "positions": result["positions"].tolist(),
                },
                "series": series,
                "resources": resources,
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

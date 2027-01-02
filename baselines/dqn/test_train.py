"""Tests of the DQN baseline, which need its own environment.

From the repository's root::

    uv run --project baselines/dqn --locked --with pytest \
        pytest -c /dev/null --rootdir baselines/dqn baselines/dqn
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest
import torch
import train
from stable_baselines3 import DQN
from stable_baselines3.common.env_checker import check_env

from prolearn.control import control_over_time, prospective_loss, prospective_regret
from prolearn.environments import Foraging
from prolearn.resources import ResourceMeter

SHORT: dict[str, Any] = {"n_steps": 60, "n_warm_up": 20, "checkpoints": [10, 20, 60]}


def test_environment_is_the_task() -> None:
    """The wrapper passes the package's check, and replays the task."""
    env = train.ForagingEnv(Foraging())
    check_env(env)
    env.reset(seed=0)
    for action in (2, 2, 2, 2, 1, 0):
        seen, reward, ended, cut, _ = env.step(np.int64(action))
        assert seen.argmax() == env.positions[-1]
        assert seen.sum() == 1
        assert reward == -Foraging().cost(env.positions[-1], len(env.positions))
        assert not ended
        assert not cut
    assert env.positions == [1, 2, 3, 4, 5, 5, 4]


def test_result_has_the_shapes_of_control_over_time() -> None:
    """It returns what the package's own loop returns."""
    ours = train.run(0, **SHORT)
    theirs = control_over_time(None, Foraging(), **SHORT)
    assert ours.keys() == theirs.keys()
    assert ours["checkpoints"] == theirs["checkpoints"]
    assert len(ours["prospective_loss"]) == len(ours["prospective_regret"]) == 3
    for key in ("positions", "actions", "costs"):
        assert ours[key].shape == theirs[key].shape
        assert ours[key].dtype == theirs[key].dtype


def test_same_seed_same_run() -> None:
    """A seed fixes the run, and another seed changes it."""
    one, two, other = (train.run(seed, **SHORT) for seed in (0, 0, 1))
    assert one["prospective_regret"] == two["prospective_regret"]
    np.testing.assert_array_equal(one["actions"], two["actions"])
    assert (one["actions"] != other["actions"]).any()


def test_steps_follow_the_pseudocode(monkeypatch: pytest.MonkeyPatch) -> None:
    """It acts at random for the warm-up alone, then learns once per step."""
    learned: list[int] = []
    greedy: list[int] = []
    learn, predict = DQN.train, DQN.predict

    def spy_learn(self: DQN, gradient_steps: int, batch_size: int = 100) -> None:
        learned.append(self.num_timesteps)
        assert gradient_steps == 1
        assert batch_size == 32
        learn(self, gradient_steps, batch_size)

    def spy_predict(self: DQN, observation: Any, *args: Any, **kwargs: Any) -> Any:
        actions = predict(self, observation, *args, **kwargs)
        if len(observation) == 1:  # It acts, where a score asks about every cell.
            greedy.append(self.num_timesteps + 1)
            with torch.no_grad():
                best = self.q_net(torch.as_tensor(observation)).argmax(1)
            assert actions[0].tolist() == best.tolist()
        return actions

    monkeypatch.setattr(DQN, "train", spy_learn)
    monkeypatch.setattr(DQN, "predict", spy_predict)
    train.run(0, **SHORT)
    assert greedy == list(range(21, 60))
    assert learned == list(range(21, 60))


def test_target_network_is_copied_every_50_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The target network changes at steps 50 and 100, and at no other."""
    seen: list[torch.Tensor] = []
    learn = DQN.train

    def spy(self: DQN, gradient_steps: int, batch_size: int = 100) -> None:
        seen.append(next(self.q_net_target.parameters()).detach().clone())
        learn(self, gradient_steps, batch_size)

    monkeypatch.setattr(DQN, "train", spy)
    train.run(0, n_steps=111, n_warm_up=20, checkpoints=[])
    changed = [
        step
        for step, (a, b) in enumerate(itertools.pairwise(seen), start=22)
        if not torch.equal(a, b)
    ]
    assert changed == [50, 100]


def test_scores() -> None:
    """The warm-up scores the random policy, and the end a policy of cells."""
    result = train.run(0, **SHORT)
    task, uniform = Foraging(), np.full(3, 1 / 3)
    for i, t in enumerate((10, 20)):
        x = int(result["positions"][t - 1])
        want = prospective_regret(task, lambda x, _: uniform, x, t)
        assert result["prospective_regret"][i] == pytest.approx(want)
        want = prospective_loss(task, lambda x, _: uniform, x, t)
        assert result["prospective_loss"][i] == pytest.approx(want)


def test_last_score_is_the_trained_networks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The last score is the loss of the trained network's best action in
    each cell, which is not the random policy's."""
    models = []

    class Kept(train.MeteredDQN):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            models.append(self)

    monkeypatch.setattr(train, "MeteredDQN", Kept)
    result = train.run(0, **SHORT)
    with torch.no_grad():
        best = models[0].q_net(torch.eye(7)).argmax(dim=1).numpy()
    start = int(result["positions"][-1]), 60
    want = prospective_loss(Foraging(), lambda x, _: np.eye(3)[best[x]], *start)
    random = prospective_loss(Foraging(), lambda x, _: np.full(3, 1 / 3), *start)
    assert result["prospective_loss"][-1] == pytest.approx(want)
    assert abs(want - random) > 0.1


def test_records_hold_the_cost() -> None:
    """Each record has its score and readings. Learning costs nothing until
    the warm-up ends, and then one update per step."""
    records: list[dict[str, Any]] = []
    with ResourceMeter(torch_flops=True) as meter:
        result = train.run(0, **SHORT, meter=meter, on_checkpoint=records.append)
    assert [r["t"] for r in records] == SHORT["checkpoints"]
    assert [r["prospective_risk"] for r in records] == result["prospective_loss"]
    assert [r["prospective_regret"] for r in records] == result["prospective_regret"]
    assert [r["train_flops"]["value"] for r in records[:2]] == [0, 0]
    last = records[-1]
    assert last["updates"]["value"] == 60 - 1 - 20
    for name in ("train_flops", "train_seconds", "inference_flops", "state_bytes"):
        assert last[name]["value"] > 0
    assert last["parameters"]["value"] == 8 * 32 + 33 * 32 + 33 * 3


@pytest.mark.parametrize("bad", [{"n_steps": 1}, {"checkpoints": [0]}])
def test_bad_arguments(bad: dict[str, Any]) -> None:
    """It refuses a run too short, or a checkpoint outside it."""
    with pytest.raises(ValueError, match="must be"):
        train.run(0, **{**SHORT, **bad})

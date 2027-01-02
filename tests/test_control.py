"""The foraging environment, its scores, and the loop that runs agents."""

from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from prolearn.control import control_over_time, prospective_loss, prospective_regret
from prolearn.environments import Foraging, check_chances

CELLS = st.integers(0, 6)
STEPS = st.integers(1, 60)


def fixed(action: int) -> np.ndarray:
    """The policy entry that always takes ``action``."""
    return np.eye(3)[action]


def at_random(x: int, t: int) -> np.ndarray:
    """The policy that moves at random."""
    return np.full(3, 1 / 3)


def test_the_patches_take_turns() -> None:
    """Patch 1 pays first, then patch 5, each less at each step of its turn."""
    env = Foraging()
    assert [env.cost(1, t) for t in (1, 2, 3, 10, 11)] == pytest.approx(
        [-10, -6, -3.6, -10 * 0.6**9, 0]
    )
    assert [env.cost(5, t) for t in (1, 10, 11, 12, 20, 21)] == pytest.approx(
        [0, 0, -10, -6, -10 * 0.6**9, 0]
    )
    assert all(env.cost(x, t) == 0 for x in (0, 2, 3, 4, 6) for t in range(1, 41))


@given(x=CELLS, t=STEPS)
def test_the_task_repeats(x: int, t: int) -> None:
    """The cost depends on the step only through its place in the period."""
    env = Foraging()
    assert env.cost(x, t) == env.cost(x, t + env.period)


@given(x=CELLS, action=st.integers(0, 2))
def test_moves_stay_in_the_row(x: int, action: int) -> None:
    """An action moves one cell at most, and never out of the row."""
    to = Foraging().move(x, action)
    assert to == [max(x - 1, 0), x, min(x + 1, 6)][action]


def test_bad_actions_and_steps_are_refused() -> None:
    """An action or a step that does not exist is an error."""
    with pytest.raises(ValueError, match="action"):
        Foraging().move(3, 3)
    with pytest.raises(ValueError, match="steps start at 1"):
        Foraging().cost(1, 0)


@settings(deadline=None, max_examples=20)
@given(x=CELLS, t=STEPS, horizon=st.integers(1, 5))
def test_best_cost_is_the_least_over_every_sequence(
    x: int, t: int, horizon: int
) -> None:
    """Dynamic programming agrees with trying every action sequence."""
    env = Foraging()
    totals = []
    for plan in product(range(3), repeat=horizon):
        at, total = x, 0.0
        for k, action in enumerate(plan, 1):
            at = env.move(at, action)
            total += env.cost(at, t + k)
        totals.append(total)
    assert env.best_cost(x, t, horizon) == pytest.approx(min(totals))


@settings(deadline=None, max_examples=20)
@given(x=CELLS, t=STEPS, horizon=st.integers(1, 30))
def test_best_action_reaches_the_best_cost(x: int, t: int, horizon: int) -> None:
    """Following it to the end of the horizon costs the least possible."""
    env = Foraging()
    at, total = x, 0.0
    for s in range(t, t + horizon):
        at = env.move(at, env.best_action(at, s, t + horizon - s))
        total += env.cost(at, s + 1)
    assert total == pytest.approx(env.best_cost(x, t, horizon))


@settings(deadline=None, max_examples=20)
@given(x=CELLS, t=STEPS, horizon=st.integers(1, 4), seed=st.integers(0, 99))
def test_policy_cost_is_the_mean_over_every_sequence(
    x: int, t: int, horizon: int, seed: int
) -> None:
    """A policy's cost is each action sequence's, weighted by its chance."""
    env = Foraging()
    chances = np.random.default_rng(seed).dirichlet(np.ones(3), size=(7, 70))
    expected = 0.0
    for plan in product(range(3), repeat=horizon):
        at, chance, total = x, 1.0, 0.0
        for k, action in enumerate(plan):
            chance *= chances[at, t + k][action]
            at = env.move(at, action)
            total += env.cost(at, t + k + 1)
        expected += chance * total
    got = env.policy_cost(lambda x, t: chances[x, t], x, t, horizon)
    assert got == pytest.approx(expected)


def test_loss_is_the_mean_cost_of_the_steps_ahead() -> None:
    """Staying on patch A through its turn pays each of its rewards once."""
    paid = sum(10 * 0.6**k for k in range(10))
    stay = prospective_loss(Foraging(), lambda x, t: fixed(1), 1, 20, 20)
    assert stay == pytest.approx(-paid / 20)


@settings(deadline=None, max_examples=10)
@given(x=CELLS, t=STEPS, seed=st.integers(0, 99))
def test_regret_is_never_negative(x: int, t: int, seed: int) -> None:
    """No policy beats the best one, which has no regret."""
    env = Foraging()
    chances = np.random.default_rng(seed).dirichlet(np.ones(3), size=(7, 100))
    assert prospective_regret(env, lambda x, t: chances[x, t], x, t, 20) >= 0
    assert prospective_regret(env, lambda x, t: fixed(1), 1, 4, 3) >= 0
    end = t + 20
    best = prospective_regret(
        env, lambda x, s: fixed(env.best_action(x, s, end - s)), x, t, 20
    )
    assert best == pytest.approx(0, abs=1e-9)


@pytest.mark.slow
def test_the_reference_levels() -> None:
    """The levels the settings page quotes, averaged over cells and phases."""
    env = Foraging()
    starts = [(x, t) for x in range(7) for t in range(1, 21)]
    best = -np.mean([env.best_cost(x, t, 100) for x, t in starts]) / 100
    chance = np.mean([prospective_regret(env, at_random, x, t) for x, t in starts])

    def to_nearer_patch(x: int, t: int) -> np.ndarray:
        target = 1 if x <= 3 else 5
        return fixed(1 + int(np.sign(target - x)))

    stay = np.mean([prospective_regret(env, to_nearer_patch, x, t) for x, t in starts])
    losses = [
        np.mean([prospective_loss(env, policy, x, t) for x, t in starts])
        for policy in (to_nearer_patch, at_random)
    ]
    least = [env.best_cost(x, t, 100) / 100 for x, t in starts]
    assert losses == pytest.approx([-1.24, -0.35], abs=0.005)
    assert [min(least), max(least)] == pytest.approx([-2.44, -2.22], abs=0.005)
    assert best == pytest.approx(2.40, abs=0.005)
    assert chance == pytest.approx(2.04, abs=0.005)
    assert stay == pytest.approx(1.16, abs=0.005)


class Recorder:
    """An agent that always moves right, and keeps what each fit saw."""

    def __init__(self) -> None:
        self.seen: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def fit(
        self, positions: np.ndarray, actions: np.ndarray, costs: np.ndarray
    ) -> None:
        """Keep the data."""
        self.seen.append((positions, actions, costs))

    def policy(self, x: int, t: int) -> np.ndarray:
        """Always move right."""
        return fixed(2)


def test_the_loop_fits_on_the_past_then_acts() -> None:
    """After the warm-up it fits at every step on all before it, then acts.
    Its first fit is at the warm-up's last step, whose action is random."""
    env, agent = Foraging(), Recorder()
    out = control_over_time(
        agent, env, n_steps=12, n_warm_up=5, checkpoints=[3, 5, 12], random_state=1
    )
    assert [len(x) for x, _, _ in agent.seen] == list(range(5, 13))
    for x, a, y in agent.seen:
        t = len(x)
        np.testing.assert_array_equal(x, out["positions"][:t])
        np.testing.assert_array_equal(a, out["actions"][: t - 1])
        np.testing.assert_array_equal(y, out["costs"][:t])
    drawn = control_over_time(None, env, n_steps=12, checkpoints=[], random_state=1)
    np.testing.assert_array_equal(out["actions"][:5], drawn["actions"][:5])
    assert drawn["actions"][4] != 2
    assert (out["actions"][5:] == 2).all()
    for k, action in enumerate(out["actions"]):
        assert out["positions"][k + 1] == env.move(out["positions"][k], action)
    assert out["costs"].tolist() == [
        env.cost(x, t) for t, x in enumerate(out["positions"], 1)
    ]
    x = out["positions"]
    assert out["checkpoints"] == [3, 5, 12]
    assert out["prospective_loss"] == [
        prospective_loss(env, at_random, x[2], 3),
        prospective_loss(env, agent.policy, x[4], 5),
        prospective_loss(env, agent.policy, x[11], 12),
    ]
    assert out["prospective_regret"] == [
        prospective_regret(env, at_random, x[2], 3),
        prospective_regret(env, agent.policy, x[4], 5),
        prospective_regret(env, agent.policy, x[11], 12),
    ]


def test_no_agent_moves_at_random_and_the_seed_repeats_it() -> None:
    """Without an agent every action is random, drawn from the seed."""
    runs = [
        control_over_time(
            None, Foraging(), n_steps=300, checkpoints=[], random_state=seed
        )["actions"]
        for seed in (0, 0, 1)
    ]
    assert set(runs[0]) == {0, 1, 2}
    np.testing.assert_array_equal(runs[0], runs[1])
    assert (runs[0] != runs[2]).any()


def test_checkpoints_outside_the_run_are_refused() -> None:
    """A checkpoint the run never reaches is an error."""
    with pytest.raises(ValueError, match="checkpoints"):
        control_over_time(None, Foraging(), n_steps=10, checkpoints=[11])


def test_the_checkpoints_do_not_change_what_an_agent_sees() -> None:
    """Scoring at the warm-up's end adds no fit."""
    counts = []
    schedules: list[list[int]] = [[], [5], [3, 7]]
    for checkpoints in schedules:
        agent = Recorder()
        control_over_time(
            agent,
            Foraging(),
            n_steps=8,
            n_warm_up=5,
            checkpoints=checkpoints,
            random_state=0,
        )
        counts.append([len(x) for x, _, _ in agent.seen])
    assert counts == [[5, 6, 7, 8]] * 3


def test_a_tiny_reward_still_decides_the_best_action() -> None:
    """No tolerance hides a real difference."""
    assert Foraging(reward=1e-10).best_action(1, 1, 1) == 1
    assert Foraging(decay=0.001).best_action(1, 5, 1) == 1


@pytest.mark.parametrize("chances", [[0, 2, 0], [-1, 1, 1], [0.5, 0.5], [np.nan] * 3])
def test_a_policy_must_return_probabilities(chances: list[float]) -> None:
    """A score refuses what an action could not be drawn from."""
    with pytest.raises(ValueError, match="probabilities"):
        prospective_regret(Foraging(), lambda x, t: np.array(chances), 1, 1)


def test_single_precision_probabilities_are_accepted() -> None:
    """A network's softmax misses 1 by more than NumPy's own sampler allows."""
    p = np.array([0.3, 0.3, 0.400001], dtype=np.float32)
    assert check_chances(p).sum() == pytest.approx(1, abs=1e-15)


@pytest.mark.parametrize("horizon", [0, -1])
def test_a_horizon_has_at_least_one_step(horizon: int) -> None:
    """There is no score over no steps."""
    with pytest.raises(ValueError, match="horizon"):
        prospective_regret(Foraging(), at_random, 1, 1, horizon)
    with pytest.raises(ValueError, match="horizon"):
        Foraging().best_action(1, 1, horizon)
    with pytest.raises(ValueError, match="horizon"):
        Foraging().policy_cost(at_random, 1, 1, horizon)
    with pytest.raises(ValueError, match="n_steps"):
        control_over_time(None, Foraging(), n_steps=horizon, checkpoints=[])


@pytest.mark.parametrize("wrong", [{"n_cells": 5}, {"start": 7}, {"patches": (-1, 5)}])
def test_the_patches_and_the_start_are_in_the_row(wrong: dict[str, Any]) -> None:
    """A patch outside the row would silently never pay."""
    with pytest.raises(ValueError, match="cells of the row"):
        Foraging(**wrong).cost(1, 1)

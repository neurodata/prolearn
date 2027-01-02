"""Prospective learning with control: each step of its pseudocode."""

from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from prolearn.control import (
    ProspectiveController,
    control_over_time,
    prospective_regret,
)
from prolearn.environments import Foraging
from prolearn.preprocessing import SinusoidalTimeFeatures
from prolearn.resources import ResourceMeter

SEEDS = st.integers(0, 999)


class Phase:
    """Time features that give a step's place in the 20-step cycle, one-hot."""

    def fit(self, t: Any) -> Phase:
        """Nothing to learn."""
        return self

    def transform(self, t: Any) -> np.ndarray:
        """One row per step."""
        return np.eye(20)[np.asarray(t, dtype=int) % 20]


class Table:
    """A regressor that predicts the mean target of each distinct input."""

    def fit(self, X: Any, y: Any, *, phi: Any, steps: Any) -> Table:
        """Keep what it was given, and each input's mean target."""
        self.X, self.y, self.phi, self.steps = X, y, phi, steps
        groups: dict[bytes, list[float]] = {}
        for key, target in zip(self._keys(X, phi), y, strict=True):
            groups.setdefault(key, []).append(target)
        self.means = {key: np.mean(targets) for key, targets in groups.items()}
        return self

    def predict(self, X: Any, *, phi: Any) -> np.ndarray:
        """The mean target, or 0 for an input never seen."""
        return np.array([self.means.get(key, 0.0) for key in self._keys(X, phi)])

    @staticmethod
    def _keys(X: Any, phi: Any) -> list[bytes]:
        rows = X if phi is None else np.hstack([X, phi])
        return [row.tobytes() for row in rows]


def walk(n_steps: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The positions, actions and costs of random moves."""
    run = control_over_time(
        None, Foraging(), n_steps=n_steps, checkpoints=[], random_state=seed
    )
    return run["positions"], run["actions"], run["costs"]


@settings(deadline=None, max_examples=20)
@given(n_steps=st.integers(2, 60), seed=SEEDS)
def test_the_map_holds_each_move_seen(n_steps: int, seed: int) -> None:
    """control.learn_map: a pair leads where it last led, even where that
    changes, and a pair never tried stays put."""
    rng = np.random.default_rng(seed)
    x, a = rng.integers(7, size=n_steps), rng.integers(3, size=n_steps - 1)
    agent = ProspectiveController(Table()).fit(x, a, rng.normal(size=n_steps))
    expected = {(cell, action): cell for cell in range(7) for action in range(3)}
    for s in range(n_steps - 1):
        expected[x[s], a[s]] = x[s + 1]
    assert agent.map_.shape == (7, 3)
    assert all(agent.map_[pair] == to for pair, to in expected.items())


def check_fit(model: Any, x: Any, steps: Any, targets: np.ndarray) -> None:
    """A model trained on these positions and steps, with scaled targets."""
    table = model.learner.estimator_
    np.testing.assert_array_equal(table.X, np.eye(7)[x])
    np.testing.assert_array_equal(table.steps, steps)
    phi = SinusoidalTimeFeatures().fit().transform(steps)
    np.testing.assert_allclose(table.phi, phi / np.sqrt(50))
    scale = targets.std() or 1.0
    np.testing.assert_allclose(table.y, (targets - targets.mean()) / scale, atol=1e-12)
    # Each step's features differ, so the table returns each target.
    np.testing.assert_allclose(model.predict(x, steps), targets, atol=1e-9)


@settings(deadline=None, max_examples=20)
@given(n_steps=st.integers(2, 60), seed=SEEDS)
def test_step_costs_are_learned_from_each_position_and_step(
    n_steps: int, seed: int
) -> None:
    """control.learn_step_costs: every step so far is a sample."""
    x, a, y = walk(n_steps, seed)
    agent = ProspectiveController(Table(), SinusoidalTimeFeatures()).fit(x, a, y)
    check_fit(agent.step_cost_, x, np.arange(1, n_steps + 1), y)


@settings(deadline=None, max_examples=20)
@given(n_steps=st.integers(2, 60), seed=SEEDS, discount=st.floats(0, 1))
def test_the_cost_to_go_sums_the_later_costs(
    n_steps: int, seed: int, discount: float
) -> None:
    """control.learn_cost_to_go: each step but the last has the discounted
    cost of the steps after it."""
    x, a, y = walk(n_steps, seed)
    agent = ProspectiveController(Table(), SinusoidalTimeFeatures(), discount=discount)
    agent.fit(x, a, y)
    later = [
        sum(discount ** (k - 1) * y[s + k - 1] for k in range(1, n_steps - s + 1))
        for s in range(1, n_steps)
    ]
    check_fit(agent.cost_to_go_, x[:-1], np.arange(1, n_steps), np.array(later))


@settings(deadline=None, max_examples=20)
@given(x=st.integers(0, 6), ahead=st.integers(0, 20), H=st.integers(1, 4), seed=SEEDS)
def test_a_plan_costs_what_its_positions_do(
    x: int, ahead: int, H: int, seed: int
) -> None:
    """control.plan and control.act: each sequence is followed through the map,
    its costs and the cost-to-go are added up, and the cheapest one's first
    action is taken."""
    agent = ProspectiveController(Table(), Phase(), planning_horizon=H)
    agent.fit(*walk(80, seed))
    t = 80 + ahead
    expected: list[float] = []
    for plan in product(range(3), repeat=H):
        at, total = x, 0.0
        for k, action in enumerate(plan, 1):
            at = int(agent.map_[at, action])
            cost = agent.step_cost_.predict(np.array([at]), np.array([t + k]))
            total += 0.9 ** (k - 1) * cost[0]
        beyond = agent.cost_to_go_.predict(np.array([at]), np.array([t + H]))
        expected.append(total + 0.9**H * beyond[0])
    plans, costs = agent.plan_costs(x, t)
    assert plans.tolist() == [list(p) for p in product(range(3), repeat=H)]
    np.testing.assert_allclose(costs, expected, atol=1e-9)
    chances = agent.policy(x, t)
    assert chances.tolist() == np.eye(3)[plans[np.argmin(costs), 0]].tolist()


def test_it_needs_time_to_come_near_the_best_policy() -> None:
    """Told each step's phase, it has little regret after 1000 random steps, whose
    later costs are noisy. Without time it cannot tell which patch pays."""
    data = walk(1000, 0)
    with_time = ProspectiveController(Table(), Phase()).fit(*data)
    without = ProspectiveController(Table()).fit(*data)
    assert prospective_regret(Foraging(), with_time.policy, 1, 1000) < 0.2
    assert prospective_regret(Foraging(), without.policy, 1, 1000) > 0.9


def test_the_loop_runs_it() -> None:
    """control.warm_up: it moves at random first, then by its own plans."""
    agent = ProspectiveController(Table(), Phase())
    run = control_over_time(
        agent, Foraging(), n_steps=40, n_warm_up=30, checkpoints=[40], random_state=0
    )
    x, a, _ = walk(40, 0)
    np.testing.assert_array_equal(run["actions"][:30], a[:30])
    np.testing.assert_array_equal(run["positions"][:31], x[:31])
    again = ProspectiveController(Table(), Phase())
    for t in range(31, 40):
        again.fit(run["positions"][:t], run["actions"][: t - 1], run["costs"][:t])
        chosen = again.policy(int(run["positions"][t - 1]), t)
        assert chosen[run["actions"][t - 1]] == 1


def test_a_refused_fit_changes_nothing() -> None:
    """Bad data is an error, and the agent keeps what it learned before."""
    x, a, y = walk(20, 0)
    agent = ProspectiveController(Table())
    with pytest.raises(RuntimeError, match="call fit"):
        agent.policy(1, 1)
    moves = agent.fit(x, a, y).map_
    bad: list[tuple[Any, Any, Any, str]] = [
        (x + 7, a, y, "positions"),
        (x + 0.5, a, y, "positions"),
        (x, a - 1, y, "actions"),
        (x, a[:-1], y, "fit needs"),
        (x, a, y[:-1], "fit needs"),
        (x[:1], a[:0], y[:1], "fit needs"),
    ]
    for positions, actions, costs, match in bad:
        with pytest.raises(ValueError, match=match):
            agent.fit(positions, actions, costs)
    assert agent.map_ is moves


@pytest.mark.parametrize("wrong", [{"planning_horizon": 0}, {"discount": 1.1}])
def test_bad_settings_are_refused(wrong: dict[str, Any]) -> None:
    """A plan has at least one step, and the discount is from 0 to 1."""
    with pytest.raises(ValueError, match=next(iter(wrong))):
        ProspectiveController(Table(), **wrong).fit(*walk(20, 0))


def test_a_resumed_run_goes_on_as_if_it_had_not_stopped() -> None:
    """From each checkpoint, the records saved and the actions taken are enough,
    and each later checkpoint is scored once."""
    saved: list[tuple[dict[str, Any], list[int], dict[str, Any]]] = []
    start: dict[str, Any] = {"n_steps": 45, "n_warm_up": 30, "random_state": 0}
    start["checkpoints"] = [20, 35, 45]

    def go(**more: Any) -> Any:
        agent = ProspectiveController(Table(), Phase())
        return control_over_time(agent, Foraging(), **start, **more)

    with ResourceMeter() as meter:

        def keep(record: dict[str, Any], actions: list[int]) -> None:
            saved.append((record, actions, meter.state_dict()))

        whole = go(meter=meter, on_checkpoint=keep)
    records = [record for record, _, _ in saved]
    assert [r["t"] for r in records] == [20, 35, 45]
    assert [r["prospective_risk"] for r in records] == whole["prospective_loss"]
    for k in (1, 2, 3):
        before = len(saved)
        again = go(resume=(records[:k], saved[k - 1][1]), on_checkpoint=keep)
        assert [r["t"] for r, _, _ in saved[before:]] == [35, 45][k - 1 :]
        for key, value in whole.items():
            np.testing.assert_array_equal(again[key], value)
    with pytest.raises(ValueError, match="resume must hold"):
        go(resume=(records[1:2], saved[1][1]))
    with pytest.raises(ValueError, match="resume must hold"):
        go(resume=(records[:2], saved[0][1]))

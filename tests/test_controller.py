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
def test_an_action_costs_what_its_best_plan_does(
    x: int, ahead: int, H: int, seed: int
) -> None:
    """control.plan and control.act: working back over the positions gives each
    action the cost of the cheapest sequence that starts with it, as following
    every sequence through the map does, and the cheapest action is taken."""
    agent = ProspectiveController(Table(), Phase(), planning_horizon=H)
    agent.fit(*walk(80, seed))
    t = 80 + ahead
    expected = np.full(3, np.inf)
    for plan in product(range(3), repeat=H):
        at, total = x, 0.0
        for k, action in enumerate(plan, 1):
            at = int(agent.map_[at, action])
            cost = agent.step_cost_.predict(np.array([at]), np.array([t + k]))
            total += 0.9 ** (k - 1) * cost[0]
        beyond = agent.cost_to_go_.predict(np.array([at]), np.array([t + H]))
        total += 0.9**H * beyond[0]
        expected[plan[0]] = min(expected[plan[0]], total)
    costs = agent.action_costs(x, t)
    np.testing.assert_allclose(costs, expected, atol=1e-9)
    assert agent.policy(x, t).tolist() == np.eye(3)[np.argmin(costs)].tolist()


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


class Online(Table):
    """A table that keeps each batch that ``partial_fit`` gives it."""

    batch_size = 4

    def partial_fit(self, X: Any, y: Any, *, phi: Any) -> Online:
        """Keep the batch, and predict from it."""
        self.batches = [*getattr(self, "batches", []), (X, y)]
        self.n_updates_ = getattr(self, "n_updates_", 0) + len(y) // self.batch_size
        self.parameters_, self.model_bytes_ = 5, 40
        self.fit(X, y, phi=phi, steps=None)
        return self


@settings(deadline=None, max_examples=20)
@given(n_steps=st.integers(2, 40), seed=SEEDS)
def test_online_updates_draw_from_the_whole_past(n_steps: int, seed: int) -> None:
    """control.learn_step_costs and control.learn_cost_to_go, online: the same
    models train on, on batches of steps drawn from all so far, with the
    targets that a fit gives those steps."""
    x, a, y = walk(n_steps + 1, seed)
    agent = ProspectiveController(
        Online(), SinusoidalTimeFeatures(), n_first_updates=50, random_state=seed
    )
    for t in (n_steps, n_steps + 1):
        agent.partial_fit(x[:t], a[: t - 1], y[:t])
        batch = ProspectiveController(Table(), SinusoidalTimeFeatures())
        batch.fit(x[:t], a[: t - 1], y[:t])
        np.testing.assert_array_equal(agent.map_, batch.map_)
        pairs = [(agent.step_cost_, batch.step_cost_, t)]
        pairs.append((agent.cost_to_go_, batch.cost_to_go_, t - 1))
        for model, whole, last in pairs:
            inputs, targets = model.learner.estimator_.batches[-1]
            table = whole.learner.estimator_
            allowed = {
                (*row, round(target, 9))
                for row, target in zip(table.X, table.y, strict=True)
            }
            assert len(table.y) == last
            assert len(targets) == 4 * (50 if t == n_steps else 10)
            drawn = zip(inputs, targets, strict=True)
            assert {(*row, round(target, 9)) for row, target in drawn} <= allowed
    assert agent.n_updates_ == 2 * (50 + 10)
    assert agent.parameters_ == 2 * 5 + 21
    assert agent.model_bytes_ == 2 * 40 + 21 * 8


def test_an_online_run_trains_on_and_is_metered() -> None:
    """The loop updates one agent at each step, and reports each checkpoint."""
    records: list[dict[str, Any]] = []
    agent = ProspectiveController(Online(), Phase(), random_state=0)
    run = control_over_time(
        agent,
        Foraging(),
        n_steps=33,
        n_warm_up=30,
        checkpoints=[20, 30, 33],
        random_state=0,
        mode="online",
        on_checkpoint=records.append,
    )
    assert [r["t"] for r in records] == run["checkpoints"]
    assert [r["prospective_risk"] for r in records] == run["prospective_loss"]
    assert [r["prospective_regret"] for r in records] == run["prospective_regret"]
    updates = [r["updates"]["value"] for r in records]
    assert updates == [None, 2 * 2000, 2 * (2000 + 3 * 10)]

"""Prospective learning with control: an agent that acts, and how to score one.

:class:`ProspectiveController` learns what each position costs at each step,
and plans its moves with that. :func:`control_over_time` runs any
:class:`Agent` in an environment, and scores it at checkpoints by
:func:`prospective_loss`, which needs no best policy. Where the best policy is
known, :func:`prospective_regret` compares with it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, Literal, Protocol, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

from prolearn._params import ParamsMixin
from prolearn.environments import Foraging, Policy, check_chances
from prolearn.model_selection import _count, _declare_flops
from prolearn.prospective import ProspectiveRegressor
from prolearn.resources import ResourceMeter

__all__ = [
    "Agent",
    "ProspectiveController",
    "control_over_time",
    "prospective_loss",
    "prospective_regret",
]


class Agent(Protocol):
    """What :func:`control_over_time` needs of an agent."""

    def fit(
        self,
        positions: NDArray[np.int64],
        actions: NDArray[np.int64],
        costs: NDArray[np.float64],
    ) -> Any:
        """Learn from everything up to step ``t``.

        Each call passes the whole past. An agent that learns online has a
        ``partial_fit`` with the same arguments, which
        :func:`control_over_time` calls instead in online mode.

        Parameters
        ----------
        positions : ndarray of shape (t,)
            The position at each step from 1 to ``t``.
        actions : ndarray of shape (t - 1,)
            The action at each step before ``t``.
        costs : ndarray of shape (t,)
            The cost at each step.
        """

    def policy(self, x: int, t: int) -> NDArray[np.float64]:
        """The probability of each action at position ``x`` and step ``t``.

        A score calls it at future steps too, without another :meth:`fit`, so
        it must not change the agent.

        Parameters
        ----------
        x : int
            The position.
        t : int
            The step.

        Returns
        -------
        ndarray of shape (n_actions,)
            The probabilities, which sum to 1.
        """


class _ScaledFeatures:
    """Time features divided by the square root of their number.

    At full size, an MLP needs many more steps to learn the step costs (#392).
    """

    def __init__(self, features: Any) -> None:
        self.features = features

    def fit(self, t: ArrayLike) -> _ScaledFeatures:
        """Fit the features."""
        self.features.fit(t)
        return self

    def transform(self, t: ArrayLike) -> NDArray[np.float64]:
        """Each step's features, scaled."""
        phi = self.features.transform(t)
        return phi / np.sqrt(phi.shape[1])


class _CostModel:
    """Predicts a cost from a position and its step.

    The regressor trains on targets of mean 0 and variance 1, which its step
    size suits, and the predictions are scaled back.
    """

    def __init__(self, estimator: Any, time_features: Any, n_positions: int) -> None:
        features = None if time_features is None else _ScaledFeatures(time_features)
        # It trains copies, so the two models of an agent share nothing.
        self.learner = ProspectiveRegressor(estimator, features)
        self.n_positions = n_positions

    def fit(
        self, x: NDArray[np.int64], t: NDArray[np.int64], y: NDArray[np.float64]
    ) -> _CostModel:
        """Train on the cost ``y`` of each position ``x`` at its step ``t``."""
        targets = self._targets(y)
        self.learner.fit(np.eye(self.n_positions)[x], targets, t=t)
        return self

    def update(
        self,
        x: NDArray[np.int64],
        t: NDArray[np.int64],
        y: NDArray[np.float64],
        drawn: NDArray[np.int64],
    ) -> None:
        """Train on, from the last parameters, on the ``drawn`` rows alone."""
        targets = self._targets(y)[drawn]
        inputs = np.eye(self.n_positions)[x[drawn]]
        self.learner.partial_fit(inputs, targets, t=t[drawn])

    def _targets(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        """The costs scaled by the mean and deviation of them all."""
        self.mean = float(y.mean())
        self.scale = float(y.std()) or 1.0
        return (y - self.mean) / self.scale

    def predict(
        self, x: NDArray[np.int64], t: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """The cost of each position ``x`` at its step ``t``."""
        scaled = self.learner.predict(np.eye(self.n_positions)[x], t=t)
        return self.mean + self.scale * scaled


class ProspectiveController(ParamsMixin):
    r"""Prospective learning with control (PLuC): predict future costs, and plan.

    It learns three things from its own past: where each action leads, what
    each position costs at each step, and the discounted cost of all that
    follows. Then it finds the cheapest sequence of :math:`H` actions by the
    costs it predicts, and takes its first action. It works back from the last
    step over every position, which gives the same answer as trying each
    sequence. :doc:`Its page </algorithms/control>` gives the pseudocode, after
    Bai et al. (2026). Positions, actions and steps are as in
    :class:`prolearn.environments.Foraging`.

    Parameters
    ----------
    estimator : object
        A regressor as :class:`prolearn.prospective.ProspectiveRegressor`
        takes, such as :class:`prolearn.nn.TorchMLPRegressor`. The agent
        trains two copies. :meth:`partial_fit` also needs its ``batch_size``.
    time_features : object, optional
        The features of a step, as in
        :class:`prolearn.prospective.ProspectiveRegressor`. The agent divides
        them by the square root of their number. Without them it sees no time.
    n_positions : int, default=7
        The positions, numbered from 0.
    n_actions : int, default=3
        The actions, numbered from 0.
    planning_horizon : int, default=5
        The steps :math:`H` of a plan.
    discount : float, default=0.9
        The discount :math:`\gamma` per step, from 0 to 1.
    n_first_updates : int, default=2000
        The gradient steps of the first :meth:`partial_fit`, for each model.
    n_step_updates : int, default=10
        The gradient steps of each later :meth:`partial_fit`, for each model.
    random_state : int, optional
        Seeds the steps that :meth:`partial_fit` draws.

    Attributes
    ----------
    map_ : ndarray of shape (n_positions, n_actions)
        The position each action led to when last tried. A pair never tried
        stays put.
    step_cost_ : object
        The trained model of a position's cost at a step.
    cost_to_go_ : object
        The trained model of the discounted cost after a step.
    parameters_ : int
        The number of parameters: the two models' and the map's entries.
    model_bytes_ : int
        The bytes they take.
    n_updates_ : int
        The updates of both models' parameters since they were new.

    References
    ----------
    Bai Y, Acharyya A, De Silva A, et al. (2026). Optimal control of the
    future via prospective learning with control. *Learning for Dynamics and
    Control*, PMLR 331.
    """

    def __init__(
        self,
        estimator: Any,
        time_features: Any = None,
        *,
        n_positions: int = 7,
        n_actions: int = 3,
        planning_horizon: int = 5,
        discount: float = 0.9,
        n_first_updates: int = 2000,
        n_step_updates: int = 10,
        random_state: int | None = None,
    ) -> None:
        self.estimator = estimator
        self.time_features = time_features
        self.n_positions = n_positions
        self.n_actions = n_actions
        self.planning_horizon = planning_horizon
        self.discount = discount
        self.n_first_updates = n_first_updates
        self.n_step_updates = n_step_updates
        self.random_state = random_state

    def fit(
        self, positions: ArrayLike, actions: ArrayLike, costs: ArrayLike
    ) -> ProspectiveController:
        """Learn from everything up to step ``t``, from new parameters.

        Parameters
        ----------
        positions : array-like of shape (t,)
            The position at each step from 1 to ``t``, at least 2 steps.
        actions : array-like of shape (t - 1,)
            The action at each step before ``t``.
        costs : array-like of shape (t,)
            The cost at each step.

        Returns
        -------
        ProspectiveController
            This agent.
        """
        x, a, y, steps = self._check(positions, actions, costs)
        # step: control.learn_step_costs
        step_cost = self._model().fit(x, steps, y)
        # step: control.learn_cost_to_go
        cost_to_go = self._model().fit(x[:-1], steps[:-1], self._costs_after(y))
        # Set only now, so a fit that fails changes nothing here.
        self.map_ = self._learn_map(x, a)
        self.step_cost_, self.cost_to_go_ = step_cost, cost_to_go
        return self

    def partial_fit(
        self, positions: ArrayLike, actions: ArrayLike, costs: ArrayLike
    ) -> ProspectiveController:
        """Learn from everything up to step ``t``, from the last parameters.

        Each gradient step takes one batch of steps, drawn uniformly from all
        so far, for each model. The first call starts from new parameters.

        Parameters
        ----------
        positions : array-like of shape (t,)
            The position at each step from 1, as :meth:`fit` takes them: the
            whole past, not the new steps alone.
        actions : array-like of shape (t - 1,)
            The action at each step before ``t``.
        costs : array-like of shape (t,)
            The cost at each step.

        Returns
        -------
        ProspectiveController
            This agent.
        """
        x, a, y, steps = self._check(positions, actions, costs)
        updates = self.n_step_updates
        if not hasattr(self, "map_"):
            self.step_cost_, self.cost_to_go_ = self._model(), self._model()
            updates = self.n_first_updates
        if not hasattr(self, "_rng"):
            self._rng = np.random.default_rng(self.random_state)
        size = updates * self.estimator.batch_size
        # step: control.learn_step_costs
        self.step_cost_.update(x, steps, y, self._rng.integers(len(x), size=size))
        # step: control.learn_cost_to_go
        drawn = self._rng.integers(len(x) - 1, size=size)
        self.cost_to_go_.update(x[:-1], steps[:-1], self._costs_after(y), drawn)
        self.map_ = self._learn_map(x, a)
        return self

    def _learn_map(
        self, x: NDArray[np.int64], a: NDArray[np.int64]
    ) -> NDArray[np.int64]:
        """Where each position and action led, by the latest try."""
        # step: control.learn_map
        moves = np.tile(np.arange(self.n_positions)[:, None], self.n_actions)
        moves[x[:-1], a] = x[1:]
        return moves

    def _check(
        self, positions: ArrayLike, actions: ArrayLike, costs: ArrayLike
    ) -> tuple[
        NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]
    ]:
        """The checked history, and its steps."""
        x = _whole(positions, "positions", self.n_positions)
        a = _whole(actions, "actions", self.n_actions)
        y = np.asarray(costs, dtype=np.float64)
        if len(x) < 2 or a.shape != (len(x) - 1,) or y.shape != x.shape:
            raise ValueError(
                "fit needs t >= 2 positions, t - 1 actions and t costs, got "
                f"{x.shape}, {a.shape} and {y.shape}"
            )
        if self.planning_horizon < 1:
            raise ValueError(
                f"planning_horizon must be at least 1, got {self.planning_horizon}"
            )
        if not 0 <= self.discount <= 1:
            raise ValueError(f"discount must be from 0 to 1, got {self.discount}")
        return x, a, y, np.arange(1, len(x) + 1)

    def _sum(self, name: str) -> int:
        """The sum of an attribute of the two trained estimators."""
        models = (self.step_cost_, self.cost_to_go_)
        return sum(getattr(model.learner.estimator_, name) for model in models)

    @property
    def parameters_(self) -> int:
        """The number of parameters: the two models' and the map's entries."""
        return self._sum("parameters_") + self.map_.size

    @property
    def model_bytes_(self) -> int:
        """The bytes of the two models and the map."""
        return self._sum("model_bytes_") + self.map_.nbytes

    @property
    def n_updates_(self) -> int:
        """The updates of both models' parameters since they were new."""
        return self._sum("n_updates_")

    def _model(self) -> _CostModel:
        return _CostModel(self.estimator, self.time_features, self.n_positions)

    def _costs_after(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        """The discounted cost after each step but the last, as far as seen."""
        after = np.empty(len(y) - 1)
        total = 0.0
        for s in range(len(y) - 1, 0, -1):
            total = y[s] + self.discount * total
            after[s - 1] = total
        return after

    def action_costs(self, x: int, t: int) -> NDArray[np.float64]:
        """The predicted cost of each action, if the best plan follows it.

        Parameters
        ----------
        x : int
            The position.
        t : int
            The step.

        Returns
        -------
        ndarray of shape (n_actions,)
            The least discounted cost, over the plan and after it, of the plans
            that start with each action.
        """
        if not hasattr(self, "map_"):
            raise RuntimeError("call fit before planning")
        H, cells = self.planning_horizon, np.arange(self.n_positions)
        ahead = np.repeat(np.arange(t + 1, t + H + 1), self.n_positions)
        step_costs = self.step_cost_.predict(np.tile(cells, H), ahead)
        step_costs = step_costs.reshape(H, self.n_positions)
        # step: control.plan
        least = self.cost_to_go_.predict(cells, np.full(self.n_positions, t + H))
        for k in range(H - 1, 0, -1):
            totals = (step_costs[k] + self.discount * least)[self.map_]
            least = totals.min(axis=1)
        return (step_costs[0] + self.discount * least)[self.map_[x]]

    def policy(self, x: int, t: int) -> NDArray[np.float64]:
        """The probability of each action: 1 for the cheapest.

        Parameters
        ----------
        x : int
            The position at step ``t``.
        t : int
            The step.

        Returns
        -------
        ndarray of shape (n_actions,)
            The probabilities.
        """
        # step: control.act
        return np.eye(self.n_actions)[self.action_costs(x, t).argmin()]


def _whole(values: ArrayLike, name: str, n: int) -> NDArray[np.int64]:
    """A row of whole numbers from 0 to ``n - 1``, checked."""
    row = np.asarray(values)
    if row.ndim != 1 or not np.isin(row, np.arange(n)).all():
        raise ValueError(f"{name} must be a row of whole numbers from 0 to {n - 1}")
    return row.astype(np.int64)


class ControlResult(TypedDict):
    """What :func:`control_over_time` returns."""

    checkpoints: list[int]
    prospective_loss: list[float]
    prospective_regret: list[float]
    positions: NDArray[np.int64]
    actions: NDArray[np.int64]
    costs: NDArray[np.float64]


def prospective_loss(
    environment: Foraging, policy: Policy, x: int, t: int, horizon: int = 100
) -> float:
    """What a policy will cost per step.

    The policy runs on from the agent's position without learning. The score
    is its expected cost over the next ``horizon`` steps, over ``horizon``,
    with no discount. Lower is better.

    Parameters
    ----------
    environment : Foraging
        The environment.
    policy : callable
        Maps a position and a step to the probability of each action.
    x : int
        The agent's position at step ``t``.
    t : int
        The step.
    horizon : int, default=100
        The steps ahead that count, at least 1.

    Returns
    -------
    float
        The mean loss per step.
    """
    return environment.policy_cost(policy, x, t, horizon) / horizon


def prospective_regret(
    environment: Foraging, policy: Policy, x: int, t: int, horizon: int = 100
) -> float:
    """How much more a policy will cost per step than the best one.

    It is the :func:`prospective_loss` minus the least possible from the same
    position and step, so it needs an environment whose best policy is known.
    It is never negative.

    Parameters
    ----------
    environment : Foraging
        The environment.
    policy : callable
        Maps a position and a step to the probability of each action.
    x : int
        The agent's position at step ``t``.
    t : int
        The step.
    horizon : int, default=100
        The steps ahead that count, at least 1.

    Returns
    -------
    float
        The mean regret per step.
    """
    loss = prospective_loss(environment, policy, x, t, horizon)
    return _regret(loss, environment, x, t, horizon)


def _regret(loss: float, environment: Foraging, x: int, t: int, horizon: int) -> float:
    """A prospective loss minus the least possible from the same start."""
    # The two sums round differently, so the best policy could fall below 0.
    return max(loss - environment.best_cost(x, t, horizon) / horizon, 0.0)


def control_over_time(
    agent: Agent | None,
    environment: Foraging,
    *,
    n_steps: int = 1000,
    n_warm_up: int = 200,
    checkpoints: Iterable[int] = range(50, 1001, 50),
    horizon: int = 100,
    random_state: int | None = None,
    mode: Literal["online", "batch"] = "batch",
    meter: ResourceMeter | None = None,
    on_checkpoint: Callable[[dict[str, Any]], object] | None = None,
) -> ControlResult:
    """Run an agent in an environment, and score it at each checkpoint.

    It moves at random through the warm-up, and first fits at its last step.
    At every later step it fits on all it has seen, then draws its action from
    its policy. A checkpoint before the warm-up ends scores the random policy.

    Parameters
    ----------
    agent : Agent or None
        The agent, with ``fit(positions, actions, costs)`` and
        ``policy(x, t)``, or ``None`` to move at random throughout.
    environment : Foraging
        The environment.
    n_steps : int, default=1000
        The steps.
    n_warm_up : int, default=200
        The steps of random actions at the start.
    checkpoints : iterable of int, default=range(50, 1001, 50)
        The steps at which the agent is scored.
    horizon : int, default=100
        The steps ahead that the scores count.
    random_state : int, optional
        Seeds the random actions.
    mode : {"online", "batch"}, default="batch"
        Whether each step calls the agent's ``partial_fit``, which goes on
        from its last parameters, or its ``fit``, which starts from new ones.
        Both take the same arguments.
    meter : ResourceMeter, optional
        Meters each fit, and one choice of action at each checkpoint.
    on_checkpoint : callable, optional
        Called after each checkpoint with its record: ``t``, the
        ``prospective_risk``, which is the prospective loss, an
        ``instantaneous_risk`` of ``None``, the ``prospective_regret`` and the
        meter's readings.

    Returns
    -------
    dict
        The ``checkpoints``, the ``prospective_loss`` and
        ``prospective_regret`` at each, and the ``positions``, ``actions`` and
        ``costs`` of the run.
    """
    if n_steps < 1:
        raise ValueError(f"n_steps must be at least 1, got {n_steps}")
    grid = sorted(set(checkpoints))
    if grid and not 1 <= grid[0] <= grid[-1] <= n_steps:
        raise ValueError("checkpoints must be between 1 and n_steps")
    meter = ResourceMeter() if meter is None else meter
    rng = np.random.default_rng(random_state)
    uniform = np.full(environment.n_actions, 1 / environment.n_actions)

    def at_random(x: int, t: int) -> NDArray[np.float64]:
        return uniform

    x = [environment.start]
    y = [environment.cost(environment.start, 1)]
    a: list[int] = []
    losses = []
    regrets = []
    updates = 0
    for t in range(1, n_steps + 1):
        policy: Policy = at_random
        # It fits at the warm-up's last step whether or not that is scored, so
        # that the checkpoints never change what the agent learns.
        if agent is not None and t >= n_warm_up:
            data = np.array(x), np.array(a, dtype=np.int64), np.array(y)
            # An agent without partial_fit learns in batch alone.
            learn = getattr(agent, "partial_fit" if mode == "online" else "fit")
            before = updates if mode == "online" else 0
            with meter.measure("learn"):
                learn(*data)
                updates = _count(agent, "n_updates_") or 0
                if hasattr(agent, "n_updates_"):
                    meter.add_updates(updates - before)
            _declare_flops(meter, agent)
            policy = agent.policy
        if t in grid:
            loss = prospective_loss(environment, policy, x[-1], t, horizon)
            losses.append(loss)
            regrets.append(_regret(loss, environment, x[-1], t, horizon))
            if on_checkpoint is not None:
                with meter.measure("decide", n_samples=1):
                    policy(x[-1], t)
                record = {
                    "t": t,
                    "prospective_risk": loss,
                    "instantaneous_risk": None,
                    "prospective_regret": regrets[-1],
                    **meter.snapshot(agent),
                }
                on_checkpoint(record)
        if t == n_steps:
            break
        # step: control.warm_up
        chances = policy(x[-1], t) if t > n_warm_up else uniform
        chances = check_chances(chances)
        a.append(int(rng.choice(environment.n_actions, p=chances)))
        x.append(environment.move(x[-1], a[-1]))
        y.append(environment.cost(x[-1], t + 1))
    return {
        "checkpoints": grid,
        "prospective_loss": losses,
        "prospective_regret": regrets,
        "positions": np.array(x),
        "actions": np.array(a, dtype=np.int64),
        "costs": np.array(y),
    }

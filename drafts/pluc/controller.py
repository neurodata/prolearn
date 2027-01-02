"""Draft: an agent that plans its next actions by predicting their costs.

Unfinished. See README.md in this folder.
"""

from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from prolearn._params import ParamsMixin
from prolearn.prospective import ProspectiveRegressor

__all__ = ["ProspectiveController"]


class _ScaledRegressor:
    """A prospective regressor trained on targets of mean 0 and variance 1.

    The networks' step sizes suit such targets, and the sum of many steps'
    costs is far from one.
    """

    def __init__(self, learner: ProspectiveRegressor) -> None:
        self.learner = learner

    def fit(self, X: NDArray[np.float64], y: NDArray[np.float64], t: NDArray) -> None:
        # The networks hold out the latest steps, so they take rows by step.
        order = np.argsort(t, kind="stable")
        self.mean = float(y.mean())
        self.scale = float(y.std()) or 1.0
        self.learner.fit(X[order], (y[order] - self.mean) / self.scale, t=t[order])

    def predict(self, X: NDArray[np.float64], t: NDArray) -> NDArray[np.float64]:
        return self.mean + self.scale * self.learner.predict(X, t=t)


class ProspectiveController(ParamsMixin):
    r"""An agent that predicts the cost of action sequences, and plans with it.

    It is given no model of the environment, and learns none. One regressor
    predicts the cost :math:`\Delta` steps ahead, for :math:`\Delta` up to the
    planning horizon :math:`H`, from the position now and the
    :math:`\Delta` actions until then. A second predicts the discounted cost
    after step :math:`H`. It scores all :math:`D_a^H` action sequences.

    Parameters
    ----------
    estimator : object
        A regressor as :class:`prolearn.prospective.ProspectiveRegressor`
        takes, such as :class:`prolearn.nn.TorchMLPRegressor`. :meth:`fit`
        trains two new copies.
    time_features : object, optional
        The features of a step, as in
        :class:`prolearn.prospective.ProspectiveRegressor`. Without them the
        agent sees no time.
    n_positions : int, default=7
        The positions, numbered from 0.
    n_actions : int, default=3
        The actions, numbered from 0.
    planning_horizon : int, default=5
        The steps :math:`H` whose costs are predicted one by one.
    discount : float, default=0.9
        The discount :math:`\gamma` per step.

    Attributes
    ----------
    step_cost_ : object
        The trained predictor of each step's cost.
    cost_to_go_ : object
        The trained predictor of the discounted cost after step :math:`H`.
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
    ) -> None:
        self.estimator = estimator
        self.time_features = time_features
        self.n_positions = n_positions
        self.n_actions = n_actions
        self.planning_horizon = planning_horizon
        self.discount = discount

    def _inputs(
        self, x: NDArray[np.int64], actions: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """One-hot positions and actions. An action of -1 is all zeros."""
        cells = np.eye(self.n_positions)[x]
        moves = np.vstack([np.eye(self.n_actions), np.zeros(self.n_actions)])[actions]
        return np.hstack([cells, moves.reshape(len(x), -1)])

    def _step_cost_rows(
        self, x: NDArray[np.int64], a: NDArray[np.int64], y: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
        """The step-cost predictor's inputs, targets and predicted steps."""
        H, t = self.planning_horizon, len(x)
        X, targets, steps = [], [], []
        for ahead in range(1, H + 1):
            s = np.arange(1, t - ahead + 1)
            taken = np.full((len(s), H), -1)
            for k in range(ahead):
                taken[:, k] = a[s - 1 + k]
            X.append(
                np.column_stack(
                    [self._inputs(x[s - 1], taken), np.full(len(s), float(ahead))]
                )
            )
            targets.append(y[s - 1 + ahead])
            steps.append(s + ahead)
        return np.vstack(X), np.concatenate(targets), np.concatenate(steps)

    def _cost_to_go_rows(
        self, x: NDArray[np.int64], a: NDArray[np.int64], y: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
        """The cost-to-go predictor's inputs, targets and planning ends."""
        H, t = self.planning_horizon, len(x)
        # ahead[j] is the discounted cost of the steps from j + 1 to t.
        ahead = np.zeros(t + 1)
        for j in range(t - 1, -1, -1):
            ahead[j] = y[j] + self.discount * ahead[j + 1]
        s = np.arange(1, t - H)
        taken = np.stack([a[s - 1 + k] for k in range(H)], axis=1)
        return self._inputs(x[s - 1], taken), ahead[s + H], s + H

    def fit(
        self, positions: ArrayLike, actions: ArrayLike, costs: ArrayLike
    ) -> ProspectiveController:
        """Train both predictors on everything up to step ``t``.

        Parameters
        ----------
        positions : array-like of shape (t,)
            The position at each step from 1 to ``t``.
        actions : array-like of shape (t - 1,)
            The action at each step before ``t``.
        costs : array-like of shape (t,)
            The cost at each step.

        Returns
        -------
        ProspectiveController
            This agent.
        """
        x = np.asarray(positions, dtype=np.int64)
        a = np.asarray(actions, dtype=np.int64)
        y = np.asarray(costs, dtype=np.float64)
        if y.shape != x.shape or a.shape != (len(x) - 1,):
            raise ValueError("t steps need t positions, t - 1 actions and t costs")
        if len(x) < self.planning_horizon + 2:
            raise ValueError("fit needs at least planning_horizon + 2 steps")
        # step: control.learn_step_costs
        step_cost = self._regressor()
        step_cost.fit(*self._step_cost_rows(x, a, y))
        # step: control.learn_cost_to_go
        cost_to_go = self._regressor()
        cost_to_go.fit(*self._cost_to_go_rows(x, a, y))
        self.step_cost_, self.cost_to_go_ = step_cost, cost_to_go
        return self

    def _regressor(self) -> _ScaledRegressor:
        return _ScaledRegressor(
            ProspectiveRegressor(self.estimator, self.time_features)
        )

    def sequences(self) -> NDArray[np.int64]:
        """Every action sequence of the planning horizon, in a fixed order."""
        choices = range(self.n_actions)
        return np.array(list(product(choices, repeat=self.planning_horizon)))

    def sequence_costs(self, x: int, t: int) -> NDArray[np.float64]:
        """The predicted discounted cost of each of :meth:`sequences`.

        Parameters
        ----------
        x : int
            The position at step ``t``.
        t : int
            The step the sequence starts at.

        Returns
        -------
        ndarray of shape (n_actions ** planning_horizon,)
            One cost per sequence.
        """
        if not hasattr(self, "step_cost_"):
            raise RuntimeError("call fit before planning")
        # step: control.plan
        H, D = self.planning_horizon, self.n_actions
        plans = self.sequences()
        # Sequences that share their first actions share those steps' costs, so
        # each prefix is predicted once.
        rows, steps = [], []
        for ahead in range(1, H + 1):
            prefixes = plans[:: D ** (H - ahead)].copy()
            prefixes[:, ahead:] = -1
            inputs = self._inputs(np.full(len(prefixes), x), prefixes)
            rows.append(np.column_stack([inputs, np.full(len(inputs), float(ahead))]))
            steps.append(np.full(len(inputs), t + ahead))
        predicted = self.step_cost_.predict(np.vstack(rows), np.concatenate(steps))
        total = np.zeros(len(plans))
        start = 0
        for ahead in range(1, H + 1):
            part = predicted[start : start + D**ahead]
            total += self.discount ** (ahead - 1) * np.repeat(part, D ** (H - ahead))
            start += D**ahead
        beyond = self.cost_to_go_.predict(
            self._inputs(np.full(len(plans), x), plans), np.full(len(plans), t + H)
        )
        return total + self.discount**H * beyond

    def policy(self, x: int, t: int) -> NDArray[np.float64]:
        """The probability of each action: 1 for the cheapest plan's first.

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
        best = self.sequences()[np.argmin(self.sequence_costs(x, t))]
        return np.eye(self.n_actions)[best[0]]

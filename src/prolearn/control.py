"""Prospective learning with control: run an agent that acts, and score it.

:func:`control_over_time` runs any :class:`Agent` in an environment, and
scores it at checkpoints by :func:`prospective_loss`, which needs no best
policy. Where the best policy is known, :func:`prospective_regret` compares
with it.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Protocol, TypedDict

import numpy as np
from numpy.typing import NDArray

from prolearn.environments import Foraging, Policy, check_chances

__all__ = ["Agent", "control_over_time", "prospective_loss", "prospective_regret"]


class Agent(Protocol):
    """What :func:`control_over_time` needs of an agent."""

    def fit(
        self,
        positions: NDArray[np.int64],
        actions: NDArray[np.int64],
        costs: NDArray[np.float64],
    ) -> Any:
        """Learn from everything up to step ``t``.

        Each call passes the whole past, so an agent that learns online can
        read its last entries alone.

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
    rng = np.random.default_rng(random_state)
    uniform = np.full(environment.n_actions, 1 / environment.n_actions)

    def at_random(x: int, t: int) -> NDArray[np.float64]:
        return uniform

    x = [environment.start]
    y = [environment.cost(environment.start, 1)]
    a: list[int] = []
    losses = []
    regrets = []
    for t in range(1, n_steps + 1):
        policy: Policy = at_random
        # It fits at the warm-up's last step whether or not that is scored, so
        # that the checkpoints never change what the agent learns.
        if agent is not None and t >= n_warm_up:
            agent.fit(np.array(x), np.array(a, dtype=np.int64), np.array(y))
            policy = agent.policy
        if t in grid:
            loss = prospective_loss(environment, policy, x[-1], t, horizon)
            losses.append(loss)
            regrets.append(_regret(loss, environment, x[-1], t, horizon))
        if t == n_steps:
            break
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

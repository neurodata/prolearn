"""Environments an agent acts in, with the best any policy can do in each.

An agent at position :math:`x_s` takes action :math:`a_s` at step :math:`s`,
moves to :math:`x_{s+1}`, and pays the cost :math:`y_{s+1}` there. A cost is a
negative reward.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from prolearn._params import ParamsMixin

__all__ = ["Foraging"]

# An agent's probability of each action, at a position and a step.
Policy = Callable[[int, int], NDArray[np.float64]]


class Foraging(ParamsMixin):
    r"""Two patches of food in a row of cells, active in turn.

    The patches take turns of ``window`` steps, the first from step 1. The
    active patch gives reward ``reward * decay**k`` at :math:`k` steps into its
    turn, and every other cell gives none. So the best moves depend on the
    step as well as the position: an agent must leave a patch before the other
    one starts. This is the foraging task of Bai et al. (2026).

    Parameters
    ----------
    n_cells : int, default=7
        The cells in the row, numbered from 0.
    patches : tuple of (int, int), default=(1, 5)
        The cells of the two patches.
    window : int, default=10
        The steps each patch stays active.
    reward : float, default=10.0
        The reward at a turn's first step.
    decay : float, default=0.6
        What the reward is multiplied by at each later step of the turn.
    start : int, default=1
        The agent's cell at step 1.

    Attributes
    ----------
    n_actions : int
        The actions: 0 moves left, 1 stays and 2 moves right.
    period : int
        The steps after which the task repeats.

    References
    ----------
    Bai Y, Acharyya A, De Silva A, et al. (2026). Optimal control of the
    future via prospective learning with control. *Learning for Dynamics and
    Control*, PMLR 331.
    """

    n_actions = 3

    def __init__(
        self,
        n_cells: int = 7,
        patches: tuple[int, int] = (1, 5),
        window: int = 10,
        reward: float = 10.0,
        decay: float = 0.6,
        start: int = 1,
    ) -> None:
        self.n_cells = n_cells
        self.patches = patches
        self.window = window
        self.reward = reward
        self.decay = decay
        self.start = start

    @property
    def period(self) -> int:
        """The steps after which the task repeats."""
        return 2 * self.window

    def move(self, x: int, action: int) -> int:
        """The cell an action leads to. A move past either end stays there."""
        if action not in range(self.n_actions):
            raise ValueError(f"action must be 0, 1 or 2, got {action}")
        return int(min(max(x + action - 1, 0), self.n_cells - 1))

    def check_chances(self, chances: ArrayLike) -> NDArray[np.float64]:
        """A policy's probabilities, checked and scaled to sum to exactly 1.

        They may miss 1 by 1e-5, as a sum in single precision does.
        """
        p = np.asarray(chances, dtype=np.float64)
        if p.shape != (self.n_actions,) or not (
            (p >= 0).all() and abs(p.sum() - 1) <= 1e-5
        ):
            raise ValueError(
                f"a policy must return {self.n_actions} probabilities that sum"
                f" to 1, got {chances}"
            )
        return p / p.sum()

    def cost(self, x: int, t: int) -> float:
        """The cost of being in cell ``x`` at step ``t``."""
        if t < 1:
            raise ValueError(f"steps start at 1, got {t}")
        turn, into = divmod((t - 1) % self.period, self.window)
        return -self.reward * self.decay**into if x == self.patches[turn] else 0.0

    def best_cost(self, x: int, t: int, horizon: int) -> float:
        """The least total cost over the next ``horizon`` steps, by any policy.

        Exact, by dynamic programming back from step ``t + horizon``.

        Parameters
        ----------
        x : int
            The cell at step ``t``.
        t : int
            The step the policy starts from.
        horizon : int
            The steps it runs for.

        Returns
        -------
        float
            The sum of the costs at steps ``t + 1`` to ``t + horizon``.
        """
        return float(self._least(t, horizon)[x])

    def best_action(self, x: int, t: int, horizon: int) -> int:
        """The first action of a policy that reaches :meth:`best_cost`.

        Parameters
        ----------
        x, t, horizon : int
            As in :meth:`best_cost`.

        Returns
        -------
        int
            The action, the lowest-numbered one on ties.
        """
        if horizon < 1:
            raise ValueError(f"horizon must be at least 1, got {horizon}")
        after = self._least(t + 1, horizon - 1)
        arrive = np.array(
            [
                self.cost(cell, t + 1) + after[cell]
                for cell in (self.move(x, a) for a in range(self.n_actions))
            ]
        )
        # Equal sums added in another order differ by a rounding error.
        error = 1e-14 * horizon * abs(self.reward)
        return int(np.argmax(arrive <= arrive.min() + error))

    def _least(self, t: int, horizon: int) -> NDArray[np.float64]:
        """From each cell at step ``t``, the least cost of the next steps."""
        cells = range(self.n_cells)
        ahead = np.zeros(self.n_cells)
        for s in range(t + horizon, t, -1):
            arrive = ahead + [self.cost(cell, s) for cell in cells]
            ahead = np.array(
                [
                    min(arrive[self.move(cell, a)] for a in range(self.n_actions))
                    for cell in cells
                ]
            )
        return ahead

    def policy_cost(self, policy: Policy, x: int, t: int, horizon: int) -> float:
        """A policy's expected total cost over the next ``horizon`` steps.

        Exact: it follows the probability of each cell, so a policy that draws
        its actions needs no sampling.

        Parameters
        ----------
        policy : callable
            Maps a cell and a step to the probability of each action.
        x, t, horizon : int
            As in :meth:`best_cost`.

        Returns
        -------
        float
            The expected sum of the costs at steps ``t + 1`` to ``t + horizon``.
        """
        at = np.zeros(self.n_cells)
        at[x] = 1.0
        total = 0.0
        for s in range(t, t + horizon):
            arrive = np.zeros(self.n_cells)
            for cell in np.flatnonzero(at):
                chances = self.check_chances(policy(int(cell), s))
                for a, p in enumerate(chances):
                    arrive[self.move(int(cell), a)] += at[cell] * p
            at = arrive
            total += sum(at[c] * self.cost(int(c), s + 1) for c in np.flatnonzero(at))
        return float(total)

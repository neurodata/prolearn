"""Weights over future offsets.

Prospective risk at step :math:`t` weights the expected cost at each later
step :math:`t + \\Delta` by :math:`w_\\Delta`, for :math:`\\Delta = 1, \\ldots, H`.
The weights are nonnegative, nonincreasing and sum to 1.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["UniformWeights"]


class UniformWeights:
    r"""Equal weight on each offset up to a horizon.

    :math:`w_\Delta = 1 / H` for :math:`\Delta = 1, \ldots, H`.

    Parameters
    ----------
    horizon : int
        The horizon :math:`H`, the largest offset weighted.
    """

    def __init__(self, horizon: int) -> None:
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError(f"horizon must be an integer >= 1, not {horizon!r}")
        self.horizon = horizon

    def to_array(self) -> NDArray[np.float64]:
        """Return the weights.

        Returns
        -------
        ndarray of shape (horizon,)
            :math:`w_1, \\ldots, w_H`.
        """
        return np.full(self.horizon, 1 / self.horizon)

    def __repr__(self) -> str:
        """Show the horizon."""
        return f"UniformWeights(horizon={self.horizon})"

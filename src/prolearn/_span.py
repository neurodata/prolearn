"""Checks for the span of steps a learner has seen."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def check_span(span: Any, steps: NDArray[Any]) -> NDArray[np.float64]:
    """The span as an array of its two ends, checked to cover the steps.

    Parameters
    ----------
    span : tuple of (int, int)
        The first and last step seen.
    steps : ndarray
        The steps of the samples, which the span must cover.

    Returns
    -------
    ndarray of shape (2,)
        The span's first and last step, as floats.

    Raises
    ------
    ValueError
        If the span is not two finite steps, first no later than last, that
        cover ``steps``.
    """
    ends = np.asarray(span, dtype=np.float64)
    if ends.shape != (2,) or not np.all(np.isfinite(ends)) or ends[0] > ends[1]:
        raise ValueError(f"span must be (first, last) with first <= last: {span!r}")
    if steps.size and (steps.min() < ends[0] or steps.max() > ends[1]):
        raise ValueError(f"span {span!r} must cover every step in t")
    return ends

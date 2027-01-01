"""The code that the HGB and YDF boosted-tree learners share."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from prolearn._params import ParamsMixin


class BoostedTreesMixin(ParamsMixin):
    """A boosted-tree learner's shared part. A subclass supplies ``_size``."""

    classes_: NDArray[Any]

    @staticmethod
    def _features(X: ArrayLike, phi: ArrayLike | None) -> NDArray[np.float64]:
        """The inputs, with the time features as more columns."""
        inputs = np.asarray(X, dtype=np.float64)
        if inputs.ndim != 2:
            raise ValueError("X must be two-dimensional")
        if phi is None:
            return inputs
        time = np.asarray(phi, dtype=np.float64)
        if time.ndim != 2 or time.shape[0] != inputs.shape[0]:
            raise ValueError("phi must have one row per row of X")
        return np.hstack([inputs, time])

    def _set_flops(self, count: Callable[[], float], exact: bool) -> None:
        self._count = count
        self._counted: float | None = None
        self.flops_status_ = "measured" if exact else "estimated"

    @property
    def flops_(self) -> float:
        """The FLOPs of the last call, counted on first read."""
        if getattr(self, "_counted", None) is None and not hasattr(self, "_count"):
            raise AttributeError("flops_ is set by the first call")
        if self._counted is None:
            self._counted = float(self._count())
        return self._counted

    def _size(self) -> tuple[int, int]:
        """The learned numbers prediction reads, and their bytes."""
        raise NotImplementedError

    @property
    def parameters_(self) -> int:
        """The learned numbers prediction reads, set by :meth:`fit`."""
        return self._size()[0]

    @property
    def model_bytes_(self) -> int:
        """The bytes of what prediction reads, set by :meth:`fit`."""
        return self._size()[1]

    def _constant_proba(self, n: int, only: Any) -> NDArray[np.float64]:
        """Predict ``only``, the one label seen, or else every class equally."""
        self._set_flops(lambda: 0.0, exact=True)
        if only is not None:
            proba = (self.classes_ == only)[None, :].repeat(n, axis=0)
            return proba.astype(np.float64)
        return np.full((n, self.classes_.size), 1.0 / self.classes_.size)

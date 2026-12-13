"""A model that keeps the stream's history and labels two classes.

:class:`prolearn_worker.forecast.ForecasterModel` and the Astra worker's model
share how :meth:`HistoryModel.fit` and :meth:`HistoryModel.partial_fit` check
their samples and start or extend the history. This module needs only NumPy.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

__all__ = ["HistoryModel"]


class HistoryModel:
    """Keeps the history of samples, one label of two classes each.

    A subclass sets ``classes``, ``history_X``, ``history_y``,
    ``history_t`` and ``_fitted`` in its ``__init__``, and adds samples to
    the history in :meth:`_extend`.
    """

    #: The error :meth:`fit` raises when the classes are not two.
    two_classes_message: ClassVar[str] = "a model needs exactly two classes"
    #: The dtype of ``history_y``.
    history_dtype: ClassVar[Any] = np.float64

    classes: NDArray[Any]
    history_X: NDArray[np.float64]
    history_y: NDArray[Any]
    history_t: NDArray[np.int64]
    _fitted: bool

    def _check(self, X: Any, t: Any) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        inputs = np.asarray(X, dtype=np.float64)
        steps = np.asarray(t, dtype=np.int64)
        if inputs.ndim != 2 or steps.shape != (inputs.shape[0],):
            raise ValueError("X must be two-dimensional, with one step per row")
        return inputs, steps

    def fit(self, X: Any, y: Any, t: Any, classes: Any = None) -> None:
        """Keep these samples as the history, in place of any before."""
        inputs, steps = self._check(X, t)
        self.classes = np.unique(np.asarray(y if classes is None else classes))
        if self.classes.size != 2:
            raise ValueError(self.two_classes_message)
        self.history_X = inputs[:0]
        self.history_y = np.zeros(0, dtype=self.history_dtype)
        self.history_t = steps[:0]
        self._fitted = True
        self._extend(inputs, y, steps)

    def partial_fit(self, X: Any, y: Any, t: Any, classes: Any = None) -> None:
        """Add these samples to the history."""
        inputs, steps = self._check(X, t)
        if not self._fitted:
            self.fit(inputs, y, steps, classes)
            return
        self._extend(inputs, y, steps)

    def _extend(self, inputs: NDArray[np.float64], y: Any, steps: Any) -> None:
        """Add samples to the history."""
        raise NotImplementedError

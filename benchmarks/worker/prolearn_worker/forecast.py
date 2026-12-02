"""A forecaster as a classifier, reading the history at each checkpoint.

A pretrained forecaster trains on nothing, and a trained forecaster fits its
weights to the history from new initial weights each time the history
changes. At each fit it keeps the stream's history: the label series
:math:`y_1, \\ldots, y_t` and the inputs :math:`x_1, \\ldots, x_t` as past
covariates. To predict, it splits the rows it is given into continuations,
one wherever the step fails to increase. For each continuation, the inputs of
its steps are known future covariates, and it forecasts their labels. Steps
between the history's last and a continuation's first have no known inputs,
so they enter as missing.

A forecast becomes a class in one way for every forecaster: the point
forecast, clipped to the interval from 0 to 1, is the probability of the
second class, and a sample is predicted that class when it exceeds one half.
With no history, every forecast is one half.

A baseline subclasses :class:`ForecasterModel` and implements
:meth:`ForecasterModel.forecast`, and a trained one also
:meth:`ForecasterModel.train`. This module needs only NumPy.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["ForecasterModel", "split_continuations"]


def split_continuations(t: NDArray[np.int64]) -> list[NDArray[np.int64]]:
    """Split rows into continuations, one wherever the step fails to increase.

    Parameters
    ----------
    t : ndarray of shape (n_samples,)
        The step of each row.

    Returns
    -------
    list of ndarray
        The row indices of each continuation, in order.
    """
    steps = np.asarray(t, dtype=np.int64)
    if steps.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(steps) <= 0) + 1
    return np.split(np.arange(steps.size), breaks)


class ForecasterModel:
    """A forecaster that reads the history, and may train on it.

    Each step of the stream holds one sample. :meth:`fit` keeps the history,
    and :meth:`partial_fit` adds to it. Each then calls :meth:`train`, which
    a pretrained forecaster leaves as it is, so its weights never change.

    Attributes
    ----------
    n_updates : int
        The parameter updates of the last training: 0 for a pretrained
        forecaster.
    n_iter : int
        The epochs of the last training: 0 for a pretrained forecaster.
    """

    n_updates = 0
    n_iter = 0

    def __init__(self) -> None:
        self._last_flops = 0.0
        self._fitted = False
        self.classes: NDArray[Any] = np.arange(2)
        self.history_X = np.zeros((0, 0))
        self.history_y = np.zeros(0)
        self.history_t = np.zeros(0, dtype=np.int64)

    def forecast(
        self,
        y: NDArray[np.float64],
        X: NDArray[np.float64],
        futures: list[NDArray[np.float64]],
    ) -> tuple[list[NDArray[np.float64]], float]:
        """Forecast the label series over each future, from the history.

        Parameters
        ----------
        y : ndarray of shape (n_steps,)
            The label series, one value per step, at least one step long.
        X : ndarray of shape (n_steps, n_features)
            The past covariates.
        futures : list of ndarray of shape (horizon, n_features)
            The known future covariates of each continuation, from the step
            after the history's last. A step with no known inputs is NaN.

        Returns
        -------
        forecasts : list of ndarray of shape (horizon,)
            The point forecast of each future.
        flops : float
            The FLOPs the forecasts took, from a profile of the model.
        """
        raise NotImplementedError

    def train(self, y: NDArray[np.float64], X: NDArray[np.float64]) -> float:
        """Fit the weights to the history, from new initial weights.

        A pretrained forecaster keeps its weights, as this default does. A
        trained forecaster overrides it.

        Parameters
        ----------
        y : ndarray of shape (n_steps,)
            The label series, one value per step, at least one step long.
        X : ndarray of shape (n_steps, n_features)
            The inputs of the same steps.

        Returns
        -------
        float
            The FLOPs the training took: 0 for a pretrained forecaster.
        """
        return 0.0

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
            raise ValueError("a forecaster needs exactly two classes")
        self.history_X = inputs[:0]
        self.history_y = np.zeros(0)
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
        labels = np.asarray(y)
        if not np.all(np.isin(labels, self.classes)):
            raise ValueError("y has a label outside classes")
        X = np.concatenate([self.history_X.reshape(-1, inputs.shape[1]), inputs])
        t = np.concatenate([self.history_t, steps])
        if t.size and not np.array_equal(t, np.arange(1, t.size + 1)):
            raise ValueError("the history must hold one sample at each step from 1")
        # step: forecaster.perceive
        value = (labels == self.classes[1]).astype(np.float64)
        self.history_X = X
        self.history_y = np.concatenate([self.history_y, value])
        self.history_t = t
        # step: forecaster.train
        self._last_flops = self.train(self.history_y, self.history_X) if t.size else 0.0

    def _probability(self, X: Any, t: Any) -> NDArray[np.float64]:
        """The probability of the second class for each row."""
        inputs, steps = self._check(X, t)
        p = np.full(steps.size, 0.5)
        self._last_flops = 0.0
        if self.history_t.size == 0 or steps.size == 0:
            return p
        last = int(self.history_t[-1])
        # step: forecaster.split
        runs = split_continuations(steps)
        futures = []
        for rows in runs:
            offsets = steps[rows] - last
            if offsets[0] < 1:
                raise ValueError("a continuation starts within the history")
            future = np.full((int(offsets[-1]), inputs.shape[1]), np.nan)
            future[offsets - 1] = inputs[rows]
            futures.append(future)
        # step: forecaster.forecast
        forecasts, self._last_flops = self.forecast(
            self.history_y, self.history_X, futures
        )
        # step: forecaster.predict
        for rows, forecast in zip(runs, forecasts, strict=True):
            p[rows] = np.clip(forecast[steps[rows] - last - 1], 0.0, 1.0)
        return p

    def predict_proba(self, X: Any, t: Any) -> NDArray[np.float64]:
        """Return the probability of each class, in the order of the classes."""
        p = self._probability(X, t)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any, t: Any) -> NDArray[Any]:
        """Return the second class where its probability exceeds one half."""
        return np.where(self._probability(X, t) > 0.5, self.classes[1], self.classes[0])

    def count_flops(self, call: str, **arrays: Any) -> float:
        """Return the FLOPs of the last call: a fit's are its training's."""
        return self._last_flops

    def state_bytes(self) -> int:
        """Return the size of the history.

        A baseline adds the size of its weights, which stay fixed, so its
        state counts what a learner's pickle would.
        """
        return self.history_X.nbytes + self.history_y.nbytes + self.history_t.nbytes

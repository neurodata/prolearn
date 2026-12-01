"""Streaming baselines from other libraries, behind the learners' interface.

:class:`ARFClassifier` wraps River's adaptive random forest (Gomes et al.,
Machine Learning 2017). It takes time features beside the inputs, as the
learners in :mod:`prolearn.nn` and :mod:`prolearn.ensemble` do, so
:class:`prolearn.prospective.ProspectiveClassifier` and
:func:`prolearn.model_selection.evaluate_over_time` run it unchanged. River
installs with the ``benchmarks`` extra: ``pip install prolearn[benchmarks]``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from prolearn import _arf_flops

__all__ = ["ARFClassifier"]


def _import_river_forest() -> Any:
    try:
        from river import forest
    except ImportError as error:  # pragma: no cover - depends on the install
        raise ImportError(
            "ARFClassifier needs River: pip install prolearn[benchmarks]"
        ) from error
    return forest


class ARFClassifier:
    """An adaptive random forest that learns one sample at a time.

    Each call to :meth:`partial_fit` passes its samples, in order, to River's
    ``forest.ARFClassifier``, each once. Each tree takes a sample with a
    weight drawn from Poisson(``lambda_value``), and splits a leaf after
    ``grace_period`` samples when a Hoeffding bound allows. A tree whose
    errors drift, by ADWIN, is replaced by a background tree. Predictions
    are the trees' vote, weighted by each tree's accuracy. The trees read the
    inputs and the time features as they are.

    Parameters
    ----------
    n_models : int, default=100
        The number of trees. River's default is 10.
    max_features : {"sqrt", "log2"}, int or float, default="sqrt"
        The features each split considers, as in River.
    lambda_value : int, default=6
        The mean of the Poisson weight each tree gives a sample, as in River.
    grace_period : int, default=50
        The samples a leaf takes between split attempts, as in River.
    random_state : int or None, default=None
        River's ``seed``.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        The class labels.
    n_features_in_ : int
        The number of input columns.
    n_time_features_ : int
        The number of time features.
    n_updates_ : int
        The samples learned: one update per sample.
    flops_ : float
        The estimated FLOPs of the last :meth:`partial_fit` or
        :meth:`predict_proba`, counted when first read.
    flops_status_ : {"estimated"}
        The label of ``flops_``.

    Notes
    -----
    The FLOPs follow River 0.27.0's source, from each tree's node snapshot
    after the call. They count each tree's paths, its leaves' naive Bayes
    work and statistics, its split checks, its background tree, both ADWINs,
    the accuracy metric, the Poisson draws and the weighted vote. The count
    is read after the call, so its time stays out of the call's.
    """

    def __init__(
        self,
        *,
        n_models: int = 100,
        max_features: str | int | float = "sqrt",
        lambda_value: int = 6,
        grace_period: int = 50,
        random_state: int | None = None,
    ) -> None:
        self.n_models = n_models
        self.max_features = max_features
        self.lambda_value = lambda_value
        self.grace_period = grace_period
        self.random_state = random_state

    def _set_flops(self, count: Callable[[], float]) -> None:
        self._count = count
        self._counted: float | None = None
        self.flops_status_ = "estimated"

    def __getstate__(self) -> dict[str, Any]:
        """Pickle the model with its FLOP count, not the pending counter.

        The counter holds the trees from before the call until it is read.
        Counting first keeps them out of the pickle, so ``state_bytes``
        measures the model, and the copy keeps ``flops_``.
        """
        if hasattr(self, "_count"):
            _ = self.flops_
        return self.__dict__.copy()

    @property
    def flops_(self) -> float:
        """The estimated FLOPs of the last call, counted on first read."""
        if hasattr(self, "_count"):
            self._counted = float(self._count())
            del self._count
        counted = getattr(self, "_counted", None)
        if counted is None:
            raise AttributeError("flops_ is set by the first call")
        return counted

    def _check(
        self, X: ArrayLike, phi: ArrayLike | None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        inputs = np.asarray(X, dtype=np.float64)
        if inputs.ndim != 2:
            raise ValueError("X must be two-dimensional")
        if phi is None:
            time = np.empty((inputs.shape[0], 0), dtype=np.float64)
        else:
            time = np.asarray(phi, dtype=np.float64)
        if time.ndim != 2 or time.shape[0] != inputs.shape[0]:
            raise ValueError("phi must have one row per row of X")
        return inputs, time

    def _rows(
        self, inputs: NDArray[np.float64], time: NDArray[np.float64]
    ) -> list[dict[str, float]]:
        """Each sample as River's dict of named features."""
        if inputs.shape[1] != self.n_features_in_:
            raise ValueError(f"X must have {self.n_features_in_} columns")
        if time.shape[1] != self.n_time_features_:
            raise ValueError(f"phi must have {self.n_time_features_} columns")
        values = np.hstack([inputs, time]).tolist()
        return [dict(zip(self._names, row, strict=True)) for row in values]

    def partial_fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        phi: ArrayLike | None = None,
        classes: ArrayLike | None = None,
    ) -> ARFClassifier:
        """Learn each sample once, in order.

        With no samples, the call only sets up the model, which then
        predicts each class with equal probability.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        y : array-like of shape (n_samples,)
            The labels.
        phi : array-like of shape (n_samples, n_time_features), optional
            The time features of each sample.
        classes : array-like of shape (n_classes,), optional
            Every label. Required on the first call.

        Returns
        -------
        ARFClassifier
            This model.
        """
        inputs, time = self._check(X, phi)
        labels = np.asarray(y)
        if labels.shape != (inputs.shape[0],):
            raise ValueError("y must have one label per row of X")
        if not hasattr(self, "classes_"):
            if classes is None:
                raise ValueError("classes must be given on the first call")
            forest = _import_river_forest()
            self.classes_ = np.unique(classes)
            self.n_features_in_ = inputs.shape[1]
            self.n_time_features_ = time.shape[1]
            self._names = [f"x{j}" for j in range(self.n_features_in_)] + [
                f"phi{j}" for j in range(self.n_time_features_)
            ]
            self._forest = forest.ARFClassifier(
                n_models=self.n_models,
                max_features=self.max_features,
                lambda_value=self.lambda_value,
                grace_period=self.grace_period,
                seed=self.random_state,
            )
            self.n_updates_ = 0
        index = np.searchsorted(self.classes_, labels)
        if np.any(index >= self.classes_.size) or np.any(
            self.classes_[np.minimum(index, self.classes_.size - 1)] != labels
        ):
            raise ValueError("y has a label outside classes_")
        forest = self._forest
        start = _arf_flops.before(forest)
        n, n_classes = inputs.shape[0], self.classes_.size
        for row, label in zip(self._rows(inputs, time), index.tolist(), strict=True):
            forest.learn_one(row, label)
            self.n_updates_ += 1
        self._set_flops(lambda: _arf_flops.learn_flops(forest, start, n, n_classes))
        return self

    def predict_proba(
        self, X: ArrayLike, *, phi: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        """Return the predicted probability of each class.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        phi : array-like of shape (n_samples, n_time_features), optional
            The time features of each sample.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            The probabilities, in the order of ``classes_``. A forest that
            has learned nothing gives each class the same probability.
        """
        if not hasattr(self, "classes_"):
            raise RuntimeError("call partial_fit before predicting")
        inputs, time = self._check(X, phi)
        n_classes = self.classes_.size
        forest, n = self._forest, inputs.shape[0]
        built = len(forest) > 0
        proba = np.zeros((n, n_classes))
        for i, row in enumerate(self._rows(inputs, time)):
            votes = forest.predict_proba_one(row)
            for label, p in votes.items():
                proba[i, label] = p
        total = proba.sum(axis=1, keepdims=True)
        empty = total[:, 0] <= 0
        proba[empty] = 1.0 / n_classes
        total[empty] = 1.0
        self._set_flops(
            lambda: _arf_flops.predict_flops(forest, n, n_classes, built=built)
        )
        return proba / total

    def predict(self, X: ArrayLike, *, phi: ArrayLike | None = None) -> NDArray[Any]:
        """Return the most probable class of each sample, the first on a tie.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        phi : array-like of shape (n_samples, n_time_features), optional
            The time features of each sample.

        Returns
        -------
        ndarray of shape (n_samples,)
            The predicted labels.
        """
        proba = self.predict_proba(X, phi=phi)
        return self.classes_[np.argmax(proba, axis=1)]

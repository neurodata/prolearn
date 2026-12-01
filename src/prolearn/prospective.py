"""Prospective learners: classifiers that read time.

:class:`ProspectiveClassifier` computes time features :math:`\\phi(t)` for
each sample and passes them to its estimator beside the inputs, so the
estimator can predict differently at different times. Without time
features it is the plain estimator.
"""

from __future__ import annotations

import copy
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["ProspectiveClassifier"]


class _TimeFeatures(Protocol):
    def fit(self, t: ArrayLike) -> Any: ...

    def transform(self, t: ArrayLike) -> NDArray[np.float64]: ...


class ProspectiveClassifier:
    """Add time features to a classifier's inputs.

    Parameters
    ----------
    estimator : object
        A classifier with ``fit(X, y, *, phi, classes, steps)``,
        ``partial_fit(X, y, *, phi, classes)`` and ``predict(X, *, phi)``,
        such as :class:`prolearn.nn.TorchMLPClassifier`. :meth:`fit` trains
        a new copy of it, and the first call to :meth:`partial_fit` makes the
        copy that later calls update. The copy is ``estimator_``.
    time_features : object, optional
        A transformer with ``fit(t)``, whose ``transform(t)`` returns the
        features of each step, such as
        :class:`prolearn.preprocessing.SinusoidalTimeFeatures`. :meth:`fit`
        fits a new copy of it on the training steps, and the first call to
        :meth:`partial_fit` makes an unfitted copy. The copy is
        ``time_features_``. Without it, the estimator sees no time.

    Attributes
    ----------
    estimator_ : object
        The trained copy of ``estimator``.
    time_features_ : object or None
        The copy of ``time_features`` that computes the features.
    classes_ : ndarray of shape (n_classes,)
        The class labels.
    """

    def __init__(
        self, estimator: Any, time_features: _TimeFeatures | None = None
    ) -> None:
        self.estimator = estimator
        self.time_features = time_features

    def _phi(self, t: ArrayLike, n_samples: int) -> NDArray[np.float64] | None:
        steps = np.asarray(t)
        if steps.shape != (n_samples,):
            raise ValueError("t must have one step per row of X")
        if self.time_features_ is None:
            return None
        return self.time_features_.transform(steps)

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        t: ArrayLike,
        classes: ArrayLike | None = None,
    ) -> ProspectiveClassifier:
        """Train a new copy of the estimator on samples and their steps.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        y : array-like of shape (n_samples,)
            The labels.
        t : array-like of shape (n_samples,)
            The step of each sample.
        classes : array-like of shape (n_classes,), optional
            Every label. By default, the labels in ``y``.

        Returns
        -------
        ProspectiveClassifier
            This learner.
        """
        inputs = np.asarray(X, dtype=np.float64)
        self.time_features_ = copy.deepcopy(self.time_features)
        if self.time_features_ is not None:
            self.time_features_.fit(np.asarray(t))
        phi = self._phi(t, inputs.shape[0])
        self.estimator_ = copy.deepcopy(self.estimator)
        self.estimator_.fit(inputs, y, phi=phi, classes=classes, steps=np.asarray(t))
        self.classes_ = self.estimator_.classes_
        return self

    def partial_fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        t: ArrayLike,
        classes: ArrayLike | None = None,
    ) -> ProspectiveClassifier:
        """Update the estimator on samples and their steps.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        y : array-like of shape (n_samples,)
            The labels.
        t : array-like of shape (n_samples,)
            The step of each sample.
        classes : array-like of shape (n_classes,), optional
            Every label. Required on the first call.

        Returns
        -------
        ProspectiveClassifier
            This learner.
        """
        inputs = np.asarray(X, dtype=np.float64)
        if not hasattr(self, "estimator_"):
            self.estimator_ = copy.deepcopy(self.estimator)
            self.time_features_ = copy.deepcopy(self.time_features)
        phi = self._phi(t, inputs.shape[0])
        self.estimator_.partial_fit(inputs, y, phi=phi, classes=classes)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X: ArrayLike, *, t: ArrayLike) -> NDArray[Any]:
        """Predict the label of each sample at its step.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        t : array-like of shape (n_samples,)
            The step at which each sample is predicted.

        Returns
        -------
        ndarray of shape (n_samples,)
            The predicted labels.
        """
        if not hasattr(self, "estimator_"):
            raise RuntimeError("call partial_fit before predicting")
        inputs = np.asarray(X, dtype=np.float64)
        return self.estimator_.predict(inputs, phi=self._phi(t, inputs.shape[0]))

    def predict_proba(self, X: ArrayLike, *, t: ArrayLike) -> NDArray[np.float64]:
        """Predict the probability of each class at each sample's step.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        t : array-like of shape (n_samples,)
            The step at which each sample is predicted.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            The probabilities, in the order of ``classes_``.
        """
        if not hasattr(self, "estimator_"):
            raise RuntimeError("call partial_fit before predicting")
        inputs = np.asarray(X, dtype=np.float64)
        return self.estimator_.predict_proba(inputs, phi=self._phi(t, inputs.shape[0]))

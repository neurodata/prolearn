"""Prospective learners: classifiers and regressors that read time.

:class:`ProspectiveClassifier` and :class:`ProspectiveRegressor` compute time
features :math:`\\phi(t)` for each sample and pass them to their estimator
beside the inputs, so the estimator can predict differently at different
times. Without time features each is the plain estimator.
"""

from __future__ import annotations

import copy
import pickle
from pathlib import Path
from typing import Any, Protocol, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from prolearn._params import ParamsMixin
from prolearn._span import check_span
from prolearn._state import STATE_NAME, check_params, params

__all__ = ["ProspectiveClassifier", "ProspectiveRegressor"]


class _TimeFeatures(Protocol):
    def fit(self, t: ArrayLike) -> Any: ...

    def transform(self, t: ArrayLike) -> NDArray[np.float64]: ...


def _span(steps: NDArray[np.float64]) -> NDArray[np.float64]:
    """The first and last of the steps, or none when there are none."""
    if steps.size == 0:
        return np.empty(0)
    return np.array([steps.min(), steps.max()])


class _Prospective(ParamsMixin):
    """What the prospective learners share: time features beside the inputs."""

    estimator_: Any
    time_features_: _TimeFeatures | None
    steps_seen_: NDArray[np.float64]
    # The methods that fit the learner, as an error names them.
    _fitted_by = "fit or partial_fit"

    def __init__(
        self, estimator: Any, time_features: _TimeFeatures | None = None
    ) -> None:
        self.estimator = estimator
        self.time_features = time_features

    @staticmethod
    def _phi(
        features: _TimeFeatures | None, t: ArrayLike, n_samples: int
    ) -> NDArray[np.float64] | None:
        """Each sample's time features, or None without ``features``."""
        steps = np.asarray(t)
        if steps.shape != (n_samples,):
            raise ValueError("t must have one step per row of X")
        if features is None:
            return None
        # step: batch.perceive
        # step: online.perceive
        return features.transform(steps)

    def _fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        t: ArrayLike,
        span: tuple[int, int] | None,
        **known: Any,
    ) -> None:
        """Train a new copy of the estimator, passing it ``known`` too."""
        inputs = np.asarray(X, dtype=np.float64)
        steps = np.asarray(t, dtype=np.float64)
        seen = _span(steps) if span is None else check_span(span, steps)
        features = copy.deepcopy(self.time_features)
        if features is not None:
            features.fit(seen if span is not None else np.asarray(t))
        phi = self._phi(features, t, inputs.shape[0])
        estimator = copy.deepcopy(self.estimator)
        estimator.fit(inputs, y, phi=phi, steps=np.asarray(t), **known)
        # Set only now, so a call the estimator refuses changes nothing here.
        self.estimator_ = estimator
        self.time_features_ = features
        self.steps_seen_ = seen

    def _partial_fit(
        self, X: ArrayLike, y: ArrayLike, t: ArrayLike, **known: Any
    ) -> None:
        """Update the estimator, passing it ``known`` too."""
        inputs = np.asarray(X, dtype=np.float64)
        steps = np.asarray(t, dtype=np.float64)
        if steps.shape != (inputs.shape[0],):
            raise ValueError("t must have one step per row of X")
        if hasattr(self, "estimator_"):
            estimator, seen = self.estimator_, self.steps_seen_
            features = copy.deepcopy(self.time_features_)
        else:
            estimator, seen = copy.deepcopy(self.estimator), np.empty(0)
            features = copy.deepcopy(self.time_features)
        # The buffer holds only the latest samples, so the steps seen so far
        # are kept here. A window fit to them starts at the first step seen,
        # as a batch fit on every sample does.
        seen = _span(np.concatenate([seen, steps]))
        if features is not None:
            features.fit(seen)
        phi = self._phi(features, t, inputs.shape[0])
        estimator.partial_fit(inputs, y, phi=phi, **known)
        # Set only now, so a call the estimator refuses changes nothing here. An
        # estimator that learns rows before it refuses one, as the ARF does
        # with infinity, still keeps them.
        self.estimator_ = estimator
        self.time_features_ = features
        self.steps_seen_ = seen

    def _query(
        self, X: ArrayLike, t: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
        """The inputs of each query, and its time features."""
        if not hasattr(self, "estimator_"):
            raise RuntimeError(f"call {self._fitted_by} before predicting")
        inputs = np.asarray(X, dtype=np.float64)
        return inputs, self._phi(self.time_features_, t, inputs.shape[0])


class ProspectiveClassifier(_Prospective):
    """Add time features to a classifier's inputs.

    Parameters
    ----------
    estimator : object
        A classifier with ``fit(X, y, *, phi, classes, steps)``,
        ``partial_fit(X, y, *, phi, classes, steps)`` and ``predict(X, *, phi)``,
        such as :class:`prolearn.nn.TorchMLPClassifier`. :meth:`fit` trains
        a new copy of it, and the first call to :meth:`partial_fit` makes the
        copy that later calls update. The copy is ``estimator_``.
    time_features : object, optional
        A transformer with ``fit(t)``, whose ``transform(t)`` returns the
        features of each step, such as
        :class:`prolearn.preprocessing.SinusoidalTimeFeatures`. :meth:`fit`
        fits a new copy of it on the training steps, and the first call to
        :meth:`partial_fit` makes a copy that each call fits again on the
        first and last step seen so far. The copy is ``time_features_``.
        Without it, the estimator sees no time.

    Attributes
    ----------
    estimator_ : object
        The trained copy of ``estimator``.
    time_features_ : object or None
        The copy of ``time_features`` that computes the features.
    steps_seen_ : ndarray of shape (0,) or (2,)
        The first and last step trained on, or none before any sample.
    classes_ : ndarray of shape (n_classes,)
        The class labels.
    """

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        t: ArrayLike,
        span: tuple[int, int] | None = None,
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
        span : tuple of (int, int), optional
            The first and last step the learner has seen, whether or not they
            hold samples. It must cover ``t``. Time features that fit a window
            fit it to this span. By default, the first and last of ``t``.
        classes : array-like of shape (n_classes,), optional
            Every label. By default, the labels in ``y``.

        Returns
        -------
        ProspectiveClassifier
            This learner.
        """
        self._fit(X, y, t, span, classes=classes)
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

        Each call first fits the time features again on the first and last
        step seen so far, then computes the features of the samples under
        that fit. Features that ignore the steps, such as harmonic ones or a
        fixed window, are unchanged.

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
        self._partial_fit(X, y, t, classes=classes, steps=np.asarray(t))
        self.classes_ = self.estimator_.classes_
        return self

    def save(self, path: str | Path) -> None:
        """Save the state :meth:`partial_fit` built in the folder ``path``.

        The estimator saves its own state in ``estimator/``, with its
        ``save``. The steps seen and the classes are pickled in
        ``state.pkl``. The time features are not saved: :meth:`load` fits
        them again on the steps seen, as :meth:`partial_fit` does.

        Parameters
        ----------
        path : str or Path
            The folder. It is created if missing.
        """
        if not hasattr(self, "steps_seen_"):
            raise RuntimeError("save keeps the state partial_fit builds: call it first")
        folder = Path(path)
        folder.mkdir(parents=True, exist_ok=True)
        self.estimator_.save(folder / "estimator")
        state = {
            "params": params(self),
            "steps_seen_": self.steps_seen_,
            "classes_": self.classes_,
        }
        with open(folder / STATE_NAME, "wb") as file:
            pickle.dump(state, file)

    def load(self, path: str | Path) -> Self:
        """Load the state :meth:`save` saved, so this learner continues from it.

        Make this learner with the same estimator and time features as the
        one saved: one made with others is refused. Load only folders you
        saved: the state is unpickled.

        Parameters
        ----------
        path : str or Path
            The folder :meth:`save` wrote.

        Returns
        -------
        ProspectiveClassifier
            This learner.
        """
        folder = Path(path)
        with open(folder / STATE_NAME, "rb") as file:
            state = pickle.load(file)
        check_params(self, state["params"], folder)
        self.estimator_ = copy.deepcopy(self.estimator).load(folder / "estimator")
        self.time_features_ = copy.deepcopy(self.time_features)
        self.steps_seen_ = state["steps_seen_"]
        self.classes_ = state["classes_"]
        if self.time_features_ is not None:
            self.time_features_.fit(self.steps_seen_)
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
        inputs, phi = self._query(X, t)
        return self.estimator_.predict(inputs, phi=phi)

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
        inputs, phi = self._query(X, t)
        return self.estimator_.predict_proba(inputs, phi=phi)


class ProspectiveRegressor(_Prospective):
    """Add time features to a regressor's inputs.

    :ref:`The agent's page <regression>` gives its pseudocode.

    Parameters
    ----------
    estimator : object
        A regressor with ``fit(X, y, *, phi, steps)``,
        ``partial_fit(X, y, *, phi)`` and ``predict(X, *, phi)``, such as
        :class:`prolearn.nn.TorchMLPRegressor`. :meth:`fit` trains a new copy
        of it, ``estimator_``, and :meth:`partial_fit` updates that copy, or
        makes one on its first call. Only :meth:`partial_fit` needs the
        estimator's.
    time_features : object, optional
        A transformer with ``fit(t)``, whose ``transform(t)`` returns the
        features of each step, such as
        :class:`prolearn.preprocessing.SinusoidalTimeFeatures`. :meth:`fit`
        fits a new copy of it on the training steps, ``time_features_``.
        Without it, the estimator sees no time.

    Attributes
    ----------
    estimator_ : object
        The trained copy of ``estimator``.
    time_features_ : object or None
        The copy of ``time_features`` that computes the features.
    steps_seen_ : ndarray of shape (0,) or (2,)
        The first and last step trained on, or none before any sample.
    """

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        t: ArrayLike,
        span: tuple[int, int] | None = None,
    ) -> ProspectiveRegressor:
        """Train a new copy of the estimator on samples and their steps.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        y : array-like of shape (n_samples,)
            The targets, real numbers.
        t : array-like of shape (n_samples,)
            The step of each sample.
        span : tuple of (int, int), optional
            The first and last step the learner has seen, as in
            :meth:`ProspectiveClassifier.fit`.

        Returns
        -------
        ProspectiveRegressor
            This learner.
        """
        self._fit(X, y, t, span)
        return self

    def partial_fit(
        self, X: ArrayLike, y: ArrayLike, *, t: ArrayLike
    ) -> ProspectiveRegressor:
        """Update the estimator on samples and their steps.

        The time features are fit as in
        :meth:`ProspectiveClassifier.partial_fit`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        y : array-like of shape (n_samples,)
            The targets, real numbers.
        t : array-like of shape (n_samples,)
            The step of each sample, in any order.

        Returns
        -------
        ProspectiveRegressor
            This learner.
        """
        self._partial_fit(X, y, t)
        return self

    def predict(self, X: ArrayLike, *, t: ArrayLike) -> NDArray[np.float64]:
        """Predict the target of each sample at its step.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        t : array-like of shape (n_samples,)
            The step at which each sample is predicted.

        Returns
        -------
        ndarray of shape (n_samples,)
            The predictions.
        """
        inputs, phi = self._query(X, t)
        return self.estimator_.predict(inputs, phi=phi)

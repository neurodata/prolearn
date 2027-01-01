"""Tests for the classifier that adds time features."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from prolearn.preprocessing import PolynomialTimeFeatures, SinusoidalTimeFeatures
from prolearn.prospective import ProspectiveClassifier


class Recorder:
    """A classifier that records what it receives."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def partial_fit(
        self, X: Any, y: Any, *, phi: Any, classes: Any, steps: Any
    ) -> Recorder:
        """Record an update."""
        self.calls.append(
            {"X": X, "y": y, "phi": phi, "classes": classes, "steps": steps}
        )
        self.classes_ = np.array([0, 1])
        return self

    def fit(self, X: Any, y: Any, *, phi: Any, classes: Any, steps: Any) -> Recorder:
        """Record a fit."""
        self.calls.append({"fit": True, "X": X, "y": y, "phi": phi, "steps": steps})
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X: Any, *, phi: Any) -> Any:
        """Record a prediction."""
        self.calls.append({"X": X, "phi": phi})
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X: Any, *, phi: Any) -> Any:
        """Record a probability prediction."""
        self.calls.append({"X": X, "phi": phi})
        return np.full((len(X), 2), 0.5)


def test_passes_time_features() -> None:
    """The estimator receives the features of each sample's step."""
    features = SinusoidalTimeFeatures(n_features=4)
    learner = ProspectiveClassifier(Recorder(), features)
    t = np.array([1, 2, 3])
    learner.partial_fit(np.ones((3, 1)), [0, 1, 0], t=t, classes=[0, 1])
    learner.predict(np.ones((3, 1)), t=t + 10)
    learner.predict_proba(np.ones((3, 1)), t=t + 20)
    fit, predict, proba = learner.estimator_.calls
    np.testing.assert_array_equal(fit["phi"], features.transform(t))
    np.testing.assert_array_equal(fit["steps"], t)
    np.testing.assert_array_equal(predict["phi"], features.transform(t + 10))
    np.testing.assert_array_equal(proba["phi"], features.transform(t + 20))
    np.testing.assert_array_equal(learner.classes_, [0, 1])


def test_without_time_features() -> None:
    """Without time features the estimator receives no phi."""
    learner = ProspectiveClassifier(Recorder())
    learner.partial_fit(np.ones((2, 1)), [0, 1], t=[1, 2], classes=[0, 1])
    learner.predict(np.ones((2, 1)), t=[3, 4])
    assert all(call["phi"] is None for call in learner.estimator_.calls)


def test_estimator_is_copied() -> None:
    """The given estimator is left untouched."""
    original = Recorder()
    learner = ProspectiveClassifier(original)
    learner.partial_fit(np.ones((1, 1)), [0], t=[1], classes=[0, 1])
    assert original.calls == []
    assert learner.estimator_ is not original


def test_fit_trains_a_new_copy() -> None:
    """Each fit trains a new copy, with the time features of each step."""
    features = SinusoidalTimeFeatures(n_features=4)
    learner = ProspectiveClassifier(Recorder(), features)
    learner.fit(np.ones((2, 1)), [0, 1], t=[1, 2])
    first = learner.estimator_
    learner.fit(np.ones((3, 1)), [0, 1, 0], t=[1, 2, 3])
    assert learner.estimator_ is not first
    (call,) = learner.estimator_.calls
    np.testing.assert_array_equal(call["phi"], features.transform(np.array([1, 2, 3])))
    np.testing.assert_array_equal(call["steps"], [1, 2, 3])


def test_predict_before_fit() -> None:
    """Predicting before any update raises."""
    learner = ProspectiveClassifier(Recorder())
    with pytest.raises(RuntimeError, match="partial_fit"):
        learner.predict(np.ones((1, 1)), t=[1])
    with pytest.raises(RuntimeError, match="partial_fit"):
        learner.predict_proba(np.ones((1, 1)), t=[1])


def test_t_must_match_rows() -> None:
    """t needs one step per row."""
    learner = ProspectiveClassifier(Recorder())
    with pytest.raises(ValueError, match="one step per row"):
        learner.partial_fit(np.ones((2, 1)), [0, 1], t=[1], classes=[0, 1])


def test_fit_fits_a_copy_of_the_time_features() -> None:
    """Each fit takes the window from its own steps, and predict uses it."""
    features = PolynomialTimeFeatures(degree=2)
    learner = ProspectiveClassifier(Recorder(), features)
    learner.fit(np.ones((2, 1)), [0, 1], t=[1, 11])
    assert not hasattr(features, "window_")
    fitted = learner.time_features_
    assert isinstance(fitted, PolynomialTimeFeatures)
    assert fitted.window_ == (1.0, 11.0)
    learner.predict(np.ones((1, 1)), t=[21])
    fit, predict = learner.estimator_.calls
    np.testing.assert_allclose(fit["phi"], [[-1, 1], [1, 1]])
    np.testing.assert_allclose(predict["phi"], [[3, 9]])
    learner.fit(np.ones((2, 1)), [0, 1], t=[1, 21])
    fitted = learner.time_features_
    assert isinstance(fitted, PolynomialTimeFeatures)
    assert fitted.window_ == (1.0, 21.0)


def test_partial_fit_fits_the_window_to_every_step_seen() -> None:
    """Online, the window runs from the first step seen to the latest.

    Each call fits it again, so the buffer's features follow the latest fit,
    though the buffer no longer holds the first step.
    """
    features = PolynomialTimeFeatures(degree=1)
    learner = ProspectiveClassifier(Recorder(), features)
    learner.partial_fit(np.ones((0, 1)), [], t=[], classes=[0, 1])
    assert learner.steps_seen_.size == 0
    learner.partial_fit(np.ones((2, 1)), [0, 1], t=[1, 3], classes=[0, 1])
    fitted = learner.time_features_
    assert isinstance(fitted, PolynomialTimeFeatures)
    assert fitted.window_ == (1.0, 3.0)
    learner.partial_fit(np.ones((2, 1)), [0, 1], t=[3, 5], classes=[0, 1])
    assert fitted.window_ == (1.0, 5.0)
    np.testing.assert_array_equal(learner.steps_seen_, [1, 5])
    learner.predict(np.ones((1, 1)), t=[9])
    first, second, third, predict = learner.estimator_.calls
    assert first["phi"].shape == (0, 1)
    np.testing.assert_allclose(second["phi"], [[-1], [1]])
    np.testing.assert_allclose(third["phi"], [[0], [1]])
    np.testing.assert_allclose(predict["phi"], [[3]])
    assert not hasattr(features, "window_")


def test_partial_fit_after_fit_keeps_the_fit_steps() -> None:
    """An update after a fit counts the fit's steps as seen."""
    learner = ProspectiveClassifier(Recorder(), PolynomialTimeFeatures(degree=1))
    learner.fit(np.ones((2, 1)), [0, 1], t=[2, 4])
    learner.partial_fit(np.ones((1, 1)), [0], t=[6], classes=[0, 1])
    fitted = learner.time_features_
    assert isinstance(fitted, PolynomialTimeFeatures)
    assert fitted.window_ == (2.0, 6.0)


def test_partial_fit_with_steps_of_the_wrong_shape() -> None:
    """Online, t needs one step per row before any window is fit."""
    learner = ProspectiveClassifier(Recorder(), PolynomialTimeFeatures())
    with pytest.raises(ValueError, match="one step per row"):
        learner.partial_fit(np.ones((2, 1)), [0, 1], t=[[1, 2]], classes=[0, 1])


def test_fit_fits_the_window_to_the_span() -> None:
    """A span reaches past the samples' steps, and must cover them."""
    learner = ProspectiveClassifier(Recorder(), PolynomialTimeFeatures(degree=1))
    learner.fit(np.ones((2, 1)), [0, 1], t=[3, 5], span=(1, 9))
    fitted = learner.time_features_
    assert isinstance(fitted, PolynomialTimeFeatures)
    assert fitted.window_ == (1.0, 9.0)
    np.testing.assert_array_equal(learner.steps_seen_, [1.0, 9.0])
    with pytest.raises(ValueError, match="cover"):
        learner.fit(np.ones((2, 1)), [0, 1], t=[3, 5], span=(4, 9))
    with pytest.raises(ValueError, match="first <= last"):
        learner.fit(np.ones((2, 1)), [0, 1], t=[3, 5], span=(9, 1))

"""Tests for the torch MLP classifier."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

pytest.importorskip("torch")

from prolearn.nn import TorchMLPClassifier


def empty(n_features: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """No samples, for a call that only sets up the model."""
    return np.empty((0, n_features)), np.empty(0, dtype=np.int64)


def test_setup_call_takes_no_step() -> None:
    """A call with no samples sets up the model without an update."""
    model = TorchMLPClassifier(random_state=0).partial_fit(*empty(), classes=[0, 1])
    assert model.n_updates_ == 0
    np.testing.assert_array_equal(model.classes_, [0, 1])
    proba = model.predict_proba(np.ones((3, 1)))
    assert proba.shape == (3, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1)


@settings(deadline=None, max_examples=20)
@given(n_samples=st.integers(1, 100), batch_size=st.integers(1, 40))
def test_one_epoch_per_call(n_samples: int, batch_size: int) -> None:
    """Each call takes one step per minibatch: one step for a small buffer."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n_samples, 2))
    y = rng.integers(0, 2, n_samples)
    model = TorchMLPClassifier(batch_size=batch_size, random_state=0)
    model.partial_fit(X, y, classes=[0, 1])
    assert model.n_updates_ == -(-n_samples // batch_size)


def test_scaler_matches_all_samples_seen() -> None:
    """The running mean and variance equal those of every row passed."""
    rng = np.random.default_rng(1)
    batches = [rng.normal(3, 2, size=(n, 3)) for n in (1, 5, 8, 2)]
    model = TorchMLPClassifier(random_state=0)
    for X in batches:
        model.partial_fit(X, np.zeros(len(X), dtype=int), classes=[0, 1])
    rows = np.vstack(batches)
    np.testing.assert_allclose(model._mean, rows.mean(axis=0))
    np.testing.assert_allclose(model._m2 / model._count, rows.var(axis=0))


def test_constant_column_becomes_zero() -> None:
    """A column with zero variance is centered and keeps a scale of 1."""
    model = TorchMLPClassifier(random_state=0)
    model.partial_fit(np.ones((4, 1)), np.zeros(4, dtype=int), classes=[0, 1])
    inputs = model._inputs(np.ones((2, 1)), np.empty((2, 0)))
    np.testing.assert_array_equal(inputs.numpy(), np.zeros((2, 1)))


def test_time_features_pass_unscaled() -> None:
    """phi joins the scaled inputs as it is."""
    model = TorchMLPClassifier(random_state=0)
    phi = np.array([[0.5, -1.0], [0.25, 1.0]])
    model.partial_fit(
        np.array([[1.0], [3.0]]), np.array([0, 1]), phi=phi, classes=[0, 1]
    )
    inputs = model._inputs(np.array([[1.0], [3.0]]), phi).numpy()
    np.testing.assert_allclose(inputs[:, 0], [-1, 1])
    np.testing.assert_allclose(inputs[:, 1:], phi)


def test_seed_reproduces_training() -> None:
    """The same random_state gives the same weights and predictions."""
    rng = np.random.default_rng(2)
    X, y = rng.normal(size=(40, 2)), rng.integers(0, 2, 40)
    probas = []
    for _ in range(2):
        model = TorchMLPClassifier(random_state=5)
        for start in range(0, 40, 8):
            model.partial_fit(
                X[start : start + 8], y[start : start + 8], classes=[0, 1]
            )
        probas.append(model.predict_proba(X))
    np.testing.assert_array_equal(probas[0], probas[1])


def test_learns_a_separable_task() -> None:
    """Online steps learn the sign of a coordinate."""
    rng = np.random.default_rng(3)
    X = rng.uniform(-2, 2, size=(2000, 1))
    y = (X[:, 0] > 0).astype(int)
    model = TorchMLPClassifier(random_state=0)
    for start in range(0, 2000, 8):
        model.partial_fit(X[start : start + 8], y[start : start + 8], classes=[0, 1])
    assert np.mean(model.predict(X) == y) > 0.95


def test_labels_map_to_classes() -> None:
    """Predictions use the given labels, not their indices."""
    model = TorchMLPClassifier(random_state=0)
    model.partial_fit(np.zeros((2, 1)), np.array([3, 7]), classes=[7, 3])
    assert set(model.predict(np.zeros((5, 1)))) <= {3, 7}


def test_pickles() -> None:
    """The model pickles, so the meter can size its state."""
    model = TorchMLPClassifier(random_state=0)
    model.partial_fit(np.ones((2, 1)), np.array([0, 1]), classes=[0, 1])
    clone = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(
        clone.predict_proba(np.ones((1, 1))), model.predict_proba(np.ones((1, 1)))
    )


def test_first_call_needs_classes() -> None:
    """The first call needs every label."""
    with pytest.raises(ValueError, match="classes"):
        TorchMLPClassifier().partial_fit(np.ones((1, 1)), [0])


def test_predict_before_fit() -> None:
    """Predicting before any update raises."""
    with pytest.raises(RuntimeError, match="partial_fit"):
        TorchMLPClassifier().predict(np.ones((1, 1)))


@pytest.mark.parametrize(
    ("X", "y", "phi", "match"),
    [
        (np.ones(3), [0, 1, 0], None, "two-dimensional"),
        (np.ones((2, 1)), [0], None, "one label"),
        (np.ones((1, 1)), [2], None, "outside"),
        (np.ones((2, 1)), [0, 1], np.ones(2), "phi"),
    ],
)
def test_invalid_samples(X: np.ndarray, y: list[int], phi: Any, match: str) -> None:
    """Invalid samples raise with a clear message."""
    with pytest.raises(ValueError, match=match):
        TorchMLPClassifier().partial_fit(X, y, phi=phi, classes=[0, 1])


def test_shapes_must_match_the_first_call() -> None:
    """Later calls need the same input and time-feature widths."""
    model = TorchMLPClassifier(random_state=0)
    model.partial_fit(np.ones((1, 2)), [0], phi=np.ones((1, 3)), classes=[0, 1])
    with pytest.raises(ValueError, match="X must have 2"):
        model.partial_fit(np.ones((1, 1)), [0], phi=np.ones((1, 3)))
    with pytest.raises(ValueError, match="phi must have 3"):
        model.partial_fit(np.ones((1, 2)), [0], phi=np.ones((1, 2)))

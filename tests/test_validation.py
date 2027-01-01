"""Tests of the validation loss early stopping scores."""

from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from prolearn._validation import check_finite, validation_losses

_EPS = 1e-15


def scores(seed: int, n: int, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """Random log probabilities, and labels with some unseen (column -1)."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(scale=5, size=(n, n_classes))
    log_proba = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    column = rng.integers(-1, n_classes, n)
    return log_proba, column


@given(seed=st.integers(0, 2**16), n=st.integers(0, 20), n_classes=st.integers(1, 4))
@settings(max_examples=50, deadline=None)
def test_zero_one_loss_counts_a_wrong_most_probable_class(
    seed: int, n: int, n_classes: int
) -> None:
    """ell_{0-1}: 1 where the argmax is not the label, an unseen label always."""
    log_proba, column = scores(seed, n, n_classes)
    losses = validation_losses(log_proba, column, "zero_one_loss")
    expected = [
        float(column[i] < 0 or np.argmax(log_proba[i]) != column[i]) for i in range(n)
    ]
    np.testing.assert_array_equal(losses, expected)
    assert losses.dtype == np.float64


@given(seed=st.integers(0, 2**16), n=st.integers(0, 20), n_classes=st.integers(1, 4))
@settings(max_examples=50, deadline=None)
def test_log_loss_is_the_clipped_cross_entropy(
    seed: int, n: int, n_classes: int
) -> None:
    """log_loss: -log p(label), with p clipped at 1e-15 and 0 for an unseen label."""
    log_proba, column = scores(seed, n, n_classes)
    losses = validation_losses(log_proba, column, "log_loss")
    proba = np.exp(log_proba)
    p = [proba[i, column[i]] if column[i] >= 0 else 0.0 for i in range(n)]
    np.testing.assert_allclose(
        losses, -np.log(np.clip(p, _EPS, 1)), rtol=1e-9, atol=1e-12
    )


def test_zero_one_ties_go_to_the_first_class() -> None:
    """ell_{0-1}: a tie for the most probable class goes to the first."""
    log_proba = np.log(np.array([[0.5, 0.5], [0.5, 0.5]]))
    np.testing.assert_array_equal(
        validation_losses(log_proba, np.array([0, 1]), "zero_one_loss"), [0.0, 1.0]
    )


def test_log_loss_of_probability_zero_is_clipped() -> None:
    """log_loss: a label of probability 0 scores -log(1e-15), not infinity."""
    log_proba = np.array([[0.0, -np.inf]])
    losses = validation_losses(log_proba, np.array([1]), "log_loss")
    np.testing.assert_allclose(losses, [-np.log(_EPS)])


@pytest.mark.parametrize("name", ["accuracy", "zero_one", None, 0])
def test_unknown_names_are_refused(name: Any) -> None:
    """Only scikit-learn's two names are taken."""
    with pytest.raises(ValueError, match="validation_loss"):
        validation_losses(np.zeros((1, 2)), np.array([0]), name)


def test_check_finite_names_what_it_refuses() -> None:
    """NaN is named before infinity, and finite or empty arrays pass."""
    check_finite(np.array([[0.0, np.finfo(np.float64).max]]), "X")
    check_finite(np.empty((0, 2)), "X")
    with pytest.raises(ValueError, match="X contains infinity"):
        check_finite(np.array([[0.0, -np.inf]]), "X")
    with pytest.raises(ValueError, match="phi contains NaN"):
        check_finite(np.array([[np.inf, np.nan]]), "phi")

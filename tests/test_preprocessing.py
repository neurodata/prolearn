"""Tests for the time features."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from prolearn.preprocessing import SinusoidalTimeFeatures


def test_harmonic_frequencies() -> None:
    """The harmonic set is pi / j, for j = 1 to n_features / 2."""
    features = SinusoidalTimeFeatures(n_features=50).fit()
    np.testing.assert_allclose(features.frequencies_, np.pi / np.arange(1, 26))


def test_sines_then_cosines() -> None:
    """Columns are the sines, then the cosines, of each frequency times t."""
    t = np.array([1, 2, 7])
    out = SinusoidalTimeFeatures(n_features=6).fit_transform(t)
    omega = np.pi / np.arange(1, 4)
    np.testing.assert_allclose(out[:, :3], np.sin(np.outer(t, omega)))
    np.testing.assert_allclose(out[:, 3:], np.cos(np.outer(t, omega)))


def test_first_cosine_is_parity() -> None:
    """With omega_1 = pi, cos(pi t) is (-1)^t."""
    t = np.arange(1, 21)
    out = SinusoidalTimeFeatures(n_features=2).transform(t)
    np.testing.assert_allclose(out[:, 1], (-1.0) ** t, atol=1e-12)


@given(st.lists(st.integers(1, 10**6), min_size=1, max_size=50))
def test_features_are_bounded(steps: list[int]) -> None:
    """Every feature lies in [-1, 1], one row per step."""
    out = SinusoidalTimeFeatures().transform(steps)
    assert out.shape == (len(steps), 50)
    assert np.all(np.abs(out) <= 1)


@pytest.mark.parametrize("n_features", [0, 3, -2, 2.0, True])
def test_invalid_n_features(n_features: object) -> None:
    """n_features must be an even integer of at least 2."""
    with pytest.raises(ValueError, match="n_features"):
        SinusoidalTimeFeatures(n_features=n_features).fit()  # type: ignore[arg-type]


def test_invalid_frequencies() -> None:
    """Only the harmonic set exists."""
    with pytest.raises(ValueError, match="frequencies"):
        SinusoidalTimeFeatures(frequencies="geometric").fit()


def test_two_dimensional_t() -> None:
    """t must be one-dimensional."""
    with pytest.raises(ValueError, match="one-dimensional"):
        SinusoidalTimeFeatures().transform(np.ones((2, 2)))


def test_repr() -> None:
    """The repr shows the parameters."""
    assert repr(SinusoidalTimeFeatures()) == (
        "SinusoidalTimeFeatures(frequencies='harmonic', n_features=50)"
    )

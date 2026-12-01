"""Tests for the time features."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from prolearn.preprocessing import PolynomialTimeFeatures, SinusoidalTimeFeatures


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


def test_monomials_on_a_fixed_window() -> None:
    """A fixed window maps to [-1, 1], and the columns are its powers 1 to D."""
    features = PolynomialTimeFeatures(window=(0, 10))
    t = np.array([0, 5, 10, 15])
    out = features.transform(t)
    scaled = np.array([-1.0, 0.0, 1.0, 2.0])
    np.testing.assert_allclose(out, np.stack([scaled**k for k in range(1, 5)], 1))
    assert features.window_ == (0.0, 10.0)
    assert features.n_features == out.shape[1] == 4


def test_fixed_window_ignores_the_steps() -> None:
    """Fitting a fixed window on any steps leaves it as given."""
    features = PolynomialTimeFeatures(window=(0, 550)).fit(np.array([3, 9]))
    assert features.window_ == (0.0, 550.0)


def test_legendre_polynomials() -> None:
    """Legendre columns are P_1 to P_D of the scaled step."""
    t = np.array([1, 4, 7, 10])
    out = PolynomialTimeFeatures("legendre", window=(1, 10)).transform(t)
    x = 2 * (t - 1) / 9 - 1
    expected = np.stack(
        [
            x,
            (3 * x**2 - 1) / 2,
            (5 * x**3 - 3 * x) / 2,
            (35 * x**4 - 30 * x**2 + 3) / 8,
        ],
        axis=1,
    )
    np.testing.assert_allclose(out, expected, atol=1e-12)


@given(st.lists(st.integers(1, 10**4), min_size=2, max_size=50, unique=True))
def test_fitted_window_is_min_max(steps: list[int]) -> None:
    """window=None maps the least step to -1 and the greatest to 1."""
    for basis in ("monomial", "legendre"):
        features = PolynomialTimeFeatures(basis, degree=3)
        out = features.fit_transform(steps)
        assert features.window_ == (min(steps), max(steps))
        assert out.shape == (len(steps), 3)
        assert np.all(np.abs(out) <= 1 + 1e-12)
        np.testing.assert_allclose(out[np.argmin(steps), 0], -1)
        np.testing.assert_allclose(out[np.argmax(steps), 0], 1)


def test_refit_changes_the_window() -> None:
    """Refitting on later steps moves the window, so a step's features change."""
    features = PolynomialTimeFeatures()
    first = features.fit_transform(np.array([1, 10]))[0]
    features.fit(np.array([1, 100]))
    assert features.window_ == (1.0, 100.0)
    assert not np.allclose(features.transform(np.array([10]))[0], first)


def test_fitted_window_needs_fit() -> None:
    """window=None cannot transform before it has seen steps."""
    with pytest.raises(RuntimeError, match="call fit"):
        PolynomialTimeFeatures().transform(np.array([1, 2]))
    with pytest.raises(ValueError, match="needs the steps"):
        PolynomialTimeFeatures().fit()


def test_no_steps_leave_no_window() -> None:
    """Fit on no steps sets no window, and only empty steps transform."""
    features = PolynomialTimeFeatures(degree=3).fit(np.array([1, 5]))
    features.fit(np.array([]))
    assert not hasattr(features, "window_")
    assert features.transform(np.array([])).shape == (0, 3)
    with pytest.raises(RuntimeError, match="call fit"):
        features.transform(np.array([2]))


def test_one_step_has_no_window() -> None:
    """A window from a single step has width 0 and is refused."""
    with pytest.raises(ValueError, match="width 0"):
        PolynomialTimeFeatures().fit(np.array([5, 5, 5]))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"basis": "chebyshev"}, "basis"),
        ({"degree": 0}, "degree"),
        ({"degree": 2.0}, "degree"),
        ({"degree": True}, "degree"),
        ({"window": (5, 5)}, "window"),
        ({"window": (5, 1)}, "window"),
        ({"window": (0, np.inf)}, "window"),
    ],
)
def test_invalid_polynomial_arguments(kwargs: dict[str, object], match: str) -> None:
    """Bad bases, degrees and windows are refused."""
    with pytest.raises(ValueError, match=match):
        PolynomialTimeFeatures(**kwargs).fit(np.array([1, 2]))  # type: ignore[arg-type]


def test_polynomial_two_dimensional_t() -> None:
    """t must be one-dimensional."""
    with pytest.raises(ValueError, match="one-dimensional"):
        PolynomialTimeFeatures(window=(0, 1)).transform(np.ones((2, 2)))


def test_polynomial_repr() -> None:
    """The repr shows the parameters."""
    text = repr(PolynomialTimeFeatures("legendre", 3, (0, 1)))
    assert text == "PolynomialTimeFeatures(basis='legendre', degree=3, window=(0, 1))"

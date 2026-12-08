"""Tests for the simulated streams."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from prolearn.datasets import (
    make_bernoulli,
    make_linear_drift,
    make_periodic,
    make_xor_trunk,
    xor_trunk_bayes_risk,
)
from prolearn.datasets._synthetic import _haar_rotation, _xor_trunk_moments


def with_futures(**kwargs: Any) -> tuple[Any, ...]:
    """Draw a stream with futures, so the result has four parts."""
    out = make_bernoulli(**kwargs)
    assert len(out) == 4
    return out


def test_stream_arrays() -> None:
    """The stream has one row per step, a constant input and binary labels."""
    X, y, t = make_bernoulli(30, random_state=0)
    assert X.shape == (30, 1)
    assert X.dtype == np.float64
    assert np.all(X == 1)
    assert y.dtype == np.int64
    assert set(np.unique(y)) <= {0, 1}
    assert t.dtype == np.int64
    np.testing.assert_array_equal(t, np.arange(1, 31))


def test_fixed_seed_reproduces_the_stream() -> None:
    """A fixed seed reproduces the same stream and futures."""
    first = with_futures(
        n_steps=20, checkpoints=[5, 10], horizon=7, n_futures=3, random_state=3
    )
    second = with_futures(
        n_steps=20, checkpoints=[5, 10], horizon=7, n_futures=3, random_state=3
    )
    for a, b in zip(first[:3], second[:3], strict=True):
        np.testing.assert_array_equal(a, b)
    for key in first[3]:
        np.testing.assert_array_equal(first[3][key], second[3][key])


def test_generator_seed() -> None:
    """A numpy Generator seeds the stream like its seed does."""
    _, y_int, _ = make_bernoulli(50, random_state=4)
    _, y_gen, _ = make_bernoulli(50, random_state=np.random.default_rng(4))
    np.testing.assert_array_equal(y_int, y_gen)


def test_stream_does_not_depend_on_futures() -> None:
    """Asking for futures leaves the stream unchanged."""
    _, y, _ = make_bernoulli(40, random_state=7)
    _, y_with, _, _ = with_futures(
        n_steps=40, checkpoints=[1, 40], horizon=5, n_futures=2, random_state=7
    )
    np.testing.assert_array_equal(y, y_with)


@settings(deadline=None, max_examples=30)
@given(
    n_steps=st.integers(1, 30),
    horizon=st.integers(1, 12),
    n_futures=st.integers(1, 5),
    data=st.data(),
)
def test_future_layout(n_steps: int, horizon: int, n_futures: int, data: Any) -> None:
    """Futures are ordered by checkpoint, future, then step, past the checkpoint."""
    checkpoints = sorted(
        data.draw(st.sets(st.integers(1, n_steps), min_size=1, max_size=n_steps))
    )
    _, _, _, futures = with_futures(
        n_steps=n_steps,
        checkpoints=checkpoints,
        horizon=horizon,
        n_futures=n_futures,
        random_state=0,
    )
    size = len(checkpoints) * n_futures * horizon
    for key in ("y", "t", "checkpoint", "future"):
        assert futures[key].shape == (size,)
    assert futures["X"].shape == (size, 1)
    grid = futures["t"].reshape(len(checkpoints), n_futures, horizon)
    starts = np.asarray(checkpoints)[:, None, None]
    np.testing.assert_array_equal(
        grid - starts, np.broadcast_to(np.arange(1, horizon + 1), grid.shape)
    )
    np.testing.assert_array_equal(
        futures["future"].reshape(len(checkpoints), n_futures, horizon),
        np.broadcast_to(np.arange(n_futures)[:, None], grid.shape),
    )
    np.testing.assert_array_equal(
        futures["checkpoint"].reshape(len(checkpoints), -1).max(axis=1), checkpoints
    )


@pytest.mark.parametrize("alternating", [False, True])
def test_label_rates(alternating: bool) -> None:
    """Labels are 1 at rate p at odd steps, and 1 - p at even steps if alternating."""
    p = 0.2
    _, y, t = make_bernoulli(200_000, p, alternating=alternating, random_state=1)
    odd, even = y[t % 2 == 1].mean(), y[t % 2 == 0].mean()
    assert odd == pytest.approx(p, abs=0.005)
    assert even == pytest.approx(1 - p if alternating else p, abs=0.005)


def test_future_label_rates() -> None:
    """Futures follow the same rule, by the parity of their own step."""
    _, _, _, futures = with_futures(
        n_steps=3,
        p=0.2,
        alternating=True,
        checkpoints=[2, 3],
        horizon=50,
        n_futures=1000,
        random_state=2,
    )
    parity = futures["t"] % 2
    assert futures["y"][parity == 1].mean() == pytest.approx(0.2, abs=0.01)
    assert futures["y"][parity == 0].mean() == pytest.approx(0.8, abs=0.01)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"n_steps": 0}, ValueError),
        ({"n_steps": 2.0}, TypeError),
        ({"n_steps": True}, TypeError),
        ({"n_steps": 5, "p": 1.5}, ValueError),
        ({"n_steps": 5, "horizon": 3}, ValueError),
        ({"n_steps": 5, "checkpoints": [], "horizon": 3, "n_futures": 2}, ValueError),
        (
            {"n_steps": 5, "checkpoints": [3, 2], "horizon": 3, "n_futures": 2},
            ValueError,
        ),
        ({"n_steps": 5, "checkpoints": [6], "horizon": 3, "n_futures": 2}, ValueError),
        (
            {"n_steps": 5, "checkpoints": [1.5], "horizon": 3, "n_futures": 2},
            ValueError,
        ),
        ({"n_steps": 5, "checkpoints": [1], "horizon": 0, "n_futures": 2}, ValueError),
    ],
)
def test_invalid_arguments(kwargs: dict[str, Any], error: type[Exception]) -> None:
    """Invalid arguments raise."""
    with pytest.raises(error):
        make_bernoulli(**kwargs)


def periodic_with_futures(**kwargs: Any) -> tuple[Any, ...]:
    """Draw a periodic stream with futures, so the result has four parts."""
    out = make_periodic(**kwargs)
    assert len(out) == 4
    return out


def flip_rule(X: np.ndarray, t: np.ndarray, period: int) -> np.ndarray:
    """The label the periodic rule gives each sample."""
    task = (t - 1) // period % 2
    return (X[:, 0] > 0).astype(np.int64) ^ task


def test_periodic_stream_arrays() -> None:
    """One row per step, inputs in [-2, -1] or [1, 2], and binary labels."""
    X, y, t = make_periodic(500, random_state=0)
    assert X.shape == (500, 1)
    assert X.dtype == np.float64
    assert np.all((np.abs(X) >= 1) & (np.abs(X) <= 2))
    assert y.dtype == np.int64
    assert set(np.unique(y)) <= {0, 1}
    assert t.dtype == np.int64
    np.testing.assert_array_equal(t, np.arange(1, 501))


def test_periodic_input_distribution() -> None:
    """Each sign of x is drawn half the time, with |x| uniform on [1, 2]."""
    X, _, _ = make_periodic(200_000, random_state=1)
    x = X[:, 0]
    assert (x > 0).mean() == pytest.approx(0.5, abs=0.005)
    assert np.abs(x).mean() == pytest.approx(1.5, abs=0.005)
    assert np.abs(x).var() == pytest.approx(1 / 12, abs=0.002)
    for side in (x[x > 0], -x[x < 0]):
        quartiles = np.quantile(side, [0.25, 0.5, 0.75])
        np.testing.assert_allclose(quartiles, [1.25, 1.5, 1.75], atol=0.01)


@settings(deadline=None, max_examples=40)
@given(
    n_steps=st.integers(1, 120),
    period=st.integers(1, 30),
    seed=st.integers(0, 2**32 - 1),
)
def test_periodic_labels_follow_the_rule(n_steps: int, period: int, seed: int) -> None:
    """Each label, in stream and futures, is the sign of x, flipped in odd blocks."""
    X, y, t, futures = periodic_with_futures(
        n_steps=n_steps,
        period=period,
        checkpoints=[0, n_steps],
        horizon=2 * period + 3,
        n_futures=2,
        random_state=seed,
    )
    np.testing.assert_array_equal(y, flip_rule(X, t, period))
    np.testing.assert_array_equal(
        futures["y"], flip_rule(futures["X"], futures["t"], period)
    )


def test_periodic_blocks_alternate() -> None:
    """Blocks of 20 steps alternate the rule, starting with the sign of x."""
    X, y, _ = make_periodic(100, period=20, random_state=2)
    for block in range(5):
        rows = slice(20 * block, 20 * (block + 1))
        positive = (X[rows, 0] > 0).astype(np.int64)
        expected = positive if block % 2 == 0 else 1 - positive
        np.testing.assert_array_equal(y[rows], expected)


def test_periodic_fixed_seed_and_futures() -> None:
    """A fixed seed reproduces the stream, which does not depend on futures."""
    first = periodic_with_futures(
        n_steps=30, checkpoints=[5, 30], horizon=7, n_futures=3, random_state=3
    )
    second = periodic_with_futures(
        n_steps=30, checkpoints=[5, 30], horizon=7, n_futures=3, random_state=3
    )
    for a, b in zip(first[:3], second[:3], strict=True):
        np.testing.assert_array_equal(a, b)
    for key in first[3]:
        np.testing.assert_array_equal(first[3][key], second[3][key])
    X, y, _ = make_periodic(30, random_state=3)
    np.testing.assert_array_equal(X, first[0])
    np.testing.assert_array_equal(y, first[1])


def test_periodic_future_layout() -> None:
    """Futures are ordered by checkpoint, future, then step, as for make_bernoulli."""
    kwargs: dict[str, Any] = {
        "n_steps": 12,
        "checkpoints": [0, 4, 12],
        "horizon": 5,
        "n_futures": 3,
        "random_state": 4,
    }
    periodic = periodic_with_futures(**kwargs)[3]
    bernoulli = with_futures(**kwargs)[3]
    for key in ("t", "checkpoint", "future"):
        np.testing.assert_array_equal(periodic[key], bernoulli[key])
    assert periodic["X"].shape == (3 * 3 * 5, 1)
    assert np.all((np.abs(periodic["X"]) >= 1) & (np.abs(periodic["X"]) <= 2))
    draws = periodic["X"][:, 0].reshape(3, 3, 5)
    for c in range(3):
        for a in range(3):
            for b in range(a + 1, 3):
                assert not np.array_equal(draws[c, a], draws[c, b])


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"n_steps": 0}, ValueError),
        ({"n_steps": 5, "period": 0}, ValueError),
        ({"n_steps": 5, "period": 2.0}, TypeError),
        ({"n_steps": 5, "period": True}, TypeError),
        ({"n_steps": 5, "horizon": 3}, ValueError),
        ({"n_steps": 5, "checkpoints": [6], "horizon": 3, "n_futures": 2}, ValueError),
    ],
)
def test_periodic_invalid_arguments(
    kwargs: dict[str, Any], error: type[Exception]
) -> None:
    """Invalid arguments raise."""
    with pytest.raises(error):
        make_periodic(**kwargs)


@pytest.mark.parametrize(
    "checkpoints",
    [np.array([1, 20, 2], dtype=np.uint64), np.array([4, 2], dtype=np.uint64)],
)
def test_unsigned_checkpoints_are_checked(checkpoints: Any) -> None:
    """Unsigned checkpoints out of range or out of order raise, not wrap."""
    with pytest.raises(ValueError, match="checkpoints"):
        make_periodic(10, checkpoints=checkpoints, horizon=3, n_futures=2)


def test_bad_futures_leave_the_generator_untouched() -> None:
    """Invalid future arguments raise before any draw from a given generator."""
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="checkpoints"):
        make_periodic(100, checkpoints=[200], horizon=10, n_futures=5, random_state=rng)
    with pytest.raises(ValueError, match="checkpoints"):
        make_bernoulli(
            100, checkpoints=[200], horizon=10, n_futures=5, random_state=rng
        )
    assert rng.random() == np.random.default_rng(0).random()


class _FloatCounts:
    """A distribution whose draws are not whole numbers."""

    def rvs(self, size: int, random_state: Any = None) -> Any:
        return np.full(size, 0.5)


class _NegativeCounts:
    """A distribution whose draws are negative."""

    def rvs(self, size: int, random_state: Any = None) -> Any:
        return np.full(size, -1)


@pytest.mark.parametrize(
    "make", [make_bernoulli, make_periodic, make_linear_drift, make_xor_trunk]
)
def test_fixed_count_per_step(make: Any) -> None:
    """An int count gives that many samples at every step, in step order."""
    X, y, t = make(10, samples_per_step=3, random_state=0)
    assert X.shape[0] == 30
    assert y.shape == (30,)
    np.testing.assert_array_equal(t, np.repeat(np.arange(1, 11), 3))


@pytest.mark.parametrize(
    "make", [make_bernoulli, make_periodic, make_linear_drift, make_xor_trunk]
)
def test_one_sample_per_step_is_the_default(make: Any) -> None:
    """``samples_per_step=1`` draws exactly the default stream."""
    default = make(50, random_state=4)
    single = make(50, samples_per_step=1, random_state=4)
    for a, b in zip(default, single, strict=True):
        np.testing.assert_array_equal(a, b)


def test_poisson_counts_per_step() -> None:
    """A Poisson count varies by step, leaves some steps empty, and has mean 1."""
    from scipy.stats import poisson

    X, y, t = make_periodic(4000, 10, samples_per_step=poisson(1), random_state=0)
    counts = np.bincount(t, minlength=4001)[1:]
    assert np.all(np.diff(t) >= 0)
    assert t.min() >= 1
    assert t.max() <= 4000
    assert X.shape == (t.size, 1)
    assert np.any(counts == 0)
    assert counts.max() >= 3
    assert abs(counts.mean() - 1) < 0.05
    assert abs(np.mean(counts == 0) - np.exp(-1)) < 0.03
    task = (t - 1) // 10 % 2
    np.testing.assert_array_equal(y, (X[:, 0] > 0).astype(np.int64) ^ task)


def test_poisson_futures_and_seed() -> None:
    """Futures draw their counts the same way, and a seed fixes everything."""
    from scipy.stats import poisson

    kwargs: dict[str, Any] = {
        "samples_per_step": poisson(1),
        "checkpoints": [0, 50],
        "horizon": 200,
        "n_futures": 20,
        "random_state": 7,
    }
    first = make_periodic(100, 10, **kwargs)
    second = make_periodic(100, 10, **kwargs)
    for a, b in zip(first[:3], second[:3], strict=True):
        np.testing.assert_array_equal(a, b)
    futures = first[3]
    for key in futures:
        np.testing.assert_array_equal(futures[key], second[3][key])
    offset = futures["t"] - futures["checkpoint"]
    assert offset.min() >= 1
    assert offset.max() <= 200
    cell = (futures["checkpoint"] // 50 * 20 + futures["future"]) * 200 + offset - 1
    counts = np.bincount(cell, minlength=2 * 20 * 200)
    assert np.any(counts == 0)
    assert abs(counts.mean() - 1) < 0.1
    stream = make_periodic(100, 10, samples_per_step=poisson(1), random_state=7)
    for a, b in zip(first[:3], stream, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (0, ValueError),
        (1.5, TypeError),
        (True, TypeError),
        (_FloatCounts(), ValueError),
        (_NegativeCounts(), ValueError),
    ],
)
def test_invalid_samples_per_step(value: Any, error: type[Exception]) -> None:
    """A count below 1, a non-integer, or bad draws are refused."""
    with pytest.raises(error):
        make_periodic(10, samples_per_step=value, random_state=0)


def test_linear_drift_stream_arrays() -> None:
    """One row per step, each x in its step's interval, and binary labels."""
    X, y, t = make_linear_drift(500, random_state=0)
    assert X.shape == (500, 1)
    assert X.dtype == np.float64
    assert y.dtype == np.int64
    np.testing.assert_array_equal(t, np.arange(1, 501))
    offset = X[:, 0] - 0.1 * t
    upper = (offset >= 10) & (offset <= 11)
    lower = (offset >= -11) & (offset <= -10)
    assert np.all(upper | lower)
    np.testing.assert_array_equal(y, lower.astype(np.int64))


def test_linear_drift_input_distribution() -> None:
    """Each interval is drawn half the time, and x is uniform on it."""
    X, _, _ = make_linear_drift(200_000, slope=0.0, random_state=1)
    x = X[:, 0]
    assert (x > 0).mean() == pytest.approx(0.5, abs=0.005)
    for side in (x[x > 0] - 10, x[x < 0] + 11):
        quartiles = np.quantile(side, [0.25, 0.5, 0.75])
        np.testing.assert_allclose(quartiles, [0.25, 0.5, 0.75], atol=0.01)


@settings(deadline=None, max_examples=40)
@given(
    n_steps=st.integers(1, 120),
    slope=st.floats(-1, 1),
    seed=st.integers(0, 2**32 - 1),
)
def test_linear_drift_labels_follow_the_rule(
    n_steps: int, slope: float, seed: int
) -> None:
    """Each label, in stream and futures, is 1 exactly below the boundary."""
    X, y, t, futures = make_linear_drift(
        n_steps,
        slope,
        checkpoints=[0, n_steps],
        horizon=5,
        n_futures=2,
        random_state=seed,
    )
    np.testing.assert_array_equal(y, (X[:, 0] < slope * t).astype(np.int64))
    np.testing.assert_array_equal(
        futures["y"],
        (futures["X"][:, 0] < slope * futures["t"]).astype(np.int64),
    )
    future_offset = futures["X"][:, 0] - slope * futures["t"]
    assert np.all(np.abs(np.abs(future_offset) - 10.5) <= 0.5)


def test_linear_drift_fixed_seed_and_futures() -> None:
    """A fixed seed reproduces the stream, which does not depend on futures."""
    kwargs = {"checkpoints": [0, 25], "horizon": 5, "n_futures": 3}
    first = make_linear_drift(30, samples_per_step=20, random_state=3, **kwargs)
    second = make_linear_drift(30, samples_per_step=20, random_state=3, **kwargs)
    for a, b in zip(first[:3], second[:3], strict=True):
        np.testing.assert_array_equal(a, b)
    for key in first[3]:
        np.testing.assert_array_equal(first[3][key], second[3][key])
    X, y, t = make_linear_drift(30, samples_per_step=20, random_state=3)
    np.testing.assert_array_equal(X, first[0])
    np.testing.assert_array_equal(y, first[1])
    np.testing.assert_array_equal(t, first[2])
    assert first[3]["t"].size == 2 * 3 * 5 * 20


@pytest.mark.parametrize("slope", [np.nan, np.inf, True])
def test_linear_drift_invalid_slope(slope: Any) -> None:
    """A slope that is not a finite number is refused."""
    with pytest.raises(ValueError, match="slope"):
        make_linear_drift(10, slope=slope)


def xor_trunk_bayes(
    X: Any, n_features: int = 51, rotation_state: int = 999, mean_scale: float = 0.5
) -> Any:
    """The Bayes rule's labels for XOR Trunk inputs, with unit noise scale."""
    mean, flipped, variance = _xor_trunk_moments(n_features, mean_scale, 1.0)
    z = X @ _haar_rotation(n_features, rotation_state)
    return (np.abs(z @ (flipped / variance)) > np.abs(z @ (mean / variance))).astype(
        np.int64
    )


def test_xor_trunk_stream_arrays() -> None:
    """The stream has d inputs and a binary label per sample, one per step."""
    X, y, t = make_xor_trunk(40, 7, random_state=0)
    assert X.shape == (40, 7)
    assert X.dtype == np.float64
    assert y.dtype == np.int64
    assert set(np.unique(y)) <= {0, 1}
    np.testing.assert_array_equal(t, np.arange(1, 41))


def test_haar_rotation_is_orthogonal_and_fixed_by_its_seed() -> None:
    """Q is orthogonal, the same for one seed and different for another."""
    q = _haar_rotation(9, 4)
    np.testing.assert_allclose(q @ q.T, np.eye(9), atol=1e-12)
    np.testing.assert_array_equal(q, _haar_rotation(9, 4))
    assert not np.allclose(q, _haar_rotation(9, 5))


def test_xor_trunk_moments() -> None:
    """The means fall as one over the root of 2i + 1, the variances rise as
    one over the root of d - i, and the flipped means negate odd coordinates."""
    mean, flipped, variance = _xor_trunk_moments(4, 0.5, 2.0)
    np.testing.assert_allclose(mean, 0.5 / np.sqrt([1, 3, 5, 7]))
    np.testing.assert_allclose(flipped, mean * [1, -1, 1, -1])
    np.testing.assert_allclose(variance, 4.0 / np.sqrt([4, 3, 2, 1]))


def test_xor_trunk_classes_are_mixtures_of_rotated_trunks() -> None:
    """Rotated back, each class has mean 0 and second moments mu mu^T + Sigma,
    with its own mu, and the classes are balanced."""
    n_features = 5
    X, y, _ = make_xor_trunk(200_000, n_features, random_state=1)
    z = X @ _haar_rotation(n_features, 999)
    mean, flipped, variance = _xor_trunk_moments(n_features, 0.5, 1.0)
    assert abs(y.mean() - 0.5) < 0.005
    for label, center in ((0, mean), (1, flipped)):
        part = z[y == label]
        np.testing.assert_allclose(part.mean(axis=0), 0, atol=0.01)
        second = part.T @ part / len(part)
        expected = np.outer(center, center) + np.diag(variance)
        np.testing.assert_allclose(second, expected, atol=0.02)


@pytest.mark.slow
def test_xor_trunk_bayes_risk_and_chance_for_linear_rules() -> None:
    """At the defaults the Bayes rule errs on about 13% of samples, and a
    linear rule through the origin, fit by least squares, errs on about half."""
    X, y, _ = make_xor_trunk(200_000, random_state=2)
    assert abs(np.mean(xor_trunk_bayes(X) != y) - xor_trunk_bayes_risk()) < 0.004
    w = np.linalg.lstsq(X, 2.0 * y - 1, rcond=None)[0]
    assert abs(np.mean((X @ w > 0) != y) - 0.5) < 0.01


def test_xor_trunk_rotation_is_shared_across_seeds() -> None:
    """Two seeds draw different samples under the same rotation, so the Bayes
    rule for one rotation fits both, and another rotation's does not."""
    for seed in (3, 4):
        X, y, _ = make_xor_trunk(4000, random_state=seed)
        assert np.mean(xor_trunk_bayes(X) != y) < 0.17
        assert np.mean(xor_trunk_bayes(X, rotation_state=1) != y) > 0.3


def test_xor_trunk_fixed_seed_and_futures() -> None:
    """A fixed seed reproduces the stream and its futures, the stream does not
    depend on the futures, and the futures have the shared layout."""
    kwargs: dict[str, Any] = {"n_steps": 20, "n_features": 3, "random_state": 5}
    first = make_xor_trunk(**kwargs, checkpoints=[0, 10], horizon=4, n_futures=2)
    second = make_xor_trunk(**kwargs, checkpoints=[0, 10], horizon=4, n_futures=2)
    assert len(first) == 4
    for a, b in zip(first[:3], second[:3], strict=True):
        np.testing.assert_array_equal(a, b)
    for key in first[3]:
        np.testing.assert_array_equal(first[3][key], second[3][key])
    alone = make_xor_trunk(**kwargs)
    for a, b in zip(first[:3], alone, strict=True):
        np.testing.assert_array_equal(a, b)
    futures = first[3]
    assert futures["X"].shape == (2 * 2 * 4, 3)
    np.testing.assert_array_equal(futures["checkpoint"], np.repeat([0, 10], 8))
    np.testing.assert_array_equal(futures["future"], np.tile(np.repeat([0, 1], 4), 2))
    np.testing.assert_array_equal(
        futures["t"],
        np.concatenate([np.tile(np.arange(1, 5), 2), np.tile(np.arange(11, 15), 2)]),
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mean_scale": 0.0},
        {"noise_scale": -1.0},
        {"mean_scale": np.nan},
        {"noise_scale": True},
    ],
)
def test_xor_trunk_invalid_scales(kwargs: dict[str, Any]) -> None:
    """The scales must be finite and positive."""
    with pytest.raises(ValueError, match="finite positive"):
        make_xor_trunk(10, 3, **kwargs)


def test_xor_trunk_bayes_risk_at_the_defaults() -> None:
    """The closed form at the setting's parameters, and chance with one
    coordinate, where the classes coincide."""
    assert round(xor_trunk_bayes_risk(), 6) == 0.130049
    assert xor_trunk_bayes_risk(1) == 0.5


@pytest.mark.slow
@pytest.mark.parametrize(("n_features", "mean_scale"), [(4, 1.0), (10, 0.7)])
def test_xor_trunk_bayes_risk_matches_the_rule_elsewhere(
    n_features: int, mean_scale: float
) -> None:
    """The closed form matches the Bayes rule's error away from the defaults."""
    X, y, _ = make_xor_trunk(200_000, n_features, mean_scale=mean_scale, random_state=5)
    error = np.mean(xor_trunk_bayes(X, n_features, mean_scale=mean_scale) != y)
    assert abs(error - xor_trunk_bayes_risk(n_features, mean_scale=mean_scale)) < 0.004

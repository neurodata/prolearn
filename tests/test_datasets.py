"""Tests for the simulated streams."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from prolearn.datasets import make_bernoulli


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

"""Generators for simulated streams."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, overload

import numpy as np
from numpy.typing import NDArray

Futures = dict[str, NDArray[Any]]


def _check_count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"{name} must be an integer, not {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1, not {value}")
    return int(value)


SamplesPerStep = int | Any


def _check_samples_per_step(value: object) -> SamplesPerStep:
    """An int count, or a distribution with ``rvs``, such as ``poisson(1)``."""
    if hasattr(value, "rvs"):
        return value
    return _check_count("samples_per_step", value)


def _repeat_by_count(
    samples_per_step: SamplesPerStep,
    rng: np.random.Generator,
    *columns: NDArray[np.int64],
) -> tuple[NDArray[np.int64], ...]:
    """Repeat each step's row by that step's number of samples.

    A fixed count draws nothing from ``rng``, so one sample per step gives the
    same stream as before the count could vary.
    """
    n = columns[0].size
    if isinstance(samples_per_step, int):
        counts = np.full(n, samples_per_step, dtype=np.int64)
    else:
        drawn = np.asarray(samples_per_step.rvs(size=n, random_state=rng))
        counts = drawn.astype(np.int64)
        if drawn.shape != (n,) or np.any(counts != drawn) or np.any(counts < 0):
            raise ValueError("samples_per_step must draw counts of 0 or more")
    return tuple(np.repeat(column, counts) for column in columns)


def _check_checkpoints(checkpoints: Sequence[int], n_steps: int) -> NDArray[np.int64]:
    steps = np.asarray(checkpoints)
    if steps.ndim != 1 or steps.size == 0 or not np.issubdtype(steps.dtype, np.integer):
        raise ValueError("checkpoints must be a nonempty sequence of integers")
    if np.any(steps < 0) or np.any(steps > n_steps):
        raise ValueError(f"checkpoints must lie in 0..{n_steps}")
    steps = steps.astype(np.int64)
    if np.any(np.diff(steps) <= 0):
        raise ValueError("checkpoints must increase strictly")
    return steps


Stream = tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]


def _future_index(
    checkpoints: Sequence[int] | None,
    horizon: int | None,
    n_futures: int | None,
    n_steps: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]] | None:
    """Each future sample's checkpoint, future and step, in the futures' order.

    Rows are ordered by checkpoint, then future, then step. Returns ``None``
    when no futures are asked for. Validates the arguments before any draw,
    so a bad call leaves a given generator untouched.
    """
    if checkpoints is None and horizon is None and n_futures is None:
        return None
    if checkpoints is None or horizon is None or n_futures is None:
        raise ValueError("give checkpoints, horizon and n_futures together, or none")
    starts = _check_checkpoints(checkpoints, n_steps)
    n_ahead = _check_count("horizon", horizon)
    n_draws = _check_count("n_futures", n_futures)
    offsets = np.arange(1, n_ahead + 1, dtype=np.int64)
    checkpoint = np.repeat(starts, n_draws * n_ahead)
    future = np.tile(
        np.repeat(np.arange(n_draws, dtype=np.int64), n_ahead), starts.size
    )
    future_t = checkpoint + np.tile(offsets, starts.size * n_draws)
    return checkpoint, future, future_t


@overload
def make_bernoulli(
    n_steps: int,
    p: float = ...,
    *,
    alternating: bool = ...,
    samples_per_step: SamplesPerStep = ...,
    checkpoints: None = ...,
    horizon: None = ...,
    n_futures: None = ...,
    random_state: int | np.random.Generator | None = ...,
) -> Stream: ...


@overload
def make_bernoulli(
    n_steps: int,
    p: float = ...,
    *,
    alternating: bool = ...,
    samples_per_step: SamplesPerStep = ...,
    checkpoints: Sequence[int],
    horizon: int,
    n_futures: int,
    random_state: int | np.random.Generator | None = ...,
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], Futures]: ...


def make_bernoulli(
    n_steps: int,
    p: float = 0.2,
    *,
    alternating: bool = False,
    samples_per_step: SamplesPerStep = 1,
    checkpoints: Sequence[int] | None = None,
    horizon: int | None = None,
    n_futures: int | None = None,
    random_state: int | np.random.Generator | None = None,
) -> Stream | tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], Futures]:
    r"""Draw a stream of binary labels with a constant input.

    Each step has ``samples_per_step`` samples, with :math:`x_t = 1`. The label is
    :math:`y_t \sim \mathrm{Bernoulli}(p)`. With ``alternating=True``, it is
    :math:`\mathrm{Bernoulli}(p)` at odd :math:`t` and
    :math:`\mathrm{Bernoulli}(1 - p)` at even :math:`t`. The Bayes risk is
    :math:`\min(p, 1 - p)` in both cases, for any weights over the future.

    Parameters
    ----------
    n_steps : int
        The number of steps :math:`T`.
    p : float, default=0.2
        The probability of label 1 at odd steps, and at every step unless
        ``alternating``.
    alternating : bool, default=False
        Use :math:`1 - p` at even steps.
    samples_per_step : int or distribution, default=1
        The number of samples at each step: an int fixes it, and a frozen
        discrete distribution from :mod:`scipy.stats`, such as
        ``scipy.stats.poisson(1)``, draws it afresh at each step, so a step
        may have none. Futures are drawn the same way.
    checkpoints : sequence of int, optional
        The steps from which to draw futures, increasing, in ``0..n_steps``.
        Futures from step 0 start at step 1, before any data.
    horizon : int, optional
        The number of future steps :math:`H` in each future.
    n_futures : int, optional
        The number of futures :math:`K` drawn from each checkpoint.
    random_state : int, numpy.random.Generator or None, default=None
        The seed. The stream is drawn before the futures, so it does not
        depend on whether futures are asked for.

    Returns
    -------
    X : ndarray of shape (n_samples, 1)
        The inputs, all ones, one row per sample.
    y : ndarray of shape (n_samples,)
        The labels, 0 or 1.
    t : ndarray of shape (n_samples,)
        The step of each sample, in ``1..n_steps``, nondecreasing.
    futures : dict
        Returned only when ``checkpoints``, ``horizon`` and ``n_futures`` are
        given. Flat arrays with one row per future sample, ordered by
        checkpoint, then future, then step: ``"X"``, ``"y"``, ``"t"``, the
        sample's step, which runs past ``n_steps`` near the end,
        ``"checkpoint"``, the step it continues from, and ``"future"``, its
        index in ``0..n_futures - 1``.
    """
    n_steps = _check_count("n_steps", n_steps)
    if not 0 <= p <= 1:
        raise ValueError(f"p must lie in [0, 1], not {p}")
    samples_per_step = _check_samples_per_step(samples_per_step)
    index = _future_index(checkpoints, horizon, n_futures, n_steps)
    rng = np.random.default_rng(random_state)

    def draw(steps: NDArray[np.int64]) -> NDArray[np.int64]:
        prob = np.full(steps.shape, p, dtype=np.float64)
        if alternating:
            prob[steps % 2 == 0] = 1 - p
        return (rng.random(steps.shape) < prob).astype(np.int64)

    (t,) = _repeat_by_count(
        samples_per_step, rng, np.arange(1, n_steps + 1, dtype=np.int64)
    )
    X = np.ones((t.size, 1))
    y = draw(t)
    if index is None:
        return X, y, t

    checkpoint, future, future_t = _repeat_by_count(samples_per_step, rng, *index)
    futures: Futures = {
        "X": np.ones((future_t.size, 1)),
        "y": draw(future_t),
        "t": future_t,
        "checkpoint": checkpoint,
        "future": future,
    }
    return X, y, t, futures


@overload
def make_periodic(
    n_steps: int,
    period: int = ...,
    *,
    samples_per_step: SamplesPerStep = ...,
    checkpoints: None = ...,
    horizon: None = ...,
    n_futures: None = ...,
    random_state: int | np.random.Generator | None = ...,
) -> Stream: ...


@overload
def make_periodic(
    n_steps: int,
    period: int = ...,
    *,
    samples_per_step: SamplesPerStep = ...,
    checkpoints: Sequence[int],
    horizon: int,
    n_futures: int,
    random_state: int | np.random.Generator | None = ...,
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], Futures]: ...


def make_periodic(
    n_steps: int,
    period: int = 20,
    *,
    samples_per_step: SamplesPerStep = 1,
    checkpoints: Sequence[int] | None = None,
    horizon: int | None = None,
    n_futures: int | None = None,
    random_state: int | np.random.Generator | None = None,
) -> Stream | tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], Futures]:
    r"""Draw a stream whose label rule flips every ``period`` steps.

    Each step has ``samples_per_step`` samples, each with :math:`x_t` uniform on
    :math:`[-2, -1] \cup [1, 2]`. The task :math:`k(t) = \lfloor (t - 1) / P
    \rfloor \bmod 2` switches every :math:`P` steps, starting at 0, and the
    label is :math:`y_t = \mathbf 1\{x_t > 0\} \oplus k(t)`: the sign of
    :math:`x_t` in task 0 and its opposite in task 1. The label is a function
    of :math:`x_t` and :math:`t`, so the Bayes risk is 0 for any weights over
    the future. A learner that ignores time is right half the time, on average
    over a full cycle of :math:`2P` steps.

    Parameters
    ----------
    n_steps : int
        The number of steps :math:`T`.
    period : int, default=20
        The number of steps :math:`P` between switches.
    samples_per_step : int or distribution, default=1
        The number of samples at each step: an int fixes it, and a frozen
        discrete distribution from :mod:`scipy.stats`, such as
        ``scipy.stats.poisson(1)``, draws it afresh at each step, so a step
        may have none. Futures are drawn the same way.
    checkpoints : sequence of int, optional
        The steps from which to draw futures, increasing, in ``0..n_steps``.
        Futures from step 0 start at step 1, before any data.
    horizon : int, optional
        The number of future steps :math:`H` in each future.
    n_futures : int, optional
        The number of futures :math:`K` drawn from each checkpoint.
    random_state : int, numpy.random.Generator or None, default=None
        The seed. The stream is drawn before the futures, so it does not
        depend on whether futures are asked for.

    Returns
    -------
    X : ndarray of shape (n_samples, 1)
        The inputs, one row per sample.
    y : ndarray of shape (n_samples,)
        The labels, 0 or 1.
    t : ndarray of shape (n_samples,)
        The step of each sample, in ``1..n_steps``, nondecreasing.
    futures : dict
        Returned only when ``checkpoints``, ``horizon`` and ``n_futures`` are
        given. Flat arrays with one row per future sample, ordered by
        checkpoint, then future, then step: ``"X"``, ``"y"``, ``"t"``, the
        sample's step, which runs past ``n_steps`` near the end,
        ``"checkpoint"``, the step it continues from, and ``"future"``, its
        index in ``0..n_futures - 1``.
    """
    n_steps = _check_count("n_steps", n_steps)
    period = _check_count("period", period)
    samples_per_step = _check_samples_per_step(samples_per_step)
    index = _future_index(checkpoints, horizon, n_futures, n_steps)
    rng = np.random.default_rng(random_state)

    def draw(
        steps: NDArray[np.int64],
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        sign = np.where(rng.random(steps.shape) < 0.5, -1.0, 1.0)
        x = sign * (1.0 + rng.random(steps.shape))
        task = (steps - 1) // period % 2
        return x[:, None], (x > 0).astype(np.int64) ^ task

    (t,) = _repeat_by_count(
        samples_per_step, rng, np.arange(1, n_steps + 1, dtype=np.int64)
    )
    X, y = draw(t)
    if index is None:
        return X, y, t

    checkpoint, future, future_t = _repeat_by_count(samples_per_step, rng, *index)
    future_X, future_y = draw(future_t)
    futures: Futures = {
        "X": future_X,
        "y": future_y,
        "t": future_t,
        "checkpoint": checkpoint,
        "future": future,
    }
    return X, y, t, futures


@overload
def make_linear_drift(
    n_steps: int,
    slope: float = ...,
    *,
    samples_per_step: SamplesPerStep = ...,
    checkpoints: None = ...,
    horizon: None = ...,
    n_futures: None = ...,
    random_state: int | np.random.Generator | None = ...,
) -> Stream: ...


@overload
def make_linear_drift(
    n_steps: int,
    slope: float = ...,
    *,
    samples_per_step: SamplesPerStep = ...,
    checkpoints: Sequence[int],
    horizon: int,
    n_futures: int,
    random_state: int | np.random.Generator | None = ...,
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], Futures]: ...


def make_linear_drift(
    n_steps: int,
    slope: float = 0.1,
    *,
    samples_per_step: SamplesPerStep = 1,
    checkpoints: Sequence[int] | None = None,
    horizon: int | None = None,
    n_futures: int | None = None,
    random_state: int | np.random.Generator | None = None,
) -> Stream | tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], Futures]:
    r"""Draw a stream whose two classes drift at a constant rate.

    Each step has ``samples_per_step`` samples. A fair coin picks one of two
    unit intervals, :math:`[\epsilon t + 10, \epsilon t + 11]` or
    :math:`[\epsilon t - 11, \epsilon t - 10]`, and :math:`x_t` is uniform on
    it, with :math:`\epsilon` the ``slope``. The label is
    :math:`y_t = \mathbf 1\{x_t < \epsilon t\}`: 1 on the lower interval and 0
    on the upper. The boundary :math:`\epsilon t` moves at every step and
    never returns. The label is a function of :math:`x_t` and :math:`t`, so
    the Bayes risk is 0 for any weights over the future. This is the
    linear-drift setting of Fig. 3 in Bai et al. (AGI 2025,
    arXiv 2507.07965).

    Parameters
    ----------
    n_steps : int
        The number of steps :math:`T`.
    slope : float, default=0.1
        The drift :math:`\epsilon` of both intervals per step.
    samples_per_step : int or distribution, default=1
        The number of samples at each step: an int fixes it, and a frozen
        discrete distribution from :mod:`scipy.stats`, such as
        ``scipy.stats.poisson(1)``, draws it afresh at each step, so a step
        may have none. Futures are drawn the same way.
    checkpoints : sequence of int, optional
        The steps from which to draw futures, increasing, in ``0..n_steps``.
        Futures from step 0 start at step 1, before any data.
    horizon : int, optional
        The number of future steps :math:`H` in each future.
    n_futures : int, optional
        The number of futures :math:`K` drawn from each checkpoint.
    random_state : int, numpy.random.Generator or None, default=None
        The seed. The stream is drawn before the futures, so it does not
        depend on whether futures are asked for.

    Returns
    -------
    X : ndarray of shape (n_samples, 1)
        The inputs, one row per sample, not rescaled.
    y : ndarray of shape (n_samples,)
        The labels, 0 or 1.
    t : ndarray of shape (n_samples,)
        The step of each sample, in ``1..n_steps``, nondecreasing.
    futures : dict
        Returned only when ``checkpoints``, ``horizon`` and ``n_futures`` are
        given. Flat arrays with one row per future sample, ordered by
        checkpoint, then future, then step: ``"X"``, ``"y"``, ``"t"``, the
        sample's step, which runs past ``n_steps`` near the end,
        ``"checkpoint"``, the step it continues from, and ``"future"``, its
        index in ``0..n_futures - 1``.
    """
    n_steps = _check_count("n_steps", n_steps)
    if isinstance(slope, bool) or not np.isfinite(slope):
        raise ValueError(f"slope must be a finite number, not {slope!r}")
    samples_per_step = _check_samples_per_step(samples_per_step)
    index = _future_index(checkpoints, horizon, n_futures, n_steps)
    rng = np.random.default_rng(random_state)

    def draw(
        steps: NDArray[np.int64],
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        lower = rng.random(steps.shape) < 0.5
        center = slope * steps
        x = center + np.where(lower, -11.0, 10.0) + rng.random(steps.shape)
        return x[:, None], (x < center).astype(np.int64)

    (t,) = _repeat_by_count(
        samples_per_step, rng, np.arange(1, n_steps + 1, dtype=np.int64)
    )
    X, y = draw(t)
    if index is None:
        return X, y, t

    checkpoint, future, future_t = _repeat_by_count(samples_per_step, rng, *index)
    future_X, future_y = draw(future_t)
    futures: Futures = {
        "X": future_X,
        "y": future_y,
        "t": future_t,
        "checkpoint": checkpoint,
        "future": future,
    }
    return X, y, t, futures


@overload
def make_periodic_drift(
    n_steps: int,
    slope: float = ...,
    period: int = ...,
    signal: float = ...,
    *,
    samples_per_step: SamplesPerStep = ...,
    checkpoints: None = ...,
    horizon: None = ...,
    n_futures: None = ...,
    random_state: int | np.random.Generator | None = ...,
) -> Stream: ...


@overload
def make_periodic_drift(
    n_steps: int,
    slope: float = ...,
    period: int = ...,
    signal: float = ...,
    *,
    samples_per_step: SamplesPerStep = ...,
    checkpoints: Sequence[int],
    horizon: int,
    n_futures: int,
    random_state: int | np.random.Generator | None = ...,
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], Futures]: ...


def make_periodic_drift(
    n_steps: int,
    slope: float = 0.1,
    period: int = 20,
    signal: float = 2.0,
    *,
    samples_per_step: SamplesPerStep = 1,
    checkpoints: Sequence[int] | None = None,
    horizon: int | None = None,
    n_futures: int | None = None,
    random_state: int | np.random.Generator | None = None,
) -> Stream | tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], Futures]:
    r"""Draw a stream whose classes drift and whose labels flip periodically.

    Each step has ``samples_per_step`` samples. A fair coin picks a side
    :math:`s_t = \pm 1`, and :math:`x_t = \epsilon t + \mu s_t + \varepsilon_t`,
    with :math:`\epsilon` the ``slope``, :math:`\mu` the ``signal`` and
    :math:`\varepsilon_t` standard normal, as each coordinate of
    :func:`make_block_parity`. So each side is a unit-variance Gaussian
    centered :math:`\mu` above or below the boundary :math:`\epsilon t`, and
    the two overlap. The task :math:`k(t) = \lfloor (t - 1) / P \rfloor \bmod
    2` switches every :math:`P` steps, starting at 0, as in
    :func:`make_periodic`. The label is
    :math:`y_t = \mathbf 1\{s_t = -1\} \oplus k(t)`: 1 below the boundary in
    task 0, and 1 above it in task 1. The boundary moves at every step and
    never returns, and the labels flip every :math:`P` steps. The Bayes rule
    predicts :math:`\mathbf 1\{x_t < \epsilon t\} \oplus k(t)`, and its risk
    is :math:`\Phi(-\mu)` at every step, for any weights over the future.

    Parameters
    ----------
    n_steps : int
        The number of steps :math:`T`.
    slope : float, default=0.1
        The drift :math:`\epsilon` of the boundary per step.
    period : int, default=20
        The number of steps :math:`P` between switches.
    signal : float, default=2.0
        The distance :math:`\mu` of each side's mean from the boundary, in
        units of the noise's standard deviation, at least 0.
    samples_per_step : int or distribution, default=1
        The number of samples at each step: an int fixes it, and a frozen
        discrete distribution from :mod:`scipy.stats`, such as
        ``scipy.stats.poisson(1)``, draws it afresh at each step, so a step
        may have none. Futures are drawn the same way.
    checkpoints : sequence of int, optional
        The steps from which to draw futures, increasing, in ``0..n_steps``.
        Futures from step 0 start at step 1, before any data.
    horizon : int, optional
        The number of future steps :math:`H` in each future.
    n_futures : int, optional
        The number of futures :math:`K` drawn from each checkpoint.
    random_state : int, numpy.random.Generator or None, default=None
        The seed. The stream is drawn before the futures, so it does not
        depend on whether futures are asked for.

    Returns
    -------
    X : ndarray of shape (n_samples, 1)
        The inputs, one row per sample, not rescaled.
    y : ndarray of shape (n_samples,)
        The labels, 0 or 1.
    t : ndarray of shape (n_samples,)
        The step of each sample, in ``1..n_steps``, nondecreasing.
    futures : dict
        Returned only when ``checkpoints``, ``horizon`` and ``n_futures`` are
        given. Flat arrays with one row per future sample, ordered by
        checkpoint, then future, then step: ``"X"``, ``"y"``, ``"t"``, the
        sample's step, which runs past ``n_steps`` near the end,
        ``"checkpoint"``, the step it continues from, and ``"future"``, its
        index in ``0..n_futures - 1``.
    """
    n_steps = _check_count("n_steps", n_steps)
    if isinstance(slope, bool) or not np.isfinite(slope):
        raise ValueError(f"slope must be a finite number, not {slope!r}")
    period = _check_count("period", period)
    if isinstance(signal, bool) or not np.isfinite(signal) or signal < 0:
        raise ValueError(f"signal must be a finite number >= 0, not {signal!r}")
    samples_per_step = _check_samples_per_step(samples_per_step)
    index = _future_index(checkpoints, horizon, n_futures, n_steps)
    rng = np.random.default_rng(random_state)

    def draw(
        steps: NDArray[np.int64],
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        lower = rng.random(steps.shape) < 0.5
        side = np.where(lower, -1.0, 1.0)
        x = slope * steps + signal * side + rng.standard_normal(steps.shape)
        task = (steps - 1) // period % 2
        return x[:, None], lower.astype(np.int64) ^ task

    (t,) = _repeat_by_count(
        samples_per_step, rng, np.arange(1, n_steps + 1, dtype=np.int64)
    )
    X, y = draw(t)
    if index is None:
        return X, y, t

    checkpoint, future, future_t = _repeat_by_count(samples_per_step, rng, *index)
    future_X, future_y = draw(future_t)
    futures: Futures = {
        "X": future_X,
        "y": future_y,
        "t": future_t,
        "checkpoint": checkpoint,
        "future": future,
    }
    return X, y, t, futures


def _haar_rotation(n_features: int, rotation_state: int) -> NDArray[np.float64]:
    """A Haar-random orthogonal matrix, from the QR of a Gaussian matrix.

    Scaling each column of Q by the sign of R's diagonal makes the
    factorization unique, so Q is Haar-distributed (Mezzadri 2007,
    arXiv math-ph/0609050).
    """
    rng = np.random.default_rng(rotation_state)
    q, r = np.linalg.qr(rng.standard_normal((n_features, n_features)))
    return q * np.sign(np.diag(r))


def _xor_trunk_moments(
    n_features: int, mean_scale: float, noise_scale: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Trunk's mean, its copy with odd coordinates flipped, and the variances."""
    i = np.arange(n_features)
    mean = mean_scale / np.sqrt(2 * i + 1)
    flipped = np.where(i % 2 == 0, mean, -mean)
    variance = noise_scale**2 / np.sqrt(n_features - i)
    return mean, flipped, variance


@overload
def make_xor_trunk(
    n_steps: int,
    n_features: int = ...,
    *,
    mean_scale: float = ...,
    noise_scale: float = ...,
    rotation_state: int = ...,
    samples_per_step: SamplesPerStep = ...,
    checkpoints: None = ...,
    horizon: None = ...,
    n_futures: None = ...,
    random_state: int | np.random.Generator | None = ...,
) -> Stream: ...


@overload
def make_xor_trunk(
    n_steps: int,
    n_features: int = ...,
    *,
    mean_scale: float = ...,
    noise_scale: float = ...,
    rotation_state: int = ...,
    samples_per_step: SamplesPerStep = ...,
    checkpoints: Sequence[int],
    horizon: int,
    n_futures: int,
    random_state: int | np.random.Generator | None = ...,
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], Futures]: ...


def make_xor_trunk(
    n_steps: int,
    n_features: int = 51,
    *,
    mean_scale: float = 0.5,
    noise_scale: float = 1.0,
    rotation_state: int = 999,
    samples_per_step: SamplesPerStep = 1,
    checkpoints: Sequence[int] | None = None,
    horizon: int | None = None,
    n_futures: int | None = None,
    random_state: int | np.random.Generator | None = None,
) -> Stream | tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], Futures]:
    r"""Draw a stream of rotated XOR Trunk samples, the same at every step.

    Trunk (Trunk 1979, IEEE TPAMI) has means :math:`\mu_i = b / \sqrt{2i + 1}`
    and a diagonal covariance :math:`\Sigma_{ii} = \sigma^2 / \sqrt{d - i}`,
    for :math:`i = 0, \dots, d - 1`. Let :math:`\tilde\mu` be :math:`\mu` with
    its odd coordinates negated. Class 0 is the equal mixture of
    :math:`N(\mu, \Sigma)` and :math:`N(-\mu, \Sigma)`, and class 1 that of
    :math:`N(\tilde\mu, \Sigma)` and :math:`N(-\tilde\mu, \Sigma)`, with equal
    priors. Each sample :math:`z` is rotated to :math:`x = Q z` by one
    Haar-random orthogonal :math:`Q`, drawn from ``rotation_state``, so every
    ``random_state`` shares it. Both classes are symmetric about 0, so every
    linear rule is right half the time. The Bayes rule labels :math:`x` as 1
    when :math:`|\tilde\mu^\top \Sigma^{-1} Q^\top x| > |\mu^\top \Sigma^{-1}
    Q^\top x|`, and :func:`xor_trunk_bayes_risk` gives its risk in closed
    form. The samples do not depend on the step, so the Bayes risk is the
    same for any weights over the future.

    Parameters
    ----------
    n_steps : int
        The number of steps :math:`T`.
    n_features : int, default=51
        The dimension :math:`d`.
    mean_scale : float, default=0.5
        The scale :math:`b` of the means.
    noise_scale : float, default=1.0
        The scale :math:`\sigma` of the standard deviations.
    rotation_state : int, default=999
        The seed of the rotation :math:`Q`.
    samples_per_step : int or distribution, default=1
        The number of samples at each step: an int fixes it, and a frozen
        discrete distribution from :mod:`scipy.stats`, such as
        ``scipy.stats.poisson(1)``, draws it afresh at each step, so a step
        may have none. Futures are drawn the same way.
    checkpoints : sequence of int, optional
        The steps from which to draw futures, increasing, in ``0..n_steps``.
        Futures from step 0 start at step 1, before any data.
    horizon : int, optional
        The number of future steps :math:`H` in each future.
    n_futures : int, optional
        The number of futures :math:`K` drawn from each checkpoint.
    random_state : int, numpy.random.Generator or None, default=None
        The seed of the samples. The stream is drawn before the futures, so it
        does not depend on whether futures are asked for.

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
        The inputs, one row per sample.
    y : ndarray of shape (n_samples,)
        The labels, 0 or 1.
    t : ndarray of shape (n_samples,)
        The step of each sample, in ``1..n_steps``, nondecreasing.
    futures : dict
        Returned only when ``checkpoints``, ``horizon`` and ``n_futures`` are
        given. Flat arrays with one row per future sample, ordered by
        checkpoint, then future, then step: ``"X"``, ``"y"``, ``"t"``, the
        sample's step, which runs past ``n_steps`` near the end,
        ``"checkpoint"``, the step it continues from, and ``"future"``, its
        index in ``0..n_futures - 1``.
    """
    n_steps = _check_count("n_steps", n_steps)
    n_features = _check_count("n_features", n_features)
    for name, value in (("mean_scale", mean_scale), ("noise_scale", noise_scale)):
        if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite positive number, not {value!r}")
    samples_per_step = _check_samples_per_step(samples_per_step)
    index = _future_index(checkpoints, horizon, n_futures, n_steps)
    rotation = _haar_rotation(n_features, rotation_state)
    mean, flipped, variance = _xor_trunk_moments(n_features, mean_scale, noise_scale)
    rng = np.random.default_rng(random_state)

    def draw(
        steps: NDArray[np.int64],
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        n = steps.size
        y = rng.integers(0, 2, n)
        sign = np.where(rng.random(n) < 0.5, -1.0, 1.0)
        centers = np.where(y[:, None] == 0, mean, flipped) * sign[:, None]
        z = centers + rng.standard_normal((n, n_features)) * np.sqrt(variance)
        return z @ rotation.T, y.astype(np.int64)

    (t,) = _repeat_by_count(
        samples_per_step, rng, np.arange(1, n_steps + 1, dtype=np.int64)
    )
    X, y = draw(t)
    if index is None:
        return X, y, t

    checkpoint, future, future_t = _repeat_by_count(samples_per_step, rng, *index)
    future_X, future_y = draw(future_t)
    futures: Futures = {
        "X": future_X,
        "y": future_y,
        "t": future_t,
        "checkpoint": checkpoint,
        "future": future,
    }
    return X, y, t, futures


def _block_sizes(
    n_features: int, min_block_size: int, max_block_size: int
) -> list[int]:
    """Check block parity's arguments and return its block sizes, in order."""
    n_features = _check_count("n_features", n_features)
    low = _check_count("min_block_size", min_block_size)
    high = _check_count("max_block_size", max_block_size)
    if high < low:
        raise ValueError(
            f"max_block_size ({high}) must be at least min_block_size ({low})"
        )
    sizes = list(range(low, high + 1))
    if sum(sizes) > n_features:
        raise ValueError(
            f"blocks of sizes {low} to {high} need {sum(sizes)} coordinates, "
            f"more than n_features ({n_features})"
        )
    return sizes


@overload
def make_block_parity(
    n_steps: int,
    *,
    n_features: int = ...,
    min_block_size: int = ...,
    max_block_size: int = ...,
    signal: float = ...,
    samples_per_step: SamplesPerStep = ...,
    checkpoints: None = ...,
    horizon: None = ...,
    n_futures: None = ...,
    random_state: int | np.random.Generator | None = ...,
) -> Stream: ...


@overload
def make_block_parity(
    n_steps: int,
    *,
    n_features: int = ...,
    min_block_size: int = ...,
    max_block_size: int = ...,
    signal: float = ...,
    samples_per_step: SamplesPerStep = ...,
    checkpoints: Sequence[int],
    horizon: int,
    n_futures: int,
    random_state: int | np.random.Generator | None = ...,
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], Futures]: ...


def make_block_parity(
    n_steps: int,
    *,
    n_features: int = 51,
    min_block_size: int = 2,
    max_block_size: int = 9,
    signal: float = 2.0,
    samples_per_step: SamplesPerStep = 1,
    checkpoints: Sequence[int] | None = None,
    horizon: int | None = None,
    n_futures: int | None = None,
    random_state: int | np.random.Generator | None = None,
) -> Stream | tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], Futures]:
    r"""Draw a stream of block-parity samples, the same at every step.

    The coordinates come in order: one block :math:`B_m` of each size
    :math:`m` from ``min_block_size`` to ``max_block_size``, then noise
    coordinates up to ``n_features`` in all. Each sample draws
    :math:`y \sim \text{Bernoulli}(1/2)` and signs :math:`s_i \in \{-1, 1\}`.
    Within each block the signs are uniform among the patterns whose product
    is :math:`2y - 1`, and the noise coordinates' signs are uniform. Then
    :math:`x_i = \mu s_i + \varepsilon_i` with :math:`\varepsilon_i \sim
    N(0, 1)` i.i.d. and :math:`\mu` the ``signal``.

    Any set of coordinates that holds no whole block has the same
    distribution in both classes, so it says nothing of :math:`y`. With
    blocks of size at least 2, every linear rule is right half the time.

    Each sign has posterior mean :math:`E[s_i \mid x_i] = \tanh(\mu x_i)`,
    and the coordinates are independent, so block :math:`B_m` has
    :math:`T_m(x) = \prod_{i \in B_m} \tanh(\mu x_i)` as the posterior mean
    of :math:`2y - 1`. Used alone, a block of size :math:`m` has Bayes risk
    :math:`(1 - a^m) / 2`, with :math:`a = E|\tanh(\mu V)|` and
    :math:`V \sim N(\mu, 1)`. All blocks together, the Bayes rule labels
    :math:`x` as 1 when :math:`\sum_m \operatorname{artanh} T_m(x) > 0`.
    Its risk has no closed form, and :func:`block_parity_bayes_risk`
    computes it. The samples do not depend on the step, so the Bayes risk is
    the same for any weights over the future. Sparse Parity, in Tomita et al.
    (2020, JMLR), is one block of uniform inputs.

    Parameters
    ----------
    n_steps : int
        The number of steps :math:`T`.
    n_features : int, default=51
        The number of coordinates :math:`d`, blocks and noise together.
    min_block_size : int, default=2
        The size of the first and smallest block.
    max_block_size : int, default=9
        The size of the last and largest block.
    signal : float, default=2.0
        The mean's size :math:`\mu`, in units of the noise's standard
        deviation.
    samples_per_step : int or distribution, default=1
        The number of samples at each step: an int fixes it, and a frozen
        discrete distribution from :mod:`scipy.stats`, such as
        ``scipy.stats.poisson(1)``, draws it afresh at each step, so a step
        may have none. Futures are drawn the same way.
    checkpoints : sequence of int, optional
        The steps from which to draw futures, increasing, in ``0..n_steps``.
        Futures from step 0 start at step 1, before any data.
    horizon : int, optional
        The number of future steps :math:`H` in each future.
    n_futures : int, optional
        The number of futures :math:`K` drawn from each checkpoint.
    random_state : int, numpy.random.Generator or None, default=None
        The seed of the samples. The stream is drawn before the futures, so it
        does not depend on whether futures are asked for.

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
        The inputs, one row per sample.
    y : ndarray of shape (n_samples,)
        The labels, 0 or 1.
    t : ndarray of shape (n_samples,)
        The step of each sample, in ``1..n_steps``, nondecreasing.
    futures : dict
        Returned only when ``checkpoints``, ``horizon`` and ``n_futures`` are
        given. Flat arrays with one row per future sample, ordered by
        checkpoint, then future, then step: ``"X"``, ``"y"``, ``"t"``, the
        sample's step, which runs past ``n_steps`` near the end,
        ``"checkpoint"``, the step it continues from, and ``"future"``, its
        index in ``0..n_futures - 1``.

    Raises
    ------
    ValueError
        If ``max_block_size`` is below ``min_block_size``, or the blocks need
        more than ``n_features`` coordinates.
    """
    n_steps = _check_count("n_steps", n_steps)
    sizes = _block_sizes(n_features, min_block_size, max_block_size)
    n_features = int(n_features)
    if isinstance(signal, bool) or not np.isfinite(signal) or signal <= 0:
        raise ValueError(f"signal must be a finite positive number, not {signal!r}")
    samples_per_step = _check_samples_per_step(samples_per_step)
    index = _future_index(checkpoints, horizon, n_futures, n_steps)
    # The last coordinate of each block, whose sign makes the product.
    lasts = np.cumsum(sizes) - 1
    starts = lasts - np.array(sizes) + 1
    rng = np.random.default_rng(random_state)

    def draw(
        steps: NDArray[np.int64],
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        n = steps.size
        y = rng.integers(0, 2, n)
        signs = np.where(rng.random((n, n_features)) < 0.5, -1.0, 1.0)
        for start, last in zip(starts, lasts, strict=True):
            rest = np.prod(signs[:, start:last], axis=1)
            signs[:, last] = (2.0 * y - 1.0) * rest
        X = signal * signs + rng.standard_normal((n, n_features))
        return X, y.astype(np.int64)

    (t,) = _repeat_by_count(
        samples_per_step, rng, np.arange(1, n_steps + 1, dtype=np.int64)
    )
    X, y = draw(t)
    if index is None:
        return X, y, t

    checkpoint, future, future_t = _repeat_by_count(samples_per_step, rng, *index)
    future_X, future_y = draw(future_t)
    futures: Futures = {
        "X": future_X,
        "y": future_y,
        "t": future_t,
        "checkpoint": checkpoint,
        "future": future,
    }
    return X, y, t, futures


def _normal_cdf(x: float) -> float:
    """The standard normal CDF."""
    return 0.5 * math.erfc(-x / math.sqrt(2))


def xor_trunk_bayes_risk(
    n_features: int = 51, *, mean_scale: float = 0.5, noise_scale: float = 1.0
) -> float:
    r"""The Bayes risk of :func:`make_xor_trunk`, in closed form.

    The rotation does not change it, so take :math:`Q = I`. With :math:`w =
    \Sigma^{-1} \mu`, let :math:`u` and :math:`v` sum :math:`w_i z_i` over the
    even and the odd coordinates, counted from 0. The Bayes rule labels
    :math:`z` as 1 when :math:`u` and :math:`v` differ in sign. Given the class
    and the mixture's sign, :math:`u` and :math:`v` are independent normals,
    because they share no coordinate and :math:`\Sigma` is diagonal. Their
    means are :math:`\pm a` and :math:`\pm b`, with the mixture's sign, and
    their variances :math:`a` and :math:`b`, where :math:`a` and :math:`b` sum
    :math:`\mu_i^2 / \sigma_i^2` over the even and the odd coordinates. The
    rule errs when exactly one of them has the wrong sign, so with :math:`p =
    \Phi(-\sqrt a)` and :math:`q = \Phi(-\sqrt b)` the risk is
    :math:`p(1 - q) + q(1 - p)`.

    Parameters
    ----------
    n_features : int, default=51
        The dimension :math:`d`.
    mean_scale : float, default=0.5
        The scale :math:`b` of the means.
    noise_scale : float, default=1.0
        The scale :math:`\sigma` of the standard deviations.

    Returns
    -------
    float
        The Bayes risk.
    """
    n_features = _check_count("n_features", n_features)
    mean, _, variance = _xor_trunk_moments(n_features, mean_scale, noise_scale)
    snr = mean**2 / variance
    p = _normal_cdf(-math.sqrt(float(snr[0::2].sum())))
    q = _normal_cdf(-math.sqrt(float(snr[1::2].sum())))
    return p * (1 - q) + q * (1 - p)


def _normal_cdfs(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """The standard normal CDF, elementwise."""
    return 0.5 * np.vectorize(math.erfc)(-np.asarray(x, dtype=float) / math.sqrt(2))


def _convolve(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """The full linear convolution of two nonnegative arrays, by FFT."""
    n = a.size + b.size - 1
    size = 1 << (n - 1).bit_length()
    out = np.fft.irfft(np.fft.rfft(a, size) * np.fft.rfft(b, size), size)[:n]
    return np.clip(out, 0.0, None)


def block_parity_bayes_risk(
    n_features: int = 51,
    *,
    min_block_size: int = 2,
    max_block_size: int = 9,
    signal: float = 2.0,
    log_step: float = 1e-4,
    log_floor: float = -30.0,
    score_step: float = 1e-3,
) -> float:
    r"""The Bayes risk of :func:`make_block_parity`, to about :math:`10^{-5}`.

    Given :math:`y = 1`, every block's sign product is 1, so with
    :math:`v_i = s_i x_i \sim N(\mu, 1)` i.i.d., each block's statistic is
    :math:`T_m = \prod_{i \in B_m} \tanh(\mu v_i)`, the blocks are
    independent, and the risk is :math:`P(\sum_m \operatorname{artanh} T_m
    < 0)`. The noise coordinates do not enter. For one block of size
    :math:`m` it is :math:`(1 - a^m) / 2`, with :math:`a = E|\tanh(\mu V)|`
    and :math:`V \sim N(\mu, 1)`. With ``min_block_size`` and
    ``max_block_size`` both :math:`m`, this computes that formula, with
    :math:`a` by quadrature, so the grid arguments do not enter. For several
    blocks, this computes it on grids: the law of the sign and
    the log of :math:`|\tanh(\mu v)|` for one coordinate, convolved within
    each block, mapped to :math:`\operatorname{artanh} T_m`, and convolved
    across blocks. The error comes from the grids' steps, not from sampling.

    Parameters
    ----------
    n_features : int, default=51
        The number of coordinates :math:`d`, blocks and noise together. It
        does not change the risk, and is checked as
        :func:`make_block_parity` checks it.
    min_block_size : int, default=2
        The size of the smallest block.
    max_block_size : int, default=9
        The size of the largest block.
    signal : float, default=2.0
        The mean's size :math:`\mu`.
    log_step, log_floor : float, default=1e-4, -30.0
        The step of the grid of :math:`\log|T_m|`, and its lowest value,
        below which mass is dropped.
    score_step : float, default=1e-3
        The step of the grid of :math:`\operatorname{artanh} T_m`.

    Returns
    -------
    float
        The Bayes risk.
    """
    sizes = _block_sizes(n_features, min_block_size, max_block_size)
    if isinstance(signal, bool) or not np.isfinite(signal) or signal <= 0:
        raise ValueError(f"signal must be a finite positive number, not {signal!r}")
    if len(sizes) == 1:
        # One block: (1 - a^m) / 2, with a = E|tanh(mu V)| on a fine grid of V.
        v, step = np.linspace(signal - 14.0, signal + 14.0, 1_400_001, retstep=True)
        density = np.exp(-((v - signal) ** 2) / 2) / math.sqrt(2 * math.pi)
        a = float(np.sum(np.abs(np.tanh(signal * v)) * density) * step)
        return (1 - a ** sizes[0]) / 2
    n_log = round(-log_floor / log_step)
    edges = np.linspace(log_floor, 0.0, n_log + 1)
    # |tanh(mu v)| <= e^L exactly when |v| <= artanh(e^L) / mu.
    reach = np.arctanh(np.minimum(np.exp(edges), 1 - 1e-16)) / signal
    below = _normal_cdf(-signal)
    up = _normal_cdfs(reach - signal) - (1 - _normal_cdf(signal))
    down = below - _normal_cdfs(-reach - signal)
    up -= up[0]
    down -= down[0]
    p_up, p_down = np.diff(up), np.diff(down)
    p_up[-1] += 1 - below - up[-1]
    p_down[-1] += below - down[-1]
    centers = (edges[:-1] + edges[1:]) / 2
    magnitude = np.arctanh(np.minimum(np.exp(centers), 1 - 1e-16))
    reach_score = float(magnitude.max()) + score_step
    n_score = 2 * math.ceil(reach_score / score_step) + 1
    zero = n_score // 2
    total = np.ones(1)
    origin = 0
    for size in sizes:
        positive, negative = p_up.copy(), p_down.copy()
        for _ in range(size - 1):
            positive, negative = (
                (_convolve(positive, p_up) + _convolve(negative, p_down))[-n_log:],
                (_convolve(positive, p_down) + _convolve(negative, p_up))[-n_log:],
            )
        score = np.zeros(n_score)
        at = zero + np.rint(magnitude / score_step).astype(int)
        np.add.at(score, at, positive)
        np.add.at(score, 2 * zero - at, negative)
        total = _convolve(total, score)
        origin += zero
    return float(total[:origin].sum() + total[origin] / 2)


def _hierarchical_step(
    task: NDArray[np.int64], index: int, period: int, draws: NDArray[np.float64]
) -> NDArray[np.int64]:
    """The tasks at the step after ``index``, counted from 0, as the code of De
    Silva et al. (2024) moves them, with one uniform draw per path."""
    task = task.copy()
    if (index + 1) % period == 0:
        task[:] = 0
    elif (index + 1) % (period // 2) == 0:
        task[:] = 1
    switch = draws < 0.2
    low = task <= 1
    task[switch & low] = 2 - task[switch & low]
    task[switch & ~low] = 4 - task[switch & ~low]
    return task


def _hierarchical_tasks(
    rng: np.random.Generator,
    period: int,
    start: NDArray[np.int64] | None,
    first: int,
    n_steps: int,
    n_paths: int,
) -> NDArray[np.int64]:
    """``n_paths`` paths of tasks at the steps ``first + 1`` to ``first +
    n_steps``, counted from 1, one row per path.

    Each path continues from its entry of ``start``, the task at step
    ``first``. With no ``start``, the path begins at step 1 with task 0.
    """
    tasks = np.empty((n_paths, n_steps), dtype=np.int64)
    if start is None:
        current = np.zeros(n_paths, dtype=np.int64)
    else:
        current = _hierarchical_step(start, first - 1, period, rng.random(n_paths))
    for column in range(n_steps):
        tasks[:, column] = current
        if column + 1 < n_steps:
            index = first + column
            current = _hierarchical_step(current, index, period, rng.random(n_paths))
    return tasks


@overload
def make_hierarchical_markov(
    n_steps: int,
    period: int = ...,
    *,
    samples_per_step: SamplesPerStep = ...,
    checkpoints: None = ...,
    horizon: None = ...,
    n_futures: None = ...,
    random_state: int | np.random.Generator | None = ...,
) -> Stream: ...


@overload
def make_hierarchical_markov(
    n_steps: int,
    period: int = ...,
    *,
    samples_per_step: SamplesPerStep = ...,
    checkpoints: Sequence[int],
    horizon: int,
    n_futures: int,
    random_state: int | np.random.Generator | None = ...,
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], Futures]: ...


def make_hierarchical_markov(
    n_steps: int,
    period: int = 20,
    *,
    samples_per_step: SamplesPerStep = 1,
    checkpoints: Sequence[int] | None = None,
    horizon: int | None = None,
    n_futures: int | None = None,
    random_state: int | np.random.Generator | None = None,
) -> Stream | tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], Futures]:
    r"""Draw the hierarchical Markov stream of De Silva et al. (2024).

    This is Scenario 3 of De Silva et al. (NeurIPS 2024, arXiv 2411.00109),
    as its code, ``markov4`` in ``SyntheticScenario3``, draws it. Tasks are
    counted from 0. Step 1 has task 0. Each later step's task comes from the
    step before: at the start of each block of :math:`P` steps it is reset to
    task 0, and halfway through the block to task 1. Then, with probability
    0.2, task 0 moves to task 2. Tasks 1 and 2 keep their task, since the
    code's move maps each to itself. So the first half of a block holds task
    0, or task 2 once a jump has happened, and the second half holds task 1.
    The code's fourth task is never reached.

    Each sample draws :math:`y \sim \text{Bernoulli}(1/2)` and
    :math:`|x_1|, |x_2|` uniform on :math:`[1, 2]`. The quadrant is
    :math:`q = (k + y) \bmod 4`, with signs :math:`(-, +)`, :math:`(-, -)`,
    :math:`(+, -)` and :math:`(+, +)` for :math:`q = 0, 1, 2, 3`. Every
    sample at a step shares its task. Within each half of a block, the
    quadrant fixes the label, so the Bayes risk is 0 for a learner that knows
    the step's place in its block.

    Parameters
    ----------
    n_steps : int
        The number of steps :math:`T`.
    period : int, default=20
        The block length :math:`P`, even. The paper's code uses 20.
    samples_per_step : int or distribution, default=1
        The number of samples at each step: an int fixes it, and a frozen
        discrete distribution from :mod:`scipy.stats`, such as
        ``scipy.stats.poisson(1)``, draws it afresh at each step, so a step
        may have none. Futures are drawn the same way.
    checkpoints : sequence of int, optional
        The steps from which to draw futures, increasing, in ``0..n_steps``.
        Futures from step 0 start at step 1, before any data.
    horizon : int, optional
        The number of future steps :math:`H` in each future.
    n_futures : int, optional
        The number of futures :math:`K` drawn from each checkpoint.
    random_state : int, numpy.random.Generator or None, default=None
        The seed. The stream is drawn before the futures, so it does not
        depend on whether futures are asked for. The draws differ from the
        paper's code, which seeds NumPy's global generator.

    Returns
    -------
    X : ndarray of shape (n_samples, 2)
        The inputs, one row per sample.
    y : ndarray of shape (n_samples,)
        The labels, 0 or 1.
    t : ndarray of shape (n_samples,)
        The step of each sample, in ``1..n_steps``, nondecreasing.
    futures : dict
        Returned only when ``checkpoints``, ``horizon`` and ``n_futures`` are
        given. Flat arrays with one row per future sample, ordered by
        checkpoint, then future, then step: ``"X"``, ``"y"``, ``"t"``, the
        sample's step, which runs past ``n_steps`` near the end,
        ``"checkpoint"``, the step it continues from, and ``"future"``, its
        index in ``0..n_futures - 1``. Each future continues from the
        stream's task at its checkpoint.

    Raises
    ------
    ValueError
        If ``period`` is odd.
    """
    n_steps = _check_count("n_steps", n_steps)
    period = _check_count("period", period)
    if period % 2:
        raise ValueError(f"period must be even, not {period}")
    samples_per_step = _check_samples_per_step(samples_per_step)
    index = _future_index(checkpoints, horizon, n_futures, n_steps)
    rng = np.random.default_rng(random_state)
    signs = np.array([[-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [1.0, 1.0]])

    def draw(
        task: NDArray[np.int64],
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        y = rng.integers(0, 2, task.size).astype(np.int64)
        quadrant = (task + y) % 4
        X = signs[quadrant] * rng.uniform(1.0, 2.0, (task.size, 2))
        return X, y

    path = _hierarchical_tasks(rng, period, None, 0, n_steps, 1)[0]
    steps = np.arange(1, n_steps + 1, dtype=np.int64)
    t, task = _repeat_by_count(samples_per_step, rng, steps, path)
    X, y = draw(task)
    if index is None:
        return X, y, t

    starts = _check_checkpoints(checkpoints, n_steps)  # type: ignore[arg-type]
    n_ahead, n_draws = int(horizon), int(n_futures)  # type: ignore[arg-type]
    paths = []
    for start in starts:
        if start == 0:
            before = None
        else:
            before = np.full(n_draws, path[start - 1], dtype=np.int64)
        paths.append(_hierarchical_tasks(rng, period, before, start, n_ahead, n_draws))
    future_task = np.concatenate(paths).ravel()
    checkpoint, future, future_t, future_task = _repeat_by_count(
        samples_per_step, rng, *index, future_task
    )
    future_X, future_y = draw(future_task)
    futures: Futures = {
        "X": future_X,
        "y": future_y,
        "t": future_t,
        "checkpoint": checkpoint,
        "future": future,
    }
    return X, y, t, futures

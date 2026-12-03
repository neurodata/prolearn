"""A pretrained forecaster reads the history in context and predicts a class."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from prolearn_worker.forecast import ForecasterModel, split_continuations

from prolearn.benchmarks import (
    Chronos2Classifier,
    DeepARClassifier,
    WorkerClassifier,
)
from prolearn.datasets import make_periodic
from prolearn.model_selection import evaluate_over_time
from prolearn.resources import ResourceMeter
from prolearn.weights import UniformWeights

TESTS = Path(__file__).parent


class Recorder(ForecasterModel):
    """Forecast fixed values, and keep what each call was given."""

    def __init__(self, value: float | None = None) -> None:
        super().__init__()
        self.value = value
        self.calls: list[tuple[Any, Any, list[np.ndarray]]] = []

    def forecast(
        self, y: np.ndarray, X: np.ndarray, futures: list[np.ndarray]
    ) -> tuple[list[np.ndarray], float]:
        """Keep the call, and return the fixed value or the first input."""
        self.calls.append((y.copy(), X.copy(), [f.copy() for f in futures]))
        if self.value is not None:
            return [np.full(len(f), self.value) for f in futures], 7.0
        return [f[:, 0].copy() for f in futures], 7.0


def history(n: int, d: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A history of ``n`` steps, one sample each, labeled by the sign."""
    rng = np.random.default_rng(n)
    X = rng.normal(size=(n, d))
    return X, (X[:, 0] > 0).astype(np.int64), np.arange(1, n + 1)


@given(st.lists(st.lists(st.integers(1, 5), max_size=6), max_size=5))
def test_split_continuations_recovers_each_run(gaps: list[list[int]]) -> None:
    """Runs of increasing steps, each starting at step 1, split back."""
    runs = [1 + np.cumsum([0, *g]) for g in gaps]
    steps = np.concatenate(runs) if runs else np.zeros(0, dtype=np.int64)
    parts = split_continuations(steps)
    assert [list(steps[p]) for p in parts] == [list(r) for r in runs]


def test_no_history_predicts_one_half_and_the_first_class() -> None:
    """With no history, every probability is one half, so the first class."""
    model = Recorder(value=0.9)
    model.fit(np.zeros((0, 1)), np.zeros(0, dtype=np.int64), np.zeros(0), [0, 1])
    X = np.ones((4, 1))
    assert np.allclose(model.predict_proba(X, np.array([1, 2, 1, 2])), 0.5)
    assert np.array_equal(model.predict(X, np.array([1, 2, 1, 2])), [0, 0, 0, 0])
    assert model.calls == []
    assert model.count_flops("predict") == 0.0


def test_history_holds_inputs_and_labels_as_the_series() -> None:
    """Perceive keeps the inputs and the labels as a 0-1 series."""
    model = Recorder(value=0.0)
    X, y, t = history(6, d=2)
    labels = np.where(y == 1, "b", "a")
    model.fit(X, labels, t, ["a", "b"])
    model.predict(np.ones((1, 2)), np.array([7]))
    seen_y, seen_X, _ = model.calls[0]
    assert np.array_equal(seen_y, y.astype(float))
    assert np.array_equal(seen_X, X)


def test_continuations_split_and_missing_steps_are_nan() -> None:
    """Each continuation forecasts from the step after the history, with gaps NaN."""
    model = Recorder()
    X, y, t = history(5)
    model.fit(X, y, t, [0, 1])
    rows_t = np.array([6, 7, 8, 6, 7, 8, 9, 7])
    rows_X = np.arange(1.0, 9.0)[:, None]
    p = model.predict_proba(rows_X, rows_t)[:, 1]
    _, _, futures = model.calls[0]
    assert [len(f) for f in futures] == [3, 4, 2]
    assert np.isnan(futures[2][0, 0])
    assert futures[2][1, 0] == 8.0
    # The echoed inputs, clipped to the interval from 0 to 1.
    assert np.allclose(p, np.clip(rows_X[:, 0], 0, 1))


@pytest.mark.parametrize(
    ("value", "label"), [(1.7, 1), (0.51, 1), (0.5, 0), (-0.2, 0), (0.1, 0)]
)
def test_the_median_is_clipped_and_thresholded(value: float, label: int) -> None:
    """A forecast above one half predicts the second class, after clipping."""
    model = Recorder(value=value)
    X, y, t = history(3)
    model.fit(X, y, t, [0, 1])
    assert model.predict(np.zeros((1, 1)), np.array([4]))[0] == label
    p = model.predict_proba(np.zeros((1, 1)), np.array([4]))
    assert np.allclose(p, [[1 - np.clip(value, 0, 1), np.clip(value, 0, 1)]])


def test_partial_fit_extends_the_history_and_fit_replaces_it() -> None:
    """partial_fit adds steps, and fit starts the history again."""
    model = Recorder(value=0.0)
    X, y, t = history(6)
    model.partial_fit(X[:3], y[:3], t[:3], [0, 1])
    model.partial_fit(X[3:], y[3:], t[3:])
    assert np.array_equal(model.history_t, t)
    model.fit(X[:2], y[:2], t[:2], [0, 1])
    assert np.array_equal(model.history_t, t[:2])
    assert model.state_bytes() == X[:2].nbytes + 2 * 8 + t[:2].nbytes


def test_fit_and_predict_report_their_flops() -> None:
    """A fit takes no FLOPs, and a prediction those of its forecast."""
    model = Recorder(value=0.0)
    X, y, t = history(3)
    model.fit(X, y, t, [0, 1])
    assert model.count_flops("fit") == 0.0
    model.predict(np.zeros((1, 1)), np.array([4]))
    assert model.count_flops("predict") == 7.0


@pytest.mark.parametrize(
    ("steps", "message"),
    [(np.array([1, 3]), "one sample at each step"), (np.array([1, 1]), "one sample")],
)
def test_the_history_needs_one_sample_per_step(steps: Any, message: str) -> None:
    """A history with a gap or a repeated step is refused."""
    with pytest.raises(ValueError, match=message):
        Recorder().fit(np.zeros((2, 1)), np.zeros(2), steps, [0, 1])


def test_refuses_more_than_two_classes_and_a_continuation_in_the_past() -> None:
    """Only two classes, and no continuation may start within the history."""
    X, y, t = history(4)
    with pytest.raises(ValueError, match="two classes"):
        Recorder().fit(X, y, t, [0, 1, 2])
    model = Recorder()
    model.fit(X, y, t, [0, 1])
    with pytest.raises(ValueError, match="within the history"):
        model.predict(np.zeros((1, 1)), np.array([4]))
    with pytest.raises(ValueError, match="outside classes"):
        model.partial_fit(np.zeros((1, 1)), np.array([5]), np.array([5]))


class EchoWorker(WorkerClassifier):
    """The fake forecaster in ``tests/worker/forecaster.py``."""

    worker_name = "worker"
    worker_script = "forecaster.py"

    def __init__(
        self,
        *,
        benchmarks_dir: str | Path | None = TESTS,
        timeout: float | None = 120.0,
        log_file: str | Path | None = None,
    ) -> None:
        super().__init__(
            benchmarks_dir=benchmarks_dir, timeout=timeout, log_file=log_file
        )


needs_uv = pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")


@needs_uv
@pytest.mark.slow
def test_a_forecaster_runs_through_evaluate_over_time_in_batch_mode() -> None:
    """Through the worker, it predicts each continuation from its checkpoint."""
    X, y, t, futures = make_periodic(
        30, 4, checkpoints=[0, 10, 20], horizon=5, n_futures=3, random_state=0
    )
    with EchoWorker() as model, ResourceMeter() as meter:
        series = evaluate_over_time(
            model, X, y, t, futures, UniformWeights(5), mode="batch", meter=meter
        )
    assert [entry["t"] for entry in series] == [0, 10, 20]
    # Checkpoint 0 predicts the first class, so its risk is the share of ones.
    zero = futures["checkpoint"] == 0
    share = np.mean(futures["y"][zero] == 1)
    assert series[0]["prospective_risk"] == pytest.approx(share)
    assert series[1]["train_flops"]["value"] == 0.0
    assert series[1]["inference_flops"]["status"] == "estimated"
    assert series[1]["inference_flops"]["value"] > 0


@pytest.mark.skipif(
    not os.environ.get("PROLEARN_TEST_FORECASTERS"),
    reason="set PROLEARN_TEST_FORECASTERS=1: needs the models' weights",
)
@needs_uv
@pytest.mark.parametrize("estimator", [Chronos2Classifier])
def test_each_pretrained_forecaster_predicts_a_short_stream(
    estimator: type[WorkerClassifier],
) -> None:
    """Each real worker starts, forecasts two continuations and closes."""
    X, y, t = history(40)
    with estimator(timeout=600.0) as model:
        model.fit(X, y, t=t, classes=[0, 1])
        steps = np.r_[41:46, 41:46]
        proba = model.predict_proba(np.ones((10, 1)), t=steps)
        assert proba.shape == (10, 2)
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert model.flops_ is not None
        assert model.flops_ > 0
        # The state counts the weights, not the history alone.
        assert model.state_bytes_ is not None
        assert model.state_bytes_ > 100_000_000
        assert model.worker_peak_memory_bytes_ is not None
        assert model.worker_peak_memory_bytes_ > model.state_bytes_ // 2


class Trainer(Recorder):
    """A recorder that trains: it keeps each history it trained on."""

    def __init__(self) -> None:
        super().__init__(value=0.0)
        self.trained: list[tuple[np.ndarray, np.ndarray]] = []

    def train(self, y: np.ndarray, X: np.ndarray) -> float:
        """Keep the history, and count one FLOP per step."""
        self.trained.append((y.copy(), X.copy()))
        return float(y.size)


def test_train_runs_on_each_change_of_the_history() -> None:
    """Train sees the whole history after each fit and partial fit, and a
    fit's FLOPs are its training's."""
    model = Trainer()
    X, y, t = history(8)
    model.fit(X[:5], y[:5], t[:5], [0, 1])
    assert model.count_flops("fit") == 5.0
    model.partial_fit(X[5:], y[5:], t[5:])
    assert model.count_flops("partial_fit") == 8.0
    assert [len(h[0]) for h in model.trained] == [5, 8]
    assert np.array_equal(model.trained[1][0], y.astype(np.float64))
    assert np.array_equal(model.trained[1][1], X)


def test_an_empty_fit_trains_nothing() -> None:
    """With no history, nothing trains and the fit counts no FLOPs."""
    model = Trainer()
    model.fit(np.zeros((0, 1)), np.zeros(0, dtype=np.int64), np.zeros(0), [0, 1])
    assert model.trained == []
    assert model.count_flops("fit") == 0.0


def test_a_pretrained_forecaster_counts_no_training_flops() -> None:
    """The default train keeps the weights and counts no FLOPs."""
    model = Recorder(value=0.0)
    X, y, t = history(4)
    model.fit(X, y, t, [0, 1])
    assert model.count_flops("fit") == 0.0


@pytest.mark.skipif(
    not os.environ.get("PROLEARN_TEST_FORECASTERS"),
    reason="set PROLEARN_TEST_FORECASTERS=1: installs and trains the model",
)
@needs_uv
def test_the_trained_forecaster_trains_and_predicts_a_short_stream() -> None:
    """The DeepAR worker trains a few steps, counts the FLOPs of training
    and forecasting, and forecasts two continuations."""
    X, y, t = history(40)
    with DeepARClassifier(
        horizon=10, input_size=10, max_steps=2, n_threads=1, timeout=600.0
    ) as model:
        model.fit(X, y, t=t, classes=[0, 1])
        assert model.flops_ is not None
        assert model.flops_ > 0
        assert model.n_updates_ == 2
        steps = np.r_[41:46, 43:46]
        proba = model.predict_proba(np.ones((8, 1)), t=steps)
        assert proba.shape == (8, 2)
        assert np.all((proba >= 0) & (proba <= 1))
        assert model.flops_ > 0
        # The forecast is the exact median, not a quantile of samples.
        again = model.predict_proba(np.ones((8, 1)), t=steps)
        assert np.array_equal(proba, again)

"""Tests for evaluating a learner over time.

Each step of the online learner and of the evaluation loop has a property
test, and the whole loop is matched against a slow reference written from
the Algorithms pages.
"""

from __future__ import annotations

import copy
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from reference.online import ParityMemory, reference_evaluate

from prolearn.datasets import make_bernoulli
from prolearn.model_selection import _prospective_risk, evaluate_over_time
from prolearn.resources import ResourceMeter
from prolearn.results import write_result
from prolearn.weights import UniformWeights


class ArrayWeights:
    """Weights given as a list."""

    def __init__(self, values: list[float]) -> None:
        self.values = values

    def to_array(self) -> np.ndarray:
        """Return the weights."""
        return np.asarray(self.values)


def futures_from(rows: list[tuple[int, int, int, int]]) -> dict[str, np.ndarray]:
    """Futures from (checkpoint, future, step, label) rows."""
    table = np.array(rows, dtype=np.int64).reshape(-1, 4)
    return {
        "X": np.ones((len(rows), 1)),
        "y": table[:, 3],
        "t": table[:, 2],
        "checkpoint": table[:, 0],
        "future": table[:, 1],
    }


def stream_from(
    rows: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """X, y and t from (step, label) rows."""
    table = np.array(rows, dtype=np.int64).reshape(-1, 2)
    return np.ones((len(rows), 1)), table[:, 1], table[:, 0]


@st.composite
def problems(draw: Any) -> dict[str, Any]:
    """A small stream with several samples or none per step, and its futures."""
    n_steps = draw(st.integers(1, 8))
    stream = []
    for s in range(1, n_steps + 1):
        for _ in range(draw(st.integers(0, 3))):
            stream.append((s, draw(st.integers(0, 1))))
    horizon = draw(st.integers(1, 4))
    raw = draw(st.lists(st.floats(0.01, 1), min_size=horizon, max_size=horizon))
    ordered = sorted(raw, reverse=True)
    weights = [w / sum(ordered) for w in ordered]
    checkpoints = sorted(draw(st.sets(st.integers(0, n_steps), min_size=1)))
    futures = []
    for c in checkpoints:
        for k in range(draw(st.integers(1, 3))):
            for delta in range(1, horizon + 1):
                # delta 1 always has a sample, so no future is empty
                count = draw(st.integers(1 if delta == 1 else 0, 2))
                for _ in range(count):
                    futures.append((c, k, c + delta, draw(st.integers(0, 1))))
    return {
        "stream": stream,
        "futures": futures,
        "weights": weights,
        "buffer_size": draw(st.integers(1, 5)),
        "buffer_unit": draw(st.sampled_from(["steps", "samples"])),
    }


@settings(deadline=None, max_examples=200)
@given(problems(), st.sampled_from(["online", "batch"]))
@pytest.mark.slow
def test_matches_reference(problem: dict[str, Any], mode: str) -> None:
    """The loop gives the reference's risks on any small stream, in each mode."""
    expected = reference_evaluate(
        ParityMemory(),
        problem["stream"],
        problem["futures"],
        problem["weights"],
        problem["buffer_size"],
        mode,
        problem["buffer_unit"],
    )
    learner = ParityMemory()
    series = evaluate_over_time(
        learner,
        *stream_from(problem["stream"]),
        futures_from(problem["futures"]),
        ArrayWeights(problem["weights"]),
        mode=mode,  # type: ignore[arg-type]
        buffer_size=problem["buffer_size"],
        buffer_unit=problem["buffer_unit"],
        classes=[0, 1],
    )
    assert [r["t"] for r in series] == [r["t"] for r in expected]
    for got, want in zip(series, expected, strict=True):
        assert got["prospective_risk"] == pytest.approx(want["prospective_risk"])
        assert got["instantaneous_risk"] == want["instantaneous_risk"]


@settings(deadline=None, max_examples=100)
@given(problems())
def test_perceive_keeps_the_latest_steps(problem: dict[str, Any]) -> None:
    """online.perceive and online.learn: each step with samples updates on
    every sample of steps t - m + 1 to t, or, counted in samples, on the latest
    max(m, N_t). A step with none makes no update."""
    learner = ParityMemory()
    m = problem["buffer_size"]
    evaluate_over_time(
        learner,
        *stream_from(problem["stream"]),
        futures_from(problem["futures"]),
        ArrayWeights(problem["weights"]),
        buffer_size=m,
        buffer_unit=problem["buffer_unit"],
        classes=[0, 1],
    )
    steps = [s for s, _ in problem["stream"]]
    last = max(steps + [c for c, _, _, _ in problem["futures"]])
    expected: list[list[int]] = [[]]
    seen: list[int] = []
    for t in range(1, last + 1):
        new = [s for s in steps if s == t]
        seen = seen + new
        if problem["buffer_unit"] == "steps":
            seen = [s for s in seen if t - m < s]
        else:
            seen = seen[-max(m, len(new)) :]
        if new:
            expected.append(seen)
    assert learner.received == expected


@settings(deadline=None, max_examples=100)
@given(problems())
def test_batch_perceive_keeps_every_sample(problem: dict[str, Any]) -> None:
    """batch.perceive and batch.learn: each fit gets every sample so far."""
    learner = ParityMemory()
    evaluate_over_time(
        learner,
        *stream_from(problem["stream"]),
        futures_from(problem["futures"]),
        ArrayWeights(problem["weights"]),
        mode="batch",
        classes=[0, 1],
    )
    steps = [s for s, _ in problem["stream"]]
    checkpoints = sorted({c for c, _, _, _ in problem["futures"]})
    expected = [[]] + [
        [s for s in steps if s <= c]
        for c in checkpoints
        if c >= 1 and any(s <= c for s in steps)
    ]
    assert learner.received == expected


def test_batch_learns_only_at_checkpoints() -> None:
    """batch.learn: between checkpoints the parameters stay as they are."""
    X, y, t = stream_from([(1, 1), (2, 0), (3, 1)])
    series = evaluate_over_time(
        ParityMemory(),
        X,
        y,
        t,
        futures_from([(3, 0, 4, 0)]),
        UniformWeights(1),
        mode="batch",
    )
    # No fit before step 3, so step 3 has no instantaneous risk: the learner
    # still holds the parameters from before any data.
    assert series[0]["instantaneous_risk"] is None
    assert series[0]["epochs"] == 1


def test_batch_counts_each_fits_updates() -> None:
    """The updates reading sums the updates of every fit."""
    pytest.importorskip("torch")
    from prolearn.nn import TorchMLPClassifier
    from prolearn.prospective import ProspectiveClassifier

    X, y, t, futures = make_bernoulli(
        6, checkpoints=[2, 4, 6], horizon=2, n_futures=1, random_state=0
    )
    model = TorchMLPClassifier(max_iter=3, tol=-1.0, random_state=0)
    with ResourceMeter() as meter:
        series = evaluate_over_time(
            ProspectiveClassifier(model),
            X,
            y,
            t,
            futures,
            UniformWeights(2),
            mode="batch",
            meter=meter,
        )
    # Each fit has fewer samples than a minibatch, so 3 epochs are 3 steps.
    assert [r["updates"]["value"] for r in series] == [3, 6, 9]
    assert [r["epochs"] for r in series] == [3, 3, 3]


def test_batch_records_epochs_as_null_without_a_fit() -> None:
    """A batch checkpoint with no fit, as at t = 0, records null epochs."""
    X, y, t = stream_from([(1, 1)])
    series = evaluate_over_time(
        ParityMemory(),
        X,
        y,
        t,
        futures_from([(0, 0, 1, 1), (1, 0, 2, 0)]),
        UniformWeights(2),
        mode="batch",
    )
    assert [r["epochs"] for r in series] == [None, 1]


def test_online_records_have_no_epochs() -> None:
    """Online records leave epochs out."""
    X, y, t = stream_from([(1, 1)])
    series = evaluate_over_time(
        ParityMemory(), X, y, t, futures_from([(1, 0, 2, 0)]), UniformWeights(1)
    )
    assert "epochs" not in series[0]


def test_learn_counts_one_update_per_step_with_samples() -> None:
    """online.learn: one update per step with samples, none without."""
    X, y, t = stream_from([(1, 0), (3, 1), (3, 0)])
    with ResourceMeter() as meter:
        series = evaluate_over_time(
            ParityMemory(),
            X,
            y,
            t,
            futures_from([(4, 0, 5, 1)]),
            UniformWeights(1),
            meter=meter,
        )
    # Steps 1 and 3 each update. Steps 2 and 4 have no samples.
    assert series[0]["updates"] == {"value": 2, "status": "measured"}


def test_instantaneous_uses_the_previous_parameters() -> None:
    """Step t is predicted before learning on it."""
    X, y, t = stream_from([(1, 1), (2, 0), (3, 1)])
    series = evaluate_over_time(
        ParityMemory(),
        X,
        y,
        t,
        futures_from([(1, 0, 2, 0), (3, 0, 4, 0)]),
        UniformWeights(1),
    )
    # At step 1 the memory is empty, so it predicts 0 and errs. At step 3 it
    # remembers step 1's label, 1, and is right.
    assert [r["instantaneous_risk"] for r in series] == [1.0, 0.0]


def test_instantaneous_is_null_without_samples() -> None:
    """A checkpoint with no samples has no instantaneous risk."""
    X, y, t = stream_from([(1, 1)])
    series = evaluate_over_time(
        ParityMemory(), X, y, t, futures_from([(2, 0, 3, 1)]), UniformWeights(1)
    )
    assert series[0]["instantaneous_risk"] is None


def test_prospective_equals_test_error_on_iid_data() -> None:
    """Uniform weights on IID data give test error."""
    X, y, t, futures = make_bernoulli(
        5, 0.3, checkpoints=[5], horizon=50, n_futures=40, random_state=0
    )
    learner = ParityMemory()
    series = evaluate_over_time(learner, X, y, t, futures, UniformWeights(50))
    predicted = learner.predict(futures["X"], t=futures["t"])
    test_error = np.mean(predicted != futures["y"])
    assert series[0]["prospective_risk"] == pytest.approx(test_error)


def test_future_indices_may_have_gaps() -> None:
    """A future index with no samples is left out, not counted as NaN."""
    X, y, t = stream_from([(1, 1)])
    series = evaluate_over_time(
        ParityMemory(),
        X,
        y,
        t,
        futures_from([(1, 0, 2, 0), (1, 2, 2, 1)]),
        UniformWeights(1),
    )
    # The memory has seen only an odd step, so it predicts 0 at step 2.
    # Future 0 is right and future 2 is wrong.
    assert series[0]["prospective_risk"] == pytest.approx(0.5)


def test_futures_without_weighted_samples_raise() -> None:
    """Futures whose samples all sit at offsets of zero weight raise."""
    X, y, t = stream_from([(1, 1)])
    with pytest.raises(ValueError, match="no sample at an offset with weight"):
        evaluate_over_time(
            ParityMemory(),
            X,
            y,
            t,
            futures_from([(1, 0, 3, 0)]),
            ArrayWeights([1.0, 0.0]),
        )


def test_record_writes_a_valid_result(tmp_path: Path) -> None:
    """evaluate.record: one record per checkpoint, valid in a result file."""
    X, y, t, futures = make_bernoulli(
        6, checkpoints=[2, 4, 6], horizon=3, n_futures=2, random_state=1
    )
    with ResourceMeter() as meter:
        series = evaluate_over_time(
            ParityMemory(), X, y, t, futures, UniformWeights(3), meter=meter
        )
        resources = meter.resources()
    assert [r["t"] for r in series] == [2, 4, 6]
    result = {
        "schema_version": 2,
        "setting": {"name": "bernoulli", "params": {"n_steps": 6}},
        "reference": {"bayes": {"value": 0.2}, "chance": {"value": 0.5}},
        "resources": resources,
        "runs": [
            {
                "algorithm": "parity memory",
                "family": "test",
                "time_features": None,
                "mode": "online",
                "seed": 1,
                "checkpoints": [2, 4, 6],
                "series": series,
            }
        ],
    }
    write_result(tmp_path / "result.json", result)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"mode": "frozen"}, "mode"),
        ({"buffer_size": 0}, "buffer_size"),
        ({"buffer_size": True}, "buffer_size"),
        ({"buffer_unit": "rows"}, "buffer_unit"),
    ],
)
def test_invalid_arguments(kwargs: dict[str, Any], match: str) -> None:
    """Invalid modes, buffer sizes and buffer units raise."""
    X, y, t = stream_from([(1, 0)])
    with pytest.raises(ValueError, match=match):
        evaluate_over_time(
            ParityMemory(),
            X,
            y,
            t,
            futures_from([(1, 0, 2, 0)]),
            UniformWeights(1),
            **kwargs,
        )


def test_horizon_must_match() -> None:
    """Futures past the weights' horizon raise."""
    X, y, t = stream_from([(1, 0)])
    with pytest.raises(ValueError, match="horizon"):
        evaluate_over_time(
            ParityMemory(), X, y, t, futures_from([(1, 0, 3, 0)]), UniformWeights(1)
        )


def test_steps_must_not_decrease() -> None:
    """The stream must be ordered by step."""
    X, y, t = stream_from([(2, 0), (1, 0)])
    with pytest.raises(ValueError, match="never decrease"):
        evaluate_over_time(
            ParityMemory(), X, y, t, futures_from([(1, 0, 2, 0)]), UniformWeights(1)
        )


@pytest.mark.slow
def test_batch_mlp_learns_alternating_labels_with_time() -> None:
    """The batch MLP with harmonic time features learns parity-flipped labels."""
    pytest.importorskip("torch")
    from prolearn.nn import TorchMLPClassifier
    from prolearn.preprocessing import SinusoidalTimeFeatures
    from prolearn.prospective import ProspectiveClassifier

    X, y, t, futures = make_bernoulli(
        40,
        0.0,
        alternating=True,
        checkpoints=[40],
        horizon=20,
        n_futures=2,
        random_state=0,
    )
    learner = ProspectiveClassifier(
        TorchMLPClassifier(random_state=0), SinusoidalTimeFeatures(n_features=2)
    )
    series = evaluate_over_time(
        learner, X, y, t, futures, UniformWeights(20), mode="batch"
    )
    assert series[0]["prospective_risk"] == 0.0
    assert 1 <= series[0]["epochs"] <= 100


@pytest.mark.slow
def test_online_mlp_reaches_bayes_on_iid_labels() -> None:
    """The online MLP's prospective risk on IID labels nears the Bayes risk."""
    pytest.importorskip("torch")
    from prolearn.nn import TorchMLPClassifier
    from prolearn.prospective import ProspectiveClassifier

    X, y, t, futures = make_bernoulli(
        20, 0.2, checkpoints=[20], horizon=50, n_futures=20, random_state=0
    )
    learner = ProspectiveClassifier(TorchMLPClassifier(random_state=0))
    series = evaluate_over_time(learner, X, y, t, futures, UniformWeights(50))
    assert series[0]["prospective_risk"] == pytest.approx(0.2, abs=0.05)


@pytest.mark.parametrize(
    ("flops", "inference"), [("approximate", "estimated"), ("exact", "measured")]
)
def test_batch_trees_report_their_flops(flops: Any, inference: str) -> None:
    """The trees' own counts reach the readings, with their labels."""
    from prolearn.ensemble import HistGradientBoostingClassifier
    from prolearn.preprocessing import SinusoidalTimeFeatures
    from prolearn.prospective import ProspectiveClassifier

    X, y, t, futures = make_bernoulli(
        80,
        0.0,
        alternating=True,
        checkpoints=[0, 50, 80],
        horizon=10,
        n_futures=2,
        random_state=0,
    )
    learner = ProspectiveClassifier(
        HistGradientBoostingClassifier(early_stopping=True, flops=flops),
        SinusoidalTimeFeatures(n_features=2),
    )
    series = evaluate_over_time(
        learner, X, y, t, futures, UniformWeights(10), mode="batch"
    )
    first, *later = series
    # Before any data the fit and predictions cost nothing, counted exactly.
    assert first["train_flops"] == {"value": 0.0, "status": "measured"}
    assert [r["train_flops"]["status"] for r in later] == ["estimated"] * 2
    assert later[0]["train_flops"]["value"] < later[1]["train_flops"]["value"]
    assert [r["inference_flops"]["status"] for r in later] == [inference] * 2
    # With 50 samples, the trees can split on time and learn the parity.
    assert later[1]["prospective_risk"] == 0.0
    assert 1 <= later[1]["epochs"] <= 100


class LatestLabel:
    """A toy batch learner with a context: predict the latest label it holds.

    It predicts 0 before it holds a label. ``fit`` and ``update_context``
    each record the steps they receive.
    """

    def __init__(self) -> None:
        self.latest = 0
        self.fitted: list[list[int]] = []
        self.spans: list[tuple[int, int] | None] = []
        self.updated: list[list[int]] = []
        self.n_iter_ = 0

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        t: Any,
        span: tuple[int, int] | None = None,
        classes: Any,
    ) -> LatestLabel:
        """Hold the latest label of the samples."""
        self.fitted.append([int(s) for s in t])
        self.spans.append(span)
        self.latest = int(y[-1]) if len(y) else 0
        return self

    def update_context(self, X: Any, y: Any, *, t: Any) -> LatestLabel:
        """Hold the latest label of the new samples."""
        self.updated.append([int(s) for s in t])
        self.latest = int(y[-1])
        return self

    def predict(self, X: Any, *, t: Any) -> np.ndarray:
        """Predict the held label for every query."""
        return np.full(len(t), self.latest)


def test_batch_infer_moves_the_context_between_checkpoints() -> None:
    """batch_transformer.infer: the context takes each step between refits."""
    X, y, t = stream_from([(1, 1), (2, 0), (3, 0), (3, 0), (4, 1), (6, 1)])
    learner = LatestLabel()
    series = evaluate_over_time(
        learner,
        X,
        y,
        t,
        futures_from([(2, 0, 3, 0), (6, 0, 7, 1)]),
        UniformWeights(1),
        mode="batch",
    )
    # Steps 1, 3 and 4 have samples and no refit. Step 5 has no samples.
    assert learner.updated == [[1], [3, 3], [4]]
    assert learner.fitted == [[], [1, 2], [1, 2, 3, 3, 4, 6]]
    # Step 2 comes before the first refit, so it has no instantaneous risk.
    # Step 6 is predicted from step 4's label, 1, though the last refit was at
    # step 2.
    assert [r["instantaneous_risk"] for r in series] == [None, 0.0]


class CountingParity(ParityMemory):
    """ParityMemory that declares FLOPs for each call, as tree learners do."""

    def partial_fit(self, X: Any, y: Any, *, t: Any, classes: Any) -> Any:
        """Learn, then declare 10 FLOPs per sample."""
        super().partial_fit(X, y, t=t, classes=classes)
        self.flops_, self.flops_status_ = 10.0 * len(t), "estimated"
        return self

    def predict(self, X: Any, *, t: Any) -> Any:
        """Predict, then declare one FLOP per sample."""
        guess = super().predict(X, t=t)
        self.flops_, self.flops_status_ = 1.0 * len(t), "estimated"
        return guess


DETERMINISTIC = (
    "t",
    "prospective_risk",
    "instantaneous_risk",
    "train_flops",
    "inference_flops",
    "updates",
    "state_bytes",
)


@settings(deadline=None, max_examples=50)
@given(
    problems(),
    st.sampled_from(["online", "batch"]),
    st.sampled_from([ParityMemory, CountingParity]),
)
def test_on_checkpoint_gets_each_record_as_returned(
    problem: dict[str, Any], mode: str, learner: type
) -> None:
    """on_checkpoint gets each checkpoint's record, in order, as returned."""
    records: list[dict[str, Any]] = []
    series = evaluate_over_time(
        learner(),
        *stream_from(problem["stream"]),
        futures_from(problem["futures"]),
        ArrayWeights(problem["weights"]),
        mode=mode,  # type: ignore[arg-type]
        buffer_size=problem["buffer_size"],
        classes=[0, 1],
        on_checkpoint=records.append,
    )
    assert records == series
    assert all(a is b for a, b in zip(records, series, strict=True))


@settings(deadline=None, max_examples=50)
@given(
    problems(),
    st.sampled_from(["online", "batch"]),
    st.sampled_from([ParityMemory, CountingParity]),
)
def test_on_predictions_recovers_each_risk(
    problem: dict[str, Any], mode: str, learner: type
) -> None:
    """The predicted labels on_predictions gets give back each checkpoint's
    risks, and a run with it keeps the same records."""

    def evaluate(**kwargs: Any) -> list[dict[str, Any]]:
        return evaluate_over_time(
            learner(),
            *stream_from(problem["stream"]),
            futures_from(problem["futures"]),
            ArrayWeights(problem["weights"]),
            mode=mode,  # type: ignore[arg-type]
            buffer_size=problem["buffer_size"],
            classes=[0, 1],
            **kwargs,
        )

    order: list[str] = []
    labels: list[dict[str, Any]] = []

    def predictions(item: dict[str, Any]) -> None:
        order.append("predictions")
        labels.append(item)

    def record(_: dict[str, Any]) -> None:
        order.append("record")

    series = evaluate(on_predictions=predictions, on_checkpoint=record)

    def risks(records: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
        keys = ("t", "prospective_risk", "instantaneous_risk")
        return [tuple(r[k] for k in keys) for r in records]

    assert risks(series) == risks(evaluate())
    assert order == ["predictions", "record"] * len(series)
    futures = futures_from(problem["futures"])
    _, y, t = stream_from(problem["stream"])
    weights = np.asarray(problem["weights"], dtype=np.float64)
    for record, item in zip(series, labels, strict=True):
        assert item["t"] == record["t"]
        rows = futures["checkpoint"] == record["t"]
        wrong = np.asarray(item["predictions"]) != futures["y"][rows]
        offset = futures["t"][rows] - record["t"]
        risk = _prospective_risk(wrong, offset, futures["future"][rows], weights)
        assert risk == pytest.approx(record["prospective_risk"])
        if record["instantaneous_risk"] is None:
            assert item["instantaneous"] is None
        else:
            step = y[t == record["t"]]
            share = float(np.mean(np.asarray(item["instantaneous"]) != step))
            assert share == pytest.approx(record["instantaneous_risk"])


@settings(deadline=None, max_examples=50)
@given(
    problems(),
    st.sampled_from(["online", "batch"]),
    st.sampled_from([ParityMemory, CountingParity]),
)
def test_callback_reports_each_step_and_changes_no_record(
    problem: dict[str, Any], mode: str, learner: type
) -> None:
    """The callback gets one dict per step from 0, with the training totals so
    far and the checkpoint's risks, and the records match a run without it."""

    def evaluate(callback: Any = None) -> list[dict[str, Any]]:
        return evaluate_over_time(
            learner(),
            *stream_from(problem["stream"]),
            futures_from(problem["futures"]),
            ArrayWeights(problem["weights"]),
            mode=mode,  # type: ignore[arg-type]
            buffer_size=problem["buffer_size"],
            classes=[0, 1],
            callback=callback,
        )

    reports: list[dict[str, Any]] = []
    series = evaluate(reports.append)
    plain = evaluate()
    n_steps = max(r["step"] for r in reports)
    assert [r["step"] for r in reports] == list(range(n_steps + 1))
    assert all(r["progress/n_steps"] == n_steps for r in reports)
    seconds = [r["train/seconds"] for r in reports]
    assert seconds == sorted(seconds)
    if learner is CountingParity:
        flops = [r["train/flops"] for r in reports]
        assert flops == sorted(flops)
    else:
        assert not any("train/flops" in r for r in reports)
    by_step = {r["step"]: r for r in reports}
    for record, other in zip(series, plain, strict=True):
        report = by_step[record["t"]]
        assert report["eval/prospective_risk"] == record["prospective_risk"]
        assert report.get("eval/instantaneous_risk") == record["instantaneous_risk"]
        assert report["train/seconds"] == record["train_seconds"]["value"]
        if record["train_flops"]["status"] != "absent":
            assert report["train/flops"] == record["train_flops"]["value"]
        for key in DETERMINISTIC:
            assert record[key] == other[key], key
        assert record.get("epochs") == other.get("epochs")
    checkpoints = {record["t"] for record in series}
    for report in reports:
        if report["step"] not in checkpoints:
            assert not any(key.startswith("eval/") for key in report)


class Stop(Exception):
    """Stands for a kill after a checkpoint is saved."""


def stopped_and_resumed(
    make: Any,
    data: tuple[Any, Any, Any, Any],
    weights: Any,
    n_done: int,
    keep: Any = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Run until ``n_done`` checkpoints are saved, stop, then resume afresh.

    Each checkpoint saves its record and the meter's totals, through JSON as
    a run folder does, and the resumed run starts from the last of them with
    a new learner and a new meter. ``keep``, for an online learner, takes the
    learner at each checkpoint and returns what restores its state into a
    new one.
    """
    saved: list[tuple[dict[str, Any], dict[str, Any]]] = []
    restores: list[Any] = []
    meter = ResourceMeter()
    learner = make()

    def save(record: dict[str, Any]) -> None:
        saved.append((record, meter.state_dict()))
        if keep is not None:
            restores.append(keep(learner))
        if len(saved) == n_done:
            raise Stop

    with pytest.raises(Stop):
        evaluate_over_time(
            learner, *data, weights, meter=meter, on_checkpoint=save, **kwargs
        )
    # A run folder keeps them as JSON.
    saved = json.loads(json.dumps(saved))
    resumed = ResourceMeter()
    resumed.load_state_dict(saved[-1][1])
    records = [record for record, _ in saved]
    fresh = make() if keep is None else restores[-1](make())
    return evaluate_over_time(
        fresh, *data, weights, meter=resumed, resume=records, **kwargs
    )


def assert_sizes_close(
    resumed: list[dict[str, Any]], whole: list[dict[str, Any]]
) -> None:
    """The learner's state size, a pickle's length, is within 2%.

    A pickle's length depends on which objects the state shares, not only on
    their values. Pickling a torch storage names it by its memory address,
    ``str(storage._cdata)`` in torch's legacy save, and a loaded River forest
    holds its own copy of strings an unstopped one shares. So equal states
    can pickle to a few bytes more or less.
    """
    for a, b in zip(resumed, whole, strict=True):
        assert a["state_bytes"]["status"] == b["state_bytes"]["status"]
        if a["state_bytes"]["value"] is not None:
            assert a["state_bytes"]["value"] == pytest.approx(
                b["state_bytes"]["value"], rel=0.02
            )


def kept_in_memory(learner: Any) -> Any:
    """Keep a copy of a toy online learner, as its saved state."""
    copy_ = copy.deepcopy(learner)

    def restore(fresh: Any) -> Any:
        return copy.deepcopy(copy_)

    return restore


def kept_on_disk(root: Path) -> Any:
    """Keep each checkpoint's learner with its save, and restore with load."""
    count = itertools.count()

    def keep(learner: Any) -> Any:
        folder = root / f"learner-{next(count)}"
        learner.save(folder)

        def restore(fresh: Any) -> Any:
            return fresh.load(folder)

        return restore

    return keep


def deterministic(
    series: list[dict[str, Any]], *, size: bool = True
) -> list[dict[str, Any]]:
    """The readings a stopped run must repeat: all but time, energy and peaks.

    Without ``size``, the learner's state size is left out too. The toy
    learners log every call they get, so their size grows with their history.
    """
    keys = [*DETERMINISTIC, "epochs"]
    if not size:
        keys.remove("state_bytes")
    return [{key: record[key] for key in keys if key in record} for record in series]


@settings(deadline=None, max_examples=50)
@given(
    problems(),
    st.sampled_from([ParityMemory, CountingParity, LatestLabel]),
    st.integers(1, 20),
)
def test_a_resumed_batch_run_matches_an_unstopped_one(
    problem: dict[str, Any], learner: type, stop: int
) -> None:
    """evaluate.resume: a batch run stopped after any checkpoint and resumed
    records what an unstopped run records, FLOPs and updates included."""
    data = (*stream_from(problem["stream"]), futures_from(problem["futures"]))
    weights = ArrayWeights(problem["weights"])
    kwargs: dict[str, Any] = {"mode": "batch", "classes": [0, 1]}
    whole = evaluate_over_time(learner(), *data, weights, **kwargs)
    stop = min(stop, len(whole))
    resumed = stopped_and_resumed(learner, data, weights, stop, **kwargs)
    assert deterministic(resumed, size=False) == deterministic(whole, size=False)


@settings(deadline=None, max_examples=50)
@given(
    problems(),
    st.sampled_from([ParityMemory, CountingParity]),
    st.integers(1, 20),
)
def test_a_resumed_online_run_matches_an_unstopped_one(
    problem: dict[str, Any], learner: type, stop: int
) -> None:
    """evaluate.resume: an online run stopped after any checkpoint, whose
    learner is restored to its state there, records what an unstopped run
    records, with the buffer rebuilt from the stream."""
    data = (*stream_from(problem["stream"]), futures_from(problem["futures"]))
    weights = ArrayWeights(problem["weights"])
    kwargs: dict[str, Any] = {
        "mode": "online",
        "classes": [0, 1],
        "buffer_size": problem["buffer_size"],
        "buffer_unit": problem["buffer_unit"],
    }
    whole = evaluate_over_time(learner(), *data, weights, **kwargs)
    stop = min(stop, len(whole))
    resumed = stopped_and_resumed(
        learner, data, weights, stop, keep=kept_in_memory, **kwargs
    )
    assert deterministic(resumed, size=False) == deterministic(whole, size=False)


@pytest.mark.parametrize("stop", [1, 2, 3])
@pytest.mark.parametrize("model", ["mlp", "trees", "transformer"])
def test_a_resumed_run_of_a_real_learner_matches_on_the_cpu(
    model: str, stop: int
) -> None:
    """A stopped and resumed batch run of each kind of learner repeats an
    unstopped run's records exactly on the CPU. The Transformer also moves
    its context between checkpoints. A torch learner's state size need only
    be close, as `assert_sizes_close` says why.
    """
    if model == "trees":
        from prolearn.ensemble import HistGradientBoostingClassifier
        from prolearn.preprocessing import SinusoidalTimeFeatures
        from prolearn.prospective import ProspectiveClassifier

        def make() -> Any:
            return ProspectiveClassifier(
                HistGradientBoostingClassifier(random_state=0),
                SinusoidalTimeFeatures(n_features=2),
            )
    else:
        pytest.importorskip("torch")
        from prolearn.nn import TorchMLPClassifier, TorchTransformerClassifier
        from prolearn.preprocessing import SinusoidalTimeFeatures
        from prolearn.prospective import ProspectiveClassifier

        def make() -> Any:
            if model == "mlp":
                return ProspectiveClassifier(
                    TorchMLPClassifier(random_state=0, max_iter=20),
                    SinusoidalTimeFeatures(n_features=2),
                )
            return TorchTransformerClassifier(
                d_model=16,
                nhead=2,
                num_layers=1,
                dim_feedforward=16,
                context_length=8,
                n_queries=4,
                max_iter=5,
                weights=UniformWeights(5),
                random_state=0,
                device="cpu",
            )

    X, y, t, futures = make_bernoulli(
        30,
        0.2,
        alternating=True,
        checkpoints=[0, 10, 20, 30],
        horizon=5,
        n_futures=2,
        random_state=0,
    )
    data = (X, y, t, futures)
    weights = UniformWeights(5)
    whole = evaluate_over_time(make(), *data, weights, mode="batch")
    resumed = stopped_and_resumed(make, data, weights, stop, mode="batch")
    size = model == "trees"
    assert deterministic(resumed, size=size) == deterministic(whole, size=size)
    assert_sizes_close(resumed, whole)


def test_resume_needs_the_first_checkpoints() -> None:
    """The records to resume from must be the first ones, in order."""
    X, y, t = stream_from([(1, 1), (2, 0), (3, 1)])
    futures = futures_from([(1, 0, 2, 0), (2, 0, 3, 1), (3, 0, 4, 0)])
    with pytest.raises(ValueError, match="the first checkpoints"):
        evaluate_over_time(
            ParityMemory(),
            X,
            y,
            t,
            futures,
            UniformWeights(1),
            mode="batch",
            resume=[{"t": 2}],
        )


def test_resume_with_every_checkpoint_returns_the_records() -> None:
    """When every checkpoint is restored, the records come back unchanged and
    the learner is not fit."""
    X, y, t = stream_from([(1, 1), (2, 0)])
    futures = futures_from([(1, 0, 2, 0), (2, 0, 3, 1)])
    records = [{"t": 1, "mark": "a"}, {"t": 2, "mark": "b"}]
    learner = LatestLabel()
    series = evaluate_over_time(
        learner, X, y, t, futures, UniformWeights(1), mode="batch", resume=records
    )
    assert series == records
    assert learner.fitted == []


def test_a_resumed_run_reports_its_restored_checkpoints_first() -> None:
    """callback gets each restored checkpoint from its record, then every
    later step, so it sees the updates an unstopped run gives it at those
    steps."""
    X, y, t = stream_from([(1, 1), (2, 0), (3, 1), (4, 0)])
    futures = futures_from([(1, 0, 2, 0), (2, 0, 3, 1), (4, 0, 5, 1)])
    kwargs: dict[str, Any] = {"mode": "batch", "classes": [0, 1]}
    whole: list[dict[str, Any]] = []
    evaluate_over_time(
        CountingParity(), X, y, t, futures, UniformWeights(1),
        callback=whole.append, **kwargs,
    )  # fmt: skip
    saved: list[tuple[dict[str, Any], dict[str, Any]]] = []
    meter = ResourceMeter()

    def save(record: dict[str, Any]) -> None:
        saved.append((record, meter.state_dict()))
        if len(saved) == 2:
            raise Stop

    with pytest.raises(Stop):
        evaluate_over_time(
            CountingParity(), X, y, t, futures, UniformWeights(1),
            meter=meter, on_checkpoint=save, **kwargs,
        )  # fmt: skip
    resumed = ResourceMeter()
    resumed.load_state_dict(saved[-1][1])
    seen: list[dict[str, Any]] = []
    evaluate_over_time(
        CountingParity(), X, y, t, futures, UniformWeights(1),
        meter=resumed, resume=[r for r, _ in saved], callback=seen.append,
        **kwargs,
    )  # fmt: skip

    def steady(updates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{k: v for k, v in u.items() if k != "train/seconds"} for u in updates]

    checkpoints = {1, 2, 4}
    expected = [u for u in whole if u["step"] in (1, 2)] + [
        u for u in whole if u["step"] > 2
    ]
    assert [u["step"] for u in seen] == [1, 2, 3, 4]
    assert steady(seen) == steady(expected)
    assert all("eval/prospective_risk" in u for u in seen if u["step"] in checkpoints)


ONLINE = ["mlp", "transformer", "gru", "forest"]


def make_online(model: str) -> Any:
    """A small online learner of each kind the experiments run."""
    from prolearn.preprocessing import SinusoidalTimeFeatures
    from prolearn.prospective import ProspectiveClassifier

    if model == "forest":
        pytest.importorskip("river")
        from prolearn.baselines import ARFClassifier

        return ProspectiveClassifier(
            ARFClassifier(random_state=0, n_models=3), SinusoidalTimeFeatures()
        )
    pytest.importorskip("torch")
    from prolearn.nn import (
        TorchGRUClassifier,
        TorchMLPClassifier,
        TorchTransformerClassifier,
    )

    if model == "mlp":
        return ProspectiveClassifier(
            TorchMLPClassifier(
                solver="adagrad", learning_rate_init=0.1, random_state=0
            ),
            SinusoidalTimeFeatures(n_features=2),
        )
    small = {
        "context_length": 8,
        "n_queries": 4,
        "weights": UniformWeights(5),
        "early_stopping": False,
        "random_state": 0,
    }
    if model == "gru":
        return TorchGRUClassifier(hidden_size=8, **small)
    return TorchTransformerClassifier(
        d_model=16, nhead=2, num_layers=1, dim_feedforward=16, device="cpu", **small
    )


@pytest.mark.parametrize("stop", [1, 2, 3])
@pytest.mark.parametrize("model", ONLINE)
def test_a_resumed_online_run_of_a_real_learner_matches_on_the_cpu(
    model: str, stop: int, tmp_path: Path
) -> None:
    """An online run of each kind of learner, stopped at a checkpoint, saved
    with ``save`` and loaded into a new learner with ``load``, records what
    an unstopped run records on the CPU. The state size need only be close,
    as `assert_sizes_close` says why."""
    X, y, t, futures = make_bernoulli(
        30,
        0.2,
        alternating=True,
        checkpoints=[0, 10, 20, 30],
        horizon=5,
        n_futures=2,
        random_state=0,
    )
    data = (X, y, t, futures)
    weights = UniformWeights(5)
    kwargs: dict[str, Any] = {"mode": "online", "buffer_size": 8}

    def make() -> Any:
        return make_online(model)

    whole = evaluate_over_time(make(), *data, weights, **kwargs)
    resumed = stopped_and_resumed(
        make, data, weights, stop, keep=kept_on_disk(tmp_path), **kwargs
    )
    assert deterministic(resumed, size=False) == deterministic(whole, size=False)
    assert_sizes_close(resumed, whole)


def test_batch_fit_spans_every_step_to_the_checkpoint() -> None:
    """batch.learn: a refit at checkpoint t spans steps 1 to t, though step t
    and the first steps hold no samples."""
    X, y, t = stream_from([(2, 1), (3, 0), (6, 1)])
    learner = LatestLabel()
    evaluate_over_time(
        learner,
        X,
        y,
        t,
        futures_from([(4, 0, 5, 0), (7, 0, 8, 1)]),
        UniformWeights(1),
        mode="batch",
    )
    # The set-up call before step 1 has no span.
    assert learner.fitted == [[], [2, 3], [2, 3, 6]]
    assert learner.spans == [None, (1, 4), (1, 7)]

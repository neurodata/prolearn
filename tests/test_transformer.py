"""Tests for the torch Transformer classifier, one property per step."""

from __future__ import annotations

import copy
import functools
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from prolearn.nn import TorchTransformerClassifier, _device
from prolearn.preprocessing import PolynomialTimeFeatures, SinusoidalTimeFeatures
from prolearn.weights import UniformWeights

torch = pytest.importorskip("torch")

SMALL: dict[str, Any] = {
    "d_model": 16,
    "nhead": 2,
    "num_layers": 1,
    "dim_feedforward": 32,
    "context_length": 8,
    "n_queries": 4,
    "max_iter": 3,
    # Exact results, whatever GPU the test machine has.
    "device": "cpu",
}

MPS = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")


def model(**kwargs: Any) -> TorchTransformerClassifier:
    """A small model, trained on offsets up to 5."""
    settings: dict[str, Any] = {
        **SMALL,
        "weights": UniformWeights(5),
        "random_state": 0,
        **kwargs,
    }
    return TorchTransformerClassifier(**settings)


def stream(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One sample per step, labelled by the sign of x."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 1))
    return X, (X[:, 0] > 0).astype(int), np.arange(1, n + 1)


def test_infer_keeps_the_latest_samples() -> None:
    """Infer: the context is the latest context_length samples of the call."""
    X, y, t = stream(20)
    fitted = model(max_iter=1).fit(X, y, t=t)
    np.testing.assert_array_equal(fitted.context_t_, t[-8:])
    np.testing.assert_array_equal(fitted.context_X_, X[-8:])


def test_learn_needs_a_full_context() -> None:
    """Learn: with context_length samples or fewer, no step is taken."""
    X, y, t = stream(8)
    assert model().fit(X, y, t=t).n_updates_ == 0
    X, y, t = stream(9)
    assert model().fit(X, y, t=t).n_updates_ > 0


class _Decaying:
    """Offset weights that fall with the offset, to tell offsets apart."""

    def __init__(self, horizon: int) -> None:
        self.horizon = horizon

    def to_array(self) -> np.ndarray:
        return 1.0 / np.arange(1, self.horizon + 1)


def _pair_weights(
    steps: np.ndarray, context: int, weights: np.ndarray
) -> dict[tuple[int, int], float]:
    """Every (context end step, query row) term of the loss, by brute force."""
    last = int(steps[-1])
    pairs = {}
    for end in range(int(steps[context - 1]), last):
        for row, step in enumerate(steps):
            offset = int(step) - end
            if 1 <= offset <= weights.size:
                pairs[(end, row)] = float(weights[offset - 1])
    return pairs


@settings(deadline=None, max_examples=25)
@given(
    counts=st.lists(st.integers(0, 3), min_size=10, max_size=40),
    horizon=st.integers(1, 8),
)
def test_learn_draws_valid_pairs(counts: list[int], horizon: int) -> None:
    """Learn: each query comes after a full context, within the horizon."""
    steps = np.repeat(np.arange(1, len(counts) + 1), counts)
    if steps.size <= 8:
        return
    fitted = model(weights=UniformWeights(horizon))
    fitted.fit(np.zeros((steps.size, 1)), np.zeros(steps.size, dtype=int), t=steps)
    ends, totals = fitted._context_weights(steps, int(steps[-1]))
    ends = ends[totals > 0]
    assert np.all(np.searchsorted(steps, ends, side="right") >= 8)
    queries = fitted._draw_pairs(steps, ends, int(steps[-1]))
    gap = steps[queries] - ends[:, None]
    assert np.all((gap >= 1) & (gap <= horizon))


@settings(deadline=None, max_examples=25)
@given(
    counts=st.lists(st.integers(0, 3), min_size=10, max_size=40),
    horizon=st.integers(1, 8),
)
def test_learn_context_weights_sum_the_loss(counts: list[int], horizon: int) -> None:
    """Learn: each context end's weight is its terms' sum in the loss."""
    steps = np.repeat(np.arange(1, len(counts) + 1), counts)
    if steps.size < 8:
        return
    fitted = model(weights=_Decaying(horizon))
    ends, totals = fitted._context_weights(steps, int(steps[-1]))
    pairs = _pair_weights(steps, 8, _Decaying(horizon).to_array())
    expected = dict.fromkeys(ends.tolist(), 0.0)
    for (end, _), weight in pairs.items():
        expected[end] += weight
    np.testing.assert_allclose(totals, [expected[end] for end in ends.tolist()])


def test_learn_draws_queries_by_their_weight() -> None:
    """Learn: given a context end, each query row is drawn by its weight."""
    steps = np.repeat(np.arange(1, 21), [1, 0, 2, 1, 3, 0, 1, 2, 1, 1] * 2)
    weights = _Decaying(5).to_array()
    fitted = model(weights=_Decaying(5), n_queries=200_000)
    fitted._rng = np.random.default_rng(0)
    end = 12
    rows = fitted._draw_pairs(steps, np.array([end]), int(steps[-1]))[0]
    pairs = _pair_weights(steps, 8, weights)
    expected = {row: w for (e, row), w in pairs.items() if e == end}
    total = sum(expected.values())
    found = np.bincount(rows, minlength=steps.size)
    for row in range(steps.size):
        np.testing.assert_allclose(
            found[row] / rows.size, expected.get(row, 0.0) / total, atol=0.005
        )


def test_queries_do_not_see_each_other() -> None:
    """Predict: a query's probabilities do not depend on the other queries."""
    X, y, t = stream(40)
    fitted = model().fit(X, y, t=t)
    queries = np.random.default_rng(1).normal(size=(6, 1))
    steps = np.arange(41, 47)
    together = fitted.predict_proba(queries, t=steps)
    alone = np.vstack(
        [fitted.predict_proba(queries[i : i + 1], t=steps[i : i + 1]) for i in range(6)]
    )
    np.testing.assert_allclose(together, alone, atol=1e-6)


def test_rotary_steps_see_only_offsets() -> None:
    """Predict: shifting every step leaves rotary predictions unchanged."""
    X, y, t = stream(30)
    fitted = model().fit(X, y, t=t)
    queries = np.linspace(-1, 1, 5)[:, None]
    before = fitted.predict_proba(queries, t=np.full(5, 33))
    fitted.context_t_ = fitted.context_t_ + 500
    after = fitted.predict_proba(queries, t=np.full(5, 533))
    np.testing.assert_allclose(before, after, atol=1e-5)


def test_index_positions_ignore_offsets() -> None:
    """Predict: the no-time arm gives a query the same answer at any step."""
    X, y, t = stream(30)
    fitted = model(positions="index").fit(X, y, t=t)
    queries = np.linspace(-1, 1, 5)[:, None]
    near = fitted.predict_proba(queries, t=np.full(5, 31))
    far = fitted.predict_proba(queries, t=np.full(5, 35))
    np.testing.assert_allclose(near, far)


def test_time_features_join_the_tokens() -> None:
    """Predict: with harmonic features, the query's step changes its input."""
    X, y, t = stream(30)
    fitted = model(time_features=SinusoidalTimeFeatures(n_features=4).fit()).fit(
        X, y, t=t
    )
    assert fitted._network["inputs"].in_features == 5


def test_time_features_on_places_see_the_query_step() -> None:
    """Predict: with harmonic features and attention on places, the step counts."""
    X, y, t = stream(30)
    features = SinusoidalTimeFeatures(n_features=4)
    fitted = model(positions="index", time_features=features).fit(X, y, t=t)
    queries = np.linspace(-1, 1, 5)[:, None]
    # Steps 31 and 32 differ in phase. Steps 31 and 35 would not, since the
    # slowest of these features has period 4.
    odd = fitted.predict_proba(queries, t=np.full(5, 31))
    even = fitted.predict_proba(queries, t=np.full(5, 32))
    assert not np.allclose(odd, even)


def _features(fitted: TorchTransformerClassifier) -> Any:
    """The fitted copy of the model's time features."""
    return fitted.time_features_


def _window(fitted: TorchTransformerClassifier) -> Any:
    """The window the model's time features were fit to."""
    return _features(fitted).window_


def test_fit_fits_a_copy_of_the_time_features_to_its_steps() -> None:
    """Learn: fit fits a copy of the time features to its first and last step.

    The features passed in stay unfit, and a later fit refits the copy.
    """
    X, y, t = stream(30)
    features = PolynomialTimeFeatures("monomial", degree=2)
    fitted = model(positions="index", time_features=features).fit(X[5:], y[5:], t=t[5:])
    assert not hasattr(features, "window_")
    assert _window(fitted) == (6.0, 30.0)
    assert fitted._network["inputs"].in_features == 3
    proba = fitted.predict_proba(X[:3], t=np.full(3, 35))
    np.testing.assert_allclose(proba.sum(axis=1), 1, rtol=1e-6)
    assert _window(fitted.fit(X[:10], y[:10], t=t[:10])) == (1.0, 10.0)


def test_partial_fit_fits_the_time_features_to_every_step_seen() -> None:
    """Learn: online, the window starts at the first step seen, past the buffer."""
    X, y, t = stream(40)
    online = model(
        positions="index",
        time_features=PolynomialTimeFeatures("monomial", degree=2),
    )
    for end in range(12, 41, 4):
        part = slice(end - 12, end)
        online.partial_fit(X[part], y[part], t=t[part], classes=[0, 1])
        assert _window(online) == (1.0, float(end))


def test_a_fit_on_no_samples_sets_up_before_the_window_exists() -> None:
    """Learn: set up on no samples, as the loop does before step 1, then fit."""
    X, y, t = stream(20)
    fitted = model(
        positions="index", time_features=PolynomialTimeFeatures("monomial", degree=2)
    ).fit(X[:0], y[:0], t=t[:0], classes=[0, 1])
    assert fitted._network["inputs"].in_features == 3
    assert _window(fitted.fit(X, y, t=t)) == (1.0, 20.0)


class _FitFirst:
    """Time features that must be fit first, and give no n_features."""

    def fit(self, t: Any) -> _FitFirst:
        self.start_ = float(np.min(t))
        return self

    def transform(self, t: Any) -> np.ndarray:
        return (np.asarray(t, dtype=np.float64) - self.start_)[:, None]


def test_set_up_on_no_samples_needs_no_n_features() -> None:
    """Learn: features without n_features also set up on no samples."""
    X, y, t = stream(20)
    online = model(positions="index", time_features=_FitFirst()).partial_fit(
        X[:0], y[:0], t=t[:0], classes=[0, 1]
    )
    assert online._network["inputs"].in_features == 2
    online.partial_fit(X, y, t=t)
    assert _features(online).start_ == 1.0


def test_a_rejected_partial_fit_leaves_the_window() -> None:
    """Learn: a call that fails its checks does not move the window."""
    X, y, t = stream(30)
    online = model(
        positions="index", time_features=PolynomialTimeFeatures("monomial", degree=2)
    ).partial_fit(X[:10], y[:10], t=t[:10], classes=[0, 1])
    with pytest.raises(ValueError, match="columns"):
        online.partial_fit(np.hstack([X, X])[10:], y[10:], t=t[10:])
    assert _window(online) == (1.0, 10.0)


def test_a_loaded_learner_keeps_the_window_it_saved(tmp_path: Path) -> None:
    """Learn: load restores the fitted copy, so the window and predictions resume."""
    X, y, t = stream(30)

    def make() -> TorchTransformerClassifier:
        return model(
            positions="index",
            time_features=PolynomialTimeFeatures("monomial", degree=2),
        )

    online = make().partial_fit(X[:20], y[:20], t=t[:20], classes=[0, 1])
    online.save(tmp_path)
    loaded = make().load(tmp_path)
    assert _window(loaded) == (1.0, 20.0)
    queries = np.linspace(-1, 1, 5)[:, None]
    np.testing.assert_array_equal(
        loaded.predict_proba(queries, t=np.full(5, 25)),
        online.predict_proba(queries, t=np.full(5, 25)),
    )
    loaded.partial_fit(X[20:], y[20:], t=t[20:])
    assert _window(loaded) == (1.0, 30.0)


class _WidthFromWindow:
    """Time features with one column on a short window and two on a long one."""

    def fit(self, t: Any) -> _WidthFromWindow:
        self.span_ = float(np.max(t) - np.min(t))
        return self

    def transform(self, t: Any) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)[:, None]
        return t if self.span_ < 5 else np.hstack([t, t**2])


def test_a_loaded_learner_rebuilds_from_the_window_it_saved(tmp_path: Path) -> None:
    """Learn: load builds the network from the saved fitted copy, not a probe."""
    X, y, t = stream(20)
    online = model(positions="index", time_features=_WidthFromWindow()).partial_fit(
        X, y, t=t, classes=[0, 1]
    )
    assert online._network["inputs"].in_features == 3
    online.save(tmp_path)
    loaded = model(positions="index", time_features=_WidthFromWindow()).load(tmp_path)
    assert loaded._network["inputs"].in_features == 3


def test_harmonic_features_are_unchanged_by_the_fit() -> None:
    """Learn: features with no window compute as given, so seeded fits repeat."""
    X, y, t = stream(30)
    features = SinusoidalTimeFeatures(n_features=4).fit()
    first = model(positions="index", time_features=features).fit(X, y, t=t)
    second = model(positions="index", time_features=features).fit(X, y, t=t)
    queries = np.linspace(-1, 1, 5)[:, None]
    np.testing.assert_array_equal(
        first.predict_proba(queries, t=np.full(5, 31)),
        second.predict_proba(queries, t=np.full(5, 31)),
    )
    np.testing.assert_array_equal(_features(first).transform(t), features.transform(t))


def test_predictions_are_distributions() -> None:
    """Predict: probabilities sum to 1, and labels come from classes_."""
    X, y, t = stream(30)
    fitted = model().fit(X, y, t=t, classes=[0, 1])
    proba = fitted.predict_proba(X[:7], t=np.full(7, 31))
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    assert set(fitted.predict(X[:7], t=np.full(7, 31))) <= {0, 1}


def test_early_stopping_records_its_epochs() -> None:
    """Learn: early stopping refits for the epoch count it chose."""
    X, y, t = stream(60)
    fitted = model(early_stopping=True, max_iter=4).fit(X, y, t=t)
    assert 1 <= fitted.n_iter_ <= 4


def test_seeded_fits_repeat() -> None:
    """A seeded fit gives the same predictions twice."""
    X, y, t = stream(30)
    a = model().fit(X, y, t=t).predict_proba(X[:5], t=np.full(5, 31))
    b = model().fit(X, y, t=t).predict_proba(X[:5], t=np.full(5, 31))
    np.testing.assert_array_equal(a, b)


def test_online_learn_steps_once_with_a_full_context() -> None:
    """Online learn: one step per call, once a full context precedes a query."""
    X, y, t = stream(20)
    online = model().partial_fit(X[:0], y[:0], t=t[:0], classes=[0, 1])
    online.partial_fit(X[:8], y[:8], t=t[:8])
    assert online.n_updates_ == 0
    online.partial_fit(X[:12], y[:12], t=t[:12])
    assert online.n_updates_ == 1


def test_untrained_model_predicts() -> None:
    """Predict: before any step, the initial weights give a distribution."""
    online = model().partial_fit(np.empty((0, 1)), np.empty(0), t=[], classes=[0, 1])
    proba = online.predict_proba(np.ones((3, 1)), t=[1, 2, 3])
    np.testing.assert_allclose(proba.sum(axis=1), 1)


def test_model_pickles() -> None:
    """The model pickles, as the meter measures its size."""
    X, y, t = stream(20)
    fitted = pickle.loads(pickle.dumps(model(max_iter=1).fit(X, y, t=t)))
    assert fitted.predict(X[:2], t=[21, 22]).shape == (2,)


def test_training_needs_weights() -> None:
    """Training without weights over offsets is refused."""
    X, y, t = stream(20)
    with pytest.raises(ValueError, match="weights"):
        model(weights=None).fit(X, y, t=t)


def test_early_stopping_scales_by_the_training_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Learn: the epoch search scales inputs by its training steps alone."""
    X, y, t = stream(60)
    X[48:] += 10.0
    seen: list[tuple[int, float, float]] = []
    score = TorchTransformerClassifier._held_out_losses

    def spy(self: TorchTransformerClassifier, *args: Any) -> np.ndarray:
        seen.append((self._count, float(self._mean[0]), float(self._m2[0])))
        return score(self, *args)

    monkeypatch.setattr(TorchTransformerClassifier, "_held_out_losses", spy)
    model(early_stopping=True, max_iter=2).fit(X, y, t=t)
    assert seen
    train = X[:48, 0]
    for count, mean, m2 in seen:
        assert count == 48
        assert mean == pytest.approx(train.mean())
        assert m2 == pytest.approx(((train - train.mean()) ** 2).sum())


def test_early_stopping_without_reachable_held_out_steps() -> None:
    """Learn: with no held-out step within the horizon, fit trains to plateau."""
    steps = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 21, 22])
    X, y = np.zeros((13, 1)), np.zeros(13, dtype=int)
    stopped = model(early_stopping=True).fit(X, y, t=steps, classes=[0, 1])
    plateau = model().fit(X, y, t=steps, classes=[0, 1])
    assert stopped.n_iter_ == plateau.n_iter_ >= 1
    queries = np.zeros((2, 1))
    np.testing.assert_array_equal(
        stopped.predict_proba(queries, t=[23, 24]),
        plateau.predict_proba(queries, t=[23, 24]),
    )


def test_short_data_still_needs_weights() -> None:
    """Training without weights is refused, even before a full context."""
    X, y, t = stream(4)
    with pytest.raises(ValueError, match="weights"):
        model(weights=None).fit(X, y, t=t)


def test_layers_must_be_positive() -> None:
    """A model needs at least one block."""
    X, y, t = stream(20)
    with pytest.raises(ValueError, match="num_layers"):
        model(num_layers=0).fit(X, y, t=t)


def bad_input_cases() -> list[tuple[str, Any]]:
    """Calls that must be refused, each with the message it raises."""
    X, y, t = stream(20)
    return [
        ("positions", lambda: model(positions="bad").fit(X, y, t=t)),
        ("even integer", lambda: model(d_model=16, nhead=3).fit(X, y, t=t)),
        ("two-dimensional", lambda: model().fit(X[:, 0], y, t=t)),
        ("one step per row", lambda: model().fit(X, y, t=t[:-1])),
        ("one label per row", lambda: model().fit(X, y[:-1], t=t)),
        ("never decrease", lambda: model().fit(X, y, t=t[::-1])),
        ("classes must be given", lambda: model().fit(X[:0], y[:0], t=t[:0])),
        (
            "validation_fraction",
            lambda: model(early_stopping=True, validation_fraction=1.0).fit(X, y, t=t),
        ),
        (
            "validation_loss",
            lambda: model(early_stopping=True, validation_loss="accuracy").fit(
                X, y, t=t
            ),
        ),
        ("first call", lambda: model().partial_fit(X, y, t=t)),
        (
            "never decrease",
            lambda: model().partial_fit(X, y, t=t[::-1], classes=[0, 1]),
        ),
    ]


@pytest.mark.parametrize("case", range(len(bad_input_cases())))
def test_bad_inputs_are_refused(case: int) -> None:
    """Each malformed call raises a ValueError that names the problem."""
    match, call = bad_input_cases()[case]
    with pytest.raises(ValueError, match=match):
        call()


def test_partial_fit_checks_columns_and_labels() -> None:
    """Later calls keep the first call's columns and classes."""
    X, y, t = stream(20)
    online = model().partial_fit(X, y, t=t, classes=[0, 1])
    with pytest.raises(ValueError, match="columns"):
        online.partial_fit(np.hstack([X, X]), y, t=t + 20)
    with pytest.raises(ValueError, match="outside classes_"):
        online.partial_fit(X, np.full(20, 5), t=t + 20)


def test_predict_needs_a_fit() -> None:
    """Predict before fit or partial_fit is refused."""
    with pytest.raises(RuntimeError, match="before predicting"):
        model().predict_proba(np.zeros((1, 1)), t=[1])


def test_predict_no_queries() -> None:
    """Predict: no queries give an empty array with one column per class."""
    X, y, t = stream(20)
    fitted = model().fit(X, y, t=t)
    assert fitted.predict_proba(np.empty((0, 1)), t=[]).shape == (0, 2)


def test_online_skips_queries_without_a_context() -> None:
    """Online learn: samples all at one step give no query a context."""
    X, y, _ = stream(12)
    online = model().partial_fit(X, y, t=np.ones(12, dtype=int), classes=[0, 1])
    assert online.n_updates_ == 0


@settings(deadline=None, max_examples=50)
@given(
    st.integers(0, 12),
    st.lists(st.integers(0, 5), min_size=1, max_size=4),
)
def test_batch_infer_keeps_the_latest_samples_between_refits(
    n_fit: int, sizes: list[int]
) -> None:
    """Batch infer: after updates, the context is the latest samples of all.

    The weights, the input scaler and the update count stay as the fit left
    them.
    """
    X, y, t = stream(n_fit + sum(sizes))
    fitted = model(max_iter=1).fit(X[:n_fit], y[:n_fit], t=t[:n_fit], classes=[0, 1])
    weights = {k: v.clone() for k, v in fitted._network.state_dict().items()}
    scaler = (fitted._count, fitted._mean.copy(), fitted._m2.copy())
    updates = fitted.n_updates_
    start = n_fit
    for size in sizes:
        rows = slice(start, start + size)
        fitted.update_context(X[rows], y[rows], t=t[rows])
        start += size
    np.testing.assert_array_equal(fitted.context_t_, t[-8:])
    np.testing.assert_array_equal(fitted.context_X_, X[-8:])
    np.testing.assert_array_equal(fitted.context_y_, y[-8:])
    for k, v in fitted._network.state_dict().items():
        assert v.equal(weights[k])
    assert fitted._count == scaler[0]
    np.testing.assert_array_equal(fitted._mean, scaler[1])
    np.testing.assert_array_equal(fitted._m2, scaler[2])
    assert fitted.n_updates_ == updates


def test_update_context_changes_predictions() -> None:
    """Predict: a query reads the context that update_context moved."""
    X, y, t = stream(40)
    fitted = model(max_iter=2).fit(X[:20], y[:20], t=t[:20])
    query = (np.ones((1, 1)), [25])
    before = fitted.predict_proba(*query[:1], t=query[1])
    fitted.update_context(X[20:24], 1 - y[20:24], t=t[20:24])
    after = fitted.predict_proba(*query[:1], t=query[1])
    assert not np.allclose(before, after)


def test_update_context_checks_its_inputs() -> None:
    """update_context needs a fit, the fit's columns and classes, and order."""
    X, y, t = stream(20)
    with pytest.raises(RuntimeError, match="before update_context"):
        model().update_context(X, y, t=t)
    fitted = model(max_iter=1).fit(X, y, t=t)
    with pytest.raises(ValueError, match="columns"):
        fitted.update_context(np.hstack([X, X]), y, t=t + 20)
    with pytest.raises(ValueError, match="outside classes_"):
        fitted.update_context(X, np.full(20, 5), t=t + 20)
    with pytest.raises(ValueError, match="precede the context"):
        fitted.update_context(X[:1], y[:1], t=[3])
    with pytest.raises(ValueError, match="never decrease"):
        fitted.update_context(X[:2], y[:2], t=[22, 21])


def _masked_proba(
    fitted: TorchTransformerClassifier, X: np.ndarray, t: np.ndarray
) -> np.ndarray:
    """Predict as before issue 99: one masked sequence per chunk of queries."""
    torch = pytest.importorskip("torch")
    n_context = fitted.context_t_.size
    known_X = np.concatenate([fitted.context_X_, X])
    known_y = np.concatenate([fitted.context_y_, np.zeros(t.size, dtype=np.int64)])
    known_t = np.concatenate([fitted.context_t_, t])
    fitted._network.eval()
    out = []
    with torch.no_grad():
        chunk = fitted._predict_chunk
        for start in range(0, t.size, chunk):
            rows = n_context + np.arange(start, min(start + chunk, t.size))
            sequences = fitted._sequences(
                known_X, known_y, known_t, np.array([n_context]), rows[None]
            )
            logits = fitted._query_logits(sequences)[0]
            out.append(torch.softmax(logits.double(), dim=-1).numpy())
    return np.concatenate(out)


N_QUERIES = 40
"""Queries per check, more than two of :func:`small_chunks`' chunks."""


@pytest.fixture
def small_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Predict and score in chunks of 16 rows, so few queries cross them."""
    from prolearn.nn import _transformer
    from prolearn.nn._context import _ContextClassifier

    monkeypatch.setattr(_transformer, "_PREDICT_CHUNK", 16)
    monkeypatch.setattr(_ContextClassifier, "_predict_chunk", 16)


ARMS = {
    "TF": {"positions": "index"},
    "RoPE-TF": {"positions": "step"},
    "Pro-TF": {"positions": "index", "time_features": "harmonic"},
}


@pytest.mark.parametrize("arm", list(ARMS))
@pytest.mark.parametrize("mode", ["batch", "online"])
@pytest.mark.parametrize("n_context", [0, 5, 16])
def test_predict_keeps_only_the_masked_attention(
    arm: str, mode: str, n_context: int, small_chunks: None
) -> None:
    """Predict: computing only kept attention matches the masked sequence.

    The model trains on a full stream, so attention and the MLP are live,
    and then keeps only its latest ``n_context`` samples, so contexts with
    empty slots and an empty context are checked too.
    """
    fitted = _fitted_arm(arm, mode)
    keep = slice(fitted.context_t_.size - n_context, None)
    fitted.context_X_ = fitted.context_X_[keep]
    fitted.context_y_ = fitted.context_y_[keep]
    fitted.context_t_ = fitted.context_t_[keep]
    rng = np.random.default_rng(1)
    queries = rng.normal(size=(N_QUERIES, 1))
    steps = 41 + rng.integers(0, 5, size=N_QUERIES)
    np.testing.assert_allclose(
        fitted.predict_proba(queries, t=steps),
        _masked_proba(fitted, queries, steps),
        rtol=1e-5,
        atol=1e-6,
    )


def _fitted_arm(arm: str, mode: str) -> TorchTransformerClassifier:
    """One of the six arms, trained on a stream so its weights are live.

    Its classes are 10 and 20, so a label left unencoded would not pass as
    its class index. Each arm trains once per process, and each call gets
    a copy, so a test may change it.
    """
    return copy.deepcopy(_train_arm(arm, mode))


@functools.cache
def _train_arm(arm: str, mode: str) -> TorchTransformerClassifier:
    """Train one of the six arms for :func:`_fitted_arm`."""
    settings: dict[str, Any] = dict(ARMS[arm])
    if settings.pop("time_features", None):
        settings["time_features"] = SinusoidalTimeFeatures(n_features=4).fit()
    batch = mode == "batch"
    fitted = model(num_layers=3, context_length=16, early_stopping=batch, **settings)
    X, y, t = stream(40)
    y = 10 + 10 * y
    if batch:
        fitted.fit(X, y, t=t)
    else:
        fitted.partial_fit(X[:0], y[:0], t=t[:0], classes=[10, 20])
        for i in range(40):
            fitted.partial_fit(X[: i + 1], y[: i + 1], t=t[: i + 1])
    assert fitted.n_updates_ > 0
    return fitted


def _held_out_rows(
    end: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``end`` context rows, then ``N_QUERIES`` held-out rows at later steps.

    The labels are class indices, as `fit` passes them to held-out scoring.
    """
    X, y, t = stream(end + N_QUERIES, seed=2)
    rng = np.random.default_rng(3)
    later = end + 1 + np.sort(rng.integers(0, 5, N_QUERIES))
    return X, y, np.concatenate([t[:end], later]), np.arange(end, end + N_QUERIES)


@pytest.mark.parametrize("arm", list(ARMS))
@pytest.mark.parametrize("mode", ["batch", "online"])
@pytest.mark.parametrize("end", [0, 5, 16])
def test_held_out_scoring_keeps_only_the_masked_attention(
    arm: str, mode: str, end: int, small_chunks: None
) -> None:
    """Fit: held-out logits through the prediction path match the masked path.

    ``end`` rows precede the held-out rows, so contexts with empty slots and
    an empty context are checked too. The held-out rows cross the chunk
    boundaries of both paths.
    """
    from prolearn.nn._context import _ContextClassifier

    fitted = _fitted_arm(arm, mode)
    X, y, steps, held = _held_out_rows(end)
    y = fitted._labels(10 + 10 * y)
    fitted._network.eval()
    with torch.no_grad():
        fast = fitted._held_out_logits(X, y, steps, end, held).numpy()
        masked = _ContextClassifier._held_out_logits(
            fitted, X, y, steps, end, held
        ).numpy()
    np.testing.assert_allclose(fast, masked, rtol=1e-5, atol=1e-5)


def test_held_out_scoring_costs_what_prediction_costs() -> None:
    """Fit: scoring held-out rows meters the FLOPs of predicting them."""
    flop_counter = pytest.importorskip("torch.utils.flop_counter")

    fitted = _fitted_arm("RoPE-TF", "batch")
    end = 16
    X, y, steps, held = _held_out_rows(end)
    y = fitted._labels(10 + 10 * y)
    fitted.context_X_, fitted.context_y_ = X[:end], y[:end]
    fitted.context_t_ = steps[:end]
    with flop_counter.FlopCounterMode(display=False) as scoring, torch.no_grad():
        fitted._held_out_logits(X, y, steps, end, held)
    with flop_counter.FlopCounterMode(display=False) as predicting:
        fitted.predict_proba(X[held], t=steps[held])
    assert scoring.get_total_flops() == predicting.get_total_flops() > 0


class _NoEmptySteps:
    """Time features that refuse zero steps, as a transformer may."""

    def transform(self, t: Any) -> np.ndarray:
        steps = np.asarray(t, dtype=np.float64)
        if steps.size == 0:
            raise ValueError("no steps")
        return np.sin(steps)[:, None]


def test_predict_with_an_empty_context_needs_no_empty_time_features() -> None:
    """Predict: an empty context never asks the time features for zero steps."""
    online = model(time_features=_NoEmptySteps()).partial_fit(
        np.empty((0, 1)), np.empty(0), t=np.empty(0, dtype=int), classes=[0, 1]
    )
    proba = online.predict_proba(np.ones((3, 1)), t=[1, 2, 3])
    np.testing.assert_allclose(proba.sum(axis=1), 1)


def test_predict_flops_count_only_kept_attention() -> None:
    """Predict: the FLOP meter counts every kept product, and nothing masked."""
    flop_counter = pytest.importorskip("torch.utils.flop_counter")

    d, layers, ff, width, n_in, k = 16, 3, 32, 8, 1, 2
    fitted = model(num_layers=layers, context_length=width)
    X, y, t = stream(20)
    fitted.fit(X, y, t=t)
    n_q = 7
    with flop_counter.FlopCounterMode(display=False) as counter:
        fitted.predict_proba(np.ones((n_q, 1)), t=np.full(n_q, 21))
    c = width
    context = 2 * c * n_in * d + (layers - 1) * (
        2 * c * d * (4 * d + 2 * ff) + 4 * c * c * d
    )
    context += 2 * c * d * 2 * d  # the last block's keys and values
    per_block = 2 * n_q * d * (4 * d + 2 * ff) + 4 * n_q * c * d + 4 * n_q * d
    queries = 2 * n_q * n_in * d + layers * per_block + 2 * n_q * d * k
    assert counter.get_total_flops() == context + queries


def test_auto_device_prefers_cuda_then_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Device: "auto" takes CUDA, then MPS, then the CPU."""

    def available(cuda: bool, mps: bool) -> str:
        monkeypatch.setattr(_device, "cuda_available", lambda torch: cuda)
        monkeypatch.setattr(_device, "mps_available", lambda torch: mps)
        return model(device="auto")._resolve_device(torch)

    assert available(cuda=True, mps=True) == "cuda"
    assert available(cuda=False, mps=True) == "mps"
    assert available(cuda=False, mps=False) == "cpu"


def test_auto_device_runs_on_the_cpu_without_a_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Device: with no GPU, "auto" fits on the CPU and records it."""
    monkeypatch.setattr(_device, "cuda_available", lambda torch: False)
    monkeypatch.setattr(_device, "mps_available", lambda torch: False)
    X, y, t = stream(20)
    fitted = model(device="auto", max_iter=1).fit(X, y, t=t)
    assert fitted.device_ == "cpu"


def test_device_must_be_a_torch_device() -> None:
    """Device: a name torch does not know is refused."""
    X, y, t = stream(20)
    with pytest.raises(ValueError, match="device"):
        model(device="abacus").fit(X, y, t=t)


def test_device_is_set_by_fitting() -> None:
    """Device: device_ exists once the model is set up."""
    with pytest.raises(AttributeError, match="device_"):
        _ = model().device_


@MPS
def test_mps_starts_from_the_cpu_weights() -> None:
    """Device: a seed draws the same initial weights on MPS as on the CPU."""
    X, y, t = stream(8)
    cpu = model().fit(X, y, t=t)
    mps = model(device="mps").fit(X, y, t=t)
    assert mps.device_ == "mps"
    assert cpu.n_updates_ == mps.n_updates_ == 0
    queries, steps = np.ones((5, 1)), np.arange(9, 14)
    np.testing.assert_allclose(
        mps.predict_proba(queries, t=steps),
        cpu.predict_proba(queries, t=steps),
        atol=1e-5,
    )


@MPS
@pytest.mark.parametrize("positions", ["step", "index"])
def test_mps_predicts_as_the_cpu_does(positions: str) -> None:
    """Device: the same trained weights predict the same on MPS and the CPU."""
    X, y, t = stream(40)
    fitted = model(positions=positions).fit(X, y, t=t)
    queries, steps = X[:6], np.arange(41, 47)
    on_cpu = fitted.predict_proba(queries, t=steps)
    fitted._device = "mps"
    fitted._network.to("mps")
    np.testing.assert_allclose(
        fitted.predict_proba(queries, t=steps), on_cpu, atol=1e-5
    )


@MPS
@pytest.mark.slow
def test_mps_trains_online_and_in_batch() -> None:
    """Device: fit, partial_fit and early stopping run on MPS."""
    X, y, t = stream(40)
    batch = model(device="mps", early_stopping=True).fit(X, y, t=t)
    online = model(device="mps").partial_fit(X, y, t=t, classes=[0, 1])
    for fitted in (batch, online):
        assert fitted.n_updates_ > 0
        proba = fitted.predict_proba(X[:3], t=[41, 42, 43])
        np.testing.assert_allclose(proba.sum(axis=1), 1, rtol=1e-6)


def test_label_rows_match_the_embedding_lookup() -> None:
    """Labels: the one-hot product gives the lookup's rows bit for bit on the
    CPU, its gradients to float32 rounding, and the FLOP counter counts it as
    a lookup.

    The gradients sum the same terms in another order, so whether they agree
    bit for bit depends on the CPU's BLAS kernel. CI runners differ by up to
    1e-5 relative.

    The shapes are a training minibatch at the defaults: 32 contexts of 64
    samples and 8 queries, width 64, two classes and the unknown label.
    """
    flop_counter = pytest.importorskip("torch.utils.flop_counter")

    from prolearn.nn._transformer import _label_rows

    label_rows = _label_rows(torch)[1]
    torch.manual_seed(0)
    lookup = torch.nn.Embedding(3, 64)
    weight = lookup.weight.detach().clone().requires_grad_(True)
    labels = torch.randint(0, 3, (32, 72))
    upstream = torch.randn(32, 72, 64)
    lookup(labels).backward(upstream)
    with flop_counter.FlopCounterMode(display=False) as counter:
        rows = label_rows(labels, weight)
        rows.backward(upstream)
    assert counter.get_total_flops() == 0
    torch.testing.assert_close(rows, lookup(labels), rtol=0, atol=0)
    assert weight.grad is not None
    assert lookup.weight.grad is not None
    torch.testing.assert_close(weight.grad, lookup.weight.grad, rtol=1e-4, atol=0)


@MPS
@pytest.mark.slow
def test_mps_fits_repeat() -> None:
    """Device: two seeded fits on MPS train the same weights, in batch with
    early stopping and online, and so predict the same."""
    X, y, t = stream(60)
    queries, steps = X[:6], np.arange(61, 67)

    def fits() -> list[TorchTransformerClassifier]:
        batch = model(device="mps", early_stopping=True).fit(X, y, t=t)
        online = model(device="mps")
        for start in range(0, 60, 10):
            part = slice(start, start + 10)
            online.partial_fit(X[part], y[part], t=t[part], classes=[0, 1])
        return [batch, online]

    for first, second in zip(fits(), fits(), strict=True):
        assert first.n_updates_ == second.n_updates_ > 0
        weights = first._network.state_dict()
        for name, value in second._network.state_dict().items():
            torch.testing.assert_close(value, weights[name], rtol=0, atol=0)
        np.testing.assert_array_equal(
            first.predict_proba(queries, t=steps),
            second.predict_proba(queries, t=steps),
        )


def test_label_rows_are_defined_once() -> None:
    """Labels: asking for the operator again after its cache is cleared, as
    after a reload of the module, gives a working operator, reused while the
    first library lives and defined again once it is gone."""
    from prolearn.nn._transformer import _label_rows

    before = _label_rows(torch)
    _label_rows.cache_clear()
    library, after = _label_rows(torch)
    assert library is None
    assert after._qualified_op_name == before[1]._qualified_op_name
    del before
    _label_rows.cache_clear()
    library, after = _label_rows(torch)
    assert library is not None
    labels = torch.tensor([0, 2])
    torch.testing.assert_close(after(labels, torch.eye(3)), torch.eye(3)[labels])


def test_fit_fits_the_time_features_to_the_span() -> None:
    """Learn: a span reaches past the samples' steps."""
    X, y, t = stream(30)
    features = PolynomialTimeFeatures("monomial", degree=2)
    learner = model(positions="index", time_features=features)
    assert _window(learner.fit(X[5:], y[5:], t=t[5:], span=(1, 40))) == (1.0, 40.0)
    with pytest.raises(ValueError, match="cover"):
        learner.fit(X, y, t=t, span=(2, 40))


@pytest.mark.parametrize(
    ("solver", "kind"),
    [
        ("sgd", "SGD"),
        ("adagrad", "Adagrad"),
        ("adamw", "AdamW"),
    ],
)
def test_a_single_solver_trains_every_parameter(solver: str, kind: str) -> None:
    """Learn: a single solver holds every parameter, at its one rate and the
    MLP's weight decay."""
    X, y, t = stream(20)
    fitted = model(solver=solver, learning_rate_init=0.05, max_iter=1).fit(X, y, t=t)
    (optimizer,) = fitted._optimizers
    assert type(optimizer).__name__ == kind
    held = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert held == {id(p) for p in fitted._network.parameters()}
    for group in optimizer.param_groups:
        assert group["lr"] == 0.05
        assert group["weight_decay"] == 1e-5
    if solver == "sgd":
        assert optimizer.param_groups[0]["momentum"] == 0.9
        assert optimizer.param_groups[0]["nesterov"]


def test_muon_is_the_default_recipe() -> None:
    """Learn: by default, Muon holds the blocks' matrices and AdamW the rest,
    and learning_rate_init changes nothing."""
    X, y, t = stream(20)
    a = model(max_iter=1).fit(X, y, t=t)
    b = model(max_iter=1, learning_rate_init=0.5).fit(X, y, t=t)
    assert [type(o).__name__ for o in a._optimizers] == ["Muon", "AdamW"]
    np.testing.assert_array_equal(
        a.predict_proba(X[:3], t=[21, 22, 23]), b.predict_proba(X[:3], t=[21, 22, 23])
    )


def test_a_single_solver_ignores_the_rate_scale() -> None:
    """Learn: learning_rate_scale changes nothing under a single solver."""
    X, y, t = stream(20)
    a = model(solver="adamw", max_iter=1).fit(X, y, t=t)
    b = model(solver="adamw", max_iter=1, learning_rate_scale=7.0).fit(X, y, t=t)
    np.testing.assert_array_equal(
        a.predict_proba(X[:3], t=[21, 22, 23]), b.predict_proba(X[:3], t=[21, 22, 23])
    )


def test_an_unknown_solver_is_refused() -> None:
    """Learn: a solver outside the four is refused."""
    X, y, t = stream(20)
    with pytest.raises(ValueError, match="solver"):
        model(solver="lbfgs").fit(X, y, t=t)


@pytest.mark.parametrize("end", [0, 16])
def test_held_out_losses_score_the_zero_one_loss(end: int) -> None:
    """batch_transformer.learn: each held-out row scores the 0-1 loss."""
    fitted = _fitted_arm("TF", "batch")
    X, y, steps, held = _held_out_rows(end)
    y = fitted._labels(10 + 10 * y)
    with torch.no_grad():
        logits = fitted._held_out_logits(X, y, steps, end, held)
    expected = (logits.argmax(dim=1).numpy() != y[held]).astype(np.float64)
    losses = fitted._held_out_losses(X, y, steps, end, held)
    np.testing.assert_array_equal(losses, expected)
    assert set(np.unique(losses)) <= {0.0, 1.0}


@pytest.mark.parametrize("end", [0, 16])
def test_held_out_losses_score_the_log_loss(end: int) -> None:
    """batch_transformer.learn: under log_loss, each row scores the cross-entropy."""
    fitted = _fitted_arm("TF", "batch")
    fitted.validation_loss = "log_loss"
    X, y, steps, held = _held_out_rows(end)
    y = fitted._labels(10 + 10 * y)
    with torch.no_grad():
        logits = fitted._held_out_logits(X, y, steps, end, held)
        expected = torch.nn.functional.cross_entropy(
            logits.double(), torch.from_numpy(y[held]), reduction="none"
        ).numpy()
    losses = fitted._held_out_losses(X, y, steps, end, held)
    np.testing.assert_allclose(losses, expected, rtol=1e-6)


@pytest.mark.parametrize("decay", [0.0, 0.05])
def test_muon_takes_the_weight_decay(decay: float) -> None:
    """Learn: weight_decay sets Muon's decay, and AdamW's stays as it was."""
    X, y, t = stream(20)
    fitted = model(max_iter=1, weight_decay=decay).fit(X, y, t=t)
    muon, adamw = fitted._optimizers
    assert {group["weight_decay"] for group in muon.param_groups} == {decay}
    reference = model(max_iter=1).fit(X, y, t=t)._optimizers[1]
    assert [g["weight_decay"] for g in adamw.param_groups] == [
        g["weight_decay"] for g in reference.param_groups
    ]


def test_transformer_min_iter_above_max_iter_is_refused() -> None:
    """min_iter may not exceed max_iter."""
    X, y, t = stream(20)
    with pytest.raises(ValueError, match="min_iter"):
        model(max_iter=3, min_iter=4).fit(X, y, t=t)


def test_harmonic_rotary_ladder_turns_by_pi_over_j() -> None:
    """Infer: the harmonic ladder rotates pair j of each head by pi / j per
    step, so a step of 2j turns it a full circle."""
    from prolearn.nn._transformer import _rotation

    head_dim = 6
    places = torch.tensor([[0.0, 1.0, 20.0]], dtype=torch.float64)
    rotate = _rotation(torch, places, head_dim, ("harmonic", 1), torch.float64)
    z = torch.zeros(1, 1, 3, head_dim, dtype=torch.float64)
    z[..., :3] = 1.0
    turned = rotate(z)[0, 0]
    angles = torch.atan2(-turned[:, 3:], turned[:, :3])
    expected = np.array(
        [[0, 0, 0], np.pi / np.arange(1, 4), 20 * np.pi / np.arange(1, 4)]
    )
    np.testing.assert_allclose(np.cos(angles.numpy()), np.cos(expected), atol=1e-9)


def test_harmonic_rotary_steps_see_only_offsets() -> None:
    """Predict: with the harmonic ladder too, attention sees only offsets, so
    shifting every step leaves predictions unchanged."""
    X, y, t = stream(30)
    fitted = model(rope_base="harmonic").fit(X, y, t=t)
    queries = np.linspace(-1, 1, 5)[:, None]
    before = fitted.predict_proba(queries, t=np.full(5, 33))
    fitted.context_t_ = fitted.context_t_ + 500
    after = fitted.predict_proba(queries, t=np.full(5, 533))
    np.testing.assert_allclose(before, after, atol=1e-5)


def test_rope_base_refuses_other_names() -> None:
    """A string rope_base names the harmonic ladder, and nothing else."""
    X, y, t = stream(30)
    with pytest.raises(ValueError, match="rope_base"):
        model(rope_base="linear").fit(X, y, t=t)


def test_harmonic_stride_spreads_the_ladder() -> None:
    """Infer: a stride of 3 gives pair k the frequency pi / (1 + 3k)."""
    from prolearn.nn._transformer import _rotation

    places = torch.tensor([[1.0]], dtype=torch.float64)
    rotate = _rotation(torch, places, 6, ("harmonic", 3), torch.float64)
    z = torch.zeros(1, 1, 1, 6, dtype=torch.float64)
    z[..., :3] = 1.0
    turned = rotate(z)[0, 0, 0]
    np.testing.assert_allclose(
        turned[:3].numpy(), np.cos(np.pi / np.array([1.0, 4.0, 7.0])), atol=1e-12
    )

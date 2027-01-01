"""The adaptive random forest learns each sample once, through River."""

from __future__ import annotations

import pickle
from typing import Any, cast

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

pytest.importorskip("river")

from prolearn.baselines import ARFClassifier
from prolearn.model_selection import evaluate_over_time
from prolearn.preprocessing import SinusoidalTimeFeatures
from prolearn.prospective import ProspectiveClassifier
from prolearn.weights import UniformWeights


def stream(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A stream whose label is the sign of x."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(1, 2, n) * rng.choice([-1, 1], n)
    return x[:, None], (x > 0).astype(int)


@settings(max_examples=25, deadline=None)
@given(sizes=st.lists(st.integers(0, 5), min_size=1, max_size=6))
def test_partial_fit_learns_each_sample_once_in_order(sizes: list[int]) -> None:
    """online.learn for ARF: every new sample goes to River once, in order."""
    from river import forest

    X, y = stream(sum(sizes))
    seen: list[tuple[float, int]] = []
    learn = forest.ARFClassifier.learn_one

    def spy(self: Any, x: dict[str, float], y: Any, **kwargs: Any) -> None:
        seen.append((x["x0"], y))
        learn(self, x, y, **kwargs)

    patched = cast(Any, forest.ARFClassifier)
    patched.learn_one = spy
    try:
        model = ARFClassifier(n_models=3, random_state=0)
        start = 0
        for size in sizes:
            stop = start + size
            model.partial_fit(X[start:stop], y[start:stop], classes=[0, 1])
            start = stop
    finally:
        patched.learn_one = learn
    assert seen == list(zip(X[:, 0].tolist(), y.tolist(), strict=True))
    assert model.n_updates_ == X.shape[0]


@settings(max_examples=20, deadline=None)
@given(n=st.integers(0, 40), seed=st.integers(0, 3))
def test_predict_proba_is_a_distribution_over_classes(n: int, seed: int) -> None:
    """predict for ARF: each row sums to 1, and predict takes its argmax."""
    X, y = stream(n, seed)
    model = ARFClassifier(n_models=5, random_state=seed)
    model.partial_fit(X, y, classes=[0, 1])
    test, _ = stream(10, seed + 10)
    proba = model.predict_proba(test)
    assert proba.shape == (10, 2)
    assert np.all(proba >= 0)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    np.testing.assert_array_equal(model.predict(test), model.classes_[proba.argmax(1)])


def test_an_untrained_forest_predicts_each_class_equally() -> None:
    """Before any sample, every class has the same probability."""
    model = ARFClassifier(random_state=0).partial_fit(
        np.empty((0, 1)), np.empty(0, dtype=int), classes=["a", "b", "c"]
    )
    np.testing.assert_allclose(model.predict_proba(np.zeros((2, 1))), 1 / 3)
    assert model.n_updates_ == 0


def test_it_learns_the_sign_and_keeps_string_labels() -> None:
    """It learns a simple rule, and returns labels as given."""
    X, y = stream(300)
    labels = np.where(y == 1, "pos", "neg")
    model = ARFClassifier(n_models=10, random_state=0)
    model.partial_fit(X, labels, classes=["neg", "pos"])
    test, truth = stream(200, 1)
    assert np.mean(model.predict(test) == np.where(truth == 1, "pos", "neg")) > 0.9


def test_the_same_seed_gives_the_same_forest() -> None:
    """``random_state`` fixes the forest."""
    X, y = stream(200)
    test, _ = stream(50, 1)
    a = ARFClassifier(n_models=5, random_state=3).partial_fit(X, y, classes=[0, 1])
    b = ARFClassifier(n_models=5, random_state=3).partial_fit(X, y, classes=[0, 1])
    np.testing.assert_array_equal(a.predict_proba(test), b.predict_proba(test))


def test_time_features_reach_the_trees() -> None:
    """With phi, River learns the inputs and the time features, named apart."""
    from river import forest

    rows: list[dict[str, float]] = []
    learn = forest.ARFClassifier.learn_one

    def spy(self: Any, x: dict[str, float], y: Any, **kwargs: Any) -> None:
        rows.append(x)
        learn(self, x, y, **kwargs)

    patched = cast(Any, forest.ARFClassifier)
    patched.learn_one = spy
    try:
        model = ARFClassifier(n_models=2, random_state=0)
        model.partial_fit(
            np.ones((1, 1)), [1], phi=np.array([[0.25, 0.5]]), classes=[0, 1]
        )
    finally:
        patched.learn_one = learn
    assert rows == [{"x0": 1.0, "phi0": 0.25, "phi1": 0.5}]


def test_it_refuses_bad_input() -> None:
    """Bad shapes, labels and call order raise."""
    model = ARFClassifier(n_models=2)
    with pytest.raises(ValueError, match="classes"):
        model.partial_fit(np.ones((1, 1)), [1])
    with pytest.raises(RuntimeError, match="partial_fit"):
        model.predict(np.ones((1, 1)))
    model.partial_fit(np.ones((1, 1)), [1], classes=[0, 1])
    with pytest.raises(ValueError, match="outside"):
        model.partial_fit(np.ones((1, 1)), [2])
    with pytest.raises(ValueError, match="columns"):
        model.partial_fit(np.ones((1, 2)), [1])
    with pytest.raises(ValueError, match="phi"):
        model.predict(np.ones((1, 1)), phi=np.ones((1, 3)))
    with pytest.raises(ValueError, match="one label"):
        model.partial_fit(np.ones((2, 1)), [1])
    with pytest.raises(ValueError, match="two-dimensional"):
        model.predict(np.ones(3))
    with pytest.raises(ValueError, match="one row"):
        model.predict(np.ones((2, 1)), phi=np.ones((1, 0)))


def test_it_pickles_and_runs_in_the_online_loop() -> None:
    """evaluate_over_time runs it with time features, and FLOPs are estimated."""
    X, y = stream(30)
    t = np.arange(1, 31)
    futures = {
        "X": np.tile(X[:5], (2, 1)),
        "y": np.tile(y[:5], 2),
        "t": np.array([11, 12, 13, 14, 15, 21, 22, 23, 24, 25]),
        "checkpoint": np.repeat([10, 20], 5),
        "future": np.zeros(10, dtype=int),
    }
    learner = ProspectiveClassifier(
        ARFClassifier(n_models=3, random_state=0), SinusoidalTimeFeatures(n_features=4)
    )
    series = evaluate_over_time(
        learner,
        X,
        y,
        t,
        futures,
        UniformWeights(5),
        buffer_size=1,
        buffer_unit="samples",
    )
    assert [r["t"] for r in series] == [10, 20]
    assert series[-1]["train_flops"]["status"] == "estimated"
    assert series[-1]["train_flops"]["value"] > 0
    assert series[-1]["updates"]["value"] == 20
    assert pickle.loads(pickle.dumps(learner)).estimator_.n_updates_ == 30

"""Tests of what the GRU and the Transformer share, run on both.

Each network learns from contexts through ``_ContextClassifier``. These tests
check that base behavior once per network, each at its own small size.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import test_gru
import test_transformer
from _helpers import NOT_FINITE, sign_stream, spoiled

from prolearn.nn import TorchGRUClassifier, TorchTransformerClassifier

pytest.importorskip("torch")

NETWORKS: dict[str, tuple[type, Callable[..., Any]]] = {
    "GRU": (TorchGRUClassifier, test_gru.model),
    "TF": (TorchTransformerClassifier, test_transformer.model),
}
"""Each network's class, and its module's small model on offsets up to 5."""


@pytest.fixture(params=list(NETWORKS))
def network(request: pytest.FixtureRequest) -> tuple[type, Callable[..., Any]]:
    """A network's class and its small model."""
    return NETWORKS[request.param]


def test_perceive_keeps_the_latest_samples(network: Any) -> None:
    """Perceive: the context is the latest context_length samples of the call."""
    _, model = network
    X, y, t = sign_stream(20)
    fitted = model(max_iter=1).fit(X, y, t=t)
    np.testing.assert_array_equal(fitted.context_t_, t[-8:])
    np.testing.assert_array_equal(fitted.context_X_, X[-8:])


def test_learn_needs_a_full_context(network: Any) -> None:
    """Learn: with context_length samples or fewer, no step is taken."""
    _, model = network
    X, y, t = sign_stream(8)
    assert model().fit(X, y, t=t).n_updates_ == 0
    X, y, t = sign_stream(9)
    assert model().fit(X, y, t=t).n_updates_ > 0


def test_online_learn_steps_once_with_a_full_context(network: Any) -> None:
    """Online learn: one step per call, once a full context precedes a query."""
    _, model = network
    X, y, t = sign_stream(20)
    online = model().partial_fit(X[:0], y[:0], t=t[:0], classes=[0, 1])
    online.partial_fit(X[:8], y[:8], t=t[:8])
    assert online.n_updates_ == 0
    online.partial_fit(X[:12], y[:12], t=t[:12])
    assert online.n_updates_ == 1


def test_online_learn_needs_a_query_count(network: Any) -> None:
    """Online learn: n_queries=None scores whole horizons, in batch alone."""
    _, model = network
    X, y, t = sign_stream(20)
    with pytest.raises(ValueError, match="n_queries"):
        model(n_queries=None).partial_fit(X, y, t=t, classes=[0, 1])


def test_early_stopping_records_its_epochs(
    network: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Learn: the prospective rule refits for the epoch count it chose."""
    cls, model = network
    X, y, t = sign_stream(60)
    chosen: list[int] = []
    search = cls._choose_epochs

    def spy(self: Any, *args: Any) -> tuple[int, int] | None:
        found = search(self, *args)
        assert found is not None
        chosen.append(found[0])
        return found

    monkeypatch.setattr(cls, "_choose_epochs", spy)
    fitted = model(early_stopping=True, max_iter=4).fit(X, y, t=t)
    assert len(chosen) == 1
    assert fitted.n_iter_ == chosen[0]


def test_min_iter_above_max_iter_is_refused(network: Any) -> None:
    """min_iter may not exceed max_iter."""
    _, model = network
    X, y, t = sign_stream(20)
    with pytest.raises(ValueError, match="min_iter"):
        model(max_iter=3, min_iter=4).fit(X, y, t=t)


def test_seeded_fits_repeat(network: Any) -> None:
    """Learn: with a seed, two fits give the same predictions."""
    _, model = network
    X, y, t = sign_stream(30)
    a = model().fit(X, y, t=t).predict_proba(X[:4], t=[31, 32, 33, 34])
    b = model().fit(X, y, t=t).predict_proba(X[:4], t=[31, 32, 33, 34])
    np.testing.assert_array_equal(a, b)


def test_predictions_are_distributions(network: Any) -> None:
    """Decide: each query gets a distribution over the classes, and labels
    come from classes_."""
    _, model = network
    X, y, t = sign_stream(30)
    fitted = model(max_iter=2).fit(X, y, t=t, classes=[0, 1])
    proba = fitted.predict_proba(X[:7], t=np.full(7, 31))
    assert proba.shape == (7, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    assert set(fitted.predict(X[:7], t=np.full(7, 31))) <= {0, 1}


def test_model_pickles(network: Any) -> None:
    """The model pickles, as the meter measures its size."""
    _, model = network
    X, y, t = sign_stream(20)
    fitted = pickle.loads(pickle.dumps(model(max_iter=1).fit(X, y, t=t)))
    assert fitted.predict(X[:2], t=[21, 22]).shape == (2,)


@pytest.mark.parametrize("value", NOT_FINITE)
@pytest.mark.parametrize(
    "call", ["fit", "partial_fit", "update_context", "predict", "predict_proba"]
)
def test_non_finite_inputs_are_refused(network: Any, call: str, value: float) -> None:
    """NaN or infinity in X is refused, and the model stays as it was."""
    _, model = network
    X, y, t = sign_stream(12)
    fitted = model(max_iter=1).fit(X, y, t=t)
    before = pickle.dumps(vars(fitted))
    labels = () if call.startswith("predict") else (y,)
    with pytest.raises(ValueError, match=r"X contains (NaN|infinity)"):
        getattr(fitted, call)(spoiled(X, value), *labels, t=t + 12)
    assert pickle.dumps(vars(fitted)) == before


@pytest.mark.parametrize("call", ["fit", "partial_fit"])
def test_refused_first_call_sets_nothing_up(network: Any, call: str) -> None:
    """A first call with NaN leaves the model as it was made."""
    _, model = network
    X, y, t = sign_stream(12)
    fresh = model()
    before = dict(vars(fresh))
    with pytest.raises(ValueError, match="X contains NaN"):
        getattr(fresh, call)(spoiled(X, np.nan), y, t=t, classes=[0, 1])
    assert vars(fresh) == before


def test_empty_inputs_are_taken(network: Any) -> None:
    """No samples hold no NaN, so every call takes them."""
    _, model = network
    X, y, t = np.empty((0, 1)), np.empty(0, dtype=int), np.empty(0, dtype=int)
    fitted = model().fit(X, y, t=t, classes=[0, 1])
    fitted.partial_fit(X, y, t=t).update_context(X, y, t=t)
    assert fitted.predict_proba(X, t=t).shape == (0, 2)
    assert fitted.predict(X, t=t).shape == (0,)


def test_update_context_changes_predictions(network: Any) -> None:
    """Decide: a query reads the context that update_context moved.

    The query sits one step after the context's latest sample both times,
    so only the samples read differ.
    """
    _, model = network
    X, y, t = sign_stream(40)
    fitted = model(max_iter=2).fit(X[:20], y[:20], t=t[:20])
    before = fitted.predict_proba(np.ones((1, 1)), t=[21])
    fitted.update_context(X[20:24], 1 - y[20:24], t=t[20:24])
    after = fitted.predict_proba(np.ones((1, 1)), t=[25])
    assert not np.allclose(before, after)


@pytest.mark.parametrize("n_queries", [2, None])
def test_early_stopping_without_trainable_pairs(
    network: Any, n_queries: int | None
) -> None:
    """Learn: with no pair left to train on, fit trains to plateau."""
    _, model = network
    # Holding out step 3 keeps 5 samples, more than a context. The first full
    # context ends at step 2, the last kept step, so it reaches no kept query.
    t = np.array([1, 1, 1, 2, 2, 3])
    X = np.random.default_rng(0).normal(size=(6, 1))
    y = np.array([0, 1, 0, 1, 0, 1])
    settings = {
        "context_length": 4,
        "n_queries": n_queries,
        "max_iter": 4,
        "min_iter": 3,
        "tol": 0,
    }
    stopped = model(early_stopping=True, **settings).fit(X, y, t=t)
    plateau = model(**settings).fit(X, y, t=t)
    assert stopped.n_iter_ == plateau.n_iter_ > 1
    assert stopped.n_updates_ == plateau.n_updates_
    np.testing.assert_array_equal(
        stopped.predict_proba(X[:2], t=[4, 5]),
        plateau.predict_proba(X[:2], t=[4, 5]),
    )

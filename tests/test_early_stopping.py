"""The early-stopping contract the MLP and the gradient-boosted trees share."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from test_ensemble import task

from prolearn.ensemble import HistGradientBoostingClassifier


def mlp(**params: Any) -> Any:
    """A seeded MLP."""
    pytest.importorskip("torch")
    from prolearn.nn import TorchMLPClassifier

    return TorchMLPClassifier(random_state=4, **params)


def mlp_data() -> tuple[np.ndarray, np.ndarray]:
    """Thirty samples of two inputs, with random labels."""
    rng = np.random.default_rng(9)
    return rng.normal(size=(30, 2)), rng.integers(0, 2, 30)


def trees(**params: Any) -> HistGradientBoostingClassifier:
    """Seeded trees, boosted for up to 30 iterations."""
    return HistGradientBoostingClassifier(max_iter=30, random_state=3, **params)


def trees_data() -> tuple[np.ndarray, np.ndarray]:
    """A noisy one-feature threshold task."""
    return task(150, seed=8)


ESTIMATORS: dict[str, tuple[Callable[..., Any], Callable[[], Any]]] = {
    "MLP": (mlp, mlp_data),
    "GBT": (trees, trees_data),
}
"""Each estimator, and the samples it fits."""


@pytest.fixture(params=list(ESTIMATORS))
def estimator(request: pytest.FixtureRequest) -> Any:
    """An estimator's factory and its samples."""
    make, data = ESTIMATORS[request.param]
    return make, data()


def test_true_means_prospective(estimator: Any) -> None:
    """early_stopping=True fits as "prospective" does."""
    make, (X, y) = estimator
    a = make(early_stopping=True).fit(X, y)
    b = make(early_stopping="prospective").fit(X, y)
    assert a.n_iter_ == b.n_iter_
    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X))


@pytest.mark.parametrize("rule", ["prospective", "classical"])
def test_default_refits_under_each_rule(estimator: Any, rule: str) -> None:
    """refit defaults to True: both rules refit, as GridSearchCV(refit=True)."""
    make, (X, y) = estimator
    default = make(early_stopping=rule).fit(X, y)
    explicit = make(early_stopping=rule, refit=True).fit(X, y)
    assert default.n_iter_ == explicit.n_iter_
    assert default.n_updates_ == explicit.n_updates_
    np.testing.assert_allclose(default.predict_proba(X), explicit.predict_proba(X))


@pytest.mark.parametrize("refit", [None, 1, "yes", np.bool_(True)])
def test_invalid_refit(estimator: Any, refit: Any) -> None:
    """refit must be True or False."""
    make, (X, y) = estimator
    with pytest.raises(ValueError, match="refit"):
        make(early_stopping=True, refit=refit).fit(X, y)

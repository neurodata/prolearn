"""Every learner reads, sets and clones its parameters as scikit-learn does."""

from __future__ import annotations

import inspect
import pickle
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
from _helpers import sign_stream

from prolearn import baselines, ensemble, nn, prospective
from prolearn._state import params as describe_params
from prolearn.ensemble import HistGradientBoostingClassifier
from prolearn.nn import TorchGRUClassifier
from prolearn.preprocessing import PolynomialTimeFeatures, SinusoidalTimeFeatures
from prolearn.prospective import ProspectiveClassifier, ProspectiveRegressor

LEARNERS = [
    getattr(module, name)
    for module in (baselines, ensemble, nn, prospective)
    for name in module.__all__
    if name.endswith(("Classifier", "Regressor"))
]
"""Every public learner, so a new one is tested too."""


def make(learner: type[Any]) -> Any:
    """The learner with its defaults."""
    if learner is ProspectiveClassifier:
        return ProspectiveClassifier(
            HistGradientBoostingClassifier(max_iter=3), SinusoidalTimeFeatures()
        )
    if learner is ProspectiveRegressor:
        return ProspectiveRegressor(
            nn.TorchMLPRegressor(max_iter=3), SinusoidalTimeFeatures()
        )
    return learner()


def arguments(learner: type[Any]) -> set[str]:
    """The names ``__init__`` takes."""
    return set(inspect.signature(learner).parameters)


@pytest.mark.parametrize(
    "learner", [*LEARNERS, SinusoidalTimeFeatures, PolynomialTimeFeatures]
)
def test_params_are_the_arguments_and_clone_copies_them(learner: type[Any]) -> None:
    """``get_params`` names each argument of ``__init__``, ``set_params``
    sets each and returns the object, an unknown name of the learner's own is
    refused before any is set, and ``clone`` makes an unfitted learner with
    the same ones."""
    from sklearn.base import clone

    model = make(learner)
    shallow = model.get_params(deep=False)
    assert set(shallow) == arguments(learner)
    for name, value in shallow.items():
        assert getattr(model, name) is value
    marks = {name: object() for name in shallow}
    other = make(learner)
    assert other.set_params(**marks) is other
    assert other.get_params(deep=False) == marks
    with pytest.raises(ValueError, match="invalid parameter 'nothing'"):
        other.set_params(**{next(iter(marks)): 1}, nothing=1)
    assert other.get_params(deep=False) == marks

    model.seen_ = 1
    copy = clone(model)
    assert type(copy) is type(model)
    assert copy is not model
    assert not hasattr(copy, "seen_")
    assert describe_params(copy) == describe_params(model)


def test_nested_names_reach_the_estimator_and_the_time_features() -> None:
    """``<parameter>__<its parameter>`` reads and sets a parameter's own."""
    model = ProspectiveClassifier(
        HistGradientBoostingClassifier(max_iter=3), SinusoidalTimeFeatures()
    )
    params = model.get_params()
    assert params["estimator"] is model.estimator
    assert params["estimator__max_iter"] == 3
    assert params["time_features__n_features"] == 50
    assert set(model.get_params(deep=False)) == {"estimator", "time_features"}
    model.set_params(estimator__max_iter=5, time_features__n_features=4)
    assert model.estimator.max_iter == 5
    assert model.get_params()["time_features__n_features"] == 4
    with pytest.raises(ValueError, match="invalid parameter 'nothing'"):
        model.set_params(estimator__nothing=1)


def test_nested_names_apply_to_a_parameter_set_in_the_same_call() -> None:
    """The whole parameter is set first, in whichever order they are given."""
    old = HistGradientBoostingClassifier(max_iter=3)
    new = HistGradientBoostingClassifier(max_iter=4)
    model = ProspectiveClassifier(old)
    model.set_params(estimator__max_iter=5, estimator=new)
    assert model.estimator is new
    assert (old.max_iter, new.max_iter) == (3, 5)


def test_a_refused_nested_name_keeps_the_parameters_already_set() -> None:
    """The new estimator checks its own names once it is in place, as in
    scikit-learn, so it stays when it refuses one."""
    from sklearn.ensemble import AdaBoostClassifier

    new = HistGradientBoostingClassifier()
    for model in (ProspectiveClassifier(None), AdaBoostClassifier()):
        with pytest.raises(ValueError, match="invalid parameter 'nothing'"):
            model.set_params(estimator=new, estimator__nothing=1)
        assert model.get_params(deep=False)["estimator"] is new


def test_nesting_goes_two_deep() -> None:
    """A learner's own time features are reached through the wrapper."""
    model = ProspectiveClassifier(
        TorchGRUClassifier(time_features=PolynomialTimeFeatures())
    )
    model.set_params(estimator__time_features__degree=2)
    assert model.get_params()["estimator__time_features__degree"] == 2


def test_a_nested_name_needs_a_parameter_with_params() -> None:
    """A parameter that is None or a number has no parameters of its own."""
    model = ProspectiveClassifier(HistGradientBoostingClassifier())
    with pytest.raises(ValueError, match="time_features is None"):
        model.set_params(time_features__n_features=4)
    with pytest.raises(ValueError, match="max_iter is 100"):
        model.set_params(estimator__max_iter__x=4)


def test_a_clone_of_a_fitted_learner_is_unfitted_and_fits_the_same() -> None:
    """A clone holds copies of the wrapped objects and none of the learned
    state. Fit on the same samples, it predicts the same."""
    from sklearn.base import clone

    X, y, t = sign_stream(60)
    model: Any = ProspectiveClassifier(
        HistGradientBoostingClassifier(max_iter=3, random_state=0),
        SinusoidalTimeFeatures(n_features=4),
    ).fit(X, y, t=t)
    copy = clone(model)
    assert copy.estimator is not model.estimator
    assert copy.time_features is not model.time_features
    assert not hasattr(copy, "estimator_")
    copy.fit(X, y, t=t)
    proba = model.predict_proba(X, t=t)
    np.testing.assert_array_equal(copy.predict_proba(X, t=t), proba)
    loaded = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(loaded.predict_proba(X, t=t), proba)


@pytest.mark.slow
def test_importing_the_learners_leaves_scikit_learn_out() -> None:
    """scikit-learn loads when a learner first needs it, not on import."""
    code = (
        "import sys, prolearn.baselines, prolearn.ensemble, prolearn.nn, "
        "prolearn.prospective; sys.exit('sklearn' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0

"""Tests for prospective regression: the MLP, its time features and its risk.

Each step of the regression agent's pseudocode, in the Algorithms section, has
a property test.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest
from _helpers import NOT_FINITE, spoiled
from hypothesis import given, settings
from hypothesis import strategies as st

from prolearn.datasets import make_periodic_regression
from prolearn.model_selection import _sample_losses, evaluate_over_time
from prolearn.preprocessing import PolynomialTimeFeatures, SinusoidalTimeFeatures
from prolearn.prospective import ProspectiveRegressor
from prolearn.weights import UniformWeights

torch = pytest.importorskip("torch")

from prolearn.nn import TorchMLPClassifier, TorchMLPRegressor  # noqa: E402


def line(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``n`` standard normal inputs in two columns, and a noisy line on them."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    return X, X @ [0.6, -0.3] + 0.5 + 0.1 * rng.normal(size=n)


@settings(deadline=None, max_examples=20)
@given(n=st.integers(1, 20), seed=st.integers(0, 2**32 - 1))
def test_learn_steps_down_the_squared_error(n: int, seed: int) -> None:
    """regression.learn: one full-batch SGD step moves each parameter by the
    step size times the gradient of the mean squared error."""
    X, y = line(n, seed)
    arguments: dict[str, Any] = {
        "hidden_layer_sizes": (4,),
        "momentum": 0.0,
        "nesterov": False,
        "weight_decay": 0.0,
        "batch_size": n,
        "learning_rate_init": 0.01,
        "random_state": 0,
    }
    start = TorchMLPRegressor(**arguments, max_iter=0).fit(X, y)
    after = TorchMLPRegressor(**arguments, max_iter=1).fit(X, y)
    features = start._inputs(X, np.empty((n, 0)))
    loss = ((start._network(features)[:, 0] - torch.from_numpy(y)) ** 2).mean()
    loss.backward()
    for before, now in zip(
        start._network.parameters(), after._network.parameters(), strict=True
    ):
        expected = before.detach() - 0.01 * before.grad
        np.testing.assert_allclose(now.detach().numpy(), expected.numpy(), atol=1e-12)


@settings(deadline=None, max_examples=20)
@given(n=st.integers(1, 20), batch=st.integers(1, 20), seed=st.integers(0, 2**32 - 1))
def test_learn_weights_each_sample_equally(n: int, batch: int, seed: int) -> None:
    """regression.learn: an epoch's gradients sum to the whole set's, over a
    full minibatch's size, however short the last minibatch is."""
    X, y = line(n, seed)
    # Steps this small leave the gradients where they were, to first order.
    rate = 1e-7
    arguments: dict[str, Any] = {
        "hidden_layer_sizes": (4,),
        "momentum": 0.0,
        "nesterov": False,
        "weight_decay": 0.0,
        "batch_size": batch,
        "learning_rate_init": rate,
        "random_state": 0,
    }
    start = TorchMLPRegressor(**arguments, max_iter=0).fit(X, y)
    after = TorchMLPRegressor(**arguments, max_iter=1).fit(X, y)
    features = start._inputs(X, np.empty((n, 0)))
    loss = ((start._network(features)[:, 0] - torch.from_numpy(y)) ** 2).sum()
    (loss / min(batch, n)).backward()
    for before, now in zip(
        start._network.parameters(), after._network.parameters(), strict=True
    ):
        moved = (before.detach() - now.detach()) / rate
        np.testing.assert_allclose(moved.numpy(), before.grad.numpy(), atol=1e-3)


@pytest.mark.parametrize("rule", ["prospective", "classical"])
def test_early_stop_holds_out_whole_steps(
    rule: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """regression.early_stop: samples that share a step stay together."""
    X, y = line(30)
    steps = np.repeat(np.arange(10), 3)
    masks = []
    score = TorchMLPRegressor._held_losses

    def record(self: Any, features: Any, targets: Any, held: Any, *rest: Any) -> Any:
        masks.append(held.numpy())
        return score(self, features, targets, held, *rest)

    monkeypatch.setattr(TorchMLPRegressor, "_held_losses", record)
    TorchMLPRegressor((4,), max_iter=2, early_stopping=rule, random_state=0).fit(
        X, y, steps=steps
    )
    by_step = masks[0].reshape(10, 3)
    assert (by_step == by_step[:, :1]).all()
    assert by_step[:, 0].sum() == 2


@settings(deadline=None, max_examples=20)
@given(n=st.integers(1, 20), seed=st.integers(0, 2**32 - 1))
def test_early_stop_scores_held_samples_by_the_squared_error(n: int, seed: int) -> None:
    """regression.early_stop: a held-out sample's loss is its squared error."""
    X, y = line(n, seed)
    model = TorchMLPRegressor((4,), max_iter=1, random_state=0).fit(X, y)
    held = np.random.default_rng(seed).random(n) < 0.5
    losses = model._held_losses(
        model._inputs(X, np.empty((n, 0))), torch.from_numpy(y), torch.from_numpy(held)
    )
    np.testing.assert_allclose(losses, (model.predict(X[held]) - y[held]) ** 2)


@pytest.mark.parametrize("rule", ["prospective", "classical"])
def test_early_stop_keeps_the_epoch_with_the_least_held_out_error(rule: str) -> None:
    """regression.early_stop: with ``refit=False`` the chosen epoch's held-out
    error is no more than that of training any other number of epochs."""
    X, y = line(30)
    arguments: dict[str, Any] = {
        "early_stopping": rule,
        "refit": False,
        "n_iter_no_change": 6,
        "random_state": 0,
    }
    scores: list[float] = []
    calls: list[tuple[Any, ...]] = []

    class Recorded(TorchMLPRegressor):
        def _held_losses(
            self, features: Any, targets: Any, held: Any, mark_nan: bool = False
        ) -> Any:
            losses = super()._held_losses(features, targets, held, mark_nan)
            scores.append(float(losses.mean()))
            calls.append((features, targets, held))
            return losses

    # At this step size the best epoch is not the last.
    model = Recorded((4,), max_iter=6, learning_rate_init=0.15, **arguments).fit(X, y)
    assert len(scores) == 6
    best = int(np.argmin(scores))
    assert model.n_iter_ == best + 1 < 6
    kept = TorchMLPRegressor._held_losses(model, *calls[0]).mean()
    assert kept == pytest.approx(scores[best])


@settings(deadline=None, max_examples=20)
@given(n=st.integers(1, 20), seed=st.integers(0, 2**32 - 1))
def test_decide_is_linear_in_the_last_hidden_layer(n: int, seed: int) -> None:
    """regression.decide: the prediction is W z + c, one number per sample."""
    X, y = line(n, seed)
    phi = np.random.default_rng(seed).normal(size=(n, 3))
    model = TorchMLPRegressor((4, 5), max_iter=1, random_state=0).fit(X, y, phi=phi)
    z = model._network[:-1](model._inputs(X, phi)).detach().numpy()
    last = model._network[-1]
    expected = z @ last.weight.detach().numpy()[0] + last.bias.item()
    predicted = model.predict(X, phi=phi)
    assert predicted.shape == (n,)
    assert predicted.dtype == np.float64
    np.testing.assert_allclose(predicted, expected, atol=1e-12)


def test_one_output_and_the_mlps_parameter_count() -> None:
    """With one input and 50 time features the network has Pro-MLP's
    parameters, less the second output's 33."""
    X, y = line(3)
    model = TorchMLPRegressor(max_iter=0).fit(X[:, :1], y, phi=np.zeros((3, 50)))
    assert model.parameters_ == 2786 - 33


def test_no_samples_sets_up_the_untrained_network() -> None:
    """A fit on no samples only sets the network up, so checkpoint 0 can
    score it."""
    model = TorchMLPRegressor(random_state=0).fit(np.empty((0, 2)), [])
    assert model.n_updates_ == 0
    assert np.isfinite(model.predict(line(4)[0])).all()


@pytest.mark.parametrize("network", [TorchMLPClassifier, TorchMLPRegressor])
@pytest.mark.parametrize("refit", [False, True])
def test_early_stopping_with_no_epochs_trains_none(network: Any, refit: bool) -> None:
    """``max_iter=0`` leaves the untrained network, whatever the early stop."""
    X = line(20)[0]
    y = (X[:, 0] > 0).astype(int)
    arguments: dict[str, Any] = {"max_iter": 0, "random_state": 0}
    plain = network((4,), **arguments).fit(X, y)
    model = network((4,), early_stopping=True, refit=refit, **arguments).fit(X, y)
    assert model.n_iter_ == model.n_updates_ == 0
    np.testing.assert_array_equal(model.predict(X), plain.predict(X))


@pytest.mark.parametrize("network", [TorchMLPClassifier, TorchMLPRegressor])
def test_predict_refuses_another_number_of_columns(network: Any) -> None:
    """One column would broadcast against the fitted means of two."""
    X = line(20)[0]
    phi = np.zeros((20, 3))
    model = network((4,), max_iter=1).fit(X, (X[:, 0] > 0).astype(int), phi=phi)
    with pytest.raises(ValueError, match="X must have 2 columns"):
        model.predict(X[:, :1], phi=phi)
    with pytest.raises(ValueError, match="phi must have 3 columns"):
        model.predict(X, phi=phi[:, :1])


def test_the_squared_error_of_unsigned_integers_does_not_wrap() -> None:
    """0 against 1 has squared error 1, in any integer type."""
    zero, one = np.zeros(1, np.uint8), np.ones(1, np.uint8)
    assert _sample_losses(zero, one, "squared_error") == [1.0]


@pytest.mark.parametrize("value", NOT_FINITE)
def test_targets_and_inputs_must_be_finite(value: float) -> None:
    """NaN and infinity are refused in ``X``, ``y`` and ``phi``."""
    X, y = line(4)
    for arguments in (
        {"X": spoiled(X, value), "y": y},
        {"X": X, "y": spoiled(y[:, None], value)[:, 0]},
        {"X": X, "y": y, "phi": spoiled(X, value)},
    ):
        with pytest.raises(ValueError, match="contains"):
            TorchMLPRegressor(max_iter=1).fit(**arguments)


def test_bad_calls_are_refused() -> None:
    """A column of targets, and a prediction before a fit, raise."""
    X, y = line(4)
    with pytest.raises(ValueError, match="one target per row"):
        TorchMLPRegressor().fit(X, y[:, None])
    with pytest.raises(RuntimeError, match="call fit"):
        TorchMLPRegressor().predict(X)
    with pytest.raises(RuntimeError, match="call fit"):
        ProspectiveRegressor(TorchMLPRegressor()).predict(X, t=np.arange(4))


@pytest.mark.parametrize("early_stopping", [False, "prospective"])
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_training_that_diverges_is_refused(early_stopping: bool | str) -> None:
    """A step size so large that the parameters overflow raises."""
    X, y = line(20)
    model = TorchMLPRegressor(
        (4,), learning_rate_init=1e200, max_iter=5, early_stopping=early_stopping
    )
    with pytest.raises(ValueError, match="diverged"):
        model.fit(X, y)


class Recorder:
    """A regressor that records what it receives and predicts 0."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def fit(self, X: Any, y: Any, *, phi: Any, steps: Any) -> Recorder:
        """Record a fit."""
        self.calls.append({"X": X, "y": y, "phi": phi, "steps": steps})
        return self

    def predict(self, X: Any, *, phi: Any) -> Any:
        """Record a prediction."""
        self.calls.append({"X": X, "phi": phi})
        return np.zeros(len(X))


def test_the_wrapper_passes_time_features_and_no_classes() -> None:
    """``fit`` and ``predict`` pass each sample's features, and ``fit`` trains
    a new copy each time."""
    X, y = line(5)
    t = np.array([1, 2, 2, 4, 5])
    features = SinusoidalTimeFeatures(n_features=4)
    given_estimator = Recorder()
    learner = ProspectiveRegressor(given_estimator, features)
    first = learner.fit(X, y, t=t).estimator_
    assert first is not given_estimator
    assert given_estimator.calls == []
    np.testing.assert_array_equal(first.calls[0]["phi"], features.transform(t))
    np.testing.assert_array_equal(first.calls[0]["steps"], t)
    np.testing.assert_array_equal(learner.predict(X, t=t + 9), np.zeros(5))
    np.testing.assert_array_equal(first.calls[1]["phi"], features.transform(t + 9))
    assert learner.fit(X, y, t=t).estimator_ is not first
    assert not hasattr(learner, "classes_")
    plain = ProspectiveRegressor(Recorder()).fit(X, y, t=t)
    assert plain.estimator_.calls[0]["phi"] is None


def test_the_wrapper_fits_its_window_to_the_span() -> None:
    """Features with a window fit it to ``span``, as the classifier's do."""
    X, y = line(3)
    learner = ProspectiveRegressor(Recorder(), PolynomialTimeFeatures(degree=1))
    learner.fit(X, y, t=np.array([2, 3, 4]), span=(1, 9))
    np.testing.assert_array_equal(learner.steps_seen_, [1, 9])
    ends = learner.time_features_.transform(np.array([1, 9]))  # type: ignore[union-attr]
    np.testing.assert_allclose(ends[:, 0], [-1, 1])


class Constant:
    """A regressor that predicts one number."""

    def __init__(self, value: float) -> None:
        self.value = value

    def fit(self, X: Any, y: Any, *, t: Any, span: Any = None) -> Constant:
        """Learn nothing."""
        return self

    def predict(self, X: Any, *, t: Any) -> Any:
        """Predict the number for each row."""
        return np.full(len(X), self.value)


@settings(deadline=None, max_examples=25)
@given(value=st.floats(-3, 3), seed=st.integers(0, 2**32 - 1))
def test_prospective_risk_is_the_weighted_squared_error(
    value: float, seed: int
) -> None:
    """The risk is the mean over futures of the weighted squared error over
    offsets, and the instantaneous risk the squared error on the step."""
    w = np.array([0.5, 0.3, 0.2])

    class Weights:
        def to_array(self) -> np.ndarray:
            return w

    X, y, t, futures = make_periodic_regression(
        6, 2, checkpoints=[0, 3, 6], horizon=3, n_futures=4, random_state=seed
    )
    series = evaluate_over_time(
        Constant(value), X, y, t, futures, Weights(), mode="batch", loss="squared_error"
    )
    targets = futures["y"].reshape(3, 4, 3)
    expected = ((value - targets) ** 2 @ w).mean(axis=1)
    np.testing.assert_allclose([r["prospective_risk"] for r in series], expected)
    assert series[1]["instantaneous_risk"] is None  # its first fit
    np.testing.assert_allclose(series[2]["instantaneous_risk"], (value - y[5]) ** 2)


def test_evaluation_refuses_a_bad_loss_classes_and_shape() -> None:
    """An unknown loss, classes for a regressor, and predictions in a column,
    which would broadcast against the targets, raise."""
    X, y, t, futures = make_periodic_regression(
        3, checkpoints=[3], horizon=2, n_futures=2, random_state=0
    )
    call: dict[str, Any] = {"mode": "batch", "loss": "squared_error"}
    with pytest.raises(ValueError, match="loss must be"):
        evaluate_over_time(
            Constant(0),
            X,
            y,
            t,
            futures,
            UniformWeights(2),
            loss="huber",  # type: ignore[arg-type]
        )
    learner = ProspectiveRegressor(Constant(0))
    with pytest.raises(ValueError, match="mode='batch'"):
        evaluate_over_time(Constant(0), X, y, t, futures, UniformWeights(2))
    with pytest.raises(RuntimeError, match="call fit or partial_fit before"):
        learner.predict(X, t=t)
    with pytest.raises(ValueError, match="classes"):
        evaluate_over_time(
            Constant(0), X, y, t, futures, UniformWeights(2), classes=[0, 1], **call
        )

    class Column(Constant):
        def predict(self, X: Any, *, t: Any) -> Any:
            return np.zeros((len(X), 1))

    with pytest.raises(ValueError, match="one value per sample"):
        evaluate_over_time(Column(0), X, y, t, futures, UniformWeights(2), **call)


def test_a_resumed_regression_run_matches_an_unstopped_one() -> None:
    """A batch run resumed from its first checkpoint gives the same risks."""
    X, y, t, futures = make_periodic_regression(
        8, 2, checkpoints=[0, 4, 8], horizon=3, n_futures=2, random_state=0
    )
    learner = ProspectiveRegressor(
        TorchMLPRegressor((4,), max_iter=2, random_state=0),
        SinusoidalTimeFeatures(n_features=4),
    )
    call: dict[str, Any] = {"mode": "batch", "loss": "squared_error"}
    whole = evaluate_over_time(
        copy.deepcopy(learner), X, y, t, futures, UniformWeights(3), **call
    )
    rest = evaluate_over_time(
        learner, X, y, t, futures, UniformWeights(3), resume=whole[:2], **call
    )
    assert [r["prospective_risk"] for r in rest] == [
        r["prospective_risk"] for r in whole
    ]


@pytest.mark.slow
def test_time_lets_the_mlp_follow_the_switching_slope() -> None:
    """With time features the MLP's risk falls well below chance, 1, and
    without them it stays near chance."""
    X, y, t, futures = make_periodic_regression(
        500, 10, checkpoints=[500], horizon=200, n_futures=20, random_state=0
    )
    risks = []
    for features, rule in (
        (SinusoidalTimeFeatures(), "prospective"),
        (None, "classical"),
    ):
        model = TorchMLPRegressor(early_stopping=rule, random_state=0)
        series = evaluate_over_time(
            ProspectiveRegressor(model, features),
            X,
            y,
            t,
            futures,
            UniformWeights(200),
            mode="batch",
            loss="squared_error",
        )
        risks.append(series[0]["prospective_risk"])
    with_time, without = risks
    assert 0.01 < with_time < 0.2
    assert 0.9 < without < 1.2


def test_partial_fit_trains_on_from_the_last_parameters() -> None:
    """Passes over the same samples are the epochs of one fit: same parameters,
    same updates. New samples only move the input scaling too."""
    X, y = line(50)
    arguments: dict[str, Any] = {"hidden_layer_sizes": (4,), "random_state": 0}
    whole = TorchMLPRegressor(**arguments, max_iter=3, n_iter_no_change=3).fit(X, y)
    parts = TorchMLPRegressor(**arguments)
    for _ in range(3):
        assert parts.partial_fit(X, y) is parts
    np.testing.assert_allclose(parts.predict(X), whole.predict(X), atol=1e-12)
    assert parts.n_updates_ == whole.n_updates_ == 3 * 2
    before = parts.predict(X)
    parts.partial_fit(X[:5] + 1, y[:5])
    assert (parts.predict(X) != before).all()


def test_partial_fit_refuses_bad_samples() -> None:
    """A refused call leaves the network as it was."""
    X, y = line(10)
    model = TorchMLPRegressor((4,)).partial_fit(X, y)
    before = model.predict(X)
    with pytest.raises(ValueError, match="one target per row"):
        model.partial_fit(X, y[:-1])
    with pytest.raises(ValueError, match="must have 2 columns"):
        model.partial_fit(X[:, :1], y)
    with pytest.raises(ValueError, match="y"):
        model.partial_fit(X, np.full(10, np.nan))
    np.testing.assert_array_equal(model.predict(X), before)


def test_the_wrapper_trains_on_one_copy() -> None:
    """The regressor's partial_fit updates its own copy, with the features of
    each sample's step, in any order of steps."""
    X, y = line(20)
    t = np.random.default_rng(0).permutation(np.arange(1, 21))
    network = TorchMLPRegressor((4,), random_state=0)
    learner = ProspectiveRegressor(network, SinusoidalTimeFeatures())
    learner.partial_fit(X, y, t=t)
    inner = learner.estimator_
    learner.partial_fit(X, y, t=t)
    assert learner.estimator_ is inner is not network
    phi = SinusoidalTimeFeatures().fit(t).transform(t)
    alone = TorchMLPRegressor((4,), random_state=0)
    alone.partial_fit(X, y, phi=phi).partial_fit(X, y, phi=phi)
    np.testing.assert_allclose(learner.predict(X, t=t), alone.predict(X, phi=phi))
    assert learner.steps_seen_.tolist() == [1, 20]

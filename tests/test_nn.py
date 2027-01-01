"""Tests for the torch MLP classifier."""

from __future__ import annotations

import copy
import math
import pickle
from typing import Any

import numpy as np
import pytest
from _helpers import NOT_FINITE, sign_stream, spoiled
from hypothesis import given, settings
from hypothesis import strategies as st

pytest.importorskip("torch")

from prolearn.nn import TorchMLPClassifier


def empty(n_features: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """No samples, for a call that only sets up the model."""
    return np.empty((0, n_features)), np.empty(0, dtype=np.int64)


def test_setup_call_takes_no_step() -> None:
    """A call with no samples sets up the model without an update."""
    model = TorchMLPClassifier(random_state=0).partial_fit(*empty(), classes=[0, 1])
    assert model.n_updates_ == 0
    np.testing.assert_array_equal(model.classes_, [0, 1])
    proba = model.predict_proba(np.ones((3, 1)))
    assert proba.shape == (3, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1)


@settings(deadline=None, max_examples=20)
@given(n_samples=st.integers(1, 100), batch_size=st.integers(1, 40))
def test_one_epoch_per_call(n_samples: int, batch_size: int) -> None:
    """Each call takes one step per minibatch: one step for a small buffer."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n_samples, 2))
    y = rng.integers(0, 2, n_samples)
    model = TorchMLPClassifier(batch_size=batch_size, random_state=0)
    model.partial_fit(X, y, classes=[0, 1])
    assert model.n_updates_ == -(-n_samples // batch_size)


def test_scaler_matches_all_samples_seen() -> None:
    """The running mean and variance equal those of every row passed."""
    rng = np.random.default_rng(1)
    batches = [rng.normal(3, 2, size=(n, 3)) for n in (1, 5, 8, 2)]
    model = TorchMLPClassifier(random_state=0)
    for X in batches:
        model.partial_fit(X, np.zeros(len(X), dtype=int), classes=[0, 1])
    rows = np.vstack(batches)
    np.testing.assert_allclose(model._mean, rows.mean(axis=0))
    np.testing.assert_allclose(model._m2 / model._count, rows.var(axis=0))


def test_constant_column_becomes_zero() -> None:
    """A column with zero variance is centered and keeps a scale of 1."""
    model = TorchMLPClassifier(random_state=0)
    model.partial_fit(np.ones((4, 1)), np.zeros(4, dtype=int), classes=[0, 1])
    inputs = model._inputs(np.ones((2, 1)), np.empty((2, 0)))
    np.testing.assert_array_equal(inputs.numpy(), np.zeros((2, 1)))


def test_time_features_pass_unscaled() -> None:
    """phi joins the scaled inputs as it is."""
    model = TorchMLPClassifier(random_state=0)
    phi = np.array([[0.5, -1.0], [0.25, 1.0]])
    model.partial_fit(
        np.array([[1.0], [3.0]]), np.array([0, 1]), phi=phi, classes=[0, 1]
    )
    inputs = model._inputs(np.array([[1.0], [3.0]]), phi).numpy()
    np.testing.assert_allclose(inputs[:, 0], [-1, 1])
    np.testing.assert_allclose(inputs[:, 1:], phi)


def test_seed_reproduces_training() -> None:
    """The same random_state gives the same weights and predictions."""
    rng = np.random.default_rng(2)
    X, y = rng.normal(size=(40, 2)), rng.integers(0, 2, 40)
    probas = []
    for _ in range(2):
        model = TorchMLPClassifier(random_state=5)
        for start in range(0, 40, 8):
            model.partial_fit(
                X[start : start + 8], y[start : start + 8], classes=[0, 1]
            )
        probas.append(model.predict_proba(X))
    np.testing.assert_array_equal(probas[0], probas[1])


@pytest.mark.slow
def test_learns_a_separable_task() -> None:
    """Online steps learn the sign of a coordinate."""
    rng = np.random.default_rng(3)
    X = rng.uniform(-2, 2, size=(2000, 1))
    y = (X[:, 0] > 0).astype(int)
    model = TorchMLPClassifier(random_state=0)
    for start in range(0, 2000, 8):
        model.partial_fit(X[start : start + 8], y[start : start + 8], classes=[0, 1])
    assert np.mean(model.predict(X) == y) > 0.95


def test_fit_stops_on_a_plateau() -> None:
    """With no learning, fit stops after n_iter_no_change epochs past the first."""
    X, y = np.ones((10, 1)), np.array([0, 1] * 5)
    model = TorchMLPClassifier(learning_rate_init=0.0, random_state=0)
    model.fit(X, y)
    assert model.n_iter_ == 1 + model.n_iter_no_change


@pytest.mark.parametrize(
    ("losses", "epochs"),
    [
        # Falls smaller than tol do not count, so patience runs out at once.
        ([1.0, 1.0 - 5e-5, 1.0 - 9e-5, 1.0 - 1.2e-4], 4),
        # A fall of exactly tol counts, as in scikit-learn.
        ([1.0, 0.5, 0.5 - 1e-4, 0.5 - 1e-4, 0.5 - 1e-4, 0.5 - 1e-4], 6),
        # A fall of more than tol resets patience.
        ([1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5], 7),
    ],
)
def test_fit_patience_and_tolerance(
    losses: list[float], epochs: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stop after n_iter_no_change epochs that fall less than tol below the best."""
    sequence = iter(losses + [0.0] * 10)

    def epoch(*_args: object) -> float:
        return next(sequence)

    monkeypatch.setattr(TorchMLPClassifier, "_epoch", epoch)
    model = TorchMLPClassifier(tol=1e-4, n_iter_no_change=3, random_state=0)
    model.fit(np.ones((4, 1)), np.array([0, 1, 0, 1]))
    assert model.n_iter_ == epochs


def test_fit_stops_at_max_iter() -> None:
    """fit never takes more than max_iter epochs."""
    rng = np.random.default_rng(4)
    X, y = rng.normal(size=(64, 2)), rng.integers(0, 2, 64)
    model = TorchMLPClassifier(max_iter=3, tol=-1.0, random_state=0).fit(X, y)
    assert model.n_iter_ == 3
    assert model.n_updates_ == 3 * 2


def test_fit_starts_from_new_weights() -> None:
    """Two fits on the same data give the same model, whatever came before."""
    rng = np.random.default_rng(5)
    X, y = rng.normal(size=(40, 2)), rng.integers(0, 2, 40)
    once = TorchMLPClassifier(random_state=1).fit(X, y)
    twice = TorchMLPClassifier(random_state=1).fit(X[:10], y[:10]).fit(X, y)
    np.testing.assert_array_equal(once.predict_proba(X), twice.predict_proba(X))
    assert twice.n_updates_ == once.n_updates_


def test_fit_scales_with_its_own_samples() -> None:
    """fit standardizes with the mean and variance of its samples alone."""
    model = TorchMLPClassifier(random_state=0)
    model.partial_fit(np.full((5, 1), 100.0), np.zeros(5, dtype=int), classes=[0, 1])
    X = np.array([[1.0], [3.0]])
    model.fit(X, np.array([0, 1]))
    np.testing.assert_allclose(model._mean, [2.0])
    np.testing.assert_allclose(model._m2 / model._count, [1.0])


def test_fit_with_no_samples() -> None:
    """fit with no samples sets up the model, and needs the classes."""
    model = TorchMLPClassifier(random_state=0).fit(*empty(), classes=[0, 1])
    assert model.n_iter_ == 0
    assert model.n_updates_ == 0
    with pytest.raises(ValueError, match="classes must be given"):
        TorchMLPClassifier().fit(*empty())


@pytest.mark.slow
def test_fit_learns_a_separable_task() -> None:
    """fit learns the sign of a coordinate."""
    rng = np.random.default_rng(6)
    X = rng.uniform(-2, 2, size=(500, 1))
    y = (X[:, 0] > 0).astype(int)
    model = TorchMLPClassifier(random_state=0).fit(X, y)
    assert np.mean(model.predict(X) == y) > 0.95


def test_labels_map_to_classes() -> None:
    """Predictions use the given labels, not their indices."""
    model = TorchMLPClassifier(random_state=0)
    model.partial_fit(np.zeros((2, 1)), np.array([3, 7]), classes=[7, 3])
    assert set(model.predict(np.zeros((5, 1)))) <= {3, 7}


def test_pickles() -> None:
    """The model pickles, so the meter can size its state."""
    model = TorchMLPClassifier(random_state=0)
    model.partial_fit(np.ones((2, 1)), np.array([0, 1]), classes=[0, 1])
    clone = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(
        clone.predict_proba(np.ones((1, 1))), model.predict_proba(np.ones((1, 1)))
    )


def test_first_call_needs_classes() -> None:
    """The first call needs every label."""
    with pytest.raises(ValueError, match="classes"):
        TorchMLPClassifier().partial_fit(np.ones((1, 1)), [0])


def test_predict_before_fit() -> None:
    """Predicting before any update raises."""
    with pytest.raises(RuntimeError, match="partial_fit"):
        TorchMLPClassifier().predict(np.ones((1, 1)))


@pytest.mark.parametrize(
    ("X", "y", "phi", "match"),
    [
        (np.ones(3), [0, 1, 0], None, "two-dimensional"),
        (np.ones((2, 1)), [0], None, "one label"),
        (np.ones((1, 1)), [2], None, "outside"),
        (np.ones((2, 1)), [0, 1], np.ones(2), "phi"),
    ],
)
def test_invalid_samples(X: np.ndarray, y: list[int], phi: Any, match: str) -> None:
    """Invalid samples raise with a clear message."""
    with pytest.raises(ValueError, match=match):
        TorchMLPClassifier().partial_fit(X, y, phi=phi, classes=[0, 1])


def test_shapes_must_match_the_first_call() -> None:
    """Later calls need the same input and time-feature widths."""
    model = TorchMLPClassifier(random_state=0)
    model.partial_fit(np.ones((1, 2)), [0], phi=np.ones((1, 3)), classes=[0, 1])
    with pytest.raises(ValueError, match="X must have 2"):
        model.partial_fit(np.ones((1, 1)), [0], phi=np.ones((1, 3)))
    with pytest.raises(ValueError, match="phi must have 3"):
        model.partial_fit(np.ones((1, 2)), [0], phi=np.ones((1, 2)))


@settings(deadline=None, max_examples=30)
@given(
    counts=st.lists(st.integers(1, 3), min_size=2, max_size=12),
    fraction=st.sampled_from([0.1, 0.2, 0.5]),
)
def test_hold_out_takes_the_latest_whole_steps(
    counts: list[int], fraction: float
) -> None:
    """batch.hold_out: the held-out rows are the latest ceil(v T) steps, whole."""
    steps = np.repeat(np.arange(1, len(counts) + 1), counts)
    held_steps = math.ceil(fraction * len(counts))
    model = TorchMLPClassifier(
        early_stopping=True, validation_fraction=fraction, max_iter=1, random_state=0
    )
    seen: list[np.ndarray] = []
    original = model._choose_epochs

    def spy(inputs: Any, time: Any, index: Any, order: Any, held: Any) -> Any:
        seen.append(held.copy())
        return original(inputs, time, index, order, held)

    model._choose_epochs = spy  # type: ignore[method-assign]
    y = np.arange(steps.size) % 2
    model.fit(np.ones((steps.size, 1)), y, classes=[0, 1], steps=steps)
    if len(counts) - held_steps < 1:
        assert seen == []
    else:
        (held,) = seen
        np.testing.assert_array_equal(held, steps > len(counts) - held_steps)


def test_choose_epochs_keeps_the_best_held_out_epoch() -> None:
    """batch.choose_epochs: with no learning, the first epoch is best."""
    model = TorchMLPClassifier(
        learning_rate_init=0.0, early_stopping=True, n_iter_no_change=4, random_state=0
    )
    model.fit(np.ones((10, 1)), np.array([0, 1] * 5), classes=[0, 1])
    assert model.n_iter_ == 1
    # The search took 1 + 4 epochs of one step each, and the refit 1 epoch.
    assert model.n_updates_ == 5 + 1


def test_refit_trains_the_chosen_epochs_on_every_sample() -> None:
    """batch.refit: the final model is a fresh fit of e* epochs on all samples."""
    rng = np.random.default_rng(7)
    X, y = rng.normal(size=(30, 2)), rng.integers(0, 2, 30)
    stopped = TorchMLPClassifier(early_stopping=True, random_state=3).fit(X, y)
    plain = TorchMLPClassifier(
        max_iter=stopped.n_iter_, tol=-np.inf, random_state=3
    ).fit(X, y)
    assert plain.n_iter_ == stopped.n_iter_
    np.testing.assert_allclose(stopped.predict_proba(X), plain.predict_proba(X))


def test_too_few_steps_fall_back_to_the_loss_rule() -> None:
    """With one step nothing is left to train on, so fit uses the training loss."""
    early = TorchMLPClassifier(early_stopping=True, random_state=0)
    plain = TorchMLPClassifier(random_state=0)
    X, y = np.ones((1, 1)), np.array([1])
    early.fit(X, y, classes=[0, 1])
    plain.fit(X, y, classes=[0, 1])
    assert early.n_iter_ == plain.n_iter_
    np.testing.assert_allclose(early.predict_proba(X), plain.predict_proba(X))


def test_steps_must_match_and_not_decrease() -> None:
    """steps needs one step per row, in order."""
    model = TorchMLPClassifier(early_stopping=True)
    with pytest.raises(ValueError, match="one step per row"):
        model.fit(np.ones((3, 1)), [0, 1, 0], steps=[1, 2])
    with pytest.raises(ValueError, match="never decrease"):
        model.fit(np.ones((3, 1)), [0, 1, 0], steps=[2, 1, 3])


def scripted_losses(monkeypatch: pytest.MonkeyPatch, losses: list[list[float]]) -> None:
    """Make each held-out evaluation return the next scripted per-sample losses."""
    queue = iter(losses)

    def fake(self: TorchMLPClassifier, *args: Any) -> np.ndarray:
        return np.asarray(next(queue), dtype=np.float64)

    monkeypatch.setattr(TorchMLPClassifier, "_held_losses", fake)


def test_choose_epochs_keeps_the_least_loss_below_tol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """batch.choose_epochs: e* is the least L_e, even below tol of the best."""
    scripted_losses(monkeypatch, [[1.0], [0.5], [0.5 - 5e-5], [0.6], [0.6], [0.6]])
    model = TorchMLPClassifier(early_stopping=True, n_iter_no_change=3, random_state=0)
    model.fit(np.ones((5, 1)), np.array([0, 1, 0, 1, 0]), classes=[0, 1])
    assert model.n_iter_ == 3


def test_choose_epochs_weights_held_out_steps_equally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """batch.choose_epochs: L_e is the mean of step means, not of samples."""
    # Held-out steps 4 and 5, with 1 and 2 samples. Step means pick epoch 2:
    # (1 + 0) / 2 = 0.5, then (0 + 0.6) / 2 = 0.3. Sample means pick epoch 1.
    scripted_losses(
        monkeypatch, [[1.0, 0.0, 0.0], [0.0, 0.6, 0.6], [1.0] * 3, [1.0] * 3]
    )
    model = TorchMLPClassifier(
        early_stopping=True, validation_fraction=0.4, n_iter_no_change=2, random_state=0
    )
    steps = np.array([1, 2, 3, 4, 5, 5])
    model.fit(
        np.ones((6, 1)), np.array([0, 1, 0, 1, 0, 1]), classes=[0, 1], steps=steps
    )
    assert model.n_iter_ == 2


def test_choose_epochs_scales_by_the_training_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """batch.choose_epochs: the search standardizes with the training steps alone."""
    model = TorchMLPClassifier(early_stopping=True, max_iter=1, random_state=0)
    means: list[np.ndarray] = []
    original = model._choose_epochs

    def spy(*args: Any) -> Any:
        result = original(*args)
        means.append(model._mean.copy())
        return result

    model._choose_epochs = spy  # type: ignore[method-assign]
    X = np.arange(10, dtype=float).reshape(-1, 1)
    model.fit(X, np.arange(10) % 2, classes=[0, 1])
    np.testing.assert_allclose(means[0], [3.5])
    np.testing.assert_allclose(model._mean, [4.5])


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.5])
def test_validation_fraction_must_be_inside_zero_one(fraction: float) -> None:
    """A held-out share of 0 or 1 leaves nothing to hold out or to train on."""
    model = TorchMLPClassifier(early_stopping=True, validation_fraction=fraction)
    with pytest.raises(ValueError, match="validation_fraction"):
        model.fit(np.ones((5, 1)), [0, 1, 0, 1, 0])


def test_invscaling_follows_samples_seen_and_floor() -> None:
    """online.learn: the step is init / sqrt(n + 1), never below the floor."""
    model = TorchMLPClassifier(
        learning_rate="invscaling", learning_rate_init=0.3, learning_rate_min=0.01
    )
    model.samples_seen_ = 0
    assert model._step_size() == pytest.approx(0.3)
    model.samples_seen_ = 8
    assert model._step_size() == pytest.approx(0.1)
    model.samples_seen_ = 10**6
    assert model._step_size() == pytest.approx(0.01)


def test_invscaling_counts_samples_over_updates() -> None:
    """Each SGD step adds its minibatch's samples, repeats included."""
    model = TorchMLPClassifier(learning_rate="invscaling", random_state=0)
    X, y = np.ones((8, 1)), np.array([0, 1] * 4)
    model.partial_fit(X, y, classes=[0, 1])
    model.partial_fit(X, y)
    assert model.samples_seen_ == 16


def test_constant_rate_ignores_the_count() -> None:
    """The constant schedule keeps learning_rate_init."""
    model = TorchMLPClassifier(learning_rate_init=0.05)
    model.samples_seen_ = 1000
    assert model._step_size() == 0.05


def test_unknown_schedule() -> None:
    """Only constant and invscaling exist."""
    model = TorchMLPClassifier(learning_rate="adaptive")
    with pytest.raises(ValueError, match="learning_rate"):
        model.partial_fit(np.ones((2, 1)), [0, 1], classes=[0, 1])


@settings(deadline=None, max_examples=30)
@given(
    counts=st.lists(st.integers(1, 3), min_size=2, max_size=12),
    seed=st.integers(0, 50),
)
def test_classical_hold_out_takes_random_whole_steps(
    counts: list[int], seed: int
) -> None:
    """batch.hold_out, classical: ceil(v T) whole steps, drawn by the seed."""
    steps = np.repeat(np.arange(1, len(counts) + 1), counts)
    held_steps = math.ceil(0.2 * len(counts))
    seen: list[np.ndarray] = []

    def held_rows(random_state: int) -> np.ndarray:
        model = TorchMLPClassifier(
            early_stopping="classical", max_iter=1, random_state=random_state
        )
        original = model._choose_epochs

        def spy(inputs: Any, time: Any, index: Any, order: Any, held: Any) -> Any:
            seen.append(held.copy())
            return original(inputs, time, index, order, held)

        model._choose_epochs = spy  # type: ignore[method-assign]
        y = np.arange(steps.size) % 2
        model.fit(np.ones((steps.size, 1)), y, classes=[0, 1], steps=steps)
        return seen[-1]

    held = held_rows(seed)
    assert np.unique(steps[held]).size == held_steps
    # Whole steps: a step is held out with all of its samples or none.
    for step in np.unique(steps):
        assert held[steps == step].all() or not held[steps == step].any()
    np.testing.assert_array_equal(held, held_rows(seed))


def test_classical_hold_out_is_not_always_the_latest() -> None:
    """batch.hold_out, classical: some seed holds out an earlier step."""
    latest = []
    for seed in range(10):
        model = TorchMLPClassifier(
            early_stopping="classical", max_iter=1, random_state=seed
        )
        original = model._choose_epochs
        seen: list[np.ndarray] = []

        def spy(*args: Any, original: Any = original, seen: Any = seen) -> Any:
            seen.append(args[4].copy())
            return original(*args)

        model._choose_epochs = spy  # type: ignore[method-assign]
        model.fit(np.ones((10, 1)), np.arange(10) % 2, classes=[0, 1])
        latest.append(bool(seen[0][-2:].all()))
    assert not all(latest)


def test_keep_best_keeps_the_best_epoch_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """batch.keep_best with refit=False: classical keeps epoch e*, no refit."""
    scripted_losses(monkeypatch, [[1.0], [0.5], [0.9], [0.9]])
    model = TorchMLPClassifier(
        early_stopping="classical", refit=False, n_iter_no_change=2, random_state=0
    )
    states: list[dict[str, Any]] = []
    momenta: list[list[Any]] = []
    original = model._epoch

    def spy(*args: Any) -> Any:
        loss = original(*args)
        states.append({k: v.clone() for k, v in model._network.state_dict().items()})
        momenta.append(
            [
                model._optimizer.state[p]["momentum_buffer"].clone()
                for p in model._network.parameters()
            ]
        )
        return loss

    model._epoch = spy  # type: ignore[method-assign]
    model.fit(np.ones((5, 1)), np.array([0, 1, 0, 1, 0]), classes=[0, 1])
    assert model.n_iter_ == 2
    # Four search epochs of one step each, and no refit.
    assert len(states) == 4
    assert model.n_updates_ == 4
    for key, value in model._network.state_dict().items():
        np.testing.assert_array_equal(value.numpy(), states[1][key].numpy())
    # The optimizer's momentum is the one from that epoch too.
    for parameter, kept in zip(model._network.parameters(), momenta[1], strict=True):
        np.testing.assert_array_equal(
            model._optimizer.state[parameter]["momentum_buffer"].numpy(), kept.numpy()
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"early_stopping": "latest"}, "early_stopping"),
        ({"early_stopping": "classical", "max_partial_fit_steps": -1}, "max_partial"),
        ({"early_stopping": "classical", "max_partial_fit_steps": 2.5}, "max_partial"),
    ],
)
def test_invalid_early_stopping(kwargs: dict[str, Any], match: str) -> None:
    """An unknown rule or a bad search length is refused."""
    model = TorchMLPClassifier(**kwargs)
    with pytest.raises(ValueError, match=match):
        model.partial_fit(np.ones((8, 1)), np.arange(8) % 2, classes=[0, 1])


def buffer(n: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """A buffer of n samples, in step order."""
    rng = np.random.default_rng(n)
    return rng.normal(size=(n, 2)), np.arange(n) % 2


def spy_on_held(model: TorchMLPClassifier) -> list[np.ndarray]:
    """Record the samples each later partial_fit of the model holds out."""
    seen: list[np.ndarray] = []
    original = model._choose_steps

    def spy(features: Any, targets: Any, order: Any, held: Any) -> int:
        seen.append(held.copy())
        return original(features, targets, order, held)

    model._choose_steps = spy  # type: ignore[method-assign]
    return seen


@settings(deadline=None, max_examples=30)
@given(
    counts=st.lists(st.integers(0, 4), min_size=1, max_size=8).filter(any),
    rule=st.sampled_from(["prospective", "classical"]),
    fraction=st.sampled_from([0.1, 0.2, 0.5]),
    seed=st.integers(0, 20),
)
def test_online_hold_out(
    counts: list[int], rule: str, fraction: float, seed: int
) -> None:
    """online.hold_out: ceil(v N) whole steps of the N with samples, the latest
    or drawn at random. With no step left to train on, the update is one epoch."""
    model = TorchMLPClassifier(
        early_stopping=rule,
        validation_fraction=fraction,
        max_partial_fit_steps=1,
        random_state=seed,
    )
    seen = spy_on_held(model)
    steps = np.repeat(np.arange(len(counts)) + 5, counts)
    X, y = buffer(steps.size)
    model.partial_fit(X, y, classes=[0, 1], steps=steps)
    distinct = np.unique(steps)
    r = math.ceil(fraction * distinct.size)
    if distinct.size == r:
        assert seen == []
        assert model.partial_fit_steps_ == model.n_updates_ == 1
        return
    (held,) = seen
    out = np.unique(steps[held])
    assert out.size == r
    np.testing.assert_array_equal(held, np.isin(steps, out))
    if rule == "prospective":
        np.testing.assert_array_equal(out, distinct[-r:])


def online_held(seed: int) -> np.ndarray:
    """The samples the classical rule holds out of a buffer of 10 steps."""
    model = TorchMLPClassifier(
        early_stopping="classical", max_partial_fit_steps=1, random_state=seed
    )
    seen = spy_on_held(model)
    X, y = buffer(10)
    model.partial_fit(X, y, classes=[0, 1])
    return seen[0]


def test_online_classical_hold_out_is_random_and_seeded() -> None:
    """online.hold_out, classical: drawn by the seed, not always the latest."""
    np.testing.assert_array_equal(online_held(3), online_held(3))
    latest = np.arange(10) >= 8
    assert any(not np.array_equal(online_held(seed), latest) for seed in range(10))


def test_choose_steps_weights_each_held_out_step_equally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """online.choose_steps: the held-out loss is the mean over steps of each
    step's mean loss. The last two steps hold 3 samples and 1. One epoch fixes
    the lone sample and breaks one of the three, which ties over samples and
    wins over steps."""
    model = TorchMLPClassifier(
        early_stopping="prospective",
        validation_fraction=0.5,
        max_partial_fit_steps=1,
        random_state=0,
    )
    losses = iter([np.array([0.0, 0, 0, 1]), np.array([1.0, 0, 0, 0])])

    def fake(features: Any, targets: Any, held: Any) -> np.ndarray:
        return next(losses)

    monkeypatch.setattr(model, "_held_losses", fake)
    X, y = buffer(6)
    model.partial_fit(X, y, classes=[0, 1], steps=[1, 2, 3, 3, 3, 4])
    assert model.partial_fit_steps_ == 1


@pytest.mark.parametrize(
    ("steps", "match"),
    [
        ([1, 2], "one step per row"),
        ([2, 1, 3], "never decrease"),
        # Differences of unsigned integers wrap to positive ones.
        (np.array([2, 1, 3], dtype=np.uint8), "never decrease"),
        ([1, 2, np.nan], "steps contains NaN"),
        ([1, 2, np.inf], "steps contains infinity"),
    ],
)
@pytest.mark.parametrize("method", ["fit", "partial_fit"])
def test_both_fits_check_their_steps(method: str, steps: Any, match: str) -> None:
    """Both fits refuse steps of the wrong length, out of order or not finite."""
    X, y = buffer(3)
    with pytest.raises(ValueError, match=match):
        getattr(TorchMLPClassifier(), method)(X, y, classes=[0, 1], steps=steps)


def scripted_held_losses(
    monkeypatch: pytest.MonkeyPatch, model: TorchMLPClassifier, losses: list[float]
) -> None:
    """Make each held-out evaluation of partial_fit return the next loss."""
    queue = iter(losses)

    def fake(features: Any, targets: Any, held: Any) -> np.ndarray:
        return np.full(int(held.sum()), next(queue))

    monkeypatch.setattr(model, "_held_losses", fake)


@pytest.mark.parametrize(
    ("losses", "chosen"),
    [
        ([1.0, 0.9, 0.5, 0.7], 2),
        ([0.3, 0.9, 0.5, 0.7], 0),
        ([1.0, 0.5, 0.5, 0.5], 1),
        ([1.0, 0.9, 0.8, 0.7], 3),
    ],
)
def test_choose_steps_takes_the_least_held_out_loss(
    monkeypatch: pytest.MonkeyPatch, losses: list[float], chosen: int
) -> None:
    """online.choose_steps: k* is the least k with the least L_k, from 0 to K."""
    model = TorchMLPClassifier(
        early_stopping="prospective", max_partial_fit_steps=3, random_state=0
    )
    X, y = buffer()
    model.partial_fit(*empty(2), classes=[0, 1])
    scripted_held_losses(monkeypatch, model, losses)
    model.partial_fit(X, y)
    assert model.partial_fit_steps_ == chosen
    # Three search steps, then the refit's.
    assert model.n_updates_ == 3 + chosen


@pytest.mark.parametrize("rule", ["prospective", "classical"])
def test_choose_steps_restores_the_start(
    monkeypatch: pytest.MonkeyPatch, rule: str
) -> None:
    """online.choose_steps: with k* = 0 the weights and step count are unchanged."""
    model = TorchMLPClassifier(
        learning_rate="invscaling", early_stopping=rule, random_state=0
    )
    X, y = buffer()
    model.partial_fit(*empty(2), classes=[0, 1])
    before = {k: v.clone() for k, v in model._network.state_dict().items()}
    scripted_held_losses(monkeypatch, model, [0.0] + [1.0] * 10)
    model.partial_fit(X, y)
    assert model.partial_fit_steps_ == 0
    assert model.samples_seen_ == 0
    for key, value in model._network.state_dict().items():
        np.testing.assert_array_equal(value.numpy(), before[key].numpy())


def test_online_refit_takes_k_steps_on_every_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """online.refit: k* steps from the start on the whole buffer."""
    model = TorchMLPClassifier(
        learning_rate="invscaling", early_stopping="classical", random_state=0
    )
    X, y = buffer()
    model.partial_fit(*empty(2), classes=[0, 1])
    twin = TorchMLPClassifier(learning_rate="invscaling", random_state=0)
    twin.partial_fit(*empty(2), classes=[0, 1])
    scripted_held_losses(monkeypatch, model, [1.0, 0.9, 0.8, 0.7] + [0.9] * 7)
    model.partial_fit(X, y)
    assert model.partial_fit_steps_ == 3
    twin._update_scaler(X)
    features = twin._inputs(X, np.empty((8, 0)))
    targets = twin._labels(y)
    torch = pytest.importorskip("torch")
    for _ in range(3):
        twin._epoch(features, torch.from_numpy(targets))
    assert model.samples_seen_ == twin.samples_seen_ == 24
    np.testing.assert_allclose(model.predict_proba(X), twin.predict_proba(X))


def test_partial_fit_steps_count_optimizer_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """partial_fit_steps_ counts optimizer steps, not epochs, with early stopping.

    Eight samples in batches of two make four steps an epoch. The search runs
    three epochs on the six kept samples, three steps each, and k* = 2.
    """
    model = TorchMLPClassifier(
        batch_size=2,
        early_stopping="prospective",
        max_partial_fit_steps=3,
        random_state=0,
    )
    X, y = buffer()
    model.partial_fit(*empty(2), classes=[0, 1])
    scripted_held_losses(monkeypatch, model, [1.0, 0.9, 0.5, 0.7])
    model.partial_fit(X, y)
    assert model.partial_fit_steps_ == 2 * 4
    assert model.n_updates_ == 3 * 3 + 2 * 4


def test_online_too_few_steps_take_one_epoch() -> None:
    """With one sample nothing is left to train on, so partial_fit takes a step."""
    model = TorchMLPClassifier(early_stopping="prospective", random_state=0)
    model.partial_fit(np.ones((1, 2)), [1], classes=[0, 1])
    assert model.partial_fit_steps_ == 1
    assert model.n_updates_ == 1


def adagrad_by_hand(
    model: TorchMLPClassifier, X: np.ndarray, y: np.ndarray, n_steps: int
) -> dict[str, Any]:
    """The weights after n AdaGrad steps on (X, y), from the model's current
    weights and an empty sum G, written out as the online page states them:
    g = grad J + lambda theta, G = G + g * g, theta = theta - eta g / (sqrt G + eps).
    """
    torch = pytest.importorskip("torch")
    network = copy.deepcopy(model._network)
    model._update_scaler(X)
    features = model._inputs(X, np.empty((X.shape[0], 0)))
    targets = torch.from_numpy(model._labels(y))
    eta, lam, eps = model.learning_rate_init, model.weight_decay, 1e-10
    sums = {name: torch.zeros_like(p) for name, p in network.named_parameters()}
    for _ in range(n_steps):
        network.zero_grad()
        torch.nn.functional.cross_entropy(network(features), targets).backward()
        with torch.no_grad():
            for name, p in network.named_parameters():
                g = p.grad + lam * p
                sums[name] += g * g
                p -= eta * g / (sums[name].sqrt() + eps)
    return {k: v.detach().clone() for k, v in network.state_dict().items()}


@settings(deadline=None, max_examples=20)
@given(
    n=st.integers(1, 16),
    n_steps=st.integers(1, 3),
    rate=st.sampled_from([0.01, 0.1, 0.3]),
    seed=st.integers(0, 20),
)
def test_adagrad_step_follows_the_update(
    n: int, n_steps: int, rate: float, seed: int
) -> None:
    """online.learn: each AdaGrad step is g = grad J + lambda theta,
    G = G + g * g, theta = theta - eta g / (sqrt G + eps), and G carries over
    from one partial_fit to the next."""
    rng = np.random.default_rng(seed)
    X, y = rng.normal(size=(n, 2)), rng.integers(0, 2, n)
    model = TorchMLPClassifier(
        solver="adagrad", learning_rate_init=rate, random_state=seed
    )
    model.partial_fit(*empty(2), classes=[0, 1])
    twin = TorchMLPClassifier(
        solver="adagrad", learning_rate_init=rate, random_state=seed
    )
    twin.partial_fit(*empty(2), classes=[0, 1])
    for _ in range(n_steps):
        model.partial_fit(X, y)
    expected = adagrad_by_hand(twin, X, y, n_steps)
    for key, value in model._network.state_dict().items():
        np.testing.assert_allclose(value.numpy(), expected[key].numpy(), rtol=1e-10)


@pytest.mark.parametrize("rule", ["prospective", "classical"])
def test_adagrad_search_leaves_no_trace_in_the_sum(
    monkeypatch: pytest.MonkeyPatch, rule: str
) -> None:
    """online.choose_steps: with k* = 0 the weights and the whole optimizer state,
    the sum G and its step count, are unchanged."""
    model = TorchMLPClassifier(solver="adagrad", early_stopping=rule, random_state=0)
    X, y = buffer()
    model.partial_fit(*empty(2), classes=[0, 1])
    model.partial_fit(X, y)
    weights = {k: v.clone() for k, v in model._network.state_dict().items()}
    states = [
        {k: v.clone() for k, v in model._optimizer.state[p].items()}
        for p in model._network.parameters()
    ]
    scripted_held_losses(monkeypatch, model, [0.0] + [1.0] * 10)
    model.partial_fit(X, y)
    assert model.partial_fit_steps_ == 0
    for key, value in model._network.state_dict().items():
        np.testing.assert_array_equal(value.numpy(), weights[key].numpy())
    for p, before in zip(model._network.parameters(), states, strict=True):
        after = model._optimizer.state[p]
        assert set(after) == set(before) == {"step", "sum"}
        for key in before:
            np.testing.assert_array_equal(after[key].numpy(), before[key].numpy())


def test_adagrad_refit_matches_k_steps_by_hand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """online.refit: k* AdaGrad steps from the start on the whole buffer."""
    model = TorchMLPClassifier(
        solver="adagrad", early_stopping="prospective", random_state=0
    )
    twin = TorchMLPClassifier(solver="adagrad", random_state=0)
    X, y = buffer()
    model.partial_fit(*empty(2), classes=[0, 1])
    twin.partial_fit(*empty(2), classes=[0, 1])
    scripted_held_losses(monkeypatch, model, [1.0, 0.9, 0.8, 0.7] + [0.9] * 7)
    model.partial_fit(X, y)
    assert model.partial_fit_steps_ == 3
    expected = adagrad_by_hand(twin, X, y, 3)
    for key, value in model._network.state_dict().items():
        np.testing.assert_allclose(value.numpy(), expected[key].numpy(), rtol=1e-10)


@pytest.mark.parametrize(
    ("solver", "name"), [("sgd", "SGD"), ("adamw", "AdamW"), ("adagrad", "Adagrad")]
)
def test_solver_builds_its_optimizer(solver: str, name: str) -> None:
    """Each solver builds PyTorch's optimizer of that name with its settings."""
    model = TorchMLPClassifier(
        solver=solver,
        learning_rate_init=0.02,
        beta_1=0.8,
        beta_2=0.99,
        epsilon=1e-6,
        weight_decay=0.03,
    )
    model.partial_fit(*empty(2), classes=[0, 1])
    assert type(model._optimizer).__name__ == name
    group = model._optimizer.param_groups[0]
    assert group["lr"] == 0.02
    assert group["weight_decay"] == 0.03
    if solver == "adamw":
        assert group["betas"] == (0.8, 0.99)
        assert group["eps"] == 1e-6
    if solver == "adagrad":
        assert group["eps"] == 1e-10
        assert group["lr_decay"] == 0


@pytest.mark.parametrize("solver", ["adamw", "adagrad"])
def test_adaptive_solvers_ignore_the_schedule(solver: str) -> None:
    """The adaptive solvers step at learning_rate_init whatever the schedule."""
    model = TorchMLPClassifier(
        solver=solver, learning_rate="invscaling", learning_rate_init=0.1
    )
    model.samples_seen_ = 1000
    assert model._step_size() == 0.1


def test_unknown_solver() -> None:
    """Only sgd, adamw and adagrad exist."""
    model = TorchMLPClassifier(solver="lbfgs")
    with pytest.raises(ValueError, match="solver"):
        model.partial_fit(np.ones((2, 1)), [0, 1], classes=[0, 1])


def test_classical_refit_trains_the_chosen_epochs_on_every_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """batch.refit with refit=True: classical refits e* epochs on all samples."""
    scripted_losses(monkeypatch, [[1.0], [0.5], [0.9], [0.9]])
    X, y = np.arange(5, dtype=float)[:, None], np.array([0, 1, 0, 1, 0])
    model = TorchMLPClassifier(
        early_stopping="classical", refit=True, n_iter_no_change=2, random_state=1
    )
    held: list[np.ndarray] = []
    epochs: list[int] = []
    choose, epoch = model._choose_epochs, model._epoch

    def spy_choose(*args: Any) -> Any:
        held.append(args[4].copy())
        return choose(*args)

    def spy_epoch(*args: Any) -> Any:
        epochs.append(1)
        return epoch(*args)

    model._choose_epochs = spy_choose  # type: ignore[method-assign]
    model._epoch = spy_epoch  # type: ignore[method-assign]
    model.fit(X, y, classes=[0, 1])
    # batch.hold_out, classical: one random step, not the latest here.
    assert held[0].sum() == 1
    assert not held[0][-1]
    # Four search epochs, then a refit of e* = 2 epochs, each one step.
    assert model.n_iter_ == 2
    assert len(epochs) == 4 + 2
    assert model.n_updates_ == 4 + 2
    plain = TorchMLPClassifier(max_iter=2, tol=-np.inf, random_state=1).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X), plain.predict_proba(X))


def test_prospective_keep_keeps_the_best_epoch_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """batch.keep_best with refit=False: prospective keeps epoch e*, no refit."""
    scripted_losses(monkeypatch, [[1.0], [0.5], [0.9], [0.9]])
    model = TorchMLPClassifier(
        early_stopping="prospective", refit=False, n_iter_no_change=2, random_state=0
    )
    held: list[np.ndarray] = []
    states: list[dict[str, Any]] = []
    choose, epoch = model._choose_epochs, model._epoch

    def spy_choose(*args: Any) -> Any:
        held.append(args[4].copy())
        return choose(*args)

    def spy_epoch(*args: Any) -> Any:
        loss = epoch(*args)
        states.append({k: v.clone() for k, v in model._network.state_dict().items()})
        return loss

    model._choose_epochs = spy_choose  # type: ignore[method-assign]
    model._epoch = spy_epoch  # type: ignore[method-assign]
    model.fit(np.ones((5, 1)), np.array([0, 1, 0, 1, 0]), classes=[0, 1])
    # batch.hold_out, prospective: the latest step alone.
    np.testing.assert_array_equal(held[0], [False, False, False, False, True])
    assert model.n_iter_ == 2
    # Four search epochs of one step each, and no refit.
    assert len(states) == 4
    assert model.n_updates_ == 4
    for key, value in model._network.state_dict().items():
        np.testing.assert_array_equal(value.numpy(), states[1][key].numpy())


@pytest.mark.parametrize("refit", [True, False])
def test_partial_fit_ignores_refit(refit: bool) -> None:
    """online.refit: partial_fit takes the chosen steps on every sample anyway."""
    rng = np.random.default_rng(10)
    X, y = rng.normal(size=(8, 2)), rng.integers(0, 2, 8)
    a = TorchMLPClassifier(early_stopping="classical", refit=refit, random_state=5)
    b = TorchMLPClassifier(early_stopping="classical", random_state=5)
    a.partial_fit(X, y, classes=[0, 1])
    b.partial_fit(X, y, classes=[0, 1])
    assert a.partial_fit_steps_ == b.partial_fit_steps_
    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X))


@pytest.mark.parametrize("validation_loss", ["zero_one_loss", "log_loss"])
@given(seed=st.integers(0, 2**16))
@settings(max_examples=10, deadline=None)
def test_held_losses_score_the_validation_loss(validation_loss: str, seed: int) -> None:
    """batch.choose_epochs and online.choose_steps: L scores the 0-1 loss, or
    the log loss."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(12, 2))
    y = rng.integers(0, 3, 12)
    model = TorchMLPClassifier(
        max_iter=2, validation_loss=validation_loss, random_state=seed
    ).fit(X, y, classes=[0, 1, 2])
    features = model._inputs(X, np.empty((12, 0)))
    targets = torch.from_numpy(y)
    held = torch.from_numpy(rng.random(12) < 0.5)
    if validation_loss == "zero_one_loss":
        expected = (model.predict(X) != y).astype(np.float64)
    else:
        expected = -np.log(model.predict_proba(X)[np.arange(12), y])
    np.testing.assert_allclose(
        model._held_losses(features, targets, held), expected[held.numpy()], rtol=1e-5
    )


def test_invalid_validation_loss() -> None:
    """A validation_loss scikit-learn does not name is refused."""
    model = TorchMLPClassifier(early_stopping=True, validation_loss="accuracy")
    with pytest.raises(ValueError, match="validation_loss"):
        model.fit(np.ones((10, 1)), np.arange(10) % 2)


@pytest.mark.parametrize(
    ("min_iter", "patience", "losses", "expected"),
    [
        (0, 2, [0.1, 0.5, 0.4, 0.6, 0.6], 1),
        (2, 2, [0.1, 0.5, 0.4, 0.6, 0.6], 3),
        # With patience 1, epoch 2 would stop the search, but it comes before
        # min_iter, so it does not count as stale.
        (3, 1, [0.1, 0.2, 0.5, 0.6, 0.6], 3),
    ],
)
def test_choose_epochs_starts_at_min_iter(
    monkeypatch: pytest.MonkeyPatch,
    min_iter: int,
    patience: int,
    losses: list[float],
    expected: int,
) -> None:
    """batch.choose_epochs: no epoch before min_iter is chosen or counts stale."""
    scripted_losses(monkeypatch, [[loss] for loss in losses])
    model = TorchMLPClassifier(
        early_stopping=True,
        n_iter_no_change=patience,
        min_iter=min_iter,
        random_state=0,
    )
    model.fit(np.ones((5, 1)), np.array([0, 1, 0, 1, 0]), classes=[0, 1])
    assert model.n_iter_ == expected


def test_min_iter_above_max_iter_is_refused() -> None:
    """min_iter may not exceed max_iter."""
    model = TorchMLPClassifier(max_iter=3, min_iter=4)
    with pytest.raises(ValueError, match="min_iter"):
        model.fit(np.ones((4, 1)), np.array([0, 1, 0, 1]))


@pytest.mark.parametrize("value", NOT_FINITE)
@pytest.mark.parametrize("name", ["X", "phi"])
@pytest.mark.parametrize("call", ["fit", "partial_fit", "predict", "predict_proba"])
def test_non_finite_inputs_are_refused(call: str, name: str, value: float) -> None:
    """NaN or infinity in X or phi is refused, and the model stays as it was."""
    X, y, _ = sign_stream(12, 2)
    data = {"X": X, "phi": np.ones((12, 2))}
    model = TorchMLPClassifier(max_iter=1, random_state=0).fit(y=y, **data)
    before = pickle.dumps(vars(model))
    bad: dict[str, Any] = {**data, name: spoiled(data[name], value)}
    if call in ("fit", "partial_fit"):
        bad["y"] = y
    with pytest.raises(ValueError, match=rf"{name} contains (NaN|infinity)"):
        getattr(model, call)(**bad)
    assert pickle.dumps(vars(model)) == before


@pytest.mark.parametrize("call", ["fit", "partial_fit"])
def test_refused_first_call_sets_nothing_up(call: str) -> None:
    """A first call with NaN leaves the model as it was made."""
    X, y, _ = sign_stream(12)
    model = TorchMLPClassifier(random_state=0)
    before = dict(vars(model))
    with pytest.raises(ValueError, match="X contains NaN"):
        getattr(model, call)(spoiled(X, np.nan), y, classes=[0, 1])
    assert vars(model) == before


def test_nan_is_refused_before_an_early_stopping_search() -> None:
    """NaN is named as the error, where no epoch's loss could be the best."""
    X, y, _ = sign_stream(20)
    model = TorchMLPClassifier(
        early_stopping=True, validation_loss="log_loss", refit=False
    )
    with pytest.raises(ValueError, match="X contains NaN"):
        model.fit(spoiled(X, np.nan), y)


def test_empty_inputs_are_taken() -> None:
    """No samples hold no NaN, so every call takes them."""
    X, y = empty()
    phi = np.empty((0, 2))
    model = TorchMLPClassifier(random_state=0)
    model.fit(X, y, phi=phi, classes=[0, 1]).partial_fit(X, y, phi=phi)
    assert model.predict_proba(X, phi=phi).shape == (0, 2)
    assert model.predict(X, phi=phi).shape == (0,)


EARLY_STOPPING: list[dict[str, Any]] = [
    {"early_stopping": False},
    *(
        {"early_stopping": rule, "validation_loss": loss, "refit": refit}
        for rule in ("prospective", "classical")
        for loss in ("log_loss", "zero_one_loss")
        for refit in (True, False)
    ),
]


@pytest.mark.parametrize("stopping", EARLY_STOPPING)
@pytest.mark.parametrize(
    ("rate", "x_scale", "phi_scale"),
    [(1e8, 1, 1), (1e10, 1, 1), (0.1, 1e200, 1), (0.1, 1, 1e200)],
)
def test_diverged_training_is_refused(
    stopping: dict[str, Any], rate: float, x_scale: float, phi_scale: float
) -> None:
    """Finite inputs that training diverges on raise, whatever the stopping rule."""
    X, y, _ = sign_stream(200, 2)
    model = TorchMLPClassifier(
        learning_rate_init=rate, max_iter=10, random_state=0, **stopping
    )
    with pytest.raises(ValueError, match="training diverged"):
        model.fit(X * x_scale, y, phi=np.full((200, 1), float(phi_scale)))


@pytest.mark.parametrize("validation_loss", ["zero_one_loss", "log_loss"])
def test_a_search_that_diverges_late_keeps_its_best_epoch(
    validation_loss: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """batch.keep_best: NaN after a finite epoch leaves that epoch the best.

    The held-out labels are all the first class, which the 0-1 loss takes
    NaN predictions for, so a diverged epoch would otherwise score 0.
    """
    torch = pytest.importorskip("torch")
    epoch = TorchMLPClassifier._epoch

    def diverge(self: Any, *args: Any) -> float:
        loss = epoch(self, *args)
        with torch.no_grad():
            bias = self._network[-1].bias
            # The first epoch predicts the second class, and the rest NaN.
            bias.copy_(torch.tensor([0.0, 1e3]) if self.n_iter_ == 0 else bias * np.nan)
        return loss

    monkeypatch.setattr(TorchMLPClassifier, "_epoch", diverge)
    X, _, _ = sign_stream(20)
    model = TorchMLPClassifier(
        early_stopping=True,
        validation_loss=validation_loss,
        refit=False,
        max_iter=5,
        random_state=0,
    )
    model.fit(X, np.array([0, 1] * 8 + [0] * 4))
    assert model.n_iter_ == 1
    assert np.isfinite(model.predict_proba(X)).all()


@pytest.mark.slow
@pytest.mark.mps
def test_mlp_on_mps_works_in_float32_and_predicts_as_the_cpu_does(
    tmp_path: Any,
) -> None:
    """Device: on MPS the weights are float32, the predictions are close to
    the CPU's, and a saved model loads back on MPS."""
    X, y, _ = sign_stream(40, 2)
    cpu = TorchMLPClassifier(max_iter=5, random_state=0, device="cpu").fit(X, y)
    mps = TorchMLPClassifier(max_iter=5, random_state=0, device="mps").fit(X, y)
    assert mps.device_ == "mps"
    assert str(next(mps._network.parameters()).dtype) == "torch.float32"
    np.testing.assert_allclose(mps.predict_proba(X), cpu.predict_proba(X), atol=1e-3)
    mps.save(tmp_path)
    loaded = TorchMLPClassifier(max_iter=5, random_state=0, device="mps")
    loaded.load(tmp_path)
    np.testing.assert_allclose(loaded.predict_proba(X), mps.predict_proba(X))

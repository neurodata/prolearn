"""Tests for the torch GRU classifier, one property per step."""

from __future__ import annotations

import pickle
from typing import Any, Literal

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from prolearn.model_selection import evaluate_over_time
from prolearn.nn import TorchGRUClassifier, _device
from prolearn.preprocessing import PolynomialTimeFeatures, SinusoidalTimeFeatures
from prolearn.weights import UniformWeights

# prolearn.nn imports without torch, which only training needs.
torch = pytest.importorskip("torch")

SMALL: dict[str, Any] = {
    "hidden_size": 8,
    "num_layers": 1,
    "context_length": 8,
    "n_queries": 4,
    "max_iter": 3,
    # Exact results, whatever GPU the test machine has.
    "device": "cpu",
}

MPS = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")


def model(**kwargs: Any) -> TorchGRUClassifier:
    """A small model, trained on offsets up to 5."""
    settings: dict[str, Any] = {
        **SMALL,
        "weights": UniformWeights(5),
        "random_state": 0,
        **kwargs,
    }
    return TorchGRUClassifier(**settings)


def stream(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One sample per step, labelled by the sign of x."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 1))
    return X, (X[:, 0] > 0).astype(int), np.arange(1, n + 1)


def test_defaults_match_the_transformer_training() -> None:
    """The sizes and training settings default as the learner's page gives."""
    params = TorchGRUClassifier().__dict__
    assert params == {
        "hidden_size": 64,
        "num_layers": 2,
        "offset_width": 64,
        "head_width": 64,
        "rollout": False,
        "context_length": 64,
        "n_queries": 8,
        "weights": None,
        "time_features": None,
        "solver": "adamw",
        "learning_rate": 0.001,
        "weight_decay": 0.01,
        "batch_size": 32,
        "max_iter": 100,
        "tol": 1e-4,
        "n_iter_no_change": 10,
        "min_iter": 0,
        "early_stopping": False,
        "validation_fraction": 0.2,
        "validation_loss": "zero_one_loss",
        "random_state": None,
        "device": "auto",
    }


@pytest.mark.slow
def test_learn_uses_adamw() -> None:
    """Learn: AdamW trains every parameter, at the rate given and decay 0.01."""
    X, y, t = stream(20)
    fitted = model(learning_rate=0.003, max_iter=1).fit(X, y, t=t)
    (optimizer,) = fitted._optimizers
    assert isinstance(optimizer, torch.optim.AdamW)
    (group,) = optimizer.param_groups
    assert group["lr"] == 0.003
    assert group["weight_decay"] == 0.01
    assert len(group["params"]) == len(list(fitted._network.parameters()))


def test_network_sizes() -> None:
    """Predict: the GRU reads x and one-hot y, and the head embeds H offsets."""
    X, y, t = stream(20)
    fitted = model(hidden_size=8, num_layers=2, max_iter=1).fit(X, y, t=t)
    gru = fitted._network["gru"]
    assert (gru.input_size, gru.hidden_size, gru.num_layers) == (1 + 2, 8, 2)
    assert fitted._network["offsets"].num_embeddings == 5
    hidden, out = fitted._network["head"][0], fitted._network["head"][2]
    assert (hidden.in_features, hidden.out_features) == (8 + 1 + 64, 64)
    assert out.out_features == 2


def test_widths_set_the_offset_embedding_and_head() -> None:
    """Predict: offset_width sets the embedding, head_width the hidden layer."""
    X, y, t = stream(20)
    fitted = model(offset_width=3, head_width=5, max_iter=1).fit(X, y, t=t)
    assert fitted._network["offsets"].embedding_dim == 3
    hidden, out = fitted._network["head"][0], fitted._network["head"][2]
    assert (hidden.in_features, hidden.out_features) == (8 + 1 + 3, 5)
    assert out.in_features == 5


@pytest.mark.parametrize(
    ("solver", "kind", "extra"),
    [
        ("sgd", "SGD", {"momentum": 0.9, "nesterov": True}),
        ("adagrad", "Adagrad", {}),
        ("adamw", "AdamW", {}),
    ],
)
def test_learn_uses_the_solver(solver: str, kind: str, extra: dict[str, Any]) -> None:
    """Learn: the solver trains every parameter at its rate and weight decay,
    with the MLP's SGD momentum."""
    X, y, t = stream(20)
    fitted = model(
        solver=solver, learning_rate=0.02, weight_decay=1e-5, max_iter=1
    ).fit(X, y, t=t)
    (optimizer,) = fitted._optimizers
    assert isinstance(optimizer, getattr(torch.optim, kind))
    (group,) = optimizer.param_groups
    assert group["lr"] == 0.02
    assert group["weight_decay"] == 1e-5
    for name, value in extra.items():
        assert group[name] == value
    assert len(group["params"]) == len(list(fitted._network.parameters()))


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


def test_online_learn_steps_once_with_a_full_context() -> None:
    """Online learn: one step per call, once a full context precedes a query."""
    X, y, t = stream(20)
    online = model().partial_fit(X[:0], y[:0], t=t[:0], classes=[0, 1])
    online.partial_fit(X[:8], y[:8], t=t[:8])
    assert online.n_updates_ == 0
    online.partial_fit(X[:12], y[:12], t=t[:12])
    assert online.n_updates_ == 1


def test_early_stopping_records_its_epochs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Learn: the prospective rule refits for the epoch count it chose."""
    X, y, t = stream(60)
    chosen: list[int] = []
    search = TorchGRUClassifier._choose_epochs

    def spy(self: TorchGRUClassifier, *args: Any) -> tuple[int, int] | None:
        found = search(self, *args)
        assert found is not None
        chosen.append(found[0])
        return found

    monkeypatch.setattr(TorchGRUClassifier, "_choose_epochs", spy)
    fitted = model(early_stopping=True, max_iter=4).fit(X, y, t=t)
    assert len(chosen) == 1
    assert fitted.n_iter_ == chosen[0]


def test_seeded_fits_repeat() -> None:
    """Learn: with a seed, two fits give the same predictions."""
    X, y, t = stream(30)
    a = model().fit(X, y, t=t).predict_proba(X[:4], t=[31, 32, 33, 34])
    b = model().fit(X, y, t=t).predict_proba(X[:4], t=[31, 32, 33, 34])
    np.testing.assert_array_equal(a, b)


def fitted_model() -> TorchGRUClassifier:
    """A model fitted on 30 steps, its context the last 8 samples."""
    X, y, t = stream(30)
    return model(max_iter=2).fit(X, y, t=t)


def test_predictions_are_distributions() -> None:
    """Predict: each query gets a distribution over the classes."""
    proba = fitted_model().predict_proba(np.ones((4, 1)), t=[31, 32, 33, 34])
    assert proba.shape == (4, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1)


@settings(deadline=None, max_examples=20)
@given(st.integers(0, 1000))
def test_predict_sees_offsets_not_steps(shift: int) -> None:
    """Predict: moving every step by the same amount changes nothing.

    The GRU sees no step, only each query's offset from the context's latest
    sample.
    """
    fitted = fitted_model()
    query = np.array([[0.3], [-0.2]])
    before = fitted.predict_proba(query, t=[31, 33])
    fitted.context_t_ = fitted.context_t_ + shift
    after = fitted.predict_proba(query, t=[31 + shift, 33 + shift])
    np.testing.assert_allclose(before, after, rtol=1e-6)


def test_predict_ignores_the_steps_of_earlier_samples() -> None:
    """Predict: only the latest sample's step enters, through the offset."""
    fitted = fitted_model()
    query = np.array([[0.3]])
    before = fitted.predict_proba(query, t=[32])
    fitted.context_t_ = np.r_[fitted.context_t_[:-1] - 50, fitted.context_t_[-1]]
    np.testing.assert_allclose(fitted.predict_proba(query, t=[32]), before)


def test_predict_reads_the_order_of_the_context() -> None:
    """Predict: the GRU reads the context in order."""
    fitted = fitted_model()
    query = np.array([[0.3]])
    before = fitted.predict_proba(query, t=[32])
    order = np.arange(8)[::-1]
    fitted.context_X_ = fitted.context_X_[order]
    fitted.context_y_ = fitted.context_y_[order]
    assert not np.allclose(fitted.predict_proba(query, t=[32]), before)


def test_predict_tells_offsets_apart() -> None:
    """Predict: the same input at two offsets within H can differ."""
    fitted = fitted_model()
    proba = fitted.predict_proba(np.zeros((2, 1)), t=[31, 34])
    assert not np.allclose(proba[0], proba[1])


def test_predict_clips_offsets_past_the_horizon() -> None:
    """Predict: an offset past H takes the embedding of H."""
    fitted = fitted_model()
    proba = fitted.predict_proba(np.zeros((3, 1)), t=[35, 36, 90])
    np.testing.assert_allclose(proba[1:], np.repeat(proba[:1], 2, axis=0))


def test_predict_refuses_queries_inside_the_context() -> None:
    """Predict: a query at or before the context's latest step is refused."""
    with pytest.raises(ValueError, match="after the context's latest step"):
        fitted_model().predict_proba(np.zeros((1, 1)), t=[30])


def test_untrained_model_predicts_from_an_empty_context() -> None:
    """Predict: an empty context gives a zero state, and offsets from step 0."""
    online = model().partial_fit(np.empty((0, 1)), np.empty(0), t=[], classes=[0, 1])
    proba = online.predict_proba(np.ones((3, 1)), t=[1, 2, 9])
    network = online._network
    joined = torch.cat(
        [
            torch.zeros(3, 8),
            torch.ones(3, 1),
            network["offsets"](torch.tensor([0, 1, 4])),
        ],
        dim=-1,
    )
    with torch.no_grad():
        expected = torch.softmax(network["head"](joined).double(), dim=-1)
    np.testing.assert_allclose(proba, expected.numpy(), rtol=1e-6)
    with pytest.raises(ValueError, match="after the context's latest step"):
        online.predict_proba(np.ones((1, 1)), t=[0])


def recorder(calls: list[tuple[int, ...]]) -> Any:
    """A forward hook that records the shape of each input the GRU reads."""

    def hook(_module: Any, inputs: tuple[Any, ...], _output: Any) -> None:
        calls.append(tuple(inputs[0].shape))

    return hook


def test_one_gru_pass_per_context() -> None:
    """Predict: every query on a context reuses one pass of the GRU."""
    fitted = fitted_model()
    calls: list[tuple[int, ...]] = []
    hook = fitted._network["gru"].register_forward_hook(recorder(calls))
    fitted.predict_proba(np.zeros((2000, 1)), t=np.full(2000, 31))
    hook.remove()
    assert calls == [(1, 8, 3)]


def test_online_contexts_take_one_pass_each() -> None:
    """Online learn: each query's context is read once, in one batch."""
    X, y, t = stream(20)
    online = model().partial_fit(X[:0], y[:0], t=t[:0], classes=[0, 1])
    calls: list[tuple[int, ...]] = []
    online._network["gru"].register_forward_hook(recorder(calls))
    online.partial_fit(X, y, t=t)
    assert calls == [(4, 8, 3)]


def test_model_pickles() -> None:
    """The model pickles, as the meter measures its size."""
    fitted = pickle.loads(pickle.dumps(fitted_model()))
    assert fitted.predict(np.zeros((2, 1)), t=[31, 32]).shape == (2,)


def test_update_context_changes_predictions() -> None:
    """Predict: a query reads the context that update_context moved.

    The query sits one step after the context's latest sample both times,
    so only the samples read differ.
    """
    X, y, t = stream(40)
    fitted = model(max_iter=2).fit(X[:20], y[:20], t=t[:20])
    before = fitted.predict_proba(np.ones((1, 1)), t=[21])
    fitted.update_context(X[20:24], 1 - y[20:24], t=t[20:24])
    after = fitted.predict_proba(np.ones((1, 1)), t=[25])
    assert not np.allclose(before, after)


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"hidden_size": 0}, "hidden_size"),
        ({"num_layers": 0}, "num_layers"),
        ({"offset_width": 0}, "offset_width"),
        ({"head_width": 0}, "head_width"),
        ({"solver": "muon"}, "solver"),
        ({"weight_decay": -1.0}, "weight_decay"),
        ({"weights": None}, "weights"),
    ],
)
def test_bad_params_are_refused(params: dict[str, Any], match: str) -> None:
    """A model needs positive sizes, a known solver, a weight decay of 0 or
    more, and weights over offsets."""
    X, y, t = stream(20)
    with pytest.raises(ValueError, match=match):
        model(**params).fit(X, y, t=t)


@pytest.mark.parametrize("mode", ["batch", "online"])
def test_runs_in_evaluate_over_time(mode: Literal["batch", "online"]) -> None:
    """Perceive: the evaluation loop runs the GRU in either mode."""
    X, y, t = stream(30)
    future_t = np.repeat([10, 30], 5) + np.tile(np.arange(1, 6), 2)
    futures = {
        "X": np.zeros((10, 1)),
        "y": np.zeros(10, dtype=int),
        "t": future_t,
        "checkpoint": np.repeat([10, 30], 5),
        "future": np.zeros(10, dtype=int),
    }
    series = evaluate_over_time(
        model(max_iter=1),
        X,
        y,
        t,
        futures,
        UniformWeights(5),
        mode=mode,
        buffer_size=8 + 5 + 4,
    )
    assert [point["t"] for point in series] == [10, 30]
    assert all(0 <= point["prospective_risk"] <= 1 for point in series)


def scripted_held_out(monkeypatch: pytest.MonkeyPatch, losses: list[float]) -> None:
    """Make each epoch's held-out loss the next scripted value."""
    queue = iter(losses)

    def fake(self: TorchGRUClassifier, *args: Any) -> np.ndarray:
        held = args[-1]
        return np.full(len(held), next(queue))

    monkeypatch.setattr(TorchGRUClassifier, "_held_out_losses", fake)


@pytest.mark.parametrize(
    ("min_iter", "expected"),
    [(0, 1), (2, 3)],
)
def test_min_iter_bars_the_first_epochs(
    monkeypatch: pytest.MonkeyPatch, min_iter: int, expected: int
) -> None:
    """batch.choose_epochs: no epoch before min_iter is chosen or counts stale."""
    scripted_held_out(monkeypatch, [0.1, 0.5, 0.4, 0.6, 0.6, 0.6])
    chosen: list[int] = []
    search = TorchGRUClassifier._choose_epochs

    def spy(self: TorchGRUClassifier, *args: Any) -> tuple[int, int] | None:
        found = search(self, *args)
        assert found is not None
        chosen.append(found[0])
        return found

    monkeypatch.setattr(TorchGRUClassifier, "_choose_epochs", spy)
    X, y, t = stream(60)
    model(early_stopping=True, max_iter=6, n_iter_no_change=2, min_iter=min_iter).fit(
        X, y, t=t
    )
    assert chosen == [expected]


def test_min_iter_above_max_iter_is_refused() -> None:
    """min_iter may not exceed max_iter."""
    X, y, t = stream(20)
    with pytest.raises(ValueError, match="min_iter"):
        model(max_iter=3, min_iter=4).fit(X, y, t=t)


def test_time_features_widen_the_gru_and_the_head() -> None:
    """Learn: with time features, the GRU and the head read them too."""
    X, y, t = stream(30)
    features = SinusoidalTimeFeatures(n_features=4).fit()
    fitted = model(time_features=features).fit(X, y, t=t)
    assert fitted._network["gru"].input_size == 1 + 4 + 2
    assert fitted._network["head"][0].in_features == 8 + 1 + 4 + 64


@pytest.mark.slow
@settings(max_examples=20, deadline=None)
@given(end=st.integers(min_value=8, max_value=29))
def test_inputs_carry_the_time_features_of_their_steps(end: int) -> None:
    """Learn and predict: each context input and query input carries phi of
    its own step, after the standardized input."""
    X, y, t = stream(40)
    features = SinusoidalTimeFeatures(n_features=4).fit()
    fitted = model(time_features=features).fit(X[:30], y[:30], t=t[:30])
    queries = np.array([[end, end + 3]])
    context, query, _ = fitted._sequences(X, y, t, np.array([end]), queries)
    rows = np.arange(end - 8, end)
    phi = features.transform
    np.testing.assert_allclose(context[0, :, 1:5].numpy(), phi(t[rows]), atol=1e-6)
    np.testing.assert_allclose(query[0, :, 1:5].numpy(), phi(t[queries[0]]), atol=1e-6)
    np.testing.assert_allclose(
        context[0, :, 0].numpy(), fitted._scaled(X[rows])[:, 0], atol=1e-6
    )


def test_time_features_make_the_query_step_count() -> None:
    """Predict: with time features, two queries at one offset but different
    steps can differ, and without them they cannot."""
    X, y, t = stream(30)
    queries = np.linspace(-1, 1, 5)[:, None]
    # Offsets past the horizon share one embedding, so only phi tells 37
    # from 38 apart.
    for features, differ in (
        (SinusoidalTimeFeatures(n_features=4), True),
        (None, False),
    ):
        fitted = model(time_features=features).fit(X, y, t=t)
        odd = fitted.predict_proba(queries, t=np.full(5, 37))
        even = fitted.predict_proba(queries, t=np.full(5, 38))
        assert (not np.allclose(odd, even)) == differ


def test_time_features_fit_to_the_steps_seen() -> None:
    """Learn: features with a window are fit afresh to each fit's steps."""
    X, y, t = stream(40)
    fitted = model(time_features=PolynomialTimeFeatures("monomial", degree=2))
    fitted.fit(X[:20], y[:20], t=t[:20])
    fitted_features: Any = fitted.time_features_
    first = fitted_features.transform(np.array([10.0]))
    fitted.fit(X, y, t=t)
    refitted: Any = fitted.time_features_
    second = refitted.transform(np.array([10.0]))
    assert not np.allclose(first, second)
    assert fitted.time_features is not fitted.time_features_


def test_model_with_time_features_pickles() -> None:
    """The model with time features predicts the same after a pickle."""
    X, y, t = stream(30)
    fitted = model(time_features=SinusoidalTimeFeatures(n_features=4)).fit(X, y, t=t)
    copy = pickle.loads(pickle.dumps(fitted))
    queries = np.linspace(-1, 1, 5)[:, None]
    np.testing.assert_array_equal(
        fitted.predict_proba(queries, t=np.full(5, 31)),
        copy.predict_proba(queries, t=np.full(5, 31)),
    )


def _match_steps(
    rows: np.ndarray, fitted: TorchGRUClassifier, X: np.ndarray, steps: np.ndarray
) -> np.ndarray:
    """The step of each row, whose standardized x and 4 time features it holds.

    The features repeat every 4 steps, and x is continuous, so x and the
    features together name one step.
    """
    features: Any = fitted.time_features_
    expected = np.concatenate(
        [fitted._scaled(X[steps - 1]), features.transform(steps)], axis=1
    )
    found = []
    for row in rows:
        match = np.flatnonzero(np.all(np.abs(expected - row[:5]) < 1e-5, axis=1))
        assert match.size == 1
        found.append(steps[match[0]])
    return np.array(found)


@pytest.mark.slow
def test_online_inputs_carry_the_time_features_of_their_steps() -> None:
    """Online learn: across successive updates, each context input and each
    query input in the head carries phi of its own step, and the queries
    are the buffer's latest samples."""
    X, y, t = stream(40)
    features = SinusoidalTimeFeatures(n_features=4)
    online = model(time_features=features, offset_width=3)
    online.partial_fit(X[:20], y[:20], t=t[:20], classes=[0, 1])
    contexts: list[np.ndarray] = []
    heads: list[np.ndarray] = []

    def keep(store: list[np.ndarray]) -> Any:
        def hook(_module: Any, inputs: tuple[Any, ...], _output: Any) -> None:
            store.append(inputs[0].detach().reshape(-1, inputs[0].shape[-1]).numpy())

        return hook

    online._network["gru"].register_forward_hook(keep(contexts))
    online._network["head"][0].register_forward_hook(keep(heads))
    for end in (24, 28, 32):
        contexts.clear()
        heads.clear()
        # Each update gets a buffer of the latest 16 samples, as
        # evaluate_over_time passes, which overlaps the last.
        buffer = slice(end - 16, end)
        before = online.n_updates_
        online.partial_fit(X[buffer], y[buffer], t=t[buffer])
        assert online.n_updates_ == before + 1
        seen = t[buffer]
        context_steps = _match_steps(np.concatenate(contexts)[:, :5], online, X, seen)
        assert context_steps.max() < end
        query_rows = np.concatenate(heads)[:, 8:13]
        query_steps = _match_steps(query_rows, online, X, seen)
        assert set(query_steps) <= set(seen[-4:])


def test_rollout_drops_the_offset_embedding() -> None:
    """Embed: with rollout, the GRU reads x, one-hot y and the empty flag,
    and the head reads the state and x, with no offset embedding."""
    X, y, t = stream(20)
    fitted = model(rollout=True, max_iter=1).fit(X, y, t=t)
    assert fitted._network["gru"].input_size == 1 + 2 + 1
    assert "offsets" not in fitted._network
    assert fitted._network["head"][0].in_features == 8 + 1


def test_rollout_refuses_time_features() -> None:
    """A rollout GRU keeps its clock in its own state, so it takes no time
    features."""
    X, y, t = stream(20)
    features = SinusoidalTimeFeatures(n_features=4)
    with pytest.raises(ValueError, match="rollout"):
        model(rollout=True, time_features=features).fit(X, y, t=t)


def test_rollout_reads_the_state_at_the_query_step() -> None:
    """Recur, roll forward and read out: a query Delta steps on reads the
    state after the context and Delta empty ticks, past the horizon too."""
    X, y, t = stream(30)
    fitted = model(rollout=True, max_iter=1).fit(X, y, t=t)
    offsets = [1, 3, 9]
    proba = fitted.predict_proba(np.zeros((3, 1)), t=30 + np.array(offsets))
    network = fitted._network
    context = np.concatenate(
        [fitted._scaled(X[-8:]), np.eye(2)[y[-8:]], np.zeros((8, 1))], axis=1
    )
    with torch.no_grad():
        _, state = network["gru"](torch.tensor(context[None], dtype=torch.float32))
        empty = torch.zeros(1, 1, 4)
        empty[0, 0, -1] = 1.0
        query = torch.tensor(fitted._scaled(np.zeros((1, 1)))[0], dtype=torch.float32)
        rows = []
        for tick in range(1, max(offsets) + 1):
            out, state = network["gru"](empty, state)
            if tick in offsets:
                rows.append(torch.cat([out[0, 0], query]))
        logits = network["head"](torch.stack(rows))
        expected = torch.softmax(logits.double(), dim=-1).numpy()
    np.testing.assert_allclose(proba, expected, rtol=1e-5, atol=1e-6)


def test_rollout_tells_offsets_apart() -> None:
    """Roll forward: the same input at two offsets can differ, with no time
    features and no offset embedding."""
    X, y, t = stream(30)
    fitted = model(rollout=True, max_iter=1).fit(X, y, t=t)
    proba = fitted.predict_proba(np.zeros((2, 1)), t=[31, 34])
    assert not np.allclose(proba[0], proba[1])


def test_rollout_predicts_from_an_empty_context() -> None:
    """Roll forward: an empty context starts from a zero state at step 0."""
    online = model(rollout=True).partial_fit(
        np.empty((0, 1)), np.empty(0), t=[], classes=[0, 1]
    )
    proba = online.predict_proba(np.ones((2, 1)), t=[1, 4])
    assert proba.shape == (2, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


@pytest.mark.parametrize("mode", ["batch", "online"])
def test_rollout_runs_in_evaluate_over_time(mode: Literal["batch", "online"]) -> None:
    """Perceive: the evaluation loop runs a rollout GRU in either mode."""
    X, y, t = stream(30)
    futures = {
        "X": np.zeros((10, 1)),
        "y": np.zeros(10, dtype=int),
        "t": np.repeat([10, 30], 5) + np.tile(np.arange(1, 6), 2),
        "checkpoint": np.repeat([10, 30], 5),
        "future": np.zeros(10, dtype=int),
    }
    series = evaluate_over_time(
        model(max_iter=1, rollout=True),
        X,
        y,
        t,
        futures,
        UniformWeights(5),
        mode=mode,
        buffer_size=8 + 5 + 4,
    )
    assert [point["t"] for point in series] == [10, 30]
    assert all(0 <= point["prospective_risk"] <= 1 for point in series)


def test_auto_device_prefers_cuda_then_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Device: "auto" takes CUDA, then MPS, then the CPU."""

    def available(cuda: bool, mps: bool) -> str:
        monkeypatch.setattr(_device, "cuda_available", lambda torch: cuda)
        monkeypatch.setattr(_device, "mps_available", lambda torch: mps)
        return model(device="auto")._resolve_device(torch)

    assert available(cuda=True, mps=True) == "cuda"
    assert available(cuda=False, mps=True) == "mps"
    assert available(cuda=False, mps=False) == "cpu"


def test_device_must_be_a_torch_device() -> None:
    """Device: a name torch does not know is refused."""
    X, y, t = stream(20)
    with pytest.raises(ValueError, match="device"):
        model(device="abacus").fit(X, y, t=t)


def test_device_is_set_by_fitting() -> None:
    """Device: device_ exists once the model is set up, and names the CPU."""
    with pytest.raises(AttributeError, match="device_"):
        _ = model().device_
    X, y, t = stream(20)
    assert model().fit(X, y, t=t).device_ == "cpu"


@MPS
@pytest.mark.slow
@pytest.mark.parametrize("rollout", [False, True])
def test_mps_predicts_as_the_cpu_does(rollout: bool) -> None:
    """Device: on MPS, a seed's fit predicts close to its fit on the CPU."""
    X, y, t = stream(20)
    cpu = model(rollout=rollout).fit(X, y, t=t)
    mps = model(rollout=rollout, device="mps").fit(X, y, t=t)
    assert mps.device_ == "mps"
    queries = np.linspace(-1, 1, 5)[:, None]
    np.testing.assert_allclose(
        mps.predict_proba(queries, t=np.full(5, 23)),
        cpu.predict_proba(queries, t=np.full(5, 23)),
        atol=1e-3,
    )

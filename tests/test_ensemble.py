"""Tests for the gradient-boosted trees."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.ensemble import HistGradientBoostingClassifier as Boosted

from prolearn import _tree_flops
from prolearn.ensemble import HistGradientBoostingClassifier


def task(n: int = 120, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A noisy one-feature threshold task."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 1))
    y = (X[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(np.int64)
    return X, y


def held_out_risk(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    steps: np.ndarray,
    validation_loss: str = "zero_one_loss",
) -> list[float]:
    """Each stage's mean over steps of the step's mean validation loss."""
    _, position = np.unique(steps, return_inverse=True)
    known = np.isin(y, model.classes_)
    column = np.minimum(np.searchsorted(model.classes_, y), model.classes_.size - 1)
    risks = []
    for proba in model.staged_predict_proba(X):
        if validation_loss == "zero_one_loss":
            loss = (model.classes_[proba.argmax(axis=1)] != y).astype(np.float64)
        else:
            p = np.where(known, proba[np.arange(y.size), column], 0.0)
            loss = -np.log(np.clip(p, 1e-15, 1))
        risks.append(
            float((np.bincount(position, loss) / np.bincount(position)).mean())
        )
    return risks


def test_fit_with_no_samples() -> None:
    """With no samples, the model predicts each class equally."""
    model = HistGradientBoostingClassifier().fit(
        np.empty((0, 1)), np.empty(0, dtype=int), classes=[0, 1]
    )
    np.testing.assert_allclose(model.predict_proba(np.ones((3, 1))), 0.5)
    np.testing.assert_array_equal(model.predict(np.ones((3, 1))), [0, 0, 0])
    assert (model.n_iter_, model.n_updates_, model.flops_) == (0, 0, 0.0)


def test_fit_on_one_class_keeps_every_class() -> None:
    """One label seen, two known: the unseen class gets probability 0."""
    model = HistGradientBoostingClassifier().fit(np.ones((1, 1)), [1], classes=[0, 1])
    np.testing.assert_array_equal(model.classes_, [0, 1])
    np.testing.assert_allclose(model.predict_proba(np.ones((2, 1))), [[0, 1], [0, 1]])


def test_matches_scikit_learn_without_early_stopping() -> None:
    """Without early stopping, the trees are scikit-learn's."""
    X, y = task()
    phi = np.sin(np.arange(y.size))[:, None]
    ours = HistGradientBoostingClassifier(max_iter=20).fit(X, y, phi=phi)
    theirs = Boosted(max_iter=20, early_stopping=False).fit(np.hstack([X, phi]), y)
    np.testing.assert_allclose(
        ours.predict_proba(X, phi=phi), theirs.predict_proba(np.hstack([X, phi]))
    )
    assert ours.n_iter_ == ours.n_updates_ == 20


@settings(deadline=None, max_examples=15)
@given(n_steps=st.integers(2, 60), per_step=st.integers(1, 3))
def test_hold_out_takes_the_latest_whole_steps(n_steps: int, per_step: int) -> None:
    """The latest ceil(0.2 t) steps are held out, with all their samples."""
    X, y = task(n_steps * per_step)
    steps = np.repeat(np.arange(1, n_steps + 1), per_step)
    model = HistGradientBoostingClassifier(max_iter=5, early_stopping=True)
    model.fit(X, y, steps=steps, classes=[0, 1])
    r = -(-n_steps // 5)
    train = steps <= n_steps - r
    search = Boosted(max_iter=5, early_stopping=False).fit(X[train], y[train])
    risks = held_out_risk(search, X[~train], y[~train], steps[~train])
    assert model.n_iter_ == int(np.argmin(risks)) + 1


def test_refit_boosts_the_chosen_iterations_on_every_sample() -> None:
    """The refit is a new fit of the chosen number of trees on all samples."""
    X, y = task(200, seed=3)
    model = HistGradientBoostingClassifier(max_iter=50, early_stopping=True).fit(X, y)
    again = Boosted(max_iter=model.n_iter_, early_stopping=False).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X), again.predict_proba(X))
    assert model.n_updates_ == 50 + model.n_iter_


def test_ties_go_to_the_fewest_iterations() -> None:
    """Below 40 samples every tree is a leaf, so every stage ties after one."""
    X, y = task(30)
    model = HistGradientBoostingClassifier(early_stopping=True).fit(X, y)
    # Each iteration moves the leaf value, so the losses still differ; the
    # chosen count is the first least one.
    search = Boosted(early_stopping=False).fit(X[:24], y[:24])
    risks = held_out_risk(search, X[24:], y[24:], np.arange(24, 30))
    assert model.n_iter_ == int(np.argmin(risks)) + 1
    assert model.n_iter_ == min(i + 1 for i, v in enumerate(risks) if v == min(risks))


@pytest.mark.parametrize("rule", ["prospective", "classical"])
def test_one_step_boosts_every_iteration_on_all_samples(rule: str) -> None:
    """With nothing left to train on, the fit boosts max_iter trees."""
    model = HistGradientBoostingClassifier(max_iter=7, early_stopping=rule)
    model.fit(np.ones((3, 1)), [0, 1, 1], steps=[1, 1, 1])
    assert model.n_iter_ == model.n_updates_ == 7


def test_held_out_label_unseen_in_training() -> None:
    """batch.choose_iterations: the earliest least 0-1 loss, with an unseen label.

    A held-out label the search never saw is wrong at every iteration. On
    this fixture the least 0-1 loss falls at iteration 3 and the least log
    loss at iteration 8, so scoring the log loss instead fails.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier as Theirs

    X, y = task(60, seed=3)
    search = Theirs(max_iter=8, early_stopping=False).fit(X[:40], y[:40])
    held_X, held_steps = X[40:], np.arange(20)
    held_y = y[40:].copy()
    held_y[::3] = 2  # a label the search never saw
    chosen = HistGradientBoostingClassifier._choose_iterations(
        search, held_X, held_y, held_steps, validation_loss="zero_one_loss"
    )
    risks = [
        float(np.mean(search.classes_[proba.argmax(axis=1)] != held_y))
        for proba in search.staged_predict_proba(held_X)
    ]
    assert chosen == int(np.argmin(risks)) + 1 == 3


def test_log_validation_loss_with_an_unseen_label() -> None:
    """batch.choose_iterations: under log_loss, the earliest least log loss.

    A held-out label the search never saw has probability 0, clipped at
    1e-15 as scikit-learn's log_loss clips. The fixture is the one above, so
    the choice differs from the 0-1 loss's.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier as Theirs

    X, y = task(60, seed=3)
    search = Theirs(max_iter=8, early_stopping=False).fit(X[:40], y[:40])
    held_X, held_steps = X[40:], np.arange(20)
    held_y = y[40:].copy()
    held_y[::3] = 2
    chosen = HistGradientBoostingClassifier._choose_iterations(
        search, held_X, held_y, held_steps, validation_loss="log_loss"
    )
    risks = held_out_risk(search, held_X, held_y, held_steps, "log_loss")
    assert chosen == int(np.argmin(risks)) + 1 == 8


@pytest.mark.parametrize("validation_loss", ["zero_one_loss", "log_loss"])
def test_fit_scores_its_validation_loss(validation_loss: str) -> None:
    """batch.choose_iterations: fit passes validation_loss to the search."""
    X, y = task(200, seed=4)
    model = HistGradientBoostingClassifier(
        max_iter=50, early_stopping=True, validation_loss=validation_loss
    )
    kept: list[Any] = []
    original = model._choose_iterations

    def spy(*args: Any, **kwargs: Any) -> int:
        kept.append(kwargs)
        return original(*args, **kwargs)

    model._choose_iterations = spy  # type: ignore[method-assign]
    model.fit(X, y)
    assert [k["validation_loss"] for k in kept] == [validation_loss]


def test_pickles_without_the_pending_count() -> None:
    """A pickle holds the model and its count, not the call's inputs."""
    X, y = task()
    model = HistGradientBoostingClassifier(max_iter=5).fit(X, y)
    model.predict(np.ones((10_000, 1)))
    count = model.flops_
    copy = pickle.loads(pickle.dumps(model))
    assert copy.flops_ == count
    np.testing.assert_array_equal(copy.predict(X), model.predict(X))
    assert len(pickle.dumps(model)) < 10_000 * 8


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"flops": "most"}, "flops"),
        ({"early_stopping": True, "validation_fraction": 1.0}, "validation_fraction"),
        ({"early_stopping": "latest"}, "early_stopping"),
        ({"early_stopping": True, "validation_loss": "accuracy"}, "validation_loss"),
        ({"early_stopping": True, "n_iter_no_change": 0}, "n_iter_no_change"),
        ({"early_stopping": True, "n_iter_no_change": True}, "n_iter_no_change"),
    ],
)
def test_invalid_arguments(kwargs: dict[str, Any], match: str) -> None:
    """Unknown FLOP modes and held-out shares outside (0, 1) are refused."""
    X, y = task()
    with pytest.raises(ValueError, match=match):
        HistGradientBoostingClassifier(**kwargs).fit(X, y)


@pytest.mark.parametrize(
    ("fit_kwargs", "match"),
    [
        ({"steps": [2, 1]}, "decrease"),
        ({"steps": [1]}, "one step per row"),
        ({"phi": np.ones((1, 1))}, "one row per row"),
        ({"classes": [0]}, "not in classes"),
    ],
)
def test_invalid_samples(fit_kwargs: dict[str, Any], match: str) -> None:
    """Mismatched steps, time features or classes are refused."""
    with pytest.raises(ValueError, match=match):
        HistGradientBoostingClassifier().fit(np.ones((2, 1)), [0, 1], **fit_kwargs)


def test_predict_before_fit() -> None:
    """Predicting before any fit is refused."""
    with pytest.raises(RuntimeError, match="fit"):
        HistGradientBoostingClassifier().predict(np.ones((1, 1)))


def slow_path_flops(model: Any, X: np.ndarray) -> int:
    """Walk one sample at a time, two FLOPs per internal node passed."""
    total = 0
    for iteration in model._predictors:
        for tree in iteration:
            nodes = tree.nodes
            for row in X:
                v = 0
                while not nodes["is_leaf"][v]:
                    total += 2
                    feature = nodes["feature_idx"][v]
                    left = row[feature] <= nodes["num_threshold"][v]
                    v = nodes["left"][v] if left else nodes["right"][v]
    return total


def test_private_trees_have_the_fields_counted() -> None:
    """The FLOP counts read these private fields, so a change must fail here."""
    X, y = task()
    model: Any = Boosted(max_iter=3, early_stopping=False).fit(X, y)
    fields = {"count", "depth", "is_leaf", "left", "right"}
    fields |= {"feature_idx", "num_threshold"}
    assert fields <= set(model._predictors[0][0].nodes.dtype.names)
    assert len(model._bin_mapper.n_bins_non_missing_) == X.shape[1]


@settings(deadline=None, max_examples=10)
@given(seed=st.integers(0, 1000), n=st.integers(40, 150))
def test_exact_paths_match_a_slow_walk(seed: int, n: int) -> None:
    """The vectorized walk counts the same comparisons as a sample-by-sample one."""
    X, y = task(n, seed)
    model = Boosted(max_iter=5, early_stopping=False).fit(X, y)
    new = np.random.default_rng(seed).normal(size=(30, 1))
    assert _tree_flops._path_flops(model, new) == slow_path_flops(model, new)


def test_expected_paths_are_exact_on_the_training_samples() -> None:
    """On its own training samples, the expected path length is the exact one."""
    X, y = task(300, seed=5)
    model = Boosted(max_iter=10, early_stopping=False).fit(X, y)
    exact = _tree_flops.predict_flops(model, X, exact=True)
    assert _tree_flops.predict_flops(model, X, exact=False) == pytest.approx(exact)


def test_predict_adds_trees_baseline_and_link() -> None:
    """Below 40 samples the trees are leaves: no paths, only the adds and link."""
    X, y = task(30)
    model = Boosted(max_iter=4, early_stopping=False).fit(X, y)
    assert _tree_flops.predict_flops(model, X[:7], exact=True) == 7 * (4 + 1 + 5)


def test_fit_flops_grow_with_iterations_and_samples() -> None:
    """More trees or more samples cost more to fit."""
    X, y = task(400)
    flops = [
        _tree_flops.fit_flops(Boosted(max_iter=k, early_stopping=False).fit(X, y))
        for k in (1, 5, 20)
    ]
    assert flops[0] < flops[1] < flops[2]
    small = Boosted(max_iter=5, early_stopping=False).fit(X[:100], y[:100])
    assert _tree_flops.fit_flops(small) < flops[1]


@pytest.mark.parametrize("flops", ["approximate", "exact"])
def test_labels_follow_the_switch(flops: Any) -> None:
    """Fitting is estimated; prediction is measured only when walked exactly."""
    X, y = task()
    model = HistGradientBoostingClassifier(max_iter=5, early_stopping=True, flops=flops)
    model.fit(X, y)
    assert model.flops_status_ == "estimated"
    assert model.flops_ > 0
    model.predict(X)
    assert model.flops_status_ == ("measured" if flops == "exact" else "estimated")
    walked = _tree_flops.predict_flops(model._boosted, X, exact=flops == "exact")
    assert model.flops_ == walked


def test_exact_predict_adds_paths_leaf_sums_and_link() -> None:
    """Exact prediction: the walked paths, one add per tree and baseline, the link."""
    X, y = task(200, seed=2)
    model = Boosted(max_iter=6, early_stopping=False).fit(X, y)
    new = np.random.default_rng(9).normal(size=(25, 1))
    expected = slow_path_flops(model, new) + 25 * (6 + 1 + 5)
    assert _tree_flops.predict_flops(model, new, exact=True) == expected


def test_staged_scoring_walks_each_tree_once() -> None:
    """Staged scoring: one prediction's work, a link per later stage, losses per stage.

    ``staged_predict_proba`` adds each tree to a running sum, so no tree is
    walked twice.
    """
    X, y = task(200, seed=4)
    model = Boosted(max_iter=6, early_stopping=False).fit(X, y)
    held = X[:30]
    predicted = _tree_flops.predict_flops(model, held, exact=True)
    expected = predicted + 5 * 5 * 30 + 6 * 5 * 30
    assert _tree_flops.staged_scoring_flops(model, held, exact=True) == expected


def classical_held(n_steps: int, per_step: int, seed: int) -> np.ndarray:
    """The rows the classical rule holds out: those the search does not see."""
    X = np.arange(n_steps * per_step, dtype=float)[:, None]
    y = np.arange(X.shape[0]) % 2
    steps = np.repeat(np.arange(1, n_steps + 1), per_step)
    model = HistGradientBoostingClassifier(
        max_iter=2, early_stopping="classical", random_state=seed
    )
    seen: list[np.ndarray] = []
    original = model._grow

    def spy(features: Any, labels: Any, n_iter: int) -> Any:
        seen.append(features[:, 0].astype(int))
        return original(features, labels, n_iter)

    model._grow = spy  # type: ignore[method-assign]
    model.fit(X, y, steps=steps, classes=[0, 1])
    held = np.ones(X.shape[0], dtype=bool)
    held[seen[0]] = False
    return held


@settings(deadline=None, max_examples=15)
@given(n_steps=st.integers(2, 40), per_step=st.integers(1, 3), seed=st.integers(0, 50))
def test_classical_hold_out_takes_random_whole_steps(
    n_steps: int, per_step: int, seed: int
) -> None:
    """batch.hold_out, classical: ceil(0.2 t) whole steps, drawn by the seed."""
    held = classical_held(n_steps, per_step, seed)
    steps = np.repeat(np.arange(1, n_steps + 1), per_step)
    r = -(-n_steps // 5)
    drawn = np.random.default_rng(seed).choice(
        np.arange(1, n_steps + 1), size=r, replace=False
    )
    np.testing.assert_array_equal(np.unique(steps[held]), np.sort(drawn))
    for step in range(1, n_steps + 1):
        assert held[steps == step].all() or not held[steps == step].any()
    np.testing.assert_array_equal(held, classical_held(n_steps, per_step, seed))


def test_classical_hold_out_is_not_always_the_latest() -> None:
    """batch.hold_out, classical: some seed holds out an earlier step."""
    latest = np.arange(20) >= 16
    assert any(
        not np.array_equal(classical_held(20, 1, seed), latest) for seed in range(10)
    )


def test_keep_best_keeps_the_search_fits_first_trees() -> None:
    """batch.keep_best: the model is the search fit cut to the chosen count."""
    X, y = task(200, seed=4)
    model = HistGradientBoostingClassifier(
        max_iter=50, early_stopping="classical", refit=False, random_state=1
    )
    kept: list[Any] = []
    original = model._choose_iterations

    def spy(
        search: Any, held_X: Any, held_y: Any, held_steps: Any, **kwargs: Any
    ) -> int:
        kept.append((search, held_X, held_y, held_steps))
        return original(search, held_X, held_y, held_steps, **kwargs)

    model._choose_iterations = spy  # type: ignore[method-assign]
    model.fit(X, y)
    ((search, held_X, held_y, held_steps),) = kept
    # batch.choose_iterations: the first count with the least held-out loss.
    risks = held_out_risk(search, held_X, held_y, held_steps)
    assert model.n_iter_ == int(np.argmin(risks)) + 1
    staged = list(search.staged_predict_proba(X))
    np.testing.assert_allclose(model.predict_proba(X), staged[model.n_iter_ - 1])
    assert model.n_updates_ == 50 + model.n_iter_


def test_true_means_prospective() -> None:
    """early_stopping=True fits as "prospective" does."""
    X, y = task(150, seed=5)
    a = HistGradientBoostingClassifier(max_iter=30, early_stopping=True).fit(X, y)
    b = HistGradientBoostingClassifier(max_iter=30, early_stopping="prospective").fit(
        X, y
    )
    assert a.n_iter_ == b.n_iter_
    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X))


@pytest.mark.parametrize("rule", ["prospective", "classical"])
def test_one_label_grows_no_trees(rule: str) -> None:
    """With one label in the kept steps, the model predicts it, growing nothing."""
    model = HistGradientBoostingClassifier(early_stopping=rule, random_state=0)
    model.fit(np.arange(10.0)[:, None], np.ones(10, dtype=int), classes=[0, 1])
    assert model.n_iter_ == 0
    np.testing.assert_allclose(model.predict_proba(np.ones((2, 1))), [[0, 1], [0, 1]])


def test_classical_refit_boosts_the_chosen_iterations_on_every_sample() -> None:
    """batch.refit with refit=True: classical refits its count on all samples."""
    X, y = task(200, seed=4)
    model = HistGradientBoostingClassifier(
        max_iter=50, early_stopping="classical", refit=True, random_state=1
    )
    kept: list[Any] = []
    original = model._choose_iterations

    def spy(
        search: Any, held_X: Any, held_y: Any, held_steps: Any, **kwargs: Any
    ) -> int:
        kept.append((search, held_X, held_y, held_steps))
        return original(search, held_X, held_y, held_steps, **kwargs)

    model._choose_iterations = spy  # type: ignore[method-assign]
    model.fit(X, y)
    ((search, held_X, held_y, held_steps),) = kept
    # batch.hold_out, classical: 40 random steps, not the latest 40.
    assert held_steps.size == 40
    assert not np.array_equal(held_steps, np.arange(160, 200))
    risks = held_out_risk(search, held_X, held_y, held_steps)
    assert model.n_iter_ == int(np.argmin(risks)) + 1
    assert model.n_iter_ < 50
    again = Boosted(max_iter=model.n_iter_, early_stopping=False).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X), again.predict_proba(X))
    assert model.n_updates_ == 50 + model.n_iter_


def test_prospective_keep_keeps_the_search_fits_first_trees() -> None:
    """batch.keep_best with refit=False: prospective keeps the search's trees."""
    X, y = task(200, seed=3)
    model = HistGradientBoostingClassifier(
        max_iter=50, early_stopping="prospective", refit=False
    )
    kept: list[Any] = []
    original = model._choose_iterations

    def spy(
        search: Any, held_X: Any, held_y: Any, held_steps: Any, **kwargs: Any
    ) -> int:
        kept.append((search, held_X, held_y, held_steps))
        return original(search, held_X, held_y, held_steps, **kwargs)

    model._choose_iterations = spy  # type: ignore[method-assign]
    model.fit(X, y)
    ((search, held_X, held_y, held_steps),) = kept
    # batch.hold_out, prospective: the latest 40 steps.
    np.testing.assert_array_equal(held_steps, np.arange(160, 200))
    risks = held_out_risk(search, held_X, held_y, held_steps)
    assert model.n_iter_ == int(np.argmin(risks)) + 1
    assert model.n_iter_ < 50
    staged = list(search.staged_predict_proba(X))
    np.testing.assert_allclose(model.predict_proba(X), staged[model.n_iter_ - 1])
    # The fit without the held-out steps differs from one on every sample.
    full = Boosted(max_iter=model.n_iter_, early_stopping=False).fit(X, y)
    assert not np.allclose(model.predict_proba(X), full.predict_proba(X))
    assert model.n_updates_ == 50 + model.n_iter_


@pytest.mark.parametrize("rule", ["prospective", "classical"])
def test_default_refits_under_each_rule(rule: str) -> None:
    """refit defaults to True: both rules refit, as GridSearchCV(refit=True)."""
    X, y = task(150, seed=8)
    default = HistGradientBoostingClassifier(
        max_iter=30, early_stopping=rule, random_state=3
    ).fit(X, y)
    explicit = HistGradientBoostingClassifier(
        max_iter=30, early_stopping=rule, refit=True, random_state=3
    ).fit(X, y)
    assert default.n_iter_ == explicit.n_iter_
    np.testing.assert_allclose(default.predict_proba(X), explicit.predict_proba(X))


@pytest.mark.parametrize("refit", [None, 1, "yes", np.bool_(True)])
def test_invalid_refit(refit: Any) -> None:
    """refit must be True or False."""
    model = HistGradientBoostingClassifier(early_stopping=True, refit=refit)
    with pytest.raises(ValueError, match="refit"):
        model.fit(*task(50))


class ScriptedSearch:
    """A search fit whose stages get scripted counts of 100 held-out
    samples wrong, all labeled 0, one step each."""

    classes_ = np.array([0, 1])

    def __init__(self, wrong: list[int]) -> None:
        self.wrong = wrong

    def staged_predict_proba(self, X: Any) -> Any:
        """Yield each stage's probabilities: the first ``wrong`` favor 1."""
        for wrong in self.wrong:
            favors_one = np.arange(100) < wrong
            yield np.where(favors_one[:, None], [0.4, 0.6], [0.6, 0.4])


def chosen(wrong: list[int], **kwargs: Any) -> int:
    """The count `_choose_iterations` keeps for scripted held-out 0-1 losses."""
    held_X, held_y = np.zeros((100, 1)), np.zeros(100, np.int64)
    return HistGradientBoostingClassifier._choose_iterations(
        ScriptedSearch(wrong),
        held_X,
        held_y,
        np.arange(100),
        validation_loss="zero_one_loss",
        **kwargs,
    )


@given(
    wrong=st.lists(st.integers(0, 100), min_size=1, max_size=30),
    patience=st.integers(1, 6),
)
@settings(max_examples=60, deadline=None)
def test_patience_keeps_the_best_iteration_before_the_stop(
    wrong: list[int], patience: int
) -> None:
    """Step batch.choose_iterations with patience Q: the search ends at the
    first iteration ending Q in a row that do not beat the best so far by
    tol, and keeps the earliest least loss up to it, as the MLP does."""
    losses = [w / 100 for w in wrong]
    best, stale, stop = np.inf, 0, len(losses)
    for i, loss in enumerate(losses):
        stale = 0 if loss <= best - 1e-4 else stale + 1
        best = min(best, loss)
        if stale >= patience:
            stop = i + 1
            break
    expected = int(np.argmin(losses[:stop])) + 1
    assert chosen(wrong, patience=patience) == expected
    assert chosen(wrong) == int(np.argmin(losses)) + 1


def test_patience_misses_a_later_minimum() -> None:
    """With patience 2, the search stops before a late drop that the full
    search finds."""
    wrong = [50, 40, 45, 42, 10]
    assert chosen(wrong, patience=2) == 2
    assert chosen(wrong) == 5


def test_tol_sets_what_counts_as_an_improvement() -> None:
    """A fall smaller than tol is stale, though it still sets the best."""
    wrong = [50, 49, 48, 47, 46]
    assert chosen(wrong, patience=2, tol=0.015) == 3
    assert chosen(wrong, patience=2, tol=0.0) == 5


def test_fit_passes_its_patience_to_the_search() -> None:
    """``fit`` searches with its own patience and tol, and records them."""
    X, y = task(200, seed=1)
    seen: dict[str, Any] = {}
    original = HistGradientBoostingClassifier._choose_iterations

    def spy(*args: Any, **kwargs: Any) -> int:
        seen.update(kwargs)
        return original(*args, **kwargs)

    model = HistGradientBoostingClassifier(
        early_stopping=True, max_iter=40, n_iter_no_change=7, tol=0.01
    )
    model._choose_iterations = spy  # type: ignore[method-assign]
    model.fit(X, y)
    assert seen == {"validation_loss": "zero_one_loss", "patience": 7, "tol": 0.01}

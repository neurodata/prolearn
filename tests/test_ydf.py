"""Tests for YDF's sparse-oblique boosted trees and their counts."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest

from prolearn import _ydf_trees
from prolearn.baselines import YDFObliqueClassifier

ydf = pytest.importorskip("ydf")


def xor(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Four inputs, labelled by the sign of the first two's product."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)) * [1.0, 5.0, 1.0, 0.1] + [0.0, 3.0, 0.0, 0.0]
    return X, (X[:, 0] * (X[:, 1] - 3) > 0).astype(int)


def model(**kwargs: Any) -> YDFObliqueClassifier:
    """A small model."""
    settings: dict[str, Any] = {
        "max_iter": 8,
        "max_leaf_nodes": 7,
        "n_directions": 20,
        "random_state": 0,
        **kwargs,
    }
    return YDFObliqueClassifier(**settings)


def test_the_walk_reaches_ydfs_leaves() -> None:
    """Each split weighs the raw inputs, so the walk ends where YDF's does."""
    X, y = xor(300)
    fitted = model(validation_fraction=0.0).fit(X, y)
    columns = YDFObliqueClassifier._columns(X, y)
    expected = fitted._model.predict_leaves(columns)
    for k, tree in enumerate(_ydf_trees.trees(fitted._model)):
        leaf_order = np.cumsum(tree.leaf) - 1
        np.testing.assert_array_equal(
            leaf_order[_ydf_trees.leaves(tree, X)], expected[:, k]
        )


def test_the_leaves_sum_to_ydfs_probabilities() -> None:
    """The read trees, summed with the initial prediction, give YDF's."""
    X, y = xor(300)
    fitted = model(validation_fraction=0.0).fit(X, y)
    trees = _ydf_trees.trees(fitted._model)
    score = np.full(X.shape[0], float(fitted._model.initial_predictions()[0]))
    for tree in trees:
        score += tree.value[_ydf_trees.leaves(tree, X)]
    np.testing.assert_allclose(
        fitted.predict_proba(X)[:, 1], 1 / (1 + np.exp(-score)), rtol=1e-5
    )


def test_predict_flops_count_each_path() -> None:
    """Each split on a path costs a multiply and an add per weight."""
    X, y = xor(200)
    fitted = model(validation_fraction=0.0).fit(X, y)
    fitted.predict_proba(X[:30])
    trees = _ydf_trees.trees(fitted._model)
    paths = 0
    for tree in trees:
        for row in X[:30]:
            node = 0
            while not tree.leaf[node]:
                paths += 2 * tree.features[node].size
                high = row[tree.features[node]] @ tree.weights[node]
                node = (
                    tree.positive[node]
                    if high >= tree.threshold[node]
                    else tree.negative[node]
                )
    expected = paths + len(trees) * 30 + _ydf_trees.LINK * 30
    assert fitted.flops_status_ == "measured"
    assert fitted.flops_ == expected


def test_fit_chooses_the_least_held_out_loss() -> None:
    """batch.choose_iterations: the fewest trees with the least loss."""
    X, y = xor(200)
    fitted = model().fit(X, y)
    losses = fitted.validation_losses_
    assert len(losses) == 8
    assert fitted.n_iter_ == int(np.argmin(losses)) + 1
    assert fitted.n_updates_ == 8 + fitted.n_iter_
    assert fitted._model.num_trees() == fitted.n_iter_
    assert fitted.flops_status_ == "estimated"
    assert fitted.flops_ > 0


def test_fit_holds_out_the_latest_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """batch.hold_out: the latest 20% of the steps, whole."""
    X, y = xor(100)
    steps = np.repeat(np.arange(1, 21), 5)
    seen: list[np.ndarray] = []
    original = YDFObliqueClassifier._held_out_losses

    def spy(self: YDFObliqueClassifier, search: Any, *args: Any) -> list[float]:
        seen.append(args[2])
        return original(self, search, *args)

    monkeypatch.setattr(YDFObliqueClassifier, "_held_out_losses", spy)
    model().fit(X, y, steps=steps)
    (held,) = seen
    np.testing.assert_array_equal(np.unique(held), [17, 18, 19, 20])
    assert held.size == 20


def test_removing_trees_matches_a_smaller_fit() -> None:
    """Each count's loss is the loss a fit of that many trees would score."""
    X, y = xor(200)
    fitted = model().fit(X, y)
    held = np.arange(200) >= 160
    for k in (1, 4, 8):
        small = model(max_iter=k, validation_fraction=0.0).fit(X[~held], y[~held])
        wrong = small.predict(X[held]) != y[held]
        assert fitted.validation_losses_[k - 1] == pytest.approx(wrong.mean())


def test_refit_grows_the_chosen_trees_on_every_sample() -> None:
    """batch.refit: the final model is a fresh fit of the chosen count."""
    X, y = xor(200)
    fitted = model().fit(X, y)
    plain = model(max_iter=fitted.n_iter_, validation_fraction=0.0).fit(X, y)
    np.testing.assert_allclose(fitted.predict_proba(X), plain.predict_proba(X))


def test_too_few_steps_grow_every_tree_on_every_sample() -> None:
    """With one step, nothing is held out."""
    X, y = xor(40)
    fitted = model().fit(X, y, steps=np.ones(40, dtype=int))
    assert fitted.validation_losses_ == []
    assert fitted.n_iter_ == fitted.n_updates_ == 8


def test_no_hold_out_grows_every_tree_on_every_sample() -> None:
    """With validation_fraction 0, nothing is held out."""
    X, y = xor(100)
    fitted = model(validation_fraction=0.0).fit(X, y)
    assert fitted.validation_losses_ == []
    assert fitted.n_iter_ == fitted.n_updates_ == 8


def test_no_samples_and_one_label() -> None:
    """With no samples it predicts evenly, and with one label, that label."""
    X, y = xor(10)
    empty = model().fit(X[:0], y[:0], classes=[0, 1])
    np.testing.assert_allclose(empty.predict_proba(X[:2]), 0.5)
    assert empty.flops_ == 0.0
    one = model().fit(X, np.ones(10, dtype=int), classes=[0, 1])
    np.testing.assert_array_equal(one.predict(X[:3]), [1, 1, 1])
    assert one.parameters_ == 0


def test_more_than_two_classes_is_refused() -> None:
    """Only binary labels."""
    X, _ = xor(9)
    with pytest.raises(ValueError, match="two classes"):
        model().fit(X, np.arange(9) % 3)


def test_pickle_keeps_the_model() -> None:
    """The model pickles as YDF serializes it, and predicts the same after."""
    X, y = xor(100)
    fitted = model().fit(X, y)
    copy = pickle.loads(pickle.dumps(fitted))
    np.testing.assert_allclose(copy.predict_proba(X), fitted.predict_proba(X))


def test_time_features_are_more_inputs() -> None:
    """phi joins X as more columns."""
    X, y = xor(100)
    a = model().fit(X[:, :2], y, phi=X[:, 2:])
    b = model().fit(X, y)
    np.testing.assert_allclose(
        a.predict_proba(X[:, :2], phi=X[:, 2:]), b.predict_proba(X)
    )


def test_size_counts_splits_and_leaves() -> None:
    """Per split its indices, weights and threshold, per leaf its value."""
    X, y = xor(200)
    fitted = model(validation_fraction=0.0).fit(X, y)
    trees = _ydf_trees.trees(fitted._model)
    reads = sum(int(t.features[i].size) for t in trees for i in np.flatnonzero(~t.leaf))
    splits = sum(int((~t.leaf).sum()) for t in trees)
    leaves = sum(int(t.leaf.sum()) for t in trees)
    assert fitted.parameters_ == 1 + 2 * reads + splits + leaves


@pytest.mark.parametrize(("n_features", "density"), [(4, 2.0), (51, 2.0), (3, 5.0)])
def test_expected_reads(n_features: int, density: float) -> None:
    """A direction reads Binomial(p, density / p) features, or one if none."""
    rng = np.random.default_rng(0)
    p = min(density / n_features, 1.0)
    draws = rng.binomial(n_features, p, size=400_000)
    simulated = np.where(draws == 0, 1, draws).mean()
    expected = _ydf_trees.expected_reads(n_features, density)
    assert expected == pytest.approx(simulated, rel=0.01)


def test_fit_flops_grow_with_the_directions() -> None:
    """More directions per node cost more to fit."""
    X, y = xor(200)
    few = model(n_directions=5, validation_fraction=0.0).fit(X, y).flops_
    many = model(n_directions=50, validation_fraction=0.0).fit(X, y).flops_
    assert many > few > 0

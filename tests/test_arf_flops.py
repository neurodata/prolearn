"""The FLOP count of River's adaptive random forest."""

from __future__ import annotations

import math
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

pytest.importorskip("river")

from prolearn import _arf_flops as af
from prolearn.benchmarks import ARFClassifier


@dataclass
class Native:
    """A stand-in for River's native tree: a node snapshot and a weight."""

    snapshot: list[tuple[Any, ...]]
    weight: float = 0.0

    def nodes(self) -> list[tuple[Any, ...]]:
        """The snapshot, as River's ``nodes``."""
        return self.snapshot

    def total_weight_seen(self) -> float:
        """The weight, as River's ``total_weight_seen``."""
        return self.weight


@dataclass
class Splitter:
    """A stand-in for River's splitter."""

    n_splits: int


@dataclass
class Tree:
    """A stand-in for one of River's trees."""

    _native_model: Native | None
    max_features: int
    grace_period: float
    splitter: Splitter


@dataclass
class Detector:
    """A stand-in for River's ADWIN."""

    width: float
    clock: int = 32
    max_buckets: int = 5
    grace_period: int = 10


@dataclass
class Forest:
    """A stand-in for River's forest."""

    data: list[Tree]
    lambda_value: float
    _background: list[Tree | None] = field(default_factory=list)
    _warning_detectors: list[Detector] = field(default_factory=list)
    _drift_detectors: list[Detector] = field(default_factory=list)
    _drift_tracker: dict[int, int] = field(default_factory=lambda: defaultdict(int))

    def __len__(self) -> int:
        """The number of trees."""
        return len(self.data)


def leaf(counts: list[float], depth: int, active: bool) -> tuple[Any, ...]:
    """One leaf of a node snapshot."""
    return (-1, math.nan, 0, 0, counts, depth, active)


def stump(active_counts: list[float], inactive_counts: list[float]) -> list[Any]:
    """A root split into an active leaf and an inactive one, both at depth 1."""
    total = [a + b for a, b in zip(active_counts, inactive_counts, strict=True)]
    return [
        (0, 0.0, 1, 2, total, 0, False),
        leaf(active_counts, 1, True),
        leaf(inactive_counts, 1, False),
    ]


def stream(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Inputs, and labels by the first input's sign."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    return X, (X[:, 0] > 0).astype(int)


def test_river_is_pinned_native_and_has_what_the_count_reads() -> None:
    """The count follows River 0.27.0's Rust trees and reads its private state."""
    import river

    assert river.__version__ == "0.27.0"
    X, y = stream(200)
    model = ARFClassifier(n_models=3, random_state=0).partial_fit(X, y, classes=[0, 1])
    forest = model._forest
    assert len(forest._background) == len(forest._drift_detectors) == 3
    assert len(forest._warning_detectors) == 3
    assert isinstance(forest._drift_tracker, dict)
    assert [forest._drift_tracker[i] for i in range(3)] == [0, 0, 0]
    for tree in forest.data:
        native = tree._native_model
        assert native is not None  # the tree runs in Rust
        assert isinstance(native.total_weight_seen(), float)
        node = native.nodes()[0]
        assert len(node) == 7
        assert isinstance(node[4], list)
        assert isinstance(node[6], bool)
        assert isinstance(tree.max_features, int)
        assert tree.splitter.n_splits == 10
        assert tree.grace_period == 50
    for detector in forest._drift_detectors + forest._warning_detectors:
        assert type(detector).__name__ == "ADWIN"
        assert detector.clock == 32
        assert detector.max_buckets == 5
        assert detector.grace_period == 10
        assert isinstance(detector.width, float)
    assert forest.lambda_value == 6


def test_tree_shape_weighs_leaves_by_their_counts() -> None:
    """Path length and active share are averages over the leaves' counts."""
    tree = Tree(
        Native(
            [
                (0, 0.0, 1, 2, [4.0, 0.0], 0, False),
                leaf([3.0, 0.0], 1, True),
                (1, 0.0, 3, 4, [1.0, 0.0], 1, False),
                leaf([0.0, 0.0], 2, True),
                leaf([1.0, 0.0], 3, False),
            ]
        ),
        1,
        50,
        Splitter(10),
    )
    shape = af.tree_shape(tree)
    assert shape.path == pytest.approx(1.5)
    assert shape.active == pytest.approx(0.75)
    assert shape.trained
    empty = Tree(None, 1, 50, Splitter(10))
    assert af.tree_shape(empty) == af.TreeShape(0.0, 1.0, trained=False)


def costs(c: int, m: int, b: int) -> dict[str, float]:
    """The page's costs, written out again."""
    c_nb = c * (5 + 15 * m)
    c_thr = 35 * c + 30
    c_feat = 5 * c + 5 + b * c_thr
    return {
        "nb": c_nb,
        "nbp": c * (13 + 15 * m) + 3,
        "leaf": c_nb + 2 * c + 3 + 18 * m,
        "chk": c + 2,
        "split": 5 * c + 13 + m * c_feat + (m + 1) * math.log2(m + 1),
    }


def adwin(width: float) -> float:
    """One ADWIN update, as the page gives it."""
    if width <= 10:
        return 20.0
    j = 5 * math.log2(max(width / 5, 1.0))
    return 20 + (j * 31 + 1) / 32


def tree_learn(path: float, a: float, c: int, m: int, b: int, grace: float) -> Any:
    """One tree's learn terms: per update, and per unit of weight."""
    k = costs(c, m, b)
    per_update = 3 * path + 1 + a * (k["leaf"] + k["chk"]) + (1 - a)
    return per_update, a * k["split"] / grace


@settings(max_examples=60, deadline=None)
@given(
    c=st.integers(2, 5),
    m=st.integers(1, 4),
    b=st.integers(1, 12),
    r=st.integers(1, 40),
    rate=st.floats(0.5, 8.0),
    grace=st.floats(1.0, 100.0),
    w0=st.integers(0, 500),
    dw=st.integers(0, 500),
    active=st.floats(0.0, 10.0),
    inactive=st.floats(0.0, 10.0),
    warn=st.floats(0.0, 5000.0),
    drift=st.floats(0.0, 5000.0),
    bg_share=st.one_of(st.none(), st.floats(0.0, 1.0)),
)
def test_learn_count_follows_the_page(
    c: int,
    m: int,
    b: int,
    r: int,
    rate: float,
    grace: float,
    w0: int,
    dw: int,
    active: float,
    inactive: float,
    warn: float,
    drift: float,
    bg_share: float | None,
) -> None:
    """Step arf_flops.learn: each term of the page, on one known tree, with no
    background tree or one made during the call."""
    counts_a = [active] + [0.0] * (c - 1)
    counts_i = [inactive] + [0.0] * (c - 1)
    tree = Tree(Native(stump(counts_a, counts_i), w0), m, grace, Splitter(b))
    forest = Forest([tree], rate, [None], [Detector(warn)], [Detector(drift)])
    start = af.before(forest)
    tree._native_model.weight = w0 + dw  # type: ignore[union-attr]
    if bg_share is not None:
        bg = Tree(
            Native([leaf([1.0] * c, 0, True)], bg_share * dw), m, grace, Splitter(b)
        )
        forest._background = [bg]
    got = af.learn_flops(forest, start, r, c)

    total = active + inactive
    a = active / total if total > 0 else 0.5
    k = costs(c, m, b)
    updates = (1.0 if dw > 0 else 0.0) if r == 1 else min(r * (1 - math.exp(-rate)), dw)
    want = 0.0
    if r > 1 or w0 > 0:  # one sample reaches an untrained tree first
        want += r * (2 * 1.0 + a * k["nb"] + (1 - a) * c)  # infer the label
    want += 2 * dw + 7 * r  # the metric and the Poisson draws
    per_update, per_weight = tree_learn(1.0, a, c, m, b, grace)
    if dw > 0:
        want += updates * per_update + dw * per_weight
    if bg_share and dw > 0:  # a fresh leaf: no path, active
        per_update, per_weight = tree_learn(0.0, 1.0, c, m, b, grace)
        want += updates * bg_share * per_update + bg_share * dw * per_weight
    want += updates * (adwin(warn) + adwin(drift))
    assert got == pytest.approx(want, rel=1e-9)


def one_leaf(weight: float) -> Tree:
    """A tree of one active leaf that has learned ``weight``."""
    return Tree(Native([leaf([1.0, 1.0], 0, True)], weight), 1, 50, Splitter(10))


def test_the_first_call_reads_each_weight_whole() -> None:
    """Step arf_flops.learn: on the call that builds the forest, a tree that
    drew no weight learns nothing, and others count their own weight."""
    idle, busy = one_leaf(0.0), one_leaf(30.0)
    det = [Detector(0.0), Detector(0.0)]
    forest = Forest([idle, busy], 6.0, [None, None], det, det)
    start = af.before(Forest([], 6.0))
    got = af.learn_flops(forest, start, 10, 2)
    per_update, per_weight = tree_learn(0.0, 1.0, 2, 1, 10, 50)
    want = 10 * 2 * (2 * (5 + 15) + 7) + 2 * 30
    want += min(10 * (1 - math.exp(-6.0)), 30.0) * (per_update + 2 * 20)
    want += 30 * per_weight
    assert got == pytest.approx(want, rel=1e-9)


def test_a_promoted_background_tree_counts_both_trees() -> None:
    """Step arf_flops.learn: when drift promotes the background tree, the old
    tree's learning before the drift counts too, and the slot's weight is the
    background tree's, which learned every sample."""
    old, bg = one_leaf(900.0), one_leaf(100.0)
    det = [Detector(0.0)]
    forest = Forest([old], 6.0, [bg], det, det)
    start = af.before(forest)
    old._native_model.weight = 920.0  # type: ignore[union-attr]
    bg._native_model.weight = 130.0  # type: ignore[union-attr]
    nothing: list[Tree | None] = [None]
    forest.data, forest._background = [bg], nothing
    slot, learners = af._learners(forest, start, 0, 0.0)
    assert slot == 30.0
    assert [(t is bg, w) for t, w in learners] == [(True, 30.0), (False, 20.0)]
    fresh = one_leaf(4.0)
    forest.data = [fresh]
    forest._background = nothing
    start2 = af.Before([old], [910.0], [None], [0.0])
    slot, learners = af._learners(forest, start2, 0, 0.0)
    assert slot == 14.0
    assert [w for _, w in learners] == [4.0, 10.0]


def test_a_new_warning_counts_the_replaced_background_tree() -> None:
    """Step arf_flops.learn, end to end: a background tree replaced by a new
    warning counts its weight in the call, and the new one its own."""
    tree, old_bg, new_bg = one_leaf(50.0), one_leaf(20.0), one_leaf(0.0)
    start = af.Before([tree], [50.0], [old_bg], [20.0])
    tree._native_model.weight = 80.0  # type: ignore[union-attr]
    old_bg._native_model.weight = 35.0  # type: ignore[union-attr]
    new_bg._native_model.weight = 12.0  # type: ignore[union-attr]
    det = [Detector(0.0)]
    forest = Forest([tree], 6.0, [new_bg], det, det)
    slot, learners = af._learners(forest, start, 0, 0.0)
    assert slot == 30.0
    assert [w for _, w in learners] == [30.0, 15.0, 12.0]
    got = af.learn_flops(forest, start, 6, 2)
    updates = min(6 * (1 - math.exp(-6.0)), 30.0)
    per_update, per_weight = tree_learn(0.0, 1.0, 2, 1, 10, 50)
    want = 6 * (label_cost(2, 1) + 7) + 2 * 30 + updates * 2 * 20
    for weight in (30.0, 15.0, 12.0):
        want += updates * weight / 30.0 * per_update + weight * per_weight
    assert got == pytest.approx(want, rel=1e-9)


def label_cost(c: int, m: int) -> float:
    """Step 1.1 at a trained one-leaf tree: naive Bayes, no branches."""
    return c * (5 + 15 * m)


def test_drift_to_a_fresh_tree_counts_the_old_trees_work() -> None:
    """Step arf_flops.learn, end to end: after a drift to an untrained tree,
    the old tree predicted every sample and learned its weight before the
    drift. With one sample, the slot learned once."""
    det = [Detector(0.0)]
    old, fresh = one_leaf(40.0), Tree(None, 1, 50, Splitter(10))
    for r, dw in ((1, 3.0), (10, 25.0)):
        old._native_model.weight = 40.0  # type: ignore[union-attr]
        forest = Forest([old], 6.0, [None], det, det)
        start = af.before(forest)
        old._native_model.weight = 40.0 + dw  # type: ignore[union-attr]
        forest.data = [fresh]
        got = af.learn_flops(forest, start, r, 2)
        updates = 1.0 if r == 1 else min(r * (1 - math.exp(-6.0)), dw)
        per_update, per_weight = tree_learn(0.0, 1.0, 2, 1, 10, 50)
        want = r * (label_cost(2, 1) + 7) + 2 * dw
        want += updates * per_update + dw * per_weight + updates * 2 * 20
        assert got == pytest.approx(want, rel=1e-9)


def test_a_promotion_counts_both_trees_end_to_end() -> None:
    """Step arf_flops.learn, end to end: a promoted background tree learned
    every update, and the old tree its share of them."""
    det = [Detector(0.0)]
    old, bg = one_leaf(900.0), one_leaf(100.0)
    forest = Forest([old], 6.0, [bg], det, det)
    start = af.before(forest)
    old._native_model.weight = 920.0  # type: ignore[union-attr]
    bg._native_model.weight = 130.0  # type: ignore[union-attr]
    nothing: list[Tree | None] = [None]
    forest.data, forest._background = [bg], nothing
    got = af.learn_flops(forest, start, 8, 2)
    updates = min(8 * (1 - math.exp(-6.0)), 30.0)
    per_update, per_weight = tree_learn(0.0, 1.0, 2, 1, 10, 50)
    want = 8 * (label_cost(2, 1) + 7) + 2 * 30
    want += updates * per_update + 30 * per_weight  # the background tree
    want += updates * 20 / 30 * per_update + 20 * per_weight  # the old tree
    want += updates * 2 * 20
    assert got == pytest.approx(want, rel=1e-9)


def test_one_sample_reaches_an_untrained_tree_before_it_learns() -> None:
    """Step arf_flops.learn: on a one-sample call, a tree that had learned
    nothing predicted with no arithmetic, though it is trained after."""
    det = [Detector(0.0)]
    tree = one_leaf(0.0)
    forest = Forest([tree], 6.0, [None], det, det)
    start = af.before(forest)
    tree._native_model.weight = 5.0  # type: ignore[union-attr]
    per_update, per_weight = tree_learn(0.0, 1.0, 2, 1, 10, 50)
    want = 7 + 2 * 5 + per_update + 5 * per_weight + 2 * 20
    assert af.learn_flops(forest, start, 1, 2) == pytest.approx(want, rel=1e-9)


def test_a_drift_in_the_first_call_keeps_the_expected_weight() -> None:
    """Step arf_flops.learn, end to end: a drift on the call that builds the
    forest leaves no old tree, so the slot takes at least the expected weight,
    and the drifted tree's labels count as one active leaf's."""
    det = [Detector(0.0)]
    for tree in (one_leaf(4.0), Tree(None, 1, 50, Splitter(10))):
        forest = Forest([tree], 6.0, [None], det, det)
        forest._drift_tracker[0] = 1
        start = af.before(Forest([], 6.0))
        assert af._learners(forest, start, 0, 60.0) == (60.0, [(tree, 60.0)])
        got = af.learn_flops(forest, start, 10, 2)
        updates = min(10 * (1 - math.exp(-6.0)), 60.0)
        per_update, per_weight = tree_learn(0.0, 1.0, 2, 1, 10, 50)
        want = 10 * (label_cost(2, 1) + 7) + 2 * 60
        want += updates * per_update + 60 * per_weight + updates * 2 * 20
        assert got == pytest.approx(want, rel=1e-9)


@settings(max_examples=50, deadline=None)
@given(
    c=st.integers(2, 5),
    m=st.integers(1, 4),
    n=st.integers(0, 30),
    n_trees=st.integers(0, 4),
    untrained=st.integers(0, 2),
    active=st.floats(0.0, 10.0),
    inactive=st.floats(0.0, 10.0),
    built=st.booleans(),
)
def test_predict_count_follows_the_page(
    c: int,
    m: int,
    n: int,
    n_trees: int,
    untrained: int,
    active: float,
    inactive: float,
    built: bool,
) -> None:
    """Step arf_flops.predict: each tree's path, leaf and vote, and two
    normalizations, per sample. An untrained tree adds its weight only, and a
    forest built by the call gives its first sample no vote."""
    counts_a = [active] + [0.0] * (c - 1)
    counts_i = [inactive] + [0.0] * (c - 1)
    trees = [
        Tree(Native(stump(counts_a, counts_i)), m, 50, Splitter(10))
        for _ in range(n_trees)
    ] + [Tree(None, m, 50, Splitter(10)) for _ in range(untrained)]
    forest = Forest(trees, 6.0)
    total = active + inactive
    a = active / total if total > 0 else 0.5
    k = costs(c, m, 10)
    per_tree = 2 * 1.0 + a * k["nbp"] + (1 - a) * 2 * c + 2 * c + 2
    voted = n if built else max(n - 1, 0)
    want = n * 2 * c + voted * (n_trees * per_tree + untrained * 2)
    if n_trees:
        want += voted * 2 * c  # River normalizes only a vote with probabilities
    got = af.predict_flops(forest, n, c, built=built)
    assert got == pytest.approx(want, rel=1e-9)


@settings(max_examples=10, deadline=None)
@given(n=st.integers(1, 60), seed=st.integers(0, 50))
def test_the_wrapper_sets_estimated_flops_after_each_call(n: int, seed: int) -> None:
    """Steps arf_flops.learn and arf_flops.predict on a real forest: labeled
    estimated, between the per-sample Python work and a bound with every leaf
    active at the deepest path."""
    X, y = stream(n, seed)
    model = ARFClassifier(n_models=4, random_state=seed)
    model.partial_fit(X[:0], y[:0], classes=[0, 1])
    assert model.flops_ == 0.0
    assert model.flops_status_ == "estimated"
    model.predict_proba(stream(3, seed)[0])
    # River builds the trees on the first sample and gives it no vote. Then
    # four untrained trees add their accuracy weights only.
    assert model.flops_ == 3 * 2 * 2 + 2 * 4 * 2
    model.partial_fit(X, y)
    trees = model._forest.data
    weight = sum(af.weight_seen(tree) for tree in trees)
    floor = 4 * n * (af.METRIC + af.POISSON_BASE) + af.POISSON_PER_DRAW * weight
    k = costs(2, trees[0].max_features, 10)
    natives = [t._native_model for t in trees if t._native_model is not None]
    depth = max((node[5] for t in natives for node in t.nodes()), default=0)
    per_update = 3 * depth + 1 + k["leaf"] + k["chk"] + 2 * (20 + 31 * 50)
    ceiling = floor + 4 * n * (2 * depth + k["nb"])
    ceiling += 2 * (4 * n * per_update + weight * k["split"] / 50)
    assert floor <= model.flops_ <= ceiling
    model.predict_proba(X)
    per_tree = 2 * depth + k["nbp"] + 2 * 2 + 2
    assert n * 4 * (2 * 2 + 2) <= model.flops_ <= n * (4 * per_tree + 8)
    assert model.flops_status_ == "estimated"


def test_flops_are_unset_before_a_call_and_kept_in_a_pickle() -> None:
    """A pickle counts the pending FLOPs first, so the copy keeps them and not
    the trees from before the call."""
    model = ARFClassifier(n_models=2, random_state=0)
    with pytest.raises(AttributeError, match="first call"):
        _ = model.flops_
    X, y = stream(30)
    model.partial_fit(X, y, classes=[0, 1])
    copy = pickle.loads(pickle.dumps(model))
    assert not hasattr(copy, "_count")
    assert not hasattr(model, "_count")
    assert copy.flops_ == model.flops_ > 0
    assert copy.flops_status_ == "estimated"

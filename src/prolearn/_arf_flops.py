"""FLOP counts for River's adaptive random forest classifier.

The counts follow River 0.27.0's ``forest.ARFClassifier`` at its default
Hoeffding trees: the Gaussian splitter, adaptive naive Bayes leaves, no
nominal features, and ADWIN for warnings and drifts. River runs each tree
and each ADWIN in Rust, so the per-operation costs below are read from the
Rust source in River's sdist, ``rust_src/hoeffding_tree.rs``,
``gaussian.rs``, ``mean.rs``, ``variance.rs`` and ``adwin.rs``. The ensemble
loop, the Poisson draws, the accuracy metric and the vote run in Python, in
``river/forest/adaptive_random_forest.py``.

One FLOP is one floating-point add, subtract, multiply, divide, comparison,
``exp``, ``ln``, ``log2``, ``sqrt``, ``erf``, ``isnan`` or ``isfinite``.
Integer work, indexing and Python's dict handling are not counted.

The count is estimated. Each tree's Poisson weight, its background tree and
each ADWIN's width are read exactly from the forest. Each tree's path length
and the share of its samples at active leaves come from a node snapshot,
weighted by the leaves' counts. Every active leaf is counted as predicting
by naive Bayes, an upper bound. Split checks are estimated from the weight a
tree took and its grace period, each at the cost of a full search. ADWIN's
scans visit an estimated ``K log2(W / K)`` bucket entries.

The count reads River's private ``_native_model``, ``_background``,
``_drift_detectors``, ``_warning_detectors`` and ``_drift_tracker``, which a
test pins.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

# Per-operation costs, read from River 0.27.0's Rust source.
NODE_PREDICT = 2  # leaf_index: an isnan test and the threshold comparison
NODE_LEARN = 3  # learning_leaf_index: the same, and the branch's weight sum
TOTAL_WEIGHT = 1  # HoeffdingTreeClassifier::learn: total_weight_seen += weight
# Leaf::learn's isnan, then GaussianObserver::update: its weight test, min and
# max, Mean::update_weighted at 7 and Variance::update_weighted at 7.
OBSERVER = 18
INACTIVE_LEAF = 1  # Leaf::learn at an inactive leaf: the count's add
ADWIN_INSERT = 20  # insert_element, with compress_buckets amortized
ADWIN_CUT = 31  # detect_change: one bucket entry and evaluate_cut
METRIC = 3  # Accuracy.update in ARFClassifier.learn_one
# utils.random.poisson draws k with k + 1 loop bodies of a multiply and a
# compare, the loop's last compare and the exp: 2 k + 4.
POISSON_BASE = 4
POISSON_PER_DRAW = 2


def naive_bayes_label(c: int, m: int) -> float:
    """``naive_bayes_prediction``: per class a divide and ``ln``, then 15 per
    feature for ``isnan``, the Gaussian log density and its sum."""
    return c * (5 + 15 * m)


def naive_bayes_proba(c: int, m: int) -> float:
    """``naive_bayes_proba``: the total, per class the prior and the same sums,
    the maximum, two passes of ``exp`` and the normalizer, and
    ``Leaf::predict_proba``'s test of the adaptive tallies."""
    return c * (13 + 15 * m) + 3


def majority_proba(c: int) -> float:
    """``majority_proba``: the total and a divide per class."""
    return 2 * c


def leaf_update(c: int, m: int) -> float:
    """``Leaf::learn`` at an active leaf: the naive Bayes and majority tallies,
    the count's add, and each read feature's observer."""
    return naive_bayes_label(c, m) + 2 * c + 3 + OBSERVER * m


def grace_test(c: int) -> float:
    """``HoeffdingTreeClassifier::learn``: the leaf's total and the grace test."""
    return c + 2


def threshold(c: int) -> float:
    """``best_split_candidate`` and ``split_merit`` at one candidate: the
    Gaussian CDF per class, the branch fractions, three entropies, the merit."""
    return 35 * c + 30


def split_check(c: int, m: int, b: int) -> float:
    """``attempt_split``: the leaf's total, majority and dominance tests at
    ``3 c + 2``, each read feature's weight test, range and ``b`` thresholds in
    ``best_split_candidate``, sorting the ``m + 1`` merits, and the Hoeffding
    bound with its second total at ``c + 11``. A failed check, the usual
    case, adds ``learn``'s third total, ``c``, to reset the grace count."""
    feature = 5 * c + 5 + b * threshold(c)
    return 5 * c + 13 + m * feature + (m + 1) * math.log2(m + 1)


def vote(c: int) -> float:
    """``ARFClassifier.predict_proba_one``: the accuracy's divide, its test, the
    product per class and the sum per class."""
    return 2 * c + 2


@dataclass(frozen=True)
class TreeShape:
    """What a tree's node snapshot gives the count.

    Attributes
    ----------
    path : float
        Branches on the path to a leaf, averaged over the leaves' counts.
    active : float
        The share of the leaves' counts at active leaves.
    trained : bool
        Whether the tree has learned a sample. An untrained tree has no
        native model, and River returns its prediction with no arithmetic.
    """

    path: float
    active: float
    trained: bool = True


def tree_shape(tree: Any) -> TreeShape:
    """Expected path length and active share of one River tree.

    A tree that has learned nothing has no native model yet. When it learns,
    it starts as one active leaf at depth 0.
    """
    native = tree._native_model
    if native is None:
        return TreeShape(path=0.0, active=1.0, trained=False)
    leaves = [node for node in native.nodes() if node[0] < 0]
    weights = [sum(node[4]) for node in leaves]
    total = sum(weights)
    if total <= 0:
        weights = [1.0] * len(leaves)
        total = float(len(leaves))
    path = sum(w * node[5] for w, node in zip(weights, leaves, strict=True)) / total
    active = sum(w for w, node in zip(weights, leaves, strict=True) if node[6]) / total
    return TreeShape(path=float(path), active=float(active))


def weight_seen(tree: Any) -> float:
    """The weight a River tree has learned, 0 before its first sample."""
    native = tree._native_model
    return 0.0 if native is None else float(native.total_weight_seen())


@dataclass(frozen=True)
class Before:
    """The forest's trees and their weights before a call.

    The objects are kept, not their ids, so a tree replaced during the call
    is told apart from the one before it.
    """

    trees: list[Any]
    weights: list[float]
    backgrounds: list[Any]
    background_weights: list[float]


def before(forest: Any) -> Before:
    """Read each tree's and background tree's weight before a call."""
    trees = list(forest.data) if len(forest) else []
    backgrounds = list(forest._background) if trees else []
    return Before(
        trees=trees,
        weights=[weight_seen(tree) for tree in trees],
        backgrounds=backgrounds,
        background_weights=[
            0.0 if tree is None else weight_seen(tree) for tree in backgrounds
        ],
    )


def _delta(tree: Any, trees: list[Any], weights: list[float], i: int) -> float:
    """The weight ``tree`` took in the call: all of it if it was not at slot
    ``i`` of ``trees`` before the call."""
    if i < len(trees) and tree is trees[i]:
        return weight_seen(tree) - weights[i]
    return weight_seen(tree)


def _learners(
    forest: Any, start: Before, i: int, drawn: float
) -> tuple[float, list[Any]]:
    """The weight slot ``i`` drew in the call, and each tree that learned.

    Returns the slot's Poisson weight and a list of ``(tree, weight)``. A
    tree replaced in the call, by drift or by a new warning, is still held
    by ``start``, so its weight before the replacement is read exactly.

    The slot's weight is the main tree's. When the main tree was replaced,
    it is the old tree's weight plus the new one's, unless the new one is
    the background tree from before the call, which learned every sample.
    On the call that builds the forest, a drift leaves no old tree to read,
    so the slot takes at least ``drawn``, the call's expected weight, and the
    tree the rest.
    """
    tree = forest.data[i]
    background = forest._background[i]
    old = start.trees[i] if i < len(start.trees) else None
    old_bg = start.backgrounds[i] if i < len(start.backgrounds) else None
    learners = [(tree, _delta(tree, start.backgrounds, start.background_weights, i))]
    if tree is old or old is None:
        slot = _delta(tree, start.trees, start.weights, i)
        if old is None and forest._drift_tracker[i] > 0:
            slot = max(slot, drawn)
        learners = [(tree, slot)]
    else:
        old_weight = weight_seen(old) - start.weights[i]
        learners.append((old, old_weight))
        slot = learners[0][1] if tree is old_bg else learners[0][1] + old_weight
    if old_bg is not None and old_bg is not tree and old_bg is not background:
        learners.append((old_bg, weight_seen(old_bg) - start.background_weights[i]))
    if background is not None:
        learners.append(
            (
                background,
                _delta(background, start.backgrounds, start.background_weights, i),
            )
        )
    return slot, learners


def _tree_learn(
    shape: TreeShape, updates: float, weight: float, c: int, m: int, check: float
) -> float:
    """Learning one tree: its paths, leaf updates and grace tests, and its
    split checks, one per grace period of active weight."""
    per_update = NODE_LEARN * shape.path + TOTAL_WEIGHT
    per_update += shape.active * (leaf_update(c, m) + grace_test(c))
    per_update += (1.0 - shape.active) * INACTIVE_LEAF
    return updates * per_update + shape.active * weight * check


def _adwin(detector: Any) -> float:
    """One ADWIN update: the insert, and a scan every ``clock`` updates over
    an estimated ``K log2(W / K)`` bucket entries. ``detect_change`` scans
    only once the width passes the detector's grace period."""
    k = int(detector.max_buckets)
    width = float(detector.width)
    scan = 0.0
    if width > detector.grace_period:
        entries = k * math.log2(max(width / k, 1.0))
        scan = (entries * ADWIN_CUT + 1) / int(detector.clock)
    return ADWIN_INSERT + scan


def learn_flops(forest: Any, start: Before, n_samples: int, n_classes: int) -> float:
    """Estimated FLOPs of ``learn_one`` on ``n_samples`` samples.

    Parameters
    ----------
    forest : river.forest.ARFClassifier
        The forest after the call.
    start : Before
        The trees and weights read before the call.
    n_samples : int
        The samples the call learned.
    n_classes : int
        The number of classes.

    Returns
    -------
    float
        For each tree and sample: its label, the metric and the Poisson
        draw. For each tree's updates: learning it and its background tree,
        its split checks, and both ADWINs.

    Notes
    -----
    A tree learns a sample when its Poisson weight is positive. With one
    sample, that is when the slot's weight is. With more, the call's weights
    are known only as a sum, so a slot updates an expected
    ``n_samples (1 - exp(-lambda))`` times, at most its weight. Each tree
    that learned in the slot takes the slot's updates in proportion to its
    own weight. On the call that builds the forest, each tree's weight is
    read whole.
    """
    if n_samples == 0 or len(forest) == 0:
        return 0.0
    c = n_classes
    rate = float(forest.lambda_value)
    expected = n_samples * (1.0 - math.exp(-rate))
    total = 0.0
    for i, tree in enumerate(forest.data):
        # step: arf_flops.learn
        m = int(tree.max_features)
        check = split_check(c, m, int(tree.splitter.n_splits)) / tree.grace_period
        slot, learners = _learners(forest, start, i, rate * n_samples)
        # The tree that predicted is the one from before the call, if any. One
        # sample reaches it before it learns, so it predicts only if trained.
        old = start.trees[i] if i < len(start.trees) else None
        shape = tree_shape(tree if old is None else old)
        trained_before = old is not None and start.weights[i] > 0
        # A drift in the call that built the forest leaves an untrained tree,
        # but the drifted tree predicted, so it counts as one active leaf.
        predicted = shape.trained or (old is None and slot > 0)
        if predicted and (n_samples > 1 or trained_before):
            label = NODE_PREDICT * shape.path + shape.active * naive_bayes_label(c, m)
            total += n_samples * (label + (1.0 - shape.active) * c)
        total += n_samples * (METRIC + POISSON_BASE) + POISSON_PER_DRAW * slot
        # One sample: the tree learned it exactly when its weight is positive.
        updates = float(slot > 0) if n_samples == 1 else min(expected, slot)
        for learner, weight in learners:
            if weight > 0:
                share = updates * min(weight / slot, 1.0) if slot > 0 else 0.0
                total += _tree_learn(tree_shape(learner), share, weight, c, m, check)
        detectors = (forest._warning_detectors[i], forest._drift_detectors[i])
        total += updates * sum(_adwin(detector) for detector in detectors)
    return total


def predict_flops(
    forest: Any, n_samples: int, n_classes: int, *, built: bool = True
) -> float:
    """Estimated FLOPs of ``predict_proba_one`` on ``n_samples`` samples.

    Parameters
    ----------
    forest : river.forest.ARFClassifier
        The forest.
    n_samples : int
        The samples predicted.
    n_classes : int
        The number of classes.
    built : bool, default=True
        Whether the forest had its trees before the call. River builds them
        on the first sample it predicts and returns no vote for that sample.

    Returns
    -------
    float
        Each tree's path, its leaf's probabilities and its accuracy weight,
        River's normalization and the wrapper's, per sample. Background
        trees take no part. An untrained tree returns no probabilities and
        counts only its accuracy weight.
    """
    c = n_classes
    wrapper = n_samples * majority_proba(c)  # the wrapper's normalization
    voted = n_samples if built else max(n_samples - 1, 0)
    if not len(forest) or not voted:
        return wrapper
    per_sample = 0.0
    for tree in forest.data:
        # step: arf_flops.predict
        m = int(tree.max_features)
        shape = tree_shape(tree)
        if not shape.trained:
            per_sample += vote(0)
            continue
        per_sample += NODE_PREDICT * shape.path + vote(c)
        per_sample += shape.active * naive_bayes_proba(c, m)
        per_sample += (1.0 - shape.active) * majority_proba(c)
    if any(tree_shape(tree).trained for tree in forest.data):
        per_sample += majority_proba(c)  # River's normalization of the vote
    return wrapper + voted * per_sample

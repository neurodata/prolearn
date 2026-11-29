"""FLOP counts for scikit-learn's histogram gradient-boosted trees.

The counts follow the code of scikit-learn 1.9's binary log-loss
``HistGradientBoostingClassifier`` on numerical features with no missing
values. One FLOP is one floating-point add, subtract, multiply, divide,
comparison, ``exp`` or ``log``. Integer work, such as histogram count
increments, leaf tests and the partition of samples by bin, is not
counted.

Prediction is counted from each sample's path. The exact count walks each
sample through each tree. The approximate count uses each tree's expected
path length under its training samples.

Fitting is estimated from the fitted trees' node counts. They give the
histogram work exactly. They do not give how many bins each split search
scanned, the comparisons of sorting while binning, or the heap's
comparisons, so those terms are estimates.

The fitted trees are read from scikit-learn's private ``_predictors`` and
``_bin_mapper``, which a test pins.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Per-sample costs, read from scikit-learn 1.9's source.
GRADIENT = 10  # cgrad_hess_half_binomial: 1 compare, 1 exp, 8 arithmetic
LINK = 5  # expit: negate, exp, add, divide; then 1 - p for the other class
NODE = 2  # each internal node on a path: an isnan test and a <= comparison
SCAN = 4  # each scanned bin: two cumulative sums, two right-side subtractions
GAIN = 18  # each valid bin: two Hessian checks, the gain at 16, its comparison
BEST = 16  # each feature with a split: two subtractions and two leaf values
LOG_LOSS = 4  # each held-out sample per stage: two clips, a log and a negation


def _trees(model: Any) -> list[Any]:
    return [tree for iteration in model._predictors for tree in iteration]


def _path_flops(model: Any, X: NDArray[np.float64]) -> float:
    """The exact path comparisons of every sample through every tree."""
    total = 0
    n = X.shape[0]
    rows = np.arange(n)
    for tree in _trees(model):
        nodes = tree.nodes
        index = np.zeros(n, dtype=np.int64)
        live = rows[~nodes["is_leaf"][index].astype(bool)]
        while live.size:
            total += NODE * live.size
            at = index[live]
            left = X[live, nodes["feature_idx"][at]] <= nodes["num_threshold"][at]
            index[live] = np.where(left, nodes["left"][at], nodes["right"][at])
            live = live[~nodes["is_leaf"][index[live]].astype(bool)]
    return float(total)


def _expected_path_flops(model: Any, n: int) -> float:
    """The path comparisons of ``n`` samples at each tree's mean training depth."""
    total = 0.0
    for tree in _trees(model):
        nodes = tree.nodes
        leaf = nodes["is_leaf"].astype(bool)
        count = nodes["count"][leaf].astype(np.float64)
        total += NODE * n * float((count * nodes["depth"][leaf]).sum() / count.sum())
    return total


def predict_flops(model: Any, X: NDArray[np.float64], *, exact: bool) -> float:
    """FLOPs of ``predict_proba`` on ``X``.

    Parameters
    ----------
    model : sklearn.ensemble.HistGradientBoostingClassifier
        A fitted binary model.
    X : ndarray of shape (n_samples, n_features)
        The inputs predicted.
    exact : bool
        Walk each sample's path, or use each tree's expected path length.

    Returns
    -------
    float
        The paths, one add per tree and the baseline's add per sample, and
        the link.
    """
    n = X.shape[0]
    paths = _path_flops(model, X) if exact else _expected_path_flops(model, n)
    return paths + n * (len(_trees(model)) + 1 + LINK)


def staged_scoring_flops(model: Any, X: NDArray[np.float64], *, exact: bool) -> float:
    """FLOPs of scoring held-out samples after every iteration.

    ``staged_predict_proba`` walks each tree once and applies the link at
    every stage. Each stage then takes each sample's log loss, and the means
    within and over steps at one add per sample.
    """
    n = X.shape[0]
    stages = len(_trees(model))
    links = (stages - 1) * LINK * n
    losses = stages * (LOG_LOSS + 1) * n
    return predict_flops(model, X, exact=exact) + links + losses


def fit_flops(model: Any) -> float:
    """Estimated FLOPs of fitting ``model``, from its fitted trees.

    Parameters
    ----------
    model : sklearn.ensemble.HistGradientBoostingClassifier
        A fitted binary model, without early stopping.

    Returns
    -------
    float
        Binning, the baseline, and for each tree the gradients, histograms,
        split searches, shrinkage and raw-prediction update.
    """
    if model is None:
        return 0.0
    trees = _trees(model)
    n = int(trees[0].nodes["count"][0])
    thresholds = np.asarray(model._bin_mapper.n_bins_non_missing_) - 1
    d = thresholds.size
    width = int(model.max_bins) + 1
    m = int(model.min_samples_leaf)
    subsample = min(n, 200_000)
    # Thresholds: a sort of the subsample per feature, and its isnan tests.
    total = d * (2 * subsample * math.log2(max(subsample, 2)) + subsample)
    # Each sample-feature: an isnan test, then a binary search over the bins.
    total += n * d * (1 + math.ceil(math.log2(width)))
    total += 2 * n + 5  # the baseline's mean, clip, logit and broadcast
    for tree in trees:
        total += _tree_fit_flops(tree.nodes, n, d, thresholds, width, m)
    return float(total)


def _tree_fit_flops(
    nodes: Any, n: int, d: int, thresholds: NDArray[Any], width: int, m: int
) -> float:
    leaf = nodes["is_leaf"].astype(bool)
    count = nodes["count"].astype(np.float64)
    total = (GRADIENT + 1) * n + float(leaf.sum())  # gradients, update, shrinkage
    if n >= 2 * m:
        total += 2 * n * d + 2 * (width - 1) + 1  # the root histogram and its sums
    for parent in np.flatnonzero(~leaf):
        sizes = count[[nodes["left"][parent], nodes["right"][parent]]]
        if sizes.max() >= 2 * m:
            total += 2 * sizes.min() * d + 2 * width * d  # built, and subtracted
    for v in np.flatnonzero(count >= 2 * m):
        # A scan reaches every threshold. The valid bins are estimated as the
        # share of the node's samples between the min_samples_leaf limits.
        valid = (count[v] - 2 * m + 1) / count[v]
        total += float((SCAN + GAIN * valid) * thresholds.sum()) + (BEST + 1) * d
    return total

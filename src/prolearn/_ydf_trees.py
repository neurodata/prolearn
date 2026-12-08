"""The trees of YDF's sparse-oblique boosted trees: their size and FLOPs.

The counts follow the source of YDF 0.17 (``yggdrasil_decision_forests``,
``learner/decision_tree/oblique.cc``, ``training.cc``,
``splitter_scanner.h`` and ``splitter_accumulator.h``) for binary
classification by gradient-boosted trees with sparse oblique splits, one
thread and no sample weights. One FLOP is one floating-point add, subtract,
multiply, divide, comparison, ``exp`` or ``log``. Integer work, such as
index bookkeeping and the random draws of each direction, is not counted.

Prediction is counted exactly from each sample's path: at each split it
reads the split's weights, one multiply and one add per weight, and one
comparison. A test pins that the weights apply to the raw inputs, so this
walk reaches the leaves YDF reaches.

Fitting is estimated from the fitted trees and the samples they were fit
on. Routing the samples through each tree gives each node's size exactly.
YDF searches every node that holds at least ``min_examples`` samples, the
leaves best-first growth left unsplit included. At a searched node of
:math:`n` samples, each of its directions projects the samples, sorts the
projections and scans them for the best threshold. The directions' weights
are random, so their count is taken at its expectation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Per-sample costs, read from YDF 0.17's source.
GRADIENT = 7  # binomial gradient and hessian: sigmoid (4), y - p, p * (1 - p)
UPDATE = 2  # each training sample's prediction after a tree: shrink, then add
SCAN = 20  # each sorted projection: 6 sums into the two sides, 1 comparison,
# and the hessian gain at the candidate threshold, 5 per side and 3 more
LINK = 5  # the sigmoid of the summed leaves: negate, exp, add, divide, 1 - p

# Bytes of the fields prediction reads, as YDF's proto stores them: int32
# feature indices, float32 weights, thresholds and leaf values, and a
# split's two children as pointers.
_INDEX = 4
_FLOAT = 4
_CHILD = 8


@dataclass
class Tree:
    """One tree, in preorder, with each split's negative child first."""

    leaf: NDArray[np.bool_]
    features: list[NDArray[np.int64]]
    weights: list[NDArray[np.float64]]
    threshold: NDArray[np.float64]
    negative: NDArray[np.int64]
    positive: NDArray[np.int64]
    value: NDArray[np.float64]


def trees(model: Any) -> list[Tree]:
    """Read a fitted YDF model's trees into arrays.

    Each input column is named ``x0``, ``x1`` and so on, in the order of the
    inputs, as :class:`prolearn.baselines.YDFObliqueClassifier` names them.
    """
    columns = [column.name for column in model.data_spec().columns]
    position = {
        index: int(name[1:])
        for index, name in enumerate(columns)
        if name.startswith("x") and name[1:].isdigit()
    }
    return [_read(tree.root, position) for tree in model.get_all_trees()]


def _read(root: Any, position: dict[int, int]) -> Tree:
    """One YDF tree's nodes, in preorder, as arrays."""
    leaf: list[bool] = []
    features: list[NDArray[np.int64]] = []
    weights: list[NDArray[np.float64]] = []
    threshold: list[float] = []
    negative: list[int] = []
    positive: list[int] = []
    value: list[float] = []

    def visit(node: Any) -> int:
        at = len(leaf)
        leaf.append(bool(node.is_leaf))
        negative.append(-1)
        positive.append(-1)
        if node.is_leaf:
            features.append(np.empty(0, dtype=np.int64))
            weights.append(np.empty(0))
            threshold.append(np.nan)
            value.append(float(node.value.value))
            return at
        condition = node.condition
        if hasattr(condition, "weights"):
            columns_read = condition.attributes
            weight = condition.weights
        else:
            columns_read = [condition.attribute]
            weight = [1.0]
        features.append(np.array([position[c] for c in columns_read]))
        weights.append(np.asarray(weight, dtype=np.float64))
        threshold.append(float(condition.threshold))
        value.append(np.nan)
        negative[at] = visit(node.neg_child)
        positive[at] = visit(node.pos_child)
        return at

    visit(root)
    return Tree(
        np.array(leaf),
        features,
        weights,
        np.array(threshold),
        np.array(negative, dtype=np.int64),
        np.array(positive, dtype=np.int64),
        np.array(value),
    )


def route(tree: Tree, X: NDArray[np.float64]) -> tuple[NDArray[np.int64], float]:
    """Each node's sample count, and the FLOPs of the samples' paths.

    A sample goes to the positive child when its projection is at least the
    split's threshold, as YDF's ``higher_condition`` does.
    """
    sizes = np.zeros(tree.leaf.size, dtype=np.int64)
    flops = 0.0
    stack = [(0, np.arange(X.shape[0]))]
    while stack:
        node, rows = stack.pop()
        sizes[node] = rows.size
        if tree.leaf[node] or rows.size == 0:
            continue
        reads = tree.features[node].size
        flops += (2 * reads) * rows.size
        projection = X[np.ix_(rows, tree.features[node])] @ tree.weights[node]
        high = projection >= tree.threshold[node]
        stack.append((int(tree.positive[node]), rows[high]))
        stack.append((int(tree.negative[node]), rows[~high]))
    return sizes, flops


def leaves(tree: Tree, X: NDArray[np.float64]) -> NDArray[np.int64]:
    """The node index of each sample's leaf."""
    node = np.zeros(X.shape[0], dtype=np.int64)
    live = np.flatnonzero(~tree.leaf[node])
    while live.size:
        for at in np.unique(node[live]):
            rows = live[node[live] == at]
            projection = X[np.ix_(rows, tree.features[at])] @ tree.weights[at]
            high = projection >= tree.threshold[at]
            node[rows] = np.where(high, tree.positive[at], tree.negative[at])
        live = live[~tree.leaf[node[live]]]
    return node


def predict_flops(fitted: list[Tree], X: NDArray[np.float64]) -> float:
    """The exact FLOPs of predicting ``X``: paths, the sum of leaves, the link."""
    n = X.shape[0]
    paths = sum(route(tree, X)[1] for tree in fitted)
    return paths + len(fitted) * n + LINK * n


def expected_reads(n_features: int, density: float) -> float:
    """The expected features of one direction.

    Each feature is read with probability ``density / n_features``, capped
    at 1, and a direction that reads none reads one.
    """
    p = min(density / n_features, 1.0)
    return n_features * p + (1 - p) ** n_features


def fit_flops(
    fitted: list[Tree],
    X: NDArray[np.float64],
    *,
    directions: int,
    density: float,
    min_examples: int,
) -> float:
    """The estimated FLOPs of growing ``fitted`` on ``X``.

    Parameters
    ----------
    fitted : list of Tree
        The trees, in the order they were grown.
    X : ndarray of shape (n_samples, n_features)
        The samples they were grown on.
    directions : int
        The directions each searched node tries.
    density : float
        YDF's projection density factor.
    min_examples : int
        The fewest samples a node needs to be searched.

    Returns
    -------
    float
        The FLOPs: per tree the gradients, each searched node's projections,
        sorts and scans, the partition at each split, and the update of the
        training predictions.
    """
    n = X.shape[0]
    reads = expected_reads(X.shape[1], density)
    total = 0.0
    for tree in fitted:
        sizes, partition = route(tree, X)
        searched = sizes[sizes >= max(min_examples, 2)].astype(np.float64)
        per_direction = (
            2 * reads * searched + searched * np.log2(searched) + SCAN * searched
        )
        total += GRADIENT * n + directions * float(per_direction.sum())
        total += partition + UPDATE * n
    return total


def scoring_flops(fitted: list[Tree], X: NDArray[np.float64], n_classes: int) -> float:
    """The FLOPs of scoring ``X`` after each tree count, 1 to all.

    Each count predicts every sample with its first trees, so tree ``k``'s
    paths are walked once for each count from ``k`` up.
    """
    n = X.shape[0]
    count = len(fitted)
    total = 0.0
    for k, tree in enumerate(fitted, start=1):
        total += (count - k + 1) * route(tree, X)[1]
    per_count = (LINK + (n_classes - 1)) * n
    sums = n * count * (count + 1) / 2
    return total + sums + count * per_count


def size(fitted: list[Tree], n_initial: int) -> tuple[int, int]:
    """The learned numbers prediction reads, and their bytes as stored.

    Each split reads its features' indices, its weights and its threshold,
    and each leaf its value. The model adds its initial prediction.
    """
    parameters = n_initial
    model_bytes = n_initial * _FLOAT
    for tree in fitted:
        for node in range(tree.leaf.size):
            if tree.leaf[node]:
                parameters += 1
                model_bytes += _FLOAT
            else:
                reads = tree.features[node].size
                parameters += 2 * reads + 1
                model_bytes += reads * (_INDEX + _FLOAT) + _FLOAT + 2 * _CHILD
    return parameters, model_bytes

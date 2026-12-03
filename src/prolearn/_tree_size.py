"""The size of the tree learners: the learned numbers prediction reads, and
their bytes as stored.

``parameters`` counts the learned numbers prediction reads. ``model_bytes``
counts the bytes of what prediction reads, as the library stores it,
including the tree structure: child indices, leaf flags, and the ARF leaves'
sampled feature indices.

scikit-learn's histogram gradient-boosted trees are read from the private
``_predictors`` and ``_baseline_prediction``. Each split reads its feature
and threshold, and each leaf its value. Each model adds its baseline, the
training log-odds, one value per tree of an iteration.

River 0.27.0 runs each Hoeffding tree in Rust. Its Python snapshot does not
show which leaves hold Gaussian observers, so each tree's state is decoded
from its pickle, which bincode 1.3 writes from the Rust structs in
``rust_src/hoeffding_tree.rs``: little-endian, fixed-width integers, ``u64``
lengths and ``usize`` values, ``u32`` enum tags and node ids. A branch reads
its feature and threshold. An active leaf reads its class counts, the two
adaptive tallies, and each observer's weight, mean and sum of squares. An
inactive leaf reads only its class counts. Branch weights, observers' min
and max, depths and split attempt times are not read by prediction. A test
pins the layout. The forest's weighted vote reads each tree's accuracy, its
correct weight over its total weight: two numbers per tree, 8 bytes each.
"""

from __future__ import annotations

import struct
from typing import Any

import numpy as np

# scikit-learn stores each node's child indices as uint32 and its leaf flag
# as uint8. River tags each node id, a u32, with its leaf bit.
_NODE_ID = 4
_F64 = 8
_USIZE = 8
_FLAG = 1
_VOTE = 2  # each tree's accuracy: its correct weight and its total weight


def gbt_size(model: Any) -> tuple[int, int]:
    """Count a fitted scikit-learn histogram gradient-boosted model.

    Parameters
    ----------
    model : sklearn.ensemble.HistGradientBoostingClassifier
        The fitted model.

    Returns
    -------
    parameters : int
        Per split its feature and threshold, per leaf its value, and the
        baseline's values.
    model_bytes : int
        The bytes of those fields as stored, with each node's two child
        indices and leaf flag, and the baseline at float64.
    """
    baseline = np.asarray(model._baseline_prediction).size
    parameters = baseline
    model_bytes = baseline * _F64
    for iteration in model._predictors:
        for tree in iteration:
            nodes = tree.nodes
            fields = nodes.dtype.fields
            leaf = nodes["is_leaf"].astype(bool)
            n_leaves = int(leaf.sum())
            n_splits = int(leaf.size - n_leaves)
            split_bytes = (
                fields["feature_idx"][0].itemsize
                + fields["num_threshold"][0].itemsize
                + fields["left"][0].itemsize
                + fields["right"][0].itemsize
            )
            parameters += 2 * n_splits + n_leaves
            model_bytes += n_splits * split_bytes + n_leaves * (
                fields["value"][0].itemsize
            )
            model_bytes += leaf.size * fields["is_leaf"][0].itemsize
    return parameters, model_bytes


class _Reader:
    """Reads bincode 1.3's default encoding, field by field."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.at = 0

    def take(self, fmt: str) -> Any:
        value = struct.unpack_from("<" + fmt, self.data, self.at)
        self.at += struct.calcsize("<" + fmt)
        return value[0] if len(value) == 1 else value

    def length(self) -> int:
        return int(self.take("Q"))

    def skip(self, n: int) -> None:
        self.at += n


# A GaussianObserver: Gaussian { Variance { Mean { mean, Count { n } },
# ddof: u32, state } }, then min and max.
_OBSERVER = "ddIddd"
_BRANCH = "QdIIdd"  # feature, threshold, left, right, left and right weights
# The tree's fields after its leaves: n_features, n_classes, max_features,
# all_features, grace_period, delta, tau, n_splits, max_depth,
# split_criterion, leaf_prediction, nb_threshold, min_branch_fraction,
# max_share_to_split, merit_preprune, total_weight_seen, and the rng's state.
_TAIL = "QQQ?dddQQIIddd?d4Q"


def _leaf(reader: _Reader) -> tuple[int, int, bool]:
    """Read one leaf: the parameters and bytes prediction reads, and whether
    it is active."""
    c = reader.length()
    reader.skip(c * _F64)
    n_observers = reader.length()
    reader.skip(n_observers * struct.calcsize("<" + _OBSERVER))
    k = reader.length()
    reader.skip(k * _USIZE)
    # depth, last_split_attempt_at, majority_correct, naive_bayes_correct
    reader.take("Qddd")
    active = bool(reader.take("?"))
    if not active:
        return c, c * _F64 + _FLAG, False
    parameters = c + 2 + 3 * n_observers
    model_bytes = (c + 2 + 3 * n_observers) * _F64 + k * _USIZE + _FLAG
    return parameters, model_bytes, True


def _reached(state: bytes) -> tuple[int, list[tuple[int, int, bool]]]:
    """Decode a tree's state: the branches reached from the root, and each
    reached leaf's parameters, bytes and whether it is active.

    Raises
    ------
    ValueError
        If the state is not version 1 of River's layout, or its length does
        not match the layout.
    """
    reader = _Reader(state)
    if reader.take("B") != 1:
        raise ValueError("unsupported River tree state version")
    root = int(reader.take("I"))
    branches = [reader.take(_BRANCH) for _ in range(reader.length())]
    leaves = [_leaf(reader) for _ in range(reader.length())]
    reader.take(_TAIL)
    if reader.at != len(state):
        raise ValueError("River tree state does not match the 0.27.0 layout")
    leaf_bit = 1 << 31
    n_branches = 0
    reached: list[tuple[int, int, bool]] = []
    stack = [root]
    while stack:
        node = stack.pop()
        index = node & (leaf_bit - 1)
        if node & leaf_bit:
            reached.append(leaves[index])
            continue
        n_branches += 1
        stack.extend(branches[index][2:4])
    return n_branches, reached


def hoeffding_tree_size(state: bytes) -> tuple[int, int]:
    """Count a River 0.27.0 Hoeffding tree from its pickled Rust state.

    Only the nodes reached from the root are counted.

    Parameters
    ----------
    state : bytes
        The tree's state, as ``__getstate__`` of River's native tree gives it.

    Returns
    -------
    parameters : int
        Per branch its feature and threshold, and per leaf what it reads.
    model_bytes : int
        Those fields' bytes as stored, with the root's and each branch's
        child ids, each leaf's active flag and its sampled feature indices.

    Raises
    ------
    ValueError
        If the state is not version 1 of River's layout, or its length does
        not match the layout.
    """
    n_branches, reached = _reached(state)
    parameters = 2 * n_branches + sum(p for p, _, _ in reached)
    model_bytes = _NODE_ID + n_branches * (_USIZE + _F64 + 2 * _NODE_ID)
    model_bytes += sum(b for _, b, _ in reached)
    return parameters, model_bytes


def arf_size(forest: Any) -> tuple[int, int]:
    """Count River's adaptive random forest over its trees.

    Background trees and drift detectors are left out. An untrained tree has
    no native model, and counts only its accuracy when the vote is weighted.

    Parameters
    ----------
    forest : river.forest.ARFClassifier
        The forest.

    Returns
    -------
    parameters : int
        The trees' parameters, summed, and each tree's accuracy, two numbers,
        when the vote is weighted.
    model_bytes : int
        The trees' bytes, summed, and 8 bytes per accuracy number.
    """
    weighted = 0 if forest.disable_weighted_vote else _VOTE * len(forest.data)
    parameters, model_bytes = weighted, weighted * _F64
    for tree in forest.data:
        native = getattr(tree, "_native_model", None)
        if native is None:
            continue
        p, b = hoeffding_tree_size(native.__getstate__())
        parameters += p
        model_bytes += b
    return parameters, model_bytes

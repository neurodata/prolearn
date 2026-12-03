"""The tree learners report their size: parameters and their bytes."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from prolearn import _tree_size
from prolearn.ensemble import HistGradientBoostingClassifier
from prolearn.resources import ResourceMeter


def data(n: int = 600) -> tuple[np.ndarray, np.ndarray]:
    """Two features, labelled by the sign of their sum."""
    X = np.random.default_rng(0).normal(size=(n, 2))
    return X, (X[:, 0] + X[:, 1] > 0).astype(int)


def test_gbt_counts_splits_leaves_and_baseline() -> None:
    """Each split reads 2 numbers, each leaf 1, and the model its baseline.
    The bytes add the child indices and leaf flags as scikit-learn stores
    them."""
    X, y = data()
    model = HistGradientBoostingClassifier(max_iter=4).fit(X, y)
    assert not hasattr(HistGradientBoostingClassifier(), "parameters_")
    splits = leaves = 0
    for iteration in model._boosted._predictors:
        for tree in iteration:
            leaf = tree.nodes["is_leaf"].astype(bool)
            leaves += int(leaf.sum())
            splits += int((~leaf).sum())
    assert splits > 0
    assert model.parameters_ == 2 * splits + leaves + 1
    # feature_idx int64, threshold float64, left and right uint32; leaf value
    # float64; a uint8 leaf flag on every node; the float64 baseline.
    assert model.model_bytes_ == splits * 24 + leaves * 8 + (splits + leaves) + 8
    record = ResourceMeter().snapshot(model)
    assert record["parameters"] == {"value": model.parameters_, "status": "measured"}


def test_gbt_without_trees_has_size_zero() -> None:
    """One label, or no samples, grows no trees."""
    X, y = data()
    model = HistGradientBoostingClassifier(max_iter=4).fit(X, np.zeros_like(y))
    assert (model.parameters_, model.model_bytes_) == (0, 0)


def tree_state(
    branches: list[tuple[float, ...]], leaves: list[bytes], root: int
) -> bytes:
    """A version 1 River tree state, in bincode 1.3's default encoding."""
    out = struct.pack("<BI", 1, root)
    out += struct.pack("<Q", len(branches))
    for branch in branches:
        out += struct.pack("<QdIIdd", *branch)
    out += struct.pack("<Q", len(leaves)) + b"".join(leaves)
    out += struct.pack(
        "<QQQ?dddQQIIddd?d4Q",
        *([0] * 3 + [False] + [0.0] * 3),
        *([0] * 4),
        *([0.0] * 3),
        False,
        0.0,
        *([0] * 4),
    )
    return out


def leaf(c: int, observers: int, features: int, active: bool) -> bytes:
    """One River leaf's state, with ``c`` classes, ``observers`` Gaussians
    and ``features`` sampled feature indices."""
    out = struct.pack("<Q", c) + struct.pack(f"<{c}d", *range(c))
    out += struct.pack("<Q", observers)
    out += b"".join(struct.pack("<ddIddd", 1, 0, 1, 0, 0, 0) for _ in range(observers))
    out += struct.pack("<Q", features) + struct.pack(f"<{features}Q", *range(features))
    return out + struct.pack("<Qddd?", 1, 0.0, 0.0, 0.0, active)


def test_hoeffding_tree_layout_and_counts() -> None:
    """A root branch over an active leaf with 2 classes and 2 features, and an
    inactive leaf. A third leaf, not reached from the root, is not counted."""
    bit = 1 << 31
    state = tree_state(
        branches=[(1, 0.5, 0 | bit, 1 | bit, 3.0, 4.0)],
        leaves=[leaf(2, 4, 2, True), leaf(2, 0, 0, False), leaf(2, 4, 2, True)],
        root=0,
    )
    parameters, model_bytes = _tree_size.hoeffding_tree_size(state)
    active = 2 + 2 + 3 * 4
    assert parameters == 2 + active + 2
    # root id; branch feature, threshold and two ids; the active leaf's
    # numbers, two feature indices and flag; the inactive leaf's counts, flag.
    assert model_bytes == 4 + (8 + 8 + 8) + (active * 8 + 16 + 1) + (16 + 1)
    with pytest.raises(ValueError, match="layout"):
        _tree_size.hoeffding_tree_size(state + b"\0")
    with pytest.raises(ValueError, match="version"):
        _tree_size.hoeffding_tree_size(b"\2" + state[1:])


def test_arf_decodes_river_trees() -> None:
    """River 0.27.0's pickled trees decode to their last byte, and the count
    grows as the forest learns."""
    river = pytest.importorskip("river")
    assert river.__version__ == "0.27.0"
    from prolearn.benchmarks import ARFClassifier

    model = ARFClassifier(n_models=3, random_state=0)
    assert not hasattr(model, "parameters_")
    X, y = data(2000)
    model.partial_fit(X[:200], y[:200], classes=[0, 1])
    early = model.parameters_
    model.partial_fit(X[200:], y[200:])
    assert model.parameters_ > early > 0
    assert model.model_bytes_ > 8 * model.parameters_ // 2
    forest = model._forest
    trees = sum(
        _tree_size.hoeffding_tree_size(tree._native_model.__getstate__())[0]
        for tree in forest.data
    )
    assert model.parameters_ == trees + 2 * len(forest.data)
    forest.disable_weighted_vote = True
    assert model.parameters_ == trees
    forest.disable_weighted_vote = False
    for tree in forest.data:
        native = tree._native_model
        n_branches, reached = _tree_size._reached(native.__getstate__())
        assert n_branches == native.n_branches()
        assert len(reached) == native.n_leaves()
        assert sum(active for _, _, active in reached) == native.n_active_leaves()
    record = ResourceMeter().snapshot(model)
    assert record["model_bytes"] == {"value": model.model_bytes_, "status": "measured"}

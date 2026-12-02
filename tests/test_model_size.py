"""Each learner reports its model's size: its parameters and their bytes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from prolearn.nn import (
    TorchGRUClassifier,
    TorchMLPClassifier,
    TorchTransformerClassifier,
)
from prolearn.resources import ResourceMeter
from prolearn.weights import UniformWeights

torch = pytest.importorskip("torch")


def stream(n: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One sample per step, labelled by the sign of x."""
    X = np.random.default_rng(0).normal(size=(n, 1))
    return X, (X[:, 0] > 0).astype(int), np.arange(1, n + 1)


def test_mlp_counts_its_weights_and_biases() -> None:
    """The MLP's weights are its layers' matrices and biases, in float64."""
    X, y, _ = stream()
    model = TorchMLPClassifier(hidden_layer_sizes=(32, 32), max_iter=1)
    assert ResourceMeter().snapshot(model)["parameters"]["status"] == "absent"
    model.fit(X, y)
    expected = (1 * 32 + 32) + (32 * 32 + 32) + (32 * 2 + 2)
    assert model.parameters_ == expected
    assert model.model_bytes_ == 8 * expected
    record = ResourceMeter().snapshot(model)
    assert record["parameters"] == {"value": expected, "status": "measured"}
    assert record["model_bytes"] == {"value": 8 * expected, "status": "measured"}
    # The pickled learner also holds the optimizer and the scaler.
    assert record["state_bytes"]["value"] > record["model_bytes"]["value"]


def test_transformer_counts_its_layers_and_scales() -> None:
    """The Transformer's weights: input and label embeddings, each block's
    four attention and two feedforward matrices, the head and two scales
    per block, in float32. The context is not in the size."""
    X, y, t = stream()
    d, ff, c = 16, 32, 2
    model = TorchTransformerClassifier(
        d_model=d,
        nhead=2,
        num_layers=1,
        dim_feedforward=ff,
        context_length=8,
        n_queries=4,
        max_iter=1,
        weights=UniformWeights(5),
        random_state=0,
    ).fit(X, y, t=t)
    expected = d * 1 + (c + 1) * d + (4 * d * d + 2 * d * ff) + d * c + 2
    assert model.parameters_ == expected
    assert model.model_bytes_ == 4 * expected


def test_gru_counts_its_network(tmp_path: Path) -> None:
    """The GRU's size is its network's, and survives a save and load."""
    X, y, t = stream()
    settings = {
        "hidden_size": 8,
        "num_layers": 1,
        "context_length": 8,
        "n_queries": 4,
        "max_iter": 1,
        "weights": UniformWeights(5),
        "random_state": 0,
    }
    model = TorchGRUClassifier(**settings).fit(X, y, t=t)
    expected = sum(p.numel() for p in model._network.parameters())
    assert model.parameters_ == expected
    assert model.model_bytes_ == 4 * expected
    model.save(tmp_path)
    loaded = TorchGRUClassifier(**settings).load(tmp_path)
    assert (loaded.parameters_, loaded.model_bytes_) == (expected, 4 * expected)


def test_unfitted_nets_have_no_size() -> None:
    """Before the first call, the sizes are not set."""
    for model in (
        TorchMLPClassifier(),
        TorchTransformerClassifier(),
        TorchGRUClassifier(),
    ):
        assert not hasattr(model, "parameters_")
        assert not hasattr(model, "model_bytes_")

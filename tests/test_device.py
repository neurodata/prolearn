"""The device rule the torch networks share, and each network's use of it."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from prolearn.nn import (  # noqa: E402
    TorchGRUClassifier,
    TorchMLPClassifier,
    TorchTransformerClassifier,
    _device,
)
from prolearn.weights import UniformWeights  # noqa: E402

X = np.random.default_rng(0).normal(size=(20, 1))
Y = (X[:, 0] > 0).astype(int)
T = np.arange(1, 21)


def fit(cls: type, **kwargs: Any) -> Any:
    """A small fit of ``cls`` on 20 steps."""
    if cls is TorchMLPClassifier:
        return cls(max_iter=1, random_state=0, **kwargs).fit(X, Y)
    small = {"context_length": 4, "n_queries": 2, "max_iter": 1, "random_state": 0}
    return cls(weights=UniformWeights(3), **small, **kwargs).fit(X, Y, t=T)


NETWORKS = [TorchMLPClassifier, TorchGRUClassifier, TorchTransformerClassifier]


def test_auto_prefers_cuda_then_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Device: "auto" takes CUDA, then MPS, then the CPU."""

    def available(cuda: bool, mps: bool) -> str:
        def has_cuda(torch: Any) -> bool:
            return cuda

        def has_mps(torch: Any) -> bool:
            return mps

        monkeypatch.setattr(_device, "cuda_available", has_cuda)
        monkeypatch.setattr(_device, "mps_available", has_mps)
        return _device.resolve_device(torch, "auto")

    assert available(cuda=True, mps=True) == "cuda"
    assert available(cuda=False, mps=True) == "mps"
    assert available(cuda=False, mps=False) == "cpu"


def test_defaults() -> None:
    """Device: the GRU and TF default to "auto", the small MLP to the CPU."""
    assert TorchGRUClassifier().device == "auto"
    assert TorchTransformerClassifier().device == "auto"
    assert TorchMLPClassifier().device == "cpu"


@pytest.mark.parametrize("cls", NETWORKS)
def test_device_must_be_a_torch_device(cls: type) -> None:
    """Device: a name torch does not know is refused."""
    with pytest.raises(ValueError, match="device"):
        fit(cls, device="abacus")


@pytest.mark.parametrize("cls", NETWORKS)
def test_device_is_set_by_fitting(cls: type) -> None:
    """Device: device_ exists once the network is set up. With no GPU shown,
    "auto" takes the CPU."""
    with pytest.raises(AttributeError, match="device_"):
        _ = cls().device_
    assert fit(cls, device="auto").device_ == "cpu"

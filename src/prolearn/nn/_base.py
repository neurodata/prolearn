"""The parts the torch learners share: torch, the input scaler and the size."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
from numpy.typing import NDArray

from prolearn._validation import label_index
from prolearn.nn._device import DeviceMixin
from prolearn.nn._size import network_size


class TorchBase(DeviceMixin):
    """The shared part of a torch learner, with its network in ``_network``.

    It imports torch, keeps the running moments that standardize the inputs,
    maps labels to their indices in ``classes_``, checks ``min_iter`` and
    reports the network's size.
    """

    _network: Any
    _count: int
    _mean: NDArray[np.float64]
    _m2: NDArray[np.float64]
    classes_: NDArray[Any]
    max_iter: int
    min_iter: int

    def _import_torch(self) -> Any:
        try:
            return importlib.import_module("torch")
        except ImportError as error:
            raise ImportError(
                f"{type(self).__name__} needs torch: pip install 'prolearn[torch]'"
            ) from error

    def _check_min_iter(self) -> None:
        if not 0 <= self.min_iter <= self.max_iter:
            raise ValueError(
                f"min_iter must be in 0..max_iter ({self.max_iter}), "
                f"not {self.min_iter}"
            )

    def _reset_scaler(self, n_features: int) -> None:
        """Forget the running moments."""
        self._count = 0
        self._mean = np.zeros(n_features)
        self._m2 = np.zeros(n_features)

    def _update_scaler(self, X: NDArray[np.float64]) -> None:
        """Combine running moments with a batch's (Chan et al. 1979)."""
        n = X.shape[0]
        if n == 0:
            return
        batch_mean = X.mean(axis=0)
        batch_m2 = ((X - batch_mean) ** 2).sum(axis=0)
        total = self._count + n
        delta = batch_mean - self._mean
        self._mean = self._mean + delta * n / total
        self._m2 = self._m2 + batch_m2 + delta**2 * self._count * n / total
        self._count = total

    def _scaled(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """``X`` standardized by the running moments."""
        variance = self._m2 / self._count if self._count else np.ones(X.shape[1])
        scale = np.sqrt(variance)
        # A column with zero variance keeps a scale of 1, as in scikit-learn.
        scale[scale < 10 * np.finfo(np.float64).eps] = 1.0
        return (X - self._mean) / scale

    def _labels(self, labels: NDArray[Any]) -> NDArray[np.int64]:
        """Each label's index in ``classes_``, refusing unknown labels."""
        return label_index(self.classes_, labels)

    @property
    def parameters_(self) -> int:
        """The network's weights, set up by the first call."""
        if not hasattr(self, "_network"):
            raise AttributeError("parameters_ is set by the first call")
        return network_size(self._network)[0]

    @property
    def model_bytes_(self) -> int:
        """The bytes of the network's ``state_dict``, set up by the first call."""
        if not hasattr(self, "_network"):
            raise AttributeError("model_bytes_ is set by the first call")
        return network_size(self._network)[1]

"""A multilayer perceptron classifier with online updates."""

from __future__ import annotations

import importlib
import itertools
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _import_torch() -> Any:
    try:
        return importlib.import_module("torch")
    except ImportError as error:
        raise ImportError(
            "TorchMLPClassifier needs torch: pip install 'prolearn[torch]'"
        ) from error


class TorchMLPClassifier:
    """A multilayer perceptron classifier, trained by SGD with momentum.

    The network has ReLU hidden layers and a linear output layer, trained
    with cross-entropy. :meth:`fit` trains from new weights until the
    training loss stops falling, and :meth:`partial_fit` takes one epoch
    from the current weights. Inputs ``X`` are standardized inside the model.
    :meth:`fit` uses the mean and variance of the samples it receives.
    :meth:`partial_fit` keeps running means and variances, updated from the
    samples each call receives, as scikit-learn's ``StandardScaler`` does in
    its ``partial_fit``. A column with zero variance is centered and
    keeps a scale of 1. Time features passed as ``phi`` join the input
    unscaled.

    Parameters
    ----------
    hidden_layer_sizes : tuple of int, default=(32, 32)
        The width of each hidden layer.
    learning_rate : float, default=0.1
        The SGD step size.
    momentum : float, default=0.9
        The SGD momentum.
    nesterov : bool, default=True
        Use Nesterov momentum.
    weight_decay : float, default=1e-5
        The L2 penalty passed to SGD.
    batch_size : int, default=32
        The minibatch size.
    max_iter : int, default=100
        The most epochs :meth:`fit` takes.
    tol : float, default=1e-4
        The least fall in an epoch's mean training loss, below the best so
        far, that counts as an improvement in :meth:`fit`.
    n_iter_no_change : int, default=10
        :meth:`fit` stops after this many epochs in a row without an
        improvement.
    random_state : int or None, default=None
        Seeds the initial weights and the minibatch order. Each call to
        :meth:`fit` starts from the same initial weights.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        The class labels.
    n_updates_ : int
        The number of SGD steps taken since the model was set up, by
        :meth:`fit` or :meth:`partial_fit`, summed over calls.
    n_iter_ : int
        The number of epochs the last call to :meth:`fit` took.
    """

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (32, 32),
        *,
        learning_rate: float = 0.1,
        momentum: float = 0.9,
        nesterov: bool = True,
        weight_decay: float = 1e-5,
        batch_size: int = 32,
        max_iter: int = 100,
        tol: float = 1e-4,
        n_iter_no_change: int = 10,
        random_state: int | None = None,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.nesterov = nesterov
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.tol = tol
        self.n_iter_no_change = n_iter_no_change
        self.random_state = random_state

    def _initialize(
        self,
        n_inputs: int,
        n_time: int,
        classes: NDArray[Any],
        n_updates: int = 0,
    ) -> None:
        torch = _import_torch()
        self._rng = np.random.default_rng(self.random_state)
        seed = int(self._rng.integers(2**63 - 1))
        sizes = [n_inputs + n_time, *self.hidden_layer_sizes, classes.size]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            layers: list[Any] = []
            for i, (fan_in, fan_out) in enumerate(itertools.pairwise(sizes)):
                layers.append(torch.nn.Linear(fan_in, fan_out, dtype=torch.float64))
                if i < len(sizes) - 2:
                    layers.append(torch.nn.ReLU())
            self._network = torch.nn.Sequential(*layers)
        self._optimizer = torch.optim.SGD(
            self._network.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
            nesterov=self.nesterov,
            weight_decay=self.weight_decay,
        )
        self.classes_ = classes
        self.n_features_in_ = n_inputs
        self.n_time_features_ = n_time
        self.n_updates_ = n_updates
        self.n_iter_ = 0
        self._count = 0
        self._mean = np.zeros(n_inputs)
        self._m2 = np.zeros(n_inputs)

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

    def _inputs(self, X: NDArray[np.float64], phi: NDArray[np.float64]) -> Any:
        torch = _import_torch()
        variance = self._m2 / self._count if self._count else np.ones(X.shape[1])
        scale = np.sqrt(variance)
        # A column with zero variance keeps a scale of 1, as in scikit-learn.
        scale[scale < 10 * np.finfo(np.float64).eps] = 1.0
        scaled = (X - self._mean) / scale
        return torch.from_numpy(np.hstack([scaled, phi]))

    def _check(
        self, X: ArrayLike, phi: ArrayLike | None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        inputs = np.asarray(X, dtype=np.float64)
        if inputs.ndim != 2:
            raise ValueError("X must be two-dimensional")
        if phi is None:
            time = np.empty((inputs.shape[0], 0))
        else:
            time = np.asarray(phi, dtype=np.float64)
            if time.ndim != 2 or time.shape[0] != inputs.shape[0]:
                raise ValueError("phi must be two-dimensional, one row per sample")
        return inputs, time

    def partial_fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        phi: ArrayLike | None = None,
        classes: ArrayLike | None = None,
    ) -> TorchMLPClassifier:
        """Take one epoch of SGD over the given samples.

        With at most ``batch_size`` samples, as in online learning on a small
        buffer, the epoch is one step. With no samples, the call only sets up
        the model, so its first predictions come from the initial weights.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        y : array-like of shape (n_samples,)
            The labels.
        phi : array-like of shape (n_samples, n_time_features), optional
            The time features of each sample.
        classes : array-like of shape (n_classes,), optional
            Every label. Required on the first call.

        Returns
        -------
        TorchMLPClassifier
            This model.
        """
        torch = _import_torch()
        inputs, time = self._check(X, phi)
        labels = np.asarray(y)
        if labels.shape != (inputs.shape[0],):
            raise ValueError("y must have one label per row of X")
        if not hasattr(self, "classes_"):
            if classes is None:
                raise ValueError("classes must be given on the first call")
            self._initialize(inputs.shape[1], time.shape[1], np.unique(classes))
        if inputs.shape[1] != self.n_features_in_:
            raise ValueError(f"X must have {self.n_features_in_} columns")
        if time.shape[1] != self.n_time_features_:
            raise ValueError(f"phi must have {self.n_time_features_} columns")
        index = self._labels(labels)
        self._update_scaler(inputs)
        if inputs.shape[0] == 0:
            return self
        self._epoch(self._inputs(inputs, time), torch.from_numpy(index))
        return self

    def _labels(self, labels: NDArray[Any]) -> NDArray[np.int64]:
        """Each label's index in ``classes_``, refusing unknown labels."""
        index = np.searchsorted(self.classes_, labels)
        if np.any(index >= self.classes_.size) or np.any(
            self.classes_[np.minimum(index, self.classes_.size - 1)] != labels
        ):
            raise ValueError("y has a label outside classes_")
        return index.astype(np.int64)

    def _epoch(self, features: Any, targets: Any) -> float:
        """One pass over the samples in shuffled minibatches.

        Returns the epoch's mean training loss over samples.
        """
        torch = _import_torch()
        order = self._rng.permutation(int(targets.shape[0]))
        self._network.train()
        total = 0.0
        for start in range(0, order.size, self.batch_size):
            batch = torch.from_numpy(order[start : start + self.batch_size])
            self._optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(
                self._network(features[batch]), targets[batch]
            )
            loss.backward()
            self._optimizer.step()
            self.n_updates_ += 1
            total += float(loss.detach()) * int(batch.shape[0])
        return total / order.size

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        phi: ArrayLike | None = None,
        classes: ArrayLike | None = None,
    ) -> TorchMLPClassifier:
        """Train from new weights until the training loss stops falling.

        Each epoch is one pass over the samples in shuffled minibatches.
        Training stops when the epoch's mean loss has not fallen at least
        ``tol`` below the best so far for ``n_iter_no_change`` epochs in a
        row, or after ``max_iter`` epochs, as scikit-learn's
        ``MLPClassifier`` stops. With no samples, the call only sets up the
        model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        y : array-like of shape (n_samples,)
            The labels.
        phi : array-like of shape (n_samples, n_time_features), optional
            The time features of each sample.
        classes : array-like of shape (n_classes,), optional
            Every label. By default, the labels in ``y``.

        Returns
        -------
        TorchMLPClassifier
            This model.
        """
        torch = _import_torch()
        inputs, time = self._check(X, phi)
        labels = np.asarray(y)
        if labels.shape != (inputs.shape[0],):
            raise ValueError("y must have one label per row of X")
        if classes is None:
            if labels.size == 0:
                raise ValueError("classes must be given when y is empty")
            classes = labels
        updates = getattr(self, "n_updates_", 0)
        self._initialize(inputs.shape[1], time.shape[1], np.unique(classes), updates)
        index = self._labels(labels)
        self._update_scaler(inputs)
        if inputs.shape[0] == 0:
            return self
        features = self._inputs(inputs, time)
        targets = torch.from_numpy(index)
        best, stale = np.inf, 0
        while self.n_iter_ < self.max_iter and stale < self.n_iter_no_change:
            loss = self._epoch(features, targets)
            self.n_iter_ += 1
            if loss < best - self.tol:
                best, stale = loss, 0
            else:
                stale += 1
            best = min(best, loss)
        return self

    def predict_proba(
        self, X: ArrayLike, *, phi: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        """Return the predicted probability of each class.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        phi : array-like of shape (n_samples, n_time_features), optional
            The time features of each sample.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            The probabilities, in the order of ``classes_``.
        """
        torch = _import_torch()
        if not hasattr(self, "classes_"):
            raise RuntimeError("call partial_fit before predicting")
        inputs, time = self._check(X, phi)
        self._network.eval()
        with torch.no_grad():
            logits = self._network(self._inputs(inputs, time))
            return torch.softmax(logits, dim=1).numpy()

    def predict(self, X: ArrayLike, *, phi: ArrayLike | None = None) -> NDArray[Any]:
        """Return the most probable class of each sample.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        phi : array-like of shape (n_samples, n_time_features), optional
            The time features of each sample.

        Returns
        -------
        ndarray of shape (n_samples,)
            The predicted labels.
        """
        proba = self.predict_proba(X, phi=phi)
        return self.classes_[np.argmax(proba, axis=1)]

"""Baselines from other libraries, behind the learners' interface.

:class:`ARFClassifier` wraps River's adaptive random forest (Gomes et al.,
Machine Learning 2017). It takes time features beside the inputs, as the
learners in :mod:`prolearn.nn` and :mod:`prolearn.ensemble` do, so
:class:`prolearn.prospective.ProspectiveClassifier` and
:func:`prolearn.model_selection.evaluate_over_time` run it unchanged. River
installs with the ``baselines`` extra: ``pip install prolearn[baselines]``.

:class:`YDFObliqueClassifier` wraps YDF's gradient-boosted trees on sparse
oblique splits. It installs with the same extra.

:class:`WorkerClassifier` runs a baseline that cannot share this package's
environment, such as one with heavy dependencies or weights under their own
license. The baseline runs as a worker process in its own pinned ``uv``
environment under ``baselines/<name>/`` of a checkout, outside the wheel,
and the estimator talks to it over a pipe. Each baseline subclasses it.

:class:`Chronos2Classifier` is one such baseline: a pretrained forecaster
that reads the label series with the inputs as covariates, in context, and
trains on nothing. It runs as a batch learner, and needs one sample per step.
:class:`DeepARClassifier` is another: a recurrent forecaster that trains on
the history from new initial weights at each checkpoint.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import inspect
import io
import json
import math
import os
import shutil
import signal
import subprocess
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any, ClassVar, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from prolearn import _arf_flops, _tree_size, _ydf_trees
from prolearn._span import check_span
from prolearn._state import load_state, save_state
from prolearn.resources import _run

__all__ = [
    "ARFClassifier",
    "AstraClassifier",
    "Chronos2Classifier",
    "DeepARClassifier",
    "GemmaClassifier",
    "QwenClassifier",
    "WorkerClassifier",
    "WorkerError",
    "YDFObliqueClassifier",
]


def _import_river_forest() -> Any:
    try:
        from river import forest
    except ImportError as error:  # pragma: no cover - depends on the install
        raise ImportError(
            "ARFClassifier needs River: pip install prolearn[baselines]"
        ) from error
    return forest


class ARFClassifier:
    """An adaptive random forest that learns one sample at a time.

    Each call to :meth:`partial_fit` passes its samples, in order, to River's
    ``forest.ARFClassifier``, each once. Each tree takes a sample with a
    weight drawn from Poisson(``lambda_value``), and splits a leaf after
    ``grace_period`` samples when a Hoeffding bound allows. A tree whose
    errors drift, by ADWIN, is replaced by a background tree. Predictions
    are the trees' vote, weighted by each tree's accuracy. The trees read the
    inputs and the time features as they are.

    Parameters
    ----------
    n_models : int, default=100
        The number of trees. River's default is 10.
    max_features : {"sqrt", "log2"}, int or float, default="sqrt"
        The features each split considers, as in River.
    lambda_value : int, default=6
        The mean of the Poisson weight each tree gives a sample, as in River.
    grace_period : int, default=50
        The samples a leaf takes between split attempts, as in River.
    random_state : int or None, default=None
        River's ``seed``.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        The class labels.
    n_features_in_ : int
        The number of input columns.
    n_time_features_ : int
        The number of time features.
    n_updates_ : int
        The samples learned: one update per sample.
    flops_ : float
        The estimated FLOPs of the last :meth:`partial_fit` or
        :meth:`predict_proba`, counted when first read.
    flops_status_ : {"estimated"}
        The label of ``flops_``.
    parameters_ : int
        The learned numbers the trees' predictions read: each branch's
        feature and threshold, each active leaf's class counts, adaptive
        tallies and Gaussians, and each inactive leaf's class counts, and
        each tree's accuracy, two numbers that weight its vote. Background
        trees are left out.
    model_bytes_ : int
        The bytes of those numbers as River stores them, with the child ids
        and the active leaves' sampled feature indices, and 8 bytes per
        accuracy number.

    Notes
    -----
    The FLOPs follow River 0.27.0's source, from each tree's node snapshot
    after the call. They count each tree's paths, its leaves' naive Bayes
    work and statistics, its split checks, its background tree, both ADWINs,
    the accuracy metric, the Poisson draws and the weighted vote. The count
    is read after the call, so its time stays out of the call's.
    """

    def __init__(
        self,
        *,
        n_models: int = 100,
        max_features: str | int | float = "sqrt",
        lambda_value: int = 6,
        grace_period: int = 50,
        random_state: int | None = None,
    ) -> None:
        self.n_models = n_models
        self.max_features = max_features
        self.lambda_value = lambda_value
        self.grace_period = grace_period
        self.random_state = random_state

    def _set_flops(self, count: Callable[[], float]) -> None:
        self._count = count
        self._counted: float | None = None
        self.flops_status_ = "estimated"

    def __getstate__(self) -> dict[str, Any]:
        """Pickle the model with its FLOP count, not the pending counter.

        The counter holds the trees from before the call until it is read.
        Counting first keeps them out of the pickle, so ``state_bytes``
        measures the model, and the copy keeps ``flops_``.
        """
        if hasattr(self, "_count"):
            _ = self.flops_
        return self.__dict__.copy()

    def save(self, path: str | Path) -> None:
        """Save the learned state in the folder ``path``, to resume from.

        The River forest and the other learned attributes are pickled in
        ``state.pkl``. The parameters are described, so
        :meth:`load` refuses a learner made with others.

        Parameters
        ----------
        path : str or Path
            The folder. It is created if missing.
        """
        save_state(self, path)

    def load(self, path: str | Path) -> Self:
        """Load the state :meth:`save` saved, so this learner continues from it.

        Make this learner with the same parameters as the one saved. Load
        only folders you saved: the state is unpickled.

        Parameters
        ----------
        path : str or Path
            The folder :meth:`save` wrote.

        Returns
        -------
        ARFClassifier
            This learner.
        """
        load_state(self, path)
        return self

    def _size(self) -> tuple[int, int]:
        if not hasattr(self, "_forest"):
            raise AttributeError(
                "parameters_ and model_bytes_ are set by the first call"
            )
        return _tree_size.arf_size(self._forest)

    @property
    def parameters_(self) -> int:
        """The learned numbers the trees' predictions read."""
        return self._size()[0]

    @property
    def model_bytes_(self) -> int:
        """The bytes of what the trees' predictions read, as River stores them."""
        return self._size()[1]

    @property
    def flops_(self) -> float:
        """The estimated FLOPs of the last call, counted on first read."""
        if hasattr(self, "_count"):
            self._counted = float(self._count())
            del self._count
        counted = getattr(self, "_counted", None)
        if counted is None:
            raise AttributeError("flops_ is set by the first call")
        return counted

    def _check(
        self, X: ArrayLike, phi: ArrayLike | None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        inputs = np.asarray(X, dtype=np.float64)
        if inputs.ndim != 2:
            raise ValueError("X must be two-dimensional")
        if phi is None:
            time = np.empty((inputs.shape[0], 0), dtype=np.float64)
        else:
            time = np.asarray(phi, dtype=np.float64)
        if time.ndim != 2 or time.shape[0] != inputs.shape[0]:
            raise ValueError("phi must have one row per row of X")
        return inputs, time

    def _rows(
        self, inputs: NDArray[np.float64], time: NDArray[np.float64]
    ) -> list[dict[str, float]]:
        """Each sample as River's dict of named features."""
        if inputs.shape[1] != self.n_features_in_:
            raise ValueError(f"X must have {self.n_features_in_} columns")
        if time.shape[1] != self.n_time_features_:
            raise ValueError(f"phi must have {self.n_time_features_} columns")
        values = np.hstack([inputs, time]).tolist()
        return [dict(zip(self._names, row, strict=True)) for row in values]

    def partial_fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        phi: ArrayLike | None = None,
        classes: ArrayLike | None = None,
    ) -> ARFClassifier:
        """Learn each sample once, in order.

        With no samples, the call only sets up the model, which then
        predicts each class with equal probability.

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
        ARFClassifier
            This model.
        """
        inputs, time = self._check(X, phi)
        labels = np.asarray(y)
        if labels.shape != (inputs.shape[0],):
            raise ValueError("y must have one label per row of X")
        if not hasattr(self, "classes_"):
            if classes is None:
                raise ValueError("classes must be given on the first call")
            forest = _import_river_forest()
            self.classes_ = np.unique(classes)
            self.n_features_in_ = inputs.shape[1]
            self.n_time_features_ = time.shape[1]
            self._names = [f"x{j}" for j in range(self.n_features_in_)] + [
                f"phi{j}" for j in range(self.n_time_features_)
            ]
            self._forest = forest.ARFClassifier(
                n_models=self.n_models,
                max_features=self.max_features,
                lambda_value=self.lambda_value,
                grace_period=self.grace_period,
                seed=self.random_state,
            )
            self.n_updates_ = 0
        index = np.searchsorted(self.classes_, labels)
        if np.any(index >= self.classes_.size) or np.any(
            self.classes_[np.minimum(index, self.classes_.size - 1)] != labels
        ):
            raise ValueError("y has a label outside classes_")
        forest = self._forest
        start = _arf_flops.before(forest)
        n, n_classes = inputs.shape[0], self.classes_.size
        for row, label in zip(self._rows(inputs, time), index.tolist(), strict=True):
            forest.learn_one(row, label)
            self.n_updates_ += 1
        self._set_flops(lambda: _arf_flops.learn_flops(forest, start, n, n_classes))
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
            The probabilities, in the order of ``classes_``. A forest that
            has learned nothing gives each class the same probability.
        """
        if not hasattr(self, "classes_"):
            raise RuntimeError("call partial_fit before predicting")
        inputs, time = self._check(X, phi)
        n_classes = self.classes_.size
        forest, n = self._forest, inputs.shape[0]
        built = len(forest) > 0
        proba = np.zeros((n, n_classes))
        for i, row in enumerate(self._rows(inputs, time)):
            votes = forest.predict_proba_one(row)
            for label, p in votes.items():
                proba[i, label] = p
        total = proba.sum(axis=1, keepdims=True)
        empty = total[:, 0] <= 0
        proba[empty] = 1.0 / n_classes
        total[empty] = 1.0
        self._set_flops(
            lambda: _arf_flops.predict_flops(forest, n, n_classes, built=built)
        )
        return proba / total

    def predict(self, X: ArrayLike, *, phi: ArrayLike | None = None) -> NDArray[Any]:
        """Return the most probable class of each sample, the first on a tie.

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


# The calls a worker answers, besides "close" (the protocol of WorkerClassifier).
_CALLS = ("fit", "partial_fit", "predict", "predict_proba")
# The parameters that start a worker, kept out of the worker's own.
_LAUNCH_PARAMS = ("baselines_dir", "timeout", "log_file")
# Exceptions that mean the pipe or the worker's reply is broken.
_BROKEN = (EOFError, OSError, ValueError, KeyError, TypeError, AttributeError)
# Variables that would point the worker's uv or Python at the caller's setup.
_CALLER_VARIABLES = (
    "VIRTUAL_ENV",
    "UV_PROJECT_ENVIRONMENT",
    "PYTHONPATH",
    "PYTHONHOME",
)
# How long close waits for a worker to exit before it is killed.
_CLOSE_SECONDS = 10.0


def _import_ydf() -> Any:
    try:
        import ydf
    except ImportError as error:  # pragma: no cover - depends on the install
        raise ImportError(
            "YDFObliqueClassifier needs YDF: pip install prolearn[baselines]"
        ) from error
    return ydf


class YDFObliqueClassifier:
    """Gradient-boosted trees on sparse oblique splits, from YDF.

    Each tree is grown by YDF's ``GradientBoostedTreesLearner`` with
    ``split_axis="SPARSE_OBLIQUE"`` (Tomita et al., JMLR 2020): each split
    thresholds a sparse random projection of the inputs, the best of
    ``n_directions`` tried at the node. Trees grow best first, so
    ``max_leaf_nodes`` sets their leaves. Each direction's weights are
    divided by each feature's range over the training samples, YDF's
    ``MIN_MAX`` normalization. YDF's own early stopping is off, and it runs
    on one thread. Trees read the inputs and the time features as they are.

    :meth:`fit` holds out the latest ``validation_fraction`` of the steps,
    grows ``max_iter`` trees on the rest, and scores the held-out steps after
    each tree count: the mean over held-out steps of each step's mean 0-1
    loss. It keeps the count that scored least, the fewest on a tie, and
    refits that many trees on every sample. With too few steps to hold any
    out, it grows ``max_iter`` trees on every sample.

    Parameters
    ----------
    learning_rate : float, default=0.1
        The shrinkage of each tree, YDF's ``shrinkage``.
    max_iter : int, default=300
        The most trees, YDF's ``num_trees``.
    max_leaf_nodes : int, default=31
        The most leaves per tree. YDF 0.17 caps leaves with
        ``max_num_nodes``, so this passes as that.
    min_samples_leaf : int, default=5
        The fewest samples in a leaf, YDF's ``min_examples``.
    projection_density : float, default=2.0
        Each direction reads each feature with probability
        ``projection_density / n_features``, YDF's
        ``sparse_oblique_projection_density_factor``.
    n_directions : int or None, default=None
        The directions each node tries. ``None`` takes YDF's default, the
        lesser of 6000 and the square of the number of features, rounded up.
    validation_fraction : float, default=0.2
        The share of the latest steps :meth:`fit` holds out.
    random_state : int or None, default=None
        The seed of YDF's random draws. ``None`` takes YDF's default seed.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        The labels, sorted.
    n_iter_ : int
        The trees of the fitted model.
    n_updates_ : int
        The trees grown in the last :meth:`fit`, in the search and the refit.
    validation_losses_ : list of float
        The held-out loss after each tree count, 1 to ``max_iter``, in the
        last :meth:`fit`. Empty when it held nothing out.
    flops_ : float
        The FLOPs of the last call, counted on first read: estimated for
        :meth:`fit`, exact for prediction.
    flops_status_ : {"estimated", "measured"}
        The label of ``flops_``.
    parameters_ : int
        The learned numbers prediction reads: per split its features'
        indices, its weights and its threshold, per leaf its value, and the
        initial prediction.
    model_bytes_ : int
        The bytes of those numbers, as YDF stores them.
    """

    def __init__(
        self,
        *,
        learning_rate: float = 0.1,
        max_iter: int = 300,
        max_leaf_nodes: int = 31,
        min_samples_leaf: int = 5,
        projection_density: float = 2.0,
        n_directions: int | None = None,
        validation_fraction: float = 0.2,
        random_state: int | None = None,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.projection_density = projection_density
        self.n_directions = n_directions
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    def _directions(self, n_features: int) -> int:
        if self.n_directions is None:
            return min(6000, math.ceil(n_features**2))
        return int(self.n_directions)

    def _learner(self, num_trees: int, n_features: int) -> Any:
        ydf = _import_ydf()
        seed = {} if self.random_state is None else {"random_seed": self.random_state}
        return ydf.GradientBoostedTreesLearner(
            label="y",
            task=ydf.Task.CLASSIFICATION,
            num_trees=num_trees,
            early_stopping="NONE",
            validation_ratio=0.0,
            shrinkage=self.learning_rate,
            growing_strategy="BEST_FIRST_GLOBAL",
            max_num_nodes=self.max_leaf_nodes,
            max_depth=-1,
            min_examples=self.min_samples_leaf,
            split_axis="SPARSE_OBLIQUE",
            sparse_oblique_normalization="MIN_MAX",
            # The count is min(max, ceil(p ** exponent)), and p ** 3 reaches
            # every count this takes, so the max sets it.
            sparse_oblique_num_projections_exponent=3.0,
            sparse_oblique_max_num_projections=self._directions(n_features),
            sparse_oblique_projection_density_factor=self.projection_density,
            num_threads=1,
            **seed,
        )

    @staticmethod
    def _columns(
        features: NDArray[np.float64], labels: NDArray[Any] | None = None
    ) -> dict[str, Any]:
        data: dict[str, Any] = {
            f"x{j}": features[:, j] for j in range(features.shape[1])
        }
        if labels is not None:
            data["y"] = labels.astype(str)
        return data

    def _features(self, X: ArrayLike, phi: ArrayLike | None) -> NDArray[np.float64]:
        inputs = np.asarray(X, dtype=np.float64)
        if inputs.ndim != 2:
            raise ValueError("X must be two-dimensional")
        if phi is None:
            return inputs
        time = np.asarray(phi, dtype=np.float64)
        if time.ndim != 2 or time.shape[0] != inputs.shape[0]:
            raise ValueError("phi must have one row per row of X")
        return np.hstack([inputs, time])

    def _grow(
        self, features: NDArray[np.float64], labels: NDArray[Any], num_trees: int
    ) -> tuple[Any, Any]:
        """A model of ``num_trees`` trees, or None and the one label seen."""
        if np.unique(labels).size == 1:
            return None, labels[0]
        model = self._learner(num_trees, features.shape[1]).train(
            self._columns(features, labels), verbose=0
        )
        return model, None

    def _proba(self, model: Any, features: NDArray[np.float64]) -> NDArray[np.float64]:
        raw = np.asarray(model.predict(self._columns(features)), dtype=np.float64)
        if raw.ndim == 1:
            raw = np.column_stack([1.0 - raw, raw])
        proba = np.zeros((features.shape[0], self.classes_.size))
        names = [str(c) for c in self.classes_]
        for column, name in enumerate(model.label_classes()):
            proba[:, names.index(name)] = raw[:, column]
        return proba

    def _set_flops(self, count: Callable[[], float], exact: bool) -> None:
        self._count = count
        self._counted: float | None = None
        self.flops_status_ = "measured" if exact else "estimated"

    @property
    def flops_(self) -> float:
        """The FLOPs of the last call, counted on first read."""
        if getattr(self, "_counted", None) is None and not hasattr(self, "_count"):
            raise AttributeError("flops_ is set by the first call")
        if self._counted is None:
            self._counted = float(self._count())
        return self._counted

    def __getstate__(self) -> dict[str, Any]:
        """Pickle with the model as YDF serializes it, and no pending count.

        The count holds the call's inputs until it is read, so it is left
        out, and ``state_bytes`` measures the model.
        """
        state = self.__dict__.copy()
        state.pop("_count", None)
        state.pop("_trees", None)
        if state.get("_model") is not None:
            state["_model"] = state["_model"].serialize()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the model YDF serialized."""
        if isinstance(state.get("_model"), bytes):
            state["_model"] = _import_ydf().deserialize_model(state["_model"])
        self.__dict__.update(state)

    def _fitted_trees(self) -> list[_ydf_trees.Tree]:
        trees = getattr(self, "_trees", None)
        if trees is None:
            trees = self._trees = _ydf_trees.trees(self._model)
        return trees

    def _size(self) -> tuple[int, int]:
        if not hasattr(self, "_model"):
            raise AttributeError("parameters_ and model_bytes_ are set by fit")
        if self._model is None:
            return 0, 0
        initial = np.asarray(self._model.initial_predictions()).size
        return _ydf_trees.size(self._fitted_trees(), initial)

    @property
    def parameters_(self) -> int:
        """The learned numbers prediction reads, set by :meth:`fit`."""
        return self._size()[0]

    @property
    def model_bytes_(self) -> int:
        """The bytes of what prediction reads, set by :meth:`fit`."""
        return self._size()[1]

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        phi: ArrayLike | None = None,
        classes: ArrayLike | None = None,
        steps: ArrayLike | None = None,
    ) -> YDFObliqueClassifier:
        """Grow trees on the samples, from scratch.

        With no samples, the call only sets up the classes, and the model
        predicts each class with equal probability.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs, ordered by step.
        y : array-like of shape (n_samples,)
            The labels.
        phi : array-like of shape (n_samples, n_time_features), optional
            The time features of each sample.
        classes : array-like of shape (n_classes,), optional
            Every label. By default, the labels in ``y``.
        steps : array-like of shape (n_samples,), optional
            The step of each sample, nondecreasing, used to hold out whole
            steps. By default each row is its own step.

        Returns
        -------
        YDFObliqueClassifier
            This model.
        """
        features = self._features(X, phi)
        labels = np.asarray(y)
        n = features.shape[0]
        if labels.shape != (n,):
            raise ValueError("y must have one label per row of X")
        if classes is None:
            if labels.size == 0:
                raise ValueError("classes must be given when y is empty")
            classes = labels
        self.classes_ = np.unique(classes)
        if self.classes_.size > 2:
            raise ValueError("YDFObliqueClassifier takes two classes at most")
        if not np.isin(labels, self.classes_).all():
            raise ValueError("y holds a label that is not in classes")
        order = np.arange(n) if steps is None else np.asarray(steps)
        if order.shape != (n,):
            raise ValueError("steps must have one step per row of X")
        if np.any(np.diff(order) < 0):
            raise ValueError("steps must never decrease")
        self._model: Any = None
        self._trees: list[_ydf_trees.Tree] | None = None
        self._only: Any = None
        self.n_iter_ = 0
        self.n_updates_ = 0
        self.validation_losses_: list[float] = []
        if n == 0:
            self._set_flops(lambda: 0.0, exact=True)
            return self
        directions = self._directions(features.shape[1])
        settings = {
            "directions": directions,
            "density": self.projection_density,
            "min_examples": self.min_samples_leaf,
        }
        distinct = np.unique(order)
        r = math.ceil(self.validation_fraction * distinct.size)
        if r == 0 or distinct.size - r < 1:
            self._model, self._only = self._grow(features, labels, self.max_iter)
            self.n_iter_ = self.n_updates_ = self._count_trees(self._model)
            grown = self._fitted_trees() if self._model is not None else []
            self._set_flops(
                lambda: _ydf_trees.fit_flops(grown, features, **settings), exact=False
            )
            return self
        # step: batch.hold_out
        held = order >= distinct[-r]
        # step: batch.choose_iterations
        search, _ = self._grow(features[~held], labels[~held], self.max_iter)
        searched: list[_ydf_trees.Tree] = []
        chosen = 1
        if search is not None:
            searched = _ydf_trees.trees(search)
            self.validation_losses_ = self._held_out_losses(
                search, features[held], labels[held], order[held]
            )
            chosen = int(np.argmin(self.validation_losses_)) + 1
        # step: batch.refit
        self._model, self._only = self._grow(features, labels, chosen)
        self.n_iter_ = self._count_trees(self._model)
        self.n_updates_ = len(searched) + self.n_iter_
        refit = self._fitted_trees() if self._model is not None else []
        kept, held_X = features[~held], features[held]
        n_classes = self.classes_.size

        def count() -> float:
            total = _ydf_trees.fit_flops(refit, features, **settings)
            if searched:
                total += _ydf_trees.fit_flops(searched, kept, **settings)
                total += _ydf_trees.scoring_flops(searched, held_X, n_classes)
            return total

        self._set_flops(count, exact=False)
        return self

    @staticmethod
    def _count_trees(model: Any) -> int:
        return 0 if model is None else int(model.num_trees())

    def _held_out_losses(
        self,
        search: Any,
        features: NDArray[np.float64],
        labels: NDArray[Any],
        order: NDArray[Any],
    ) -> list[float]:
        """The held-out loss after each tree count, 1 to all.

        Each count's loss is the mean over held-out steps of each step's
        mean 0-1 loss. Trees are removed from the end, which leaves the model
        a fit of fewer trees would give.
        """
        _, position = np.unique(order, return_inverse=True)
        counts = np.bincount(position)
        losses = []
        for k in range(search.num_trees(), 0, -1):
            guess = self.classes_[np.argmax(self._proba(search, features), axis=1)]
            wrong = (guess != labels).astype(np.float64)
            losses.append(float(np.mean(np.bincount(position, wrong) / counts)))
            search.remove_tree(k - 1)
        return losses[::-1]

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
        if not hasattr(self, "classes_"):
            raise RuntimeError("call fit before predicting")
        features = self._features(X, phi)
        n = features.shape[0]
        if self._model is None:
            self._set_flops(lambda: 0.0, exact=True)
            proba = np.full((n, self.classes_.size), 1.0 / self.classes_.size)
            if self._only is not None:
                proba = (self.classes_ == self._only)[None, :].repeat(n, axis=0)
                return proba.astype(np.float64)
            return proba
        fitted = self._fitted_trees()
        self._set_flops(lambda: _ydf_trees.predict_flops(fitted, features), exact=True)
        return self._proba(self._model, features)

    def predict(self, X: ArrayLike, *, phi: ArrayLike | None = None) -> NDArray[Any]:
        """Return the most probable class of each sample, the first on ties.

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
        return self.classes_[np.argmax(self.predict_proba(X, phi=phi), axis=1)]


class WorkerError(RuntimeError):
    """An error raised in a worker, or the loss of a worker.

    Parameters
    ----------
    message : str
        What went wrong.
    worker_type : str, optional
        The name of the exception's class in the worker.
    worker_traceback : str, optional
        The worker's traceback.
    returncode : int, optional
        The worker's exit code, when it exited.

    Attributes
    ----------
    worker_type : str or None
        The name of the exception's class in the worker.
    worker_traceback : str or None
        The worker's traceback.
    returncode : int or None
        The worker's exit code, when it exited.
    """

    def __init__(
        self,
        message: str,
        *,
        worker_type: str | None = None,
        worker_traceback: str | None = None,
        returncode: int | None = None,
    ) -> None:
        super().__init__(message)
        self.worker_type = worker_type
        self.worker_traceback = worker_traceback
        self.returncode = returncode


def _encode_message(call: str, arrays: dict[str, NDArray[Any]]) -> bytes:
    """Encode one JSON line naming the call and each array's bytes, then the arrays.

    The same format as ``prolearn_worker.write_message`` in
    ``baselines/worker/``, which the workers use. An object array raises
    ``ValueError``, since it cannot be saved without pickle.
    """
    blobs = {}
    for name, array in arrays.items():
        buffer = io.BytesIO()
        np.save(buffer, array, allow_pickle=False)
        blobs[name] = buffer.getvalue()
    header = {"call": call, "arrays": {n: len(b) for n, b in blobs.items()}}
    return json.dumps(header).encode() + b"\n" + b"".join(blobs.values())


def _write_message(
    stream: IO[bytes], call: str, arrays: dict[str, NDArray[Any]]
) -> None:
    """Write one message, as :func:`_encode_message` encodes it."""
    stream.write(_encode_message(call, arrays))
    stream.flush()


def _read_exact(stream: IO[bytes], n: int) -> bytes:
    chunks = []
    while n > 0:
        chunk = stream.read(n)
        if not chunk:
            raise EOFError("the stream ended inside a message")
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def _read_message(
    stream: IO[bytes],
) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """Read one message: its JSON line, then the arrays it names."""
    line = stream.readline()
    if not line:
        raise EOFError("the stream ended")
    header = json.loads(line)
    if not isinstance(header, dict) or not isinstance(header.get("arrays"), dict):
        raise ValueError("a message's line must be an object with an 'arrays' object")
    arrays = {}
    for name, n in header["arrays"].items():
        size = int(n)
        if size < 0:
            raise ValueError(f"array {name!r} has a negative byte length")
        blob = _read_exact(stream, size)
        arrays[name] = np.load(io.BytesIO(blob), allow_pickle=False)
    return header, arrays


# Seconds a lost worker that is exiting gets to report its own exit code.
_EXIT_GRACE = 1.0


def _signal_group(worker: subprocess.Popen[bytes]) -> None:
    """Kill a worker's process group, which holds uv and its child."""
    if worker.poll() is not None:
        return
    try:
        os.killpg(worker.pid, signal.SIGKILL)
    except OSError:
        with contextlib.suppress(OSError):
            worker.kill()


def _reap(worker: subprocess.Popen[bytes]) -> int:
    """Wait for a worker that is exiting, close its pipes, and return its code."""
    code = worker.wait()
    for stream in (worker.stdin, worker.stdout):
        if stream is not None:
            # A pipe whose reader is gone raises on the flush before closing.
            with contextlib.suppress(OSError, ValueError):
                stream.close()
    return code


def _shut(worker: subprocess.Popen[bytes], wait: float) -> None:
    """End a worker: close its input, which ends its loop, then kill it."""
    try:
        if worker.stdin is not None:
            with contextlib.suppress(OSError, ValueError):
                worker.stdin.close()
        with contextlib.suppress(subprocess.TimeoutExpired):
            worker.wait(timeout=wait)
    finally:
        # Even on an interrupt, the worker is not left running.
        _signal_group(worker)
        _reap(worker)


def _checkout_baselines() -> Path | None:
    """The ``baselines/`` folder of the checkout the package is imported from.

    None when the package is not tracked by a git checkout, as for an
    installed wheel, or the checkout has no such folder.
    """
    source = Path(__file__).resolve().parent
    if _run(["git", "ls-files", "--error-unmatch", "__init__.py"], source) is None:
        return None
    top = _run(["git", "rev-parse", "--show-toplevel"], source)
    if top is None:
        return None
    folder = Path(top) / "baselines"
    return folder if folder.is_dir() else None


class WorkerClassifier:
    """A classifier that runs in a worker process, in its own environment.

    Each baseline subclasses it, names its folder in ``worker_name``, and
    takes its own hyperparameters in ``__init__`` beside the three below.
    The first :meth:`fit` or :meth:`partial_fit` starts the worker::

        uv run --project <baselines_dir>/<worker_name> --locked \\
            python worker.py '<hyperparameters as JSON>'

    ``--locked`` makes ``uv`` refuse a lock file that does not match the
    project, so the worker runs in the pinned environment. The worker lives
    until :meth:`close`, the end of a ``with`` block, garbage collection, or
    the end of the Python process.

    Each call sends one JSON line naming the call and the byte length of
    each array, then the arrays in NumPy's ``.npy`` format, and reads a
    reply of the same form. Nothing is pickled, so the two environments need
    not share versions. ``baselines/worker/`` holds the worker's side.

    Parameters
    ----------
    baselines_dir : str or path, optional
        The folder that holds the worker's folder. By default, the
        ``baselines/`` folder of the git checkout this package is imported
        from.
    timeout : float, optional
        The seconds each call may take. On expiry the worker is killed, the
        call raises :class:`WorkerError`, and the estimator is unfitted. By
        default a call waits as long as the worker runs.
    log_file : str or path, optional
        A file the worker's standard error is appended to. By default the
        worker writes to this process's standard error.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        The class labels.
    n_features_in_ : int
        The number of input columns.
    flops_ : float or None
        The FLOPs the worker counted for the last call, from its profiling
        run.
    flops_status_ : {"estimated"} or None
        ``"estimated"`` when the worker counted the last call's FLOPs.
        :func:`prolearn.model_selection.evaluate_over_time` reads both
        after each call.
    worker_peak_memory_bytes_ : int or None
        The largest peak RSS the worker reported, with any server it
        started, which the meter records as ``worker_peak_memory_bytes``.
    worker_device_peak_memory_bytes_ : int or None
        The largest peak device memory the worker reported, such as a GPU
        server's, which the meter records in ``device_peak_memory_bytes``.
    state_bytes_ : int or None
        The size of the worker's model after the last training call, as the
        worker measured it, which the meter records as ``state_bytes``.
    parameters_ : int or None
        The weights the worker's model predicts with, after the last
        training call, which the meter records as ``parameters``.
    model_bytes_ : int or None
        The bytes of those weights as stored, which the meter records as
        ``model_bytes``.
    n_updates_ : int
        The parameter updates since the last :meth:`fit`, when the worker
        reports them.
    n_iter_ : int
        The epochs of the last :meth:`fit`, when the worker reports them.
    usage_ : dict of str to float
        Counts the worker sums over its life, such as a hosted model's tokens
        and dollars, when the worker reports them.
        :class:`prolearn.resources.ResourceMeter` records how much each grew
        between checkpoints.

    Notes
    -----
    The worker's wall-clock time and energy fall inside the parent's
    metered call, since each call waits for the reply. If the worker raises,
    it replies with the exception, keeps its process, and the call raises
    :class:`WorkerError`. If the worker exits, the call raises
    :class:`WorkerError` with its exit code, and the estimator is unfitted
    until the next :meth:`fit`, or a :meth:`partial_fit` given ``classes``,
    starts a new worker. Changing a hyperparameter with :meth:`set_params`
    restarts the worker at the next :meth:`fit`, as does a changed
    ``baselines_dir`` or ``log_file``. An estimator with a live worker
    cannot be pickled. An interrupt during a call ends the worker, since its
    reply is half read.
    """

    #: The worker's folder under ``baselines_dir``.
    worker_name: ClassVar[str] = ""
    #: The worker's script, in its folder.
    worker_script: ClassVar[str] = "worker.py"

    # Defaults the meter reads before the worker reports. As class
    # attributes, they do not mark an instance as fitted.
    flops_: float | None = None
    flops_status_: str | None = None
    worker_peak_memory_bytes_: int | None = None
    worker_device_peak_memory_bytes_: int | None = None
    state_bytes_: int | None = None
    parameters_: int | None = None
    model_bytes_: int | None = None

    def __init__(
        self,
        *,
        baselines_dir: str | os.PathLike[str] | None = None,
        timeout: float | None = None,
        log_file: str | os.PathLike[str] | None = None,
    ) -> None:
        self.baselines_dir = baselines_dir
        self.timeout = timeout
        self.log_file = log_file

    @classmethod
    def _get_param_names(cls) -> list[str]:
        signature = inspect.signature(cls.__init__)
        return sorted(
            p.name
            for p in signature.parameters.values()
            if p.name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        )

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return the estimator's parameters, as scikit-learn does.

        Parameters
        ----------
        deep : bool, default=True
            Unused, as no parameter is an estimator.

        Returns
        -------
        dict
            Each parameter of ``__init__`` and its value.
        """
        return {name: getattr(self, name) for name in self._get_param_names()}

    def set_params(self, **params: Any) -> WorkerClassifier:
        """Set parameters, as scikit-learn does.

        A changed hyperparameter restarts the worker at the next
        :meth:`fit`.

        Parameters
        ----------
        **params
            The parameters to set.

        Returns
        -------
        WorkerClassifier
            This estimator.
        """
        valid = self._get_param_names()
        for name, value in params.items():
            if name not in valid:
                raise ValueError(f"invalid parameter {name!r} for {self!r}")
            setattr(self, name, value)
        return self

    def __repr__(self) -> str:
        """Show the class and its parameters."""
        params = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({params})"

    def _worker_params(self) -> dict[str, Any]:
        return {k: v for k, v in self.get_params().items() if k not in _LAUNCH_PARAMS}

    @property
    def _process(self) -> subprocess.Popen[bytes] | None:
        return self.__dict__.get("_worker")

    def _launch_key(self) -> tuple[str, str, str]:
        """What a running worker was started with, except the timeout."""
        return (
            json.dumps(self._worker_params(), sort_keys=True),
            str(self.baselines_dir),
            str(self.log_file),
        )

    def _start(self) -> None:
        """Start the worker in its own environment."""
        if not self.worker_name:
            raise TypeError(f"{type(self).__name__} must set worker_name")
        if self.baselines_dir is not None:
            folder: Path | None = Path(self.baselines_dir)
        else:
            folder = _checkout_baselines()
        if folder is None:
            raise ValueError(
                "set baselines_dir: this package is not imported from a "
                "checkout with a baselines/ folder"
            )
        # Absolute, since uv reads --project after moving to cwd.
        project = (folder / self.worker_name).resolve()
        if not (project / self.worker_script).is_file():
            raise FileNotFoundError(
                f"no worker script at {project / self.worker_script}"
            )
        uv = shutil.which("uv")
        if uv is None:
            raise FileNotFoundError("a worker needs uv on the PATH")
        launch = self._launch_key()
        command = [
            uv,
            "run",
            "--project",
            str(project),
            "--locked",
            "python",
            self.worker_script,
            launch[0],
        ]
        # The worker runs in its own environment, not the caller's.
        environment = {
            k: v for k, v in os.environ.items() if k not in _CALLER_VARIABLES
        }
        log = open(self.log_file, "ab") if self.log_file is not None else None  # noqa: SIM115
        try:
            worker = subprocess.Popen(
                command,
                cwd=project,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                env=environment,
                # Its own process group, so a kill reaches uv's child too.
                start_new_session=True,
            )
        finally:
            if log is not None:
                log.close()
        self.__dict__["_worker"] = worker
        self.__dict__["_launched"] = launch
        # Ends the worker when the estimator is collected or Python exits.
        self.__dict__["_finalizer"] = weakref.finalize(self, _shut, worker, 1.0)

    def _forget(self) -> None:
        """Drop the fitted state, after the worker is gone."""
        for name in (
            "classes_",
            "n_features_in_",
            "n_updates_",
            "n_iter_",
            "flops_",
            "flops_status_",
            "state_bytes_",
            "parameters_",
            "model_bytes_",
        ):
            self.__dict__.pop(name, None)

    def _detach(self) -> subprocess.Popen[bytes] | None:
        """Take the worker off the estimator, and return it."""
        finalizer = self.__dict__.pop("_finalizer", None)
        if finalizer is not None:
            finalizer.detach()
        self.__dict__.pop("_launched", None)
        return self.__dict__.pop("_worker", None)

    def _kill(self) -> int | None:
        """Kill the worker's process group, and return its exit code."""
        worker = self._detach()
        if worker is None:
            return None
        _signal_group(worker)
        return _reap(worker)

    def _lost(self, reason: str, *, wait: bool = True) -> WorkerError:
        """Clean up after a worker that is gone or hung, and describe it.

        With ``wait``, a worker that is exiting gets :data:`_EXIT_GRACE`
        seconds to report its own exit code before it is killed.
        """
        worker = self._detach()
        code = None
        if worker is not None:
            if wait:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    worker.wait(timeout=_EXIT_GRACE)
            exited = worker.poll()
            _signal_group(worker)
            killed = _reap(worker)
            code = exited if exited is not None else killed
        self._forget()
        return WorkerError(f"{reason} (exit code {code})", returncode=code)

    def _call(
        self, call: str, arrays: dict[str, NDArray[Any]]
    ) -> dict[str, NDArray[Any]]:
        """Send one call, wait for its reply, and keep what it reports."""
        worker = self._process
        if worker is None or worker.stdin is None or worker.stdout is None:
            raise WorkerError("the worker is not running")
        stdin, stdout = worker.stdin, worker.stdout
        # Encode first, so an array that cannot be sent leaves the worker as it is.
        message = _encode_message(call, arrays)

        def talk() -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
            stdin.write(message)
            stdin.flush()
            return _read_message(stdout)

        self.flops_status_ = None
        self.flops_ = None
        if call in ("fit", "partial_fit"):
            self.state_bytes_ = None
            self.parameters_ = None
            self.model_bytes_ = None
        lost = f"the worker was lost during {call}"
        if self.timeout is None:
            try:
                header, out = talk()
            except _BROKEN as error:
                raise self._lost(f"{lost}: {error}") from error
            except BaseException:
                # An interrupt leaves a reply half read, so the worker goes.
                self._lost(f"{call} was interrupted", wait=False)
                raise
        else:
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            future = pool.submit(talk)
            try:
                header, out = future.result(timeout=self.timeout)
            except TimeoutError:
                # The kill ends the thread's read, which then lets go of the pipes.
                _signal_group(worker)
                pool.shutdown(wait=True)
                raise self._lost(
                    f"the worker took more than {self.timeout} s on {call}", wait=False
                ) from None
            except _BROKEN as error:
                pool.shutdown(wait=True)
                raise self._lost(f"{lost}: {error}") from error
            except BaseException:
                _signal_group(worker)
                pool.shutdown(wait=True)
                self._lost(f"{call} was interrupted", wait=False)
                raise
            pool.shutdown(wait=True)
        if header.get("call") == "error":
            self._keep(header)
            raise WorkerError(
                f"the worker raised {header.get('type')} in {call}: "
                f"{header.get('message')}\n\nWorker traceback:\n"
                f"{header.get('traceback')}",
                worker_type=header.get("type"),
                worker_traceback=header.get("traceback"),
            )
        if header.get("call") != "ok":
            raise self._lost(f"the worker sent {header.get('call')!r} for {call}")
        self._keep(header)
        return out

    def _keep(self, header: dict[str, Any]) -> None:
        """Keep the counts a reply reports."""
        if "flops" in header:
            self.flops_ = float(header["flops"])
            self.flops_status_ = "estimated"
        if "peak_rss_bytes" in header:
            peak = int(header["peak_rss_bytes"])
            self.worker_peak_memory_bytes_ = max(
                self.worker_peak_memory_bytes_ or 0, peak
            )
        if "device_peak_bytes" in header:
            self.worker_device_peak_memory_bytes_ = max(
                self.worker_device_peak_memory_bytes_ or 0,
                int(header["device_peak_bytes"]),
            )
        if "state_bytes" in header:
            self.state_bytes_ = int(header["state_bytes"])
        if "parameters" in header:
            self.parameters_ = int(header["parameters"])
        if "model_bytes" in header:
            self.model_bytes_ = int(header["model_bytes"])
        if "n_updates" in header:
            self.n_updates_ = int(header["n_updates"])
        if "n_iter" in header:
            self.n_iter_ = int(header["n_iter"])
        if "usage" in header:
            self.usage_ = {str(k): float(v) for k, v in header["usage"].items()}

    def _check(
        self,
        X: ArrayLike,
        t: ArrayLike,
        y: ArrayLike | None = None,
        *,
        features: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[Any] | None]:
        inputs = np.asarray(X, dtype=np.float64)
        if inputs.ndim != 2:
            raise ValueError("X must be two-dimensional")
        steps = np.asarray(t, dtype=np.int64)
        if steps.shape != (inputs.shape[0],):
            raise ValueError("t must have one step per row of X")
        labels = None
        if y is not None:
            labels = np.asarray(y)
            if labels.shape != (inputs.shape[0],):
                raise ValueError("y must have one label per row of X")
        if (
            features
            and hasattr(self, "n_features_in_")
            and inputs.shape[1] != self.n_features_in_
        ):
            raise ValueError(f"X must have {self.n_features_in_} columns")
        return inputs, steps, labels

    @staticmethod
    def _check_labels(labels: NDArray[Any], classes: NDArray[Any]) -> None:
        if not np.all(np.isin(labels, classes)):
            raise ValueError("y has a label outside classes")

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        t: ArrayLike,
        span: tuple[int, int] | None = None,
        classes: ArrayLike | None = None,
    ) -> WorkerClassifier:
        """Train the worker's model from scratch on these samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        y : array-like of shape (n_samples,)
            The labels.
        t : array-like of shape (n_samples,)
            The step of each sample.
        span : tuple of (int, int), optional
            The first and last step seen, as in
            :meth:`prolearn.prospective.ProspectiveClassifier.fit`. Checked,
            then ignored: the worker's model reads the steps of its samples.
        classes : array-like of shape (n_classes,), optional
            Every label. By default, the labels in ``y``.

        Returns
        -------
        WorkerClassifier
            This estimator.
        """
        # A fit with bad inputs leaves the estimator as it was.
        inputs, steps, labels = self._check(X, t, y, features=False)
        assert labels is not None
        if span is not None:
            check_span(span, steps)
        found = np.unique(labels if classes is None else np.asarray(classes))
        self._check_labels(labels, found)
        self._forget()
        if (
            self._process is not None
            and self.__dict__.get("_launched") != self._launch_key()
        ):
            self.close()
        if self._process is None:
            self._start()
        self._call("fit", {"X": inputs, "y": labels, "t": steps, "classes": found})
        self.classes_ = found
        self.n_features_in_ = inputs.shape[1]
        return self

    def partial_fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        t: ArrayLike,
        classes: ArrayLike | None = None,
    ) -> WorkerClassifier:
        """Update the worker's model with these samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        y : array-like of shape (n_samples,)
            The labels.
        t : array-like of shape (n_samples,)
            The step of each sample.
        classes : array-like of shape (n_classes,), optional
            Every label. Required on the first call, and on later calls
            equal to ``classes_`` if given.

        Returns
        -------
        WorkerClassifier
            This estimator.
        """
        inputs, steps, labels = self._check(X, t, y)
        assert labels is not None
        first = not hasattr(self, "classes_")
        if first:
            if classes is None:
                raise ValueError("classes must be given on the first call")
            found = np.unique(np.asarray(classes))
        else:
            found = self.classes_
            if classes is not None and not np.array_equal(np.unique(classes), found):
                raise ValueError("classes must equal classes_ after the first call")
        self._check_labels(labels, found)
        if first and self._process is not None:
            # A worker left by a failed fit holds a model to forget.
            self.close()
        if self._process is None:
            self._start()
        self._call(
            "partial_fit", {"X": inputs, "y": labels, "t": steps, "classes": found}
        )
        if first:
            self.classes_ = found
            self.n_features_in_ = inputs.shape[1]
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "classes_") or self._process is None:
            from sklearn.exceptions import NotFittedError

            raise NotFittedError(
                f"this {type(self).__name__} is not fitted: call fit or partial_fit"
            )

    def predict_proba(self, X: ArrayLike, *, t: ArrayLike) -> NDArray[np.float64]:
        """Return the worker's probability of each class.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        t : array-like of shape (n_samples,)
            The step of each sample.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            The probabilities, in the order of ``classes_``.
        """
        self._check_fitted()
        inputs, steps, _ = self._check(X, t)
        out = self._call("predict_proba", {"X": inputs, "t": steps})
        proba = np.asarray(out.get("proba"), dtype=np.float64)
        if proba.shape != (inputs.shape[0], self.classes_.size):
            raise WorkerError(
                f"the worker's probabilities have shape {proba.shape}, "
                f"not {(inputs.shape[0], self.classes_.size)}"
            )
        return proba

    def predict(self, X: ArrayLike, *, t: ArrayLike) -> NDArray[Any]:
        """Return the worker's predicted label of each sample.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        t : array-like of shape (n_samples,)
            The step of each sample.

        Returns
        -------
        ndarray of shape (n_samples,)
            The predicted labels, from ``classes_``.
        """
        self._check_fitted()
        inputs, steps, _ = self._check(X, t)
        out = self._call("predict", {"X": inputs, "t": steps})
        labels = np.asarray(out.get("y"))
        if labels.shape != (inputs.shape[0],):
            raise WorkerError(
                f"the worker's labels have shape {labels.shape}, "
                f"not {(inputs.shape[0],)}"
            )
        if not np.all(np.isin(labels, self.classes_)):
            raise WorkerError("the worker predicted a label outside classes_")
        return labels

    def close(self) -> None:
        """Ask the worker to exit, and wait for it.

        A worker that has not exited after 10 seconds is killed. The
        estimator is then unfitted. Closing twice does nothing.
        """
        worker = self._detach()
        try:
            if worker is not None:
                if worker.stdin is not None:
                    with contextlib.suppress(OSError, ValueError):
                        _write_message(worker.stdin, "close", {})
                _shut(worker, _CLOSE_SECONDS)
        finally:
            self._forget()

    def __enter__(self) -> WorkerClassifier:
        """Return the estimator, whose worker closes on exit."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the worker, even when the block raised."""
        self.close()

    def __getstate__(self) -> dict[str, Any]:
        """Return the state to pickle, which a live worker cannot be part of."""
        if self._process is not None:
            raise TypeError(
                f"a {type(self).__name__} with a live worker cannot be pickled: "
                "close it first"
            )
        return dict(self.__dict__)


class Chronos2Classifier(WorkerClassifier):
    """Chronos-2's forecast of the label series, as a classifier.

    Chronos-2 (Ansari et al. 2025, arXiv 2510.15821) is a pretrained
    forecaster that reads past and known future covariates. Each :meth:`fit`
    keeps the history, the labels as a series with the inputs as past
    covariates, and trains nothing. To predict, it splits the rows into
    continuations wherever the step fails to increase, takes each
    continuation's inputs as known future covariates, and forecasts the
    median of the series. The median, clipped to the interval from 0 to 1,
    is the probability of the second class, and a row is predicted that
    class when it exceeds one half. With no history, it predicts the first
    class. The worker is ``baselines/chronos2/``, and its weights,
    ``amazon/chronos-2``, are under the Apache License 2.0.

    Parameters
    ----------
    revision : str
        The weights' commit on the Hugging Face Hub.
    device : str, default="cpu"
        Where the model runs.
    batch_size : int, default=256
        The series per forward pass, counting each covariate as a series.
    baselines_dir, timeout, log_file
        As for :class:`WorkerClassifier`.
    """

    worker_name: ClassVar[str] = "chronos2"

    def __init__(
        self,
        revision: str = "29ec3766d36d6f73f0696f85560a422f50e8498c",
        device: str = "cpu",
        batch_size: int = 256,
        *,
        baselines_dir: str | os.PathLike[str] | None = None,
        timeout: float | None = None,
        log_file: str | os.PathLike[str] | None = None,
    ) -> None:
        self.revision = revision
        self.device = device
        self.batch_size = batch_size
        super().__init__(
            baselines_dir=baselines_dir, timeout=timeout, log_file=log_file
        )


class DeepARClassifier(WorkerClassifier):
    """DeepAR's forecast of the label series, as a classifier.

    DeepAR (Salinas et al. 2020, International Journal of Forecasting 36(3),
    arXiv 1704.04110) is an autoregressive recurrent forecaster. It runs
    through ``neuralforecast``, by default with its default sizes: two LSTM
    layers of 128 units and a Student-t likelihood. Each :meth:`fit` keeps the
    history, the labels as a series with the inputs as future exogenous
    columns, and trains on it from new initial weights. To predict, it splits
    the rows into continuations wherever the step fails to increase, takes
    each continuation's inputs as known, with a missing input as 0, and
    forecasts the median of the series. The median, clipped to the interval
    from 0 to 1, is the probability of the second class, and a row is
    predicted that class when it exceeds one half. With no history, it
    predicts the first class. The worker is ``baselines/deepar/``.

    Parameters
    ----------
    horizon : int, default=200
        The steps ahead each forecast covers, at most.
    input_size : int, default=100
        The steps the network reads before each label.
    max_steps : int, default=1000
        The training steps of each fit.
    lstm_n_layers : int, default=2
        The LSTM layers.
    lstm_hidden_size : int, default=128
        The units in each LSTM layer.
    random_state : int, default=0
        The seed of each fit's initial weights.
    device : str, default="cpu"
        Where the model trains and runs.
    n_threads : int or None, default=None
        Torch's CPU threads in the worker. By default, torch's own choice.
    baselines_dir, timeout, log_file
        As for :class:`WorkerClassifier`.
    """

    worker_name: ClassVar[str] = "deepar"

    def __init__(
        self,
        horizon: int = 200,
        input_size: int = 100,
        max_steps: int = 1000,
        lstm_n_layers: int = 2,
        lstm_hidden_size: int = 128,
        random_state: int = 0,
        device: str = "cpu",
        n_threads: int | None = None,
        *,
        baselines_dir: str | os.PathLike[str] | None = None,
        timeout: float | None = None,
        log_file: str | os.PathLike[str] | None = None,
    ) -> None:
        self.horizon = horizon
        self.input_size = input_size
        self.max_steps = max_steps
        self.lstm_n_layers = lstm_n_layers
        self.lstm_hidden_size = lstm_hidden_size
        self.random_state = random_state
        self.device = device
        self.n_threads = n_threads
        super().__init__(
            baselines_dir=baselines_dir, timeout=timeout, log_file=log_file
        )


class AstraClassifier(WorkerClassifier):
    """GPT-6.2 Astra's labels for each future, from the history in context.

    Astra is OpenAI's frontier language model. Each :meth:`fit` keeps the
    history and trains nothing. To predict, it splits the rows into futures
    wherever the step goes back. For each future, one call to OpenAI's
    Responses API, or to ``codex exec`` on the caller's Codex login, gives
    the model the history as rows of
    ``t``, ``x`` and ``y``, then the future's rows of ``t`` and ``x``, each
    numbered by ``i``, and asks for one line ``i,y`` per row, with a label of
    0 or 1. Numbers are written to 4 significant figures. Each label is
    matched to its row by ``i``. A reply with no usable ``i,y`` line, or in
    which the model ran a command or used another tool, is asked again, up
    to ``n_retries`` times. A row the last reply leaves unlabeled gets a
    label outside ``classes_``, so it counts as an error. The worker is
    ``baselines/astra/``.

    The model's FLOPs are unknown, so the worker reports none. It reports
    its tokens, calls, bad replies, unlabeled rows and dollars in
    ``usage_``.

    Parameters
    ----------
    model : str, default="gpt-6.2-astra"
        The model that answers.
    reasoning_effort : str, default="low"
        Its reasoning effort.
    n_retries : int, default=2
        How many times a bad reply is asked again.
    n_failures : int, default=5
        How many calls in a row that fail outright, such as on a rate limit,
        make the call raise :class:`WorkerError`. Before that, each failure
        waits, from ``backoff`` seconds and doubling, and tries again.
    backoff : float, default=30.0
        The first wait after a failed call, in seconds.
    call_timeout : float, default=1800.0
        The seconds one call may take before it counts as failed.
    max_concurrency : int, default=8
        How many calls run at once.
    prices : dict of str to float, optional
        Dollars per million ``input``, ``cached_input``, ``cache_write`` and
        ``output`` tokens. By default, OpenAI's standard prices for
        ``gpt-6.2-astra`` on 2026-12-02: 8, 0.4, 10 and 40.
    backend : {"api", "codex"}, default="api"
        How calls reach the model. ``"api"`` posts to the Responses API at
        ``api_base``, with the key in ``$OPENAI_API_KEY`` and no tools.
        ``"codex"`` runs ``codex exec``, which adds Codex's own
        instructions, about 23k tokens, to every call.
    api_base : str, default="https://api.openai.com/v1"
        The API's address, for the ``"api"`` backend.
    codex : str, default="codex"
        The ``codex`` command, for the ``"codex"`` backend.
    baselines_dir, timeout, log_file
        As for :class:`WorkerClassifier`.
    """

    worker_name: ClassVar[str] = "astra"

    def __init__(
        self,
        model: str = "gpt-6.2-astra",
        reasoning_effort: str = "low",
        n_retries: int = 2,
        n_failures: int = 5,
        backoff: float = 30.0,
        call_timeout: float = 1800.0,
        max_concurrency: int = 8,
        prices: dict[str, float] | None = None,
        backend: str = "api",
        api_base: str = "https://api.openai.com/v1",
        codex: str = "codex",
        *,
        baselines_dir: str | os.PathLike[str] | None = None,
        timeout: float | None = None,
        log_file: str | os.PathLike[str] | None = None,
    ) -> None:
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.n_retries = n_retries
        self.n_failures = n_failures
        self.backoff = backoff
        self.call_timeout = call_timeout
        self.max_concurrency = max_concurrency
        self.prices = prices
        self.backend = backend
        self.api_base = api_base
        self.codex = codex
        super().__init__(
            baselines_dir=baselines_dir, timeout=timeout, log_file=log_file
        )

    def predict(self, X: ArrayLike, *, t: ArrayLike) -> NDArray[Any]:
        """Return Astra's label of each sample.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        t : array-like of shape (n_samples,)
            The step of each sample.

        Returns
        -------
        ndarray of shape (n_samples,)
            The predicted labels. A sample left unlabeled after the retries
            gets a label outside ``classes_``, so it counts as an error.
        """
        self._check_fitted()
        inputs, steps, _ = self._check(X, t)
        out = self._call("predict", {"X": inputs, "t": steps})
        labels = np.asarray(out.get("y"))
        if labels.shape != (inputs.shape[0],):
            raise WorkerError(
                f"the worker's labels have shape {labels.shape}, "
                f"not {(inputs.shape[0],)}"
            )
        return labels


class QwenClassifier(WorkerClassifier):
    """Qwen3.5-0.8B's labels for each future, from the history in context.

    Qwen3.5-0.8B is an open-weight language model from Alibaba's Qwen team,
    under Apache-2.0. It runs as :class:`AstraClassifier` does, with the
    same prompt, reply format and retry rule, and only the model swapped.
    The worker, ``baselines/qwen/``, starts a vLLM server on this
    machine's GPU at the first prediction, and posts each future's prompt
    to its chat endpoint, with thinking on and capped at
    ``thinking_budget`` tokens. vLLM runs on Linux only.

    The worker estimates each prediction's FLOPs as 2 per language model
    parameter per token, and reports its tokens, calls, bad replies,
    unlabeled rows and the seconds its predictions held the GPU in
    ``usage_``. Nothing is priced.

    Parameters
    ----------
    model : str, default="Qwen/Qwen3.5-0.8B"
        The Hugging Face checkpoint vLLM serves.
    thinking_budget : int, default=2048
        The most thinking tokens per call.
    temperature, top_p, top_k, presence_penalty : float, int
        The sampling settings. By default the model card's for thinking
        mode: 0.6, 0.95, 20 and 1.5.
    seed : int, default=0
        The server's seed.
    n_retries : int, default=2
        How many times a bad reply is asked again.
    n_failures : int, default=5
        How many calls in a row that fail outright make the call raise
        :class:`WorkerError`. Before that, each failure waits, from
        ``backoff`` seconds and doubling, and tries again.
    backoff : float, default=30.0
        The first wait after a failed call, in seconds.
    call_timeout : float, default=1800.0
        The seconds one call may take before it counts as failed.
    max_concurrency : int, default=4
        How many calls run at once.
    max_rows_per_call : int, optional
        The most query rows one call asks for. A future with more rows goes
        out in consecutive chunks of at most this many, each its own prompt
        with its own retries. By default each future is one call.
    dtype : str, default="bfloat16"
        The weights' type on the GPU.
    max_model_len : int, optional
        The longest prompt and reply vLLM serves. By default the model's.
    start_timeout : float, default=1800.0
        The seconds the server may take to start, with any download.
    api_base : str, optional
        A running server's address. By default the worker starts its own.
    baselines_dir, timeout, log_file
        As for :class:`WorkerClassifier`.
    """

    worker_name: ClassVar[str] = "qwen"

    def __init__(
        self,
        model: str = "Qwen/Qwen3.5-0.8B",
        thinking_budget: int = 2048,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 1.5,
        seed: int = 0,
        n_retries: int = 2,
        n_failures: int = 5,
        backoff: float = 30.0,
        call_timeout: float = 1800.0,
        max_concurrency: int = 4,
        max_rows_per_call: int | None = None,
        dtype: str = "bfloat16",
        max_model_len: int | None = None,
        start_timeout: float = 1800.0,
        api_base: str | None = None,
        *,
        baselines_dir: str | os.PathLike[str] | None = None,
        timeout: float | None = None,
        log_file: str | os.PathLike[str] | None = None,
    ) -> None:
        self.model = model
        self.thinking_budget = thinking_budget
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.presence_penalty = presence_penalty
        self.seed = seed
        self.n_retries = n_retries
        self.n_failures = n_failures
        self.backoff = backoff
        self.call_timeout = call_timeout
        self.max_concurrency = max_concurrency
        self.max_rows_per_call = max_rows_per_call
        self.dtype = dtype
        self.max_model_len = max_model_len
        self.start_timeout = start_timeout
        self.api_base = api_base
        super().__init__(
            baselines_dir=baselines_dir, timeout=timeout, log_file=log_file
        )

    def _start(self) -> None:
        """Check ``max_rows_per_call``, then start the worker.

        As in scikit-learn, the parameter is checked at fit, not at
        construction, but before the worker starts.
        """
        rows = self.max_rows_per_call
        if rows is not None and (
            isinstance(rows, bool)
            or not isinstance(rows, (int, np.integer))
            or rows < 1
        ):
            raise ValueError(
                f"max_rows_per_call must be an integer of at least 1 or None, "
                f"not {rows!r}"
            )
        super()._start()

    def predict(self, X: ArrayLike, *, t: ArrayLike) -> NDArray[Any]:
        """Return Qwen's label of each sample.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        t : array-like of shape (n_samples,)
            The step of each sample.

        Returns
        -------
        ndarray of shape (n_samples,)
            The predicted labels. A sample left unlabeled after the retries
            gets a label outside ``classes_``, so it counts as an error.
        """
        self._check_fitted()
        inputs, steps, _ = self._check(X, t)
        out = self._call("predict", {"X": inputs, "t": steps})
        labels = np.asarray(out.get("y"))
        if labels.shape != (inputs.shape[0],):
            raise WorkerError(
                f"the worker's labels have shape {labels.shape}, "
                f"not {(inputs.shape[0],)}"
            )
        return labels


class GemmaClassifier(QwenClassifier):
    """Gemma 4 E2B's labels for each future, from the history in context.

    Gemma 4 E2B is an open-weight language model from Google DeepMind,
    under Apache-2.0, with 2.3B effective parameters. It runs as
    :class:`QwenClassifier` does, with the same prompt, reply format, retry
    rule and records, and only the model swapped. The worker,
    ``baselines/gemma/``, starts a vLLM server on this machine's GPU at the
    first prediction. Thinking is off by default. vLLM runs on Linux only.

    The worker estimates each prediction's FLOPs as 2 per language model
    parameter per token, leaving out the per-layer embedding tables, which
    are only looked up.

    Parameters
    ----------
    model : str, default="google/gemma-4-E2B-it"
        The Hugging Face checkpoint vLLM serves.
    thinking_budget : int, default=0
        The most thinking tokens per call. Zero turns thinking off.
    temperature, top_p, top_k, presence_penalty : float, int
        The sampling settings. By default the model card's: 1.0, 0.95 and
        64, with no presence penalty.
    seed, n_retries, n_failures, backoff, call_timeout, max_concurrency, \
max_rows_per_call, dtype, max_model_len, start_timeout, api_base
        As for :class:`QwenClassifier`.
    baselines_dir, timeout, log_file
        As for :class:`WorkerClassifier`.
    """

    worker_name: ClassVar[str] = "gemma"

    def __init__(
        self,
        model: str = "google/gemma-4-E2B-it",
        thinking_budget: int = 0,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 64,
        presence_penalty: float = 0.0,
        seed: int = 0,
        n_retries: int = 2,
        n_failures: int = 5,
        backoff: float = 30.0,
        call_timeout: float = 1800.0,
        max_concurrency: int = 4,
        max_rows_per_call: int | None = None,
        dtype: str = "bfloat16",
        max_model_len: int | None = None,
        start_timeout: float = 1800.0,
        api_base: str | None = None,
        *,
        baselines_dir: str | os.PathLike[str] | None = None,
        timeout: float | None = None,
        log_file: str | os.PathLike[str] | None = None,
    ) -> None:
        super().__init__(
            model=model,
            thinking_budget=thinking_budget,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            seed=seed,
            n_retries=n_retries,
            n_failures=n_failures,
            backoff=backoff,
            call_timeout=call_timeout,
            max_concurrency=max_concurrency,
            max_rows_per_call=max_rows_per_call,
            dtype=dtype,
            max_model_len=max_model_len,
            start_timeout=start_timeout,
            api_base=api_base,
            baselines_dir=baselines_dir,
            timeout=timeout,
            log_file=log_file,
        )

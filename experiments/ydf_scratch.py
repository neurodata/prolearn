"""YDF's boosted trees, for scratch runs only (#281).

The search fits on all but the latest ``validation_fraction`` of the steps,
stops by YDF's own early stopping on the held-out log loss, and the refit
grows the chosen number of trees on every sample, as the scikit-learn arms
do.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

TEMPLATES: dict[str, dict[str, Any]] = {
    "default": {},
    "better_default": {"growing_strategy": "BEST_FIRST_GLOBAL"},
    "benchmark_rank1": {
        "growing_strategy": "BEST_FIRST_GLOBAL",
        "categorical_algorithm": "RANDOM",
        "split_axis": "SPARSE_OBLIQUE",
        "sparse_oblique_normalization": "MIN_MAX",
        "sparse_oblique_num_projections_exponent": 1.0,
    },
}


class YDFClassifier:
    """YDF gradient boosted trees with prospective early stopping.

    Parameters
    ----------
    template : str
        A key of ``TEMPLATES``: YDF's defaults or one of its templates.
    max_iter : int
        The most trees.
    n_iter_no_change : int
        The trees YDF looks ahead before it stops.
    validation_fraction : float
        The share of the latest steps held out.
    random_state : int
        The seed.
    options : dict, optional
        YDF hyperparameters that replace the template's.
    """

    def __init__(
        self,
        template: str = "default",
        max_iter: int = 1000,
        n_iter_no_change: int = 30,
        validation_fraction: float = 0.2,
        random_state: int = 0,
        options: dict[str, Any] | None = None,
    ) -> None:
        self.template = template
        self.max_iter = max_iter
        self.n_iter_no_change = n_iter_no_change
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.options = options

    def _learner(self, num_trees: int, early: bool) -> Any:
        import ydf

        return ydf.GradientBoostedTreesLearner(
            label="y",
            task=ydf.Task.CLASSIFICATION,
            num_trees=num_trees,
            early_stopping="LOSS_INCREASE" if early else "NONE",
            early_stopping_num_trees_look_ahead=self.n_iter_no_change,
            # With a ratio of 0, YDF ignores ``valid`` and never stops. Above
            # 0, it scores the ``valid`` set given, not a share of the rest.
            validation_ratio=0.1 if early else 0.0,
            random_seed=self.random_state,
            **{**TEMPLATES[self.template], **(self.options or {})},
        )

    @staticmethod
    def _data(features: NDArray[np.float64], labels: Any = None) -> dict[str, Any]:
        data: dict[str, Any] = {
            f"x{j}": features[:, j] for j in range(features.shape[1])
        }
        if labels is not None:
            data["y"] = np.asarray([str(v) for v in labels])
        return data

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        phi: ArrayLike | None = None,
        classes: ArrayLike | None = None,
        steps: ArrayLike | None = None,
    ) -> YDFClassifier:
        """Search for the number of trees, then refit on every sample."""
        features = np.asarray(X, dtype=np.float64)
        if phi is not None and np.asarray(phi).size:
            features = np.hstack([features, np.asarray(phi, dtype=np.float64)])
        labels = np.asarray(y)
        self.classes_ = np.unique(labels if classes is None else classes)
        self.n_iter_ = self.n_updates_ = 0
        self._model: Any = None
        self._only: Any = None
        if labels.size == 0:
            return self
        if np.unique(labels).size == 1:
            self._only = labels[0]
            return self
        order = np.arange(labels.size) if steps is None else np.asarray(steps)
        distinct = np.unique(order)
        r = math.ceil(self.validation_fraction * distinct.size)
        held = order >= distinct[-r]
        chosen = self.max_iter
        if distinct.size - r >= 1 and np.unique(labels[~held]).size > 1:
            search = self._learner(self.max_iter, early=True).train(
                self._data(features[~held], labels[~held]),
                valid=self._data(features[held], labels[held]),
                verbose=0,
            )
            chosen = max(1, search.num_trees())
        self._model = self._learner(chosen, early=False).train(
            self._data(features, labels), verbose=0
        )
        self.n_iter_ = self.n_updates_ = chosen
        return self

    @property
    def state_bytes_(self) -> int:
        """The size of the serialized YDF model, 0 before one is fit."""
        return 0 if self._model is None else len(self._model.serialize())

    def predict(
        self, X: ArrayLike, *, phi: ArrayLike | None = None
    ) -> NDArray[Any]:
        """The most probable class of each sample, the first on ties."""
        return self.classes_[np.argmax(self.predict_proba(X, phi=phi), axis=1)]

    def predict_proba(
        self, X: ArrayLike, *, phi: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        """Each class's probability, in the order of ``classes_``."""
        features = np.asarray(X, dtype=np.float64)
        if phi is not None and np.asarray(phi).size:
            features = np.hstack([features, np.asarray(phi, dtype=np.float64)])
        n, k = features.shape[0], self.classes_.size
        if self._model is None:
            proba = np.full((n, k), 1.0 / k)
            if self._only is not None:
                proba[:] = 0.0
                proba[:, np.searchsorted(self.classes_, self._only)] = 1.0
            return proba
        raw = np.asarray(self._model.predict(self._data(features)), dtype=np.float64)
        names = list(self._model.label_classes())
        if raw.ndim == 1:
            raw = np.column_stack([1.0 - raw, raw])
        proba = np.zeros((n, k))
        for col, name in enumerate(names):
            proba[:, [str(c) for c in self.classes_].index(name)] = raw[:, col]
        return proba


class YDFForestClassifier(YDFClassifier):
    """YDF's random forest at its defaults, with the given options.

    A random forest has no early stopping: it grows its trees on every sample.
    """

    def __init__(
        self, random_state: int = 0, options: dict[str, Any] | None = None
    ) -> None:
        super().__init__(random_state=random_state, options=options)

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        phi: ArrayLike | None = None,
        classes: ArrayLike | None = None,
        steps: ArrayLike | None = None,
    ) -> YDFForestClassifier:
        """Grow the forest on every sample."""
        import ydf

        features = np.asarray(X, dtype=np.float64)
        if phi is not None and np.asarray(phi).size:
            features = np.hstack([features, np.asarray(phi, dtype=np.float64)])
        labels = np.asarray(y)
        self.classes_ = np.unique(labels if classes is None else classes)
        self.n_iter_ = self.n_updates_ = 0
        self._model = None
        self._only = None
        if labels.size == 0:
            return self
        if np.unique(labels).size == 1:
            self._only = labels[0]
            return self
        learner = ydf.RandomForestLearner(
            label="y",
            task=ydf.Task.CLASSIFICATION,
            random_seed=self.random_state,
            **(self.options or {}),
        )
        self._model = learner.train(self._data(features, labels), verbose=0)
        self.n_iter_ = self.n_updates_ = self._model.num_trees()
        return self

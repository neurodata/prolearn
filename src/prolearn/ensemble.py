"""Gradient-boosted trees that read time features.

:class:`HistGradientBoostingClassifier` wraps scikit-learn's estimator of
the same name. It takes time features beside the inputs, as the learners in
:mod:`prolearn.nn` do, can choose its number of boosting iterations by
prospective risk on the latest steps, and counts the FLOPs of each call.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from prolearn import _tree_flops, _tree_size
from prolearn._boosted import BoostedTreesMixin
from prolearn._validation import (
    check_batch_fit,
    check_early_stopping,
    hold_out,
    step_means,
    validation_losses,
)

__all__ = ["HistGradientBoostingClassifier"]


class HistGradientBoostingClassifier(BoostedTreesMixin):
    """Histogram gradient-boosted trees on inputs and time features.

    Each tree is grown by :class:`sklearn.ensemble.HistGradientBoostingClassifier`,
    with the arguments below passed through and scikit-learn's own early
    stopping off. Trees read the inputs and the time features as they are,
    with no standardizing.

    Parameters
    ----------
    learning_rate : float, default=0.1
        The shrinkage of each tree, as in scikit-learn.
    max_iter : int, default=100
        The most boosting iterations.
    max_leaf_nodes : int or None, default=31
        The most leaves per tree, as in scikit-learn.
    max_depth : int or None, default=None
        The deepest a tree may grow, as in scikit-learn.
    min_samples_leaf : int, default=20
        The fewest samples in a leaf, as in scikit-learn.
    l2_regularization : float, default=0.0
        The L2 penalty on leaf values, as in scikit-learn.
    max_bins : int, default=255
        The most bins per feature, as in scikit-learn.
    early_stopping : {False, "prospective", "classical"}, default=False
        How :meth:`fit` chooses the number of iterations. ``True`` means
        ``"prospective"``. :meth:`fit` holds out ``validation_fraction`` of
        the steps: the latest steps under ``"prospective"``, steps drawn at
        random under ``"classical"``. It boosts ``max_iter`` trees on the
        rest, and scores the held-out steps after each iteration: the mean
        over held-out steps of each step's mean ``validation_loss``. The
        iteration count that scored least, the fewest on a tie, is kept,
        among the iterations before ``n_iter_no_change`` in a row fail to
        beat the best by ``tol``. With the default ``refit=True`` it then
        refits that many trees on every sample, under either rule. With too
        few steps to hold any out, it boosts ``max_iter`` trees on every
        sample.
    validation_fraction : float, default=0.2
        The share of steps held out when ``early_stopping`` is set.
    validation_loss : {"zero_one_loss", "log_loss"}, default="zero_one_loss"
        The loss ``early_stopping`` scores on the held-out steps, named as in
        ``sklearn.metrics``. ``"zero_one_loss"`` counts a sample whose most
        probable class is not its label. ``"log_loss"`` is the cross-entropy,
        the loss the trees boost. A held-out label the search fit never saw
        has probability 0.
    n_iter_no_change : int or None, default=None
        The patience of the search when ``early_stopping`` is set: it keeps
        no iteration after this many in a row that do not score ``tol``
        below the best so far. None searches every iteration. The search
        still boosts ``max_iter`` trees, so patience changes the choice, not
        the compute.
    tol : float, default=1e-4
        The least fall in the held-out loss, below the best so far, that
        counts as an improvement under ``n_iter_no_change``.
    refit : bool, default=True
        How :meth:`fit` finishes when ``early_stopping`` is set, named after
        scikit-learn's ``GridSearchCV(refit=True)``. ``True`` refits the
        chosen number of trees on every sample. ``False`` keeps that many
        trees of the fit without the held-out steps. scikit-learn's own
        early stopping also trains without its held-out samples, but keeps
        every tree through the stop.
    flops : {"approximate", "exact"}, default="approximate"
        How prediction FLOPs are counted. ``"exact"`` walks each sample's path
        through each tree, labeled measured. ``"approximate"`` uses each
        tree's expected path length under its training samples, labeled
        estimated. Fitting is estimated either way from the fitted trees'
        node counts, with the held-out scoring's paths following this
        switch.
    random_state : int or None, default=None
        Passed to scikit-learn, which uses it only to subsample the data
        for binning above 200,000 samples. It also seeds the steps that
        ``"classical"`` early stopping holds out.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        The class labels.
    n_iter_ : int
        The boosting iterations of the last fit.
    n_updates_ : int
        The boosting iterations the last fit ran, including the search.
    flops_ : float
        The FLOPs of the last call to :meth:`fit`, :meth:`predict_proba` or
        :meth:`predict`, counted when first read, so that counting adds no
        time to the call.
    flops_status_ : {"measured", "estimated"}
        The label of ``flops_``.
    parameters_ : int
        The learned numbers prediction reads: each split's feature and
        threshold, each leaf's value and the baseline. A model with no trees
        has none.
    model_bytes_ : int
        The bytes of those numbers as stored, with each node's child indices
        and leaf flag.

    Notes
    -----
    The FLOP counts cover the trees: binning, boosting, the held-out
    scoring, and prediction with its leaf sums and link. The time features
    are computed by the caller, and not counted.
    """

    def __init__(
        self,
        *,
        learning_rate: float = 0.1,
        max_iter: int = 100,
        max_leaf_nodes: int | None = 31,
        max_depth: int | None = None,
        min_samples_leaf: int = 20,
        l2_regularization: float = 0.0,
        max_bins: int = 255,
        early_stopping: bool | str = False,
        validation_fraction: float = 0.2,
        validation_loss: str = "zero_one_loss",
        n_iter_no_change: int | None = None,
        tol: float = 1e-4,
        refit: bool = True,
        flops: Literal["approximate", "exact"] = "approximate",
        random_state: int | None = None,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.max_leaf_nodes = max_leaf_nodes
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.max_bins = max_bins
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.validation_loss = validation_loss
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.refit = refit
        self.flops = flops
        self.random_state = random_state

    def _model(self, n_iter: int) -> Any:
        from sklearn.ensemble import HistGradientBoostingClassifier as Boosted

        return Boosted(
            learning_rate=self.learning_rate,
            max_iter=n_iter,
            max_leaf_nodes=self.max_leaf_nodes,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            max_bins=self.max_bins,
            early_stopping=False,
            random_state=self.random_state,
        )

    def __getstate__(self) -> dict[str, Any]:
        """Pickle the model without the pending FLOP count.

        The count holds the call's inputs until it is read. Leaving it out
        keeps them out of the pickle, so ``state_bytes`` measures the model.
        """
        state = self.__dict__.copy()
        state.pop("_count", None)
        return state

    def _size(self) -> tuple[int, int]:
        if not hasattr(self, "_boosted"):
            raise AttributeError("parameters_ and model_bytes_ are set by fit")
        if self._boosted is None:
            return 0, 0
        return _tree_size.gbt_size(self._boosted)

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        phi: ArrayLike | None = None,
        classes: ArrayLike | None = None,
        steps: ArrayLike | None = None,
    ) -> HistGradientBoostingClassifier:
        """Boost trees on the samples, from scratch.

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
            The step of each sample, nondecreasing, used by
            ``early_stopping`` to hold out whole steps. By default each row
            is its own step.

        Returns
        -------
        HistGradientBoostingClassifier
            This model.
        """
        if self.flops not in ("approximate", "exact"):
            raise ValueError(
                f"flops must be 'approximate' or 'exact', not {self.flops!r}"
            )
        features = self._features(X, phi)
        n = features.shape[0]
        labels, self.classes_, order = check_batch_fit(n, y, classes, steps)
        if not np.isin(labels, self.classes_).all():
            raise ValueError("y holds a label that is not in classes")
        rule = self._rule()
        exact = self.flops == "exact"
        self._boosted: Any = None
        self._only: Any = None
        self.n_iter_ = 0
        self.n_updates_ = 0
        if n == 0:
            self._set_flops(lambda: 0.0, exact=True)
            return self
        # step: batch.hold_out
        held = (
            None
            if rule is None
            else hold_out(
                order,
                self.validation_fraction,
                rule,
                np.random.default_rng(self.random_state),
            )
        )
        if held is None:
            self._boosted, self._only = self._grow(features, labels, self.max_iter)
            self.n_iter_ = self.n_updates_ = self._iterations(self._boosted)
            fitted = self._boosted
            self._set_flops(lambda: _tree_flops.fit_flops(fitted), exact=False)
            return self
        # step: batch.choose_iterations
        search, _ = self._grow(features[~held], labels[~held], self.max_iter)
        chosen = (
            1
            if search is None
            else self._choose_iterations(
                search,
                features[held],
                labels[held],
                order[held],
                validation_loss=self.validation_loss,
                patience=self.n_iter_no_change,
                tol=self.tol,
            )
        )
        if not self.refit:
            # step: batch.keep_best
            # Boosting is deterministic, so a fit of the chosen count on the
            # kept steps is the search fit's first trees.
            self._boosted, self._only = self._grow(
                features[~held], labels[~held], chosen
            )
        else:
            # step: batch.iterate
            self._boosted, self._only = self._grow(features, labels, chosen)
        self.n_iter_ = self._iterations(self._boosted)
        self.n_updates_ = self._iterations(search) + self.n_iter_
        refit, held_X = self._boosted, features[held]

        def count() -> float:
            searched = _tree_flops.fit_flops(search) + _tree_flops.fit_flops(refit)
            if search is None:
                return searched
            return searched + _tree_flops.staged_scoring_flops(
                search, held_X, exact=exact
            )

        self._set_flops(count, exact=False)
        return self

    def _rule(self) -> str | None:
        """The early-stopping rule, or None, checking its settings."""
        rule = check_early_stopping(
            self.early_stopping,
            self.validation_fraction,
            self.validation_loss,
            self.refit,
        )
        patience = self.n_iter_no_change
        if (
            rule is not None
            and patience is not None
            and (
                isinstance(patience, bool)
                or not isinstance(patience, int)
                or patience < 1
            )
        ):
            raise ValueError(
                f"n_iter_no_change must be None or at least 1, not {patience!r}"
            )
        return rule

    def _grow(
        self, features: NDArray[np.float64], labels: NDArray[Any], n_iter: int
    ) -> tuple[Any, Any]:
        """Boost ``n_iter`` trees, or keep the label when there is only one.

        scikit-learn mislabels a one-class fit's probabilities, so one label
        grows no trees, and the model predicts it with probability 1.
        """
        seen = np.unique(labels)
        if seen.size == 1:
            return None, seen[0]
        return self._model(n_iter).fit(features, labels), None

    @staticmethod
    def _iterations(model: Any) -> int:
        return 0 if model is None else int(model.n_iter_)

    @staticmethod
    def _choose_iterations(
        search: Any,
        held_X: NDArray[np.float64],
        held_y: NDArray[Any],
        held_steps: NDArray[Any],
        *,
        validation_loss: str,
        patience: int | None = None,
        tol: float = 1e-4,
    ) -> int:
        """The iteration count with the least held-out loss.

        Each held-out step's mean ``validation_loss``, then their mean over
        steps: the prospective risk of the search fit with uniform weights.
        A held-out label the search never saw has probability 0. With
        ``patience``, the search ends after that many iterations in a row
        that do not score ``tol`` below the best so far, and the count is
        chosen among the iterations up to that end.
        """
        column = np.searchsorted(search.classes_, held_y)
        known = np.isin(held_y, search.classes_)
        column = np.where(known, column, -1)
        losses = []
        for proba in search.staged_predict_proba(held_X):
            with np.errstate(divide="ignore"):
                log_proba = np.log(proba)
            loss = validation_losses(log_proba, column, validation_loss)
            losses.append(float(step_means(held_steps, loss).mean()))
        if patience is not None:
            # As the MLP's epochs: an iteration that does not beat the best
            # by tol is stale, and patience stale iterations end the search.
            best, stale = np.inf, 0
            for i, loss in enumerate(losses):
                stale = 0 if loss <= best - tol else stale + 1
                best = min(best, loss)
                if stale >= patience:
                    losses = losses[: i + 1]
                    break
        # Ties go to the fewest iterations: argmin returns the first.
        return int(np.argmin(losses)) + 1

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
        if self._boosted is None:
            return self._constant_proba(n, self._only)
        exact = self.flops == "exact"
        boosted = self._boosted
        self._set_flops(
            lambda: _tree_flops.predict_flops(boosted, features, exact=exact),
            exact=exact,
        )
        known = boosted.predict_proba(features)
        proba = np.zeros((n, self.classes_.size))
        proba[:, np.searchsorted(self.classes_, boosted.classes_)] = known
        return proba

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

"""The context, training and prediction shared by the context learners.

A context learner predicts a query's label from the latest samples, its
context, as :class:`prolearn.nn.TorchTransformerClassifier` and
:class:`prolearn.nn.TorchGRUClassifier` do. They share how the context is
kept, how training pairs are drawn, the batch and online updates, the
held-out loss and the interface. Each subclass supplies its network.
"""

from __future__ import annotations

import copy
import importlib
import math
from pathlib import Path
from typing import Any, Protocol, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from prolearn._span import check_span
from prolearn._state import load_state, save_state
from prolearn._validation import check_validation_loss, validation_losses
from prolearn.nn._size import network_size


class _Weights(Protocol):
    def to_array(self) -> NDArray[np.float64]: ...


class _TimeFeatures(Protocol):
    def transform(self, t: ArrayLike) -> NDArray[np.float64]: ...


class _ContextClassifier:
    """The shared part of a learner that predicts queries from a context.

    A subclass sets the training parameters as attributes in its
    ``__init__``: ``context_length``, ``n_queries``, ``weights``,
    ``batch_size``, ``max_iter``, ``tol``, ``n_iter_no_change``,
    ``early_stopping``, ``validation_fraction``, ``validation_loss``,
    ``time_features``, ``random_state`` and ``device``. It
    supplies the network through :meth:`_check_params`, :meth:`_build`,
    :meth:`_make_optimizers`, :meth:`_sequences` and :meth:`_query_logits`.
    """

    # The most queries scored in one pass at prediction and in the held-out
    # loss.
    _predict_chunk = 1024

    context_length: int
    n_queries: int
    weights: _Weights | None
    time_features: _TimeFeatures | None
    batch_size: int
    max_iter: int
    tol: float
    n_iter_no_change: int
    min_iter: int
    early_stopping: bool
    validation_fraction: float
    validation_loss: str
    random_state: int | None
    device: str

    # The network, which each subclass supplies.

    def _check_params(self) -> None:
        """Refuse parameters the network cannot take."""

    def _build(self, torch: Any, n_features: int, n_classes: int) -> Any:
        """The network, a torch module, with its initial weights."""
        raise NotImplementedError

    def _make_optimizers(self, torch: Any) -> list[Any]:
        """The optimizers of the network's parameters."""
        raise NotImplementedError

    @property
    def device_(self) -> str:
        """The device the network runs on, set when the model is set up."""
        try:
            return self._device
        except AttributeError:
            raise AttributeError("device_ is set by fit or partial_fit") from None

    def _resolve_device(self, torch: Any) -> str:
        """The device ``device`` names: with ``"auto"``, CUDA, then MPS, then
        the CPU."""
        if self.device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            if torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        try:
            return str(torch.device(self.device))
        except RuntimeError as error:
            raise ValueError(
                f"device must be 'auto' or a torch device, not {self.device!r}"
            ) from error

    def _sequences(
        self,
        X: NDArray[np.float64],
        labels: NDArray[np.int64],
        steps: NDArray[np.int64],
        context_ends: NDArray[np.int64],
        queries: NDArray[np.int64],
    ) -> Any:
        """The network's inputs for contexts and their queries.

        ``context_ends[b]`` is one past the last row of context ``b``, which
        holds up to ``context_length`` rows before it. ``queries[b]`` are the
        rows that serve as its queries.
        """
        raise NotImplementedError

    def _query_logits(self, sequences: Any) -> Any:
        """The logits of each query, of shape (contexts, queries, classes)."""
        raise NotImplementedError

    def _see_steps(self, steps: NDArray[np.int64], *, restart: bool) -> None:
        """Take note of the steps a call trains on, before any set-up.

        ``restart`` is true when the call trains from new weights. The time
        features, copied afresh on a restart, are fit to the first and last
        step seen.
        """
        # step: batch_transformer.learn
        # step: online_transformer.learn
        if restart:
            self.time_features_ = copy.deepcopy(self.time_features)
            self._steps_seen = np.empty(0)
        if steps.size:
            seen = np.concatenate([self._steps_seen, steps.astype(np.float64)])
            self._steps_seen = np.array([seen.min(), seen.max()])
        fit = getattr(self.time_features_, "fit", None)
        if fit is not None and self._steps_seen.size:
            fit(self._steps_seen)

    def _phi(self, steps: NDArray[Any]) -> NDArray[np.float64]:
        """The time features of each step, with no columns without them."""
        if self.time_features_ is None:
            return np.empty((steps.size, 0))
        return np.asarray(self.time_features_.transform(steps), dtype=np.float64)

    def _n_time_features(self) -> int:
        """The number of time features each input carries."""
        # Features fit to the steps have no window before any steps, so their
        # width comes from n_features when they give it, and otherwise from a
        # copy fit to two steps.
        features = self.time_features_
        if features is None:
            return 0
        n_time = getattr(features, "n_features", None)
        if n_time is None:
            probe = features
            if not self._steps_seen.size and hasattr(features, "fit"):
                probe = copy.deepcopy(features)
                getattr(probe, "fit")(np.array([1.0, 2.0]))  # noqa: B009
            n_time = np.asarray(probe.transform(np.ones(1))).shape[1]
        return int(n_time)

    # Setting up.

    def _import_torch(self) -> Any:
        try:
            return importlib.import_module("torch")
        except ImportError as error:
            raise ImportError(
                f"{type(self).__name__} needs torch: pip install 'prolearn[torch]'"
            ) from error

    def save(self, path: str | Path) -> None:
        """Save the learned state in the folder ``path``, to resume from.

        The network's and the optimizers' ``state_dict`` go in ``torch.pt``, and
        the other learned attributes, such as the context, the scaler's
        moments and the random generator, in ``state.pkl``. The parameters
        are described, so :meth:`load` refuses a learner made with others.

        Parameters
        ----------
        path : str or Path
            The folder. It is created if missing.
        """
        save_state(self, path, ("_network", "_optimizers"))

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
        TorchTransformerClassifier or TorchGRUClassifier
            This learner.
        """

        def rebuild(state: dict[str, Any]) -> None:
            # The network's shape can depend on learned attributes, such as
            # the Transformer's fitted time features, so they come first.
            # load_state sets them all again after the torch state.
            vars(self).update(state)
            self._initialize(state["n_features_in_"], state["classes_"])

        # The device is this machine's, which rebuild picked, not the saved one.
        load_state(self, path, rebuild, device=lambda: self._device, keep=("_device",))
        return self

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

    def _initialize(self, n_features: int, classes: NDArray[Any]) -> None:
        torch = self._import_torch()
        self._check_params()
        if not 0 <= self.min_iter <= self.max_iter:
            raise ValueError(
                f"min_iter must be in 0..max_iter ({self.max_iter}), "
                f"not {self.min_iter}"
            )
        self._offset_weights()
        self._rng = np.random.default_rng(self.random_state)
        seed = int(self._rng.integers(2**63 - 1))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self._network = self._build(torch, n_features, classes.size)
        # The weights are drawn on the CPU and then moved, so a seed gives the
        # same initial weights on every device.
        self._device = self._resolve_device(torch)
        self._network.to(self._device)
        self._optimizers = self._make_optimizers(torch)
        self.classes_ = classes
        self.n_features_in_ = n_features
        self.n_updates_ = 0
        self.n_iter_ = 0
        self._count = 0
        self._mean = np.zeros(n_features)
        self._m2 = np.zeros(n_features)
        self._seen_step = -1
        self._remember(
            np.empty((0, n_features)),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )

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
        variance = self._m2 / self._count if self._count else np.ones(X.shape[1])
        scale = np.sqrt(variance)
        # A column with zero variance keeps a scale of 1, as in scikit-learn.
        scale[scale < 10 * np.finfo(np.float64).eps] = 1.0
        return (X - self._mean) / scale

    def _remember(
        self, X: NDArray[np.float64], labels: NDArray[np.int64], steps: NDArray[Any]
    ) -> None:
        # step: batch_transformer.infer
        # step: online_transformer.infer
        keep = slice(max(0, steps.size - self.context_length), steps.size)
        self.context_X_ = X[keep].copy()
        self.context_y_ = labels[keep].copy()
        self.context_t_ = np.asarray(steps)[keep].copy()

    def _check(
        self, X: ArrayLike, y: ArrayLike | None, t: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[Any] | None, NDArray[np.int64]]:
        inputs = np.asarray(X, dtype=np.float64)
        if inputs.ndim != 2:
            raise ValueError("X must be two-dimensional")
        steps = np.asarray(t)
        if steps.shape != (inputs.shape[0],):
            raise ValueError("t must have one step per row of X")
        labels = None
        if y is not None:
            labels = np.asarray(y)
            if labels.shape != (inputs.shape[0],):
                raise ValueError("y must have one label per row of X")
        return inputs, labels, steps.astype(np.int64)

    def _labels(self, labels: NDArray[Any]) -> NDArray[np.int64]:
        """Each label's index in ``classes_``, refusing unknown labels."""
        index = np.searchsorted(self.classes_, labels)
        if np.any(index >= self.classes_.size) or np.any(
            self.classes_[np.minimum(index, self.classes_.size - 1)] != labels
        ):
            raise ValueError("y has a label outside classes_")
        return index.astype(np.int64)

    def _offset_weights(self) -> NDArray[np.float64]:
        if self.weights is None:
            raise ValueError("weights must be given to train")
        return np.asarray(self.weights.to_array(), dtype=np.float64)

    def _draw_pairs(
        self,
        steps: NDArray[np.int64],
        end_steps: NDArray[np.int64],
        last_step: int,
    ) -> NDArray[np.int64]:
        """Draw ``n_queries`` query rows for each context end step.

        For the context that ends at step ``s``, each row at a step in
        ``s + 1`` to ``min(s + H, last_step)`` is drawn with probability
        proportional to the weight of its offset, so every sample at a step
        counts. Each context end must reach a row of positive weight.
        """
        w = self._offset_weights()
        queries = np.empty((end_steps.size, self.n_queries), dtype=np.int64)
        for b, end in enumerate(end_steps):
            lo, hi = self._reach(steps, int(end), last_step, w.size)
            p = w[steps[lo:hi] - end - 1]
            queries[b] = lo + self._rng.choice(
                hi - lo, size=self.n_queries, p=p / p.sum()
            )
        return queries

    @staticmethod
    def _reach(
        steps: NDArray[np.int64], end: int, last_step: int, horizon: int
    ) -> tuple[int, int]:
        """The rows at steps ``end + 1`` to ``min(end + horizon, last_step)``."""
        lo = int(np.searchsorted(steps, end, side="right"))
        hi = int(np.searchsorted(steps, min(end + horizon, last_step), side="right"))
        return lo, hi

    def _step(self, sequences: Any, targets: Any) -> float:
        torch = self._import_torch()
        self._network.train()
        for optimizer in self._optimizers:
            optimizer.zero_grad()
        logits = self._query_logits(sequences)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.to(logits.device).reshape(-1),
        )
        loss.backward()
        for optimizer in self._optimizers:
            optimizer.step()
        self.n_updates_ += 1
        return float(loss.detach())

    def _context_weights(
        self, steps: NDArray[np.int64], last_step: int
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Each context end step of the loss, and its pairs' total weight.

        The context ends are every step from the first with a full context
        to ``last_step - 1``, including steps with no samples. A context
        end's weight is the sum of ``w`` over the offsets of the rows it
        reaches, one term per row.
        """
        w = self._offset_weights()
        if steps.size < self.context_length:
            return np.empty(0, dtype=np.int64), np.empty(0)
        first = int(steps[self.context_length - 1])
        ends = np.arange(first, last_step, dtype=np.int64)
        totals = np.zeros(ends.size)
        for offset in range(1, w.size + 1):
            target = ends + offset
            count = np.searchsorted(steps, target, side="right") - np.searchsorted(
                steps, target, side="left"
            )
            totals += w[offset - 1] * np.where(target <= last_step, count, 0)
        return ends, totals

    def _epoch(
        self,
        X: NDArray[np.float64],
        labels: NDArray[np.int64],
        steps: NDArray[np.int64],
        last_step: int,
    ) -> float | None:
        """One epoch of minibatches, with pairs drawn by their weight in the loss.

        An epoch draws as many contexts as the loss has context ends, each
        with probability proportional to its pairs' total weight, and then
        ``n_queries`` queries for each by :meth:`_draw_pairs`. Each (context
        end, query) pair is then drawn with probability proportional to its
        weight in the loss. Returns the mean training loss, or None when no
        pair has positive weight.
        """
        torch = self._import_torch()
        ends, totals = self._context_weights(steps, last_step)
        positive = totals > 0
        ends, totals = ends[positive], totals[positive]
        if ends.size == 0:
            return None
        drawn = ends[
            self._rng.choice(ends.size, size=ends.size, p=totals / totals.sum())
        ]
        total, count = 0.0, 0
        for start in range(0, drawn.size, self.batch_size):
            batch = drawn[start : start + self.batch_size]
            queries = self._draw_pairs(steps, batch, last_step)
            rows = np.searchsorted(steps, batch, side="right")
            sequences = self._sequences(X, labels, steps, rows, queries)
            loss = self._step(sequences, torch.from_numpy(labels[queries]))
            total += loss * queries.size
            count += queries.size
        return total / count if count else None

    # Training.

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        t: ArrayLike,
        span: tuple[int, int] | None = None,
        classes: ArrayLike | None = None,
    ) -> Self:
        """Train from new weights on samples and their steps.

        Each epoch draws as many contexts as there are context ends, in
        minibatches of ``batch_size`` contexts, each with ``n_queries``
        queries. Each (context end, query) pair is drawn with probability
        proportional to its weight in the loss: the weight of its offset,
        with every sample of a step a query, and every step a context end.
        Training stops as :class:`prolearn.nn.TorchMLPClassifier` stops, by
        the training loss or, with ``early_stopping``, by prospective risk on
        the latest steps. The latest ``context_length`` samples become the
        context for :meth:`predict`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs, ordered by step.
        y : array-like of shape (n_samples,)
            The labels.
        t : array-like of shape (n_samples,)
            The step of each sample, nondecreasing.
        span : tuple of (int, int), optional
            The first and last step the learner has seen, whether or not they
            hold samples. It must cover ``t``. Time features that fit a window
            fit it to this span. By default, the first and last of ``t``.
        classes : array-like of shape (n_classes,), optional
            Every label. By default, the labels in ``y``.

        Returns
        -------
        self : object
            This model.
        """
        inputs, labels, steps = self._check(X, y, t)
        assert labels is not None
        if np.any(np.diff(steps) < 0):
            raise ValueError("t must never decrease")
        if classes is None:
            if labels.size == 0:
                raise ValueError("classes must be given when y is empty")
            classes = labels
        seen = steps if span is None else check_span(span, steps).astype(np.int64)
        self._see_steps(seen, restart=True)
        self._initialize(inputs.shape[1], np.unique(classes))
        index = self._labels(labels)
        if self.early_stopping and not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must lie strictly between 0 and 1")
        if self.early_stopping:
            check_validation_loss(self.validation_loss)
        self._update_scaler(inputs)
        self._remember(inputs, index, steps)
        if steps.size <= self.context_length:
            return self
        last = int(steps[-1])
        distinct = np.unique(steps)
        r = math.ceil(self.validation_fraction * distinct.size)
        train_last = int(distinct[-r - 1]) if distinct.size > r else 0
        trainable = np.searchsorted(steps, train_last, side="right")
        # step: batch_transformer.learn
        if not self.early_stopping or trainable <= self.context_length:
            self._fit_to_plateau(inputs, index, steps, last)
            return self
        search = self._choose_epochs(inputs, index, steps, train_last)
        if search is None:
            self._fit_to_plateau(inputs, index, steps, last)
            return self
        chosen, searched = search
        self._initialize(inputs.shape[1], self.classes_)
        self._update_scaler(inputs)
        self._remember(inputs, index, steps)
        for _ in range(chosen):
            self._epoch(inputs, index, steps, last)
        self.n_iter_ = chosen
        self.n_updates_ += searched
        return self

    def _fit_to_plateau(
        self,
        X: NDArray[np.float64],
        labels: NDArray[np.int64],
        steps: NDArray[np.int64],
        last_step: int,
    ) -> None:
        best, stale = np.inf, 0
        while self.n_iter_ < self.max_iter and stale < self.n_iter_no_change:
            loss = self._epoch(X, labels, steps, last_step)
            if loss is None:
                return
            self.n_iter_ += 1
            stale = 0 if loss <= best - self.tol else stale + 1
            best = min(best, loss)

    def _choose_epochs(
        self,
        X: NDArray[np.float64],
        labels: NDArray[np.int64],
        steps: NDArray[np.int64],
        train_last: int,
    ) -> tuple[int, int] | None:
        """Train on the earlier steps, and score the held-out steps each epoch.

        Returns the epoch count with the least held-out loss, and the number
        of gradient steps the search took. Returns None, before any training,
        when no held-out sample lies within the horizon with positive weight.
        """
        end = int(np.searchsorted(steps, train_last, side="right"))
        held = np.arange(end, steps.size)
        offsets = steps[held] - train_last
        w = self._offset_weights()
        within = offsets <= w.size
        held, offsets = held[within], offsets[within]
        if held.size == 0 or w[offsets - 1].sum() <= 0:
            return None
        # The search's scaler sees the training steps alone, once each.
        self._count = 0
        self._mean = np.zeros(X.shape[1])
        self._m2 = np.zeros(X.shape[1])
        self._update_scaler(X[:end])
        best, stale, chosen = np.inf, 0, 1
        while self.n_iter_ < self.max_iter and stale < self.n_iter_no_change:
            if self._epoch(X[:end], labels[:end], steps[:end], train_last) is None:
                break
            self.n_iter_ += 1
            losses = self._held_out_losses(X, labels, steps, end, held)
            _, position = np.unique(offsets, return_inverse=True)
            per_step = np.bincount(position, weights=losses) / np.bincount(position)
            weight = w[np.unique(offsets) - 1]
            loss = float(per_step @ weight / weight.sum())
            # Epochs before min_iter can be neither chosen nor stale.
            if self.n_iter_ < self.min_iter:
                continue
            stale = 0 if loss <= best - self.tol else stale + 1
            if loss < best:
                best, chosen = loss, self.n_iter_
        return chosen, self.n_updates_

    def _held_out_losses(
        self,
        X: NDArray[np.float64],
        labels: NDArray[np.int64],
        steps: NDArray[np.int64],
        end: int,
        held: NDArray[np.int64],
    ) -> NDArray[np.float64]:
        """Each held-out row's ``validation_loss``, as a float64 array."""
        torch = self._import_torch()
        self._network.eval()
        with torch.no_grad():
            logits = self._held_out_logits(X, labels, steps, end, held)
            log_proba = torch.log_softmax(logits.cpu().double(), dim=1).numpy()
        return validation_losses(log_proba, labels[held], self.validation_loss)

    def _held_out_logits(
        self,
        X: NDArray[np.float64],
        labels: NDArray[np.int64],
        steps: NDArray[np.int64],
        end: int,
        held: NDArray[np.int64],
    ) -> Any:
        """Each held-out row's logits, against the context that ends at ``end``.

        Returns a tensor of shape (held rows, classes). Queries go in chunks
        of ``_predict_chunk``, and each chunk builds the context again.
        """
        torch = self._import_torch()
        out = []
        for start in range(0, held.size, self._predict_chunk):
            rows = held[None, start : start + self._predict_chunk]
            sequences = self._sequences(X, labels, steps, np.array([end]), rows)
            out.append(self._query_logits(sequences)[0])
        return torch.cat(out)

    def partial_fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        t: ArrayLike,
        classes: ArrayLike | None = None,
    ) -> Self:
        """Take one gradient step, with the latest samples as queries.

        The samples given are the online learner's buffer. Each of the latest
        ``n_queries`` samples is a query, with a context of the
        ``context_length`` samples that end an offset before it, drawn from
        ``weights`` among the offsets the buffer holds. A query with no full
        context is left out, and with none left the call takes no step. The
        latest ``context_length`` samples become the context for
        :meth:`predict`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs, ordered by step.
        y : array-like of shape (n_samples,)
            The labels.
        t : array-like of shape (n_samples,)
            The step of each sample, nondecreasing.
        classes : array-like of shape (n_classes,), optional
            Every label. Required on the first call.

        Returns
        -------
        self : object
            This model.
        """
        torch = self._import_torch()
        inputs, labels, steps = self._check(X, y, t)
        assert labels is not None
        if np.any(np.diff(steps) < 0):
            raise ValueError("t must never decrease")
        first = not hasattr(self, "classes_")
        if first:
            if classes is None:
                raise ValueError("classes must be given on the first call")
            self._see_steps(steps, restart=True)
            self._initialize(inputs.shape[1], np.unique(classes))
        if inputs.shape[1] != self.n_features_in_:
            raise ValueError(f"X must have {self.n_features_in_} columns")
        index = self._labels(labels)
        # Only a call that passes its checks moves the steps seen.
        if not first:
            self._see_steps(steps, restart=False)
        # The buffers of successive calls overlap, so only samples at steps
        # not seen before update the running moments.
        new = steps > self._seen_step
        self._update_scaler(inputs[new])
        if steps.size:
            self._seen_step = max(self._seen_step, int(steps[-1]))
        self._remember(inputs, index, steps)
        if steps.size <= self.context_length:
            return self
        # step: online_transformer.learn
        w = self._offset_weights()
        query_rows: list[int] = []
        context_ends: list[int] = []
        for row in self._online_query_rows(steps):
            s = int(steps[row])
            offsets = np.arange(1, w.size + 1)
            ends = np.searchsorted(steps, s - offsets, side="right")
            usable = (ends >= self.context_length) & (w > 0)
            if not usable.any():
                continue
            p = w[usable] / w[usable].sum()
            pick = self._rng.choice(usable.sum(), p=p)
            query_rows.append(row)
            context_ends.append(int(ends[usable][pick]))
        if not query_rows:
            return self
        queries = np.asarray(query_rows, dtype=np.int64)[:, None]
        sequences = self._sequences(
            inputs, index, steps, np.asarray(context_ends, dtype=np.int64), queries
        )
        self._step(sequences, torch.from_numpy(index[queries]))
        return self

    def update_context(self, X: ArrayLike, y: ArrayLike, *, t: ArrayLike) -> Self:
        """Add samples to the context, with no change to the parameters.

        The samples join the end of the context, which then keeps its latest
        ``context_length`` samples. The weights and the input scaler stay as
        they are, so a model trained by :meth:`fit` keeps its fitted state
        between refits while its predictions read the latest samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs, ordered by step.
        y : array-like of shape (n_samples,)
            The labels.
        t : array-like of shape (n_samples,)
            The step of each sample, nondecreasing, and no earlier than the
            context's latest step.

        Returns
        -------
        self : object
            This model.
        """
        if not hasattr(self, "classes_"):
            raise RuntimeError("call fit or partial_fit before update_context")
        inputs, labels, steps = self._check(X, y, t)
        assert labels is not None
        if inputs.shape[1] != self.n_features_in_:
            raise ValueError(f"X must have {self.n_features_in_} columns")
        if np.any(np.diff(steps) < 0) or (
            steps.size and self.context_t_.size and steps[0] < self.context_t_[-1]
        ):
            raise ValueError("t must never decrease, nor precede the context")
        index = self._labels(labels)
        # step: batch_transformer.infer
        self._remember(
            np.concatenate([self.context_X_, inputs]),
            np.concatenate([self.context_y_, index]),
            np.concatenate([self.context_t_, steps]),
        )
        return self

    def _online_query_rows(self, steps: NDArray[np.int64]) -> range:
        """The rows of the buffer that serve as queries: the latest ones."""
        return range(max(0, steps.size - self.n_queries), steps.size)

    # Predicting.

    def predict_proba(self, X: ArrayLike, *, t: ArrayLike) -> NDArray[np.float64]:
        """Return each query's predicted probability of each class.

        Each row of ``X`` is a query at its step in ``t``, against the
        context: the latest ``context_length`` samples of the last training
        call and of any :meth:`update_context` calls since.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The queries' inputs.
        t : array-like of shape (n_samples,)
            The queries' steps.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            The probabilities, in the order of ``classes_``.
        """
        torch = self._import_torch()
        if not hasattr(self, "classes_"):
            raise RuntimeError("call fit or partial_fit before predicting")
        inputs, _, steps = self._check(X, None, t)
        n_context = self.context_t_.size
        known_X = np.concatenate([self.context_X_, inputs])
        known_y = np.concatenate(
            [self.context_y_, np.zeros(steps.size, dtype=np.int64)]
        )
        known_t = np.concatenate([self.context_t_, steps])
        self._network.eval()
        out = []
        with torch.no_grad():
            for start in range(0, steps.size, self._predict_chunk):
                rows = n_context + np.arange(
                    start, min(start + self._predict_chunk, steps.size)
                )
                sequences = self._sequences(
                    known_X, known_y, known_t, np.array([n_context]), rows[None]
                )
                logits = self._query_logits(sequences)[0]
                out.append(torch.softmax(logits.cpu().double(), dim=-1).numpy())
        if not out:
            return np.empty((0, self.classes_.size))
        return np.concatenate(out)

    def predict(self, X: ArrayLike, *, t: ArrayLike) -> NDArray[Any]:
        """Return each query's most probable class.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The queries' inputs.
        t : array-like of shape (n_samples,)
            The queries' steps.

        Returns
        -------
        ndarray of shape (n_samples,)
            The predicted labels.
        """
        # step: batch_transformer.predict
        # step: online_transformer.predict
        proba = self.predict_proba(X, t=t)
        return self.classes_[np.argmax(proba, axis=1)]

"""A GRU that predicts a query's label from a context of samples."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from prolearn.nn._context import _ContextClassifier, _Weights

# The width of the offset embedding and of the head's hidden layer.
_OFFSET_WIDTH = 64
_HEAD_WIDTH = 64
_WEIGHT_DECAY = 0.01


class TorchGRUClassifier(_ContextClassifier):
    """A GRU that predicts each query from a context of samples.

    The context is the latest ``context_length`` samples of the last training
    call, and of any :meth:`update_context` calls since then. The GRU reads
    it oldest first, one sample at a time, as its standardized input and its
    one-hot label. It never sees a step. A query at step ``s`` sits
    ``s - r`` steps after the step ``r`` of the context's latest sample, or
    after step 0 when the context is empty. A head with one hidden layer and
    a ReLU joins the GRU's final state, the query's input and a learned
    embedding of that offset, one for each offset from 1 to the horizon of
    ``weights``. An offset past the horizon takes the horizon's embedding.
    The GRU runs once per context, and every query on that context reuses its
    final state.

    Training is that of :class:`prolearn.nn.TorchTransformerClassifier`.
    Training pairs a context that ends at some step with a later sample as
    its query. The offset from the context's end to the query is drawn from
    ``weights``, among the offsets the samples hold, so training weights
    offsets as the evaluation does. A pair needs a full context, so with
    ``context_length`` samples or fewer the model keeps its initial weights.
    AdamW trains every parameter, with weight decay 0.01 and no schedule.

    Parameters
    ----------
    hidden_size : int, default=64
        The width of the GRU's state.
    num_layers : int, default=2
        The number of stacked GRU layers.
    context_length : int, default=64
        The number of samples a context holds.
    n_queries : int, default=8
        The queries per context in :meth:`fit`, and the latest samples that
        serve as queries in :meth:`partial_fit`.
    weights : object, optional
        The weights over offsets, such as :class:`prolearn.weights.UniformWeights`,
        from which each training query's offset is drawn. Their horizon sets
        the offsets the head embeds. Required to train.
    learning_rate : float, default=0.001
        AdamW's rate.
    batch_size : int, default=32
        The contexts per minibatch in :meth:`fit`.
    max_iter : int, default=100
        The most epochs :meth:`fit` takes.
    tol : float, default=1e-4
        The least fall in a loss, below the best so far, that counts as an
        improvement in :meth:`fit`.
    n_iter_no_change : int, default=10
        :meth:`fit` stops after this many epochs in a row without an
        improvement.
    early_stopping : bool, default=False
        Stop :meth:`fit` by prospective risk on the latest steps, not by the
        training loss, as :class:`prolearn.nn.TorchTransformerClassifier`
        stops.
    validation_fraction : float, default=0.2
        The share of steps held out when ``early_stopping`` is set.
    validation_loss : {"zero_one_loss", "log_loss"}, default="zero_one_loss"
        The loss ``early_stopping`` scores on the held-out samples, as in
        :class:`prolearn.nn.TorchTransformerClassifier`.
    random_state : int or None, default=None
        Seeds the initial weights and the drawn pairs. With an integer seed,
        each call to :meth:`fit` starts from the same initial weights.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        The class labels.
    n_updates_ : int
        The number of gradient steps since the model was last set up.
    n_iter_ : int
        The number of epochs of the last call to :meth:`fit`: with
        ``early_stopping``, the epochs of its final refit.
    parameters_ : int
        The network's weights, the numbers prediction reads.
    model_bytes_ : int
        The bytes of the network's ``state_dict`` as stored, without the
        optimizer's state, the context or the scaler.
    """

    def __init__(
        self,
        hidden_size: int = 64,
        num_layers: int = 2,
        *,
        context_length: int = 64,
        n_queries: int = 8,
        weights: _Weights | None = None,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        max_iter: int = 100,
        tol: float = 1e-4,
        n_iter_no_change: int = 10,
        early_stopping: bool = False,
        validation_fraction: float = 0.2,
        validation_loss: str = "zero_one_loss",
        random_state: int | None = None,
    ) -> None:
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.context_length = context_length
        self.n_queries = n_queries
        self.weights = weights
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.tol = tol
        self.n_iter_no_change = n_iter_no_change
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.validation_loss = validation_loss
        self.random_state = random_state

    # The GRU's prediction reads each context once, so every query on a
    # context is scored in one pass.
    _predict_chunk = 2**31 - 1

    # The network.

    def _check_params(self) -> None:
        if self.hidden_size < 1:
            raise ValueError("hidden_size must be at least 1")
        if self.num_layers < 1:
            raise ValueError("num_layers must be at least 1")

    def _build(self, torch: Any, n_features: int, n_classes: int) -> Any:
        """The GRU, the offset embedding and the head, at torch's initial weights."""
        nn = torch.nn
        horizon = self._offset_weights().size
        return nn.ModuleDict(
            {
                "gru": nn.GRU(
                    n_features + n_classes,
                    self.hidden_size,
                    self.num_layers,
                    batch_first=True,
                ),
                "offsets": nn.Embedding(horizon, _OFFSET_WIDTH),
                "head": nn.Sequential(
                    nn.Linear(
                        self.hidden_size + n_features + _OFFSET_WIDTH, _HEAD_WIDTH
                    ),
                    nn.ReLU(),
                    nn.Linear(_HEAD_WIDTH, n_classes),
                ),
            }
        )

    def _make_optimizers(self, torch: Any) -> list[Any]:
        return [
            torch.optim.AdamW(
                self._network.parameters(),
                lr=self.learning_rate,
                weight_decay=_WEIGHT_DECAY,
            )
        ]

    def _sequences(
        self,
        X: NDArray[np.float64],
        labels: NDArray[np.int64],
        steps: NDArray[np.int64],
        context_ends: NDArray[np.int64],
        queries: NDArray[np.int64],
    ) -> tuple[Any, Any, Any]:
        """Tensors for contexts and their queries.

        Every context holds the same number of samples: up to
        ``context_length`` rows before its end. Each query's offset counts
        from the step of its context's latest sample, or from step 0 for an
        empty context, and is clipped to the horizon.
        """
        torch = self._import_torch()
        lengths = np.minimum(context_ends, self.context_length)
        length = int(lengths[0]) if lengths.size else 0
        if np.any(lengths != length):
            raise ValueError("every context must hold the same number of samples")
        rows = context_ends[:, None] - length + np.arange(length)
        scaled = self._scaled(X)
        one_hot = np.eye(self.classes_.size)[labels[rows]]
        context = np.concatenate([scaled[rows], one_hot], axis=2)
        latest = (
            steps[context_ends - 1] if length else np.zeros(context_ends.size, np.int64)
        )
        offsets = steps[queries] - latest[:, None]
        if np.any(offsets < 1):
            raise ValueError("each query must come after the context's latest step")
        horizon = self._offset_weights().size
        return (
            torch.from_numpy(context.astype(np.float32)),
            torch.from_numpy(scaled[queries].astype(np.float32)),
            torch.from_numpy(np.minimum(offsets, horizon).astype(np.int64) - 1),
        )

    def _query_logits(self, sequences: tuple[Any, Any, Any]) -> Any:
        torch = self._import_torch()
        context, queries, offsets = sequences
        network = self._network
        n_contexts, n_queries, _ = queries.shape
        if context.shape[1]:
            # One GRU pass per context, its final state shared by its queries.
            _, final = network["gru"](context)
            state = final[-1]
        else:
            state = torch.zeros(n_contexts, self.hidden_size)
        joined = torch.cat(
            [
                state[:, None].expand(n_contexts, n_queries, self.hidden_size),
                queries,
                network["offsets"](offsets),
            ],
            dim=-1,
        )
        return network["head"](joined)

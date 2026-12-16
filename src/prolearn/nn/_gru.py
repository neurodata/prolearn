"""A GRU that predicts a query's label from a context of samples."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from prolearn.nn._context import _ContextClassifier, _TimeFeatures, _Weights
from prolearn.nn._optim import make_optimizer

_SOLVERS = ("adamw", "sgd", "adagrad")


class TorchGRUClassifier(_ContextClassifier):
    """A GRU that predicts each query from a context of samples.

    The context is the latest ``context_length`` samples of the last training
    call, and of any :meth:`update_context` calls since then. The GRU reads
    it oldest first, one sample at a time, as its standardized input and its
    one-hot label. Without ``time_features`` it never sees a step. With them,
    each context sample's input carries the features of its step, and so
    does each query's input in the head. A query at step ``s`` sits
    ``s - r`` steps after the step ``r`` of the context's latest sample, or
    after step 0 when the context is empty. A head with one hidden layer and
    a ReLU joins the GRU's final state, the query's input and a learned
    embedding of that offset, one for each offset from 1 to the horizon of
    ``weights``. An offset past the horizon takes the horizon's embedding.
    The GRU runs once per context, and every query on that context reuses its
    final state.

    With ``rollout``, the head reads no offset embedding. The GRU instead
    ticks on from its final state through the steps up to the query's step,
    one tick per step, each on an empty input of zeros. A context sample's
    input holds a one-hot label, so it is never all zeros. The head joins
    the state at the query's step and the query's input. One roll forward
    per context, to its farthest query, serves every query on it. The roll
    forward counts steps, so it assumes one sample per step.

    Training is that of :class:`prolearn.nn.TorchTransformerClassifier`.
    Training pairs a context that ends at some step with a later sample as
    its query. The offset from the context's end to the query is drawn from
    ``weights``, among the offsets the samples hold, so training weights
    offsets as the evaluation does. A pair needs a full context, so with
    ``context_length`` samples or fewer the model keeps its initial weights.
    One optimizer, named by ``solver``, trains every parameter at
    ``learning_rate`` with ``weight_decay`` and no schedule.

    Parameters
    ----------
    hidden_size : int, default=64
        The width of the GRU's state.
    num_layers : int, default=2
        The number of stacked GRU layers.
    offset_width : int, default=64
        The width of the offset embedding.
    head_width : int, default=64
        The width of the head's hidden layer.
    rollout : bool, default=False
        Reach each query by ticking the GRU forward on empty inputs to its
        step, in place of the offset embedding. It takes no
        ``time_features``, and ``offset_width`` goes unused.
    context_length : int, default=64
        The number of samples a context holds.
    n_queries : int, default=8
        The queries per context in :meth:`fit`, and the latest samples that
        serve as queries in :meth:`partial_fit`.
    weights : object, optional
        The weights over offsets, such as :class:`prolearn.weights.UniformWeights`,
        from which each training query's offset is drawn. Their horizon sets
        the offsets the head embeds. Required to train.
    time_features : object, optional
        A transformer whose ``transform(t)`` returns the features of each
        step, such as :class:`prolearn.preprocessing.SinusoidalTimeFeatures`.
        They join each context sample's input and each query's input,
        unscaled, as in :class:`prolearn.nn.TorchTransformerClassifier`,
        which fits its copy, ``time_features_``, the same way.
    solver : {"adamw", "sgd", "adagrad"}, default="adamw"
        The optimizer: PyTorch's ``AdamW``, SGD with Nesterov momentum 0.9,
        or ``Adagrad``, as :class:`prolearn.nn.TorchMLPClassifier` sets them.
    learning_rate : float, default=0.001
        The optimizer's rate.
    weight_decay : float, default=0.01
        The optimizer's weight decay.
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
    min_iter : int, default=0
        Under ``early_stopping``, :meth:`fit` chooses no fewer epochs than
        this, and the epochs before it do not count against
        ``n_iter_no_change``. It must not exceed ``max_iter``.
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
    device : str, default="auto"
        The torch device the network trains and predicts on, such as
        ``"cpu"``, ``"cuda"`` or ``"mps"``. ``"auto"`` takes CUDA when it is
        available, then MPS, then the CPU. The initial weights are drawn on
        the CPU, so a seed gives the same ones on every device.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        The class labels.
    device_ : str
        The device the network runs on, set when the model is set up.
    n_updates_ : int
        The number of gradient steps since the model was last set up.
    n_iter_ : int
        The number of epochs of the last call to :meth:`fit`: with
        ``early_stopping``, the epochs of its final refit.
    time_features_ : object or None
        The fitted copy of ``time_features`` that computes the features.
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
        offset_width: int = 64,
        head_width: int = 64,
        rollout: bool = False,
        context_length: int = 64,
        n_queries: int = 8,
        weights: _Weights | None = None,
        time_features: _TimeFeatures | None = None,
        solver: str = "adamw",
        learning_rate: float = 0.001,
        weight_decay: float = 0.01,
        batch_size: int = 32,
        max_iter: int = 100,
        tol: float = 1e-4,
        n_iter_no_change: int = 10,
        min_iter: int = 0,
        early_stopping: bool = False,
        validation_fraction: float = 0.2,
        validation_loss: str = "zero_one_loss",
        random_state: int | None = None,
        device: str = "auto",
    ) -> None:
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.offset_width = offset_width
        self.head_width = head_width
        self.rollout = rollout
        self.context_length = context_length
        self.n_queries = n_queries
        self.weights = weights
        self.time_features = time_features
        self.solver = solver
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.tol = tol
        self.n_iter_no_change = n_iter_no_change
        self.min_iter = min_iter
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.validation_loss = validation_loss
        self.random_state = random_state
        self.device = device

    # The network.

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
        TorchGRUClassifier
            This learner.

        Raises
        ------
        ValueError
            If a rollout GRU was saved with the empty flag, an input
            coordinate that this version no longer reads.
        """
        try:
            return super().load(path)
        except RuntimeError as error:
            if not self.rollout or "weight_ih_l0" not in str(error):
                raise
            raise ValueError(
                f"{path} holds a rollout GRU saved with the empty flag, which "
                "this version dropped. Train it again."
            ) from error

    def _check_params(self) -> None:
        if self.hidden_size < 1:
            raise ValueError("hidden_size must be at least 1")
        if self.num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if self.offset_width < 1:
            raise ValueError("offset_width must be at least 1")
        if self.head_width < 1:
            raise ValueError("head_width must be at least 1")
        if self.solver not in _SOLVERS:
            raise ValueError(
                f"solver must be one of {', '.join(map(repr, _SOLVERS))}, "
                f"not {self.solver!r}"
            )
        if not self.weight_decay >= 0:
            raise ValueError("weight_decay must be at least 0")
        if self.rollout and self.time_features is not None:
            raise ValueError("rollout takes no time_features")

    def _build(self, torch: Any, n_features: int, n_classes: int) -> Any:
        """The GRU, the offset embedding and the head, at torch's initial weights.

        With ``rollout``, there is no offset embedding.
        """
        nn = torch.nn
        horizon = self._offset_weights().size
        n_inputs = n_features + self._n_time_features()
        offset_width = 0 if self.rollout else self.offset_width
        modules = {
            "gru": nn.GRU(
                n_inputs + n_classes,
                self.hidden_size,
                self.num_layers,
                batch_first=True,
            ),
            "head": nn.Sequential(
                nn.Linear(self.hidden_size + n_inputs + offset_width, self.head_width),
                nn.ReLU(),
                nn.Linear(self.head_width, n_classes),
            ),
        }
        if not self.rollout:
            modules["offsets"] = nn.Embedding(horizon, self.offset_width)
        return nn.ModuleDict(modules)

    def _make_optimizers(self, torch: Any) -> list[Any]:
        return [
            make_optimizer(
                torch,
                self.solver,
                self._network.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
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
        empty context, and is clipped to the horizon. Each input carries the
        time features of its step.
        """
        torch = self._import_torch()
        lengths = np.minimum(context_ends, self.context_length)
        length = int(lengths[0]) if lengths.size else 0
        if np.any(lengths != length):
            raise ValueError("every context must hold the same number of samples")
        rows = context_ends[:, None] - length + np.arange(length)
        # step: batch_transformer.learn
        # step: batch_transformer.decide
        # step: online_transformer.learn
        # step: online_transformer.decide
        scaled = self._scaled(X)
        n_contexts, n_queries = queries.shape
        phi_query = self._phi(steps[queries.ravel()]).reshape(n_contexts, n_queries, -1)
        n_time = phi_query.shape[2]
        # A time-feature transformer may refuse zero steps.
        phi_context = (
            self._phi(steps[rows.ravel()]).reshape(n_contexts, length, n_time)
            if rows.size
            else np.empty((n_contexts, length, n_time))
        )
        one_hot = np.eye(self.classes_.size)[labels[rows]]
        # step: batch_transformer.perceive
        # step: online_transformer.perceive
        # step: stepwise_gru.perceive
        context = np.concatenate([scaled[rows], phi_context, one_hot], axis=2)
        query = np.concatenate([scaled[queries], phi_query], axis=2)
        latest = (
            steps[context_ends - 1] if length else np.zeros(context_ends.size, np.int64)
        )
        offsets = steps[queries] - latest[:, None]
        if np.any(offsets < 1):
            raise ValueError("each query must come after the context's latest step")
        if not self.rollout:
            offsets = np.minimum(offsets, self._offset_weights().size)
        return (
            torch.from_numpy(context.astype(np.float32)).to(self._device),
            torch.from_numpy(query.astype(np.float32)).to(self._device),
            torch.from_numpy(offsets.astype(np.int64) - 1).to(self._device),
        )

    def _query_logits(self, sequences: tuple[Any, Any, Any]) -> Any:
        torch = self._import_torch()
        context, queries, offsets = sequences
        network = self._network
        n_contexts, n_queries, _ = queries.shape
        if self.rollout:
            return self._rollout_logits(torch, context, queries, offsets)
        if context.shape[1]:
            # One GRU pass per context, its final state shared by its queries.
            _, final = network["gru"](context)
            state = final[-1]
        else:
            state = torch.zeros(n_contexts, self.hidden_size, device=queries.device)
        joined = torch.cat(
            [
                state[:, None].expand(n_contexts, n_queries, self.hidden_size),
                queries,
                network["offsets"](offsets),
            ],
            dim=-1,
        )
        return network["head"](joined)

    def _rollout_logits(
        self, torch: Any, context: Any, queries: Any, offsets: Any
    ) -> Any:
        """The logits of each query, from the state the roll forward reaches."""
        network = self._network
        n_contexts = queries.shape[0]
        # step: batch_transformer.think
        # step: online_transformer.think
        # step: stepwise_gru.recur
        final = network["gru"](context)[1] if context.shape[1] else None
        # step: stepwise_gru.roll
        n_ticks = int(offsets.max()) + 1
        empty = torch.zeros(
            n_contexts, n_ticks, network["gru"].input_size, device=queries.device
        )
        states = network["gru"](empty, final)[0]
        # step: batch_transformer.decide
        # step: online_transformer.decide
        # step: stepwise_gru.read
        reached = torch.gather(
            states,
            1,
            offsets[:, :, None].expand(-1, -1, self.hidden_size),
        )
        return network["head"](torch.cat([reached, queries], dim=-1))

"""A Transformer that predicts a query's label from a context of samples."""

from __future__ import annotations

import math
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from prolearn.nn._context import _ContextClassifier, _Weights

# nanochat's rates (karpathy/nanochat, nanochat/gpt.py), each scaled by
# ``learning_rate_scale``. The AdamW rates for the embeddings and the head are
# also scaled by (d_model / 768) ** -0.5, as nanochat scales them.
_MATRIX_RATE = 0.02
_HEAD_RATE = 0.004
_EMBEDDING_RATE = 0.2
_SCALAR_RATE = 0.5
_LOGIT_CAP = 15.0
_QK_SCALE = 1.2


class _TimeFeatures(Protocol):
    def transform(self, t: ArrayLike) -> NDArray[np.float64]: ...


def _network(
    torch: Any,
    n_inputs: int,
    n_classes: int,
    d_model: int,
    num_layers: int,
    dim_feedforward: int,
) -> Any:
    """Build the network's layers, with weights set as nanochat sets them.

    The layers are standard torch modules in a ``ModuleDict``, so the model
    pickles. :func:`_forward` runs them.
    """
    nn = torch.nn

    def linear(fan_in: int, fan_out: int) -> Any:
        return nn.Linear(fan_in, fan_out, bias=False)

    blocks = nn.ModuleList(
        nn.ModuleDict(
            {
                "q": linear(d_model, d_model),
                "k": linear(d_model, d_model),
                "v": linear(d_model, d_model),
                "attention_out": linear(d_model, d_model),
                "fc": linear(d_model, dim_feedforward),
                "mlp_out": linear(dim_feedforward, d_model),
            }
        )
        for _ in range(num_layers)
    )
    network = nn.ModuleDict(
        {
            "inputs": linear(n_inputs, d_model),
            # One row per class, and a last row that stands for a query's
            # unknown label.
            "labels": nn.Embedding(n_classes + 1, d_model),
            "blocks": blocks,
            "head": linear(d_model, n_classes),
            "scales": nn.ParameterDict(
                {
                    "residual": nn.Parameter(torch.ones(num_layers)),
                    "input": nn.Parameter(torch.zeros(num_layers)),
                }
            ),
        }
    )
    with torch.no_grad():
        nn.init.normal_(network["inputs"].weight, std=0.8)
        nn.init.normal_(network["labels"].weight, std=0.8)
        nn.init.normal_(network["head"].weight, std=0.001)
        bound = math.sqrt(3.0 / d_model)
        for block in blocks:
            for name in ("q", "k", "v"):
                nn.init.uniform_(block[name].weight, -bound, bound)
            nn.init.uniform_(block["fc"].weight, -0.4 * bound, 0.4 * bound)
            # Each block starts as the identity.
            nn.init.zeros_(block["attention_out"].weight)
            nn.init.zeros_(block["mlp_out"].weight)
        for i in range(num_layers):
            share = i / max(num_layers - 1, 1)
            network["scales"]["residual"][i] = 1.15 - 0.10 * share
            network["scales"]["input"][i] = 0.20 - 0.15 * share
    return network


def _forward(
    torch: Any,
    network: Any,
    sequences: tuple[Any, Any, Any, Any],
    nhead: int,
    rope_base: float,
) -> Any:
    """Every token's capped logits, from features, labels, places and a mask."""
    functional = torch.nn.functional
    features, labels, places, allowed = sequences

    def norm(x: Any) -> Any:
        # RMSNorm with no learned scale.
        return functional.rms_norm(x, (x.shape[-1],))

    x = norm(network["inputs"](features) + network["labels"](labels))
    batch, tokens, d_model = x.shape
    head_dim = d_model // nhead
    half = head_dim // 2
    inverse = rope_base ** (-torch.arange(0, head_dim, 2).double() / head_dim)
    angles = places.double()[:, None, :, None] * inverse
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)

    def rotate(z: Any) -> Any:
        z1, z2 = z[..., :half], z[..., half:]
        return torch.cat([z1 * cos + z2 * sin, z2 * cos - z1 * sin], dim=-1)

    first = x
    scales = network["scales"]
    for i, block in enumerate(network["blocks"]):
        x = scales["residual"][i] * x + scales["input"][i] * first
        h = norm(x)
        shape = (batch, tokens, nhead, head_dim)
        q = block["q"](h).view(shape).transpose(1, 2)
        k = block["k"](h).view(shape).transpose(1, 2)
        v = block["v"](h).view(shape).transpose(1, 2)
        # Rotary angles first, then QK norm, as nanochat orders them.
        q = norm(rotate(q)) * _QK_SCALE
        k = norm(rotate(k)) * _QK_SCALE
        scores = q @ k.transpose(-2, -1) / math.sqrt(head_dim)
        scores = scores.masked_fill(~allowed[:, None], float("-inf"))
        mixed = torch.softmax(scores, dim=-1) @ v
        x = x + block["attention_out"](
            mixed.transpose(1, 2).reshape(batch, tokens, d_model)
        )
        x = x + block["mlp_out"](functional.relu(block["fc"](norm(x))).square())
    logits = network["head"](norm(x))
    return _LOGIT_CAP * torch.tanh(logits / _LOGIT_CAP)


class TorchTransformerClassifier(_ContextClassifier):
    """A Transformer that predicts each query from a context of samples.

    Each sample is one token: its input, its label and its step. A query is
    one more token, with its input and step, and a learned embedding in
    place of its label. The context is the latest ``context_length`` samples
    of the last training call, and of any :meth:`update_context` calls since
    then. Context tokens attend to each other, and each
    query to the context and to itself only, so queries do not see each
    other. Attention is rotary, so a query sees its offset to each context
    sample. The blocks follow nanochat's GPT (``karpathy/nanochat``): QK norm
    after the rotation, RMSNorm with no learned scale, a squared-ReLU MLP, no
    biases, learned scales on the residual stream and on the first
    embedding, and logits capped by ``15 tanh(z / 15)``.

    Training pairs a context that ends at some step with a later sample as
    its query. The offset from the context's end to the query is drawn from
    ``weights``, among the offsets the samples hold, so training weights
    offsets as the evaluation does. A pair needs a full context, so with
    ``context_length`` samples or fewer the model keeps its initial weights.
    Muon trains the blocks' matrices, and AdamW the input layers, the head
    and the scales, at nanochat's rates times ``learning_rate_scale``, with
    no schedule. Inputs ``X`` are standardized inside the model, as
    :class:`prolearn.nn.TorchMLPClassifier` standardizes them.

    Parameters
    ----------
    d_model : int, default=64
        The width of each token.
    nhead : int, default=4
        The number of attention heads.
    num_layers : int, default=2
        The number of blocks.
    dim_feedforward : int, default=256
        The width of each block's MLP.
    context_length : int, default=64
        The number of samples a context holds.
    n_queries : int, default=8
        The queries per context in :meth:`fit`, and the latest samples that
        serve as queries in :meth:`partial_fit`.
    positions : {"step", "index"}, default="step"
        What the rotary angles count. ``"step"`` uses each token's step.
        ``"index"`` uses each context token's place in the context, oldest
        first, and gives every query the next place, so attention sees the
        order of the samples but not their steps. The model then sees steps
        only through ``time_features``.
    rope_base : float, default=10000.0
        The base of the rotary frequencies.
    time_features : object, optional
        A transformer whose ``transform(t)`` returns the features of each
        step, such as :class:`prolearn.preprocessing.SinusoidalTimeFeatures`.
        They join each token's input, unscaled.
    weights : object, optional
        The weights over offsets, such as :class:`prolearn.weights.UniformWeights`,
        from which each training query's offset is drawn. Required to train.
    learning_rate_scale : float, default=1.0
        The factor on every rate.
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
        training loss. :meth:`fit` holds out the latest
        ``validation_fraction`` of steps, trains on the rest, and after each
        epoch scores each held-out sample as a query against the context
        that ends where training ends. Each held-out step's mean loss is
        weighted by ``weights`` at its offset, renormalized over the
        held-out offsets. It then refits from new weights on every sample for
        the epoch count that scored best. With too few steps to train on, it
        falls back to the training-loss rule.
    validation_fraction : float, default=0.2
        The share of steps held out when ``early_stopping`` is set.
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
    """

    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        *,
        context_length: int = 64,
        n_queries: int = 8,
        positions: str = "step",
        rope_base: float = 10000.0,
        time_features: _TimeFeatures | None = None,
        weights: _Weights | None = None,
        learning_rate_scale: float = 1.0,
        batch_size: int = 32,
        max_iter: int = 100,
        tol: float = 1e-4,
        n_iter_no_change: int = 10,
        early_stopping: bool = False,
        validation_fraction: float = 0.2,
        random_state: int | None = None,
    ) -> None:
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.context_length = context_length
        self.n_queries = n_queries
        self.positions = positions
        self.rope_base = rope_base
        self.time_features = time_features
        self.weights = weights
        self.learning_rate_scale = learning_rate_scale
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.tol = tol
        self.n_iter_no_change = n_iter_no_change
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    # The network.

    def _check_params(self) -> None:
        if self.positions not in ("step", "index"):
            raise ValueError(
                f"positions must be 'step' or 'index', not {self.positions!r}"
            )
        if self.d_model % self.nhead or (self.d_model // self.nhead) % 2:
            raise ValueError("d_model / nhead must be an even integer")
        if self.num_layers < 1:
            raise ValueError("num_layers must be at least 1")

    def _build(self, torch: Any, n_features: int, n_classes: int) -> Any:
        n_time = self._phi(np.ones(1, dtype=np.int64)).shape[1]
        return _network(
            torch,
            n_features + n_time,
            n_classes,
            self.d_model,
            self.num_layers,
            self.dim_feedforward,
        )

    def _make_optimizers(self, torch: Any) -> list[Any]:
        """Muon on the blocks' matrices, AdamW on the rest, as nanochat."""
        network, scale = self._network, self.learning_rate_scale
        width = (self.d_model / 768) ** -0.5
        muon = torch.optim.Muon(
            network["blocks"].parameters(),
            lr=_MATRIX_RATE * scale,
            momentum=0.95,
            nesterov=True,
            weight_decay=0.0,
            ns_steps=5,
        )
        adamw = torch.optim.AdamW(
            [
                {
                    "params": network["head"].parameters(),
                    "lr": _HEAD_RATE * width * scale,
                    "betas": (0.8, 0.96),
                    "weight_decay": 0.01,
                },
                {
                    "params": [
                        *network["inputs"].parameters(),
                        *network["labels"].parameters(),
                    ],
                    "lr": _EMBEDDING_RATE * width * scale,
                    "betas": (0.8, 0.995),
                    "weight_decay": 0.001,
                },
                {
                    "params": [network["scales"]["residual"]],
                    "lr": _SCALAR_RATE * 0.01 * scale,
                    "betas": (0.8, 0.95),
                    "weight_decay": 0.05,
                },
                {
                    "params": [network["scales"]["input"]],
                    "lr": _SCALAR_RATE * scale,
                    "betas": (0.96, 0.95),
                    "weight_decay": 0.0,
                },
            ],
            eps=1e-10,
        )
        return [muon, adamw]

    def _phi(self, steps: NDArray[Any]) -> NDArray[np.float64]:
        if self.time_features is None:
            return np.empty((steps.size, 0))
        return np.asarray(self.time_features.transform(steps), dtype=np.float64)

    # Building sequences.

    def _sequences(
        self,
        X: NDArray[np.float64],
        labels: NDArray[np.int64],
        steps: NDArray[np.int64],
        context_ends: NDArray[np.int64],
        queries: NDArray[np.int64],
    ) -> tuple[Any, Any, Any, Any]:
        """Tensors for contexts and their queries.

        ``context_ends[b]`` is one past the last row of context ``b``, which
        holds up to ``context_length`` rows before it. ``queries[b]`` are the
        rows that serve as its queries.
        """
        torch = self._import_torch()
        n_contexts, n_queries = queries.shape
        width = self.context_length
        rows = context_ends[:, None] - width + np.arange(width)
        present = rows >= 0
        rows = np.where(present, rows, 0)
        scaled = self._scaled(X)
        phi_context = self._phi(steps[rows.ravel()]).reshape(n_contexts, width, -1)
        phi_query = self._phi(steps[queries.ravel()]).reshape(n_contexts, n_queries, -1)
        features = np.concatenate(
            [
                np.concatenate([scaled[rows], phi_context], axis=2),
                np.concatenate([scaled[queries], phi_query], axis=2),
            ],
            axis=1,
        )
        unknown = self.classes_.size
        token_labels = np.concatenate(
            [
                np.where(present, labels[rows], unknown),
                np.full((n_contexts, n_queries), unknown),
            ],
            axis=1,
        )
        if self.positions == "step":
            places = np.concatenate([steps[rows], steps[queries]], axis=1)
        else:
            places = np.concatenate(
                [
                    np.broadcast_to(np.arange(width), (n_contexts, width)),
                    np.full((n_contexts, n_queries), width),
                ],
                axis=1,
            )
        tokens = width + n_queries
        allowed = np.zeros((n_contexts, tokens, tokens), dtype=bool)
        # Every token may attend to a context sample that is present.
        allowed[:, :, :width] = present[:, None, :]
        # Each query also attends to itself, and so does an empty slot, which
        # keeps its softmax defined. Empty slots are never read.
        diagonal = np.arange(tokens)
        allowed[:, diagonal, diagonal] = True
        return (
            torch.from_numpy(features.astype(np.float32)),
            torch.from_numpy(token_labels.astype(np.int64)),
            torch.from_numpy(places.astype(np.float64)),
            torch.from_numpy(allowed),
        )

    def _query_logits(self, sequences: tuple[Any, Any, Any, Any]) -> Any:
        torch = self._import_torch()
        logits = _forward(torch, self._network, sequences, self.nhead, self.rope_base)
        return logits[:, self.context_length :]

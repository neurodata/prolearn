"""A Transformer that predicts a query's label from a context of samples."""

from __future__ import annotations

import importlib
import math
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

# nanochat's rates (karpathy/nanochat, nanochat/gpt.py), each scaled by
# ``learning_rate_scale``. The AdamW rates for the embeddings and the head are
# also scaled by (d_model / 768) ** -0.5, as nanochat scales them.
_MATRIX_RATE = 0.02
_HEAD_RATE = 0.004
_EMBEDDING_RATE = 0.2
_SCALAR_RATE = 0.5
_LOGIT_CAP = 15.0
_QK_SCALE = 1.2
_PREDICT_CHUNK = 1024


def _import_torch() -> Any:
    try:
        return importlib.import_module("torch")
    except ImportError as error:
        raise ImportError(
            "TorchTransformerClassifier needs torch: pip install 'prolearn[torch]'"
        ) from error


class _TimeFeatures(Protocol):
    def transform(self, t: ArrayLike) -> NDArray[np.float64]: ...


class _Weights(Protocol):
    def to_array(self) -> NDArray[np.float64]: ...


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


def _norm(torch: Any, x: Any) -> Any:
    """RMSNorm with no learned scale."""
    return torch.nn.functional.rms_norm(x, (x.shape[-1],))


def _embed(torch: Any, network: Any, features: Any, labels: Any) -> Any:
    """Each token's first residual stream, from its features and label."""
    return _norm(torch, network["inputs"](features) + network["labels"](labels))


def _rotation(
    torch: Any, places: Any, head_dim: int, rope_base: float, dtype: Any
) -> Any:
    """The rotary rotation of heads of shape (batch, nhead, tokens, head_dim)."""
    half = head_dim // 2
    inverse = rope_base ** (-torch.arange(0, head_dim, 2).double() / head_dim)
    angles = places.double()[:, None, :, None] * inverse
    cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)

    def rotate(z: Any) -> Any:
        z1, z2 = z[..., :half], z[..., half:]
        return torch.cat([z1 * cos + z2 * sin, z2 * cos - z1 * sin], dim=-1)

    return rotate


def _heads(
    torch: Any, block: Any, x: Any, rotate: Any, nhead: int, *, queries: bool = True
) -> tuple[Any, Any, Any]:
    """A block's queries, keys and values, each (batch, nhead, tokens, head_dim).

    With ``queries=False``, the queries are not computed and come back as
    ``None``.
    """
    batch, tokens, d_model = x.shape
    h = _norm(torch, x)
    shape = (batch, tokens, nhead, d_model // nhead)
    q = block["q"](h).view(shape).transpose(1, 2) if queries else None
    k = block["k"](h).view(shape).transpose(1, 2)
    v = block["v"](h).view(shape).transpose(1, 2)
    # Rotary angles first, then QK norm, as nanochat orders them.
    if q is not None:
        q = _norm(torch, rotate(q)) * _QK_SCALE
    k = _norm(torch, rotate(k)) * _QK_SCALE
    return q, k, v


def _block_out(torch: Any, block: Any, x: Any, mixed: Any) -> Any:
    """The residual stream after a block, from its attention's mixed values."""
    batch, tokens, d_model = x.shape
    x = x + block["attention_out"](
        mixed.transpose(1, 2).reshape(batch, tokens, d_model)
    )
    mlp = torch.nn.functional.relu(block["fc"](_norm(torch, x))).square()
    return x + block["mlp_out"](mlp)


def _capped_logits(torch: Any, network: Any, x: Any) -> Any:
    logits = network["head"](_norm(torch, x))
    return _LOGIT_CAP * torch.tanh(logits / _LOGIT_CAP)


def _forward(
    torch: Any,
    network: Any,
    sequences: tuple[Any, Any, Any, Any],
    nhead: int,
    rope_base: float,
) -> Any:
    """Every token's capped logits, from features, labels, places and a mask."""
    features, labels, places, allowed = sequences
    x = _embed(torch, network, features, labels)
    head_dim = x.shape[-1] // nhead
    rotate = _rotation(torch, places, head_dim, rope_base, x.dtype)
    first = x
    scales = network["scales"]
    for i, block in enumerate(network["blocks"]):
        x = scales["residual"][i] * x + scales["input"][i] * first
        q, k, v = _heads(torch, block, x, rotate, nhead)
        scores = q @ k.transpose(-2, -1) / math.sqrt(head_dim)
        scores = scores.masked_fill(~allowed[:, None], float("-inf"))
        x = _block_out(torch, block, x, torch.softmax(scores, dim=-1) @ v)
    return _capped_logits(torch, network, x)


def _predict_forward(
    torch: Any,
    network: Any,
    context: tuple[Any, Any, Any],
    queries: tuple[Any, Any, Any],
    nhead: int,
    rope_base: float,
) -> Any:
    """Each query's capped logits against one context.

    ``context`` and ``queries`` each hold features, labels and places, with a
    batch of one. Each context token attends to the whole context. Each query
    attends to the context and to itself. This is the mask that
    :meth:`TorchTransformerClassifier._sequences` builds for :func:`_forward`,
    with only the kept entries computed. The context never attends to a
    query. It runs through the blocks once, and each block keeps its keys and
    values. Queries go in chunks of ``_PREDICT_CHUNK``.
    """
    scales = network["scales"]
    blocks = network["blocks"]
    x = _embed(torch, network, context[0], context[1])
    head_dim = x.shape[-1] // nhead
    root = math.sqrt(head_dim)
    rotate = _rotation(torch, context[2], head_dim, rope_base, x.dtype)
    first = x
    cache = []
    for i, block in enumerate(blocks):
        x = scales["residual"][i] * x + scales["input"][i] * first
        # Queries read only the context's keys and values. The last block's
        # context queries and output are never needed.
        last = i == len(blocks) - 1
        q, k, v = _heads(torch, block, x, rotate, nhead, queries=not last)
        cache.append((k, v))
        if not last:
            weights = torch.softmax(q @ k.transpose(-2, -1) / root, dim=-1)
            x = _block_out(torch, block, x, weights @ v)
    out = []
    for start in range(0, queries[0].shape[1], _PREDICT_CHUNK):
        chunk = slice(start, start + _PREDICT_CHUNK)
        y = _embed(torch, network, queries[0][:, chunk], queries[1][:, chunk])
        rotate = _rotation(torch, queries[2][:, chunk], head_dim, rope_base, y.dtype)
        first = y
        for i, block in enumerate(blocks):
            y = scales["residual"][i] * y + scales["input"][i] * first
            q, k, v = _heads(torch, block, y, rotate, nhead)
            context_k, context_v = cache[i]
            # Products, not elementwise sums, so the FLOP meter counts them.
            own = (q.unsqueeze(-2) @ k.unsqueeze(-1)).squeeze(-1)
            scores = torch.cat([q @ context_k.transpose(-2, -1), own], dim=-1)
            weights = torch.softmax(scores / root, dim=-1)
            mixed = weights[..., :-1] @ context_v + (
                weights[..., -1:].unsqueeze(-1) @ v.unsqueeze(-2)
            ).squeeze(-2)
            y = _block_out(torch, block, y, mixed)
        out.append(_capped_logits(torch, network, y))
    return torch.cat(out, dim=1)


class TorchTransformerClassifier:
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

    # Setting up.

    def _initialize(self, n_features: int, classes: NDArray[Any]) -> None:
        torch = _import_torch()
        if self.positions not in ("step", "index"):
            raise ValueError(
                f"positions must be 'step' or 'index', not {self.positions!r}"
            )
        if self.d_model % self.nhead or (self.d_model // self.nhead) % 2:
            raise ValueError("d_model / nhead must be an even integer")
        if self.num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        self._offset_weights()
        self._rng = np.random.default_rng(self.random_state)
        seed = int(self._rng.integers(2**63 - 1))
        n_time = self._phi(np.ones(1, dtype=np.int64)).shape[1]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self._network = _network(
                torch,
                n_features + n_time,
                classes.size,
                self.d_model,
                self.num_layers,
                self.dim_feedforward,
            )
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
        torch = _import_torch()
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
        torch = _import_torch()
        logits = _forward(torch, self._network, sequences, self.nhead, self.rope_base)
        return logits[:, self.context_length :]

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

    def _step(self, sequences: tuple[Any, Any, Any, Any], targets: Any) -> float:
        torch = _import_torch()
        self._network.train()
        for optimizer in self._optimizers:
            optimizer.zero_grad()
        logits = self._query_logits(sequences)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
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
        torch = _import_torch()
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
        classes: ArrayLike | None = None,
    ) -> TorchTransformerClassifier:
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
        classes : array-like of shape (n_classes,), optional
            Every label. By default, the labels in ``y``.

        Returns
        -------
        TorchTransformerClassifier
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
        self._initialize(inputs.shape[1], np.unique(classes))
        index = self._labels(labels)
        if self.early_stopping and not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must lie strictly between 0 and 1")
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
        torch = _import_torch()
        self._network.eval()
        losses = []
        with torch.no_grad():
            for start in range(0, held.size, _PREDICT_CHUNK):
                rows = held[None, start : start + _PREDICT_CHUNK]
                sequences = self._sequences(X, labels, steps, np.array([end]), rows)
                logits = self._query_logits(sequences)[0]
                losses.append(
                    torch.nn.functional.cross_entropy(
                        logits, torch.from_numpy(labels[rows[0]]), reduction="none"
                    ).numpy()
                )
        return np.concatenate(losses).astype(np.float64)

    def partial_fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        t: ArrayLike,
        classes: ArrayLike | None = None,
    ) -> TorchTransformerClassifier:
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
        TorchTransformerClassifier
            This model.
        """
        torch = _import_torch()
        inputs, labels, steps = self._check(X, y, t)
        assert labels is not None
        if np.any(np.diff(steps) < 0):
            raise ValueError("t must never decrease")
        if not hasattr(self, "classes_"):
            if classes is None:
                raise ValueError("classes must be given on the first call")
            self._initialize(inputs.shape[1], np.unique(classes))
        if inputs.shape[1] != self.n_features_in_:
            raise ValueError(f"X must have {self.n_features_in_} columns")
        index = self._labels(labels)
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

    def update_context(
        self, X: ArrayLike, y: ArrayLike, *, t: ArrayLike
    ) -> TorchTransformerClassifier:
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
        TorchTransformerClassifier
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
        torch = _import_torch()
        if not hasattr(self, "classes_"):
            raise RuntimeError("call fit or partial_fit before predicting")
        inputs, _, steps = self._check(X, None, t)
        if steps.size == 0:
            return np.empty((0, self.classes_.size))
        self._network.eval()
        with torch.no_grad():
            logits = _predict_forward(
                torch,
                self._network,
                *self._prediction_tensors(inputs, steps),
                self.nhead,
                self.rope_base,
            )[0]
        return torch.softmax(logits.double(), dim=-1).numpy()

    def _prediction_tensors(
        self, inputs: NDArray[np.float64], steps: NDArray[np.int64]
    ) -> tuple[tuple[Any, Any, Any], tuple[Any, Any, Any]]:
        """Features, labels and places of the context and of the queries.

        They match what :meth:`_sequences` builds for one context and its
        queries, less the context's empty slots, which nothing reads. With
        ``positions="index"``, each context sample keeps its place in the
        full window.
        """
        torch = _import_torch()
        n_context = self.context_t_.size
        width = self.context_length
        if self.positions == "step":
            places = (self.context_t_, steps)
        else:
            places = (np.arange(width - n_context, width), np.full(steps.size, width))
        labels = (self.context_y_, np.full(steps.size, self.classes_.size))
        query_phi = self._phi(steps)
        # A time-feature transformer may refuse zero steps.
        context_phi = (
            self._phi(self.context_t_)
            if n_context
            else np.empty((0, query_phi.shape[1]))
        )
        tensors = []
        rows = ((self.context_X_, context_phi), (inputs, query_phi))
        for i, (X, phi) in enumerate(rows):
            features = np.concatenate([self._scaled(X), phi], axis=1)
            tensors.append(
                (
                    torch.from_numpy(features[None].astype(np.float32)),
                    torch.from_numpy(labels[i][None].astype(np.int64)),
                    torch.from_numpy(places[i][None].astype(np.float64)),
                )
            )
        return tensors[0], tensors[1]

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

"""A Transformer that predicts a query's label from a context of samples."""

from __future__ import annotations

import copy
import functools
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
# The weight decay of the single-optimizer solvers, the MLP's (#281).
_SOLVER_WEIGHT_DECAY = 1e-5
_SOLVERS = ("muon", "sgd", "adagrad", "adamw")
_LOGIT_CAP = 15.0
_QK_SCALE = 1.2
# The most queries prediction scores at once.
_PREDICT_CHUNK = 1024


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
            # unknown label. Only its weights are used, by _embed.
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


@functools.cache
def _label_rows(torch: Any) -> Any:
    """The operator that looks up each label's row of the label weights.

    It computes ``one_hot(labels) @ weight``, and its backward pass
    ``one_hot(labels).T @ grad``. The backward pass of ``nn.Embedding`` has
    no deterministic implementation on MPS, so two runs of one commit there
    differ. These products are deterministic. On the CPU, with the model's
    int64 labels and float32 weights, they give the same rows as the lookup.
    The gradients sum the same terms in another order, so they match the
    lookup's to float32 rounding, and bit for bit only on some CPUs.
    Other dtypes are not checked: ``one_hot`` takes only int64 labels.

    The products are one operator of their own, ``prolearn::label_rows``,
    which torch's FLOP counter has no formula for, so it counts them as a
    lookup: no FLOPs. The operator is defined on first use, in a fragment of
    the ``prolearn`` namespace, so other ``prolearn`` operators can share it.
    If the operator is already defined, as after a reload of this module, it
    is reused. The library that holds it is kept with it.
    """
    if hasattr(torch.ops.prolearn, "label_rows"):
        return None, torch.ops.prolearn.label_rows
    library = torch.library.Library("prolearn", "FRAGMENT")
    library.define("label_rows(Tensor labels, Tensor weight) -> Tensor")
    library.define("label_rows_grad(Tensor labels, Tensor grad, int n) -> Tensor")

    def one_hot(labels: Any, n: int, dtype: Any) -> Any:
        return torch.nn.functional.one_hot(labels, n).to(dtype)

    def rows(labels: Any, weight: Any) -> Any:
        return one_hot(labels, weight.shape[0], weight.dtype) @ weight

    def rows_grad(labels: Any, grad: Any, n: int) -> Any:
        hot = one_hot(labels, n, grad.dtype).reshape(-1, n)
        return hot.T @ grad.reshape(-1, grad.shape[-1])

    def setup_context(ctx: Any, inputs: Any, output: Any) -> None:
        ctx.save_for_backward(inputs[0])
        ctx.n = inputs[1].shape[0]

    def backward(ctx: Any, grad: Any) -> tuple[None, Any]:
        (labels,) = ctx.saved_tensors
        return None, torch.ops.prolearn.label_rows_grad(labels, grad, ctx.n)

    library.impl("label_rows", rows, "CompositeExplicitAutograd")
    library.impl("label_rows_grad", rows_grad, "CompositeExplicitAutograd")
    torch.library.register_autograd(
        "prolearn::label_rows", backward, setup_context=setup_context, lib=library
    )
    return library, torch.ops.prolearn.label_rows


def _embed(torch: Any, network: Any, features: Any, labels: Any) -> Any:
    """Each token's first residual stream, from its features and label.

    The label rows come from :func:`_label_rows`, not from calling the
    ``nn.Embedding``, which only holds the weights. Keeping the module keeps
    the draws of the initial weights, and the names in the state dict.
    """
    label_rows = _label_rows(torch)[1]
    embedded = label_rows(labels, network["labels"].weight)
    return _norm(torch, network["inputs"](features) + embedded)


def _rotation(
    torch: Any, places: Any, head_dim: int, rope_base: float, dtype: Any
) -> Any:
    """The rotary rotation of heads of shape (batch, nhead, tokens, head_dim)."""
    half = head_dim // 2
    work = torch.float32 if places.device.type == "mps" else torch.float64
    steps = torch.arange(0, head_dim, 2, dtype=work, device=places.device)
    inverse = rope_base ** (-steps / head_dim)
    angles = places.to(work)[:, None, :, None] * inverse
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
    query. It runs through the blocks once. Each block keeps its keys and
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
    With ``solver="muon"``, Muon trains the blocks' matrices, and AdamW the
    input layers, the head and the scales, at nanochat's rates times
    ``learning_rate_scale``. The other solvers train every parameter with one
    optimizer at ``learning_rate_init``, with weight decay 1e-5, as
    :class:`prolearn.nn.TorchMLPClassifier` does. No solver has a schedule.
    Inputs ``X`` are standardized inside the model, as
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
        They join each token's input, unscaled. A copy with a ``fit(t)``
        method is fit to the first
        and last step seen: by :meth:`fit` to its steps, and by
        :meth:`partial_fit` to every step since the model was set up, though
        its buffer holds only the latest. Features with a fixed window ignore
        the steps. The copy is ``time_features_``.
    weights : object, optional
        The weights over offsets, such as :class:`prolearn.weights.UniformWeights`,
        from which each training query's offset is drawn. Required to train.
    solver : {"muon", "sgd", "adagrad", "adamw"}, default="muon"
        The optimizer. ``"muon"`` is nanochat's recipe: Muon on the blocks'
        matrices and AdamW on the rest, at nanochat's rates and weight decays.
        ``"sgd"`` is SGD with momentum 0.9 and Nesterov, ``"adagrad"`` is
        PyTorch's ``Adagrad`` and ``"adamw"`` is PyTorch's ``AdamW``, each
        over every parameter, as :class:`prolearn.nn.TorchMLPClassifier`
        sets them.
    learning_rate_scale : float, default=1.0
        The factor on every rate. Only used when ``solver="muon"``.
    learning_rate_init : float, default=0.001
        The rate of the single optimizer. Not used when ``solver="muon"``.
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
    weight_decay : float, default=0.0
        Muon's weight decay on the blocks' matrices, under the ``"muon"``
        solver. The other solvers ignore it.
    min_iter : int, default=0
        Under ``early_stopping``, :meth:`fit` chooses no fewer epochs than
        this, and the epochs before it do not count against
        ``n_iter_no_change``. It must not exceed ``max_iter``.
    early_stopping : bool, default=False
        Stop :meth:`fit` by prospective risk on the latest steps, not by the
        training loss. :meth:`fit` holds out the latest
        ``validation_fraction`` of steps, trains on the rest, and after each
        epoch scores each held-out sample as a query against the context
        that ends where training ends. Each held-out step's mean
        ``validation_loss`` is weighted by ``weights`` at its offset,
        renormalized over the held-out offsets. It then refits from new
        weights on every sample for the epoch count that scored best. With
        too few steps to train on, it falls back to the training-loss rule.
    validation_fraction : float, default=0.2
        The share of steps held out when ``early_stopping`` is set.
    validation_loss : {"zero_one_loss", "log_loss"}, default="zero_one_loss"
        The loss ``early_stopping`` scores on the held-out samples, named as
        in ``sklearn.metrics``. ``"zero_one_loss"`` counts a sample whose most
        probable class is not its label. ``"log_loss"`` is the cross-entropy,
        the training loss. Training minimizes the cross-entropy either way.
    random_state : int or None, default=None
        Seeds the initial weights and the drawn pairs. With an integer seed,
        each call to :meth:`fit` starts from the same initial weights.
    device : str, default="auto"
        The torch device the network trains and predicts on, such as
        ``"cpu"``, ``"cuda"`` or ``"mps"``. ``"auto"`` takes CUDA when it is
        available, then MPS, then the CPU. The initial weights are drawn on
        the CPU, so a seed gives the same ones on every device. Training
        still differs between devices, from the order of float32 sums. On
        MPS, which has no float64, the rotary angles are float32.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        The class labels.
    device_ : str
        The device the network runs on, set when the model is set up.
    time_features_ : object or None
        The fitted copy of ``time_features`` that computes the features.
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
        solver: str = "muon",
        learning_rate_scale: float = 1.0,
        learning_rate_init: float = 0.001,
        batch_size: int = 32,
        max_iter: int = 100,
        tol: float = 1e-4,
        n_iter_no_change: int = 10,
        weight_decay: float = 0.0,
        min_iter: int = 0,
        early_stopping: bool = False,
        validation_fraction: float = 0.2,
        validation_loss: str = "zero_one_loss",
        random_state: int | None = None,
        device: str = "auto",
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
        self.solver = solver
        self.learning_rate_scale = learning_rate_scale
        self.learning_rate_init = learning_rate_init
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.tol = tol
        self.n_iter_no_change = n_iter_no_change
        self.min_iter = min_iter
        self.weight_decay = weight_decay
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.validation_loss = validation_loss
        self.random_state = random_state
        self.device = device

    # The network.

    @property
    def device_(self) -> str:
        """The device the network runs on, set when the model is set up."""
        try:
            return self._device
        except AttributeError:
            raise AttributeError("device_ is set by fit or partial_fit") from None

    def _resolve_device(self, torch: Any) -> str:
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

    def _tensor(self, torch: Any, array: NDArray[Any]) -> Any:
        """``array`` as a tensor on the network's device."""
        return torch.from_numpy(array).to(self._device)

    def _place_dtype(self) -> type[np.floating[Any]]:
        """float64 places, except on MPS, which has no float64."""
        return np.float32 if self._device.startswith("mps") else np.float64

    def _check_params(self) -> None:
        if self.positions not in ("step", "index"):
            raise ValueError(
                f"positions must be 'step' or 'index', not {self.positions!r}"
            )
        if self.d_model % self.nhead or (self.d_model // self.nhead) % 2:
            raise ValueError("d_model / nhead must be an even integer")
        if self.num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if not (math.isfinite(self.weight_decay) and self.weight_decay >= 0):
            raise ValueError(
                f"weight_decay must be finite and nonnegative, not {self.weight_decay}"
            )

    def _build(self, torch: Any, n_features: int, n_classes: int) -> Any:
        # Features fit to the steps have no window before any steps, so their
        # width comes from n_features when they give it, and otherwise from a
        # copy fit to two steps.
        features = self.time_features_
        n_time = getattr(features, "n_features", None)
        if features is None:
            n_time = 0
        elif n_time is None:
            probe = features
            if not self._steps_seen.size and hasattr(features, "fit"):
                probe = copy.deepcopy(features)
                getattr(probe, "fit")(np.array([1.0, 2.0]))  # noqa: B009
            n_time = np.asarray(probe.transform(np.ones(1))).shape[1]
        return _network(
            torch,
            n_features + n_time,
            n_classes,
            self.d_model,
            self.num_layers,
            self.dim_feedforward,
        )

    def _make_optimizers(self, torch: Any) -> list[Any]:
        """The optimizers that ``solver`` names."""
        if self.solver not in _SOLVERS:
            raise ValueError(
                f"solver must be one of {', '.join(map(repr, _SOLVERS))}, "
                f"not {self.solver!r}"
            )
        if self.solver != "muon":
            return [self._make_solver(torch)]
        return self._make_muon(torch)

    def _make_solver(self, torch: Any) -> Any:
        """One optimizer over every parameter, as the MLP sets it."""
        params = self._network.parameters()
        rate = self.learning_rate_init
        if self.solver == "sgd":
            return torch.optim.SGD(
                params,
                lr=rate,
                momentum=0.9,
                nesterov=True,
                weight_decay=_SOLVER_WEIGHT_DECAY,
            )
        if self.solver == "adagrad":
            return torch.optim.Adagrad(
                params, lr=rate, weight_decay=_SOLVER_WEIGHT_DECAY
            )
        return torch.optim.AdamW(params, lr=rate, weight_decay=_SOLVER_WEIGHT_DECAY)

    def _make_muon(self, torch: Any) -> list[Any]:
        """Muon on the blocks' matrices, AdamW on the rest, as nanochat."""
        network, scale = self._network, self.learning_rate_scale
        width = (self.d_model / 768) ** -0.5
        muon = torch.optim.Muon(
            network["blocks"].parameters(),
            lr=_MATRIX_RATE * scale,
            momentum=0.95,
            nesterov=True,
            weight_decay=self.weight_decay,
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

    def _see_steps(self, steps: NDArray[np.int64], *, restart: bool) -> None:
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
        if self.time_features_ is None:
            return np.empty((steps.size, 0))
        return np.asarray(self.time_features_.transform(steps), dtype=np.float64)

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
            self._tensor(torch, features.astype(np.float32)),
            self._tensor(torch, token_labels.astype(np.int64)),
            self._tensor(torch, places.astype(self._place_dtype())),
            self._tensor(torch, allowed),
        )

    def _query_logits(self, sequences: tuple[Any, Any, Any, Any]) -> Any:
        torch = self._import_torch()
        logits = _forward(torch, self._network, sequences, self.nhead, self.rope_base)
        return logits[:, self.context_length :]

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
        if steps.size == 0:
            return np.empty((0, self.classes_.size))
        self._network.eval()
        with torch.no_grad():
            logits = _predict_forward(
                torch,
                self._network,
                *self._prediction_tensors(
                    (self.context_X_, self.context_y_, self.context_t_), inputs, steps
                ),
                self.nhead,
                self.rope_base,
            )[0]
        return torch.softmax(logits.cpu().double(), dim=-1).numpy()

    def _held_out_logits(
        self,
        X: NDArray[np.float64],
        labels: NDArray[np.int64],
        steps: NDArray[np.int64],
        end: int,
        held: NDArray[np.int64],
    ) -> Any:
        """Each held-out row's logits, through the prediction path.

        The context is the latest ``context_length`` rows before ``end``. It
        runs through the blocks once, as in :meth:`predict_proba`.
        """
        torch = self._import_torch()
        start = max(0, end - self.context_length)
        context = (X[start:end], labels[start:end], steps[start:end])
        return _predict_forward(
            torch,
            self._network,
            *self._prediction_tensors(context, X[held], steps[held]),
            self.nhead,
            self.rope_base,
        )[0]

    def _prediction_tensors(
        self,
        context: tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]],
        inputs: NDArray[np.float64],
        steps: NDArray[np.int64],
    ) -> tuple[tuple[Any, Any, Any], tuple[Any, Any, Any]]:
        """Features, labels and places of a context and of its queries.

        ``context`` holds the context's unscaled inputs, labels and steps,
        oldest first, at most ``context_length`` of them. The tensors match
        what :meth:`_sequences` builds for one context and its queries, less
        the context's empty slots, which nothing reads. With
        ``positions="index"``, each context sample keeps its place in the
        full window.
        """
        torch = self._import_torch()
        context_X, context_y, context_t = context
        n_context = context_t.size
        width = self.context_length
        if self.positions == "step":
            places = (context_t, steps)
        else:
            places = (np.arange(width - n_context, width), np.full(steps.size, width))
        labels = (context_y, np.full(steps.size, self.classes_.size))
        query_phi = self._phi(steps)
        # A time-feature transformer may refuse zero steps.
        context_phi = (
            self._phi(context_t) if n_context else np.empty((0, query_phi.shape[1]))
        )
        tensors = []
        rows = ((context_X, context_phi), (inputs, query_phi))
        for i, (X, phi) in enumerate(rows):
            features = np.concatenate([self._scaled(X), phi], axis=1)
            tensors.append(
                (
                    self._tensor(torch, features[None].astype(np.float32)),
                    self._tensor(torch, labels[i][None].astype(np.int64)),
                    self._tensor(torch, places[i][None].astype(self._place_dtype())),
                )
            )
        return tensors[0], tensors[1]

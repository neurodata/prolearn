"""A multilayer perceptron classifier with online updates."""

from __future__ import annotations

import copy
import importlib
import itertools
import math
from pathlib import Path
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from prolearn._state import load_state, save_state
from prolearn._validation import check_validation_loss, validation_losses
from prolearn.nn._device import resolve_device
from prolearn.nn._size import network_size


def _import_torch() -> Any:
    try:
        return importlib.import_module("torch")
    except ImportError as error:
        raise ImportError(
            "TorchMLPClassifier needs torch: pip install 'prolearn[torch]'"
        ) from error


class TorchMLPClassifier:
    """A multilayer perceptron classifier, trained by SGD, AdamW or AdaGrad.

    The network has ReLU hidden layers and a linear output layer, trained
    with cross-entropy. :meth:`fit` trains from new weights until the
    training loss stops falling, and :meth:`partial_fit` takes one epoch
    from the current weights. Inputs ``X`` are standardized inside the model.
    :meth:`fit` uses the mean and variance of the samples it receives. With
    ``early_stopping`` set and ``refit=False``, it uses only the samples it
    does not hold out.
    :meth:`partial_fit` keeps running means and variances, updated from the
    samples each call receives, as scikit-learn's ``StandardScaler`` does in
    its ``partial_fit``. A column with zero variance is centered and
    keeps a scale of 1. Time features passed as ``phi`` join the input
    unscaled.

    Parameters
    ----------
    hidden_layer_sizes : tuple of int, default=(32, 32)
        The width of each hidden layer.
    solver : {"sgd", "adamw", "adagrad"}, default="sgd"
        The optimizer, named as in scikit-learn's ``MLPClassifier``:
        ``"sgd"`` is SGD with momentum, ``"adamw"`` is PyTorch's ``AdamW``,
        and ``"adagrad"`` is PyTorch's ``Adagrad``. The adaptive solvers step
        at the constant rate ``learning_rate_init`` and ignore
        ``learning_rate``, ``power_t``, ``learning_rate_min``, ``momentum``
        and ``nesterov``, as scikit-learn's ``"adam"`` ignores its schedule
        and momentum.
    learning_rate : {"constant", "invscaling"}, default="constant"
        The step-size schedule, named as in scikit-learn's ``MLPClassifier``.
        Only used when ``solver="sgd"``.
        ``"constant"`` keeps ``learning_rate_init``. ``"invscaling"`` steps
        by ``learning_rate_init / (n + 1) ** power_t``, where ``n`` counts the
        samples seen by earlier SGD steps since the model was set up, and
        never by less than ``learning_rate_min``.
    learning_rate_init : float, default=0.1
        The starting step size, and the constant step size of the adaptive
        solvers.
    power_t : float, default=0.5
        The exponent of the ``"invscaling"`` schedule.
    learning_rate_min : float, default=0.0
        The least step size of the ``"invscaling"`` schedule, so that the
        learner keeps adapting to a target that changes.
    momentum : float, default=0.9
        The SGD momentum.
    nesterov : bool, default=True
        Use Nesterov momentum with SGD.
    beta_1, beta_2 : float, default=0.9, 0.999
        AdamW's decay rates of its first and second moment estimates.
    epsilon : float, default=1e-8
        AdamW's offset in its denominator. AdaGrad keeps PyTorch's ``1e-10``.
    weight_decay : float, default=1e-5
        The weight decay of every solver, as PyTorch applies it: SGD and
        AdaGrad add ``weight_decay * w`` to the gradient, and AdamW shrinks
        the weights apart from the gradient.
    batch_size : int, default=32
        The minibatch size.
    max_iter : int, default=100
        The most epochs :meth:`fit` takes.
    tol : float, default=1e-4
        The least fall in an epoch's mean loss, below the best so far, that
        counts as an improvement in :meth:`fit`, or the least fall in the
        held-out loss under ``early_stopping``. A fall of exactly ``tol``
        counts, as in scikit-learn.
    n_iter_no_change : int, default=10
        :meth:`fit` stops after this many epochs in a row without an
        improvement. :meth:`partial_fit` ignores it and ``tol``.
    min_iter : int, default=0
        Under ``early_stopping``, :meth:`fit` chooses no fewer epochs than
        this, and the epochs before it do not count against
        ``n_iter_no_change``. It must not exceed ``max_iter``.
        :meth:`partial_fit` ignores it.
    early_stopping : {False, "prospective", "classical"}, default=False
        How :meth:`fit` and :meth:`partial_fit` stop early. ``True`` means
        ``"prospective"``. With ``False``, :meth:`fit` stops by the training
        loss and :meth:`partial_fit` takes one epoch.

        :meth:`fit` holds out ``validation_fraction`` of the steps: the
        latest steps under ``"prospective"``, steps drawn at random under
        ``"classical"``. It trains on the rest, and after each epoch scores
        the held-out steps: the mean over held-out steps of each step's mean
        ``validation_loss``. With the default ``refit=True`` it then
        refits from new weights on every sample for the epoch count that
        scored best, under either rule. With too few steps to hold out, it
        falls back to the training-loss rule.

        :meth:`partial_fit` holds out ``validation_fraction`` of the samples
        it receives: the latest under ``"prospective"``, drawn at random
        under ``"classical"``. From the current weights it takes all
        ``max_partial_fit_steps`` epochs on the rest, with no patience,
        scoring the held-out loss before and after each. It then
        returns to the starting weights and optimizer state, and takes the
        epoch count that scored best, possibly none, on every sample. With
        too few samples to hold out, it takes one epoch.
    validation_fraction : float, default=0.2
        The share of steps, or of samples in :meth:`partial_fit`, held out
        when ``early_stopping`` is set.
    validation_loss : {"zero_one_loss", "log_loss"}, default="zero_one_loss"
        The loss ``early_stopping`` scores on the held-out samples, named as
        in ``sklearn.metrics``. ``"zero_one_loss"`` counts a sample whose most
        probable class is not its label. ``"log_loss"`` is the cross-entropy,
        the training loss. Training minimizes the cross-entropy either way.
    refit : bool, default=True
        How :meth:`fit` finishes when ``early_stopping`` is set, named after
        scikit-learn's ``GridSearchCV(refit=True)``. ``True`` refits from new
        weights on every sample for the epoch count that scored best.
        ``False`` keeps the weights of that epoch, trained without the
        held-out steps, as scikit-learn's
        ``MLPClassifier(early_stopping=True)`` does. :meth:`partial_fit`
        ignores it and always takes the chosen steps on every sample, as
        scikit-learn's ``partial_fit`` ignores ``early_stopping``.
    max_partial_fit_steps : int, default=10
        The epochs :meth:`partial_fit` searches when ``early_stopping`` is
        set. An epoch is one optimizer step when the samples fit in one
        batch.
    random_state : int or None, default=None
        Seeds the initial weights and the minibatch order. With an integer
        seed, each call to :meth:`fit` starts from the same initial weights.
    device : str, default="auto"
        The torch device the network trains and predicts on, such as
        ``"cpu"``, ``"cuda"`` or ``"mps"``. ``"auto"`` takes CUDA when it is
        available, then MPS, then the CPU. The network works in float64,
        except on MPS, which has no float64, where it works in float32. The
        initial weights are drawn on the CPU, so a seed gives the same ones
        on every device.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        The class labels.
    device_ : str
        The device the network runs on, set by the first call.
    n_updates_ : int
        The number of optimizer steps taken since the model was last set up: by
        the last :meth:`fit`, plus any :meth:`partial_fit` calls after it.
        The steps of an early-stopping search count.
    n_iter_ : int
        The number of epochs of the last call to :meth:`fit`: with early
        stopping, the epochs of its final refit, or the epoch whose weights
        it kept.
    partial_fit_steps_ : int
        The optimizer steps the last :meth:`partial_fit` took on every
        sample. The steps of an early-stopping search do not count.
    parameters_ : int
        The network's weights, the numbers prediction reads.
    model_bytes_ : int
        The bytes of the network's ``state_dict`` as stored, without the
        optimizer's state or the scaler.
    """

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (32, 32),
        *,
        solver: str = "sgd",
        learning_rate: str = "constant",
        learning_rate_init: float = 0.1,
        power_t: float = 0.5,
        learning_rate_min: float = 0.0,
        momentum: float = 0.9,
        nesterov: bool = True,
        beta_1: float = 0.9,
        beta_2: float = 0.999,
        epsilon: float = 1e-8,
        weight_decay: float = 1e-5,
        batch_size: int = 32,
        max_iter: int = 100,
        tol: float = 1e-4,
        n_iter_no_change: int = 10,
        min_iter: int = 0,
        early_stopping: bool | str = False,
        validation_fraction: float = 0.2,
        validation_loss: str = "zero_one_loss",
        refit: bool = True,
        max_partial_fit_steps: int = 10,
        random_state: int | None = None,
        device: str = "auto",
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.solver = solver
        self.learning_rate = learning_rate
        self.learning_rate_init = learning_rate_init
        self.power_t = power_t
        self.learning_rate_min = learning_rate_min
        self.momentum = momentum
        self.nesterov = nesterov
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.tol = tol
        self.n_iter_no_change = n_iter_no_change
        self.min_iter = min_iter
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.validation_loss = validation_loss
        self.refit = refit
        self.max_partial_fit_steps = max_partial_fit_steps
        self.random_state = random_state
        self.device = device

    @property
    def device_(self) -> str:
        """The device the network runs on, set by the first call."""
        try:
            return self._device
        except AttributeError:
            raise AttributeError("device_ is set by the first call") from None

    def _tensor(self, array: NDArray[Any]) -> Any:
        """``array`` as a tensor on the network's device, floats in its dtype."""
        torch = _import_torch()
        tensor = torch.from_numpy(array)
        if tensor.is_floating_point():
            return tensor.to(self._device, self._dtype)
        return tensor.to(self._device)

    def _initialize(
        self,
        n_inputs: int,
        n_time: int,
        classes: NDArray[Any],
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
        self._device = resolve_device(torch, self.device)
        # MPS has no float64.
        self._dtype = torch.float32 if self._device == "mps" else torch.float64
        self._network.to(self._device, self._dtype)
        self._optimizer = self._make_optimizer(torch)
        self.classes_ = classes
        self.n_features_in_ = n_inputs
        self.n_time_features_ = n_time
        self.n_updates_ = 0
        self.samples_seen_ = 0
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
        variance = self._m2 / self._count if self._count else np.ones(X.shape[1])
        scale = np.sqrt(variance)
        # A column with zero variance keeps a scale of 1, as in scikit-learn.
        scale[scale < 10 * np.finfo(np.float64).eps] = 1.0
        scaled = (X - self._mean) / scale
        return self._tensor(np.hstack([scaled, phi]))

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
        """Take one epoch over the given samples, or stop early.

        With at most ``batch_size`` samples, as in online learning on a small
        buffer, the epoch is one step. With ``early_stopping``, the call
        instead searches how many epochs to take, as the class describes. The
        samples are taken to be ordered by step. With no samples, the call
        only sets up the model, so its first predictions come from the
        initial weights.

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
        rule = self._rule()
        self._update_scaler(inputs)
        n = inputs.shape[0]
        self.partial_fit_steps_ = 0
        if n == 0:
            return self
        features = self._inputs(inputs, time)
        targets = self._tensor(index)
        r = math.ceil(self.validation_fraction * n)
        if rule is None or n - r < 1:
            before = self.n_updates_
            self._epoch(features, targets)
            self.partial_fit_steps_ = self.n_updates_ - before
            return self
        # step: online.hold_out
        if rule == "prospective":
            rows = np.arange(n - r, n)
        else:
            rows = self._rng.choice(n, size=r, replace=False)
        held = np.zeros(n, dtype=bool)
        held[rows] = True
        # step: online.choose_steps
        chosen = self._choose_steps(features, targets, self._tensor(held))
        # step: online.refit
        before = self.n_updates_
        for _ in range(chosen):
            self._epoch(features, targets)
        self.partial_fit_steps_ = self.n_updates_ - before
        return self

    def _rule(self) -> str | None:
        """The early-stopping rule, or None, checking its settings."""
        rule = self.early_stopping
        if rule is True:
            rule = "prospective"
        if rule is False or rule is None:
            return None
        if rule not in ("prospective", "classical"):
            raise ValueError(
                "early_stopping must be False, True, 'prospective' or "
                f"'classical', not {rule!r}"
            )
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must lie strictly between 0 and 1")
        check_validation_loss(self.validation_loss)
        if (
            isinstance(self.max_partial_fit_steps, bool)
            or not isinstance(self.max_partial_fit_steps, int)
            or self.max_partial_fit_steps < 0
        ):
            raise ValueError("max_partial_fit_steps must be an integer >= 0")
        if not isinstance(self.refit, bool):
            raise ValueError(f"refit must be True or False, not {self.refit!r}")
        return str(rule)

    def _held_losses(self, features: Any, targets: Any, held: Any) -> Any:
        """Each held-out sample's ``validation_loss``, as a float64 array."""
        torch = _import_torch()
        self._network.eval()
        with torch.no_grad():
            logits = self._network(features[held]).cpu().double()
            log_proba = torch.log_softmax(logits, dim=1).numpy()
        return validation_losses(
            log_proba, targets[held].cpu().numpy(), self.validation_loss
        )

    def _held_loss(self, features: Any, targets: Any, held: Any) -> float:
        """The mean ``validation_loss`` over the held-out samples."""
        return float(np.mean(self._held_losses(features, targets, held)))

    def _choose_steps(self, features: Any, targets: Any, held: Any) -> int:
        """Search epochs on the kept samples, then restore the start.

        Returns the epoch count, from 0 to ``max_partial_fit_steps``, with the
        least held-out loss, the least such count on ties. The network, the
        optimizer state and the sample count return to where they started,
        and the search's steps stay counted in ``n_updates_``.
        """
        start = (
            copy.deepcopy(self._network.state_dict()),
            copy.deepcopy(self._optimizer.state_dict()),
            self.samples_seen_,
            self.n_updates_,
        )
        kept = ~held
        best, chosen = self._held_loss(features, targets, held), 0
        for k in range(1, self.max_partial_fit_steps + 1):
            self._epoch(features[kept], targets[kept])
            loss = self._held_loss(features, targets, held)
            if loss < best:
                best, chosen = loss, k
        searched = self.n_updates_ - start[3]
        self._network.load_state_dict(start[0])
        self._optimizer.load_state_dict(start[1])
        self.samples_seen_ = start[2]
        self.n_updates_ = start[3] + searched
        return chosen

    def _labels(self, labels: NDArray[Any]) -> NDArray[np.int64]:
        """Each label's index in ``classes_``, refusing unknown labels."""
        index = np.searchsorted(self.classes_, labels)
        if np.any(index >= self.classes_.size) or np.any(
            self.classes_[np.minimum(index, self.classes_.size - 1)] != labels
        ):
            raise ValueError("y has a label outside classes_")
        return index.astype(np.int64)

    def save(self, path: str | Path) -> None:
        """Save the learned state in the folder ``path``, to resume from.

        The network's and the optimizer's ``state_dict`` go in ``torch.pt``, and
        the other learned attributes, such as the scaler's moments and the
        random generator, in ``state.pkl``. The parameters are
        described, so :meth:`load` refuses a learner made with others.

        Parameters
        ----------
        path : str or Path
            The folder. It is created if missing.
        """
        save_state(self, path, ("_network", "_optimizer"))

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
        TorchMLPClassifier
            This learner.
        """

        def rebuild(state: dict[str, Any]) -> None:
            self._initialize(
                state["n_features_in_"], state["n_time_features_"], state["classes_"]
            )

        # The device is this machine's, which rebuild picked, not the saved one.
        load_state(self, path, rebuild, keep=("_device", "_dtype"))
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

    def _make_optimizer(self, torch: Any) -> Any:
        """The optimizer that ``solver`` names, over the network's weights."""
        params = self._network.parameters()
        if self.solver == "sgd":
            return torch.optim.SGD(
                params,
                lr=self.learning_rate_init,
                momentum=self.momentum,
                nesterov=self.nesterov,
                weight_decay=self.weight_decay,
            )
        if self.solver == "adamw":
            return torch.optim.AdamW(
                params,
                lr=self.learning_rate_init,
                betas=(self.beta_1, self.beta_2),
                eps=self.epsilon,
                weight_decay=self.weight_decay,
            )
        if self.solver == "adagrad":
            return torch.optim.Adagrad(
                params, lr=self.learning_rate_init, weight_decay=self.weight_decay
            )
        raise ValueError(
            f"solver must be 'sgd', 'adamw' or 'adagrad', not {self.solver!r}"
        )

    def _step_size(self) -> float:
        """The step size of the next step: the schedule's under SGD, else the
        constant ``learning_rate_init``."""
        if self.solver != "sgd" or self.learning_rate == "constant":
            return self.learning_rate_init
        if self.learning_rate == "invscaling":
            rate = self.learning_rate_init / (self.samples_seen_ + 1) ** self.power_t
            return max(self.learning_rate_min, rate)
        raise ValueError(
            "learning_rate must be 'constant' or 'invscaling', "
            f"not {self.learning_rate!r}"
        )

    def _epoch(self, features: Any, targets: Any) -> float:
        """One pass over the samples in shuffled minibatches.

        Returns the epoch's mean training loss over samples.
        """
        torch = _import_torch()
        order = self._rng.permutation(int(targets.shape[0]))
        self._network.train()
        total = 0.0
        for start in range(0, order.size, self.batch_size):
            batch = self._tensor(order[start : start + self.batch_size])
            for group in self._optimizer.param_groups:
                group["lr"] = self._step_size()
            self._optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(
                self._network(features[batch]), targets[batch]
            )
            loss.backward()
            self._optimizer.step()
            self.n_updates_ += 1
            self.samples_seen_ += int(batch.shape[0])
            total += float(loss.detach()) * int(batch.shape[0])
        return total / order.size

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        phi: ArrayLike | None = None,
        classes: ArrayLike | None = None,
        steps: ArrayLike | None = None,
    ) -> TorchMLPClassifier:
        """Train from new weights until the training loss stops falling.

        Each epoch is one pass over the samples in shuffled minibatches.
        Training stops when the epoch's mean loss has not fallen at least
        ``tol`` below the best so far for ``n_iter_no_change`` epochs in a
        row, or after ``max_iter`` epochs, as scikit-learn's
        ``MLPClassifier`` stops. With no samples, the call only sets up the
        model. With ``early_stopping``, training stops by the loss on
        held-out steps instead, as the class describes.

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
        TorchMLPClassifier
            This model.
        """
        if not 0 <= self.min_iter <= self.max_iter:
            raise ValueError(
                f"min_iter must be in 0..max_iter ({self.max_iter}), "
                f"not {self.min_iter}"
            )
        inputs, time = self._check(X, phi)
        labels = np.asarray(y)
        if labels.shape != (inputs.shape[0],):
            raise ValueError("y must have one label per row of X")
        if classes is None:
            if labels.size == 0:
                raise ValueError("classes must be given when y is empty")
            classes = labels
        self._initialize(inputs.shape[1], time.shape[1], np.unique(classes))
        index = self._labels(labels)
        n = inputs.shape[0]
        order = np.arange(n) if steps is None else np.asarray(steps)
        if order.shape != (n,):
            raise ValueError("steps must have one step per row of X")
        if np.any(np.diff(order) < 0):
            raise ValueError("steps must never decrease")
        rule = self._rule()
        distinct = np.unique(order)
        r = math.ceil(self.validation_fraction * distinct.size)
        if rule is None or n == 0 or distinct.size - r < 1:
            self._update_scaler(inputs)
            if n:
                self._fit_to_plateau(inputs, time, self._tensor(index))
            return self
        # step: batch.hold_out
        if rule == "prospective":
            held = order >= distinct[-r]
        else:
            held = np.isin(order, self._rng.choice(distinct, size=r, replace=False))
        # step: batch.choose_epochs
        chosen, searched, best = self._choose_epochs(inputs, time, index, order, held)
        if not self.refit:
            # step: batch.keep_best
            self._network.load_state_dict(best[0])
            self._optimizer.load_state_dict(best[1])
            self.n_iter_ = chosen
            return self
        # step: batch.refit
        self._initialize(inputs.shape[1], time.shape[1], self.classes_)
        self._update_scaler(inputs)
        features = self._inputs(inputs, time)
        targets = self._tensor(index)
        for _ in range(chosen):
            self._epoch(features, targets)
        self.n_iter_ = chosen
        self.n_updates_ += searched
        return self

    def _fit_to_plateau(
        self, inputs: NDArray[np.float64], time: NDArray[np.float64], targets: Any
    ) -> None:
        """Train until the epoch loss stops falling by ``tol``, or ``max_iter``."""
        features = self._inputs(inputs, time)
        best, stale = np.inf, 0
        while self.n_iter_ < self.max_iter and stale < self.n_iter_no_change:
            loss = self._epoch(features, targets)
            self.n_iter_ += 1
            if loss <= best - self.tol:
                best, stale = loss, 0
            else:
                stale += 1
            best = min(best, loss)

    def _choose_epochs(
        self,
        inputs: NDArray[np.float64],
        time: NDArray[np.float64],
        index: NDArray[np.int64],
        order: NDArray[Any],
        held: NDArray[np.bool_],
    ) -> tuple[int, int, Any]:
        """Train on the kept steps, and score the held-out steps each epoch.

        Returns the epoch count with the least held-out loss, the number of
        steps the search took, and the weights and optimizer state after
        that epoch.
        """
        train = ~held
        self._update_scaler(inputs[train])
        features = self._inputs(inputs, time)
        targets = self._tensor(index)
        _, position = np.unique(order[held], return_inverse=True)
        best, stale, chosen, weights = np.inf, 0, 1, None
        while self.n_iter_ < self.max_iter and stale < self.n_iter_no_change:
            kept = self._tensor(train)
            self._epoch(features[kept], targets[kept])
            self.n_iter_ += 1
            losses = self._held_losses(features, targets, self._tensor(held))
            # Each held-out step's mean loss, then their mean: uniform weights.
            per_step = np.bincount(position, weights=losses) / np.bincount(position)
            loss = float(per_step.mean())
            # Epochs before min_iter can be neither chosen nor stale.
            if self.n_iter_ < self.min_iter:
                continue
            # Patience counts epochs that fall less than tol below the best.
            stale = 0 if loss <= best - self.tol else stale + 1
            # e* is the epoch with the least held-out loss, whatever tol.
            if loss < best:
                best, chosen = loss, self.n_iter_
                weights = (
                    copy.deepcopy(self._network.state_dict()),
                    copy.deepcopy(self._optimizer.state_dict()),
                )
        return chosen, self.n_updates_, weights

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
            logits = self._network(self._inputs(inputs, time)).cpu().double()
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

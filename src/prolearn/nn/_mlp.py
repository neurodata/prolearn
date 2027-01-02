"""Multilayer perceptrons: a classifier with online updates, and a regressor."""

from __future__ import annotations

import copy
import itertools
from pathlib import Path
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from prolearn._state import load_state, save_state
from prolearn._validation import (
    check_batch_fit,
    check_early_stopping,
    check_finite,
    check_steps,
    hold_out,
    step_means,
    validation_losses,
)
from prolearn.nn._base import TorchBase
from prolearn.nn._device import resolve_device
from prolearn.nn._optim import MOMENTUM, NESTEROV, WEIGHT_DECAY, make_optimizer

_DIVERGED = (
    "training diverged: the network's parameters or predictions are not finite. "
    "Lower learning_rate_init, or scale X and phi to smaller values"
)


class _TorchMLP(TorchBase):
    """What the MLPs share: the network, and how a batch fit trains it.

    A subclass gives the training loss, :meth:`_loss`, and the held-out
    loss, :meth:`_held_losses`.
    """

    _device: str
    _dtype: Any
    _optimizer: Any
    _rng: np.random.Generator
    hidden_layer_sizes: tuple[int, ...]
    solver: str
    learning_rate: str
    learning_rate_init: float
    power_t: float
    learning_rate_min: float
    momentum: float
    nesterov: bool
    beta_1: float
    beta_2: float
    epsilon: float
    weight_decay: float
    batch_size: int
    tol: float
    n_iter_no_change: int
    validation_fraction: float
    refit: bool
    random_state: int | None
    device: str

    def _loss(self, outputs: Any, targets: Any) -> Any:
        """The mean training loss of the network's ``outputs``, a tensor."""
        raise NotImplementedError

    def _batch_weight(self, size: int, n_samples: int) -> float:
        """The factor on the mean loss of a minibatch of ``size`` samples, in
        an epoch of ``n_samples``. Here each minibatch counts the same."""
        return 1.0

    def _held_losses(
        self, features: Any, targets: Any, held: Any, mark_nan: bool = False
    ) -> Any:
        """Each held-out sample's loss, as a float64 array."""
        raise NotImplementedError

    def _tensor(self, array: NDArray[Any]) -> Any:
        """``array`` as a tensor on the network's device, floats in its dtype."""
        torch = self._import_torch()
        tensor = torch.from_numpy(array)
        if tensor.is_floating_point():
            return tensor.to(self._device, self._dtype)
        return tensor.to(self._device)

    def _set_up(
        self,
        n_inputs: int,
        n_time: int,
        n_outputs: int,
    ) -> None:
        """Draw new parameters, and forget every count and moment."""
        torch = self._import_torch()
        self._rng = np.random.default_rng(self.random_state)
        seed = int(self._rng.integers(2**63 - 1))
        sizes = [n_inputs + n_time, *self.hidden_layer_sizes, n_outputs]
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
        self.n_features_in_ = n_inputs
        self.n_time_features_ = n_time
        self.n_updates_ = 0
        self.samples_seen_ = 0
        self.n_iter_ = 0
        self._reset_scaler(n_inputs)

    def _check_widths(
        self, inputs: NDArray[np.float64], time: NDArray[np.float64]
    ) -> None:
        """Refuse columns other than those the network was set up with."""
        if inputs.shape[1] != self.n_features_in_:
            raise ValueError(f"X must have {self.n_features_in_} columns")
        if time.shape[1] != self.n_time_features_:
            raise ValueError(f"phi must have {self.n_time_features_} columns")

    def _inputs(self, X: NDArray[np.float64], phi: NDArray[np.float64]) -> Any:
        self._check_widths(X, phi)
        return self._tensor(np.hstack([self._scaled(X), phi]))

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
        # As scikit-learn's estimators do, before any state changes.
        check_finite(inputs, "X")
        check_finite(time, "phi")
        return inputs, time

    def _check_converged(self) -> None:
        """Refuse parameters that are not finite, as scikit-learn's fit does."""
        torch = self._import_torch()
        if not all(bool(torch.isfinite(p).all()) for p in self._network.parameters()):
            raise ValueError(_DIVERGED)

    def _make_optimizer(self, torch: Any) -> Any:
        """The optimizer that ``solver`` names, over the network's weights."""
        return make_optimizer(
            torch,
            self.solver,
            self._network.parameters(),
            lr=self.learning_rate_init,
            weight_decay=self.weight_decay,
            momentum=self.momentum,
            nesterov=self.nesterov,
            betas=(self.beta_1, self.beta_2),
            eps=self.epsilon,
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
        order = self._rng.permutation(int(targets.shape[0]))
        self._network.train()
        total = 0.0
        for start in range(0, order.size, self.batch_size):
            batch = self._tensor(order[start : start + self.batch_size])
            for group in self._optimizer.param_groups:
                group["lr"] = self._step_size()
            self._optimizer.zero_grad()
            loss = self._loss(self._network(features[batch]), targets[batch])
            (self._batch_weight(batch.shape[0], order.size) * loss).backward()
            self._optimizer.step()
            self.n_updates_ += 1
            self.samples_seen_ += int(batch.shape[0])
            total += float(loss.detach()) * int(batch.shape[0])
        return total / order.size

    def _train(
        self,
        inputs: NDArray[np.float64],
        time: NDArray[np.float64],
        values: NDArray[Any],
        order: NDArray[Any],
        rule: str | None,
        n_outputs: int,
    ) -> None:
        """Train a network just set up, as :meth:`fit` describes.

        ``values`` holds each sample's target, as :meth:`_loss` reads it.
        """
        # step: batch.hold_out
        held = (
            None
            # With no epoch to take, there is none to choose.
            if rule is None or self.max_iter == 0
            else hold_out(order, self.validation_fraction, rule, self._rng)
        )
        if held is None:
            self._update_scaler(inputs)
            if inputs.shape[0]:
                self._fit_to_plateau(inputs, time, self._tensor(values))
            self._check_converged()
            return
        # step: batch.choose_epochs
        chosen, searched, best = self._choose_epochs(inputs, time, values, order, held)
        if not self.refit:
            # step: batch.keep_best
            self._network.load_state_dict(best[0])
            self._optimizer.load_state_dict(best[1])
            self.n_iter_ = chosen
            self._check_converged()
            return
        # step: batch.iterate
        self._set_up(inputs.shape[1], time.shape[1], n_outputs)
        self._update_scaler(inputs)
        features = self._inputs(inputs, time)
        targets = self._tensor(values)
        for _ in range(chosen):
            self._epoch(features, targets)
        self.n_iter_ = chosen
        self.n_updates_ += searched
        self._check_converged()

    def _fit_to_plateau(
        self, inputs: NDArray[np.float64], time: NDArray[np.float64], targets: Any
    ) -> None:
        """Train until the epoch loss stops falling by ``tol``, or ``max_iter``."""
        features = self._inputs(inputs, time)
        best, stale = np.inf, 0
        while self.n_iter_ < self.max_iter and stale < self.n_iter_no_change:
            loss = self._epoch(features, targets)
            self.n_iter_ += 1
            stale = 0 if loss <= best - self.tol else stale + 1
            best = min(best, loss)

    def _choose_epochs(
        self,
        inputs: NDArray[np.float64],
        time: NDArray[np.float64],
        values: NDArray[Any],
        order: NDArray[Any],
        held: NDArray[np.bool_],
    ) -> tuple[int, int, Any]:
        """Train on the kept steps, and score the held-out steps each epoch.

        Returns the epoch count with the least held-out loss, the number of
        steps the search took, and the weights and optimizer state after
        that epoch. An epoch whose held-out predictions hold NaN is never
        chosen, and a search with no other epoch is refused.
        """
        train = ~held
        self._update_scaler(inputs[train])
        features = self._inputs(inputs, time)
        targets = self._tensor(values)
        best, stale, chosen, weights = np.inf, 0, 1, None
        while self.n_iter_ < self.max_iter and stale < self.n_iter_no_change:
            kept = self._tensor(train)
            self._epoch(features[kept], targets[kept])
            self.n_iter_ += 1
            losses = self._held_losses(features, targets, self._tensor(held), True)
            # Each held-out step's mean loss, then their mean: uniform weights.
            loss = float(step_means(order[held], losses).mean())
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
        if weights is None:
            raise ValueError(_DIVERGED)
        return chosen, self.n_updates_, weights


class TorchMLPClassifier(_TorchMLP):
    r"""A multilayer perceptron classifier, trained by SGD, AdamW or AdaGrad.

    :ref:`The MLP's page <arch-mlp>` gives its equations, and
    :ref:`the update subroutine <update>` how early stopping trains it. The
    symbols below are that page's.

    Inputs ``X`` are standardized inside the model, and time features passed as
    ``phi`` are not. :meth:`fit` uses the mean and variance of the samples it
    trains on. :meth:`partial_fit` keeps running ones, updated from the samples
    each call receives, as scikit-learn's ``StandardScaler`` does. A column with
    zero variance is centered and keeps a scale of 1.

    Parameters
    ----------
    hidden_layer_sizes : tuple of int, default=(32, 32)
        The width of each hidden layer, :math:`D_z`, one entry per layer.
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
        model keeps adapting to a target that changes.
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
        The most epochs :meth:`fit` takes, :math:`I`.
    tol : float, default=1e-4
        The least fall in the loss :meth:`fit` stops by, below the best so
        far, that counts as an improvement, :math:`\delta`. A fall of exactly
        ``tol`` counts, as in scikit-learn.
    n_iter_no_change : int, default=10
        :meth:`fit` stops after this many epochs in a row without an
        improvement, :math:`I_{\mathrm p}`. :meth:`partial_fit` ignores it
        and ``tol``.
    min_iter : int, default=0
        Under ``early_stopping``, :meth:`fit` chooses no fewer epochs than
        this, :math:`I_0`, and the epochs before it do not count against
        ``n_iter_no_change``. It must not exceed ``max_iter``.
        :meth:`partial_fit` ignores it.
    early_stopping : {False, "prospective", "classical"}, default=False
        How to choose the number of epochs. With ``False``, :meth:`fit` stops
        by the training loss and :meth:`partial_fit` takes one epoch.
        ``"prospective"`` runs :ref:`the update subroutine <update>`, which
        holds out the latest steps. ``True`` means the same.
        ``"classical"`` draws the held-out steps at random.

        Both methods hold out whole steps, and average the loss within each
        step, then over steps. With too few steps to hold out, :meth:`fit`
        stops by the training loss. :meth:`partial_fit` starts from the
        current parameters, and searches from 0 to ``max_partial_fit_steps``
        epochs, with no patience. With too few steps to hold out, it takes
        one epoch.
    validation_fraction : float, default=0.2
        The share of steps held out when ``early_stopping`` is set,
        :math:`v`.
    validation_loss : {"zero_one_loss", "log_loss"}, default="zero_one_loss"
        The loss ``early_stopping`` scores on the held-out samples,
        :math:`\ell^{\mathrm o}`, named as in ``sklearn.metrics``.
        ``"zero_one_loss"`` counts a sample whose most probable class is not
        its label. ``"log_loss"`` is the cross-entropy. Training minimizes the
        cross-entropy either way.
    refit : bool, default=True
        How :meth:`fit` finishes when ``early_stopping`` is set, named after
        scikit-learn's ``GridSearchCV(refit=True)``. ``True`` trains from new
        parameters on every sample for the epoch count that scored best.
        ``False`` keeps the parameters of that epoch, trained and
        standardized without the held-out steps, as scikit-learn's
        ``MLPClassifier(early_stopping=True)`` does. :meth:`partial_fit`
        ignores it and always takes the chosen steps on every sample.
    max_partial_fit_steps : int, default=10
        The epochs :meth:`partial_fit` searches when ``early_stopping`` is
        set. An epoch is one optimizer step when the samples fit in one
        batch.
    random_state : int or None, default=None
        Seeds the initial parameters and the minibatch order. With an integer
        seed, each call to :meth:`fit` starts from the same parameters.
    device : str, default="cpu"
        The torch device the network trains and predicts on, such as
        ``"cpu"``, ``"cuda"`` or ``"mps"``. ``"auto"`` takes CUDA when it is
        available, then MPS, then the CPU. The initial parameters are drawn on
        the CPU, so a seed gives the same ones on every device. This network
        is small, so the CPU is its default. It works in float64, except on
        MPS, which has no float64, where it works in float32.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        The class labels.
    device_ : str
        The device the network runs on, set when the network is set up.
    n_updates_ : int
        The number of optimizer steps taken since the model was last set up: by
        the last :meth:`fit`, plus any :meth:`partial_fit` calls after it.
        The steps of an early-stopping search count.
    n_iter_ : int
        The number of epochs of the last call to :meth:`fit`: with early
        stopping, the epochs trained on every sample, or the epoch whose
        parameters it kept.
    partial_fit_steps_ : int
        The optimizer steps the last :meth:`partial_fit` took on every
        sample. The steps of an early-stopping search do not count.
    parameters_ : int
        The number of parameters prediction reads.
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
        momentum: float = MOMENTUM,
        nesterov: bool = NESTEROV,
        beta_1: float = 0.9,
        beta_2: float = 0.999,
        epsilon: float = 1e-8,
        weight_decay: float = WEIGHT_DECAY,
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
        device: str = "cpu",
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

    def _initialize(self, n_inputs: int, n_time: int, classes: NDArray[Any]) -> None:
        self._set_up(n_inputs, n_time, classes.size)
        self.classes_ = classes

    def _loss(self, outputs: Any, targets: Any) -> Any:
        """The mean cross-entropy."""
        return self._import_torch().nn.functional.cross_entropy(outputs, targets)

    def partial_fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        phi: ArrayLike | None = None,
        classes: ArrayLike | None = None,
        steps: ArrayLike | None = None,
    ) -> TorchMLPClassifier:
        """Take one epoch over the given samples, or stop early.

        With at most ``batch_size`` samples, as in online learning on a small
        buffer, the epoch is one step. With ``early_stopping``, the call
        instead searches how many epochs to take, as the class describes.
        With no samples, the call only sets up the model, so its first
        predictions come from the initial weights.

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
        steps : array-like of shape (n_samples,), optional
            The step of each sample, nondecreasing. By default, each sample is
            its own step. Only ``early_stopping`` uses it.

        Returns
        -------
        TorchMLPClassifier
            This model.

        Raises
        ------
        ValueError
            If ``X`` or ``phi`` holds NaN or infinity.
        """
        inputs, time = self._check(X, phi)
        labels = np.asarray(y)
        if labels.shape != (inputs.shape[0],):
            raise ValueError("y must have one label per row of X")
        order = check_steps(inputs.shape[0], steps)
        if not hasattr(self, "classes_"):
            if classes is None:
                raise ValueError("classes must be given on the first call")
            self._initialize(inputs.shape[1], time.shape[1], np.unique(classes))
        self._check_widths(inputs, time)
        index = self._labels(labels)
        rule = self._rule()
        self._update_scaler(inputs)
        n = inputs.shape[0]
        self.partial_fit_steps_ = 0
        if n == 0:
            return self
        features = self._inputs(inputs, time)
        targets = self._tensor(index)
        # step: online.hold_out
        held = (
            None
            if rule is None
            else hold_out(order, self.validation_fraction, rule, self._rng)
        )
        if held is None:
            before = self.n_updates_
            self._epoch(features, targets)
            self.partial_fit_steps_ = self.n_updates_ - before
            return self
        # step: online.choose_steps
        chosen = self._choose_steps(features, targets, order, held)
        # step: online.iterate
        before = self.n_updates_
        for _ in range(chosen):
            self._epoch(features, targets)
        self.partial_fit_steps_ = self.n_updates_ - before
        return self

    def _rule(self) -> str | None:
        """The early-stopping rule, or None, checking its settings."""
        rule = check_early_stopping(
            self.early_stopping,
            self.validation_fraction,
            self.validation_loss,
            self.refit,
        )
        steps = self.max_partial_fit_steps
        if rule is not None and (
            isinstance(steps, bool) or not isinstance(steps, int) or steps < 0
        ):
            raise ValueError("max_partial_fit_steps must be an integer >= 0")
        return rule

    def _held_losses(
        self, features: Any, targets: Any, held: Any, mark_nan: bool = False
    ) -> Any:
        """Each held-out sample's ``validation_loss``, as a float64 array.

        The 0-1 loss takes a NaN prediction for the first class. With
        ``mark_nan``, such a sample's loss is NaN instead.
        """
        torch = self._import_torch()
        self._network.eval()
        with torch.no_grad():
            logits = self._network(features[held]).cpu().double()
            log_proba = torch.log_softmax(logits, dim=1).numpy()
        losses = validation_losses(
            log_proba, targets[held].cpu().numpy(), self.validation_loss
        )
        if mark_nan:
            losses[np.isnan(log_proba).any(axis=1)] = np.nan
        return losses

    def _choose_steps(
        self,
        features: Any,
        targets: Any,
        order: NDArray[Any],
        held: NDArray[np.bool_],
    ) -> int:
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
        kept, out = self._tensor(~held), self._tensor(held)

        def held_loss() -> float:
            # Each held-out step's mean loss, then their mean: uniform weights.
            losses = self._held_losses(features, targets, out)
            return float(step_means(order[held], losses).mean())

        best = held_loss()
        chosen = 0
        for k in range(1, self.max_partial_fit_steps + 1):
            self._epoch(features[kept], targets[kept])
            loss = held_loss()
            if loss < best:
                best, chosen = loss, k
        searched = self.n_updates_ - start[3]
        self._network.load_state_dict(start[0])
        self._optimizer.load_state_dict(start[1])
        self.samples_seen_ = start[2]
        self.n_updates_ = start[3] + searched
        return chosen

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

        Raises
        ------
        ValueError
            If ``X`` or ``phi`` holds NaN or infinity, or if training diverges,
            so that the parameters, or every epoch's held-out predictions, are
            not finite.
        """
        self._check_min_iter()
        inputs, time = self._check(X, phi)
        n = inputs.shape[0]
        labels, found, order = check_batch_fit(n, y, classes, steps)
        self._initialize(inputs.shape[1], time.shape[1], found)
        index = self._labels(labels)
        rule = self._rule()
        self._train(inputs, time, index, order, rule, found.size)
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
            The probabilities, in the order of ``classes_``.

        Raises
        ------
        ValueError
            If ``X`` or ``phi`` holds NaN or infinity.
        """
        torch = self._import_torch()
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

        Raises
        ------
        ValueError
            If ``X`` or ``phi`` holds NaN or infinity.
        """
        proba = self.predict_proba(X, phi=phi)
        return self.classes_[np.argmax(proba, axis=1)]


class TorchMLPRegressor(_TorchMLP):
    r"""A multilayer perceptron regressor, trained on the squared error.

    The network is :class:`TorchMLPClassifier`'s with one linear output,
    which estimates the mean of :math:`y` given the inputs and the time
    features. :ref:`The agent's page <regression>` gives what changes from
    classification. Targets are not scaled, so ``learning_rate_init`` suits
    targets with a variance near 1.

    Parameters
    ----------
    hidden_layer_sizes, batch_size, max_iter, tol, n_iter_no_change, min_iter
        The network's hidden layers and how long it trains, as in
        :class:`TorchMLPClassifier`.
    solver, learning_rate, learning_rate_init, power_t, learning_rate_min
        The optimizer and its step size, as in :class:`TorchMLPClassifier`.
    momentum, nesterov, beta_1, beta_2, epsilon, weight_decay
        The optimizer's other settings, as in :class:`TorchMLPClassifier`.
    early_stopping, validation_fraction, refit
        As in :class:`TorchMLPClassifier`. The held-out steps are scored by
        the squared error.
    random_state, device
        As in :class:`TorchMLPClassifier`.

    Attributes
    ----------
    device_ : str
        The device the network runs on, set when the network is set up.
    n_updates_ : int
        The number of optimizer steps the last :meth:`fit` took, with those
        of an early-stopping search.
    n_iter_ : int
        The number of epochs of the last :meth:`fit`, as in
        :class:`TorchMLPClassifier`.
    parameters_ : int
        The number of parameters prediction reads.
    model_bytes_ : int
        The bytes of the network's ``state_dict`` as stored.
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
        momentum: float = MOMENTUM,
        nesterov: bool = NESTEROV,
        beta_1: float = 0.9,
        beta_2: float = 0.999,
        epsilon: float = 1e-8,
        weight_decay: float = WEIGHT_DECAY,
        batch_size: int = 32,
        max_iter: int = 100,
        tol: float = 1e-4,
        n_iter_no_change: int = 10,
        min_iter: int = 0,
        early_stopping: bool | str = False,
        validation_fraction: float = 0.2,
        refit: bool = True,
        random_state: int | None = None,
        device: str = "cpu",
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
        self.refit = refit
        self.random_state = random_state
        self.device = device

    def _loss(self, outputs: Any, targets: Any) -> Any:
        """The mean squared error."""
        # step: regression.learn
        return self._import_torch().nn.functional.mse_loss(outputs[:, 0], targets)

    def _batch_weight(self, size: int, n_samples: int) -> float:
        """The minibatch's size over a full one's, so each sample counts the same.

        The squared error's gradient has no bound, so a full step on the mean
        over a short last minibatch could throw the network far off.
        """
        # step: regression.learn
        return size / min(self.batch_size, n_samples)

    def _outputs(self, features: Any) -> NDArray[np.float64]:
        """The network's output for each row of ``features``."""
        self._network.eval()
        with self._import_torch().no_grad():
            return self._network(features)[:, 0].cpu().double().numpy()

    def _held_losses(
        self, features: Any, targets: Any, held: Any, mark_nan: bool = False
    ) -> Any:
        """Each held-out sample's squared error, NaN where the output is."""
        # step: regression.early_stop
        truth = targets[held].cpu().double().numpy()
        return (self._outputs(features[held]) - truth) ** 2

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        phi: ArrayLike | None = None,
        steps: ArrayLike | None = None,
    ) -> TorchMLPRegressor:
        """Train from new parameters, as :meth:`TorchMLPClassifier.fit` does.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs, ordered by step.
        y : array-like of shape (n_samples,)
            The targets, real numbers.
        phi : array-like of shape (n_samples, n_time_features), optional
            The time features of each sample.
        steps : array-like of shape (n_samples,), optional
            The step of each sample, nondecreasing, used by
            ``early_stopping`` to hold out whole steps. By default each row
            is its own step.

        Returns
        -------
        TorchMLPRegressor
            This model.

        Raises
        ------
        ValueError
            If ``X``, ``y`` or ``phi`` holds NaN or infinity, or if training
            diverges.
        """
        self._check_min_iter()
        inputs, time = self._check(X, phi)
        targets = np.asarray(y, dtype=np.float64)
        if targets.shape != (inputs.shape[0],):
            raise ValueError("y must have one target per row of X")
        check_finite(targets, "y")
        order = check_steps(inputs.shape[0], steps)
        rule = check_early_stopping(
            self.early_stopping, self.validation_fraction, refit=self.refit
        )
        self._set_up(inputs.shape[1], time.shape[1], 1)
        self._train(inputs, time, targets, order, rule, 1)
        return self

    def partial_fit(
        self, X: ArrayLike, y: ArrayLike, *, phi: ArrayLike | None = None
    ) -> TorchMLPRegressor:
        """Train for one more epoch on these samples, as scikit-learn's does.

        The first call, if :meth:`fit` has not run, draws new parameters. The
        epoch takes one optimizer step per ``batch_size`` samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs, in any order.
        y : array-like of shape (n_samples,)
            The targets, real numbers.
        phi : array-like of shape (n_samples, n_time_features), optional
            The time features of each sample.

        Returns
        -------
        TorchMLPRegressor
            This model.

        Raises
        ------
        ValueError
            If ``X``, ``y`` or ``phi`` holds NaN or infinity, or if training
            diverges.
        """
        inputs, time = self._check(X, phi)
        targets = np.asarray(y, dtype=np.float64)
        if targets.shape != (inputs.shape[0],):
            raise ValueError("y must have one target per row of X")
        check_finite(targets, "y")
        if hasattr(self, "_network"):
            self._check_widths(inputs, time)
        else:
            self._set_up(inputs.shape[1], time.shape[1], 1)
        self._update_scaler(inputs)
        self._epoch(self._inputs(inputs, time), self._tensor(targets))
        self._check_converged()
        return self

    def predict(
        self, X: ArrayLike, *, phi: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        """Return the estimated mean of each sample's target.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The inputs.
        phi : array-like of shape (n_samples, n_time_features), optional
            The time features of each sample.

        Returns
        -------
        ndarray of shape (n_samples,)
            The predictions.

        Raises
        ------
        ValueError
            If ``X`` or ``phi`` holds NaN or infinity.
        """
        if not hasattr(self, "_network"):
            raise RuntimeError("call fit before predicting")
        # step: regression.decide
        return self._outputs(self._inputs(*self._check(X, phi)))

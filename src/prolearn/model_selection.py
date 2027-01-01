"""Evaluate a learner over the time of a stream.

:func:`evaluate_over_time` runs a learner through a stream step by step. At
each checkpoint it estimates the learner's prospective risk on futures
drawn from that checkpoint, and its instantaneous risk on the current step,
and records the meter's readings. Its records form the ``series`` of a
result file. The docs' Algorithms section gives the loop as pseudocode,
and the comments ``# step: ...`` mark where each of its steps runs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from prolearn.resources import ResourceMeter

__all__ = ["evaluate_over_time"]


LOSSES = ("zero_one_loss", "squared_error")


def _sample_losses(
    predicted: NDArray[Any], truth: NDArray[Any], loss: str
) -> NDArray[np.float64]:
    """Each sample's loss: 1 or 0 for a wrong or right label, or the squared
    error."""
    if predicted.shape != truth.shape:
        raise ValueError(
            f"predict must return one value per sample, shape {truth.shape}, "
            f"not {predicted.shape}"
        )
    if loss == "zero_one_loss":
        return (predicted != truth).astype(np.float64)
    # Converted first, since the difference of unsigned integers wraps around.
    return (predicted.astype(np.float64) - truth.astype(np.float64)) ** 2


def _prospective_risk(
    losses: NDArray[np.float64],
    offset: NDArray[np.int64],
    future: NDArray[np.int64],
    weights: NDArray[np.float64],
) -> float:
    """Average over futures of the weighted loss over future steps.

    A step's loss is the mean of its samples' ``losses``. Steps
    with no samples are left out, and the weights renormalized over the rest.
    A future index with no samples at all, such as a gap in the indices, or
    with samples only at offsets of zero weight, is left out of the average.
    """
    horizon = weights.size
    n_futures = int(future.max()) + 1
    cell = future * horizon + (offset - 1)
    size = n_futures * horizon
    count = np.bincount(cell, minlength=size).reshape(n_futures, horizon)
    errors = np.bincount(cell, weights=losses, minlength=size)
    errors = errors.reshape(n_futures, horizon)
    present = count > 0
    rate = np.divide(errors, count, out=np.zeros_like(errors), where=present)
    mass = (present * weights).sum(axis=1)
    drawn = mass > 0
    if not np.any(drawn):
        raise ValueError("the futures have no sample at an offset with weight")
    return float(np.mean((rate * weights).sum(axis=1)[drawn] / mass[drawn]))


def evaluate_over_time(
    estimator: Any,
    X: ArrayLike,
    y: ArrayLike,
    t: ArrayLike,
    futures: dict[str, NDArray[Any]],
    weights: Any,
    *,
    mode: Literal["online", "batch"] = "online",
    buffer_size: int = 8,
    buffer_unit: Literal["steps", "samples"] = "steps",
    classes: ArrayLike | None = None,
    loss: Literal["zero_one_loss", "squared_error"] = "zero_one_loss",
    meter: ResourceMeter | None = None,
    callback: Callable[[dict[str, Any]], object] | None = None,
    on_checkpoint: Callable[[dict[str, Any]], object] | None = None,
    on_predictions: Callable[[dict[str, Any]], object] | None = None,
    resume: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    r"""Run an agent through a stream, and evaluate it at checkpoints.

    :ref:`The agent <the-learner>` gives the loop and its two modes, and
    :ref:`the evals page <evals>` defines prospective risk, :math:`\hat R_t`.

    A checkpoint at :math:`t = 0` scores the untrained agent, before any data.
    At each later checkpoint, before the update, the agent predicts the step's
    own samples with the state from step :math:`t - 1`, which gives the
    instantaneous risk. A batch agent that has not yet fit on any sample has
    none, since its state is then the one checkpoint 0 scores. After the update,
    it predicts every future drawn from :math:`t`, which gives the prospective
    risk.

    Each online update is one ``partial_fit`` call. At a step with no samples it
    makes none. Each batch update is one ``fit`` call with ``span=(1, t)``, so
    time features that fit a window reach step :math:`t` even when it has no
    samples. A batch agent with ``update_context(X, y, *, t)``, such as
    :class:`prolearn.nn.TorchTransformerClassifier`, takes each step's new
    samples between checkpoints into the context it predicts from, with no
    change to its parameters.

    Parameters
    ----------
    estimator : object
        An agent with ``predict(X, *, t)``, and ``partial_fit(X, y, *, t,
        classes)`` for online mode or ``fit(X, y, *, t, span, classes)`` for
        batch mode, such as
        :class:`prolearn.prospective.ProspectiveClassifier`. With
        ``loss="squared_error"`` it gets no ``classes``, as
        :class:`prolearn.prospective.ProspectiveRegressor` takes none. It is
        trained in place.
    X : array-like of shape (n_samples, n_features)
        The stream's inputs, ordered by step.
    y : array-like of shape (n_samples,)
        The stream's labels, or its targets under ``"squared_error"``.
    t : array-like of shape (n_samples,)
        The step of each sample, from 1, nondecreasing.
    futures : dict
        The futures from a generator in :mod:`prolearn.datasets`, with
        ``"X"``, ``"y"``, ``"t"``, ``"checkpoint"`` and ``"future"``. Their
        checkpoints are the steps evaluated, and may include 0.
    weights : object
        The weights over offsets, such as
        :class:`prolearn.weights.UniformWeights`. Their horizon must match
        the futures'.
    mode : {"online", "batch"}, default="online"
        How the agent is trained.
    buffer_size : int, default=8
        How much of the latest data each online update receives,
        :math:`N_{\mathrm{m}}`, in ``buffer_unit``. Batch mode ignores it.
    buffer_unit : {"steps", "samples"}, default="steps"
        What ``buffer_size`` counts. ``"steps"`` keeps every sample of the
        latest ``buffer_size`` steps, and a step with no samples counts.
        ``"samples"`` keeps the latest ``buffer_size`` samples, or all of the
        step's new samples if there are more, as the context agents and the
        adaptive random forest do. The two agree with one sample per step.
    classes : array-like, optional
        Every label. By default, the labels found in the stream and futures.
        Regression has none, so ``loss="squared_error"`` refuses them.
    loss : {"zero_one_loss", "squared_error"}, default="zero_one_loss"
        What both risks average: whether a label is wrong, or the squared
        error of a prediction.
    meter : ResourceMeter, optional
        The meter for every call. By default, a new one with its default
        switches.
    callback : callable, optional
        Called after each step, from step 0, with one flat dict: ``step``,
        ``progress/n_steps`` (the last step), and the training FLOPs and
        seconds so far as ``train/flops`` and ``train/seconds``. At a
        checkpoint it also has ``eval/prospective_risk`` and, at a step with
        samples, ``eval/instantaneous_risk``. A reading that is absent has
        no key. It reads :meth:`~prolearn.resources.ResourceMeter.totals`
        and runs outside every metered call, so it changes no count of
        FLOPs, seconds or updates. Memory it allocates can raise the peak
        memory readings. Its return value is ignored.
    on_checkpoint : callable, optional
        Called after each checkpoint with that checkpoint's record, as the
        returned list holds it, so a caller can save the series so far. It
        runs outside every metered call, as ``callback`` does. Its return
        value is ignored.
    on_predictions : callable, optional
        Called after each checkpoint, before ``on_checkpoint``, with a dict
        of that checkpoint's predictions: ``t``; ``predictions``, one
        per future drawn from :math:`t`, in the order of the futures' rows;
        and ``instantaneous``, one per sample of step :math:`t`, or ``None``
        when there is no instantaneous risk. Each is a list. It runs outside
        every metered call. Its return value is ignored.
    resume : sequence of dict, optional
        The records of the first checkpoints, which a stopped run finished,
        as ``on_checkpoint`` got them. The run picks up after the last of
        them, and ``meter`` must already hold the training totals it had
        then, from :meth:`~prolearn.resources.ResourceMeter.load_state_dict`.
        In batch mode, the agent, made afresh with the same seed, is refit
        without metering on every sample to that checkpoint, which gives back
        the state the stopped run had. In online mode, its state depends on
        every update before it, so the caller must already have loaded the
        state it saved at that checkpoint, as with ``load``. The online
        buffer is rebuilt from the stream. ``callback`` gets each restored
        checkpoint first, from its record, so a tracker that starts the run
        over still draws its whole curve. ``on_checkpoint`` is not called
        for them. When they cover every checkpoint, they are returned as
        they are, and the agent is not fit.

    Returns
    -------
    list of dict
        One record per checkpoint, with ``t``, ``prospective_risk``,
        ``instantaneous_risk`` and the meter's readings, as the ``series``
        of a result file. Instantaneous risk is ``None`` at a step with no
        samples. In batch mode each record also has ``epochs``, the epochs
        of that checkpoint's fit, or ``None`` when none was made.
    """
    if mode not in ("online", "batch"):
        raise ValueError(f"mode must be 'online' or 'batch', not {mode!r}")
    batch = mode == "batch"
    if (
        isinstance(buffer_size, bool)
        or not isinstance(buffer_size, int)
        or buffer_size < 1
    ):
        raise ValueError(f"buffer_size must be an integer >= 1, not {buffer_size!r}")
    if buffer_unit not in ("steps", "samples"):
        raise ValueError(
            f"buffer_unit must be 'steps' or 'samples', not {buffer_unit!r}"
        )
    if loss not in LOSSES:
        raise ValueError(f"loss must be one of {LOSSES}, not {loss!r}")
    if not batch and not hasattr(estimator, "partial_fit"):
        raise ValueError("the estimator has no partial_fit: pass mode='batch'")
    if loss == "squared_error" and classes is not None:
        raise ValueError("classes needs loss='zero_one_loss'")
    inputs = np.asarray(X, dtype=np.float64)
    labels = np.asarray(y)
    steps = np.asarray(t, dtype=np.int64)
    if steps.size and (steps[0] < 1 or np.any(np.diff(steps) < 0)):
        raise ValueError("t must start at 1 or later and never decrease")
    w = np.asarray(weights.to_array(), dtype=np.float64)
    checkpoint_of = np.asarray(futures["checkpoint"], dtype=np.int64)
    offset_of = np.asarray(futures["t"], dtype=np.int64) - checkpoint_of
    if np.any(offset_of < 1) or np.any(offset_of > w.size):
        raise ValueError("the futures' horizon must match the weights'")
    checkpoints = np.unique(checkpoint_of)
    # What each update is told beside the samples: a classifier, every label.
    known: dict[str, Any] = {}
    if loss == "zero_one_loss":
        if classes is None:
            classes = np.unique(np.concatenate([labels, np.asarray(futures["y"])]))
        known["classes"] = classes
    meter = meter if meter is not None else ResourceMeter()
    n_steps = int(max(steps.max(initial=0), checkpoints.max(initial=0)))
    # Each step's rows: [starts[s], starts[s + 1]).
    starts = np.searchsorted(steps, np.arange(1, n_steps + 2))
    restored = list(resume or [])
    if restored:
        times = [record["t"] for record in restored]
        if times != checkpoints[: len(times)].tolist():
            raise ValueError(
                f"resume must hold the first checkpoints in order, not {times}"
            )

    def online_buffer(s: int) -> NDArray[np.int64]:
        # The rows an online update at step s >= 1 receives.
        end = int(starts[s])
        if buffer_unit == "steps":
            return np.arange(starts[max(s - buffer_size, 0)], end)
        n_new = end - int(starts[s - 1])
        return np.arange(max(end - max(buffer_size, n_new), 0), end)

    def report(
        s: int,
        prospective: float | None = None,
        instantaneous: float | None = None,
        totals: dict[str, Any] | None = None,
    ) -> None:
        if callback is None:
            return
        update: dict[str, Any] = {"step": s, "progress/n_steps": n_steps}
        for name, reading in (totals or meter.totals()).items():
            if reading["status"] != "absent":
                update["train/" + name.removeprefix("train_")] = reading["value"]
        if prospective is not None:
            update["eval/prospective_risk"] = prospective
        if instantaneous is not None:
            update["eval/instantaneous_risk"] = instantaneous
        callback(update)

    def learn(rows: NDArray[np.int64], *, refit: bool, now: int = 0) -> None:
        # A fit starts its count of updates from zero. A batch fit at step
        # now has seen steps 1 to now, whether or not they hold samples.
        before = 0 if refit else (_count(estimator, "n_updates_") or 0)
        with meter.measure("learn"):
            if refit and now:
                estimator.fit(
                    inputs[rows],
                    labels[rows],
                    t=steps[rows],
                    span=(1, now),
                    **known,
                )
            else:
                call = estimator.fit if refit else estimator.partial_fit
                call(inputs[rows], labels[rows], t=steps[rows], **known)
            after = _count(estimator, "n_updates_")
            if after is not None:
                meter.add_updates(after - before)
        _declare_flops(meter, estimator)

    series: list[dict[str, Any]] = restored
    for record in restored if callback is not None else []:
        # A tracker may start a resumed run over, so it gets the curve so far.
        totals = {name: record[name] for name in ("train_flops", "train_seconds")}
        report(
            record["t"],
            record["prospective_risk"],
            record["instantaneous_risk"],
            totals,
        )
    if len(restored) == checkpoints.size:
        return series
    if restored:
        # A batch learner fit at each checkpoint, last on every sample to
        # this one. Its seed fixes the fit, so fitting again gives back its
        # state. The meter's totals already hold that fit.
        first = int(restored[-1]["t"]) + 1
        if batch:
            buffer = np.arange(starts[first - 1], dtype=np.int64)
            if first > 1:
                estimator.fit(
                    inputs[buffer],
                    labels[buffer],
                    t=steps[buffer],
                    span=(1, first - 1),
                    **known,
                )
            else:
                estimator.fit(inputs[buffer], labels[buffer], t=steps[buffer], **known)
        else:
            # An online learner's state was loaded by the caller. Its buffer
            # comes from the stream at each step.
            buffer = np.arange(0, dtype=np.int64)
    else:
        # Set up the parameters before step 1.
        first = 0
        learn(np.arange(0, dtype=np.int64), refit=batch)
        buffer = np.arange(0, dtype=np.int64)
    # Whether a batch learner has fit on any sample. Before that it holds the
    # untrained parameters, which checkpoint 0 scores, so it has no
    # instantaneous risk.
    fitted = bool(buffer.size)
    for s in range(first, n_steps + 1):
        # Step 0 has no samples, and evaluates the untrained parameters.
        new = np.arange(starts[s - 1] if s else 0, starts[s] if s else 0)
        evaluated = bool(np.isin(s, checkpoints))
        instantaneous = None
        guess = None
        if evaluated and new.size and (fitted or not batch):
            with meter.measure("decide", n_samples=new.size):
                guess = estimator.predict(inputs[new], t=steps[new])
            _declare_flops(meter, estimator)
            losses = _sample_losses(np.asarray(guess), labels[new], loss)
            instantaneous = float(losses.mean())
        epochs = None
        if s and batch:
            refit = evaluated and bool(buffer.size + new.size)
            with meter.measure("perceive"):
                # step: batch.perceive
                # step: batch_transformer.perceive
                buffer = np.concatenate([buffer, new])
                if not refit and new.size and hasattr(estimator, "update_context"):
                    estimator.update_context(inputs[new], labels[new], t=steps[new])
                # Appending and copying samples do no arithmetic.
                meter.add_flops(0, status="measured")
            if refit:
                # step: batch.learn
                learn(buffer, refit=True, now=s)
                epochs = _count(estimator, "n_iter_")
                fitted = True
        elif s:
            with meter.measure("perceive"):
                # step: online.perceive
                # step: online_transformer.perceive
                buffer = online_buffer(s)
                meter.add_flops(0, status="measured")
            if new.size:
                # step: online.learn
                # A step with no samples leaves the parameters as they are.
                learn(buffer, refit=False)
        if not evaluated:
            report(s)
            continue
        rows = checkpoint_of == s
        future_X = np.asarray(futures["X"], dtype=np.float64)[rows]
        future_t = np.asarray(futures["t"], dtype=np.int64)[rows]
        with meter.measure("decide", n_samples=int(rows.sum())):
            # step: online.decide
            # step: batch.decide
            predicted = estimator.predict(future_X, t=future_t)
        _declare_flops(meter, estimator)
        risk = _prospective_risk(
            _sample_losses(np.asarray(predicted), np.asarray(futures["y"])[rows], loss),
            offset_of[rows],
            np.asarray(futures["future"], dtype=np.int64)[rows],
            w,
        )
        record = {
            "t": s,
            "prospective_risk": risk,
            "instantaneous_risk": instantaneous,
            **meter.snapshot(estimator),
            **({"epochs": epochs} if batch else {}),
        }
        series.append(record)
        if on_predictions is not None:
            on_predictions(
                {
                    "t": s,
                    "predictions": np.asarray(predicted).tolist(),
                    "instantaneous": None
                    if guess is None
                    else np.asarray(guess).tolist(),
                }
            )
        if on_checkpoint is not None:
            on_checkpoint(record)
        report(s, risk, instantaneous)
    return series


def _declare_flops(meter: ResourceMeter, estimator: Any) -> None:
    """Give the meter the FLOPs a learner counted for its last call.

    A learner that counts its own FLOPs, such as
    :class:`prolearn.ensemble.HistGradientBoostingClassifier`, sets
    ``flops_`` and ``flops_status_``. They are read after the call ends, so
    the counting adds nothing to the call's time or energy.
    """
    inner = getattr(estimator, "estimator_", estimator)
    status = getattr(inner, "flops_status_", None)
    if status is not None:
        meter.add_flops(inner.flops_, status=status)


def _count(estimator: Any, name: str) -> int | None:
    """The int attribute ``name`` of the estimator, or of its ``estimator_``."""
    inner = getattr(estimator, "estimator_", estimator)
    value = getattr(inner, name, None)
    return value if isinstance(value, int) else None

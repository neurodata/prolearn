"""Meter the computation a learner spends, step by step and over time.

A :class:`ResourceMeter` records each call a learner makes under a step name,
``"perceive"``, ``"learn"`` or ``"decide"``. The caller opens and closes every
call::

    meter = ResourceMeter()
    with meter.measure("learn"):
        learner.partial_fit(X, y)
        meter.add_updates(1)
    with meter.measure("decide", n_samples=len(X_future)):
        learner.predict(X_future)
    record = meter.snapshot(learner)

Every reading is a dictionary ``{"value": ..., "status": ...}``. The status is
``"measured"``, ``"estimated"`` or ``"absent"``. An absent reading has a null
value, so a missing measure is never recorded as zero.

Training readings cover the ``"perceive"`` and ``"learn"`` calls and are
cumulative from the first call. Inference readings cover the ``"decide"``
calls since the previous snapshot, as means per predicted sample. A network
perceives, thinks and decides in one call, so a ``"decide"`` call holds all three.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import importlib
import importlib.metadata
import math
import os
import pickle
import platform
import resource
import shutil
import subprocess
import sys
import time
import warnings
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

__all__ = ["ResourceMeter", "hardware"]

Status = Literal["measured", "estimated", "absent"]
Reading = dict[str, Any]

STEPS = ("perceive", "learn", "decide")
TRAIN_STEPS = ("perceive", "learn")
VERSION_PACKAGES = (
    "prolearn",
    "numpy",
    "scikit-learn",
    "torch",
    "jsonschema",
    "zeus",
)


def _is_count(n: object, *, minimum: int) -> bool:
    """Whether ``n`` is an integer of at least ``minimum``, and not a bool."""
    return isinstance(n, int) and not isinstance(n, bool) and n >= minimum


def _reading(value: float | None, status: Status) -> Reading:
    if status == "absent":
        return {"value": None, "status": "absent"}
    return {"value": value, "status": status}


@dataclass
class _Call:
    """One metered call."""

    step: str
    start: float
    end: float = 0.0
    n_samples: int | None = None
    flops: float | None = None
    flops_status: Status = "absent"
    updates: int | None = None


@dataclass
class _Totals:
    """Sums over a set of calls, with the status each sum earns."""

    seconds: float = 0.0
    flops: float = 0.0
    flops_status: Status = "measured"
    joules: float = 0.0
    joules_status: Status = "measured"
    n_samples: int = 0
    n_calls: int = 0
    updates: int = 0
    counted_updates: bool = False

    def add(self, call: _Call) -> None:
        self.n_calls += 1
        self.seconds += call.end - call.start
        self.n_samples += call.n_samples or 0
        self.flops_status = _combine(self.flops_status, call.flops_status)
        if call.flops is not None:
            self.flops += call.flops
        if call.updates is not None:
            self.updates += call.updates
            self.counted_updates = True


def _combine(total: Status, part: Status) -> Status:
    """Label a sum: any absent part makes it absent, any estimate an estimate."""
    if "absent" in (total, part):
        return "absent"
    if "estimated" in (total, part):
        return "estimated"
    return "measured"


class _ZeusEnergy:
    """Read energy counters through Zeus over one window per call.

    NVML GPU counters and RAPL CPU and DRAM counters are labeled measured.
    Apple silicon readings come from IOReport, which Zeus describes as
    model-based estimates, so they are labeled estimated.
    """

    key = "prolearn"

    def __init__(self, monitor: Any) -> None:
        self.monitor = monitor
        parts = []
        if monitor.gpu_indices:
            parts.append("zeus-gpu")
        if monitor.cpu_indices:
            parts.append("zeus-rapl")
        if monitor.soc_is_present:
            parts.append("zeus-apple")
        self.name = "+".join(parts)
        self.window_status: Status = (
            "estimated" if monitor.soc_is_present else "measured"
        )

    # The meter synchronizes the device itself (decision 168).
    def begin(self) -> None:
        self.monitor.begin_window(self.key, sync_execution=False)

    def end(self) -> tuple[float, Status]:
        """Close the window, and return its joules and their label.

        A GPU reading of 0 J means the window was shorter than the counter's
        update. It is replaced by instant power times the window's length,
        the rule of Zeus's ``approx_instant_energy``, and labeled estimated
        (decision 171).
        """
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*measured as zero.*")
            measurement = self.monitor.end_window(self.key, sync_execution=False)
        status = self.window_status
        for gpu, joules in measurement.gpu_energy.items():
            if joules == 0.0:
                watts = self.monitor.gpus.get_instant_power_usage(gpu) / 1000
                measurement.gpu_energy[gpu] = watts * measurement.time
                status = "estimated"
        return _zeus_joules(measurement), status


def _zeus_joules(measurement: Any) -> float:
    """Sum every rail of a Zeus measurement, in joules."""
    total = sum(measurement.gpu_energy.values())
    total += sum((measurement.cpu_energy or {}).values())
    total += sum((measurement.dram_energy or {}).values())
    soc = measurement.soc_energy
    if soc is not None:
        # Zeus gives None for a rail this chip does not report.
        rails = (soc.cpu_total_mj, soc.gpu_mj, soc.gpu_sram_mj, soc.ane_mj, soc.dram_mj)
        total += sum(rail or 0 for rail in rails) / 1000
    return float(total)


def _start_zeus(gpu: int | None = None) -> _ZeusEnergy | None:
    """Start a Zeus monitor, or return None if Zeus is missing or finds nothing.

    ``gpu`` is the one CUDA device to read (decision 169). Without it, Zeus
    reads no GPU.
    """
    try:
        monitor_module = importlib.import_module("zeus.monitor")
    except ImportError:
        return None
    try:
        monitor = monitor_module.ZeusMonitor(gpu_indices=[] if gpu is None else [gpu])
    except Exception:  # Zeus raises its own errors for missing hardware.
        return None
    if not (monitor.gpu_indices or monitor.cpu_indices or monitor.soc_is_present):
        return None
    return _ZeusEnergy(monitor)


def _other_load(device: str, torch: Any) -> bool | None:
    """Whether other work loads the machine, by IPW's bounds.

    The CPU counts as loaded when the one-minute load average exceeds 10% of
    the cores, and a CUDA GPU when its utilization exceeds 5%. Null if neither
    can be read.
    """
    checks: list[bool] = []
    with contextlib.suppress(OSError, AttributeError):
        checks.append(os.getloadavg()[0] / (os.cpu_count() or 1) > 0.10)
    if device == "cuda" and torch is not None:
        with contextlib.suppress(Exception):
            checks.append(float(torch.cuda.utilization()) > 5)
    return any(checks) if checks else None


def _mv_flops(a_shape: Any, b_shape: Any, *_args: Any, **_kwargs: Any) -> int:
    """A matrix-vector product: 2 FLOPs per multiply-add, as torch counts mm."""
    m, k = a_shape
    return 2 * m * k


def _dot_flops(a_shape: Any, b_shape: Any, *_args: Any, **_kwargs: Any) -> int:
    """A dot product of two length-k vectors."""
    return 2 * a_shape[0]


def _addmv_flops(
    self_shape: Any, a_shape: Any, b_shape: Any, *_args: Any, **_kwargs: Any
) -> int:
    """``self + A @ v``: the product's FLOPs, as torch counts addmm."""
    return _mv_flops(a_shape, b_shape)


def _addmm_activation_flops(
    self_shape: Any, a_shape: Any, b_shape: Any, *_args: Any, **_kwargs: Any
) -> int:
    """``act(self + A @ B)``: the product's FLOPs, as torch counts addmm."""
    m, k = a_shape
    return 2 * m * k * b_shape[1]


def _linear_backward_flops(
    input_shape: Any,
    grad_output_shape: Any,
    weight_shape: Any,
    output_mask: Any,
    *_args: Any,
    **_kwargs: Any,
) -> int:
    """The gradients of ``input @ weight.T + bias`` that ``output_mask`` asks for.

    MPS runs a linear layer's backward pass as this one operator, where the
    CPU runs a matrix product for each gradient. Each of the input and weight
    gradients costs ``2 * m * k * n`` for ``m`` rows of ``k`` inputs and ``n``
    outputs, as torch counts ``mm``. The bias gradient is a sum, which torch
    does not count on the CPU either.
    """
    rows = math.prod(input_shape[:-1])
    product = 2 * rows * input_shape[-1] * weight_shape[0]
    return product * (int(output_mask[0]) + int(output_mask[1]))


def _flop_formulas(torch: Any) -> dict[Any, Any]:
    """Formulas for products torch's FLOP counter has none for (decision 167)."""
    aten = torch.ops.aten
    return {
        aten.mv: _mv_flops,
        aten.dot: _dot_flops,
        aten.addmv: _addmv_flops,
        aten._addmm_activation: _addmm_activation_flops,
        aten.linear_backward: _linear_backward_flops,
    }


def _peak_rss_bytes() -> int:
    """The process's peak resident set size since it started."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux kibibytes.
    return peak if sys.platform == "darwin" else peak * 1024


class ResourceMeter:
    """Record the time, FLOPs, energy, memory and updates of a learner's calls.

    Parameters
    ----------
    torch_flops : bool, default=False
        Count the FLOPs of torch operations inside each call with
        ``torch.utils.flop_counter.FlopCounterMode``, labeled measured. That
        counter covers the operators it has formulas for, such as matrix
        products and convolutions, plus the meter's own formulas for
        matrix-vector and dot products and for MPS's fused backward pass of a
        linear layer. Ops without a formula, such as elementwise
        ops, add nothing. Code outside torch, such as an optimizer's update
        written in Python, is not seen. Needs ``prolearn[torch]``.
    energy : bool, default=False
        Read energy over each call. With ``prolearn[energy]`` installed, Zeus
        reads NVML counters on a CUDA GPU, RAPL counters on a Linux CPU, and
        IOReport on Apple silicon without sudo. Counter readings are labeled
        measured and Apple readings estimated. Without Zeus, or where it
        finds no counters, energy is absent. Idle power is measured for
        ``idle_seconds`` when the meter starts and recorded, not subtracted.
    device : {"cpu", "cuda", "mps"}, default="cpu"
        The device whose allocator peak is recorded as
        ``device_peak_memory_bytes``. For CUDA this is
        ``torch.cuda.max_memory_allocated`` on the current device, reset when
        the meter starts. For MPS it is the largest
        ``torch.mps.driver_allocated_memory`` read at the end of each call,
        which is a lower bound on the true peak. On CPU it is absent.
    trace_python_memory : bool, default=False
        Trace Python allocations with :mod:`tracemalloc` and record their peak
        as ``python_peak_memory_bytes``, reset when the meter starts. Tracing
        slows every allocation, so it is off by default, and the reading is
        then absent. A meter that starts tracing stops it on :meth:`close`.

    Notes
    -----
    Calls cannot nest. A call that raises still counts toward the totals,
    and its error reaches the caller. On CUDA and MPS, the meter waits for
    the device's queued work at each call's start and end, so a call's time
    and energy include the GPU work it queued. FLOPs declared with
    :meth:`add_flops` are labeled estimated unless the caller labels them
    measured. A sum that mixes measured and estimated parts is estimated,
    and a sum with any absent part is absent. FLOPs can be added to a call
    after it ends, until the next call starts or :meth:`snapshot` is taken,
    so that counting them adds no time to the call.
    """

    idle_seconds = 3.0

    def __init__(
        self,
        *,
        torch_flops: bool = False,
        energy: bool = False,
        device: Literal["cpu", "cuda", "mps"] = "cpu",
        trace_python_memory: bool = False,
    ) -> None:
        if device not in ("cpu", "cuda", "mps"):
            raise ValueError(f"device must be 'cpu', 'cuda' or 'mps', not {device!r}")
        self.torch_flops = torch_flops
        self.device = device
        self.trace_python_memory = trace_python_memory
        self._torch: Any = None
        self._flop_counter: Any = None
        if torch_flops or device != "cpu":
            self._torch = _import_torch()
        if torch_flops:
            module = importlib.import_module("torch.utils.flop_counter")
            self._flop_counter = functools.partial(
                module.FlopCounterMode,
                display=False,
                custom_mapping=_flop_formulas(self._torch),
            )
        self._current: _Call | None = None
        # A finished call stays open for FLOPs until the next call or snapshot.
        self._finished: tuple[_Totals, _Call, float, Status] | None = None
        self._train = _Totals()
        self._infer = _Totals()
        # The last totals a hosted model reported, to take each checkpoint's growth.
        self._usage_seen: dict[str, float] = {}
        self._device_peak: int | None = None
        self._zeus: _ZeusEnergy | None = None
        self._other_load = _other_load(device, self._torch)
        self._idle_watts = _reading(None, "absent")
        if energy:
            self._start_energy()
        # Each meter's peaks are its own, except RSS (decision 170).
        if device == "cuda" and self._torch is not None:
            self._torch.cuda.reset_peak_memory_stats()
        self._started_tracing = False
        if trace_python_memory:
            import tracemalloc

            if tracemalloc.is_tracing():
                tracemalloc.reset_peak()
            else:
                tracemalloc.start()
                self._started_tracing = True

    def _start_energy(self) -> None:
        gpu = self._torch.cuda.current_device() if self.device == "cuda" else None
        self._zeus = _start_zeus(gpu)
        self._idle_watts = self._measure_idle()

    def _measure_idle(self) -> Reading:
        if self.idle_seconds <= 0 or self._zeus is None:
            return _reading(None, "absent")
        self._zeus.begin()
        start = time.perf_counter()
        time.sleep(self.idle_seconds)
        seconds = time.perf_counter() - start
        joules, status = self._zeus.end()
        return _reading(joules / seconds, status)

    @property
    def _joules_status(self) -> Status:
        """Every call's energy comes from one source, so it carries one label."""
        return self._zeus.window_status if self._zeus is not None else "absent"

    @contextlib.contextmanager
    def measure(self, step: str, *, n_samples: int | None = None) -> Generator[None]:
        """Record one call under ``step``.

        Parameters
        ----------
        step : {"perceive", "learn", "decide"}
            The step the call belongs to.
        n_samples : int, optional
            The number of samples the call predicts. Required for
            ``"decide"``, so that inference readings are means per sample.

        Yields
        ------
        None
            The block to meter.
        """
        if step not in STEPS:
            raise ValueError(f"step must be one of {STEPS}, not {step!r}")
        if self._current is not None:
            raise RuntimeError("meter calls cannot nest")
        if step == "decide" and not _is_count(n_samples, minimum=1):
            raise ValueError("a 'decide' call needs an integer n_samples of at least 1")
        self._flush()
        call = _Call(step=step, start=0.0, n_samples=n_samples)
        counter = self._flop_counter() if self.torch_flops else None
        zeus_joules, zeus_status = 0.0, self._joules_status
        window_open = started = False
        self._current = call
        try:
            # Queued GPU work belongs to the call that queued it (decision 168).
            self._sync()
            if self._zeus is not None:
                self._zeus.begin()
                window_open = True
            with counter if counter is not None else contextlib.nullcontext():
                call.start = time.perf_counter()
                started = True
                try:
                    yield
                finally:
                    try:
                        self._sync()
                    finally:
                        call.end = time.perf_counter()
        finally:
            # A call that raises still spent its resources (decision 166).
            # A call that failed before its clock started spent none.
            self._current = None
            try:
                if window_open and self._zeus is not None:
                    zeus_status = "absent"  # until the window closes
                    zeus_joules, zeus_status = self._zeus.end()
            finally:
                if started:
                    self._record(call, counter, zeus_joules, zeus_status)

    def _sync(self) -> None:
        """Wait for the device's queued work."""
        if self.device == "cuda":
            self._torch.cuda.synchronize()
        elif self.device == "mps":
            self._torch.mps.synchronize()

    def _record(
        self, call: _Call, counter: Any, joules: float, joules_status: Status
    ) -> None:
        """Add a finished call to its step's totals.

        The call is added even when reading its FLOPs or the device peak
        raises (decision 166). A FLOP count that could not be read is absent.
        """
        totals = self._train if call.step in TRAIN_STEPS else self._infer
        try:
            if counter is not None:
                declared = call.flops is not None
                status = call.flops_status
                call.flops_status = "absent"  # until the count is read
                measured = float(counter.get_total_flops())
                call.flops = (call.flops or 0.0) + measured
                call.flops_status = (
                    _combine(status, "measured") if declared else "measured"
                )
            self._read_device_peak()
        finally:
            self._finished = (totals, call, joules, joules_status)

    def _flush(self) -> None:
        """Add the finished call to its step's totals."""
        if self._finished is None:
            return
        totals, call, joules, joules_status = self._finished
        self._finished = None
        totals.add(call)
        totals.joules += joules
        totals.joules_status = _combine(totals.joules_status, joules_status)

    def add_flops(
        self, n: float, *, status: Literal["estimated", "measured"] = "estimated"
    ) -> None:
        """Declare ``n`` FLOPs for the current call, or the call just finished.

        Outside :meth:`measure`, the FLOPs go to the call that finished last,
        until the next call starts or :meth:`snapshot` is taken. So a count
        that takes time, such as walking each sample through a tree, can run
        after the call and add nothing to its time or energy.

        Parameters
        ----------
        n : float
            The FLOPs that the caller's formula gives for this call.
        status : {"estimated", "measured"}, default="estimated"
            The label. ``"measured"`` is for an exact count of the operations
            the call ran, as ``FlopCounterMode`` counts torch operations.
        """
        if status not in ("estimated", "measured"):
            raise ValueError(
                f"status must be 'estimated' or 'measured', not {status!r}"
            )
        if self._current is not None:
            call = self._current
        elif self._finished is not None:
            call = self._finished[1]
        else:
            raise RuntimeError(
                "add_flops must be called inside meter.measure(...) or right after it"
            )
        if not math.isfinite(n) or n < 0:
            raise ValueError("FLOPs must be finite and not negative")
        declared = call.flops is not None
        call.flops = (call.flops or 0.0) + n
        call.flops_status = _combine(call.flops_status, status) if declared else status

    def add_updates(self, n: int = 1) -> None:
        """Count ``n`` parameter updates in the current call.

        Parameters
        ----------
        n : int, default=1
            The number of updates.
        """
        call = self._require_call("add_updates")
        if not _is_count(n, minimum=0):
            raise ValueError("updates must be an integer that is not negative")
        call.updates = (call.updates or 0) + n

    def _require_call(self, name: str) -> _Call:
        if self._current is None:
            raise RuntimeError(f"{name} must be called inside meter.measure(...)")
        return self._current

    def _read_device_peak(self) -> None:
        if self.device == "mps":
            now = int(self._torch.mps.driver_allocated_memory())
            self._device_peak = max(self._device_peak or 0, now)
        elif self.device == "cuda":
            self._device_peak = int(self._torch.cuda.max_memory_allocated())

    def totals(self) -> dict[str, Reading]:
        """Return the training FLOPs and seconds so far, and change nothing.

        Unlike :meth:`snapshot`, it does not size the learner, start a new
        count of inference, or close the last call, so a later
        :meth:`add_flops` still goes to that call. It is cheap enough to
        call after every step.

        Returns
        -------
        dict
            One reading for each of ``train_flops`` and ``train_seconds``,
            as :meth:`snapshot` gives them.
        """
        train = dataclasses.replace(self._train)
        if self._finished is not None and self._finished[0] is self._train:
            train.add(self._finished[1])
        return {
            "train_flops": _reading(train.flops, _empty_ok(train.flops_status, train)),
            "train_seconds": _reading(train.seconds, "measured"),
        }

    def state_dict(self) -> dict[str, Any]:
        """Return the training totals so far, to restore in a resumed run.

        The totals are the sums the training readings come from: seconds,
        FLOPs, joules, updates and their labels. They are kept unrounded, so
        a run that restores them records what an unstopped run would. The
        inference totals start over at each snapshot, and the peaks are each
        process's own, so neither is kept.

        Returns
        -------
        dict
            ``{"train": ...}``, which :func:`json.dumps` can write.
        """
        train = dataclasses.replace(self._train)
        if self._finished is not None and self._finished[0] is self._train:
            train.add(self._finished[1])
            train.joules += self._finished[2]
            train.joules_status = _combine(train.joules_status, self._finished[3])
        return {"train": dataclasses.asdict(train)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore training totals from :meth:`state_dict`, before any call.

        Parameters
        ----------
        state : dict
            What :meth:`state_dict` returned.

        Raises
        ------
        RuntimeError
            If the meter has already recorded a call.
        """
        if (
            self._current is not None
            or self._finished is not None
            or self._train.n_calls
            or self._infer.n_calls
        ):
            raise RuntimeError("load_state_dict must come before the meter's calls")
        self._train = _Totals(**state["train"])

    def snapshot(self, learner: object | None = None) -> dict[str, Reading]:
        """Return the readings at this checkpoint.

        Parameters
        ----------
        learner : object, optional
            The learner whose state size to record, as the byte length of its
            pickle. That covers its parameters, its retained data and any
            optimizer state. A learner, or the ``estimator_`` it wraps, that
            has a ``state_bytes_`` attribute reports its own size and is not
            pickled, as :class:`prolearn.baselines.WorkerClassifier` reports
            its worker's model. A ``worker_peak_memory_bytes_`` attribute
            gives the worker's peak memory, and a
            ``worker_device_peak_memory_bytes_`` attribute adds the worker's
            device peak to ``device_peak_memory_bytes``. Without a learner,
            ``state_bytes`` is absent. A learner, or the ``estimator_`` it
            wraps, that has ``parameters_`` and ``model_bytes_`` gives its
            model's size: the learned numbers prediction reads, and the bytes
            they and the rest of what prediction needs take as stored.
            Without them, both are absent.

        Returns
        -------
        dict
            One reading for each of ``train_flops``, ``train_seconds``,
            ``train_joules``, ``updates``, ``inference_flops``,
            ``inference_seconds``, ``inference_joules``,
            ``peak_memory_bytes``, ``device_peak_memory_bytes``,
            ``python_peak_memory_bytes``, ``worker_peak_memory_bytes``,
            ``state_bytes``, ``parameters`` and ``model_bytes``.
            ``peak_memory_bytes`` is this process's own.
            A learner with a ``usage_`` dict, such as
            :class:`prolearn.baselines.AstraClassifier`, adds one reading
            per count, of how much it grew since the last snapshot.
            ``worker_peak_memory_bytes`` is the peak a worker process
            reported, and absent for a learner without one.
        """
        self._flush()
        train, infer = self._train, self._infer
        self._infer = _Totals()
        readings: dict[str, Reading] = {
            "train_flops": _reading(train.flops, _empty_ok(train.flops_status, train)),
            "train_seconds": _reading(train.seconds, "measured"),
            "train_joules": _reading(
                train.joules, _combine(self._joules_status, train.joules_status)
            ),
            "updates": _reading(
                train.updates, "measured" if train.counted_updates else "absent"
            ),
        }
        readings.update(_per_sample(infer, self._joules_status))
        readings["peak_memory_bytes"] = _reading(_peak_rss_bytes(), "measured")
        # A worker's device, such as a GPU server's, counts as this run's.
        worker_device = getattr(
            _reporter(learner, "worker_device_peak_memory_bytes_"),
            "worker_device_peak_memory_bytes_",
            None,
        )
        device_peak = self._device_peak
        if worker_device is not None:
            device_peak = max(device_peak or 0, int(worker_device))
        readings["device_peak_memory_bytes"] = _reading(
            device_peak, "absent" if device_peak is None else "measured"
        )
        readings["python_peak_memory_bytes"] = self._python_peak()
        worker_peak = getattr(
            _reporter(learner, "worker_peak_memory_bytes_"),
            "worker_peak_memory_bytes_",
            None,
        )
        readings["worker_peak_memory_bytes"] = _reading(
            worker_peak, "absent" if worker_peak is None else "measured"
        )
        readings["state_bytes"] = _state_bytes(learner)
        readings["parameters"] = _model_size(learner, "parameters_")
        readings["model_bytes"] = _model_size(learner, "model_bytes_")
        readings.update(self._usage(learner))
        return readings

    def _usage(self, learner: object | None) -> dict[str, Reading]:
        """How much each count a learner's ``usage_`` holds grew since the last
        snapshot, such as a hosted model's tokens.

        A total that shrank belongs to a restarted worker, so its whole value is
        the growth. Dollars are estimated from pinned prices. The other counts
        are measured.
        """
        totals = getattr(_reporter(learner, "usage_"), "usage_", None)
        if not totals:
            return {}
        readings: dict[str, Reading] = {}
        for name, value in totals.items():
            seen = self._usage_seen.get(name, 0.0)
            grown = value - seen if value >= seen else value
            self._usage_seen[name] = value
            status: Status = "estimated" if name.endswith("_dollars") else "measured"
            readings[name] = _reading(grown, status)
        return readings

    def _python_peak(self) -> Reading:
        import tracemalloc

        if not (self.trace_python_memory and tracemalloc.is_tracing()):
            return _reading(None, "absent")
        return _reading(tracemalloc.get_traced_memory()[1], "measured")

    def resources(self) -> dict[str, Any]:
        """Return the ``resources`` block of a result file.

        Returns
        -------
        dict
            ``energy``, ``hardware``, ``versions``, ``git`` and
            ``environment``. ``energy`` gives the energy source, the idle
            power and whether other work loaded the machine when the meter
            started. ``environment`` gives torch's thread count and the
            hash of the checkout's ``uv.lock``.

        """
        return {
            "energy": {
                "source": self._zeus.name if self._zeus is not None else None,
                "idle_watts": dict(self._idle_watts),
                "other_load": self._other_load,
            },
            "hardware": _hardware(self.device, self._torch),
            "versions": _versions(),
            "git": _git_state(),
            "environment": _environment(),
        }

    def close(self) -> None:
        """Stop :mod:`tracemalloc` if this meter started it (decision 172)."""
        if self._started_tracing:
            import tracemalloc

            tracemalloc.stop()
            self._started_tracing = False

    def __enter__(self) -> ResourceMeter:
        """Return the meter, to be closed on exit."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the meter, even when the block raised."""
        self.close()


def _reporter(learner: object | None, name: str) -> object | None:
    """The object that reports a reading: the learner, or else what it wraps."""
    if hasattr(learner, name):
        return learner
    return getattr(learner, "estimator_", learner)


def _state_bytes(learner: object | None) -> Reading:
    """The learner's own report of its size, or the length of its pickle."""
    if learner is None:
        return _reading(None, "absent")
    reporter = _reporter(learner, "state_bytes_")
    if not hasattr(reporter, "state_bytes_"):
        return _reading(len(pickle.dumps(learner)), "measured")
    size: int | None = getattr(reporter, "state_bytes_", None)
    return _reading(size, "absent" if size is None else "measured")


def _model_size(learner: object | None, name: str) -> Reading:
    """The learner's report of its model's size, absent if it gives none."""
    size: int | None = getattr(_reporter(learner, name), name, None)
    return _reading(size, "absent" if size is None else "measured")


def _empty_ok(status: Status, totals: _Totals) -> Status:
    """FLOPs over no calls are zero, measured."""
    return "measured" if totals.n_calls == 0 else status


def _per_sample(totals: _Totals, joules_status: Status) -> dict[str, Reading]:
    if totals.n_samples == 0:
        absent = _reading(None, "absent")
        return {
            "inference_flops": absent,
            "inference_seconds": dict(absent),
            "inference_joules": dict(absent),
        }
    n = totals.n_samples
    return {
        "inference_flops": _reading(totals.flops / n, totals.flops_status),
        "inference_seconds": _reading(totals.seconds / n, "measured"),
        "inference_joules": _reading(
            totals.joules / n, _combine(joules_status, totals.joules_status)
        ),
    }


def _import_torch() -> Any:
    try:
        return importlib.import_module("torch")
    except ImportError as error:
        raise ImportError(
            "torch FLOPs and device memory need torch: pip install 'prolearn[torch]'"
        ) from error


def _run(command: list[str], cwd: Path | None = None) -> str | None:
    try:
        result = subprocess.run(
            command, cwd=cwd, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


@functools.cache
def _chip() -> str | None:
    """The CPU's name, or None if it cannot be read.

    It is read once per process, since it cannot change while one runs.
    """
    chip = None
    if sys.platform == "darwin":
        chip = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                chip = line.split(":", 1)[1].strip()
                break
    return chip or platform.processor() or None


def hardware(device: str = "cpu") -> dict[str, Any]:
    """Describe this machine and the device a run uses, as its record does.

    Parameters
    ----------
    device : {"cpu", "cuda", "mps"}, default="cpu"
        The device the run uses. With ``"cuda"``, torch is imported to name
        the GPU.

    Returns
    -------
    dict
        ``chip``, ``gpu``, ``memory_bytes`` and ``os``, the ``hardware`` block
        of a run's ``resources``. A field that cannot be read is null.
    """
    torch = importlib.import_module("torch") if device == "cuda" else None
    return _hardware(device, torch)


def _hardware(device: str = "cpu", torch: Any = None) -> dict[str, Any]:
    """Describe the machine.

    Parameters
    ----------
    device : str, default="cpu"
        The device the run used, to name its GPU.
    torch : module, optional
        The torch module, when the run uses it.

    Returns
    -------
    dict
        ``chip``, ``gpu``, ``memory_bytes`` and ``os``. A field that cannot be
        read is null.
    """
    chip = _chip()
    gpu = None
    if device == "cuda" and torch is not None:
        gpu = str(torch.cuda.get_device_name())
    elif device == "mps":
        gpu = f"{chip} GPU (MPS)" if chip else "Apple GPU (MPS)"
    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        memory = None
    return {"chip": chip, "gpu": gpu, "memory_bytes": memory, "os": platform.platform()}


def _versions() -> dict[str, str | None]:
    """Return the versions of Python and the libraries a run may use.

    Returns
    -------
    dict
        ``python``, then ``prolearn``, ``numpy``, ``scikit-learn``, ``torch``,
        ``jsonschema`` and ``zeus``, each null if not installed.
    """
    found: dict[str, str | None] = {"python": platform.python_version()}
    for name in VERSION_PACKAGES:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found


def _environment() -> dict[str, Any]:
    """Return the details of the environment that change a run's numbers.

    Returns
    -------
    dict
        ``torch_threads``, the number of threads torch runs its CPU
        operations on, null when torch is not installed, and
        ``uv_lock_sha256``, the SHA-256 hash of the ``uv.lock`` at the top of
        the checkout that holds the imported package, null when there is no
        such checkout or file.
    """
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        threads = None
    else:
        threads = int(torch.get_num_threads())
    return {"torch_threads": threads, "uv_lock_sha256": _lock_hash()}


@functools.cache
def _checkout_top() -> str | None:
    """The top of the git checkout that holds the package, or None.

    It is found once per process, since the package cannot move while one
    runs.
    """
    source = Path(__file__).resolve().parent
    if shutil.which("git") is None:
        return None
    if _run(["git", "ls-files", "--error-unmatch", "__init__.py"], source) is None:
        return None
    return _run(["git", "rev-parse", "--show-toplevel"], source)


def _lock_hash() -> str | None:
    """The SHA-256 hash of ``uv.lock`` in the package's checkout, or None.

    The lock is read at each call, since the checkout can change between
    runs in one process.
    """
    top = _checkout_top()
    if top is None:
        return None
    lock = Path(top) / "uv.lock"
    if not lock.is_file():
        return None
    return hashlib.sha256(lock.read_bytes()).hexdigest()


def _git_state() -> dict[str, Any]:
    """Return the commit of the checkout that holds the imported package.

    Returns
    -------
    dict
        ``sha`` and ``dirty``. Both are null when the package is not imported
        from a git checkout, as for an installed wheel, whose version
        the versions block records.
    """
    source = Path(__file__).resolve()
    absent: dict[str, Any] = {"sha": None, "dirty": None}
    if shutil.which("git") is None:
        return absent
    # A wheel installed in a virtual environment inside a checkout is not
    # tracked by that checkout, so require the package's own files to be.
    tracked = _run(["git", "ls-files", "--error-unmatch", "__init__.py"], source.parent)
    if tracked is None:
        return absent
    sha = _run(["git", "rev-parse", "HEAD"], source.parent)
    status = _run(["git", "status", "--porcelain"], source.parent)
    if sha is None or status is None:
        return absent
    return {"sha": sha, "dirty": bool(status)}

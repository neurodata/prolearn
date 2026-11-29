"""Meter the computation a learner spends, step by step and over time.

A :class:`ResourceMeter` records each call a learner makes under a step name,
``"perceive"``, ``"learn"`` or ``"predict"``. The caller opens and closes every
call::

    meter = ResourceMeter()
    with meter.measure("learn"):
        learner.partial_fit(X, y)
        meter.add_updates(1)
    with meter.measure("predict", n_samples=len(X_future)):
        learner.predict(X_future)
    record = meter.snapshot(learner)

Every reading is a dictionary ``{"value": ..., "status": ...}``. The status is
``"measured"``, ``"estimated"`` or ``"absent"``. An absent reading has a null
value, so a missing measure is never recorded as zero.

Training readings cover the ``"perceive"`` and ``"learn"`` calls and are
cumulative from the first call. Inference readings cover the ``"predict"``
calls since the previous snapshot, as means per predicted sample.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import os
import pickle
import platform
import resource
import shutil
import subprocess
import sys
import time
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

__all__ = ["ResourceMeter"]

Status = Literal["measured", "estimated", "absent"]
Reading = dict[str, Any]

STEPS = ("perceive", "learn", "predict")
TRAIN_STEPS = ("perceive", "learn")
VERSION_PACKAGES = (
    "prolearn",
    "numpy",
    "scikit-learn",
    "torch",
    "jsonschema",
    "zeus",
)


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

    def add_joules(self, joules: float, status: Status) -> None:
        self.joules += joules
        self.joules_status = _combine(self.joules_status, status)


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

    def __init__(self, monitor: Any, sync: bool) -> None:
        self.monitor = monitor
        self.sync = sync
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

    def begin(self) -> None:
        self.monitor.begin_window(self.key, sync_execution=self.sync)

    def end(self) -> float:
        return _zeus_joules(self.monitor.end_window(self.key, sync_execution=self.sync))


def _zeus_joules(measurement: Any) -> float:
    """Sum every rail of a Zeus measurement, in joules."""
    total = sum(measurement.gpu_energy.values())
    total += sum((measurement.cpu_energy or {}).values())
    total += sum((measurement.dram_energy or {}).values())
    soc = measurement.soc_energy
    if soc is not None:
        millijoules = (
            soc.cpu_total_mj + soc.gpu_mj + soc.gpu_sram_mj + soc.ane_mj + soc.dram_mj
        )
        total += millijoules / 1000
    return float(total)


def _start_zeus(device: str) -> _ZeusEnergy | None:
    """Start a Zeus monitor, or return None if Zeus is missing or finds nothing."""
    try:
        monitor_module = importlib.import_module("zeus.monitor")
    except ImportError:
        return None
    try:
        monitor = monitor_module.ZeusMonitor(
            gpu_indices=None if device == "cuda" else []
        )
    except Exception:  # Zeus raises its own errors for missing hardware.
        return None
    if not (monitor.gpu_indices or monitor.cpu_indices or monitor.soc_is_present):
        return None
    return _ZeusEnergy(monitor, sync=device == "cuda")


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
        products and convolutions. Ops without a formula, such as elementwise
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
        ``torch.cuda.max_memory_allocated``. For MPS it is the largest
        ``torch.mps.driver_allocated_memory`` read at the end of each call,
        which is a lower bound on the true peak. On CPU it is absent.
    trace_python_memory : bool, default=False
        Trace Python allocations with :mod:`tracemalloc` and record their peak
        as ``python_peak_memory_bytes``. Tracing slows every allocation, so it
        is off by default, and the reading is then absent.

    Notes
    -----
    Calls cannot nest. FLOPs declared with :meth:`add_flops` are labeled
    estimated. A sum that mixes measured and estimated parts is estimated,
    and a sum with any absent part is absent.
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
        self.energy = energy
        self.device = device
        self.trace_python_memory = trace_python_memory
        self._torch: Any = None
        self._flop_counter: Any = None
        if torch_flops or device != "cpu":
            self._torch = _import_torch()
        if torch_flops:
            module = importlib.import_module("torch.utils.flop_counter")
            self._flop_counter = module.FlopCounterMode
        self._current: _Call | None = None
        self._train = _Totals()
        self._infer = _Totals()
        self._device_peak: int | None = None
        self._zeus: _ZeusEnergy | None = None
        self._last: dict[str, Reading] | None = None
        self._other_load = _other_load(device, self._torch)
        self._idle_watts = _reading(None, "absent")
        if energy:
            self._start_energy()
        if trace_python_memory:
            import tracemalloc

            if not tracemalloc.is_tracing():
                tracemalloc.start()

    def _start_energy(self) -> None:
        self._zeus = _start_zeus(self.device)
        self._idle_watts = self._measure_idle()

    def _measure_idle(self) -> Reading:
        if self.idle_seconds <= 0 or self._zeus is None:
            return _reading(None, "absent")
        self._zeus.begin()
        start = time.perf_counter()
        time.sleep(self.idle_seconds)
        seconds = time.perf_counter() - start
        return _reading(self._zeus.end() / seconds, self._zeus.window_status)

    @property
    def _energy_on(self) -> bool:
        return self._zeus is not None

    @contextlib.contextmanager
    def measure(self, step: str, *, n_samples: int | None = None) -> Generator[None]:
        """Record one call under ``step``.

        Parameters
        ----------
        step : {"perceive", "learn", "predict"}
            The step the call belongs to.
        n_samples : int, optional
            The number of samples the call predicts. Required for
            ``"predict"``, so that inference readings are means per sample.

        Yields
        ------
        None
            The block to meter.
        """
        if step not in STEPS:
            raise ValueError(f"step must be one of {STEPS}, not {step!r}")
        if self._current is not None:
            raise RuntimeError("meter calls cannot nest")
        if step == "predict" and (n_samples is None or n_samples < 1):
            raise ValueError("a 'predict' call needs n_samples of at least 1")
        call = _Call(step=step, start=0.0, n_samples=n_samples)
        counter = self._flop_counter(display=False) if self.torch_flops else None
        self._current = call
        zeus_joules: float | None = None
        if self._zeus is not None:
            self._zeus.begin()
        try:
            with counter if counter is not None else contextlib.nullcontext():
                call.start = time.perf_counter()
                try:
                    yield
                finally:
                    call.end = time.perf_counter()
        finally:
            self._current = None
            if self._zeus is not None:
                zeus_joules = self._zeus.end()
        if counter is not None:
            measured = float(counter.get_total_flops())
            if call.flops_status == "estimated":
                call.flops = (call.flops or 0.0) + measured
            else:
                call.flops, call.flops_status = measured, "measured"
        self._read_device_peak()
        totals = self._train if step in TRAIN_STEPS else self._infer
        totals.add(call)
        if self._zeus is not None and zeus_joules is not None:
            totals.add_joules(zeus_joules, self._zeus.window_status)

    def add_flops(self, n: float) -> None:
        """Declare ``n`` FLOPs for the current call, labeled estimated.

        Parameters
        ----------
        n : float
            The FLOPs that the caller's formula gives for this call.
        """
        call = self._require_call("add_flops")
        if n < 0:
            raise ValueError("FLOPs cannot be negative")
        call.flops = (call.flops or 0.0) + n
        call.flops_status = "estimated"

    def add_updates(self, n: int = 1) -> None:
        """Count ``n`` parameter updates in the current call.

        Parameters
        ----------
        n : int, default=1
            The number of updates.
        """
        call = self._require_call("add_updates")
        if n < 0:
            raise ValueError("updates cannot be negative")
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

    def snapshot(self, learner: object | None = None) -> dict[str, Reading]:
        """Return the readings at this checkpoint.

        Parameters
        ----------
        learner : object, optional
            The learner whose state size to record, as the byte length of its
            pickle. That covers its parameters, its retained data and any
            optimizer state. Without it, ``state_bytes`` is absent.

        Returns
        -------
        dict
            One reading for each of ``train_flops``, ``train_seconds``,
            ``train_joules``, ``updates``, ``inference_flops``,
            ``inference_seconds``, ``inference_joules``,
            ``peak_memory_bytes``, ``device_peak_memory_bytes``,
            ``python_peak_memory_bytes`` and ``state_bytes``.
        """
        train, infer = self._train, self._infer
        self._infer = _Totals()
        readings: dict[str, Reading] = {
            "train_flops": _reading(train.flops, _empty_ok(train.flops_status, train)),
            "train_seconds": _reading(train.seconds, "measured"),
            "train_joules": _reading(
                train.joules, train.joules_status if self._energy_on else "absent"
            ),
            "updates": _reading(
                train.updates, "measured" if train.counted_updates else "absent"
            ),
        }
        readings.update(_per_sample(infer, self._energy_on))
        readings["peak_memory_bytes"] = _reading(_peak_rss_bytes(), "measured")
        readings["device_peak_memory_bytes"] = _reading(
            self._device_peak, "absent" if self._device_peak is None else "measured"
        )
        readings["python_peak_memory_bytes"] = self._python_peak()
        readings["state_bytes"] = (
            _reading(len(pickle.dumps(learner)), "measured")
            if learner is not None
            else _reading(None, "absent")
        )
        self._last = readings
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
            ``totals``, which repeats the readings of the last snapshot, then
            ``energy``, ``hardware``, ``versions`` and ``git``.
            ``energy`` gives the energy source, the idle power and whether
            other work loaded the machine when the meter started.

        Raises
        ------
        RuntimeError
            If no snapshot has been taken.
        """
        if self._last is None:
            raise RuntimeError("take a snapshot at the last checkpoint first")
        return {
            "totals": dict(self._last),
            "energy": {
                "source": self._zeus.name if self._zeus is not None else None,
                "idle_watts": dict(self._idle_watts),
                "other_load": self._other_load,
            },
            "hardware": _hardware(self.device, self._torch),
            "versions": _versions(),
            "git": _git_state(),
        }


def _empty_ok(status: Status, totals: _Totals) -> Status:
    """FLOPs over no calls are zero, measured."""
    return "measured" if totals.n_calls == 0 else status


def _per_sample(totals: _Totals, energy_on: bool) -> dict[str, Reading]:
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
            totals.joules / n, totals.joules_status if energy_on else "absent"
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
    chip = None
    if sys.platform == "darwin":
        chip = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                chip = line.split(":", 1)[1].strip()
                break
    chip = chip or platform.processor() or None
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

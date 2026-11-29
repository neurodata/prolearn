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
import plistlib
import resource
import shutil
import subprocess
import sys
import threading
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
VERSION_PACKAGES = ("prolearn", "numpy", "scikit-learn", "torch", "jsonschema")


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
    wall_start: float = 0.0
    wall_end: float = 0.0
    n_samples: int | None = None
    flops: float | None = None
    flops_status: Status = "absent"
    updates: int | None = None
    joules: float | None = None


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


class _PowerSampler:
    """Read ``powermetrics`` samples in a background thread.

    Each sample gives the combined CPU, GPU and Neural Engine power over its
    interval. The interval ends when the sample is read and lasts its
    ``elapsed_ns``.
    """

    interval_ms = 100
    startup_timeout = 3.0

    def __init__(self, command: list[str] | None = None) -> None:
        self.command = command or [
            "sudo",
            "-n",
            "powermetrics",
            "-i",
            str(self.interval_ms),
            "-f",
            "plist",
            "--samplers",
            "cpu_power,gpu_power,ane_power",
        ]
        self.samples: list[tuple[float, float, float]] = []
        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        """Start sampling, and return whether it started."""
        try:
            self._process = subprocess.Popen(
                self.command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
            )
        except OSError:
            return False
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()
        deadline = time.time() + self.startup_timeout
        while time.time() < deadline:
            if self.samples:
                return True
            if self._process.poll() is not None:
                return False
            time.sleep(0.02)
        self.stop()
        return False

    def _read(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        stream = self._process.stdout
        buffer = b""
        while chunk := os.read(stream.fileno(), 65536):
            buffer += chunk
            *documents, buffer = buffer.split(b"\x00")
            for document in documents:
                self._parse(document, time.time())

    def _parse(self, document: bytes, read_at: float) -> None:
        document = document.strip()
        if not document:
            return
        try:
            sample = plistlib.loads(document)
            milliwatts = float(sample["processor"]["combined_power"])
            seconds = float(sample["elapsed_ns"]) / 1e9
        except (plistlib.InvalidFileException, KeyError, TypeError, ValueError):
            return
        with self._lock:
            self.samples.append((read_at - seconds, read_at, milliwatts / 1000))

    def joules(self, start: float, end: float, timeout: float = 2.0) -> float | None:
        """Integrate power over ``[start, end]``, in wall-clock seconds.

        Waits until a sample covers ``end``. A call shorter than one sample
        gets the share of the samples that overlap it. Returns None if no
        sample covers ``end`` within ``timeout`` seconds.
        """
        deadline = time.time() + timeout
        while True:
            with self._lock:
                covered = bool(self.samples) and self.samples[-1][1] >= end
                samples = list(self.samples)
            if covered:
                break
            if time.time() >= deadline:
                return None
            time.sleep(0.02)
        energy = 0.0
        for sample_start, sample_end, watts in samples:
            overlap = min(end, sample_end) - max(start, sample_start)
            if overlap > 0:
                energy += watts * overlap
        return energy

    def stop(self) -> None:
        """Stop sampling."""
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                self._process.wait(timeout=2)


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
        counter covers the operators it knows, such as matrix products and
        convolutions. It leaves out operators it does not know, and code
        outside torch, such as an optimizer's update written in Python.
        Needs ``prolearn[torch]``.
    energy : bool, default=False
        On macOS, sample combined CPU, GPU and Neural Engine power with
        ``sudo -n powermetrics`` every 100 ms, and integrate it over each
        call. Needs a passwordless sudo rule for ``powermetrics``. Without
        one, or on another system, energy is absent. No idle power is
        subtracted.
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
        self._calls: list[_Call] = []
        self._current: _Call | None = None
        self._since_snapshot = 0
        self._device_peak: int | None = None
        self._sampler: _PowerSampler | None = None
        self._energy_on = False
        self._last: dict[str, Reading] | None = None
        if energy:
            self._energy_on = self._start_energy()
        if trace_python_memory:
            import tracemalloc

            if not tracemalloc.is_tracing():
                tracemalloc.start()

    def _start_energy(self) -> bool:
        if sys.platform != "darwin" or shutil.which("powermetrics") is None:
            return False
        sampler = _PowerSampler()
        if not sampler.start():
            return False
        self._sampler = sampler
        return True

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
        counter = None
        if self.torch_flops:
            counter = self._flop_counter(display=False)
        self._current = call
        try:
            with counter if counter is not None else contextlib.nullcontext():
                call.wall_start = time.time()
                call.start = time.perf_counter()
                try:
                    yield
                finally:
                    call.end = time.perf_counter()
                    call.wall_end = time.time()
        finally:
            self._current = None
        if counter is not None:
            measured = float(counter.get_total_flops())
            if call.flops_status == "estimated":
                call.flops = (call.flops or 0.0) + measured
            else:
                call.flops, call.flops_status = measured, "measured"
        self._read_device_peak()
        self._calls.append(call)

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

    def _energy(self, call: _Call) -> float | None:
        if call.joules is None and self._sampler is not None:
            call.joules = self._sampler.joules(call.wall_start, call.wall_end)
        return call.joules

    def _totals(self, calls: list[_Call]) -> _Totals:
        totals = _Totals()
        for call in calls:
            totals.add(call)
            joules = self._energy(call) if self._energy_on else None
            if joules is None:
                totals.joules_status = "absent"
            else:
                totals.joules += joules
        if not self._energy_on:
            totals.joules_status = "absent"
        return totals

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
        train = self._totals([c for c in self._calls if c.step in TRAIN_STEPS])
        recent = self._calls[self._since_snapshot :]
        infer = self._totals([c for c in recent if c.step == "predict"])
        self._since_snapshot = len(self._calls)
        readings: dict[str, Reading] = {
            "train_flops": _reading(train.flops, _empty_ok(train.flops_status, train)),
            "train_seconds": _reading(train.seconds, "measured"),
            "train_joules": _reading(train.joules, train.joules_status),
            "updates": _reading(
                train.updates, "measured" if train.counted_updates else "absent"
            ),
        }
        readings.update(_per_sample(infer))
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
            ``hardware``, ``versions`` and ``git``.

        Raises
        ------
        RuntimeError
            If no snapshot has been taken.
        """
        if self._last is None:
            raise RuntimeError("take a snapshot at the last checkpoint first")
        return {
            "totals": dict(self._last),
            "hardware": _hardware(self.device, self._torch),
            "versions": _versions(),
            "git": _git_state(),
        }

    def close(self) -> None:
        """Stop the energy sampler, if one is running."""
        if self._sampler is not None:
            self._sampler.stop()

    def __enter__(self) -> ResourceMeter:
        """Return the meter, to be closed on exit."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Stop the energy sampler."""
        self.close()


def _empty_ok(status: Status, totals: _Totals) -> Status:
    """FLOPs over no calls are zero, measured."""
    return "measured" if totals.n_calls == 0 else status


def _per_sample(totals: _Totals) -> dict[str, Reading]:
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
        "inference_joules": _reading(totals.joules / n, totals.joules_status),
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
        ``python``, then ``prolearn``, ``numpy``, ``scikit-learn``, ``torch``
        and ``jsonschema``, each null if not installed.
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

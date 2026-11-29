"""Tests for the resource meter."""

from __future__ import annotations

import pickle
import plistlib
import subprocess
import sys
import time
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from prolearn import resources
from prolearn.resources import ResourceMeter, _PowerSampler

READING_KEYS = {
    "train_flops",
    "train_seconds",
    "train_joules",
    "updates",
    "inference_flops",
    "inference_seconds",
    "inference_joules",
    "peak_memory_bytes",
    "device_peak_memory_bytes",
    "python_peak_memory_bytes",
    "state_bytes",
}


@pytest.fixture(autouse=True)
def _no_idle_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the idle-power wait unless a test sets it."""
    monkeypatch.setattr(ResourceMeter, "idle_seconds", 0.0)


@pytest.fixture
def no_zeus(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the meter fall back to powermetrics, as without Zeus."""
    monkeypatch.setattr(resources, "_start_zeus", _no_zeus)


def _no_zeus(_device: str) -> None:
    return None


def test_snapshot_has_every_reading() -> None:
    """A snapshot holds every reading, each with a value and a status."""
    record = ResourceMeter().snapshot()
    assert set(record) == READING_KEYS
    for reading in record.values():
        assert set(reading) == {"value", "status"}


def test_no_calls() -> None:
    """With no calls, training totals are zero and inference is absent."""
    record = ResourceMeter().snapshot()
    assert record["train_seconds"] == {"value": 0.0, "status": "measured"}
    assert record["train_flops"] == {"value": 0.0, "status": "measured"}
    assert record["inference_seconds"] == {"value": None, "status": "absent"}
    assert record["updates"] == {"value": None, "status": "absent"}


def test_training_seconds_are_cumulative() -> None:
    """Training seconds add up over learn and perceive calls and snapshots."""
    meter = ResourceMeter()
    with meter.measure("perceive"):
        time.sleep(0.01)
    with meter.measure("learn"):
        time.sleep(0.01)
    first = meter.snapshot()["train_seconds"]["value"]
    with meter.measure("learn"):
        time.sleep(0.01)
    second = meter.snapshot()["train_seconds"]["value"]
    assert first >= 0.02
    assert second >= first + 0.01


def test_inference_is_mean_per_sample_since_last_snapshot() -> None:
    """Inference seconds are per predicted sample, since the last snapshot."""
    meter = ResourceMeter()
    with meter.measure("predict", n_samples=4):
        time.sleep(0.02)
    first = meter.snapshot()["inference_seconds"]["value"]
    assert 0.02 / 4 <= first < 0.02
    assert meter.snapshot()["inference_seconds"]["status"] == "absent"


def test_predict_calls_do_not_count_as_training() -> None:
    """A predict call leaves the training readings unchanged."""
    meter = ResourceMeter()
    with meter.measure("predict", n_samples=1):
        time.sleep(0.01)
    assert meter.snapshot()["train_seconds"]["value"] == 0.0


@pytest.mark.parametrize("step", ["fit", "", "Learn"])
def test_unknown_step(step: str) -> None:
    """Steps other than perceive, learn and predict are refused."""
    meter = ResourceMeter()
    with pytest.raises(ValueError, match="step must be one of"), meter.measure(step):
        pass


@pytest.mark.parametrize("n_samples", [None, 0])
def test_predict_needs_samples(n_samples: int | None) -> None:
    """A predict call needs at least one sample."""
    meter = ResourceMeter()
    with (
        pytest.raises(ValueError, match="n_samples"),
        meter.measure("predict", n_samples=n_samples),
    ):
        pass


def test_calls_cannot_nest() -> None:
    """Opening a call inside another is refused."""
    meter = ResourceMeter()
    with (
        meter.measure("learn"),
        pytest.raises(RuntimeError, match="nest"),
        meter.measure("learn"),
    ):
        pass


def test_a_failed_call_is_still_recorded() -> None:
    """A call that raises is recorded, and the meter accepts new calls."""
    meter = ResourceMeter()
    with pytest.raises(KeyError), meter.measure("learn"):
        raise KeyError
    with meter.measure("learn"):
        pass
    assert meter.snapshot()["train_seconds"]["status"] == "measured"


@pytest.mark.parametrize("method", ["add_flops", "add_updates"])
def test_declarations_need_a_call(method: str) -> None:
    """FLOPs and updates can only be declared inside a call."""
    with pytest.raises(RuntimeError, match=r"inside meter\.measure"):
        getattr(ResourceMeter(), method)(1)


@pytest.mark.parametrize("method", ["add_flops", "add_updates"])
def test_declarations_cannot_be_negative(method: str) -> None:
    """Negative FLOPs or updates are refused."""
    meter = ResourceMeter()
    with meter.measure("learn"), pytest.raises(ValueError, match="negative"):
        getattr(meter, method)(-1)


def test_declared_flops_are_estimated() -> None:
    """FLOPs declared by the caller are labeled estimated."""
    meter = ResourceMeter()
    with meter.measure("learn"):
        meter.add_flops(100)
        meter.add_flops(20)
    with meter.measure("predict", n_samples=4):
        meter.add_flops(8)
    record = meter.snapshot()
    assert record["train_flops"] == {"value": 120.0, "status": "estimated"}
    assert record["inference_flops"] == {"value": 2.0, "status": "estimated"}


def test_a_call_without_flops_makes_the_total_absent() -> None:
    """A total with any call lacking FLOPs is absent, never a partial sum."""
    meter = ResourceMeter()
    with meter.measure("learn"):
        meter.add_flops(100)
    with meter.measure("learn"):
        pass
    assert meter.snapshot()["train_flops"] == {"value": None, "status": "absent"}


def test_updates_are_counted() -> None:
    """Updates add up over calls."""
    meter = ResourceMeter()
    for _ in range(3):
        with meter.measure("learn"):
            meter.add_updates()
    with meter.measure("learn"):
        meter.add_updates(2)
    assert meter.snapshot()["updates"] == {"value": 5, "status": "measured"}


def test_state_bytes_is_pickle_length() -> None:
    """The state size is the byte length of the learner's pickle."""
    learner = {"weights": list(range(100))}
    record = ResourceMeter().snapshot(learner)
    assert record["state_bytes"] == {
        "value": len(pickle.dumps(learner)),
        "status": "measured",
    }


def test_peak_memory_is_measured() -> None:
    """The process's peak RSS is recorded, in bytes."""
    reading = ResourceMeter().snapshot()["peak_memory_bytes"]
    assert reading["status"] == "measured"
    assert reading["value"] > 1_000_000


def test_python_memory_is_absent_unless_asked() -> None:
    """tracemalloc's peak is absent by default and measured when asked for."""
    assert ResourceMeter().snapshot()["python_peak_memory_bytes"]["status"] == (
        "absent"
    )
    import tracemalloc

    meter = ResourceMeter(trace_python_memory=True)
    try:
        with meter.measure("learn"):
            data = [0] * 100_000
        reading = meter.snapshot()["python_peak_memory_bytes"]
    finally:
        tracemalloc.stop()
    del data
    assert reading["status"] == "measured"
    assert reading["value"] >= 100_000 * 8


def test_energy_is_absent_when_off() -> None:
    """Without energy=True, joules are absent."""
    meter = ResourceMeter()
    with meter.measure("learn"):
        pass
    assert meter.snapshot()["train_joules"] == {"value": None, "status": "absent"}


@pytest.mark.usefixtures("no_zeus")
def test_energy_is_absent_off_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without Zeus, off macOS, energy and idle power are absent."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(ResourceMeter, "idle_seconds", 0.01)
    meter = ResourceMeter(energy=True)
    with meter.measure("learn"):
        pass
    assert meter.snapshot()["train_joules"]["status"] == "absent"
    assert meter.resources()["energy"]["idle_watts"]["status"] == "absent"


def test_bad_device() -> None:
    """Only cpu, cuda and mps are devices."""
    with pytest.raises(ValueError, match="device"):
        ResourceMeter(device="tpu")  # pyrefly: ignore[bad-argument-type]


def test_torch_flops_of_a_matrix_product() -> None:
    """torch FLOPs are measured: 2mnk for an (m, k) by (k, n) product."""
    torch = pytest.importorskip("torch")
    a, b = torch.ones(8, 16), torch.ones(16, 4)
    meter = ResourceMeter(torch_flops=True)
    with meter.measure("predict", n_samples=8):
        a @ b
    record = meter.snapshot()
    assert record["inference_flops"] == {
        "value": 2 * 8 * 16 * 4 / 8,
        "status": "measured",
    }


def test_torch_and_declared_flops_are_estimated() -> None:
    """A call that mixes measured and declared FLOPs is estimated."""
    torch = pytest.importorskip("torch")
    meter = ResourceMeter(torch_flops=True)
    with meter.measure("learn"):
        torch.ones(2, 2) @ torch.ones(2, 2)
        meter.add_flops(10)
    assert meter.snapshot()["train_flops"] == {
        "value": 2 * 2 * 2 * 2 + 10,
        "status": "estimated",
    }


def test_torch_is_needed_for_torch_flops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without torch, asking for torch FLOPs says how to install it."""
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match=r"prolearn\[torch\]"):
        ResourceMeter(torch_flops=True)


def _fake_torch(memory: list[int]) -> types.SimpleNamespace:
    reads = iter(memory)
    return types.SimpleNamespace(
        mps=types.SimpleNamespace(driver_allocated_memory=lambda: next(reads)),
        cuda=types.SimpleNamespace(
            max_memory_allocated=lambda: next(reads),
            get_device_name=lambda: "Fake GPU",
        ),
    )


@pytest.mark.parametrize(
    ("device", "memory", "expected"),
    [("mps", [300, 500, 400], 500), ("cuda", [300, 500, 400], 400)],
)
def test_device_peak_memory(
    monkeypatch: pytest.MonkeyPatch, device: str, memory: list[int], expected: int
) -> None:
    """MPS keeps the largest reading, and CUDA the allocator's own peak."""
    monkeypatch.setattr(resources, "_import_torch", lambda: _fake_torch(memory))
    meter = ResourceMeter(device=device)  # pyrefly: ignore[bad-argument-type]
    for _ in memory:
        with meter.measure("learn"):
            pass
    assert meter.snapshot()["device_peak_memory_bytes"] == {
        "value": expected,
        "status": "measured",
    }


def test_device_peak_memory_is_absent_on_cpu() -> None:
    """On CPU, the device peak is absent."""
    assert ResourceMeter().snapshot()["device_peak_memory_bytes"]["status"] == (
        "absent"
    )


def test_real_mps_memory() -> None:
    """On a Mac with MPS, the device peak is read from torch."""
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("MPS is not available")
    meter = ResourceMeter(device="mps")
    with meter.measure("learn"):
        torch.ones(1024, 1024, device="mps").sum().item()
    reading = meter.snapshot()["device_peak_memory_bytes"]
    assert reading["status"] == "measured"
    assert reading["value"] > 0


def _plist_stream(watts: list[float], seconds: float) -> bytes:
    documents = [
        plistlib.dumps(
            {
                "elapsed_ns": int(seconds * 1e9),
                "processor": {"combined_power": w * 1000},
            }
        )
        for w in watts
    ]
    return b"\x00".join(documents) + b"\x00"


def test_power_samples_are_parsed() -> None:
    """Each plist document becomes one sample, in watts."""
    sampler = _PowerSampler()
    for document in _plist_stream([2.0, 3.0], 0.1).split(b"\x00"):
        sampler._parse(document, 10.0)
    assert sampler.samples == [(9.9, 10.0, 2.0), (9.9, 10.0, 3.0)]


@pytest.mark.parametrize(
    "document",
    [b"", b"not a plist", plistlib.dumps({"elapsed_ns": 1}), plistlib.dumps([])],
)
def test_bad_power_samples_are_skipped(document: bytes) -> None:
    """Documents that are not power samples are skipped."""
    sampler = _PowerSampler()
    sampler._parse(document, 1.0)
    assert sampler.samples == []


def test_energy_integrates_overlapping_samples() -> None:
    """A call gets each sample's power times the time the two overlap."""
    sampler = _PowerSampler()
    sampler.samples = [(0.0, 1.0, 2.0), (1.0, 2.0, 4.0), (2.0, 3.0, 8.0)]
    assert sampler.joules(0.5, 2.0) == pytest.approx(2.0 * 0.5 + 4.0 * 1.0)
    assert sampler.joules(1.25, 1.5) == pytest.approx(4.0 * 0.25)


def test_energy_waits_for_a_covering_sample() -> None:
    """Without a sample that covers the call's end, energy is unknown."""
    sampler = _PowerSampler()
    sampler.samples = [(0.0, 1.0, 2.0)]
    assert sampler.joules(0.5, 1.5, timeout=0.05) is None


@given(
    watts=st.lists(st.floats(0, 100), min_size=1, max_size=20),
    start=st.floats(0, 1),
    length=st.floats(0, 1),
)
def test_energy_is_bounded_by_peak_power(
    watts: list[float], start: float, length: float
) -> None:
    """Energy over a covered call lies between zero and peak power times time."""
    sampler = _PowerSampler()
    sampler.samples = [(float(i), float(i + 1), w) for i, w in enumerate(watts)]
    end = min(start + length, float(len(watts)))
    joules = sampler.joules(start, end, timeout=0)
    assert joules is not None
    assert -1e-9 <= joules <= max(watts) * (end - start) + 1e-9


def _found_powermetrics(_name: str) -> str:
    return "/usr/bin/powermetrics"


def _no_output(*_args: object) -> None:
    return None


def _reply(text: str) -> Callable[..., str]:
    def run(*_args: object) -> str:
        return text

    return run


def _next_of(replies: Iterator[str | None]) -> Callable[..., str | None]:
    def run(*_args: object) -> str | None:
        return next(replies)

    return run


def _fake_powermetrics(tmp_path: Path, watts: float) -> list[str]:
    script = tmp_path / "fake_powermetrics.py"
    script.write_text(
        "import plistlib, sys, time\n"
        "while True:\n"
        f"    doc = plistlib.dumps({{'elapsed_ns': 100_000_000, "
        f"'processor': {{'combined_power': {watts * 1000}}}}})\n"
        "    sys.stdout.buffer.write(doc + b'\\x00')\n"
        "    sys.stdout.buffer.flush()\n"
        "    time.sleep(0.1)\n"
    )
    return [sys.executable, str(script)]


@pytest.mark.usefixtures("no_zeus")
def test_energy_from_a_fake_powermetrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With a 5 W fake sampler, a 0.3 s call costs about 1.5 J."""
    command = _fake_powermetrics(tmp_path, 5.0)
    original = _PowerSampler.__init__

    def init(self: _PowerSampler, _: list[str] | None = None) -> None:
        original(self, command)

    monkeypatch.setattr(_PowerSampler, "__init__", init)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(resources.shutil, "which", _found_powermetrics)
    monkeypatch.setattr(ResourceMeter, "idle_seconds", 0.3)
    with ResourceMeter(energy=True) as meter:
        with meter.measure("learn"):
            time.sleep(0.3)
        reading = meter.snapshot()["train_joules"]
        assert reading["status"] == "measured"
        assert reading["value"] == pytest.approx(1.5, rel=0.25)
        with meter.measure("predict", n_samples=1):
            pass
        short = meter.snapshot()
        energy = meter.resources()["energy"]
    assert short["inference_joules"]["status"] == "estimated"
    assert short["train_joules"]["status"] == "measured"
    assert energy["source"] == "powermetrics"
    assert energy["interval_ms"] == 100
    assert energy["idle_watts"]["status"] == "measured"
    assert energy["idle_watts"]["value"] == pytest.approx(5.0, rel=0.25)


@pytest.mark.usefixtures("no_zeus")
def test_energy_is_absent_if_the_sampler_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the sampler exits at once, as when sudo -n is refused, energy is absent."""
    original = _PowerSampler.__init__

    def init(self: _PowerSampler, _: list[str] | None = None) -> None:
        original(self, [sys.executable, "-c", "raise SystemExit(1)"])

    monkeypatch.setattr(_PowerSampler, "__init__", init)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(resources.shutil, "which", _found_powermetrics)
    with ResourceMeter(energy=True) as meter:
        with meter.measure("learn"):
            pass
        assert meter.snapshot()["train_joules"]["status"] == "absent"


def _sudo_powermetrics_works() -> bool:
    if sys.platform != "darwin":
        return False
    probe = subprocess.run(
        ["sudo", "-n", "powermetrics", "-n", "1", "-i", "100"],
        capture_output=True,
        check=False,
    )
    return probe.returncode == 0


@pytest.mark.skipif(
    not _sudo_powermetrics_works(), reason="needs macOS and sudo -n powermetrics"
)
@pytest.mark.usefixtures("no_zeus")
def test_real_energy() -> None:
    """On this Mac, a busy half second costs positive joules."""
    with ResourceMeter(energy=True) as meter:
        with meter.measure("learn"):
            deadline = time.perf_counter() + 0.5
            while time.perf_counter() < deadline:
                pass
        reading = meter.snapshot()["train_joules"]
    assert reading["status"] == "measured"
    assert reading["value"] > 0


def test_resources_needs_a_snapshot() -> None:
    """The resources block repeats a snapshot, so one must come first."""
    with pytest.raises(RuntimeError, match="snapshot"):
        ResourceMeter().resources()


def test_resources_block() -> None:
    """The block repeats the last snapshot and describes the machine."""
    meter = ResourceMeter()
    with meter.measure("learn"):
        pass
    last = meter.snapshot()
    block = meter.resources()
    assert block["totals"] == last
    assert set(block["hardware"]) == {"chip", "gpu", "memory_bytes", "os"}
    assert block["hardware"]["memory_bytes"] > 0
    assert set(block["versions"]) == {
        "python",
        "prolearn",
        "numpy",
        "scikit-learn",
        "torch",
        "jsonschema",
        "zeus",
    }
    assert block["versions"]["jsonschema"] is not None
    assert block["energy"] == {
        "source": None,
        "interval_ms": None,
        "idle_watts": {"value": None, "status": "absent"},
        "other_load": block["energy"]["other_load"],
    }
    assert block["energy"]["other_load"] in (True, False, None)
    assert block["flops"] == {"skipped_ops": None}


def test_git_state_of_this_checkout() -> None:
    """Imported from a git checkout, the package records its commit."""
    state = resources._git_state()
    if state["sha"] is None:
        pytest.skip("prolearn is not imported from a git checkout")
    assert len(state["sha"]) == 40
    assert isinstance(state["dirty"], bool)


def test_git_state_outside_a_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    """When git cannot place the module, the commit is absent."""
    monkeypatch.setattr(resources, "_run", _no_output)
    assert resources._git_state() == {"sha": None, "dirty": None}


def test_hardware_names_a_cuda_gpu() -> None:
    """On CUDA, the GPU's name comes from torch."""
    gpu = resources._hardware("cuda", _fake_torch([]))["gpu"]
    assert gpu == "Fake GPU"


calls = st.lists(
    st.tuples(st.sampled_from(["perceive", "learn", "predict"]), st.integers(1, 5)),
    max_size=8,
)


@settings(max_examples=30, deadline=None)
@given(rounds=st.lists(calls, min_size=1, max_size=4))
def test_training_totals_never_fall(rounds: list[list[tuple[str, int]]]) -> None:
    """Across snapshots, training seconds and updates never decrease."""
    meter = ResourceMeter()
    seconds: list[float] = []
    updates: list[Any] = []
    for round_ in rounds:
        for step, n in round_:
            with meter.measure(step, n_samples=n if step == "predict" else None):
                if step == "learn":
                    meter.add_updates(n)
        record = meter.snapshot()
        seconds.append(record["train_seconds"]["value"])
        updates.append(record["updates"]["value"] or 0)
    assert seconds == sorted(seconds)
    assert updates == sorted(updates)


def test_sampler_that_cannot_start() -> None:
    """A sampler whose command does not exist reports that it did not start."""
    assert not _PowerSampler(["/nonexistent/powermetrics"]).start()


def test_sampler_that_stays_silent() -> None:
    """A sampler that prints nothing in time is stopped and reports failure."""
    sampler = _PowerSampler([sys.executable, "-c", "import time; time.sleep(30)"])
    sampler.startup_timeout = 0.2
    assert not sampler.start()
    assert sampler._process is not None
    assert sampler._process.poll() is not None


def test_run_of_a_missing_command() -> None:
    """A command that cannot run gives no output."""
    assert resources._run(["/nonexistent/command"]) is None


@pytest.mark.parametrize("system", ["darwin", "linux"])
def test_hardware_reads_the_chip(monkeypatch: pytest.MonkeyPatch, system: str) -> None:
    """The chip comes from sysctl on macOS and /proc/cpuinfo on Linux."""
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(resources, "_run", _reply("Fake Chip"))
    real_exists, real_read = Path.exists, Path.read_text

    def exists(path: Path) -> bool:
        return str(path) == "/proc/cpuinfo" or real_exists(path)

    def read_text(path: Path, *args: Any, **kwargs: Any) -> str:
        if str(path) == "/proc/cpuinfo":
            return "processor\t: 0\nmodel name\t: Fake Chip\n"
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", exists)
    monkeypatch.setattr(Path, "read_text", read_text)
    assert resources._hardware()["chip"] == "Fake Chip"


def test_hardware_names_an_mps_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """On MPS, the GPU is named after the chip."""
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(resources, "_run", _reply("Apple M4"))
    assert resources._hardware("mps")["gpu"] == "Apple M4 GPU (MPS)"


def test_hardware_without_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the memory size cannot be read, it is null."""

    def fail(_name: str) -> int:
        raise ValueError

    monkeypatch.setattr(resources.os, "sysconf", fail)
    assert resources._hardware()["memory_bytes"] is None


def test_versions_of_missing_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    """A library that is not installed has a null version."""

    def missing(name: str) -> str:
        raise resources.importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(resources.importlib.metadata, "version", missing)
    found = resources._versions()
    assert found["python"]
    assert found["torch"] is None


def test_git_state_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without git, the commit is absent."""
    monkeypatch.setattr(resources.shutil, "which", _no_output)
    assert resources._git_state() == {"sha": None, "dirty": None}


def test_git_state_when_the_commit_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If git places the package but gives no commit, the commit is absent."""
    replies = iter(["__init__.py", None, ""])
    monkeypatch.setattr(resources, "_run", _next_of(replies))
    assert resources._git_state() == {"sha": None, "dirty": None}


def test_skipped_torch_ops_are_listed() -> None:
    """Ops without a FLOP formula are listed with their counts."""
    torch = pytest.importorskip("torch")
    meter = ResourceMeter(torch_flops=True)
    x = torch.randn(4, 4)
    for _ in range(2):
        with meter.measure("learn"):
            (x @ x).relu()
    meter.snapshot()
    skipped = meter.resources()["flops"]["skipped_ops"]
    assert skipped["aten.relu"] == 2
    assert "aten.mm" not in skipped


def test_sampler_windows_in_one_sweep() -> None:
    """Many windows integrate as one window each, and uncovered ones are None."""
    sampler = _PowerSampler()
    sampler.samples = [(0.0, 1.0, 2.0), (1.0, 2.0, 4.0), (2.0, 3.0, 8.0)]
    windows = [(0.0, 0.5), (0.5, 2.0), (2.5, 3.0), (2.5, 3.5)]
    assert sampler.joules_many(windows, timeout=0) == [
        pytest.approx(1.0),
        pytest.approx(2.0 * 0.5 + 4.0),
        pytest.approx(4.0),
        None,
    ]


def test_sampler_prunes_samples_no_call_needs() -> None:
    """Samples that end before a time are dropped."""
    sampler = _PowerSampler()
    sampler.samples = [(0.0, 1.0, 2.0), (1.0, 2.0, 4.0), (2.0, 3.0, 8.0)]
    sampler.prune(before=1.5)
    assert sampler.samples == [(1.0, 2.0, 4.0), (2.0, 3.0, 8.0)]


def test_short_windows_are_estimated() -> None:
    """A window shorter than one sample is labeled estimated."""
    sampler = _PowerSampler()
    assert sampler.status(0.0, 0.05) == "estimated"
    assert sampler.status(0.0, 0.1) == "measured"


class _FakeSoC:
    cpu_total_mj = 1000
    gpu_mj = 200
    gpu_sram_mj = 10
    ane_mj = 40
    dram_mj = 50


class _FakeMeasurement:
    def __init__(self, soc: bool) -> None:
        self.gpu_energy = {0: 3.0}
        self.cpu_energy = {0: 1.0}
        self.dram_energy = {0: 0.5}
        self.soc_energy = _FakeSoC() if soc else None


class _FakeMonitor:
    """Stands in for ``zeus.monitor.ZeusMonitor``: 2 J per window."""

    def __init__(
        self, gpus: list[int], cpus: list[int], soc: bool, joules: float = 2.0
    ) -> None:
        self.gpu_indices = gpus
        self.cpu_indices = cpus
        self.soc_is_present = soc
        self.joules = joules
        self.open: list[str] = []

    def begin_window(self, key: str, sync_execution: bool = True) -> None:
        self.open.append(key)

    def end_window(self, key: str, sync_execution: bool = True) -> Any:
        assert self.open.pop() == key
        return types.SimpleNamespace(
            gpu_energy={0: self.joules},
            cpu_energy=None,
            dram_energy=None,
            soc_energy=None,
        )


def test_zeus_measurement_sums_every_rail() -> None:
    """GPU, CPU, DRAM and SoC rails add up, the SoC in millijoules."""
    assert resources._zeus_joules(_FakeMeasurement(soc=False)) == pytest.approx(4.5)
    assert resources._zeus_joules(_FakeMeasurement(soc=True)) == pytest.approx(5.8)


@pytest.mark.parametrize(
    ("gpus", "cpus", "soc", "name", "status"),
    [
        ([0], [], False, "zeus-gpu", "measured"),
        ([0], [0], False, "zeus-gpu+zeus-rapl", "measured"),
        ([], [], True, "zeus-apple", "estimated"),
    ],
)
def test_zeus_source_names_and_labels(
    gpus: list[int], cpus: list[int], soc: bool, name: str, status: str
) -> None:
    """The source names the counters Zeus found, and Apple readings are estimated."""
    source = resources._ZeusEnergy(_FakeMonitor(gpus, cpus, soc), sync=False)
    assert source.name == name
    assert source.window_status == status


def _fake_zeus(monitor: _FakeMonitor) -> Callable[[str], Any]:
    def start(_device: str) -> Any:
        return resources._ZeusEnergy(monitor, sync=False)

    return start


def test_meter_reads_energy_through_zeus(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each call gets its window's energy, and idle power comes from a window."""
    monkeypatch.setattr(
        resources, "_start_zeus", _fake_zeus(_FakeMonitor([0], [], False))
    )
    monkeypatch.setattr(ResourceMeter, "idle_seconds", 0.05)
    meter = ResourceMeter(energy=True)
    for _ in range(3):
        with meter.measure("learn"):
            pass
    with meter.measure("predict", n_samples=4):
        pass
    record = meter.snapshot()
    energy = meter.resources()["energy"]
    assert record["train_joules"] == {"value": pytest.approx(6.0), "status": "measured"}
    assert record["inference_joules"] == {
        "value": pytest.approx(0.5),
        "status": "measured",
    }
    assert energy["source"] == "zeus-gpu"
    assert energy["interval_ms"] is None
    assert energy["idle_watts"]["status"] == "measured"
    assert energy["idle_watts"]["value"] == pytest.approx(2.0 / 0.05, rel=0.5)


def test_zeus_window_closes_when_a_call_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A call that raises still ends its Zeus window."""
    monitor = _FakeMonitor([0], [], False)
    monkeypatch.setattr(resources, "_start_zeus", _fake_zeus(monitor))
    meter = ResourceMeter(energy=True)
    with pytest.raises(KeyError), meter.measure("learn"):
        raise KeyError
    assert monitor.open == []


def test_start_zeus_without_zeus(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without Zeus installed, there is no Zeus source."""
    monkeypatch.setitem(sys.modules, "zeus.monitor", None)
    assert resources._start_zeus("cpu") is None


def _monitor_module(monitor: Callable[..., Any]) -> types.ModuleType:
    module = types.ModuleType("zeus.monitor")
    module.ZeusMonitor = monitor  # type: ignore[attr-defined]
    return module


def _failing_monitor(**_kwargs: object) -> Any:
    raise RuntimeError("no devices")


def _empty_monitor(**_kwargs: object) -> Any:
    return _FakeMonitor([], [], False)


def _gpu_monitor(**kwargs: object) -> Any:
    assert kwargs == {"gpu_indices": None}
    return _FakeMonitor([0], [], False)


def test_start_zeus_when_zeus_fails_or_finds_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Zeus that raises or finds no counter gives no source."""
    monkeypatch.setitem(sys.modules, "zeus.monitor", _monitor_module(_failing_monitor))
    assert resources._start_zeus("cpu") is None
    monkeypatch.setitem(sys.modules, "zeus.monitor", _monitor_module(_empty_monitor))
    assert resources._start_zeus("cpu") is None


def test_start_zeus_on_cuda_reads_every_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """On CUDA, Zeus reads every visible GPU and syncs with torch."""
    monkeypatch.setitem(sys.modules, "zeus.monitor", _monitor_module(_gpu_monitor))
    source = resources._start_zeus("cuda")
    assert source is not None
    assert source.sync
    assert source.name == "zeus-gpu"


def _zeus_works() -> bool:
    try:
        return resources._start_zeus("cpu") is not None
    except Exception:
        return False


@pytest.mark.skipif(not _zeus_works(), reason="needs Zeus and a counter it can read")
def test_real_zeus_energy(monkeypatch: pytest.MonkeyPatch) -> None:
    """On this machine, Zeus gives a busy half second positive joules."""
    monkeypatch.setattr(ResourceMeter, "idle_seconds", 0.2)
    meter = ResourceMeter(energy=True)
    with meter.measure("learn"):
        deadline = time.perf_counter() + 0.5
        while time.perf_counter() < deadline:
            pass
    reading = meter.snapshot()["train_joules"]
    assert reading["status"] in ("measured", "estimated")
    assert reading["value"] > 0
    assert meter.resources()["energy"]["idle_watts"]["value"] >= 0


def _load(value: float) -> Callable[[], tuple[float, float, float]]:
    def read() -> tuple[float, float, float]:
        return (value, value, value)

    return read


def _unreadable_load() -> tuple[float, float, float]:
    raise OSError("no load average")


def test_other_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """Load above the bounds sets the flag, and nothing readable leaves it null."""
    monkeypatch.setattr(resources.os, "cpu_count", lambda: 10)
    monkeypatch.setattr(resources.os, "getloadavg", _load(2.0))
    assert resources._other_load("cpu", None) is True
    monkeypatch.setattr(resources.os, "getloadavg", _load(0.5))
    assert resources._other_load("cpu", None) is False
    busy_gpu = types.SimpleNamespace(cuda=types.SimpleNamespace(utilization=lambda: 50))
    assert resources._other_load("cuda", busy_gpu) is True
    monkeypatch.setattr(resources.os, "getloadavg", _unreadable_load)
    assert resources._other_load("cpu", None) is None


class _SilentSampler:
    """A sampler that starts but never covers a window."""

    name = "powermetrics"
    interval_ms = 100

    def start(self) -> bool:
        return True

    def joules(self, _start: float, _end: float) -> None:
        return None

    def joules_many(self, windows: list[tuple[float, float]]) -> list[None]:
        return [None for _ in windows]

    def status(self, _start: float, _end: float) -> str:
        return "measured"

    def prune(self, before: float) -> None:
        """Nothing to drop."""

    def stop(self) -> None:
        """Nothing to stop."""


@pytest.mark.usefixtures("no_zeus")
def test_uncovered_windows_make_energy_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """A call or idle window no sample covers has absent energy."""
    monkeypatch.setattr(resources, "_PowerSampler", _SilentSampler)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(resources.shutil, "which", _found_powermetrics)
    monkeypatch.setattr(ResourceMeter, "idle_seconds", 0.01)
    meter = ResourceMeter(energy=True)
    with meter.measure("learn"):
        pass
    assert meter.snapshot()["train_joules"] == {"value": None, "status": "absent"}
    assert meter.resources()["energy"]["idle_watts"]["status"] == "absent"

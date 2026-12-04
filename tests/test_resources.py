"""Tests for the resource meter."""

from __future__ import annotations

import hashlib
import pickle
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
from prolearn.resources import ResourceMeter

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
    "worker_peak_memory_bytes",
    "state_bytes",
    "parameters",
    "model_bytes",
}


@pytest.fixture(autouse=True)
def _no_idle_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the idle-power wait unless a test sets it."""
    monkeypatch.setattr(ResourceMeter, "idle_seconds", 0.0)


_REAL_GIT_STATE = resources._git_state


@pytest.fixture(autouse=True)
def _real_git_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test the real git reader, which conftest.py replaces elsewhere."""
    monkeypatch.setattr(resources, "_git_state", _REAL_GIT_STATE)


@pytest.fixture(autouse=True)
def _fresh_reads() -> Iterator[None]:
    """Read the chip and the lock again in each test, which may fake them."""
    resources._chip.cache_clear()
    resources._checkout_top.cache_clear()
    yield
    resources._chip.cache_clear()
    resources._checkout_top.cache_clear()


@pytest.fixture
def no_zeus(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the meter run as if Zeus were missing."""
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


@pytest.mark.parametrize("n_samples", [None, 0, 1.5, float("inf"), True])
def test_predict_needs_samples(n_samples: Any) -> None:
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
    """A call that raises counts toward the totals (decision 166)."""
    meter = ResourceMeter()

    def fail() -> None:
        with meter.measure("learn"):
            meter.add_updates(3)
            meter.add_flops(10)
            time.sleep(0.01)
            raise KeyError

    with pytest.raises(KeyError):
        fail()
    readings = meter.snapshot()
    assert readings["updates"] == {"value": 3, "status": "measured"}
    assert readings["train_flops"] == {"value": 10.0, "status": "estimated"}
    assert readings["train_seconds"]["value"] >= 0.01
    with meter.measure("learn"):
        pass


@pytest.mark.parametrize("n", [1.5, float("inf"), True])
def test_updates_must_be_integers(n: Any) -> None:
    """A fractional, infinite or bool update count is refused."""
    meter = ResourceMeter()
    with meter.measure("learn"), pytest.raises(ValueError, match="integer"):
        meter.add_updates(n)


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


@pytest.mark.parametrize("n", [float("nan"), float("inf")])
def test_declared_flops_must_be_finite(n: float) -> None:
    """NaN or infinite FLOPs are refused."""
    meter = ResourceMeter()
    with meter.measure("learn"), pytest.raises(ValueError, match="finite"):
        meter.add_flops(n)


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


def test_declared_flops_can_be_measured() -> None:
    """An exact count is labeled measured, and mixing it with estimates is not."""
    meter = ResourceMeter()
    with meter.measure("learn"):
        meter.add_flops(100, status="measured")
    assert meter.snapshot()["train_flops"] == {"value": 100.0, "status": "measured"}
    with meter.measure("learn"):
        meter.add_flops(100, status="measured")
        meter.add_flops(1)
    assert meter.snapshot()["train_flops"] == {"value": 201.0, "status": "estimated"}


def test_declared_flops_need_a_known_label() -> None:
    """Only the labels estimated and measured can be declared."""
    meter = ResourceMeter()
    with meter.measure("learn"), pytest.raises(ValueError, match="status"):
        meter.add_flops(1, status="absent")  # pyrefly: ignore[bad-argument-type]


def test_flops_can_follow_the_call() -> None:
    """FLOPs added after a call go to it, and add nothing to its time."""
    meter = ResourceMeter()
    with meter.measure("predict", n_samples=2):
        pass
    time.sleep(0.01)
    meter.add_flops(6, status="measured")
    record = meter.snapshot()
    assert record["inference_flops"] == {"value": 3.0, "status": "measured"}
    assert record["inference_seconds"]["value"] < 0.005


def test_flops_after_the_call_end_at_the_next_call_or_snapshot() -> None:
    """Once the next call starts, or a snapshot is taken, a call is closed."""
    meter = ResourceMeter()
    with meter.measure("learn"):
        meter.add_flops(1)
    with meter.measure("learn"):
        pass
    meter.add_flops(5)
    assert meter.snapshot()["train_flops"] == {"value": 6.0, "status": "estimated"}
    with pytest.raises(RuntimeError, match="right after"):
        meter.add_flops(1)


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


def test_model_size_is_the_learners_report() -> None:
    """``parameters_`` and ``model_bytes_`` are read, from a wrapped learner
    too, and are absent from a learner without them."""

    class Sized:
        parameters_ = 12
        model_bytes_ = 96
        state_bytes_ = 200

    class Wrapper:
        estimator_ = Sized()

    for learner in (Sized(), Wrapper()):
        record = ResourceMeter().snapshot(learner)
        assert record["parameters"] == {"value": 12, "status": "measured"}
        assert record["model_bytes"] == {"value": 96, "status": "measured"}
    for learner in (None, {"weights": [1, 2]}):
        record = ResourceMeter().snapshot(learner)
        assert record["parameters"] == {"value": None, "status": "absent"}
        assert record["model_bytes"] == {"value": None, "status": "absent"}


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
def test_energy_is_absent_without_zeus(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without Zeus, energy and idle power are absent."""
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


@pytest.mark.parametrize(
    ("product", "flops"),
    [
        ("mv", 2 * 8 * 16),
        ("dot", 2 * 16),
        ("addmv", 2 * 8 * 16),
        ("addmm_activation", 2 * 8 * 16 * 4),
    ],
)
def test_torch_flops_of_vector_products(product: str, flops: int) -> None:
    """The meter's own formulas count products torch has none for (decision 167)."""
    torch = pytest.importorskip("torch")
    a, b, v, w = torch.ones(8, 16), torch.ones(16, 4), torch.ones(16), torch.ones(8)
    run = {
        "mv": lambda: a @ v,
        "dot": lambda: torch.dot(v, v),
        "addmv": lambda: torch.addmv(w, a, v),
        "addmm_activation": lambda: torch.ops.aten._addmm_activation(
            torch.ones(8, 4), a, b
        ),
    }[product]
    meter = ResourceMeter(torch_flops=True)
    with meter.measure("learn"):
        run()
    assert meter.snapshot()["train_flops"] == {"value": flops, "status": "measured"}


@pytest.mark.parametrize(
    ("mask", "products"),
    [
        ((True, True, True), 2),
        ((False, True, True), 1),
        ((True, False, False), 1),
        ((False, False, True), 0),
    ],
)
def test_linear_backward_flops_count_each_gradient_product(
    mask: tuple[bool, bool, bool], products: int
) -> None:
    """MPS's fused linear backward costs one mm per input or weight gradient."""
    flops = resources._linear_backward_flops((4, 16, 64), (4, 16, 32), (32, 64), mask)
    assert flops == products * 2 * 4 * 16 * 64 * 32


@pytest.mark.parametrize(
    ("mask", "products"), [((True, True, True), 2), ((False, True, False), 1)]
)
def test_the_meter_counts_linear_backward_as_torch_calls_it(
    mask: list[bool], products: int
) -> None:
    """torch's counter hands the formula shapes and the mask, off MPS too.

    ``aten.linear_backward`` has kernels only for MPS, so this test gives it a
    CPU kernel for its duration. That runs the formula through
    ``FlopCounterMode`` on any machine, as MPS training does.
    """
    torch = pytest.importorskip("torch")

    def kernel(x: Any, grad: Any, weight: Any, output_mask: list[bool]) -> Any:
        rows = grad.reshape(-1, grad.shape[-1])
        return (
            grad @ weight if output_mask[0] else None,
            rows.T @ x.reshape(-1, x.shape[-1]) if output_mask[1] else None,
            rows.sum(0) if output_mask[2] else None,
        )

    library = torch.library.Library("aten", "IMPL")
    library.impl("linear_backward", kernel, "CPU")
    try:
        x, grad, weight = (
            torch.ones(4, 16, 64),
            torch.ones(4, 16, 32),
            torch.ones(32, 64),
        )
        meter = ResourceMeter(torch_flops=True)
        with meter.measure("learn"):
            torch.ops.aten.linear_backward(x, grad, weight, list(mask))
    finally:
        library._destroy()
    assert meter.snapshot()["train_flops"] == {
        "value": products * 2 * 4 * 16 * 64 * 32,
        "status": "measured",
    }


@pytest.mark.parametrize("shape", [(16, 64), (4, 16, 64)])
@pytest.mark.parametrize("input_grad", [False, True])
@pytest.mark.slow
def test_linear_layer_flops_match_between_cpu_and_mps(
    shape: tuple[int, ...], input_grad: bool
) -> None:
    """A linear layer's forward and backward count the same on MPS as on the CPU."""
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("needs MPS")

    def train_flops(device: str) -> float:
        layer = torch.nn.Linear(64, 32).to(device)
        x = torch.ones(*shape, device=device, requires_grad=input_grad)
        meter = ResourceMeter(torch_flops=True)
        with meter.measure("learn"):
            layer(x).sum().backward()
        return meter.snapshot()["train_flops"]["value"]

    assert train_flops("mps") == train_flops("cpu") > 0


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_device_syncs_at_each_call_edge(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    """The meter waits for the GPU before the start and end times (decision 168)."""
    log: list[str] = []
    monkeypatch.setattr(resources, "_import_torch", lambda: _fake_torch([1, 1], log))
    meter = ResourceMeter(device=device)  # pyrefly: ignore[bad-argument-type]
    log.clear()
    with meter.measure("learn"):
        log.append("block")
    assert log == ["sync", "block", "sync"]


def _failing_sync_torch(fail_on: int) -> Any:
    """A fake torch whose ``fail_on``-th synchronize raises."""
    torch = _fake_torch([1, 1, 1])
    calls = iter(range(1, 100))

    def synchronize() -> None:
        if next(calls) == fail_on:
            raise RuntimeError("device error")

    torch.cuda.synchronize = synchronize
    return torch


def test_a_failing_end_sync_still_records_the_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The end time is taken even when the end sync raises."""
    monkeypatch.setattr(resources, "_import_torch", lambda: _failing_sync_torch(2))
    meter = ResourceMeter(device="cuda")

    def run() -> None:
        with meter.measure("learn"):
            pass

    with pytest.raises(RuntimeError, match="device error"):
        run()
    seconds = meter.snapshot()["train_seconds"]["value"]
    assert 0 <= seconds < 1


def test_a_failing_start_sync_leaves_the_meter_usable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call that fails before its clock starts counts nothing and blocks nothing."""
    monkeypatch.setattr(resources, "_import_torch", lambda: _failing_sync_torch(1))
    meter = ResourceMeter(device="cuda")

    def run() -> None:
        with meter.measure("learn"):
            pass

    with pytest.raises(RuntimeError, match="device error"):
        run()
    with meter.measure("learn"):
        meter.add_updates(1)
    assert meter.snapshot()["updates"] == {"value": 1, "status": "measured"}


def test_a_failing_peak_read_still_records_the_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the device peak cannot be read, the call still counts."""
    torch = _fake_torch([])

    def fail() -> int:
        raise RuntimeError("allocator error")

    torch.cuda.max_memory_allocated = fail
    monkeypatch.setattr(resources, "_import_torch", lambda: torch)
    meter = ResourceMeter(device="cuda")

    def run() -> None:
        with meter.measure("learn"):
            meter.add_updates(2)

    with pytest.raises(RuntimeError, match="allocator error"):
        run()
    assert meter.snapshot()["updates"] == {"value": 2, "status": "measured"}


def test_a_failing_flop_read_leaves_flops_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the FLOP count cannot be read, the call counts with absent FLOPs."""
    pytest.importorskip("torch")
    meter = ResourceMeter(torch_flops=True)
    real = meter._flop_counter

    def counter() -> Any:
        mode = real()

        def fail() -> int:
            raise RuntimeError("counter error")

        mode.get_total_flops = fail
        return mode

    monkeypatch.setattr(meter, "_flop_counter", counter)

    def run() -> None:
        with meter.measure("learn"):
            meter.add_updates(1)

    with pytest.raises(RuntimeError, match="counter error"):
        run()
    record = meter.snapshot()
    assert record["updates"] == {"value": 1, "status": "measured"}
    assert record["train_flops"] == {"value": None, "status": "absent"}


def test_cuda_peak_resets_when_a_meter_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each meter's CUDA peak is its own (decision 170)."""
    log: list[str] = []
    monkeypatch.setattr(resources, "_import_torch", lambda: _fake_torch([], log))
    ResourceMeter(device="cuda")
    assert log == ["reset"]


def test_python_peak_resets_when_a_meter_starts() -> None:
    """A second meter does not inherit the first one's Python peak."""
    import tracemalloc

    first = ResourceMeter(trace_python_memory=True)
    with first.measure("learn"):
        big = bytearray(8_000_000)
        del big
    assert first.snapshot()["python_peak_memory_bytes"]["value"] > 8_000_000
    second = ResourceMeter(trace_python_memory=True)
    assert second.snapshot()["python_peak_memory_bytes"]["value"] < 8_000_000
    second.close()
    assert tracemalloc.is_tracing()
    first.close()
    assert not tracemalloc.is_tracing()


def test_closing_stops_tracing_even_when_the_run_raises() -> None:
    """The context manager stops the tracing it started (decision 172)."""
    import tracemalloc

    def run() -> None:
        with ResourceMeter(trace_python_memory=True) as meter:
            assert tracemalloc.is_tracing()
            with meter.measure("learn"):
                raise KeyError

    with pytest.raises(KeyError):
        run()
    assert not tracemalloc.is_tracing()


def test_torch_is_needed_for_torch_flops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without torch, asking for torch FLOPs says how to install it."""
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match=r"prolearn\[torch\]"):
        ResourceMeter(torch_flops=True)


def _fake_torch(memory: list[int], log: list[str] | None = None) -> Any:
    reads = iter(memory)
    log = [] if log is None else log
    return types.SimpleNamespace(
        mps=types.SimpleNamespace(
            driver_allocated_memory=lambda: next(reads),
            synchronize=lambda: log.append("sync"),
        ),
        cuda=types.SimpleNamespace(
            max_memory_allocated=lambda: next(reads),
            get_device_name=lambda: "Fake GPU",
            synchronize=lambda: log.append("sync"),
            reset_peak_memory_stats=lambda: log.append("reset"),
            current_device=lambda: 0,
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


def test_resources_block() -> None:
    """The block repeats the last snapshot and describes the machine."""
    meter = ResourceMeter()
    with meter.measure("learn"):
        pass
    meter.snapshot()
    block = meter.resources()
    assert "totals" not in block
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
        "idle_watts": {"value": None, "status": "absent"},
        "other_load": block["energy"]["other_load"],
    }
    assert block["energy"]["other_load"] in (True, False, None)
    assert "flops" not in block
    assert set(block["environment"]) == {"torch_threads", "uv_lock_sha256"}


def test_environment_records_torch_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """With torch importable, its CPU thread count is recorded."""
    fake = types.SimpleNamespace(get_num_threads=lambda: 3)
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert resources._environment()["torch_threads"] == 3


def test_environment_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without torch, the thread count is null."""
    monkeypatch.setitem(sys.modules, "torch", None)
    assert resources._environment()["torch_threads"] is None


def test_lock_hash_of_this_checkout() -> None:
    """Imported from a git checkout, the hash is that of its uv.lock."""
    digest = resources._lock_hash()
    if digest is None:
        pytest.skip("prolearn is not imported from a git checkout")
    lock = Path(resources.__file__).resolve().parents[2] / "uv.lock"
    assert digest == hashlib.sha256(lock.read_bytes()).hexdigest()


def test_lock_hash_outside_a_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    """When git cannot place the module, the hash is absent."""
    monkeypatch.setattr(resources, "_run", _no_output)
    assert resources._lock_hash() is None


def test_lock_hash_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without git, the hash is absent."""
    monkeypatch.setattr(resources.shutil, "which", _no_output)
    assert resources._lock_hash() is None


def test_lock_hash_without_a_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A checkout with no uv.lock has no hash, and one with a lock has its hash."""
    replies = iter(["__init__.py", str(tmp_path), "__init__.py", str(tmp_path)])
    monkeypatch.setattr(resources, "_run", _next_of(replies))
    assert resources._lock_hash() is None
    (tmp_path / "uv.lock").write_bytes(b"lock")
    assert resources._lock_hash() == hashlib.sha256(b"lock").hexdigest()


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


def test_public_hardware_names_the_cpu_without_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On the CPU, hardware matches the run record's block and imports no
    torch."""
    imported: list[str] = []
    real = resources.importlib.import_module

    def import_module(name: str) -> Any:
        imported.append(name)
        return real(name)

    monkeypatch.setattr(resources.importlib, "import_module", import_module)
    assert resources.hardware("cpu") == resources._hardware("cpu")
    assert resources.hardware()["gpu"] is None
    assert "torch" not in imported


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


def _fifty_watts(_gpu: int) -> int:
    return 50_000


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
        # Zeus's power reader, in mW: 50 W.
        self.gpus = types.SimpleNamespace(get_instant_power_usage=_fifty_watts)

    def begin_window(self, key: str, sync_execution: bool = True) -> None:
        self.open.append(key)

    def end_window(self, key: str, sync_execution: bool = True) -> Any:
        assert self.open.pop() == key
        return types.SimpleNamespace(
            time=0.01,
            gpu_energy={0: self.joules},
            cpu_energy=None,
            dram_energy=None,
            soc_energy=None,
        )


def test_zeus_measurement_sums_every_rail() -> None:
    """GPU, CPU, DRAM and SoC rails add up, the SoC in millijoules."""
    assert resources._zeus_joules(_FakeMeasurement(soc=False)) == pytest.approx(4.5)
    assert resources._zeus_joules(_FakeMeasurement(soc=True)) == pytest.approx(5.8)


def test_zeus_rails_this_chip_lacks_count_as_zero() -> None:
    """A rail Zeus gives as None adds nothing."""
    soc = types.SimpleNamespace(
        cpu_total_mj=1000, gpu_mj=None, gpu_sram_mj=None, ane_mj=200, dram_mj=None
    )
    measurement = types.SimpleNamespace(
        gpu_energy={}, cpu_energy=None, dram_energy=None, soc_energy=soc
    )
    assert resources._zeus_joules(measurement) == pytest.approx(1.2)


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
    source = resources._ZeusEnergy(_FakeMonitor(gpus, cpus, soc))
    assert source.name == name
    assert source.window_status == status


def _fake_zeus(monitor: _FakeMonitor) -> Callable[..., Any]:
    def start(_gpu: int | None = None) -> Any:
        return resources._ZeusEnergy(monitor)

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
    assert energy["idle_watts"]["status"] == "measured"
    assert energy["idle_watts"]["value"] == pytest.approx(2.0 / 0.05, rel=0.5)


def test_a_failing_zeus_begin_leaves_the_meter_usable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the energy window cannot open, the meter takes new calls."""
    monitor = _FakeMonitor([0], [], False)
    monkeypatch.setattr(resources, "_start_zeus", _fake_zeus(monitor))
    meter = ResourceMeter(energy=True)

    def fail(_key: str, sync_execution: bool = True) -> None:
        raise RuntimeError("counter error")

    monkeypatch.setattr(monitor, "begin_window", fail)

    def run() -> None:
        with meter.measure("learn"):
            pass

    with pytest.raises(RuntimeError, match="counter error"):
        run()
    assert meter._current is None
    assert monitor.open == []


def test_a_failing_zeus_end_still_records_the_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the energy window cannot close, the call counts with absent energy."""
    monitor = _FakeMonitor([0], [], False)
    monkeypatch.setattr(resources, "_start_zeus", _fake_zeus(monitor))
    meter = ResourceMeter(energy=True)

    def fail(_key: str, sync_execution: bool = True) -> Any:
        raise RuntimeError("counter error")

    monkeypatch.setattr(monitor, "end_window", fail)

    def run() -> None:
        with meter.measure("learn"):
            meter.add_updates(1)

    with pytest.raises(RuntimeError, match="counter error"):
        run()
    record = meter.snapshot()
    assert record["updates"] == {"value": 1, "status": "measured"}
    assert record["train_joules"]["status"] == "absent"


def test_a_zero_gpu_reading_is_estimated(monkeypatch: pytest.MonkeyPatch) -> None:
    """A window shorter than the counter's update gets power times time (171)."""
    monitor = _FakeMonitor([0], [], False, joules=0.0)
    monkeypatch.setattr(resources, "_start_zeus", _fake_zeus(monitor))
    meter = ResourceMeter(energy=True)
    with meter.measure("learn"):
        pass
    monitor.joules = 2.0
    with meter.measure("predict", n_samples=1):
        pass
    record = meter.snapshot()
    assert record["train_joules"] == {
        "value": pytest.approx(50 * 0.01),
        "status": "estimated",
    }
    assert record["inference_joules"] == {"value": 2.0, "status": "measured"}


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
    assert resources._start_zeus() is None


def _monitor_module(monitor: Callable[..., Any]) -> types.ModuleType:
    module = types.ModuleType("zeus.monitor")
    module.ZeusMonitor = monitor  # type: ignore[attr-defined]
    return module


def _failing_monitor(**_kwargs: object) -> Any:
    raise RuntimeError("no devices")


def _empty_monitor(**_kwargs: object) -> Any:
    return _FakeMonitor([], [], False)


def _gpu_monitor(**kwargs: object) -> Any:
    assert kwargs == {"gpu_indices": [2]}
    return _FakeMonitor([2], [], False)


def test_start_zeus_when_zeus_fails_or_finds_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Zeus that raises or finds no counter gives no source."""
    monkeypatch.setitem(sys.modules, "zeus.monitor", _monitor_module(_failing_monitor))
    assert resources._start_zeus() is None
    monkeypatch.setitem(sys.modules, "zeus.monitor", _monitor_module(_empty_monitor))
    assert resources._start_zeus() is None


def test_start_zeus_reads_one_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Zeus reads only the GPU it is given (decision 169)."""
    monkeypatch.setitem(sys.modules, "zeus.monitor", _monitor_module(_gpu_monitor))
    source = resources._start_zeus(2)
    assert source is not None
    assert source.name == "zeus-gpu"


def _zeus_works() -> bool:
    try:
        return resources._start_zeus() is not None
    except Exception:
        return False


@pytest.mark.slow
def test_real_zeus_energy(monkeypatch: pytest.MonkeyPatch) -> None:
    """On this machine, Zeus gives a busy half second positive joules."""
    # Checked here, not in a skipif, so that collecting the tests does not
    # start a Zeus monitor.
    if not _zeus_works():
        pytest.skip("needs Zeus and a counter it can read")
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


def test_totals_match_snapshot_and_change_nothing() -> None:
    """Totals read the training sums so far, keep the last call open, and
    leave inference counting as it was."""
    meter = ResourceMeter()
    with meter.measure("learn"):
        meter.add_flops(100)
    with meter.measure("predict", n_samples=2):
        meter.add_flops(8)
    assert meter.totals()["train_flops"] == {"value": 100.0, "status": "estimated"}
    # The predict call is still the last one, so FLOPs declared now are its.
    meter.add_flops(2)
    with meter.measure("learn"):
        time.sleep(0.01)
    meter.add_flops(20)
    totals = meter.totals()
    assert totals == meter.totals()
    record = meter.snapshot()
    assert totals["train_flops"] == record["train_flops"]
    assert totals["train_seconds"] == record["train_seconds"]
    assert totals["train_seconds"]["value"] >= 0.01
    assert record["inference_flops"] == {"value": 5.0, "status": "estimated"}


def test_totals_with_no_calls() -> None:
    """With no calls, training totals are zero and measured."""
    assert ResourceMeter().totals() == {
        "train_flops": {"value": 0.0, "status": "measured"},
        "train_seconds": {"value": 0.0, "status": "measured"},
    }


def test_totals_leave_a_training_call_open_for_later_flops() -> None:
    """FLOPs declared after totals still reach the last training call, and
    totals keep updates and perceive time for the snapshot."""
    meter = ResourceMeter()
    with meter.measure("perceive"):
        time.sleep(0.005)
        meter.add_flops(0, status="measured")
    with meter.measure("learn"):
        meter.add_updates(3)
    # The learn call has declared no FLOPs yet, so the sum is absent.
    assert meter.totals()["train_flops"]["status"] == "absent"
    meter.add_flops(20)
    after = meter.totals()
    assert after["train_flops"]["value"] == 20.0
    record = meter.snapshot()
    assert record["train_flops"] == after["train_flops"]
    assert record["train_seconds"] == after["train_seconds"]
    assert record["train_seconds"]["value"] >= 0.005
    assert record["updates"] == {"value": 3, "status": "measured"}

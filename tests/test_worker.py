"""A baseline runs in its own environment, through a worker over a pipe."""

from __future__ import annotations

import io
import os
import pickle
import shutil
import signal
import subprocess
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from prolearn_worker import read_message, serve, write_message

from prolearn import benchmarks
from prolearn.benchmarks import WorkerClassifier, WorkerError
from prolearn.datasets import make_periodic
from prolearn.model_selection import evaluate_over_time
from prolearn.resources import ResourceMeter
from prolearn.weights import UniformWeights


def _not_fitted() -> type[Exception]:
    """sklearn's NotFittedError, imported only by the tests that raise it."""
    from sklearn.exceptions import NotFittedError

    return NotFittedError


TESTS = Path(__file__).parent

pytestmark = pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")


class MajorityWorker(WorkerClassifier):
    """The test worker in ``tests/worker/``, which predicts the label counts."""

    worker_name = "worker"

    def __init__(
        self,
        smoothing: float = 1.0,
        noise: bool = False,
        fail_on: str | None = None,
        exit_on: str | None = None,
        sleep: float = 0.0,
        *,
        benchmarks_dir: str | Path | None = TESTS,
        timeout: float | None = None,
        log_file: str | Path | None = None,
    ) -> None:
        self.smoothing = smoothing
        self.noise = noise
        self.fail_on = fail_on
        self.exit_on = exit_on
        self.sleep = sleep
        super().__init__(
            benchmarks_dir=benchmarks_dir, timeout=timeout, log_file=log_file
        )


def data(labels: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-column inputs, the labels, and steps from 1."""
    y = np.asarray(labels)
    X = np.arange(2 * y.size, dtype=np.float64).reshape(-1, 2)
    return X, y, np.arange(1, y.size + 1)


def pid(model: WorkerClassifier) -> int:
    """The worker's process id."""
    worker = model._process
    assert worker is not None
    return worker.pid


@pytest.fixture
def model() -> Any:
    """A test worker, closed after the test."""
    with MajorityWorker() as estimator:
        yield estimator


# The protocol


arrays = st.dictionaries(
    st.text(st.characters(categories=["L"]), min_size=1, max_size=5),
    hnp.arrays(
        st.sampled_from([np.float64, np.int64, np.bool_, np.dtype("<U3")]),
        hnp.array_shapes(min_dims=0, max_dims=3, min_side=0, max_side=4),
    ),
    max_size=4,
)


@settings(max_examples=50, deadline=None)
@given(arrays=arrays)
def test_each_side_reads_the_others_messages(arrays: dict[str, np.ndarray]) -> None:
    """The parent's and the worker's copies of the format agree, both ways."""
    stream = io.BytesIO()
    benchmarks._write_message(stream, "fit", arrays)
    stream.seek(0)
    header, read = read_message(stream)
    assert header["call"] == "fit"
    assert list(read) == list(arrays)
    for name, array in arrays.items():
        np.testing.assert_array_equal(read[name], array)
        assert read[name].dtype == array.dtype

    stream = io.BytesIO()
    write_message(stream, "ok", arrays, flops=3.0)
    stream.seek(0)
    header, read = benchmarks._read_message(stream)
    assert header == {
        "call": "ok",
        "flops": 3.0,
        "arrays": {name: header["arrays"][name] for name in arrays},
    }
    for name, array in arrays.items():
        np.testing.assert_array_equal(read[name], array)


def test_serve_answers_with_an_error_and_keeps_serving() -> None:
    """The worker's loop replies to an error with peak memory, then goes on."""

    class Failing:
        def predict(self, X: Any, t: Any) -> Any:
            raise ValueError("no")

        def predict_proba(self, X: Any, t: Any) -> Any:
            return np.ones((len(X), 1))

    inbox = io.BytesIO()
    for call in ("predict", "predict_proba", "nonsense", "close"):
        write_message(inbox, call, {"X": np.zeros((2, 1)), "t": np.ones(2)})
    inbox.seek(0)
    outbox = io.BytesIO()
    serve(Failing(), inbox, outbox)
    outbox.seek(0)
    error, _ = read_message(outbox)
    assert error["call"] == "error"
    assert error["type"] == "ValueError"
    assert error["peak_rss_bytes"] > 0
    ok, arrays = read_message(outbox)
    assert ok["call"] == "ok"
    np.testing.assert_array_equal(arrays["proba"], np.ones((2, 1)))
    unknown, _ = read_message(outbox)
    assert "unknown call" in unknown["message"]
    closed, _ = read_message(outbox)
    assert closed["call"] == "ok"


def test_message_is_one_json_line_with_byte_lengths() -> None:
    """The line names the call and each array's bytes, then the .npy bytes."""
    X = np.zeros((2, 3))
    encoded = benchmarks._encode_message("predict", {"X": X})
    line, rest = encoded.split(b"\n", 1)
    assert line == b'{"call": "predict", "arrays": {"X": %d}}' % len(rest)
    assert rest.startswith(b"\x93NUMPY")


def test_object_arrays_are_refused() -> None:
    """Nothing is pickled: an object array cannot be sent."""
    with pytest.raises(ValueError, match="allow_pickle"):
        benchmarks._encode_message("fit", {"y": np.array([object()])})


def test_a_message_cut_short_ends_the_stream() -> None:
    """A stream that ends inside a message raises EOFError."""
    encoded = benchmarks._encode_message("fit", {"X": np.zeros(4)})
    with pytest.raises(EOFError):
        benchmarks._read_message(io.BytesIO(encoded[:-1]))
    with pytest.raises(EOFError):
        benchmarks._read_message(io.BytesIO(b""))


# Each call


@pytest.mark.slow
def test_fit_predict_and_predict_proba(model: MajorityWorker) -> None:
    """Each call reaches the worker, and its reply comes back."""
    X, y, t = data([0, 1, 1])
    assert model.fit(X, y, t=t, classes=[0, 1, 2]) is model
    np.testing.assert_array_equal(model.classes_, [0, 1, 2])
    assert model.n_features_in_ == 2
    np.testing.assert_allclose(model.predict_proba(X, t=t), [[2 / 6, 3 / 6, 1 / 6]] * 3)
    np.testing.assert_array_equal(model.predict(X, t=t), [1, 1, 1])


def test_fit_starts_from_scratch_in_the_same_worker(model: MajorityWorker) -> None:
    """A second fit forgets the first, and keeps the process."""
    X, y, t = data([0, 0, 0])
    model.fit(X, y, t=t, classes=[0, 1])
    first = pid(model)
    model.fit(X[:1], np.array([1]), t=t[:1], classes=[0, 1])
    assert pid(model) == first
    np.testing.assert_allclose(model.predict_proba(X[:1], t=t[:1]), [[1 / 3, 2 / 3]])


def test_partial_fit_continues(model: MajorityWorker) -> None:
    """Each partial_fit adds to what the worker has learned."""
    X, y, t = data([1, 1, 0])
    with pytest.raises(ValueError, match="classes must be given"):
        model.partial_fit(X, y, t=t)
    model.partial_fit(X[:0], y[:0], t=t[:0], classes=[0, 1])
    model.partial_fit(X[:2], y[:2], t=t[:2])
    model.partial_fit(X[2:], y[2:], t=t[2:], classes=[1, 0])
    np.testing.assert_allclose(model.predict_proba(X[:1], t=t[:1]), [[2 / 5, 3 / 5]])
    assert model.n_updates_ == 3
    with pytest.raises(ValueError, match="classes must equal"):
        model.partial_fit(X, y, t=t, classes=[0, 1, 2])


def test_inputs_are_checked_before_sending(model: MajorityWorker) -> None:
    """Bad shapes and labels raise here, and the worker is untouched."""
    X, y, t = data([0, 1])
    with pytest.raises(_not_fitted()):
        model.predict(X, t=t)
    with pytest.raises(ValueError, match="outside classes"):
        model.fit(X, y, t=t, classes=[0])
    model.fit(X, y, t=t)
    with pytest.raises(ValueError, match="outside classes"):
        model.fit(X, y, t=t, classes=[5])
    np.testing.assert_array_equal(model.classes_, [0, 1])
    with pytest.raises(ValueError, match="2 columns"):
        model.predict(np.zeros((1, 3)), t=[1])
    with pytest.raises(ValueError, match="one step per row"):
        model.predict(X, t=[1])
    with pytest.raises(ValueError, match="one label per row"):
        model.partial_fit(X, y[:1], t=t)
    with pytest.raises(ValueError, match="two-dimensional"):
        model.predict(np.zeros(2), t=t)
    assert model.predict(X, t=t).shape == (2,)


def test_replies_carry_the_meters_counts(model: MajorityWorker) -> None:
    """FLOPs are estimated, and peak memory, state size and updates arrive."""
    X, y, t = data([0, 1, 1])
    model.fit(X, y, t=t)
    assert model.flops_ == X.size
    assert model.flops_status_ == "estimated"
    assert model.n_updates_ == 3
    assert model.n_iter_ == 1
    assert model.state_bytes_ == 2 * 8 + 2 * 8
    assert (model.parameters_, model.model_bytes_) == (2, 2 * 8)
    assert model.worker_peak_memory_bytes_ is not None
    assert model.worker_peak_memory_bytes_ > 1_000_000


@pytest.mark.slow
def test_noise_on_standard_output_does_not_break_the_protocol() -> None:
    """A library that prints in the worker cannot corrupt a reply."""
    X, y, t = data([0, 1, 1])
    with MajorityWorker(noise=True) as model:
        model.fit(X, y, t=t)
        np.testing.assert_array_equal(model.predict(X, t=t), [1, 1, 1])


@pytest.mark.slow
def test_standard_error_goes_to_the_log_file(tmp_path: Path) -> None:
    """The worker's standard error is appended to the log file."""
    log = tmp_path / "run.log"
    log.write_text("before\n")
    X, y, t = data([0, 1])
    with MajorityWorker(log_file=log, noise=True) as model:
        model.fit(X, y, t=t)
    text = log.read_text()
    assert text.startswith("before\n")
    assert "fit on pid" in text
    assert "noise from fit" in text


# Errors


def test_an_error_in_the_worker_is_raised_here(tmp_path: Path) -> None:
    """The worker's exception comes back, and the worker keeps its model."""
    X, y, t = data([0, 1, 1])
    with MajorityWorker(fail_on="predict_proba") as model:
        model.fit(X, y, t=t)
        first = pid(model)
        with pytest.raises(
            WorkerError, match="raised ValueError in predict_proba"
        ) as info:
            model.predict_proba(X, t=t)
        assert info.value.worker_type == "ValueError"
        assert model.worker_peak_memory_bytes_ is not None
        assert info.value.worker_traceback is not None
        assert "failed in predict_proba on purpose" in info.value.worker_traceback
        assert info.value.returncode is None
        assert pid(model) == first
        np.testing.assert_array_equal(model.predict(X, t=t), [1, 1, 1])


@pytest.mark.slow
def test_a_worker_that_exits_leaves_the_estimator_unfitted() -> None:
    """A dead worker raises with its exit code, and fit starts a new one."""
    X, y, t = data([0, 1, 1])
    with MajorityWorker(exit_on="predict") as model:
        model.fit(X, y, t=t)
        first = pid(model)
        with pytest.raises(WorkerError, match="exit code 3") as info:
            model.predict(X, t=t)
        assert info.value.returncode == 3
        assert model._process is None
        assert not hasattr(model, "classes_")
        with pytest.raises(_not_fitted()):
            model.predict_proba(X, t=t)
        model.fit(X, y, t=t)
        assert pid(model) != first
        assert model.predict_proba(X, t=t).shape == (3, 2)


@pytest.mark.slow
def test_a_call_past_its_timeout_kills_the_worker() -> None:
    """On timeout, the worker is killed and the estimator is unfitted."""
    X, y, t = data([0, 1])
    with MajorityWorker(sleep=0.3, timeout=60.0) as model:
        model.fit(X, y, t=t)
        model.set_params(timeout=0.1)
        worker = model._process
        assert worker is not None
        with pytest.raises(WorkerError, match=r"more than 0\.1 s on predict"):
            model.predict(X, t=t)
        assert worker.poll() is not None
        assert model._process is None
        assert not hasattr(model, "classes_")


def test_missing_worker_or_uv_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker that cannot start says why."""
    X, y, t = data([0, 1])
    with pytest.raises(FileNotFoundError, match="no worker script"):
        MajorityWorker(benchmarks_dir=tmp_path).fit(X, y, t=t)
    with pytest.raises(TypeError, match="must set worker_name"):
        WorkerClassifier(benchmarks_dir=TESTS).fit(X, y, t=t)
    monkeypatch.setattr(benchmarks, "_checkout_benchmarks", lambda: None)
    with pytest.raises(ValueError, match="set benchmarks_dir"):
        MajorityWorker(benchmarks_dir=None).fit(X, y, t=t)

    def no_uv(_name: str) -> None:
        return None

    monkeypatch.setattr(shutil, "which", no_uv)
    with pytest.raises(FileNotFoundError, match="needs uv"):
        MajorityWorker().fit(X, y, t=t)


def test_the_checkouts_benchmarks_folder_is_the_default() -> None:
    """From a checkout, benchmarks_dir defaults to its benchmarks/ folder."""
    folder = benchmarks._checkout_benchmarks()
    if folder is None:
        pytest.skip("the package is not imported from a checkout")
    assert folder == TESTS.parent / "benchmarks"
    assert (folder / "worker" / "pyproject.toml").is_file()


# Parameters and closing


@pytest.mark.slow
def test_set_params_restarts_the_worker_at_the_next_fit(model: MajorityWorker) -> None:
    """The worker's hyperparameters are fixed at start."""
    X, y, t = data([0, 1, 1])
    model.fit(X, y, t=t)
    first = pid(model)
    assert model.get_params()["smoothing"] == 1.0
    model.set_params(smoothing=0.0)
    assert pid(model) == first
    model.fit(X, y, t=t)
    assert pid(model) != first
    np.testing.assert_allclose(model.predict_proba(X[:1], t=t[:1]), [[1 / 3, 2 / 3]])
    second = pid(model)
    model.set_params(log_file=os.devnull)
    model.fit(X, y, t=t)
    assert pid(model) != second
    with pytest.raises(ValueError, match="invalid parameter"):
        model.set_params(width=3)
    assert repr(model).startswith("MajorityWorker(benchmarks_dir=")


def test_close_ends_the_worker_and_unfits() -> None:
    """Close waits for the worker's exit, and closing twice does nothing."""
    X, y, t = data([0, 1])
    model = MajorityWorker()
    model.close()
    model.fit(X, y, t=t)
    worker = model._process
    assert worker is not None
    model.close()
    assert worker.returncode == 0
    assert model._process is None
    with pytest.raises(_not_fitted()):
        model.predict(X, t=t)
    model.close()


@pytest.mark.slow
def test_a_with_block_and_garbage_collection_close_the_worker() -> None:
    """The worker ends with the block, or when the estimator is collected."""
    X, y, t = data([0, 1])
    with MajorityWorker() as model:
        model.fit(X, y, t=t)
        worker = model._process
        assert worker is not None
    assert worker.returncode == 0
    model = MajorityWorker().fit(X, y, t=t)
    worker = model._process
    assert worker is not None
    del model
    assert worker.wait(timeout=10) == 0


def test_a_live_worker_cannot_be_pickled(model: MajorityWorker) -> None:
    """Pickling a live worker raises. An estimator without one pickles."""
    copy = pickle.loads(pickle.dumps(model))
    assert copy.get_params() == model.get_params()
    X, y, t = data([0, 1])
    model.fit(X, y, t=t)
    with pytest.raises(TypeError, match="live worker cannot be pickled"):
        pickle.dumps(model)
    model.close()
    pickle.dumps(model)


@pytest.mark.slow
def test_a_worker_killed_from_outside_is_lost() -> None:
    """A worker killed by a signal raises WorkerError, unfits, and closes."""
    X, y, t = data([0, 1])
    model = MajorityWorker().fit(X, y, t=t)
    worker = model._process
    assert worker is not None
    os.killpg(worker.pid, signal.SIGKILL)
    worker.wait()
    with pytest.raises(WorkerError, match="lost during predict"):
        model.predict(X, t=t)
    assert model._process is None
    assert worker.stdout is not None
    assert worker.stdout.closed
    with pytest.raises(WorkerError, match="not running"):
        model._call("predict", {})
    model.fit(X, y, t=t)
    dead = model._process
    assert dead is not None
    os.killpg(dead.pid, signal.SIGKILL)
    dead.wait()
    model.close()
    assert model._process is None
    assert not hasattr(model, "classes_")


def test_a_worker_that_fails_to_start_is_lost(tmp_path: Path) -> None:
    """A worker script that exits at once raises WorkerError with its code."""
    project = tmp_path / "broken"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "broken"\nversion = "0"\nrequires-python = ">=3.11"\n'
        "dependencies = []\n\n[tool.uv]\npackage = false\n"
    )
    (project / "worker.py").write_text("raise SystemExit(5)\n")
    subprocess.run(["uv", "lock", "-q"], cwd=project, check=True)

    class Broken(WorkerClassifier):
        worker_name = "broken"

    X, y, t = data([0, 1])
    with pytest.raises(WorkerError, match="exit code 5") as info:
        Broken(benchmarks_dir=tmp_path).fit(X, y, t=t)
    assert info.value.returncode == 5


def test_a_relative_benchmarks_dir_works(monkeypatch: pytest.MonkeyPatch) -> None:
    """A relative folder is read from the caller's working directory."""
    monkeypatch.chdir(TESTS.parent)
    X, y, t = data([0, 1, 1])
    with MajorityWorker(benchmarks_dir="tests") as model:
        np.testing.assert_array_equal(model.fit(X, y, t=t).predict(X, t=t), [1] * 3)


def test_a_reply_that_cannot_be_sent_is_an_error(model: MajorityWorker) -> None:
    """An object array from the model comes back as an error, not a crash."""
    X, y, t = data([0, 1])
    model.set_params(fail_on="reply")
    model.fit(X, y, t=t)
    first = pid(model)
    with pytest.raises(WorkerError, match="raised ValueError in predict"):
        model.predict(X, t=t)
    assert pid(model) == first
    assert model.predict_proba(X, t=t).shape == (2, 2)


@pytest.mark.parametrize("timeout", [None, 30.0])
def test_an_interrupt_ends_the_worker(
    timeout: float | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interrupt mid-call leaves a reply half read, so the worker goes."""
    X, y, t = data([0, 1])
    with MajorityWorker(timeout=timeout) as model:
        model.fit(X, y, t=t)
        worker = model._process
        assert worker is not None

        def interrupted(_stream: Any) -> Any:
            raise KeyboardInterrupt

        monkeypatch.setattr(benchmarks, "_read_message", interrupted)
        with pytest.raises(KeyboardInterrupt):
            model.predict(X, t=t)
        assert worker.poll() is not None
        assert model._process is None
        assert not hasattr(model, "classes_")


@pytest.mark.parametrize(
    "line",
    [b"0\n", b"[1]\n", b'{"arrays": null}\n', b'{"arrays": {"X": -1}}\n'],
)
def test_malformed_lines_are_refused(line: bytes) -> None:
    """A line that is not a message raises ValueError on both sides."""
    with pytest.raises(ValueError, match=r"arrays|negative"):
        benchmarks._read_message(io.BytesIO(line))
    with pytest.raises(ValueError, match=r"arrays|negative"):
        read_message(io.BytesIO(line))


@pytest.mark.slow
def test_a_malformed_reply_loses_the_worker(
    model: MajorityWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reply that is not a message, or not ok or error, ends the worker."""
    X, y, t = data([0, 1])
    model.fit(X, y, t=t)
    # The worker is not exiting, so the grace before the kill is only waited.
    monkeypatch.setattr(benchmarks, "_EXIT_GRACE", 0.05)

    def odd(_stream: Any) -> Any:
        arrays: dict[str, int] = {}
        return {"call": "maybe", "arrays": arrays}, dict(arrays)

    monkeypatch.setattr(benchmarks, "_read_message", odd)
    with pytest.raises(WorkerError, match="sent 'maybe'"):
        model.predict(X, t=t)
    assert model._process is None


# The meter


@pytest.mark.parametrize("mode", ["online", "batch"])
def test_evaluate_over_time_meters_the_worker(mode: Literal["online", "batch"]) -> None:
    """The one loop runs a worker, and its records carry the worker's counts."""
    X, y, t, futures = make_periodic(
        n_steps=20,
        period=4,
        horizon=4,
        checkpoints=[0, 10, 20],
        n_futures=3,
        random_state=0,
    )
    with MajorityWorker() as model:
        series = evaluate_over_time(
            model,
            X,
            y,
            t,
            futures,
            UniformWeights(4),
            mode=mode,
            classes=[0, 1],
            meter=ResourceMeter(),
        )
    assert [record["t"] for record in series] == [0, 10, 20]
    last = series[-1]
    assert last["train_flops"]["status"] == "estimated"
    assert last["train_flops"]["value"] > 0
    assert last["inference_flops"]["status"] == "estimated"
    assert last["worker_peak_memory_bytes"]["status"] == "measured"
    assert last["state_bytes"] == {"value": 32, "status": "measured"}
    assert last["parameters"] == {"value": 2, "status": "measured"}
    assert last["model_bytes"] == {"value": 16, "status": "measured"}
    assert last["updates"]["status"] == "measured"
    assert last["peak_memory_bytes"]["status"] == "measured"


def test_snapshot_reads_a_learners_own_size() -> None:
    """A learner with ``state_bytes_`` is not pickled, and None is absent."""

    class Reported:
        state_bytes_: int | None = None
        worker_peak_memory_bytes_ = 7

        def __reduce__(self) -> Any:
            raise AssertionError("pickled")

    learner = Reported()
    record = ResourceMeter().snapshot(learner)
    assert record["state_bytes"] == {"value": None, "status": "absent"}
    assert record["worker_peak_memory_bytes"] == {"value": 7, "status": "measured"}
    learner.state_bytes_ = 5
    assert ResourceMeter().snapshot(learner)["state_bytes"]["value"] == 5

    class Wrapper:
        def __init__(self) -> None:
            self.estimator_ = learner

    record = ResourceMeter().snapshot(Wrapper())
    assert record["state_bytes"]["value"] == 5
    assert record["worker_peak_memory_bytes"]["value"] == 7

    class SizedWrapper(Wrapper):
        state_bytes_ = 9

    record = ResourceMeter().snapshot(SizedWrapper())
    assert record["state_bytes"]["value"] == 9
    assert record["worker_peak_memory_bytes"]["value"] == 7
    assert ResourceMeter().snapshot([1])["worker_peak_memory_bytes"]["status"] == (
        "absent"
    )


def test_the_worker_starts_with_locked_uv(monkeypatch: pytest.MonkeyPatch) -> None:
    """The command runs the worker's script with uv's --locked."""
    seen: list[list[str]] = []
    real = subprocess.Popen

    def spy(command: list[str], **kwargs: Any) -> Any:
        seen.append(command)
        assert "VIRTUAL_ENV" not in kwargs["env"]
        assert kwargs["start_new_session"]
        return real(command, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spy)
    X, y, t = data([0, 1])
    with MajorityWorker(smoothing=2.0) as model:
        model.fit(X, y, t=t)
    (command,) = seen
    assert command[1:5] == ["run", "--project", str(TESTS / "worker"), "--locked"]
    assert command[5:7] == ["python", "worker.py"]
    assert command[7] == (
        '{"exit_on": null, "fail_on": null, "noise": false, "sleep": 0.0, '
        '"smoothing": 2.0}'
    )

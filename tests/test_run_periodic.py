"""Tests for the progress writers that the experiment scripts load."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script() -> ModuleType:
    """The run script, imported from its file."""
    spec = importlib.util.spec_from_file_location(
        "run_periodic", ROOT / "experiments" / "run_periodic.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Writer:
    """Records what happens to it, as a progress writer."""

    def __init__(self, log: list[tuple[str, str]], name: str, **meta: Any) -> None:
        self.log, self.name, self.meta = log, name, meta
        log.append(("made", name))

    def __enter__(self) -> Any:
        """Start the run, and return its callback."""
        self.log.append(("entered", self.name))

        def callback(update: dict[str, Any]) -> None:
            self.log.append(("update", self.name))

        return callback

    def __exit__(self, kind: Any, error: Any, trace: Any) -> None:
        """End the run, noting how."""
        ended = "ok" if kind is None else kind.__name__
        self.log.append((ended, self.name))


def run_main(
    script: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fail_at: int | None = None,
    flag: bool = True,
) -> list[tuple[str, str]]:
    """Run main with every arm faked, and return the writers' events.

    With ``flag``, the writer is named by ``--progress``. Without, it comes
    from the environment, which the caller sets.
    """
    log: list[tuple[str, str]] = []
    calls = {"n": 0}

    def fake_run(
        setting: Any, slug: str, seed: int, git: Any, callback: Any, **kwargs: Any
    ) -> Any:
        calls["n"] += 1
        if calls["n"] == fail_at:
            raise RuntimeError("diverged")
        callback({"step": 0})
        return {"algorithm": slug, "seed": seed}

    monkeypatch.setattr(script, "run", fake_run)

    def write_result(path: Path, result: Any) -> str:
        return str(path)

    def load_writer(spec: str) -> Any:
        def make(name: str, **meta: Any) -> Writer:
            return Writer(log, name, **meta)

        return make

    monkeypatch.setattr(script, "write_result", write_result)
    monkeypatch.setattr(script, "load_writer", load_writer)
    monkeypatch.setattr(script, "SEEDS", range(2))
    argv = ["run_periodic.py", "periodic-poisson", str(tmp_path)]
    if flag:
        argv += ["--progress", "any:writer"]
    monkeypatch.setattr(sys, "argv", argv)
    if fail_at is None:
        script.main()
    else:
        with pytest.raises(RuntimeError, match="diverged"):
            script.main()
    return log


def test_load_writer(script: ModuleType) -> None:
    """MODULE:FUNCTION imports the function, and other forms are refused."""
    assert script.load_writer("json:dumps") is __import__("json").dumps
    for bad in ("json", ":dumps", "json:"):
        with pytest.raises(ValueError, match="MODULE:FUNCTION"):
            script.load_writer(bad)
    with pytest.raises(AttributeError):
        script.load_writer("json:nothing_here")


def test_writers_are_made_first_and_each_wraps_its_run(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every writer is made before any run, and each run enters its own."""
    log = run_main(script, monkeypatch, tmp_path)
    n_runs = len(script.SETTINGS["periodic-poisson"]["arms"]) * 2
    made = [name for event, name in log[:n_runs] if event == "made"]
    assert len(made) == n_runs
    assert made[0] == "periodic-poisson-batch-mlp-harmonic-seed0"
    for name in made:
        assert [e for e, n in log[n_runs:] if n == name] == ["entered", "update", "ok"]


def test_a_failed_run_leaves_later_runs_interrupted(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The failing run's writer sees the error, and the unstarted runs are
    left as interrupted, so none stays waiting."""
    log = run_main(script, monkeypatch, tmp_path, fail_at=2)
    ends = {
        name: event for event, name in log if event not in ("made", "entered", "update")
    }
    names = [name for event, name in log if event == "made"]
    assert ends[names[0]] == "ok"
    assert ends[names[1]] == "RuntimeError"
    assert all(ends[name] == "KeyboardInterrupt" for name in names[2:])


def test_arms_start_a_file_when_there_is_none(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With --arms and no file yet, the runs start a new file for the setting,
    which records one sample per step for periodic-single."""
    written: dict[str, Any] = {}

    def fake_run(
        setting: Any, slug: str, seed: int, git: Any, callback: Any, **kwargs: Any
    ) -> Any:
        return {"algorithm": script.ARMS[slug][0], "seed": seed}

    def write_result(path: Path, result: Any) -> str:
        written.update(path=path, result=result)
        return str(path)

    monkeypatch.delenv("PROLEARN_PROGRESS", raising=False)
    monkeypatch.setattr(script, "run", fake_run)
    monkeypatch.setattr(script, "write_result", write_result)
    monkeypatch.setattr(script, "SEEDS", range(2))
    argv = ["run_periodic.py", "periodic-single", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*argv, "--arms", "batch-mlp,online-mlp"])
    script.main()
    result = written["result"]
    assert written["path"] == tmp_path / "periodic-single.json"
    assert result["setting"]["name"] == "periodic-single"
    assert result["setting"]["params"] == {
        "n_steps": 500,
        "period": 10,
        "samples_per_step": 1,
    }
    algorithms = [(run["algorithm"], run["seed"]) for run in result["runs"]]
    assert algorithms == [("MLP", 0), ("MLP", 1), ("OMLP", 0), ("OMLP", 1)]
    environment = result["resources"]["environment"]
    assert all(run["environment"] == environment for run in result["runs"])


def test_seeds_runs_only_the_named_seeds(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--seeds runs only those seeds, and refuses one outside the three."""
    written: dict[str, Any] = {}

    def fake_run(
        setting: Any, slug: str, seed: int, git: Any, callback: Any, **kwargs: Any
    ) -> Any:
        return {"algorithm": script.ARMS[slug][0], "seed": seed}

    def write_result(path: Path, result: Any) -> str:
        written.update(result=result)
        return str(path)

    monkeypatch.delenv("PROLEARN_PROGRESS", raising=False)
    monkeypatch.setattr(script, "run", fake_run)
    monkeypatch.setattr(script, "write_result", write_result)
    argv = ["run_periodic.py", "periodic-single", str(tmp_path), "--arms", "batch-mlp"]
    monkeypatch.setattr(sys, "argv", [*argv, "--seeds", "2"])
    script.main()
    assert [run["seed"] for run in written["result"]["runs"]] == [2]
    monkeypatch.setattr(sys, "argv", [*argv, "--seeds", "3"])
    with pytest.raises(SystemExit):
        script.main()


def test_seeds_join_and_replace_by_arm_and_seed(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A seed joins a file holding the arm's other seeds, refuses one it
    holds, and --replace drops only the seeds it runs."""
    written: dict[str, Any] = {}

    def fake_run(
        setting: Any, slug: str, seed: int, git: Any, callback: Any, **kwargs: Any
    ) -> Any:
        return {"algorithm": script.ARMS[slug][0], "seed": seed, "new": True}

    def write_result(path: Path, result: Any) -> str:
        written.update(result=result)
        return str(path)

    def read_result(path: Path) -> Any:
        runs = [{"algorithm": "MLP", "seed": s, "new": False} for s in (0, 2)]
        git: dict[str, Any] = {}
        return {"resources": {"git": git}, "runs": runs}

    (tmp_path / "periodic-single.json").write_text("{}")
    monkeypatch.delenv("PROLEARN_PROGRESS", raising=False)
    monkeypatch.setattr(script, "run", fake_run)
    monkeypatch.setattr(script, "write_result", write_result)
    monkeypatch.setattr(script, "read_result", read_result)
    argv = ["run_periodic.py", "periodic-single", str(tmp_path), "--arms", "batch-mlp"]
    monkeypatch.setattr(sys, "argv", [*argv, "--seeds", "1"])
    script.main()
    runs = written["result"]["runs"]
    assert [(r["seed"], r["new"]) for r in runs] == [(0, False), (2, False), (1, True)]
    monkeypatch.setattr(sys, "argv", [*argv, "--seeds", "2"])
    with pytest.raises(SystemExit):
        script.main()
    monkeypatch.setattr(sys, "argv", [*argv, "--seeds", "2", "--replace"])
    script.main()
    runs = written["result"]["runs"]
    assert [(r["seed"], r["new"]) for r in runs] == [(0, False), (2, True)]


def test_periodic_single_has_one_sample_per_step(script: ModuleType) -> None:
    """Each of the T + H steps of a periodic-single stream holds one sample,
    and each continuation of H steps holds H."""
    setting = script.SETTINGS["periodic-single"]
    _, _, t, futures = script.split_stream(setting, seed=0)
    assert np.array_equal(t, np.arange(1, setting["n_steps"] + 1))
    grid = script.checkpoints(setting)
    horizon = setting["horizon"]
    assert len(futures["t"]) == len(grid) * script.N_FUTURES * horizon
    for c in grid:
        for k in (0, script.N_FUTURES - 1):
            mask = (futures["checkpoint"] == c) & (futures["future"] == k)
            assert np.array_equal(futures["t"][mask], np.arange(c + 1, c + horizon + 1))


def test_progress_defaults_to_the_environment(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With $PROLEARN_PROGRESS set, every run gets a writer, with no flag."""
    monkeypatch.setenv("PROLEARN_PROGRESS", "any:writer")
    log = run_main(script, monkeypatch, tmp_path, flag=False)
    n_arms = len(script.SETTINGS["periodic-poisson"]["arms"])
    assert sum(event == "made" for event, _ in log) == n_arms * 2


def test_an_empty_flag_turns_the_environment_off(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``--progress ''`` runs with no writer, whatever the environment says."""
    monkeypatch.setenv("PROLEARN_PROGRESS", "no_such_tracker:writer")

    def run(*args: Any, **kwargs: Any) -> Any:
        return {"algorithm": "x"}

    def write_result(path: Path, result: Any) -> str:
        return str(path)

    monkeypatch.setattr(script, "run", run)
    monkeypatch.setattr(script, "write_result", write_result)
    monkeypatch.setattr(script, "SEEDS", range(1))
    argv = ["run_periodic.py", "periodic-poisson", str(tmp_path), "--progress", ""]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()


@pytest.fixture(scope="module")
def sweep() -> ModuleType:
    """The optimizer sweep, imported from its file next to run_periodic.py."""
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        spec = importlib.util.spec_from_file_location(
            "run_optimizers", ROOT / "experiments" / "run_optimizers.py"
        )
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    return module


@pytest.mark.parametrize("name", ["script", "sweep"])
@pytest.mark.parametrize("from_env", [True, False])
def test_a_missing_writer_stops_before_any_run(
    name: str,
    from_env: bool,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A writer whose package is not installed stops the script before any
    run, and the message names the package and how to add it."""
    module = request.getfixturevalue(name)
    spec = "no_such_tracker.sub:writer"

    def run(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a run started")

    monkeypatch.setattr(module, "run", run)
    monkeypatch.setattr(module, "ResourceMeter", run)
    argv = [f"{name}.py", str(tmp_path / "out.json")]
    if name == "script":
        argv = ["run_periodic.py", "periodic-poisson", str(tmp_path)]
    if from_env:
        monkeypatch.setenv("PROLEARN_PROGRESS", spec)
    else:
        monkeypatch.delenv("PROLEARN_PROGRESS", raising=False)
        argv += ["--progress", spec]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as stop:
        module.main()
    assert stop.value.code == 2
    message = capsys.readouterr().err
    assert "'no_such_tracker'" in message
    assert "uv run --with" in message


def test_a_writer_that_is_not_there_stops_the_script(
    script: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A module that imports but lacks the function also stops the script."""
    monkeypatch.setenv("PROLEARN_PROGRESS", "json:nothing_here")
    monkeypatch.setattr(sys, "argv", ["run_periodic.py", "periodic-poisson"])
    with pytest.raises(SystemExit):
        script.main()
    assert "nothing_here" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("flag", "expected"), [([], "any:writer"), (["--progress", ""], "")]
)
def test_the_sweep_takes_progress_from_the_environment(
    sweep: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    flag: list[str],
    expected: str,
) -> None:
    """The sweep's --progress defaults to $PROLEARN_PROGRESS, and '' overrides
    it."""
    seen: list[str | None] = []

    def check_progress(parser: Any, spec: str | None) -> None:
        seen.append(spec)
        raise SystemExit(0)

    monkeypatch.setenv("PROLEARN_PROGRESS", "any:writer")
    monkeypatch.setattr(sweep, "check_progress", check_progress)
    argv = ["run_optimizers.py", str(tmp_path / "out.json"), *flag]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        sweep.main()
    assert seen == [expected]


def test_a_forecaster_needs_one_sample_per_step(script: ModuleType) -> None:
    """The forecaster arm refuses the Poisson setting before any worker starts."""
    with pytest.raises(ValueError, match="one sample per step"):
        script.run(script.SETTINGS["periodic-poisson"], "batch-chronos2", 0, {})


def test_a_forecaster_records_its_weights_and_point_forecast(
    script: ModuleType,
) -> None:
    """Its run records the worker, the median and the weights' license."""
    params = script.forecaster_params(script.Chronos2Classifier(), "Chronos-2")
    assert params["worker"] == "chronos2"
    assert params["point_forecast"] == "median"
    assert params["weights_license"] == "Apache-2.0"
    assert params["revision"] == script.Chronos2Classifier().revision
    assert "timeout" not in params


def test_linear_drift_stream(script: ModuleType) -> None:
    """A linear-drift stream holds 20 samples per step, and its futures run H
    steps from every checkpoint, the stream's own first."""
    setting = script.SETTINGS["linear-drift"]
    _, _, t, futures = script.split_stream(setting, seed=0)
    assert np.array_equal(t, np.repeat(np.arange(1, setting["n_steps"] + 1), 20))
    grid = script.checkpoints(setting)
    assert grid == list(range(0, 501, 25))
    horizon = setting["horizon"]
    assert len(futures["t"]) == len(grid) * script.N_FUTURES * horizon * 20


def test_fitted_window_arm_skips_checkpoint_zero(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fitted-window arm is scored from its first checkpoint after 0, on
    the same futures as every other arm there."""
    seen: dict[str, Any] = {}

    def evaluate(
        learner: Any, X: Any, y: Any, t: Any, futures: Any, *a: Any, **k: Any
    ) -> Any:
        seen[type(getattr(learner, "time_features", None)).__name__] = futures
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    setting = script.SETTINGS["linear-drift"]
    git: dict[str, Any] = {"sha": None, "dirty": None}
    fitted = script.run(setting, "batch-mlp-monomial-fit", 0, git)
    fixed = script.run(setting, "batch-mlp", 0, git)
    assert fitted["checkpoints"] == list(range(25, 501, 25))
    assert fixed["checkpoints"] == list(range(0, 501, 25))
    assert fitted["time_feature_params"]["window"] is None
    ours, theirs = seen["PolynomialTimeFeatures"], seen["NoneType"]
    keep = theirs["checkpoint"] != 0
    for key in ours:
        assert np.array_equal(ours[key], theirs[key][keep])


def test_transformer_runs_record_their_device(script: ModuleType) -> None:
    """A Transformer run records the device it ran on."""
    model = script.TorchTransformerClassifier(device="cpu")
    assert script.transformer_params(model, "online", 200)["device"] == "cpu"
    assert script.transformer_device() in ("cpu", "cuda", "mps")
    assert script.transformer_device("cpu") == "cpu"


def test_the_sweep_records_its_workers_thread_count(
    sweep: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The sweep's resources are read on one thread, as each worker runs."""
    torch = pytest.importorskip("torch")
    seen: list[int] = []

    class Meter:
        def __enter__(self) -> Meter:
            return self

        def __exit__(self, *exc: object) -> None:
            pass

        def resources(self) -> Any:
            seen.append(torch.get_num_threads())
            raise SystemExit(0)

    before = torch.get_num_threads()
    monkeypatch.delenv("PROLEARN_PROGRESS", raising=False)
    monkeypatch.setattr(sweep, "ResourceMeter", Meter)
    monkeypatch.setattr(sys, "argv", ["run_optimizers.py", str(tmp_path / "o.json")])
    try:
        with pytest.raises(SystemExit):
            sweep.main()
    finally:
        torch.set_num_threads(before)
    assert seen == [1]


def test_a_trained_forecaster_records_no_weights_license(
    script: ModuleType,
) -> None:
    """DeepAR has no weights before the stream, and records its settings."""
    model = script.DeepARClassifier(random_state=2)
    params = script.forecaster_params(model, "DeepAR")
    assert params["worker"] == "deepar"
    assert params["point_forecast"] == "median"
    assert "weights_license" not in params
    assert params["random_state"] == 2
    assert params["input_size"] == 100
    assert "batch-deepar" in script.SETTINGS["periodic-single"]["arms"]

"""Tests for the progress writers that the experiment scripts load."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def trimmed(result: dict[str, Any]) -> dict[str, Any]:
    """``result`` with the first two seeds of each arm and the first four
    checkpoints of each run, which is all most tests read, so that drawing
    and checking it stay fast."""
    runs = [
        {**run, "checkpoints": run["checkpoints"][:4], "series": run["series"][:4]}
        for run in result["runs"]
        if run["seed"] < 2
    ]
    return {**result, "runs": runs}


def committed(name: str, *, full: bool = False) -> dict[str, Any]:
    """Every committed run of a setting, as a result file holds them, in the
    order the figures draw them, :func:`trimmed` unless ``full``."""
    from draw_settings import in_order
    from result_folders import read_runs

    result = in_order(name, read_runs(ROOT, name))
    return result if full else trimmed(result)


@pytest.fixture(autouse=True)
def no_writers_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear the variables that turn on progress writers, live figures and
    run folders outside the repo.

    A machine that sets them for its real runs would otherwise hand them to
    the faked runs here. A test that needs one sets it itself.
    """
    monkeypatch.delenv("PROLEARN_PROGRESS", raising=False)
    monkeypatch.delenv("PROLEARN_RUNS", raising=False)


@pytest.fixture(autouse=True)
def few_futures(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Score two futures per checkpoint, not 100, in every test that runs
    the script. The tests check what a run records, not its risk."""
    if "script" in request.fixturenames:
        script = request.getfixturevalue("script")
        monkeypatch.setattr(script, "N_FUTURES", 2)


@pytest.fixture(scope="module")
def script() -> ModuleType:
    """The run script, imported from its file."""
    spec = importlib.util.spec_from_file_location(
        "run_settings", ROOT / "experiments" / "run_settings.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered as an import would be, so pickle finds the classes the
    # script defines, such as AheadTimeFeatures, as these objects.
    sys.modules["run_settings"] = module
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
    metas: dict[str, dict[str, Any]] | None = None,
    extra: list[str] | None = None,
) -> list[tuple[str, str]]:
    """Run main with every arm faked, and return the writers' events.

    With ``flag``, the writer is named by ``--progress``. Without, it comes
    from the environment, which the caller sets. ``metas``, if given, gets
    each writer's fields by run name.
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

    def add_runs(path: Path, runs: Any, new: Any, **kwargs: Any) -> str:
        return str(path)

    def load_writer(spec: str) -> Any:
        def make(name: str, **meta: Any) -> Writer:
            if metas is not None:
                metas[name] = meta
            return Writer(log, name, **meta)

        return make

    monkeypatch.setattr(script, "add_runs", add_runs)
    monkeypatch.setattr(script, "load_writer", load_writer)
    monkeypatch.setattr(script, "SEEDS", range(2))
    argv = ["run_settings.py", "periodic-poisson", str(tmp_path)]
    if flag:
        argv += ["--progress", "any:writer"]
    argv += extra or []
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
    n_runs = (
        len(set(script.SETTINGS["periodic-poisson"]["arms"]) - script.NAMED_ONLY) * 2
    )
    made = [name for event, name in log[:n_runs] if event == "made"]
    assert len(made) == n_runs
    assert made[0] == "periodic-poisson-batch-mlp-harmonic-seed0"
    for name in made:
        assert [e for e, n in log[n_runs:] if n == name] == ["entered", "update", "ok"]


def test_track_as_files_the_runs_under_another_setting(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--track-as names each writer's setting, and its run names follow with
    ``/`` as ``-``, so a scratch run never takes a real run's folder."""
    metas: dict[str, dict[str, Any]] = {}
    extra = ["--track-as", "scratch/lr/periodic-poisson"]
    run_main(script, monkeypatch, tmp_path, metas=metas, extra=extra)
    assert metas
    assert {meta["setting"] for meta in metas.values()} == {
        "scratch/lr/periodic-poisson"
    }
    assert all(name.startswith("scratch-lr-periodic-poisson-") for name in metas)


def test_each_writer_names_the_hardware_its_arm_runs_on(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A Transformer arm's writer names the device the script picks for it,
    and every other arm's names the CPU."""

    def transformer_device(choice: str) -> str:
        return "mps"

    def hardware(device: str) -> dict[str, str]:
        return {"device": device}

    monkeypatch.setattr(script, "transformer_device", transformer_device)
    monkeypatch.setattr(script, "hardware", hardware)
    metas: dict[str, dict[str, Any]] = {}
    run_main(script, monkeypatch, tmp_path, metas=metas)
    assert metas
    for meta in metas.values():
        kind = script.ARMS[meta["arm"]][1]
        expected = "mps" if kind == "Transformer" else "cpu"
        assert meta["hardware"] == {"device": expected}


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

    def add_runs(path: Path, runs: Any, new: Any, **kwargs: Any) -> str:
        written.update(path=path, result={**new, "runs": runs}, **kwargs)
        return str(path)

    monkeypatch.delenv("PROLEARN_PROGRESS", raising=False)
    monkeypatch.setattr(script, "run", fake_run)
    monkeypatch.setattr(script, "add_runs", add_runs)
    monkeypatch.setattr(script, "SEEDS", range(2))
    argv = ["run_settings.py", "periodic-single", str(tmp_path)]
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
    assert written["drop"] is None
    assert written["restart"] is False


def run_adding(
    script: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *flags: str,
) -> dict[str, Any]:
    """Run main on periodic-single with the given flags and every arm faked.

    Returns the arguments passed to ``add_runs``, and the planned runs as
    ``plan``.
    """
    written: dict[str, Any] = {"plan": []}

    def fake_run(
        setting: Any, slug: str, seed: int, git: Any, callback: Any, **kwargs: Any
    ) -> Any:
        written["plan"].append((slug, seed))
        return {"algorithm": script.ARMS[slug][0], "seed": seed}

    def add_runs(path: Path, runs: Any, new: Any, **kwargs: Any) -> str:
        written.update(path=path, runs=runs, new=new, **kwargs)
        return str(path)

    monkeypatch.delenv("PROLEARN_PROGRESS", raising=False)
    monkeypatch.setattr(script, "run", fake_run)
    monkeypatch.setattr(script, "add_runs", add_runs)
    monkeypatch.setattr(script, "SEEDS", range(3))
    argv = ["run_settings.py", "periodic-single", str(tmp_path), *flags]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()
    return written


def test_seeds_run_every_arm_on_the_named_seeds(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--seeds alone runs every arm but the hosted ones on those seeds."""
    written = run_adding(script, monkeypatch, tmp_path, "--seeds", "2,0")
    arms = [
        slug
        for slug in script.SETTINGS["periodic-single"]["arms"]
        if slug not in script.NAMED_ONLY
    ]
    assert "batch-astra" not in arms
    assert "batch-qwen" not in arms
    assert "batch-gemma" not in arms
    assert written["plan"] == [(slug, seed) for slug in arms for seed in (2, 0)]
    assert written["restart"] is False
    assert written["drop"] is None


def test_astra_runs_only_when_named(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Astra bills by the token, so --arms must name it."""
    written = run_adding(
        script, monkeypatch, tmp_path, "--arms", "batch-astra", "--seeds", "0"
    )
    assert written["plan"] == [("batch-astra", 0)]


def test_astra_arm_fields(script: ModuleType) -> None:
    """Astra is a batch language model that reads the raw steps."""
    fields = script.arm_fields("batch-astra")
    assert fields == {
        "algorithm": "Astra",
        "family": "batch LLM",
        "mode": "batch",
        "time_features": "steps",
    }


def test_qwen_arm_fields(script: ModuleType) -> None:
    """Qwen is a batch language model that reads the raw steps."""
    assert script.arm_fields("batch-qwen") == {
        "algorithm": "Qwen",
        "family": "batch LLM",
        "mode": "batch",
        "time_features": "steps",
    }
    assert "batch-qwen" in script.SETTINGS["periodic-single"]["arms"]
    assert "batch-qwen" in script.SETTINGS["periodic-poisson"]["arms"]


def test_qwen_answers_without_thinking(script: ModuleType) -> None:
    """The arm turns thinking off and records that in its settings."""
    model = script.QwenClassifier(seed=0, **script.QWEN_NO_THINKING)
    params = script.language_model_params(model)
    assert params["thinking_budget"] == 0
    assert (params["temperature"], params["top_p"]) == (0.7, 0.8)


def test_gemma_arm(script: ModuleType) -> None:
    """Gemma is a batch language model on both periodic settings, with
    thinking off, 20 rows per call and its license recorded."""
    assert script.arm_fields("batch-gemma") == {
        "algorithm": "Gemma",
        "family": "batch LLM",
        "mode": "batch",
        "time_features": "steps",
    }
    for name in ("periodic-single", "periodic-poisson"):
        assert "batch-gemma" in script.SETTINGS[name]["arms"]
    assert "batch-gemma" in script.NAMED_ONLY
    assert script.LANGUAGE_MODEL_LICENSES["Gemma"] == "Apache-2.0"
    model = script.GemmaClassifier(
        max_rows_per_call=script.QWEN_ROWS_PER_CALL, **script.GEMMA_NO_THINKING
    )
    params = script.language_model_params(model)
    assert (params["thinking_budget"], params["max_rows_per_call"]) == (0, 20)


def test_qwen_asks_for_20_rows_per_call(script: ModuleType) -> None:
    """The arm caps each call at QWEN_ROWS_PER_CALL query rows, and records it."""
    assert script.QWEN_ROWS_PER_CALL == 20
    model = script.QwenClassifier(max_rows_per_call=script.QWEN_ROWS_PER_CALL)
    assert script.language_model_params(model)["max_rows_per_call"] == 20


def test_nvidia_gpu_names_the_first_gpu(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The driver's first GPU names the run's GPU, and None without a driver."""

    def answer(*args: Any, **kwargs: Any) -> Any:
        return subprocess.CompletedProcess(args, 0, "NVIDIA L40S\nNVIDIA L40S\n", "")

    monkeypatch.setattr(script.subprocess, "run", answer)
    assert script.nvidia_gpu() == "NVIDIA L40S"

    def missing(*args: Any, **kwargs: Any) -> Any:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(script.subprocess, "run", missing)
    assert script.nvidia_gpu() is None


def test_the_job_names_the_gpu_its_arms_train_on(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Transformer on CUDA names the GPU torch reports, a Qwen arm the
    driver's GPU, and arms on the CPU none."""
    picked = "cuda"

    def transformer_device(choice: str) -> str:
        return picked

    def hardware(device: str) -> dict[str, str]:
        return {"gpu": f"GPU on {device}"}

    def nvidia_gpu() -> str:
        return "NVIDIA L40S"

    monkeypatch.setattr(script, "transformer_device", transformer_device)
    monkeypatch.setattr(script, "hardware", hardware)
    monkeypatch.setattr(script, "nvidia_gpu", nvidia_gpu)
    # Every arm, by what it runs: Qwen on the driver's GPU, a Transformer on
    # the device torch picks, and the rest on the CPU.
    for slug, (algorithm, kind, _, _) in script.ARMS.items():
        expected = (
            "NVIDIA L40S"
            if algorithm in ("Qwen", "Gemma")
            else "GPU on cuda"
            if kind == "Transformer"
            else None
        )
        assert script.job_gpu([slug], "auto") == expected, slug
    # A job that mixes a Transformer with other arms names its GPU.
    assert script.job_gpu(["batch-mlp", "batch-transformer"], "auto") == "GPU on cuda"
    picked = "cpu"
    assert script.job_gpu(["batch-transformer"], "cpu") is None


def test_astra_records_its_settings(script: ModuleType) -> None:
    """The run records the worker, the text format, the prices and backend."""
    model = script.AstraClassifier(prices=script.ASTRA_PRICES)
    params = script.language_model_params(model)
    assert params["worker"] == "astra"
    assert params["model"] == "gpt-6.2-astra"
    assert params["reasoning_effort"] == "low"
    assert params["prices"] == script.ASTRA_PRICES
    built = script.AstraClassifier(max_concurrency=script.ASTRA_CONCURRENCY)
    assert built.max_concurrency == 4
    assert params["backend"] == "api"
    assert "codex_version" not in params
    on_codex = script.language_model_params(script.AstraClassifier(backend="codex"))
    assert "codex_version" in on_codex
    assert "log_file" not in params


def test_no_flags_start_a_new_file(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without --arms or --seeds, the runs start a new file."""
    written = run_adding(script, monkeypatch, tmp_path)
    assert written["restart"] is True


def test_replace_drops_only_the_named_arms_and_seeds(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With --replace, the runs dropped are those of the named arms and seeds."""
    written = run_adding(
        script,
        monkeypatch,
        tmp_path,
        "--arms",
        "batch-mlp",
        "--seeds",
        "1",
        "--replace",
    )
    drop = written["drop"]
    assert drop({"algorithm": "MLP", "seed": 1})
    assert not drop({"algorithm": "MLP", "seed": 0})
    assert not drop({"algorithm": "OMLP", "seed": 1})


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--seeds", "3"], "seeds not in periodic-single: 3"),
        (["--seeds", "a"], "--seeds takes whole numbers"),
        (["--replace"], "--replace needs --arms or --seeds"),
        (["--seeds", "0,0"], "--seeds names a seed twice"),
        (["--arms", "batch-mlp,batch-mlp"], "--arms names an arm twice"),
    ],
)
def test_bad_seed_flags_are_refused(
    script: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    message: str,
) -> None:
    """Seeds outside the setting's, and --replace with nothing to replace,
    stop the script."""
    with pytest.raises(SystemExit):
        run_adding(script, monkeypatch, tmp_path, *flags)
    assert message in capsys.readouterr().err


def test_a_repeated_arm_and_seed_stops_before_any_run(
    script: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A run of an arm and seed already in the file stops the script before
    any run starts. Other seeds of the same arm may still be added."""
    (tmp_path / "periodic-single.json").touch()

    def read_result(path: Path) -> dict[str, Any]:
        return {"runs": [{"algorithm": "MLP", "seed": 1}]}

    monkeypatch.setattr(script, "read_result", read_result)
    with pytest.raises(SystemExit):
        run_adding(script, monkeypatch, tmp_path, "--arms", "batch-mlp")
    assert "already has MLP seed 1" in capsys.readouterr().err
    written = run_adding(
        script, monkeypatch, tmp_path, "--arms", "batch-mlp", "--seeds", "0,2"
    )
    assert written["plan"] == [("batch-mlp", 0), ("batch-mlp", 2)]


def test_every_setting_checkpoints_every_tenth_of_t(script: ModuleType) -> None:
    """Each setting is scored at 0, T/10, ..., T: 11 checkpoints."""
    for setting in script.SETTINGS.values():
        n_steps = setting["n_steps"]
        grid = script.checkpoints(setting)
        assert grid == [k * n_steps // 10 for k in range(11)]
    with pytest.raises(ValueError, match="10 intervals"):
        script.checkpoints({"n_steps": 505})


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
    n_arms = len(set(script.SETTINGS["periodic-poisson"]["arms"]) - script.NAMED_ONLY)
    assert sum(event == "made" for event, _ in log) == n_arms * 2


def test_an_empty_flag_turns_the_environment_off(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``--progress ''`` runs with no writer, whatever the environment says."""
    monkeypatch.setenv("PROLEARN_PROGRESS", "no_such_tracker:writer")

    def run(*args: Any, **kwargs: Any) -> Any:
        return {"algorithm": "x"}

    def add_runs(path: Path, runs: Any, new: Any, **kwargs: Any) -> str:
        return str(path)

    monkeypatch.setattr(script, "run", run)
    monkeypatch.setattr(script, "add_runs", add_runs)
    monkeypatch.setattr(script, "SEEDS", range(1))
    argv = ["run_settings.py", "periodic-poisson", str(tmp_path), "--progress", ""]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()


@pytest.fixture(scope="module")
def sweep() -> ModuleType:
    """The optimizer sweep, imported from its file next to run_settings.py."""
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
        argv = ["run_settings.py", "periodic-poisson", str(tmp_path)]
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
    monkeypatch.setattr(sys, "argv", ["run_settings.py", "periodic-poisson"])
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
    setting = script.SETTINGS["linear-drift-steep"]
    _, _, t, futures = script.split_stream(setting, seed=0)
    assert np.array_equal(t, np.repeat(np.arange(1, setting["n_steps"] + 1), 20))
    grid = script.checkpoints(setting)
    assert grid == list(range(0, 501, 50))
    horizon = setting["horizon"]
    assert len(futures["t"]) == len(grid) * script.N_FUTURES * horizon * 20


def test_fitted_window_arm_skips_checkpoint_zero(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A polynomial arm is scored from its first checkpoint after 0, on the
    same futures as every other arm there."""
    seen: dict[str, Any] = {}

    def evaluate(
        learner: Any, X: Any, y: Any, t: Any, futures: Any, *a: Any, **k: Any
    ) -> Any:
        seen[type(getattr(learner, "time_features", None)).__name__] = futures
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    setting = script.SETTINGS["linear-drift-steep"]
    git: dict[str, Any] = {"sha": None, "dirty": None}
    fitted = script.run(setting, "batch-mlp-monomial-ahead", 0, git)
    fixed = script.run(setting, "batch-mlp", 0, git)
    assert fitted["checkpoints"] == list(range(50, 501, 50))
    assert fixed["checkpoints"] == list(range(0, 501, 50))
    assert fitted["time_feature_params"]["window"] is None
    ours, theirs = seen["AheadTimeFeatures"], seen["NoneType"]
    keep = theirs["checkpoint"] != 0
    for key in ours:
        assert np.array_equal(ours[key], theirs[key][keep])


def test_forest_monomial_arm_wraps_a_forest_in_a_window_fit_ahead(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pro-Forest (monomial) reads monomials on a window H steps ahead, and
    skips checkpoint 0 as the other polynomial arms do."""
    seen: list[Any] = []

    def evaluate(learner: Any, *a: Any, **k: Any) -> Any:
        seen.append(learner)
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    setting = script.SETTINGS["linear-drift-steep"]
    git: dict[str, Any] = {"sha": None, "dirty": None}
    run_ = script.run(setting, "batch-gbt-monomial-ahead", 0, git)
    (learner,) = seen
    assert isinstance(learner.estimator, script.HistGradientBoostingClassifier)
    assert isinstance(learner.time_features, script.AheadTimeFeatures)
    assert learner.time_features.basis == "monomial"
    assert learner.time_features.ahead == setting["horizon"]
    assert run_["algorithm"] == "Pro-Forest (monomial)"
    assert run_["checkpoints"] == list(range(50, 501, 50))


def test_online_forest_monomial_arm_wraps_an_arf_in_a_window_fit_ahead(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pro-OForest (monomial) reads monomials on a window H steps ahead, and
    skips checkpoint 0 as the other polynomial arms do."""
    pytest.importorskip("river")
    seen: list[Any] = []

    def evaluate(learner: Any, *a: Any, **k: Any) -> Any:
        seen.append(learner)
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    setting = script.SETTINGS["linear-drift-steep"]
    git: dict[str, Any] = {"sha": None, "dirty": None}
    run_ = script.run(setting, "online-arf-monomial-ahead", 0, git)
    (learner,) = seen
    assert isinstance(learner.estimator, script.ARFClassifier)
    assert isinstance(learner.time_features, script.AheadTimeFeatures)
    assert learner.time_features.basis == "monomial"
    assert learner.time_features.ahead == setting["horizon"]
    assert run_["algorithm"] == "Pro-OForest (monomial)"
    assert run_["checkpoints"] == list(range(50, 501, 50))


def test_online_forest_learns_each_sample_under_the_window_at_its_arrival(
    script: ModuleType,
) -> None:
    """Each update hands the forest only its new samples, with features
    under the window refit to the steps seen so far and H past the latest.
    An earlier sample is not handed over again under a later window."""
    handed: list[tuple[Any, Any]] = []

    class Forest:
        def partial_fit(self, X: Any, y: Any, *, phi: Any, classes: Any) -> None:
            handed.append((np.asarray(X).copy(), np.asarray(phi).copy()))
            self.classes_ = np.asarray(classes)

    horizon = 5
    learner = script.ProspectiveClassifier(
        Forest(), time_features=script.AheadTimeFeatures("monomial", ahead=horizon)
    )
    learner.partial_fit([[0.1]], [0], t=[1], classes=[0, 1])
    learner.partial_fit([[0.2], [0.3]], [1, 0], t=[3, 3])
    assert [x.ravel().tolist() for x, _ in handed] == [[0.1], [0.2, 0.3]]
    for (_, phi), steps, last in zip(handed, ([1], [3, 3]), (1, 3), strict=True):
        window = script.AheadTimeFeatures("monomial", ahead=horizon).fit([1, last])
        assert window.window_ == (1.0, last + horizon)
        assert np.allclose(phi, window.transform(np.asarray(steps)))


def test_ahead_window_runs_h_steps_past_the_last_step_seen(
    script: ModuleType,
) -> None:
    """The window fit ahead spans the steps seen and H more, not T."""
    features = script.AheadTimeFeatures(ahead=50)
    features.fit(np.arange(1, 101))
    assert features.window_ == (1.0, 150.0)
    # Step 150, the last a forecast from step 100 scores, maps to the edge.
    assert features.transform(np.array([150]))[0, 0] == pytest.approx(1.0)
    features.fit(np.array([7]))
    assert features.window_ == (7.0, 57.0)
    features.fit(np.array([], dtype=float))
    assert not hasattr(features, "window_")
    with pytest.raises(ValueError, match="width 0"):
        script.AheadTimeFeatures().fit(np.array([3, 3]))


def test_ahead_window_checks_basis_degree_and_steps(script: ModuleType) -> None:
    """A bad basis, degree or shape of steps fails as it does in the parent."""
    with pytest.raises(ValueError, match="basis"):
        script.AheadTimeFeatures(basis="chebyshev").fit([1, 2])
    with pytest.raises(ValueError, match="degree"):
        script.AheadTimeFeatures(degree=0).fit([1, 2])
    with pytest.raises(ValueError, match="one-dimensional"):
        script.AheadTimeFeatures().fit([[1, 2]])


def test_ahead_window_refits_inside_the_prospective_classifier(
    script: ModuleType,
) -> None:
    """Unmocked: the fitted copy's window ends H past the last step trained on."""
    rng = np.random.default_rng(0)
    t = np.repeat(np.arange(10, 30), 4)
    X = rng.normal(size=(t.size, 1))
    y = (X[:, 0] > 0).astype(int)
    model = script.ProspectiveClassifier(
        script.HistGradientBoostingClassifier(max_iter=5),
        script.AheadTimeFeatures(ahead=50),
    )
    model.fit(X, y, t=t)
    assert model.time_features_.window_ == (10.0, 79.0)
    assert model.predict(X[:3], t=np.full(3, 79)).shape == (3,)


@pytest.mark.slow
def test_ahead_arm_skips_checkpoint_zero_and_records_h(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ahead arm, like the fitted one, has no window at step 0."""

    def evaluate(*a: Any, **k: Any) -> Any:
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    git: dict[str, Any] = {"sha": None, "dirty": None}
    arms = {
        "batch-mlp-monomial-ahead": "monomial",
        "batch-mlp-legendre-ahead": "legendre",
    }
    setting = script.SETTINGS["linear-drift-steep"]
    for slug, basis in arms.items():
        run = script.run(setting, slug, 0, git)
        assert run["checkpoints"] == list(range(50, 501, 50))
        assert run["time_feature_params"] == {
            "basis": basis,
            "degree": 4,
            "window": None,
            "ahead": 50,
        }


def test_online_ahead_window_starts_at_the_first_step_seen(
    script: ModuleType,
) -> None:
    """Unmocked: online, the window keeps the first step and ends H past the last.

    The buffer holds only the latest samples, as in the online loop, yet the
    window starts where a batch fit on every sample would start it.
    """
    rng = np.random.default_rng(0)
    model = script.ProspectiveClassifier(
        script.TorchMLPClassifier(random_state=0),
        script.AheadTimeFeatures(ahead=50),
    )
    for step in range(1, 6):
        X = rng.normal(size=(4, 1))
        y = (X[:, 0] > 0).astype(int)
        model.partial_fit(X, y, t=np.full(4, step), classes=[0, 1])
        assert model.time_features_.window_ == (1.0, step + 50.0)
    X = rng.normal(size=(3, 1))
    assert model.predict(X, t=np.full(3, 55)).shape == (3,)


@pytest.mark.parametrize(
    ("slug", "basis"),
    [
        ("online-mlp-monomial-ahead", "monomial"),
        ("online-mlp-legendre-ahead", "legendre"),
    ],
)
def test_online_ahead_arm_skips_checkpoint_zero_and_runs_online(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, slug: str, basis: str
) -> None:
    """Each online ahead arm has no window at step 0, and trains online."""
    seen: dict[str, Any] = {}

    def evaluate(*a: Any, **k: Any) -> Any:
        seen.update(k)
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    git: dict[str, Any] = {"sha": None, "dirty": None}
    setting = script.SETTINGS["linear-drift-steep"]
    run = script.run(setting, slug, 0, git)
    assert seen["mode"] == "online"
    assert run["checkpoints"] == list(range(50, 501, 50))
    assert run["time_feature_params"] == {
        "basis": basis,
        "degree": 4,
        "window": None,
        "ahead": 50,
    }


def test_steep_drift_moves_the_gap_over_the_horizon(script: ModuleType) -> None:
    """On the steep setting the boundary moves 20 over H, the classes' gap.

    It runs the MLP arms and RoPE-TF of the slope-0.1 setting it replaced,
    plus the online arms with the window fit H ahead in both bases, three more
    Transformers (TF, Pro-TF and Pro-TF with that window), the trees, online
    Transformers and GRUs of the periodic settings, the online Transformer with
    the window fit H ahead, the four small Transformers, and Qwen.
    """
    setting = script.SETTINGS["linear-drift-steep"]
    assert setting["params"]["slope"] * setting["horizon"] == pytest.approx(20)
    gentle = {
        "batch-mlp-harmonic",
        "batch-mlp",
        "online-mlp-harmonic",
        "online-mlp",
        "batch-mlp-monomial-ahead",
        "batch-mlp-legendre-ahead",
        "batch-transformer-rotary",
    }
    assert set(setting["arms"]) == gentle | {
        "batch-transformer",
        "batch-transformer-harmonic",
        "batch-transformer-monomial-ahead",
        "online-mlp-monomial-ahead",
        "online-mlp-legendre-ahead",
        "batch-gbt-harmonic",
        "batch-gbt",
        "batch-gbt-monomial-ahead",
        "batch-mlp-fourier-monomial-ahead",
        "online-arf-harmonic",
        "online-arf",
        "online-transformer-harmonic",
        "online-transformer-rotary",
        "online-transformer",
        "batch-gru",
        "online-gru",
        "online-transformer-monomial-ahead",
        "online-arf-monomial-ahead",
        "batch-qwen",
        *script.SMALL_TRANSFORMER_ARMS,
    }


def test_small_transformer_has_about_the_mlps_weights(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The small Transformer runs with its sizes, records them, and has
    within 10% of Pro-MLP's weights with harmonic features (#180)."""
    torch = pytest.importorskip("torch")
    seen: dict[str, Any] = {}

    def evaluate(model: Any, *a: Any, **k: Any) -> Any:
        seen["model"] = model
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    git: dict[str, Any] = {"sha": None, "dirty": None}
    setting = script.SETTINGS["periodic-single"]
    run = script.run(setting, "batch-transformer-small-harmonic", 0, git, device="cpu")
    assert run["algorithm"] == "Pro-TF (small)"
    for name, value in script.SMALL_TRANSFORMER.items():
        assert run[name] == value
        assert getattr(seen["model"], name) == value
    # One input and 50 harmonic features, two classes.
    from prolearn.nn._transformer import _network

    small = script.SMALL_TRANSFORMER
    network = _network(
        torch, 51, 2, small["d_model"], small["num_layers"], small["dim_feedforward"]
    )
    weights = sum(p.numel() for p in network.parameters())
    mlp = (51 * 32 + 32) + (32 * 32 + 32) + (32 * 2 + 2)
    assert weights == 2946
    assert abs(weights - mlp) / mlp < 0.1


def test_drift_palette_leaves_other_models_their_colors(script: ModuleType) -> None:
    """MLP and OMLP take the MLPs' blue, and no drift color is that of
    another model on steep drift: the trees, Transformers, GRUs and Qwen."""
    from prolearn.plotting import FAMILY_COLORS

    palette = script.PALETTES["linear-drift-steep"]
    assert palette["MLP"] == palette["OMLP"] == FAMILY_COLORS["batch MLP"]
    families = {
        f"{mode} {kind}"
        for _, kind, mode, _ in map(
            script.ARMS.get, script.SETTINGS["linear-drift-steep"]["arms"]
        )
        if kind != "MLP"
    }
    assert families == {
        "batch GBT", "online ARF", "batch Transformer", "online Transformer",
        "batch GRU", "online GRU", "batch LLM",
    }  # fmt: skip
    others = {FAMILY_COLORS[family] for family in families}
    assert not set(palette.values()) & others


def few_rounds(cls: Any, **limits: Any) -> Any:
    """A maker of ``cls`` that trains for at most three rounds, with any
    other ``limits`` it is given."""

    def make(**kwargs: Any) -> Any:
        return cls(**kwargs, max_iter=3, **limits)

    return make


def train_briefly(script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the script's learners train for a few rounds, and an online MLP
    search two epochs at each update. Smoke tests check that arms run, not
    how well they learn."""
    for name in (
        "HistGradientBoostingClassifier",
        "TorchGRUClassifier",
        "TorchTransformerClassifier",
    ):
        monkeypatch.setattr(script, name, few_rounds(getattr(script, name)))
    monkeypatch.setattr(
        script,
        "TorchMLPClassifier",
        few_rounds(script.TorchMLPClassifier, max_partial_fit_steps=2),
    )


STEEP_NEW_ARMS = (
    "batch-gbt-harmonic",
    "batch-gbt",
    "online-arf-harmonic",
    "online-arf",
    "online-transformer-harmonic",
    "online-transformer-rotary",
    "online-transformer",
    "batch-gru",
    "online-gru",
    "online-mlp-legendre-ahead",
    "batch-transformer-small-monomial-ahead",
    "online-transformer-monomial-ahead",
    "batch-gbt-monomial-ahead",
    "online-arf-monomial-ahead",
)


@pytest.mark.parametrize("slug", STEEP_NEW_ARMS)
@pytest.mark.slow
def test_steep_drift_arms_run_on_a_tiny_drift_stream(
    script: ModuleType, slug: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each arm added to steep drift completes on 20 samples per step."""
    train_briefly(script, monkeypatch)
    if script.ARMS[slug][1] == "ARF":
        pytest.importorskip("river")
    else:
        pytest.importorskip("torch")
    steep = script.SETTINGS["linear-drift-steep"]
    # An online arm on a window fit H ahead has no window before its first
    # update, and a batch Transformer or forest on that window none at step 0,
    # so each skips step 0 and its first checkpoint must follow step 1.
    ahead = script.ARMS[slug][2:] == ("online", "polynomial") or script.ARMS[slug][
        1:
    ] in {("Transformer", "batch", "polynomial"), ("GBT", "batch", "polynomial")}
    n_steps = 20 if ahead else 10
    setting = {**steep, "n_steps": n_steps, "horizon": 5}
    git: dict[str, Any] = {"sha": None, "dirty": None}
    run = script.run(setting, slug, 0, git, device="cpu")
    grid = script.checkpoints(setting)[int(ahead) :]
    assert run["checkpoints"] == grid
    risks = [r["prospective_risk"] for r in run["series"]]
    assert len(risks) == len(grid)
    assert all(0 <= r <= 1 for r in risks)


def test_transformer_ahead_arm_skips_checkpoint_zero_and_fits_its_window(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pro-TF (monomial) has no window at step 0, and hands the
    Transformer an unfit window that runs H past the steps it fits."""
    pytest.importorskip("torch")
    seen: dict[str, Any] = {}

    def evaluate(model: Any, *a: Any, **k: Any) -> Any:
        seen["model"] = model
        seen.update(k)
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    git: dict[str, Any] = {"sha": None, "dirty": None}
    setting = script.SETTINGS["linear-drift-steep"]
    run = script.run(setting, "batch-transformer-monomial-ahead", 0, git, device="cpu")
    assert run["algorithm"] == "Pro-TF (monomial)"
    assert seen["mode"] == "batch"
    assert run["checkpoints"] == list(range(50, 501, 50))
    assert run["time_feature_params"] == {
        "basis": "monomial",
        "degree": 4,
        "window": None,
        "ahead": 50,
    }
    features = seen["model"].time_features
    assert isinstance(features, script.AheadTimeFeatures)
    assert not hasattr(features, "window_")


def test_transformer_runs_record_their_device(script: ModuleType) -> None:
    """A Transformer run records the device it ran on."""
    model = script.TorchTransformerClassifier(device="cpu")
    assert script.transformer_params(model, "online", 200)["device"] == "cpu"
    assert script.transformer_device() in ("cpu", "cuda", "mps")
    assert script.transformer_device("cpu") == "cpu"


def test_transformer_runs_record_their_solver(script: ModuleType) -> None:
    """A Transformer run records the Muon recipe's scale, or a single
    solver's name and rate in its place."""
    muon = script.transformer_params(
        script.TorchTransformerClassifier(learning_rate_scale=3.0), "batch", 200
    )
    assert muon["learning_rate_scale"] == 3.0
    assert muon["optimizer"] == "Muon and AdamW, at nanochat's rates"
    assert "solver" not in muon
    assert "learning_rate_init" not in muon
    single = script.transformer_params(
        script.TorchTransformerClassifier(solver="adamw", learning_rate_init=0.01),
        "batch",
        200,
    )
    assert single["solver"] == "adamw"
    assert single["learning_rate_init"] == 0.01
    assert single["optimizer"] == "adamw, weight decay 1e-5"
    assert "learning_rate_scale" not in single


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


def test_monomial_transformers_on_steep_drift(script: ModuleType) -> None:
    """The small batch and the online Transformer read monomials on the
    window that reaches H steps ahead, and run on steep drift. The small one
    keeps the small sizes."""
    steep = script.SETTINGS["linear-drift-steep"]
    small = "batch-transformer-small-monomial-ahead"
    online = "online-transformer-monomial-ahead"
    for slug, mode in ((small, "batch"), (online, "online")):
        assert slug in steep["arms"]
        assert script.ARMS[slug][1:] == ("Transformer", mode, "polynomial")
        assert script.POLYNOMIAL[slug] == "monomial"
        features = script.time_features(slug, steep)
        assert features.ahead == steep["horizon"]
    assert script.SMALL_TRANSFORMER_SETTINGS[small] == script.SMALL_TRANSFORMER
    assert online not in script.SMALL_TRANSFORMER_SETTINGS


def test_one_sample_drift_runs_the_forecasters(script: ModuleType) -> None:
    """Steep drift with one sample per step keeps the steep setting's task and
    evaluation, and runs the forecasters beside the MLPs."""
    single = script.SETTINGS["linear-drift-steep-single"]
    steep = script.SETTINGS["linear-drift-steep"]
    assert single["samples_per_step"] == 1
    for key in ("generator", "params", "n_steps", "horizon"):
        assert single[key] == steep[key]
    assert {"batch-deepar", "batch-chronos2"} <= set(single["arms"])
    assert script.PALETTES["linear-drift-steep-single"] is script.DRIFT_COLORS


def test_tracker_styles_follow_the_figures(script: ModuleType) -> None:
    """Each planned arm gets its figure style, the palette and its label."""
    from prolearn.plotting import arm_styles

    result: dict[str, Any] = {"runs": [], "reference": {"chance": {"value": 0.5},
              "bayes": {"value": None, "reason": "unknown"}}}  # fmt: skip
    slugs = ["batch-mlp-harmonic", "online-mlp", "batch-transformer-rotary"]
    styles = script.tracker_styles("linear-drift-steep", result, slugs)
    palette = script.PALETTES["linear-drift-steep"]
    assert styles["batch-mlp-harmonic"] == {
        "color": palette["Pro-MLP"], "dash": "-", "marker": "", "label": "Pro-MLP"
    }  # fmt: skip
    expected = arm_styles([script.arm_fields(s) for s in slugs])[2]
    assert styles["batch-transformer-rotary"] == {**expected, "label": "RoPE-TF"}
    # Arms already in the file come first, so markers match the figure.
    old = {**script.arm_fields("batch-mlp-monomial-ahead"), "seed": 0}
    later = script.tracker_styles(
        "periodic-poisson", {"runs": [old]}, ["batch-mlp-legendre-ahead"]
    )
    both = arm_styles(
        [
            script.arm_fields("batch-mlp-monomial-ahead"),
            script.arm_fields("batch-mlp-legendre-ahead"),
        ]
    )
    assert later["batch-mlp-legendre-ahead"] == {
        **both[1],
        "label": "Pro-MLP (Legendre)",
    }
    assert both[1]["marker"] == "x"
    assert script.tracker_levels(result) == {"chance": 0.5}


def test_with_running_cuts_only_its_arm(script: ModuleType) -> None:
    """Only the running run's arm is cut, and an arm off its grid is left out."""
    grid = [10, 20, 30]

    def made(algorithm: str, seed: int, n: int) -> dict[str, Any]:
        return {"algorithm": algorithm, "family": "mlp", "time_features": None,
                "mode": "batch", "seed": seed, "checkpoints": grid[:n],
                "series": [{"t": t} for t in grid[:n]]}  # fmt: skip

    same, other, running = made("a", 0, 3), made("b", 0, 3), made("a", 1, 1)
    joined = script.with_running([same, other], running)
    assert joined == [made("a", 0, 1), other, running]
    assert same == made("a", 0, 3)
    off = {**running, "checkpoints": [15], "series": [{"t": 15}]}
    assert script.with_running([same, other], off) == [same, other]


def test_sigterm_becomes_system_exit(script: ModuleType) -> None:
    """A killed sweep unwinds, so its cleanup and last redraw run."""
    import signal

    before = signal.getsignal(signal.SIGTERM)
    try:
        with pytest.raises(SystemExit) as stopped:
            script.stop(signal.SIGTERM, None)
        assert stopped.value.code == 128 + signal.SIGTERM
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, before)


def test_tracker_styles_take_the_setting_as_one_figure(script: ModuleType) -> None:
    """A setting with one family keeps its color in a tracker, and arms that
    share its color and line style take markers in turn."""
    from prolearn.plotting import FAMILY_COLORS

    styles = script.tracker_styles(
        "periodic-poisson", {"runs": []}, ["batch-mlp-harmonic", "batch-mlp"]
    )
    assert {s["color"] for s in styles.values()} == {FAMILY_COLORS["batch MLP"].lower()}
    assert styles["batch-mlp-harmonic"]["marker"] == ""
    assert styles["batch-mlp"]["marker"] == "x"


def test_tracker_styles_repeat_markers_in_a_grid(script: ModuleType) -> None:
    """A grid with more arms of one color and line style than markers still
    gets tracker styles: the markers go in turn, then repeat, in order, and
    each label tells the arms apart. Every XOR Trunk task styles them all."""
    from prolearn.plotting import MARKERS, arm_styles

    slugs = script.SETTINGS["xor-trunk"]["arms"]
    styles = script.tracker_styles("xor-trunk", {"runs": []}, slugs)
    assert set(styles) == set(slugs)
    trees = [s for s in slugs if s.startswith("batch-gbt-")]
    assert len(trees) > len(MARKERS)
    markers = [styles[s]["marker"] for s in trees]
    assert markers == [MARKERS[i % len(MARKERS)] for i in range(len(trees))]
    assert len({styles[s]["label"] for s in trees}) == len(trees)
    # Within the markers' count, the tracker gives what arm_styles gives.
    few = trees[: len(MARKERS)]
    fields = [script.arm_fields(s) for s in few]
    expected = arm_styles(fields, script.PALETTES.get("xor-trunk"))
    assert [{k: styles[s][k] for k in ("color", "dash", "marker")} for s in few] == (
        expected
    )


def test_tracker_styles_shade_the_language_models(script: ModuleType) -> None:
    """The language models read raw steps, so a tracker draws them in their
    family's lighter shade, and the two tell apart by marker."""
    from prolearn.plotting import FAMILY_COLORS, VARIANT_TINT, _tint

    styles = script.tracker_styles(
        "periodic-single", {"runs": []}, ["batch-mlp", "batch-astra", "batch-qwen"]
    )
    light = _tint(FAMILY_COLORS["batch LLM"], VARIANT_TINT).lower()
    assert styles["batch-astra"]["color"].lower() == light
    assert styles["batch-qwen"]["color"].lower() == light
    assert {styles["batch-astra"]["marker"], styles["batch-qwen"]["marker"]} == {
        "",
        "x",
    }


@pytest.mark.parametrize(
    "name",
    ["periodic-poisson", "periodic-single", "linear-drift-steep"],
)
@pytest.mark.slow
def test_tracker_styles_match_the_committed_figures(
    script: ModuleType, name: str
) -> None:
    """Each arm of a committed file keeps its figure's line style, and its
    color where the figure and the setting both hold several families. No two
    arms share a style, in a figure or to a tracker."""
    pytest.importorskip("matplotlib")
    from prolearn import _draw

    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        import draw_settings
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    result = committed(name)
    by_algorithm = {fields[0]: slug for slug, fields in script.ARMS.items()}
    slugs = list(dict.fromkeys(by_algorithm[r["algorithm"]] for r in result["runs"]))
    tracker = script.tracker_styles(name, {**result, "runs": []}, slugs)
    assert len({(s["color"], s["dash"], s["marker"]) for s in tracker.values()}) == (
        len(slugs)
    )
    palette = script.PALETTES.get(name)
    drawn = 0
    for part in draw_settings.split(result).values():
        if not part["runs"]:
            continue
        arms = _draw.group(_draw.expand(part))
        styles = _draw.colors(arms, palette)
        assert len(set(styles.values())) == len(arms)
        several = len({arm.family for arm in arms}) > 1
        for arm, (color, dash, _) in styles.items():
            style = tracker[by_algorithm[arm.algorithm]]
            assert style["dash"] == dash
            if several:
                assert style["color"] == color
            drawn += 1
    assert drawn == len(slugs)


def drift_run(algorithm: str, late: float, seed: int) -> dict[str, Any]:
    """A run of ``algorithm`` whose risk sits at ``late`` from the middle on."""
    series = [
        {"t": t, "prospective_risk": 0.5 if t < 50 else late} for t in range(0, 101, 10)
    ]
    return {
        "algorithm": algorithm,
        "family": "MLP",
        "mode": "batch",
        "time_features": "harmonic",
        "seed": seed,
        "series": series,
    }


def test_drift_parts_split_by_last_quarter() -> None:
    """An arm well below chance over the last quarter goes in the main figure,
    an arm at chance goes in ``-fails``, and the arms take their drift labels."""
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        import draw_settings
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    runs = [drift_run("Pro-MLP", 0.1 + 0.01 * s, s) for s in range(3)]
    runs += [drift_run("MLP", 0.5, s) for s in range(3)]
    parts = draw_settings.drift_parts(
        {"reference": {"chance": {"value": 0.5}}, "runs": runs}
    )
    assert {r["algorithm"] for r in parts[""]["runs"]} == {"Pro-MLP (Fourier)"}
    assert {r["algorithm"] for r in parts["-fails"]["runs"]} == {"MLP"}
    assert len(parts[""]["runs"]) == len(parts["-fails"]["runs"]) == 3


def test_drift_figures_split_the_committed_runs() -> None:
    """The committed drift runs split into the main figure and ``-fails``:
    each run lands in one part, once, under its drift label, in the part
    :func:`beats_chance` gives its arm.

    The checks hold for any committed runs, so a new arm or seed cannot break
    them.
    """
    pytest.importorskip("matplotlib")

    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        import draw_settings
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    result = draw_settings.keep(
        committed("linear-drift-steep", full=True),
        draw_settings.SMALL_TF,
        drop=True,
    )
    assert result["runs"]
    parts = draw_settings.drift_parts(result)
    assert set(parts) == {"", "-fails"}
    drawn = [r for p in parts.values() for r in p["runs"]]
    assert len(drawn) == len(result["runs"])
    labels = {
        draw_settings.DRIFT_LABELS.get(r["algorithm"], r["algorithm"])
        for r in result["runs"]
    }
    assert {r["algorithm"] for r in drawn} == labels
    chance = result["reference"]["chance"]["value"]
    keys = ("algorithm", "family", "mode", "time_features")
    for suffix, part in parts.items():
        arms: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for run in part["runs"]:
            arms.setdefault(tuple(run.get(k) for k in keys), []).append(run)
        for arm_runs in arms.values():
            assert draw_settings.beats_chance(arm_runs, chance) == (suffix == "")


def no_figure(*_: Any, **__: Any) -> tuple[None, str]:
    """Stand in for a function that draws one figure."""
    return None, ""


def no_figures(*_: Any) -> Iterator[Any]:
    """Stand in for a function that draws figures."""
    return iter(())


def test_parameters_figure_waits_for_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """The parameters figure is left out of a result without parameter
    counts, and drawn once runs carry them, with every arm.

    Four runs are enough, and the other figures are stubbed, since only the
    parameters figure is checked.
    """
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        import draw_settings

        result = committed("periodic-single")
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    result["runs"] = [r for r in result["runs"] if r["seed"] == 0][:4]
    for stub in ("risk_figure", "drift_risk", "plot_risk"):
        monkeypatch.setattr(draw_settings, stub, no_figure)
    for stub in ("context", "small_tf", "forecasters"):
        monkeypatch.setattr(draw_settings, stub, no_figures)
    stems = [stem for stem, _, _ in draw_settings.figures("x", result)]
    assert stems
    assert "x-parameters" not in stems
    # Only the last checkpoint holds a count, as in a run resumed after the
    # meter counted parameters.
    for i, run in enumerate(result["runs"]):
        run["series"][-1]["parameters"] = {"value": 1000 + 10 * i, "status": "measured"}
    result["runs"][0]["series"][-1]["parameters"] = {"value": None, "status": "absent"}
    result["runs"][1]["series"][-1]["parameters"] = {"value": 0, "status": "measured"}
    assert len(draw_settings.sized(result)["runs"]) == len(result["runs"]) - 2
    drawn = {stem: (f, c) for stem, f, c in draw_settings.figures("x", result)}
    assert list(drawn)[-1] == "x-parameters"
    figure, caption = drawn["x-parameters"]
    arms = {(r["algorithm"], r["mode"]) for r in draw_settings.sized(result)["runs"]}
    assert len(figure.axes[0].get_yticklabels()) == len(arms)
    assert figure.axes[0].get_xscale() == "log"
    assert caption.startswith("Parameters, the learned numbers prediction reads")
    plt.close("all")


def test_beats_chance_needs_a_margin_and_a_test() -> None:
    """Seeds that agree closely just below chance do not beat it, one seed
    cannot, and a mean well below chance with consistent seeds does. Each
    seed reads its mean over the last quarter of its checkpoints."""
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        import draw_settings
    finally:
        sys.path.remove(str(ROOT / "experiments"))

    def runs(*late: float | None) -> list[dict[str, Any]]:
        return [{"series": [{"t": 100, "prospective_risk": v}]} for v in late]

    assert not draw_settings.beats_chance(runs(0.497, 0.498, 0.498), 0.5)
    assert not draw_settings.beats_chance(runs(0.0), 0.5)
    assert not draw_settings.beats_chance(runs(0.46, 0.0, 0.5), 0.5)
    assert not draw_settings.beats_chance(runs(0.1, None, 0.1), 0.5)
    assert draw_settings.beats_chance(runs(0.0, 0.0, 0.0), 0.5)
    assert draw_settings.beats_chance(runs(0.33, 0.26, 0.26), 0.5)


def test_late_risk_averages_the_last_quarter() -> None:
    """A swing at the last checkpoint is averaged with the rest of the last
    quarter, and checkpoints before it are left out."""
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        import draw_settings
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    series = [
        {"t": t, "prospective_risk": v}
        for t, v in [
            (0, None),
            (250, 0.5),
            (350, 0.5),
            (375, 0.0),
            (450, 0.1),
            (500, 0.5),
        ]
    ]
    assert draw_settings.late_risk({"series": series}) == pytest.approx(0.2)
    empty = [{"t": 0, "prospective_risk": 0.1}, {"t": 100, "prospective_risk": None}]
    assert draw_settings.late_risk({"series": empty}) is None


@pytest.mark.parametrize("name", ["linear-drift-steep", "periodic-poisson"])
def test_figures_leave_out_flops_before_any_training(name: str) -> None:
    """At t = 0 no run has trained, so only the risk figures are drawn.

    A live sweep redraws at its first checkpoint, where every training FLOPs
    count is 0 and a FLOPs figure has no run to draw.
    """
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        import draw_settings
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    result = committed(name)
    first = [
        {**r, "checkpoints": r["checkpoints"][:1], "series": r["series"][:1]}
        for r in result["runs"]
        if r["checkpoints"][0] == 0
    ]
    assert first
    stems = []
    for stem, figure, _ in draw_settings.figures(name, {**result, "runs": first}):
        stems.append(stem)
        plt.close(figure)
    assert stems
    assert not [stem for stem in stems if "flops" in stem]


TINY = {
    "generator": None,  # set from the script
    "params": {"period": 10},
    "n_steps": 20,
    "samples_per_step": 1,
    "horizon": 5,
}
EXACT = (
    "t",
    "prospective_risk",
    "instantaneous_risk",
    "train_flops",
    "inference_flops",
    "updates",
    "state_bytes",
    "epochs",
)


class Stop(Exception):
    """Stands for a kill after a checkpoint is saved."""


def stop_after(n: int) -> Any:
    """An on_checkpoint that stops the run once it has n checkpoints."""

    def check(partial: dict[str, Any]) -> None:
        if len(partial["series"]) == n:
            raise Stop

    return check


def exact(series: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The readings a resumed run repeats: all but time, energy and peaks."""
    return [{key: record.get(key) for key in EXACT} for record in series]


@pytest.mark.slow
def test_a_stopped_batch_run_resumes_from_its_folder(
    script: ModuleType, tmp_path: Path
) -> None:
    """A batch run stopped after its fourth checkpoint picks up there when
    run again, and records what an unstopped run records. A later attempt
    at other code keeps the first git state and lists its own."""
    setting = {**TINY, "generator": script.make_periodic}
    first, later = {"sha": "a", "dirty": False}, {"sha": "b", "dirty": False}
    whole = script.run(setting, "batch-gbt-harmonic", 0, first)
    folder = tmp_path / "run"
    with pytest.raises(Stop):
        script.run(
            setting, "batch-gbt-harmonic", 0, first,
            on_checkpoint=stop_after(4), folder=folder,
        )  # fmt: skip
    assert len(list(folder.glob("step-*/.done"))) == 4
    resumed = script.run(setting, "batch-gbt-harmonic", 0, later, folder=folder)
    assert exact(resumed["series"]) == exact(whole["series"])
    assert resumed["checkpoints"] == whole["checkpoints"]
    assert resumed["git"] == first
    assert resumed["resumed_git"] == [later]
    again = script.run(setting, "batch-gbt-harmonic", 0, first, folder=folder)
    assert again["series"] == resumed["series"]


def close_sizes(series: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The readings a resumed online run repeats exactly: all but time,
    energy, peaks and the state size, a pickle's length, which moves with
    what the state shares (see `test_model_selection.assert_sizes_close`)."""
    return [
        {key: record.get(key) for key in EXACT if key != "state_bytes"}
        for record in series
    ]


@pytest.mark.parametrize(
    "slug",
    [
        "online-mlp-harmonic",
        "online-mlp-monomial-ahead",
        "online-mlp-legendre-ahead",
        "online-transformer-harmonic",
        "online-gru",
        "online-arf-harmonic",
        "online-arf-monomial-ahead",
    ],
)
@pytest.mark.slow
def test_a_stopped_online_run_resumes_from_its_folder(
    script: ModuleType, tmp_path: Path, slug: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An online run stopped after its fourth checkpoint saves its learner
    there, loads it when run again, and records what an unstopped run
    records. The window fit H steps ahead is fit again on load."""
    if "arf" in slug:
        pytest.importorskip("river")
    train_briefly(script, monkeypatch)
    setting = {**TINY, "generator": script.make_periodic}
    git = {"sha": "a", "dirty": False}
    whole = script.run(setting, slug, 0, git, device="cpu")
    folder = tmp_path / "run"
    with pytest.raises(Stop):
        script.run(
            setting, slug, 0, git, device="cpu",
            on_checkpoint=stop_after(4), folder=folder,
        )  # fmt: skip
    assert all((step / "learner").is_dir() for step in folder.glob("step-*"))
    resumed = script.run(setting, slug, 0, git, device="cpu", folder=folder)
    assert close_sizes(resumed["series"]) == close_sizes(whole["series"])
    for a, b in zip(resumed["series"], whole["series"], strict=True):
        assert a["state_bytes"]["value"] == pytest.approx(
            b["state_bytes"]["value"], rel=0.02
        )


@pytest.mark.slow
def test_a_save_cut_short_is_skipped_on_resume(
    script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run stopped while it saves its learner at the fourth checkpoint,
    after the record and part of the learner are written, leaves that
    checkpoint without its marker. The resume skips it, loads the third,
    and records what an unstopped run records."""
    setting = {**TINY, "generator": script.make_periodic}
    git = {"sha": "a", "dirty": False}
    slug = "online-mlp-harmonic"
    whole = script.run(setting, slug, 0, git)
    save = script.ProspectiveClassifier.save
    calls = {"n": 0}

    def cut_short(self: Any, path: Path) -> None:
        calls["n"] += 1
        if calls["n"] == 4:
            self.estimator_.save(Path(path) / "estimator")
            raise Stop
        save(self, path)

    folder = tmp_path / "run"
    monkeypatch.setattr(script.ProspectiveClassifier, "save", cut_short)
    with pytest.raises(Stop):
        script.run(setting, slug, 0, git, folder=folder)
    monkeypatch.setattr(script.ProspectiveClassifier, "save", save)
    steps = sorted(folder.glob("step-*"))
    assert len(steps) == 4
    assert (steps[-1] / "checkpoint.json").exists()
    assert not (steps[-1] / ".done").exists()
    seen: list[int] = []

    def count(partial: dict[str, Any]) -> None:
        seen.append(len(partial["series"]))

    resumed = script.run(setting, slug, 0, git, folder=folder, on_checkpoint=count)
    assert seen[0] == 4
    assert close_sizes(resumed["series"]) == close_sizes(whole["series"])


@pytest.mark.slow
def test_a_fresh_run_starts_over(script: ModuleType, tmp_path: Path) -> None:
    """With fresh, a run's saved checkpoints are dropped, and it runs from
    its first checkpoint."""
    setting = {**TINY, "generator": script.make_periodic}
    git = {"sha": "a", "dirty": False}
    for slug in ("online-mlp", "batch-gbt"):
        folder = tmp_path / slug
        with pytest.raises(Stop):
            script.run(
                setting, slug, 0, git, on_checkpoint=stop_after(3), folder=folder
            )
        seen: list[int] = []

        def count(partial: dict[str, Any], seen: list[int] = seen) -> None:
            seen.append(len(partial["series"]))

        script.run(setting, slug, 0, git, on_checkpoint=count, folder=folder,
                   fresh=True)  # fmt: skip
        assert seen == list(range(1, 12))


def test_main_saves_runs_in_folders_and_removes_them_after(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Each run gets a folder under --runs, named for its setting, arm, seed
    and result file. The folders go once the runs are in the result file."""
    folders: list[Path] = []

    def fake_run(
        setting: Any, slug: str, seed: int, git: Any, callback: Any, **kwargs: Any
    ) -> Any:
        kwargs["folder"].mkdir(parents=True)
        folders.append(kwargs["folder"])
        return {"algorithm": script.ARMS[slug][0], "seed": seed}

    def add_runs(path: Path, runs: Any, new: Any, **kwargs: Any) -> str:
        assert all(folder.exists() for folder in folders)
        return str(path)

    monkeypatch.setattr(script, "run", fake_run)
    monkeypatch.setattr(script, "add_runs", add_runs)
    runs = tmp_path / "runs"
    argv = ["run_settings.py", "periodic-single", str(tmp_path / "out")]
    flags = ["--arms", "batch-mlp", "--seeds", "0,1", "--runs", str(runs)]
    monkeypatch.setattr(sys, "argv", [*argv, *flags])
    script.main()
    assert [f.parent for f in folders] == [runs / "periodic-single"] * 2
    assert [f.name[: -len("-12345678")] for f in folders] == [
        "batch-mlp-seed0",
        "batch-mlp-seed1",
    ]
    assert not any(folder.exists() for folder in folders)
    other = script.run_folder(runs, "periodic-single", tmp_path / "x.json", "a", 0)
    assert (
        other.name
        != script.run_folder(runs, "periodic-single", tmp_path / "y.json", "a", 0).name
    )


def test_main_with_folders_saves_in_each_run_folder_and_keeps_it(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With --folders, each run writes <setting>/<arm>/seed<N>/ there, saves
    its checkpoints in that folder's checkpoints/, and keeps them."""
    seen: list[tuple[Path, Path]] = []

    def fake_run(
        setting: Any, slug: str, seed: int, git: Any, callback: Any, **kwargs: Any
    ) -> Any:
        kwargs["folder"].mkdir(parents=True)
        seen.append((kwargs["output"].path, kwargs["folder"]))
        return {"algorithm": script.ARMS[slug][0], "seed": seed}

    monkeypatch.setattr(script, "run", fake_run)

    def add_runs(path: Path, *args: Any, **kwargs: Any) -> str:
        return str(path)

    monkeypatch.setattr(script, "add_runs", add_runs)
    folders = tmp_path / "folders"
    argv = ["run_settings.py", "periodic-single", str(tmp_path / "out")]
    flags = ["--arms", "batch-mlp", "--seeds", "0,1", "--folders", str(folders)]
    monkeypatch.setattr(sys, "argv", [*argv, *flags])
    script.main()
    paths = [folders / "periodic-single" / "batch-mlp" / f"seed{n}" for n in (0, 1)]
    assert seen == [(path, path / "checkpoints") for path in paths]
    assert all((path / "checkpoints").exists() for path in paths)


@pytest.mark.parametrize("name", ["periodic-single", "linear-drift-steep"])
@pytest.mark.slow
def test_small_transformers_have_figures_of_their_own(name: str) -> None:
    """The small Transformers stay out of the setting's figures and are drawn
    beside the MLPs and the default batch Transformers (#180)."""
    pytest.importorskip("matplotlib")

    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        import draw_settings
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    result = committed(name)
    stems = []
    for stem, figure, _ in draw_settings.figures(name, result):
        stems.append(stem)
        if stem.endswith("-parameters"):
            # The parameters figure labels its bars on the axis, with no legend.
            draw_settings.plt.close(figure)
            continue
        names = {text.get_text() for text in figure.legends[0].get_texts()}
        small = {n for n in names if "small" in n and "TF" in n}
        if "small-tf" in stem:
            drawn = {r["algorithm"] for r in result["runs"]}
            assert small == {
                draw_settings.DRIFT_LABELS.get(n, n) if name != "periodic-single" else n
                for n in draw_settings.SMALL_TF
                if n in drawn
            }
            assert "TF" in names
            # Each arm has a color of its own.
            from matplotlib.lines import Line2D

            levels = ("Chance", "Bayes-optimal")
            colors = {
                h.get_color()
                for h in figure.legends[0].legend_handles
                if isinstance(h, Line2D) and h.get_label() not in levels
            }
            arms = [n for n in draw_settings.SMALL_TF_PEERS if n in drawn]
            assert len(colors) == len(arms)
        else:
            assert not small
        draw_settings.plt.close(figure)
    assert {f"{name}-small-tf-risk", f"{name}-small-tf-flops"} <= set(stems)


def test_small_rotary_transformer_runs_with_the_default_context(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RoPE-TF (small, context 64) records the small sizes and the default
    context of 64 on the periodic task with one sample per step (#180)."""
    pytest.importorskip("torch")
    from prolearn.nn import TorchTransformerClassifier

    seen: dict[str, Any] = {}

    def evaluate(model: Any, *a: Any, **k: Any) -> Any:
        seen["model"] = model
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    slug = "batch-transformer-small-rotary-context64"
    assert slug in script.SETTINGS["periodic-single"]["arms"]
    git: dict[str, Any] = {"sha": None, "dirty": None}
    setting = script.SETTINGS["periodic-single"]
    run = script.run(setting, slug, 0, git, device="cpu")
    assert run["algorithm"] == "RoPE-TF (small, context 64)"
    assert run["positions"] == "step"
    default = TorchTransformerClassifier().context_length
    expected = {**script.SMALL_TRANSFORMER, "context_length": default}
    assert default == 64
    for name, value in expected.items():
        assert run[name] == value
        assert getattr(seen["model"], name) == value
    # Only the context differs from RoPE-TF (small).
    small = script.SMALL_TRANSFORMER_SETTINGS["batch-transformer-small-rotary"]
    differs = {k for k in expected if expected[k] != small[k]}
    assert differs == {"context_length"}


@pytest.mark.slow
def test_small_rotary_transformer_predicts_past_a_full_context(
    script: ModuleType,
) -> None:
    """RoPE-TF (small, context 64) trains and predicts on a stream of 80
    steps, one sample each, so its context fills before the last checkpoint
    (#180)."""
    pytest.importorskip("torch")
    setting = {**script.SETTINGS["periodic-single"], "n_steps": 80, "horizon": 5}
    git: dict[str, Any] = {"sha": None, "dirty": None}
    slug = "batch-transformer-small-rotary-context64"
    run = script.run(setting, slug, 0, git, device="cpu")
    assert run["context_length"] == 64
    assert run["checkpoints"][-1] == 80
    risks = [r["prospective_risk"] for r in run["series"]]
    assert all(0 <= risk <= 1 for risk in risks)


@pytest.mark.slow
def test_drift_forecasters_sit_beside_the_online_and_monomial_mlps() -> None:
    """On drift, the forecaster figure draws every MLP arm the steep single
    setting runs, under the drift labels, each arm told apart by its color
    and line style."""
    pytest.importorskip("matplotlib")
    from matplotlib.lines import Line2D

    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        import draw_settings
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    steep = trimmed(draw_settings.shown_runs(ROOT, "linear-drift-steep"))
    mlp = next(r for r in steep["runs"] if r["algorithm"] == "MLP")
    # Stand-ins for the forecasters, which do not run on linear-drift-steep.
    stand_ins = [
        {**mlp, "algorithm": arm, "family": f"batch {arm}"}
        for arm in draw_settings.FORECASTERS
    ]
    result = {**steep, "runs": steep["runs"] + stand_ins}
    name = "linear-drift-steep-single"
    stems = []
    for stem, figure, _ in draw_settings.forecasters(name, result):
        stems.append(stem)
        handles = [
            h
            for h in figure.legends[0].legend_handles
            if isinstance(h, Line2D)
            and h.get_label() not in ("Chance", "Bayes-optimal")
        ]
        names = {h.get_label() for h in handles}
        if stem.endswith("-risk"):
            assert names == {
                draw_settings.DRIFT_LABELS.get(a, a)
                for a in draw_settings.DRIFT_FORECASTER_ARMS
            }
        looks = {(h.get_color(), h.get_linestyle(), h.get_marker()) for h in handles}
        assert len(looks) == len(handles)
        draw_settings.plt.close(figure)
    assert f"{name}-forecasters-risk" in stems


@pytest.mark.parametrize(
    ("name", "forecasters"),
    [
        ("periodic-poisson", False),
        ("periodic-single", True),
        ("linear-drift-steep", False),
    ],
)
@pytest.mark.slow
def test_context_learners_and_forecasters_have_figures_of_their_own(
    name: str, forecasters: bool
) -> None:
    """A setting's own figures hold no context learner or forecaster. On the
    context learners' settings, each mode's context learners are drawn
    beside its MLPs, each arm in a color of its own, and the forecasters
    beside the MLPs where they ran (#199)."""
    pytest.importorskip("matplotlib")
    from matplotlib.lines import Line2D

    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        import draw_settings
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    result = trimmed(draw_settings.shown_runs(ROOT, name))
    context = {r["algorithm"] for r in result["runs"]} - {
        r["algorithm"] for r in result["runs"] if draw_settings.in_setting_figures(r)
    }
    labels = {draw_settings.DRIFT_LABELS.get(a, a) for a in context} | context
    levels = ("Chance", "Bayes-optimal")
    stems = []
    for stem, figure, _ in draw_settings.figures(name, result):
        stems.append(stem)
        if stem.endswith("-parameters"):
            # The parameters figure labels its bars on the axis, with no legend.
            draw_settings.plt.close(figure)
            continue
        handles = [
            h
            for h in figure.legends[0].legend_handles
            if isinstance(h, Line2D) and h.get_label() not in levels
        ]
        names = {h.get_label() for h in handles}
        if stem.startswith((f"{name}-risk", f"{name}-flops")):
            assert not names & labels
        elif "-context-" in stem or "-forecasters-" in stem:
            if "-context-" in stem:
                mode = stem.split("-context-")[1].split("-")[0]
                arms = draw_settings.CONTEXT_ARMS[mode]
            else:
                arms = draw_settings.forecaster_arms(name)
            # Every arm the setting ran is drawn, and no other. A FLOPs
            # figure leaves out an arm that trains on nothing.
            ran = {
                r["algorithm"]
                for r in result["runs"]
                if r["algorithm"] in arms
                and (
                    stem.endswith("-risk")
                    or any(c["train_flops"]["value"] for c in r["series"])
                )
            }
            expected = {draw_settings.DRIFT_LABELS.get(a, a) for a in ran}
            if name not in draw_settings.DRIFT_SETTINGS:
                expected = ran
            assert names == expected
            assert {arms[0], draw_settings.DRIFT_LABELS.get(arms[0])} & names
            # A batch arm and its online arm share a color, and the line
            # style tells them apart. Arms that share both, such as the two
            # DeepARs, take markers.
            looks = {
                (h.get_color(), h.get_linestyle(), h.get_marker()) for h in handles
            }
            assert len(looks) == len(handles)
        draw_settings.plt.close(figure)
    drawn = name in draw_settings.CONTEXT_SETTINGS
    for mode in ("batch", "online"):
        assert (f"{name}-context-{mode}-risk" in stems) == drawn
        assert (f"{name}-context-{mode}-flops" in stems) == drawn
    assert (f"{name}-forecasters-risk" in stems) == forecasters
    if forecasters:
        assert {"DeepAR", "Chronos-2"} <= {r["algorithm"] for r in result["runs"]}


def test_the_small_deepar_arm_sets_its_lstm_sizes(script: ModuleType) -> None:
    """The small DeepAR arm runs on the switching task with one LSTM layer of
    24 units, and the default arm keeps neuralforecast's sizes. The weights
    these give are counted in the worker's environment, not here."""
    assert "batch-deepar-small" in script.SETTINGS["periodic-single"]["arms"]
    assert script.ARMS["batch-deepar-small"][1] == "DeepAR"
    small = script.DeepARClassifier().set_params(
        **script.SMALL_DEEPAR["batch-deepar-small"]
    )
    params = script.forecaster_params(small, "DeepAR")
    assert params["lstm_n_layers"] == 1
    assert params["lstm_hidden_size"] == 24
    default = script.forecaster_params(script.DeepARClassifier(), "DeepAR")
    assert default["lstm_n_layers"] == 2
    assert default["lstm_hidden_size"] == 128


def test_fourier_monomial_steps_1_and_2_are_the_two_bases(
    script: ModuleType,
) -> None:
    """Steps 1 and 2: the harmonic features of t, and monomials on the window
    from the first step seen to H past the last, as the one-basis arms."""
    t = np.arange(1, 101)
    features = script.HarmonicAheadFeatures(ahead=50).fit(t)
    assert features.polynomial_.window_ == (1.0, 150.0)
    grid = np.arange(1, 151)
    out = features.transform(grid)
    assert out.shape == (150, 54)
    harmonic = script.SinusoidalTimeFeatures().fit().transform(grid)
    monomial = script.AheadTimeFeatures(ahead=50).fit(t).transform(grid)
    assert np.allclose(out[:, :50] * np.sqrt(50), harmonic)
    assert np.allclose(out[:, 50:] * np.sqrt(4), monomial)


def test_fourier_monomial_step_3_balances_the_two_sets(script: ModuleType) -> None:
    """Step 3: each set's squared row norm is its mean square per column, so
    neither set outweighs the other by its width."""
    t = np.arange(1, 501)
    out = script.HarmonicAheadFeatures(ahead=50).fit(t).transform(t)
    harmonic, monomial = out[:, :50], out[:, 50:]
    # sin² + cos² = 1 for each of 25 frequencies: 25 / 50 per row.
    assert np.allclose((harmonic**2).sum(axis=1), 0.5)
    # Every monomial lies in [-1, 1], so its scaled row norm is at most 1.
    assert ((monomial**2).sum(axis=1) <= 1.0 + 1e-12).all()
    with pytest.raises(RuntimeError, match="call fit"):
        script.HarmonicAheadFeatures().transform(t)


def test_fourier_monomial_step_4_fits_pro_mlp_on_both(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Step 4: the arm wraps the MLP in the combined features on both
    settings, skips checkpoint 0 as the polynomial arms do, and records its
    feature settings."""
    seen: list[Any] = []

    def evaluate(learner: Any, *a: Any, **k: Any) -> Any:
        seen.append(learner)
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    slug = "batch-mlp-fourier-monomial-ahead"
    git: dict[str, Any] = {"sha": None, "dirty": None}
    for name in ("periodic-poisson", "linear-drift-steep"):
        setting = script.SETTINGS[name]
        assert slug in setting["arms"]
        run_ = script.run(setting, slug, 0, git)
        assert isinstance(seen[-1].time_features, script.HarmonicAheadFeatures)
        assert seen[-1].time_features.ahead == setting["horizon"]
        assert run_["algorithm"] == "Pro-MLP (Fourier + monomial)"
        assert run_["time_features"] == "harmonic-polynomial"
        assert run_["time_feature_params"]["ahead"] == setting["horizon"]
        assert run_["checkpoints"] == script.checkpoints(setting)[1:]


def test_last_only_scores_the_last_checkpoint_alone(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--last-only keeps t = T and its futures, the same as a full run's."""
    seen: list[Any] = []

    def evaluate(
        learner: Any, X: Any, y: Any, t: Any, futures: Any, *a: Any, **k: Any
    ) -> Any:
        seen.append(futures)
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    setting = script.SETTINGS["linear-drift-steep"]
    git: dict[str, Any] = {"sha": None, "dirty": None}
    slug = "batch-mlp-fourier-monomial-ahead"
    full = script.run(setting, slug, 0, git)
    last = script.run(setting, slug, 0, git, last_only=True)
    assert last["checkpoints"] == [setting["n_steps"]] == full["checkpoints"][-1:]
    ours, theirs = seen[1], seen[0]
    keep = theirs["checkpoint"] == setting["n_steps"]
    assert keep.any()
    for key in ours:
        assert np.array_equal(ours[key], theirs[key][keep])


@pytest.mark.slow
def test_fourier_monomial_step_4_fits_on_54_time_columns(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unmocked fit: the arm's MLP trains on x and 54 time-feature columns,
    50 harmonic and 4 monomial."""
    seen: list[Any] = []

    def evaluate(learner: Any, *a: Any, **k: Any) -> Any:
        seen.append(learner)
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    setting = script.SETTINGS["linear-drift-steep"]
    git: dict[str, Any] = {"sha": None, "dirty": None}
    script.run(setting, "batch-mlp-fourier-monomial-ahead", 0, git)
    (learner,) = seen
    rng = np.random.default_rng(0)
    t = np.repeat(np.arange(1, 21), 3)
    X = rng.normal(size=(t.size, 1))
    y = (X[:, 0] > 0).astype(int)
    learner.fit(X, y, t=t)
    assert learner.estimator_.n_time_features_ == 54
    assert learner.time_features_.polynomial_.window_ == (1.0, 70.0)
    assert learner.predict(X[:3], t=np.full(3, 70)).shape == (3,)


def test_xor_trunk_stream_has_one_sample_of_d_inputs_per_step(
    script: ModuleType,
) -> None:
    """XOR Trunk holds one 51-dimensional sample per step, and each future
    from t = T holds H fresh samples."""
    setting = script.SETTINGS["xor-trunk"]
    X, _, t, futures = script.split_stream(setting, seed=0)
    assert X.shape == (500, 51)
    np.testing.assert_array_equal(t, np.arange(1, 501))
    last = futures["checkpoint"] == 500
    assert futures["X"].shape[1] == 51
    assert last.sum() == script.N_FUTURES * setting["horizon"]


@pytest.mark.parametrize(
    ("slug", "expected"),
    [
        (
            "batch-mlp-adagrad-0.03",
            {
                "solver": "adagrad",
                "learning_rate_init": 0.03,
                "n_iter_no_change": 30,
                "early_stopping": "prospective",
            },
        ),
        (
            "batch-transformer-small-muon-1",
            {
                "learning_rate_scale": 1.0,
                "n_iter_no_change": 30,
                "context_length": 64,
                "d_model": 16,
                "positions": "index",
            },
        ),
    ],
)
def test_xor_trunk_arms_run_their_recipes(
    script: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    slug: str,
    expected: dict[str, Any],
) -> None:
    """Each XOR Trunk arm trains with its optimizer, rate and the setting's
    patience, and records them."""
    pytest.importorskip("torch")
    seen: dict[str, Any] = {}

    def evaluate(model: Any, *a: Any, **k: Any) -> Any:
        seen["model"] = getattr(model, "estimator", model)
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    git: dict[str, Any] = {"sha": None, "dirty": None}
    run = script.run(script.SETTINGS["xor-trunk"], slug, 0, git, device="cpu")
    for name, value in expected.items():
        assert run[name] == value, name
        assert getattr(seen["model"], name) == value, name


def test_only_settings_with_patience_change_it(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A setting without its own patience keeps each learner's default."""
    pytest.importorskip("torch")

    def evaluate(*a: Any, **k: Any) -> Any:
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    git: dict[str, Any] = {"sha": None, "dirty": None}
    run = script.run(script.SETTINGS["periodic-single"], "batch-mlp", 0, git)
    assert run["n_iter_no_change"] == script.TorchMLPClassifier().n_iter_no_change
    assert run["solver"] == "sgd"


def test_xor_trunk_file_holds_its_bayes_risk(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A setting with a Bayes risk writes it as the file's Bayes level, and
    the others keep 0."""
    written: dict[str, Any] = {}

    def add_runs(path: Path, runs: Any, new: Any, **kwargs: Any) -> str:
        written[new["setting"]["name"]] = new
        return str(path)

    def fake_run(setting: Any, slug: str, seed: int, *a: Any, **k: Any) -> Any:
        return {"seed": seed}

    monkeypatch.setattr(script, "run", fake_run)
    monkeypatch.setattr(script, "add_runs", add_runs)
    for name in ("xor-trunk", "periodic-single"):
        argv = ["run_settings.py", name, str(tmp_path), "--arms", "batch-mlp"]
        if name == "xor-trunk":
            argv[-1] = "batch-mlp-adagrad-0.03"
        monkeypatch.setattr(sys, "argv", [*argv, "--seeds", "0"])
        script.main()
    assert written["xor-trunk"]["reference"]["bayes"] == {"value": 0.1304}
    assert written["periodic-single"]["reference"]["bayes"] == {"value": 0.0}
    params = written["xor-trunk"]["setting"]["params"]
    assert params["n_features"] == 51
    assert params["rotation_state"] == 999


def test_small_gru_on_xor_trunk_has_about_the_mlps_parameters(
    script: ModuleType,
) -> None:
    """At 51 inputs and a horizon of 200, the small GRU is within 20% of
    Pro-MLP's 2,786 parameters (#281 Q11)."""
    pytest.importorskip("torch")
    X, y, t = script.make_xor_trunk(80, random_state=0)
    model = script.TorchGRUClassifier(
        **script.SMALL_GRU,
        weights=script.UniformWeights(200),
        max_iter=1,
        random_state=0,
    ).fit(X, y, t=t)
    assert abs(model.parameters_ - 2786) / 2786 < 0.2


@pytest.mark.parametrize(
    ("slug", "expected"),
    [
        (
            "batch-gbt-0.03-127leaves",
            {
                "learning_rate": 0.03,
                "max_leaf_nodes": 127,
                "max_iter": 1000,
                "n_iter_no_change": 30,
                "early_stopping": "prospective",
            },
        ),
        (
            "batch-gru-small-sgd-0.3",
            {
                "solver": "sgd",
                "learning_rate": 0.3,
                "weight_decay": 1e-5,
                "hidden_size": 8,
                "head_width": 8,
                "offset_width": 4,
                "context_length": 64,
                "n_iter_no_change": 30,
            },
        ),
    ],
)
def test_xor_trunk_grid_arms_run_their_cells(
    script: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    slug: str,
    expected: dict[str, Any],
) -> None:
    """Each grid arm trains with its cell's settings and the setting's
    patience, and records them."""
    pytest.importorskip("torch")
    seen: dict[str, Any] = {}

    def evaluate(model: Any, *a: Any, **k: Any) -> Any:
        seen["model"] = getattr(model, "estimator", model)
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    git: dict[str, Any] = {"sha": None, "dirty": None}
    run = script.run(script.SETTINGS["xor-trunk"], slug, 0, git, device="cpu")
    for name, value in expected.items():
        assert getattr(seen["model"], name) == value, name
        assert run[name] == value, name


def test_xor_trunk_grids_are_complete(script: ModuleType) -> None:
    """The trees run 5 rates by 3 leaf counts, and the GRU 3 solvers by 5
    rates, every cell an arm of the setting."""
    arms = script.SETTINGS["xor-trunk"]["arms"]
    trees = {
        (
            script.ARM_OPTIONS[a]["learning_rate"],
            script.ARM_OPTIONS[a]["max_leaf_nodes"],
        )
        for a in arms
        if script.ARMS[a][1] == "GBT"
    }
    assert len(trees) == 15
    grus = {
        (script.ARM_OPTIONS[a]["solver"], script.ARM_OPTIONS[a]["learning_rate"])
        for a in arms
        if script.ARMS[a][1] == "GRU"
    }
    assert len(grus) == 15
    assert len({script.ARMS[a][0] for a in arms}) == len(arms)

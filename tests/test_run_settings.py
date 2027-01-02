"""Tests for the experiment scripts that run the settings."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_run_folders_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear the variable that puts run folders outside the repo.

    A machine that sets them for its real runs would otherwise hand them to
    the faked runs here. A test that needs one sets it itself.
    """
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


def test_arms_run_only_the_named_arms_each_in_its_folder(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With --arms, only the named arms run, each in its own run folder, whose
    header records one sample per step for periodic-single and whose config
    holds the environment."""
    outputs: list[Any] = []

    def fake_run(setting: Any, slug: str, seed: int, git: Any, **kwargs: Any) -> Any:
        outputs.append(kwargs["output"])
        return {"algorithm": script.ARMS[slug][0], "seed": seed}

    monkeypatch.setattr(script, "run", fake_run)
    monkeypatch.setattr(script, "SEEDS", range(2))
    argv = ["run_settings.py", "periodic-single", "--folders", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*argv, "--arms", "batch-mlp,online-mlp"])
    script.main()
    assert [(o.slug, o.seed) for o in outputs] == [
        ("batch-mlp", 0),
        ("batch-mlp", 1),
        ("online-mlp", 0),
        ("online-mlp", 1),
    ]
    assert outputs[0].path == tmp_path / "periodic-single" / "batch-mlp" / "seed0"
    header = outputs[0].header
    assert header["setting"]["name"] == "periodic-single"
    assert header["setting"]["params"] == {
        "n_steps": 500,
        "period": 10,
        "samples_per_step": 1,
    }
    assert "environment" not in header["resources"]
    assert all(o.extra["environment"] for o in outputs)


def run_adding(
    script: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *flags: str,
) -> dict[str, Any]:
    """Run main on periodic-single with the given flags and every arm faked.

    Returns the planned runs as ``plan``.
    """
    written: dict[str, Any] = {"plan": []}

    def fake_run(setting: Any, slug: str, seed: int, git: Any, **kwargs: Any) -> Any:
        written["plan"].append((slug, seed))
        return {"algorithm": script.ARMS[slug][0], "seed": seed}

    monkeypatch.setattr(script, "run", fake_run)
    monkeypatch.setattr(script, "SEEDS", range(3))
    argv = ["run_settings.py", "periodic-single", "--folders", str(tmp_path), *flags]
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
    assert script.WEIGHTS_LICENSES["Gemma"] == "Apache-2.0"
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

    def network_device(choice: str) -> str:
        return picked

    def hardware(device: str) -> dict[str, str]:
        return {"gpu": f"GPU on {device}"}

    def nvidia_gpu() -> str:
        return "NVIDIA L40S"

    monkeypatch.setattr(script, "network_device", network_device)
    monkeypatch.setattr(script, "hardware", hardware)
    monkeypatch.setattr(script, "nvidia_gpu", nvidia_gpu)
    # Every arm, by what it runs: Qwen on the driver's GPU, a network of a
    # kind in GPU_KINDS on the device torch picks, and the rest on the CPU.
    for slug, (algorithm, kind, _, _) in script.ARMS.items():
        expected = (
            "NVIDIA L40S"
            if algorithm in ("Qwen", "Gemma")
            else "GPU on cuda"
            if kind in script.GPU_KINDS
            else None
        )
        assert script.job_gpu([slug], "auto") == expected, slug
    # A job that mixes a Transformer with other arms names its GPU.
    assert script.job_gpu(["batch-gbt", "batch-transformer"], "auto") == "GPU on cuda"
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


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--seeds", "3"], "seeds not in periodic-single: 3"),
        (["--seeds", "a"], "--seeds takes whole numbers"),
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
    """Seeds outside the setting's, and an arm or seed named twice, stop the
    script."""
    with pytest.raises(SystemExit):
        run_adding(script, monkeypatch, tmp_path, *flags)
    assert message in capsys.readouterr().err


def test_every_setting_checkpoints_every_tenth_of_t(script: ModuleType) -> None:
    """Each prediction setting is scored at 0, T/10, ..., T: 11 checkpoints."""
    for setting in script.SETTINGS.values():
        if "environment" in setting:
            continue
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
        def partial_fit(
            self, X: Any, y: Any, *, phi: Any, classes: Any, steps: Any
        ) -> None:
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

    It runs the MLP arms and RoPE-Transformer of the slope-0.1 setting it replaced,
    plus the online arms with the window fit H ahead in both bases, three more
    Transformers (Transformer, Pro-Transformer and Pro-Transformer with that
    window), the trees, online Transformers and GRUs of the periodic settings,
    the online Transformer with the window fit H ahead, the four small
    Transformers, and Qwen.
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
    assert run["algorithm"] == "Pro-Transformer"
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
    """Pro-Transformer (monomial) has no window at step 0, and hands the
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
    assert run["algorithm"] == "Pro-Transformer (large, monomial)"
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
    assert script.network_device() in ("cpu", "cuda", "mps")
    assert script.network_device("cpu") == "cpu"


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


def test_late_risk_averages_the_last_quarter() -> None:
    """A swing at the last checkpoint is averaged with the rest of the last
    quarter, and checkpoints before it are left out."""
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        import draw_pages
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
    assert draw_pages.late_risk({"series": series}) == pytest.approx(0.2)
    empty = [{"t": 0, "prospective_risk": 0.1}, {"t": 100, "prospective_risk": None}]
    assert draw_pages.late_risk({"series": empty}) is None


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


@pytest.mark.parametrize("from_env", [True, False])
def test_main_without_folders_writes_under_the_default(
    script: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    from_env: bool,
) -> None:
    """Without --folders, the runs go under $PROLEARN_RUNS, or the repo's
    gitignored checkpoints/folders/ when it is not set."""
    seen: list[Path] = []

    def fake_run(setting: Any, slug: str, seed: int, git: Any, **kwargs: Any) -> Any:
        kwargs["folder"].mkdir(parents=True)
        seen.append(kwargs["output"].path)
        return {"algorithm": script.ARMS[slug][0], "seed": seed}

    monkeypatch.setattr(script, "run", fake_run)
    root = tmp_path / "default"
    if from_env:
        monkeypatch.setenv("PROLEARN_RUNS", str(root))
    else:
        monkeypatch.setattr(script, "FOLDERS", root)
    argv = ["run_settings.py", "periodic-single", "--arms", "batch-mlp"]
    monkeypatch.setattr(sys, "argv", [*argv, "--seeds", "0,1"])
    script.main()
    paths = [root / "periodic-single" / "batch-mlp" / f"seed{n}" for n in (0, 1)]
    assert seen == paths
    assert all((path / "checkpoints").exists() for path in paths)


def test_main_with_folders_saves_in_each_run_folder_and_keeps_it(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With --folders, each run writes <setting>/<arm>/seed<N>/ there, saves
    its checkpoints in that folder's checkpoints/, and keeps them."""
    seen: list[tuple[Path, Path]] = []

    def fake_run(setting: Any, slug: str, seed: int, git: Any, **kwargs: Any) -> Any:
        kwargs["folder"].mkdir(parents=True)
        seen.append((kwargs["output"].path, kwargs["folder"]))
        return {"algorithm": script.ARMS[slug][0], "seed": seed}

    monkeypatch.setattr(script, "run", fake_run)
    folders = tmp_path / "folders"
    argv = ["run_settings.py", "periodic-single"]
    flags = ["--arms", "batch-mlp", "--seeds", "0,1", "--folders", str(folders)]
    monkeypatch.setattr(sys, "argv", [*argv, *flags])
    script.main()
    paths = [folders / "periodic-single" / "batch-mlp" / f"seed{n}" for n in (0, 1)]
    assert seen == [(path, path / "checkpoints") for path in paths]
    assert all((path / "checkpoints").exists() for path in paths)


def test_small_rotary_transformer_runs_with_the_default_context(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RoPE-Transformer (context 64) records the small sizes and the default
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
    assert run["algorithm"] == "RoPE-Transformer (context 64)"
    assert run["positions"] == "step"
    default = TorchTransformerClassifier().context_length
    expected = {**script.SMALL_TRANSFORMER, "context_length": default}
    assert default == 64
    for name, value in expected.items():
        assert run[name] == value
        assert getattr(seen["model"], name) == value
    # Only the context differs from RoPE-Transformer.
    small = script.SMALL_TRANSFORMER_SETTINGS["batch-transformer-small-rotary"]
    differs = {k for k in expected if expected[k] != small[k]}
    assert differs == {"context_length"}


@pytest.mark.slow
def test_small_rotary_transformer_predicts_past_a_full_context(
    script: ModuleType,
) -> None:
    """RoPE-Transformer (context 64) trains and predicts on a stream of 80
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

    def fake_run(setting: Any, slug: str, seed: int, *a: Any, **k: Any) -> Any:
        header = k["output"].header
        written[header["setting"]["name"]] = header
        return {"seed": seed}

    monkeypatch.setattr(script, "run", fake_run)
    for name in ("xor-trunk", "periodic-single"):
        argv = ["run_settings.py", name, "--folders", str(tmp_path)]
        argv += ["--arms", "batch-mlp"]
        if name == "xor-trunk":
            argv[-1] = "batch-mlp-adagrad-0.03"
        monkeypatch.setattr(sys, "argv", [*argv, "--seeds", "0"])
        script.main()
    assert written["xor-trunk"]["reference"]["bayes"] == {"value": 0.130049}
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


def test_xor_trunk_grid_cells_keep_their_recipes(script: ModuleType) -> None:
    """The grids built by comprehension hold the 30 cells once written out
    one by one: these slugs, with these corner cells' recipes."""
    options = script.ARM_OPTIONS
    trees = {s for s in options if s.startswith("batch-gbt-") and "leaves" in s}
    assert trees == {
        f"batch-gbt-{rate}-{leaves}leaves"
        for rate in ("0.01", "0.03", "0.1", "0.3", "1")
        for leaves in ("7", "31", "127")
    }
    assert options["batch-gbt-0.01-7leaves"] == {
        "learning_rate": 0.01,
        "max_leaf_nodes": 7,
        "max_iter": 1000,
    }
    assert options["batch-gbt-1-127leaves"] == {
        "learning_rate": 1,
        "max_leaf_nodes": 127,
        "max_iter": 1000,
    }
    grus = {s for s in options if s.startswith("batch-gru-small-")}
    assert grus == {
        "batch-gru-small-sgd-0.01", "batch-gru-small-sgd-0.03",
        "batch-gru-small-sgd-0.1", "batch-gru-small-sgd-0.3",
        "batch-gru-small-sgd-1", "batch-gru-small-adagrad-0.003",
        "batch-gru-small-adagrad-0.01", "batch-gru-small-adagrad-0.03",
        "batch-gru-small-adagrad-0.1", "batch-gru-small-adagrad-0.3",
        "batch-gru-small-adamw-0.0001", "batch-gru-small-adamw-0.0003",
        "batch-gru-small-adamw-0.001", "batch-gru-small-adamw-0.003",
        "batch-gru-small-adamw-0.01",
    }  # fmt: skip
    small = {
        "hidden_size": 8,
        "num_layers": 1,
        "offset_width": 4,
        "head_width": 8,
        "context_length": 64,
    }
    assert options["batch-gru-small-sgd-1"] == {
        **small,
        "solver": "sgd",
        "learning_rate": 1,
        "weight_decay": 1e-5,
    }
    assert options["batch-gru-small-adamw-0.0001"] == {
        **small,
        "solver": "adamw",
        "learning_rate": 0.0001,
        "weight_decay": 1e-5,
    }
    assert options["batch-gru-tuned"] == {
        **small,
        "solver": "adagrad",
        "learning_rate": 0.3,
        "weight_decay": 0.03,
        "n_iter_no_change": 10,
        "min_iter": 5,
    }
    assert options["batch-mlp-tuned"] is options["batch-mlp-tuned-harmonic"]


def test_each_mlp_and_tree_arm_stops_as_before(script: ModuleType) -> None:
    """Every MLP and tree arm stops early as the table the rule replaced said:
    these five on random draws, the three 500-epoch arms not at all, and the
    rest on the latest data."""
    classical = {"batch-mlp", "online-mlp", "batch-gbt", "batch-mlp-tuned"}
    classical |= {"batch-gbt-tuned"}
    never = {
        "batch-mlp-long-harmonic",
        "batch-mlp-long-monomial-ahead",
        "batch-mlp-long-fourier-monomial-ahead",
    }
    arms = [
        s
        for s, arm in script.ARMS.items()
        if arm[1] in ("MLP", "GBT") and s not in script.SETTING_ARMS["foraging"]
    ]
    assert len(arms) == 35
    for slug in arms:
        recipe = {
            "early_stopping": script.early_stopping(slug),
            **script.ARM_OPTIONS.get(slug, {}),
        }
        expected = (
            "classical"
            if slug in classical
            else False
            if slug in never
            else "prospective"
        )
        assert recipe["early_stopping"] == expected, slug


def test_only_the_online_mlp_counts_its_buffer_in_steps(script: ModuleType) -> None:
    """The online MLP records a buffer of 8 steps, the forest one of 1 sample,
    and the context agents one in samples."""
    mlp = script.mlp_params(script.TorchMLPClassifier(), "online")
    arf = script.arf_params(script.ARFClassifier())
    context = script.context_params(
        script.TorchTransformerClassifier(
            weights=script.UniformWeights(5), context_length=8, n_queries=4
        ),
        "online",
        5,
    )
    buffers = [(p["buffer_size"], p["buffer_unit"]) for p in (mlp, arf, context)]
    assert buffers == [(8, "steps"), (1, "samples"), (17, "samples")]


@pytest.mark.slow
def test_a_500_epoch_arm_runs_with_no_early_stopping(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recipe's own early stopping reaches the MLP once, in place of the
    rule's."""
    pytest.importorskip("torch")

    def evaluate(*a: Any, **k: Any) -> Any:
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    git: dict[str, Any] = {"sha": None, "dirty": None}
    setting = script.SETTINGS["periodic-drift"]
    run = script.run(setting, "batch-mlp-long-harmonic", 0, git)
    assert run["early_stopping"] is False


@pytest.mark.slow
def test_only_the_online_mlps_stop_by_the_cross_entropy(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The online MLPs are built with, and record, the cross-entropy as their
    held-out loss, and the batch MLPs the 0-1 loss."""
    pytest.importorskip("torch")
    built: list[str] = []

    def evaluate(learner: Any, *a: Any, **k: Any) -> Any:
        built.append(learner.estimator.validation_loss)
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    git: dict[str, Any] = {"sha": None, "dirty": None}
    setting = script.SETTINGS["periodic-poisson"]
    arms = ("online-mlp-harmonic", "online-mlp", "batch-mlp-harmonic", "batch-mlp")
    runs = [script.run(setting, arm, 0, git)["validation_loss"] for arm in arms]
    assert runs == built == ["log_loss"] * 2 + ["zero_one_loss"] * 2


def test_regression_runs_record_their_loss_and_levels(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Both arms of the regression setting train the regressor at the step
    size 0.1, and the whole run is a valid result of the squared error."""
    from result_folders import read_runs

    from prolearn.nn import TorchMLPRegressor
    from prolearn.results import _validate

    setting = {**script.SETTINGS["periodic-regression"], "n_steps": 10}
    monkeypatch.setitem(script.SETTINGS, "periodic-regression", setting)
    setting["horizon"] = 4
    monkeypatch.setattr(
        script, "TorchMLPRegressor", partial(TorchMLPRegressor, max_iter=1)
    )
    argv = ["run_settings.py", "periodic-regression", "--seeds", "0"]
    monkeypatch.setattr(sys, "argv", [*argv, "--folders", str(tmp_path / "results")])
    script.main()
    result = read_runs(tmp_path, "periodic-regression")
    _validate(result)
    assert result["setting"]["loss"] == "squared_error"
    assert result["reference"] == {"bayes": {"value": 0.01}, "chance": {"value": 1.0}}
    runs = {run["algorithm"]: run for run in result["runs"]}
    assert set(runs) == {"Pro-MLP", "MLP"}
    for run in runs.values():
        assert run["learning_rate_init"] == 0.1
        assert run["validation_loss"] == "squared_error"
        assert run["solver"] == "sgd"
    assert runs["Pro-MLP"]["early_stopping"] == "prospective"
    assert runs["MLP"]["early_stopping"] == "classical"


def test_a_regression_setting_takes_only_the_batch_mlp(script: ModuleType) -> None:
    """An arm with no regressor is refused, not run as a classifier."""
    setting = script.SETTINGS["periodic-regression"]
    for slug in ("batch-gbt", "online-mlp"):
        with pytest.raises(ValueError, match="no regressor"):
            script.run(setting, slug, 0, {})


def test_regression_levels_match_the_stream(script: ModuleType) -> None:
    """The setting's levels follow from its slope and noise."""
    setting = script.SETTINGS["periodic-regression"]
    slope, noise = setting["params"]["slope"], setting["params"]["noise"]
    assert setting["bayes"] == pytest.approx(noise**2)
    assert setting["chance"] == pytest.approx(7 / 3 * slope**2 + noise**2, abs=1e-3)


def test_setting_arms_match_the_settings(script: ModuleType) -> None:
    """``arms.py`` names the same settings as ``SETTINGS``, and every arm it
    lists, or runs only when named, is defined in ``ARMS``."""
    import arms

    assert set(arms.SETTING_ARMS) == set(script.SETTINGS)
    for name, listed in arms.SETTING_ARMS.items():
        assert set(listed) <= set(arms.ARMS), name
        assert len(set(listed)) == len(listed), name
        assert script.SETTINGS[name]["arms"] is listed
    assert arms.NAMED_ONLY.issubset(arms.ARMS)


def test_arms_imports_only_the_standard_library() -> None:
    """The maintainer's run tools load ``arms.py`` by its path, with none of
    prolearn's dependencies installed, so it may import only the standard
    library."""
    import ast

    tree = ast.parse((ROOT / "experiments" / "arms.py").read_text())
    imported = {
        (node.module or "").split(".")[0]
        if isinstance(node, ast.ImportFrom)
        else alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in node.names
    }
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}


@pytest.mark.slow
@pytest.mark.parametrize("slug", ["batch-gru-step", "batch-transformer-rope"])
def test_typical_gru_and_tf_take_their_recipes(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, slug: str
) -> None:
    """The typical GRU and Transformer on periodic-single are built with every option
    of their recipes, record each one, and read no time features. The GRU has no
    early stopping. The Transformer stops on the error over the latest steps,
    with the tuned Pro-MLP's patience."""
    pytest.importorskip("torch")
    seen: dict[str, Any] = {}

    def evaluate(model: Any, *a: Any, **k: Any) -> Any:
        seen["model"] = getattr(model, "estimator", model)
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    git: dict[str, Any] = {"sha": None, "dirty": None}
    setting = script.SETTINGS["periodic-single"]
    assert slug in setting["arms"]
    run = script.run(setting, slug, 0, git, device="cpu")
    model = seen["model"]
    for name, value in script.ARM_OPTIONS[slug].items():
        assert getattr(model, name) == value, name
        assert run[name] == value, name
    assert model.time_features is None
    assert run["time_features"] == script.ARMS[slug][3]
    assert run["max_iter"] == 100
    if slug == "batch-gru-step":
        assert model.early_stopping is False
        assert run["early_stopping"] is False
        return
    assert model.early_stopping is True
    stopping = ("early_stopping", "validation_loss", "validation_fraction")
    assert [run[name] for name in stopping] == ["prospective", "zero_one_loss", 0.2]
    for name in ("n_iter_no_change", "min_iter"):
        assert run[name] == script.ARM_OPTIONS["batch-mlp-tuned-harmonic"][name], name


@pytest.mark.slow
@pytest.mark.parametrize("slug", ["batch-gru-step", "batch-transformer-rope"])
def test_typical_gru_and_tf_train_by_their_stopping_rules(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, slug: str
) -> None:
    """Built as their runs build them, the typical GRU trains every one of its epochs,
    and the typical Transformer stops once the held-out error stalls for its
    patience, then refits for the best count."""
    pytest.importorskip("torch")
    seen: dict[str, Any] = {}

    def evaluate(model: Any, *a: Any, **k: Any) -> Any:
        seen["model"] = getattr(model, "estimator", model)
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    git: dict[str, Any] = {"sha": None, "dirty": None}
    script.run(script.SETTINGS["periodic-single"], slug, 0, git, device="cpu")
    model = seen["model"]
    # A short context keeps the fit fast. The epochs come from the recipe.
    model.context_length = 4
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 2, (12, 1)) * rng.choice([-1, 1], (12, 1))
    y = (X[:, 0] > 0).astype(int)
    epoch = model._epoch
    lasts: list[int] = []

    def counted(*args: Any) -> Any:
        lasts.append(args[3])
        return epoch(*args)

    # A held-out error that never improves, so the first epoch allowed is best.
    def constant(*args: Any) -> np.ndarray:
        return np.ones(args[-1].size)

    monkeypatch.setattr(model, "_epoch", counted)
    monkeypatch.setattr(model, "_held_out_losses", constant)
    model.fit(X, y, t=np.arange(1, 13))
    if slug == "batch-gru-step":
        assert lasts == [12] * script.ARM_OPTIONS[slug]["max_iter"]
        return
    least, patience = model.min_iter, model.n_iter_no_change
    assert model.n_iter_ == least
    # The search sees steps 1 to 9 of 12, and the refit sees all 12.
    assert lasts == [9] * (least + patience) + [12] * least


def test_hierarchical_markov_setting(script: ModuleType) -> None:
    """The hierarchical Markov setting runs Pro-MLP and MLP at the tuned
    recipe on the paper's process, with one sample per step."""
    from prolearn.datasets import make_hierarchical_markov

    setting = script.SETTINGS["hierarchical-markov"]
    assert setting["generator"] is make_hierarchical_markov
    assert setting["params"] == {"period": 20}
    assert setting["arms"] == ["batch-mlp-tuned-harmonic", "batch-mlp-tuned"]
    assert (setting["n_steps"], setting["samples_per_step"]) == (500, 1)
    assert setting["horizon"] == 200
    assert setting.get("bayes", 0.0) == 0.0


def test_hierarchical_markov_futures_follow_the_stream(script: ModuleType) -> None:
    """Future 0 is the stream's own next H steps from each checkpoint."""
    setting = script.SETTINGS["hierarchical-markov"]
    X, _, t, futures = script.split_stream(setting, 0)
    assert X.shape == (500, 2)
    np.testing.assert_array_equal(t, np.arange(1, 501))
    n_steps, horizon = setting["n_steps"], setting["horizon"]
    full_X, full_y, full_t = setting["generator"](
        n_steps + horizon, **setting["params"], random_state=0
    )
    for checkpoint in script.checkpoints(setting):
        own = (futures["future"] == 0) & (futures["checkpoint"] == checkpoint)
        rows = slice(checkpoint, checkpoint + horizon)
        np.testing.assert_array_equal(futures["X"][own], full_X[rows])
        np.testing.assert_array_equal(futures["y"][own], full_y[rows])
        np.testing.assert_array_equal(futures["t"][own], full_t[rows])
    assert futures["X"].shape[1] == 2


TRAIN = """
import argparse, json, os, pathlib
parser = argparse.ArgumentParser()
for name in ("seed", "n-steps", "n-warm-up", "horizon", "checkpoints", "out"):
    parser.add_argument(f"--{name}")
args = parser.parse_args()
"""


WRITE = """
here = pathlib.Path(__file__).parents[2]
readings, resources = json.loads((here / "given.json").read_text())
score = {"prospective_risk": -1.2, "instantaneous_risk": None}
score["prospective_regret"] = 1.1
steps = [int(t) for t in args.checkpoints.split(",")]
series = [{"t": t, **score, **readings} for t in steps]
out = {"run": {"positions": [1]}, "series": series, "resources": resources}
CHANGE
pathlib.Path(args.out).write_text(json.dumps(out))
"""


def fake_control_arm(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, body: str
) -> Path:
    """Run ``body`` as DQN's ``train.py``, with this Python in place of uv's."""
    from prolearn.resources import ResourceMeter

    folder = tmp_path / "baselines" / "dqn"
    folder.mkdir(parents=True)
    (folder / "train.py").write_text(TRAIN + body)
    (folder / "uv.lock").write_text("dqn lock")
    with ResourceMeter() as meter:
        readings, resources = meter.snapshot(), meter.resources()
    resources["versions"]["stable-baselines3"] = "2.9.2"
    (tmp_path / "given.json").write_text(json.dumps([readings, resources]))
    monkeypatch.setattr(script, "BASELINES", folder.parent)
    real = script.subprocess.run

    def run(command: list[str], **kwargs: Any) -> Any:
        if command[0] == "uv":
            assert "UV_PROJECT_ENVIRONMENT" not in kwargs["env"]
            command = [sys.executable, *command[command.index("python") + 1 :]]
        return real(command, **kwargs)

    monkeypatch.setattr(script.subprocess, "run", run)
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "elsewhere")
    argv = ["run_settings.py", "foraging", "--arms", "dqn", "--seeds", "0"]
    monkeypatch.setattr(sys, "argv", [*argv, "--folders", str(tmp_path / "results")])
    return tmp_path / "results" / "foraging" / "dqn" / "seed0"


def test_a_control_run_is_a_valid_result(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A control arm runs in its own process, its folder is a valid result of
    the cost, with the process's resources and its lock file's hash, and a
    mark of an earlier failure is gone."""
    from result_folders import finished, read_runs

    from prolearn.results import _validate

    folder = fake_control_arm(
        script, monkeypatch, tmp_path, WRITE.replace("CHANGE", "")
    )
    (folder / "failed.json").parent.mkdir(parents=True)
    (folder / "failed.json").write_text("{}")
    script.main()
    assert finished(folder)
    lock = json.loads((folder / "config.json").read_text())["environment"]
    assert lock["uv_lock_sha256"] == hashlib.sha256(b"dqn lock").hexdigest()
    result = read_runs(tmp_path, "foraging")
    _validate(result)
    assert result["setting"]["loss"] == "cost"
    assert result["resources"]["versions"]["stable-baselines3"] == "2.9.2"
    (one,) = result["runs"]
    assert one["algorithm"] == "DQN"
    assert one["checkpoints"] == list(range(10, 1001, 10))
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--last-only"])
    script.main()
    (one,) = read_runs(tmp_path, "foraging")["runs"]
    assert one["checkpoints"] == [1000]


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ("raise SystemExit(3)", subprocess.CalledProcessError),
        (WRITE.replace("CHANGE", "del out['resources']"), KeyError),
        (WRITE.replace("CHANGE", "del series[-1]"), ValueError),
        (
            WRITE.replace(
                "CHANGE", "del series[:-1]; out['run']['checkpoints'] = [1000]"
            ),
            ValueError,
        ),
        (WRITE.replace("CHANGE", "del series[5]['prospective_risk']"), ValueError),
        (
            WRITE.replace("CHANGE", "series[5]['prospective_risk'] = float('nan')"),
            ValueError,
        ),
    ],
    ids=["exit", "no resources", "no last checkpoint", "other plan", "no risk", "nan"],
)
def test_a_control_run_that_fails_says_so(
    script: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    body: str,
    error: type[Exception],
) -> None:
    """A control arm whose process fails, or whose output is not whole,
    leaves ``failed.json`` and does not count as finished."""
    from result_folders import finished

    folder = fake_control_arm(script, monkeypatch, tmp_path, body)
    with pytest.raises(error):
        script.main()
    assert (folder / "failed.json").exists()
    assert not finished(folder)


def test_the_foraging_levels_are_the_tasks(script: ModuleType) -> None:
    """The setting's levels are the losses of the best policy and of random
    moves, averaged over every cell and phase."""
    setting = script.SETTINGS["foraging"]
    task, horizon = setting["environment"](**setting["params"]), setting["horizon"]
    starts = [(x, t) for x in range(task.n_cells) for t in range(1000, 1020)]

    def uniform(x: int, t: int) -> np.ndarray:
        return np.full(3, 1 / 3)

    best = [task.best_cost(x, t, horizon) for x, t in starts]
    random = [task.policy_cost(uniform, x, t, horizon) for x, t in starts]
    assert setting["bayes"] == pytest.approx(np.mean(best) / horizon, abs=1e-4)
    assert setting["chance"] == pytest.approx(np.mean(random) / horizon, abs=1e-4)


def short_foraging(script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cut the foraging setting and PLuC's training to a few steps."""
    short = {"n_steps": 30, "n_warm_up": 20, "checkpoints": [10, 24, 30]}
    setting = {**script.SETTINGS["foraging"], **short}
    monkeypatch.setitem(script.SETTINGS, "foraging", setting)
    epochs = {"max_iter": 2, "n_iter_no_change": 2}
    monkeypatch.setattr(script, "PLUC_MLP", {**script.PLUC_MLP, **epochs})


@pytest.mark.slow
@pytest.mark.parametrize("slug", ["pluc-harmonic", "pluc"])
def test_a_pluc_run_resumes_to_the_same_valid_result(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, slug: str
) -> None:
    """PLuC's run is a valid result, and one stopped midway and run again ends
    with the same positions, losses, FLOPs and updates."""
    from result_folders import finished, read_runs

    from prolearn.results import _validate

    short_foraging(script, monkeypatch)
    argv = ["run_settings.py", "foraging", "--arms", slug, "--seeds", "1"]
    monkeypatch.setattr(
        sys, "argv", [*argv, "--folders", str(tmp_path / "whole/results")]
    )
    script.main()
    whole = read_runs(tmp_path / "whole", "foraging")
    _validate(whole)

    monkeypatch.setattr(
        sys, "argv", [*argv, "--folders", str(tmp_path / "stopped/results")]
    )
    folder = tmp_path / "stopped/results/foraging" / slug / "seed1"
    fit = script.CountedController.fit

    def stop(self: Any, positions: Any, actions: Any, costs: Any) -> Any:
        if len(positions) == 27:
            raise RuntimeError("stopped")
        return fit(self, positions, actions, costs)

    monkeypatch.setattr(script.CountedController, "fit", stop)
    with pytest.raises(RuntimeError, match="stopped"):
        script.main()
    assert (folder / "failed.json").exists()
    assert not finished(folder)
    monkeypatch.setattr(script.CountedController, "fit", fit)
    script.main()
    assert finished(folder)
    (one,) = whole["runs"]
    (again,) = read_runs(tmp_path / "stopped", "foraging")["runs"]
    assert one["positions"] == again["positions"]
    assert len(one["positions"]) == 30
    same = ("t", "prospective_risk", "prospective_regret", "train_flops", "updates")
    for a, b in zip(one["series"], again["series"], strict=True):
        assert [a[key] for key in same] == [b[key] for key in same]


@pytest.mark.slow
@pytest.mark.parametrize("features", [True, False])
@pytest.mark.parametrize("n_steps", [40, 150])
def test_pluc_counts_the_flops_the_meter_does(
    script: ModuleType, features: bool, n_steps: int
) -> None:
    """One sample's epoch, times samples and epochs, is the meter's count."""
    from prolearn.control import control_over_time
    from prolearn.resources import ResourceMeter

    recipe = {**script.PLUC_MLP, "max_iter": 3, "n_iter_no_change": 3}
    agent = script.CountedController(
        script.TorchMLPRegressor(**recipe, random_state=0),
        script.SinusoidalTimeFeatures() if features else None,
    )
    walk = control_over_time(None, script.Foraging(), n_steps=n_steps, checkpoints=[])
    data = walk["positions"], walk["actions"], walk["costs"]
    agent.fit(*data)
    with ResourceMeter(torch_flops=True) as meter:
        with meter.measure("learn"):
            agent.fit(*data)
        assert meter.totals()["train_flops"]["value"] == agent.flops_

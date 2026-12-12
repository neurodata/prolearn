"""Tests for the experiment scripts that run the settings."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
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
    # Every arm, by what it runs: Qwen on the driver's GPU, a Transformer,
    # GRU or MLP on the device torch picks, and the rest on the CPU.
    for slug, (algorithm, kind, _, _) in script.ARMS.items():
        expected = (
            "NVIDIA L40S"
            if algorithm in ("Qwen", "Gemma")
            else "GPU on cuda"
            if kind in ("Transformer", "GRU", "MLP")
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


def test_beats_chance_needs_a_margin_and_a_test() -> None:
    """Seeds that agree closely just below chance do not beat it, one seed
    cannot, and a mean well below chance with consistent seeds does. Each
    seed reads its mean over the last quarter of its checkpoints."""
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        import draw_pages
    finally:
        sys.path.remove(str(ROOT / "experiments"))

    def runs(*late: float | None) -> list[dict[str, Any]]:
        return [{"series": [{"t": 100, "prospective_risk": v}]} for v in late]

    assert not draw_pages.beats_chance(runs(0.497, 0.498, 0.498), 0.5)
    assert not draw_pages.beats_chance(runs(0.0), 0.5)
    assert not draw_pages.beats_chance(runs(0.46, 0.0, 0.5), 0.5)
    assert not draw_pages.beats_chance(runs(0.1, None, 0.1), 0.5)
    assert draw_pages.beats_chance(runs(0.0, 0.0, 0.0), 0.5)
    assert draw_pages.beats_chance(runs(0.33, 0.26, 0.26), 0.5)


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
@pytest.mark.parametrize(
    ("slug", "expected"),
    [
        (
            "batch-gbt-tuned-harmonic",
            {
                "learning_rate": 0.3,
                "max_leaf_nodes": 31,
                "max_iter": 45,
                "min_samples_leaf": 10,
                "early_stopping": "prospective",
            },
        ),
        (
            "batch-gru-tuned-harmonic",
            {
                "hidden_size": 8,
                "num_layers": 1,
                "offset_width": 4,
                "head_width": 8,
                "context_length": 64,
                "solver": "adagrad",
                "learning_rate": 0.3,
                "weight_decay": 0.03,
                "n_iter_no_change": 10,
                "min_iter": 5,
            },
        ),
        (
            "batch-gbt-tuned",
            {
                "learning_rate": 0.3,
                "max_leaf_nodes": 31,
                "max_iter": 45,
                "min_samples_leaf": 10,
                "early_stopping": "classical",
            },
        ),
        (
            "batch-ydf-tuned",
            {
                "learning_rate": 0.05,
                "max_leaf_nodes": 31,
                "max_iter": 45,
                "min_samples_leaf": 5,
                "projection_density": 2.0,
                "n_directions": 1000,
            },
        ),
        (
            "batch-transformer-tuned",
            {
                "d_model": 20,
                "nhead": 2,
                "num_layers": 1,
                "dim_feedforward": 4,
                "context_length": 8,
                "learning_rate_scale": 16.0,
                "weight_decay": 0.1,
                "n_iter_no_change": 10,
                "min_iter": 5,
                "time_features": None,
            },
        ),
        (
            "batch-gru-tuned",
            {
                "hidden_size": 8,
                "num_layers": 1,
                "offset_width": 4,
                "head_width": 8,
                "context_length": 64,
                "solver": "adagrad",
                "learning_rate": 0.3,
                "weight_decay": 0.03,
                "n_iter_no_change": 10,
                "min_iter": 5,
            },
        ),
    ],
)
def test_periodic_poisson_tuned_arms_run_their_recipes(
    script: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    slug: str,
    expected: dict[str, Any],
) -> None:
    """The tuned arms on periodic-poisson train with their recipes, a GBT
    with time features stopping prospectively and one without classically,
    and record them."""
    pytest.importorskip("torch")
    seen: dict[str, Any] = {}

    def evaluate(model: Any, *a: Any, **k: Any) -> Any:
        seen["model"] = getattr(model, "estimator", model)
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    git: dict[str, Any] = {"sha": None, "dirty": None}
    setting = script.SETTINGS["periodic-poisson"]
    assert slug in setting["arms"]
    run = script.run(setting, slug, 0, git, device="cpu")
    for name, value in expected.items():
        assert getattr(seen["model"], name) == value, name
        assert run[name] == value, name
    reads_time = slug.endswith("-harmonic")
    assert run["time_features"] == ("harmonic" if reads_time else None)
    if script.ARMS[slug][1] in ("GRU", "Transformer"):
        assert (seen["model"].time_features is not None) == reads_time


@pytest.mark.slow
def test_tuned_mlp_control_differs_in_time_and_stopping(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tuned MLP without time trains with the tuned Pro-MLP's recipe, and
    differs from it only in time features and in stopping early on data drawn
    at random, as MLP does (#236 Q19)."""
    pytest.importorskip("torch")
    seen: dict[str, Any] = {}

    def evaluate(model: Any, *a: Any, **k: Any) -> Any:
        seen["model"] = model
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    git: dict[str, Any] = {"sha": None, "dirty": None}
    setting = script.SETTINGS["periodic-poisson"]
    assert "batch-mlp-tuned" in setting["arms"]
    control = script.run(setting, "batch-mlp-tuned", 0, git, device="cpu")
    assert seen["model"].time_features is None
    plain = seen["model"].estimator
    pro = script.run(setting, "batch-mlp-tuned-harmonic", 0, git, device="cpu")
    assert seen["model"].time_features is not None
    options = script.ARM_OPTIONS["batch-mlp-tuned-harmonic"]
    assert script.ARM_OPTIONS["batch-mlp-tuned"] == options
    for name, value in options.items():
        recorded = list(value) if isinstance(value, tuple) else value
        assert control[name] == pro[name] == recorded, name
        assert getattr(plain, name) == value, name
    assert control["early_stopping"] == plain.early_stopping == "classical"
    assert pro["early_stopping"] == "prospective"


LONG_ARMS = {
    "batch-mlp-long-harmonic": ("SinusoidalTimeFeatures", "harmonic", (52,)),
    "batch-mlp-long-monomial-ahead": ("AheadTimeFeatures", "polynomial", (348,)),
    "batch-mlp-long-fourier-monomial-ahead": (
        "HarmonicAheadFeatures",
        "harmonic-polynomial",
        (48,),
    ),
}


@pytest.mark.parametrize("slug", sorted(LONG_ARMS))
def test_periodic_drift_arms_share_one_recipe_without_early_stopping(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, slug: str
) -> None:
    """Each time encoding on periodic-drift trains with AdaGrad at rate 3 and
    weight decay 1e-4 for a fixed 500 epochs, and records it (#235)."""
    seen: list[Any] = []

    def evaluate(learner: Any, *a: Any, **k: Any) -> Any:
        seen.append(learner)
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    setting = script.SETTINGS["periodic-drift"]
    assert slug in setting["arms"]
    features, kind, widths = LONG_ARMS[slug]
    run_ = script.run(setting, slug, 0, {"sha": None, "dirty": None})
    (learner,) = seen
    assert type(learner.time_features) is getattr(script, features)
    mlp = learner.estimator
    assert mlp.early_stopping is False
    assert (mlp.solver, mlp.learning_rate_init, mlp.weight_decay) == (
        "adagrad",
        3.0,
        1e-4,
    )
    assert (mlp.max_iter, mlp.n_iter_no_change) == (500, 500)
    assert tuple(mlp.hidden_layer_sizes) == widths
    assert run_["time_features"] == kind
    recorded = {
        "early_stopping": False,
        "solver": "adagrad",
        "learning_rate_init": 3.0,
        "weight_decay": 1e-4,
        "max_iter": 500,
        "n_iter_no_change": 500,
        "hidden_layer_sizes": list(widths),
    }
    for name, value in recorded.items():
        assert run_[name] == value, name


@pytest.mark.slow
def test_periodic_drift_arms_have_about_the_same_number_of_weights(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unmocked fit: each encoding's MLP holds within 1% of 2,786 weights, so
    the three compare at one size."""
    seen: list[Any] = []

    def evaluate(learner: Any, *a: Any, **k: Any) -> Any:
        seen.append(learner)
        return [{"t": 0}]

    monkeypatch.setattr(script, "evaluate_over_time", evaluate)
    setting = script.SETTINGS["periodic-drift"]
    rng = np.random.default_rng(0)
    t = np.repeat(np.arange(1, 21), 3)
    X = rng.normal(size=(t.size, 1))
    y = (X[:, 0] > 0).astype(int)
    for slug in sorted(LONG_ARMS):
        script.run(setting, slug, 0, {"sha": None, "dirty": None})
        learner = seen[-1]
        learner.estimator.max_iter = learner.estimator.n_iter_no_change = 1
        learner.fit(X, y, t=t)
        n = sum(p.numel() for p in learner.estimator_._network.parameters())
        assert abs(n - 2786) <= 0.01 * 2786, (slug, n)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("slug", "expected"),
    [
        (
            "batch-gru-step",
            {
                "rollout": True,
                "hidden_size": 16,
                "num_layers": 2,
                "head_width": 8,
                "solver": "adamw",
                "learning_rate": 0.003,
            },
        ),
        (
            "batch-transformer-rope",
            {
                "positions": "step",
                "d_model": 16,
                "nhead": 1,
                "dim_feedforward": 48,
                "rope_base": "harmonic",
                "rope_stride": 3,
                "solver": "adamw",
                "learning_rate_init": 0.003,
            },
        ),
    ],
)
def test_typical_gru_and_tf_train_fixed_epochs(
    script: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    slug: str,
    expected: dict[str, Any],
) -> None:
    """The typical GRU and TF on periodic-single read no time features, train
    a fixed number of epochs with no early stopping, and record their recipes."""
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
    epochs = script.TYPICAL_EPOCHS
    fixed = {"max_iter": epochs, "n_iter_no_change": epochs, "context_length": 64}
    for name, value in {**expected, **fixed}.items():
        assert getattr(model, name) == value, name
        assert run[name] == value, name
    assert model.early_stopping is False
    assert run["early_stopping"] is False
    assert model.time_features is None
    assert run["time_features"] == script.ARMS[slug][3]


@pytest.mark.slow
@pytest.mark.parametrize("slug", ["batch-gru-step", "batch-transformer-rope"])
def test_typical_gru_and_tf_fit_every_epoch(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, slug: str
) -> None:
    """The typical GRU and TF, built as their runs build them, train every one
    of their epochs on a short stream, with no early stop."""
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
    model.fit(X, y, t=np.arange(1, 13))
    assert model.n_iter_ == script.TYPICAL_EPOCHS

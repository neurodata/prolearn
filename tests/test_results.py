"""Tests for saving and loading result files."""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from prolearn.resources import ResourceMeter
from prolearn.results import _rounded, add_runs, read_result, write_result

# The result files committed under docs/experiments. The figures folder holds
# what experiments/draw_settings.py draws, such as <setting>-figures.json, which
# git ignores.
EXPERIMENTS = Path(__file__).parents[1] / "docs" / "experiments"
COMMITTED = sorted(
    path
    for path in EXPERIMENTS.glob("**/*.json")
    if "figures" not in path.relative_to(EXPERIMENTS).parts
)


def make_result(checkpoints: tuple[int, ...] = (1, 2, 3)) -> dict[str, Any]:
    """Build a valid result from a real meter."""
    meter = ResourceMeter()
    series = []
    for t in checkpoints:
        with meter.measure("learn"):
            meter.add_updates()
        with meter.measure("predict", n_samples=10):
            pass
        series.append(
            {
                "t": t,
                "prospective_risk": 0.25,
                "instantaneous_risk": None if t == 1 else 0.5,
                **meter.snapshot({"t": t}),
            }
        )
    return {
        "schema_version": 2,
        "setting": {"name": "iid-binary", "params": {"p": 0.2}},
        "runs": [
            {
                "algorithm": "test",
                "family": "test",
                "time_features": None,
                "mode": "online",
                "seed": 0,
                "checkpoints": list(checkpoints),
                "series": series,
            }
        ],
        "reference": {
            "bayes": {"value": 0.2},
            "chance": {"value": None, "reason": "not computed in this test"},
        },
        "resources": meter.resources(),
    }


def test_round_trip(tmp_path: Path) -> None:
    """A written result reads back as its rounded copy, and the input is kept."""
    result = make_result()
    before = copy.deepcopy(result)
    path = write_result(tmp_path / "a" / "b.json", result)
    assert read_result(path) == _rounded(result)
    assert result == before


def _set(result: dict[str, Any], keys: list[Any], value: Any) -> None:
    target = result
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value


def _drop(result: dict[str, Any], keys: list[Any]) -> None:
    target = result
    for key in keys[:-1]:
        target = target[key]
    del target[keys[-1]]


INVALID_SETS: list[tuple[list[Any], Any]] = [
    (["schema_version"], 1),
    (["runs"], []),
    (["runs", 0, "mode"], "streaming"),
    (["runs", 0, "seed"], 1.5),
    (["runs", 0, "checkpoints"], []),
    (["runs", 0, "series", 0, "prospective_risk"], 1.5),
    (["runs", 0, "series", 0, "instantaneous_risk"], -0.1),
    (["runs", 0, "series", 0, "train_seconds"], {"value": 1.0, "status": "absent"}),
    (["runs", 0, "series", 0, "train_seconds"], {"value": None, "status": "measured"}),
    (["runs", 0, "series", 0, "train_seconds"], {"value": -1.0, "status": "measured"}),
    (["runs", 0, "series", 0, "train_seconds"], {"value": 1.0, "status": "guessed"}),
    (["runs", 0, "series", 0, "extra"], 1),
    (["reference", "bayes"], {"value": None}),
    (["reference", "chance"], {"value": 0.5, "reason": "both"}),
    (["resources", "git", "sha"], "not-a-sha"),
    (["resources", "hardware", "gpu"], 3),
    (["resources", "energy", "other_load"], "yes"),
    (["resources", "environment", "torch_threads"], 0),
    (["resources", "environment", "uv_lock_sha256"], "not-a-hash"),
    (["resources", "environment", "extra"], 1),
    (["runs", 0, "environment"], {"torch_threads": 2}),
    (["extra"], {}),
]


@pytest.mark.parametrize(("keys", "value"), INVALID_SETS)
def test_invalid_values_are_refused(
    tmp_path: Path, keys: list[Any], value: Any
) -> None:
    """The writer refuses an invalid result and writes nothing."""
    result = make_result()
    _set(result, keys, value)
    path = tmp_path / "bad.json"
    with pytest.raises(ValueError, match="invalid result"):
        write_result(path, result)
    assert not path.exists()


INVALID_DROPS = [
    ["runs"],
    ["setting", "params"],
    ["runs", 0, "series"],
    ["runs", 0, "series", 0, "state_bytes"],
    ["runs", 0, "series", 0, "instantaneous_risk"],
    ["resources", "versions", "torch"],
    ["resources", "energy", "idle_watts"],
    ["resources", "environment", "torch_threads"],
]


@pytest.mark.parametrize("keys", INVALID_DROPS)
def test_missing_fields_are_refused(keys: list[Any]) -> None:
    """Every required field must be present."""
    result = make_result()
    _drop(result, keys)
    with pytest.raises(ValueError, match="invalid result"):
        write_result("unused.json", result)


def test_files_without_an_environment_are_valid(tmp_path: Path) -> None:
    """Files written before the environment was recorded still read."""
    result = make_result()
    del result["resources"]["environment"]
    path = write_result(tmp_path / "old.json", result)
    assert "environment" not in read_result(path)["resources"]


def test_times_must_match_checkpoints() -> None:
    """The series' times must be the run's checkpoints."""
    result = make_result()
    result["runs"][0]["checkpoints"] = [1, 2, 4]
    with pytest.raises(ValueError, match="must equal checkpoints"):
        write_result("unused.json", result)


def test_checkpoints_must_increase() -> None:
    """Checkpoints increase strictly."""
    result = make_result((1, 3, 3))
    with pytest.raises(ValueError, match="increase strictly"):
        write_result("unused.json", result)


def test_a_run_may_not_repeat_an_arm_and_seed() -> None:
    """Each arm has one run per seed."""
    result = make_result()
    result["runs"].append(result["runs"][0])
    with pytest.raises(ValueError, match="repeats the arm and seed"):
        write_result("unused.json", result)


def test_several_runs_round_trip(tmp_path: Path) -> None:
    """A file holds several arms and seeds."""
    result = make_result()
    second = {**result["runs"][0], "seed": 1}
    third = {**result["runs"][0], "algorithm": "other"}
    result["runs"] += [second, third]
    assert read_result(write_result(tmp_path / "s.json", result)) == _rounded(result)


def test_reading_a_non_object(tmp_path: Path) -> None:
    """A file that holds no JSON object is refused."""
    path = tmp_path / "list.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="JSON object"):
        read_result(path)


def test_reading_an_invalid_file(tmp_path: Path) -> None:
    """The reader validates what it reads."""
    result = make_result()
    result["schema_version"] = 0
    path = tmp_path / "old.json"
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="schema_version"):
        read_result(path)


def test_not_a_number_is_refused() -> None:
    """NaN is not valid JSON, so it cannot be written."""
    result = make_result()
    result["setting"]["params"]["p"] = float("nan")
    with pytest.raises(ValueError, match="not JSON compliant"):
        write_result("unused.json", result)


def test_a_value_json_cannot_hold_is_refused() -> None:
    """A run field that JSON cannot hold raises ValueError, as documented."""
    result = make_result()
    result["runs"][0]["extra"] = {"not_json": {1, 2}}
    with pytest.raises(ValueError, match="not JSON serializable"):
        write_result("unused.json", result)


def test_nothing_is_created_for_an_unwritable_result(tmp_path: Path) -> None:
    """A result that fails to serialize leaves no new folder."""
    result = make_result()
    result["setting"]["params"]["p"] = float("nan")
    with pytest.raises(ValueError, match="not JSON compliant"):
        write_result(tmp_path / "new" / "bad.json", result)
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_reading_a_non_finite_number(tmp_path: Path, constant: str) -> None:
    """The reader refuses NaN and Infinity, which JSON does not allow."""
    text = json.dumps(make_result()).replace('"p": 0.2', f'"p": {constant}')
    path = tmp_path / "nan.json"
    path.write_text(text)
    with pytest.raises(ValueError, match="not JSON compliant"):
        read_result(path)


@settings(max_examples=25, deadline=None)
@given(
    checkpoints=st.lists(st.integers(1, 10_000), min_size=1, max_size=6, unique=True)
)
@pytest.mark.slow
def test_any_increasing_checkpoints_are_valid(checkpoints: list[int]) -> None:
    """A result built by the meter at increasing checkpoints is valid."""
    result = make_result(tuple(sorted(checkpoints)))
    from prolearn.results import _validate

    _validate(result)


def test_writing_leaves_no_temporary_file(tmp_path: Path) -> None:
    """The file is written whole and renamed into place, with nothing left."""
    path = tmp_path / "s.json"
    write_result(path, make_result())
    write_result(path, make_result())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s.json"]


def test_a_failed_rename_leaves_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the rename fails, the old file stays and the new one is removed."""
    path = tmp_path / "s.json"
    path.write_text("old")

    def fail(*args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("prolearn.results.os.replace", fail)
    with pytest.raises(OSError, match="disk full"):
        write_result(path, make_result())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s.json"]
    assert path.read_text() == "old"


def empty() -> dict[str, Any]:
    """The result of make_result, with no runs."""
    runs: list[dict[str, Any]] = []
    return {**make_result(), "runs": runs}


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_a_rewrite_keeps_the_file_mode(tmp_path: Path) -> None:
    """A new file follows the umask, and a rewrite keeps the file's mode."""
    path = tmp_path / "s.json"
    umask = os.umask(0o022)
    try:
        write_result(path, make_result())
        assert path.stat().st_mode & 0o777 == 0o644
        path.chmod(0o640)
        write_result(path, make_result())
    finally:
        os.umask(umask)
    assert path.stat().st_mode & 0o777 == 0o640


def seeded(seed: int, algorithm: str = "test") -> dict[str, Any]:
    """The run of make_result, with another seed and algorithm."""
    return {**make_result()["runs"][0], "seed": seed, "algorithm": algorithm}


@pytest.mark.slow
def test_add_runs_starts_and_extends_a_file(tmp_path: Path) -> None:
    """The first runs start the file from ``new``, and later runs join it."""
    path = tmp_path / "s.json"
    new = empty()
    add_runs(path, [seeded(0)], new)
    add_runs(path, [seeded(1)], {**new, "setting": {"name": "ignored"}})
    result = read_result(path)
    assert result["setting"] == new["setting"]
    assert [run["seed"] for run in result["runs"]] == [0, 1]


@pytest.mark.slow
def test_old_runs_take_the_file_commit(tmp_path: Path) -> None:
    """A run with no commit of its own keeps the file's when others join."""
    path = tmp_path / "s.json"
    write_result(path, {**make_result(), "runs": [seeded(0)]})
    new = empty()
    add_runs(path, [{**seeded(1), "git": {"sha": None, "dirty": True}}], new)
    first, second = read_result(path)["runs"]
    assert first["git"] == read_result(path)["resources"]["git"]
    assert second["git"] == {"sha": None, "dirty": True}


@pytest.mark.slow
def test_add_runs_refuses_a_repeat(tmp_path: Path) -> None:
    """A run that repeats an arm and seed in the file is refused, and the
    file is left as it was."""
    path = tmp_path / "s.json"
    new = empty()
    add_runs(path, [seeded(0)], new)
    before = path.read_text()
    with pytest.raises(ValueError, match="already has runs of test seed 0"):
        add_runs(path, [seeded(1), seeded(0)], new)
    assert path.read_text() == before


@pytest.mark.slow
def test_add_runs_drops_and_restarts(tmp_path: Path) -> None:
    """``drop`` removes runs before the new ones join, and ``restart`` starts
    the file again from ``new``."""
    path = tmp_path / "s.json"
    new = empty()
    add_runs(path, [seeded(0), seeded(1), seeded(0, "other")], new)
    add_runs(
        path,
        [seeded(0)],
        new,
        drop=lambda run: run["algorithm"] == "test" and run["seed"] == 0,
    )
    runs = read_result(path)["runs"]
    assert [(run["algorithm"], run["seed"]) for run in runs] == [
        ("test", 1),
        ("other", 0),
        ("test", 0),
    ]
    add_runs(path, [seeded(2)], new, restart=True)
    assert [run["seed"] for run in read_result(path)["runs"]] == [2]


@pytest.mark.slow
def test_jobs_adding_at_once_each_keep_their_runs(tmp_path: Path) -> None:
    """Jobs that add runs to one file at the same time all keep their runs.

    Each job pauses between reading the file and writing it, which loses
    runs without the lock.
    """
    path = tmp_path / "s.json"
    new = empty()
    start = threading.Barrier(6)
    errors: list[BaseException] = []

    def pause(run: dict[str, Any]) -> bool:
        time.sleep(0.01)
        return False

    def job(seed: int) -> None:
        start.wait()
        try:
            add_runs(path, [seeded(seed)], new, drop=pause)
        except BaseException as error:  # pragma: no cover, reported below
            errors.append(error)

    threads = [threading.Thread(target=job, args=(seed,)) for seed in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    assert sorted(run["seed"] for run in read_result(path)["runs"]) == list(range(6))


def test_rounding_examples(tmp_path: Path) -> None:
    """Floats keep 4 significant figures, noise is 0, training FLOPs are integers."""
    result = make_result()
    record = result["runs"][0]["series"][-1]
    record["prospective_risk"] = 0.46795000000000025
    record["instantaneous_risk"] = 2.7e-17
    record["train_flops"] = {"value": 2068455.468888756, "status": "measured"}
    record["inference_flops"] = {"value": 5440.123, "status": "measured"}
    record["inference_seconds"] = {"value": 1.061884403941372e-06, "status": "measured"}
    written = read_result(write_result(tmp_path / "s.json", result))
    record = written["runs"][0]["series"][-1]
    assert record["prospective_risk"] == 0.468
    assert record["instantaneous_risk"] == 0.0
    assert record["train_flops"]["value"] == 2068455
    assert isinstance(record["train_flops"]["value"], int)
    assert record["inference_flops"]["value"] == 5440.0
    assert record["inference_seconds"]["value"] == 1.062e-06
    assert written["setting"]["params"]["p"] == 0.2


@given(
    st.floats(allow_nan=False, allow_infinity=False, min_value=-1e300, max_value=1e300)
)
def test_rounding_is_close_and_stable(value: float) -> None:
    """Rounding moves a float by at most 5e-4 of its size, and is idempotent.

    A whole-number float is kept as it is.
    """
    once = _rounded(value)
    assert _rounded(once) == once
    if abs(value) < 1e-12:
        assert once == 0.0
    elif value.is_integer():
        assert once == value
    else:
        assert math.isclose(once, value, rel_tol=5e-4)
        assert float(f"{once:.4g}") == once


def test_rounding_leaves_integers_and_text() -> None:
    """Integers, strings, booleans and None pass through unchanged."""
    item = {"a": [1, "x", True, None], "updates": {"value": 7, "status": "measured"}}
    assert _rounded(item) == item


@pytest.mark.parametrize("path", COMMITTED, ids=lambda path: path.name)
def test_committed_results_are_rounded(path: Path) -> None:
    """Every committed result file is already rounded as write_result rounds."""
    text = path.read_text()
    rounded = json.dumps(_rounded(json.loads(text)), indent=2, allow_nan=False)
    assert rounded + "\n" == text


def test_rounding_cannot_make_an_invalid_result_valid() -> None:
    """A risk just over 1 is refused, though it rounds to 1."""
    result = make_result()
    result["runs"][0]["series"][-1]["prospective_risk"] = 1.00004
    with pytest.raises(ValueError, match="prospective_risk"):
        write_result("unused.json", result)


def test_counts_and_tuples_and_the_largest_float() -> None:
    """Float counts become integers, tuples are rounded, and nothing overflows."""
    item = {
        "updates": {"value": 12345.0, "status": "measured"},
        "params": (0.123456789, 2.7e-17),
        "big": sys.float_info.max,
    }
    rounded = _rounded(item)
    assert rounded["updates"]["value"] == 12345
    assert isinstance(rounded["updates"]["value"], int)
    assert rounded["params"] == [0.1235, 0.0]
    assert rounded["big"] == sys.float_info.max


def test_whole_numbers_and_non_readings_are_kept() -> None:
    """Whole-number floats are kept, and a count name outside a reading is not."""
    item = {
        "memory_bytes": 17179869184.0,
        "checkpoints": [10000.0, 10001.0],
        "params": {"updates": {"value": 0.25}},
        "train_flops": {"value": float("inf"), "status": "measured"},
    }
    rounded = _rounded(item)
    assert rounded["memory_bytes"] == 17179869184.0
    assert rounded["checkpoints"] == [10000.0, 10001.0]
    assert rounded["params"]["updates"]["value"] == 0.25
    assert rounded["train_flops"]["value"] == float("inf")

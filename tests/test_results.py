"""Tests for saving and loading result files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from prolearn.resources import ResourceMeter
from prolearn.results import read_result, write_result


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
    """A written result reads back unchanged."""
    result = make_result()
    path = write_result(tmp_path / "a" / "b.json", result)
    assert read_result(path) == result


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
    assert read_result(write_result(tmp_path / "s.json", result)) == result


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
def test_any_increasing_checkpoints_are_valid(checkpoints: list[int]) -> None:
    """A result built by the meter at increasing checkpoints is valid."""
    result = make_result(tuple(sorted(checkpoints)))
    from prolearn.results import _validate

    _validate(result)

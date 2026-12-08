"""The shared completion cases: when a checkpoint run folder is finished.

``tests/reference/completion_cases.json`` is an identical copy of the file
every reader of run folders tests itself against. Change it in all of them.
"""

import json
from pathlib import Path

import pytest
from result_folders import FOLDER, finished, read_runs

CASES = json.loads(
    (Path(__file__).parent / "reference" / "completion_cases.json").read_text()
)


def write(folder: Path, files: dict[str, object]) -> Path:
    """Write a case's files into a new run folder."""
    folder.mkdir()
    for name, content in files.items():
        text = content if isinstance(content, str) else json.dumps(content)
        (folder / name).write_text(text)
    return folder


def name(case: dict[str, object]) -> str:
    """The case's name, as its test id."""
    return str(case["name"])


@pytest.mark.parametrize("case", CASES["cases"], ids=name)
def test_a_run_folder_is_finished_as_the_shared_cases_say(
    case: dict[str, object], tmp_path: Path
) -> None:
    """``finished`` agrees with every shared case."""
    files = case["files"]
    assert isinstance(files, dict)
    assert finished(write(tmp_path / "run", files)) == case["finished"]


FINISHED = [case for case in CASES["cases"] if case["finished"]]


@pytest.mark.parametrize("case", FINISHED, ids=name)
def test_read_runs_reads_every_finished_case(
    case: dict[str, object], tmp_path: Path
) -> None:
    """``read_runs`` reads what ``finished`` accepts, torn lines included."""
    raw = case["files"]
    assert isinstance(raw, dict)
    files = dict(raw)
    config = files["config.json"]
    assert isinstance(config, dict)
    empty: dict[str, object] = {}
    files["config.json"] = {
        **config,
        "setting": empty,
        "reference": empty,
        "resources": empty,
    }
    (tmp_path / FOLDER / "s" / "a").mkdir(parents=True)
    write(tmp_path / FOLDER / "s" / "a" / "seed0", files)
    (run,) = read_runs(tmp_path, "s")["runs"]
    reached = {record["t"] for record in run["series"]}
    assert set(run["checkpoints"]) <= reached

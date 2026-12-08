"""The shared completion cases: when a checkpoint run folder is finished.

``tests/reference/completion_cases.json`` is an identical copy of the file
every reader of run folders tests itself against. Change it in all of them.
"""

import json
from pathlib import Path

import pytest
from result_folders import finished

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

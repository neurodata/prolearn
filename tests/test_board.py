"""Tests for the board of arm states."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import board as arm_board
import pytest
from board import (
    CODED,
    DONE,
    DROPPED,
    FAILED,
    NOT_APPLICABLE,
    NOT_PLANNED,
    PARTIAL,
    PLANNED,
    QUEUED,
    RUNNING,
    SHOWN,
    Code,
    Seeds,
    arm_state,
    board,
    parse_runner,
    plan_problems,
    pueue_jobs,
)

PLAN = {
    "stage": [
        {
            "seeds": 2,
            "experiment": [
                {
                    "id": "T1",
                    "name": "switching",
                    "setting": [
                        {
                            "name": "one",
                            "label": "one",
                            "arms": ["online-mlp", "batch-mlp", "batch-new"],
                            "not_applicable": ["batch-gbt"],
                            "issues": {"batch-new": 7},
                        },
                        {"name": "two", "label": "two", "arms": ["batch-gbt"]},
                    ],
                }
            ],
        }
    ]
}
CODE = Code(
    settings={"one", "two"},
    specs={
        "batch-mlp": ("MLP", "MLP", "batch", None),
        "online-mlp": ("OMLP", "MLP", "online", None),
        "batch-gbt": ("Forest", "GBT", "batch", None),
    },
)


def seed(root: Path, setting: str, arm: str, n: int, *, done: bool) -> None:
    """Write a seed folder with one checkpoint, finished or failed."""
    folder = root / "runs" / setting / arm / f"seed{n}"
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps({"run": {"checkpoints": [0]}}))
    if done:
        (folder / "step-00000000.json").write_text("{}")
    else:
        (folder / "failed.json").write_text("{}")


def test_parse_runner_reads_settings_and_arms() -> None:
    """ARMS and the SETTINGS names are read without importing the runner."""
    text = (
        "SETTINGS: dict = {'one': {'n': f(1)}, 'two': {}}\n"
        "ARMS: dict = {'batch-mlp': ('MLP', 'MLP', 'batch', None)}\n"
    )
    code = parse_runner(text)
    assert code.settings == {"one", "two"}
    assert code.specs == {"batch-mlp": ("MLP", "MLP", "batch", None)}


def test_arm_state_order() -> None:
    """Each state outranks the ones before it."""
    none = Seeds()
    assert arm_state(False, none, 3, None, None) == PLANNED
    assert arm_state(True, none, 3, None, None) == CODED
    assert arm_state(True, Seeds(failed=1), 3, None, None) == FAILED
    assert arm_state(True, Seeds(failed=1), 3, QUEUED, None) == QUEUED
    assert arm_state(True, Seeds(1), 3, None, None) == PARTIAL
    assert arm_state(True, Seeds(1, failed=1), 3, None, None) == PARTIAL
    assert arm_state(True, Seeds(3, failed=1), 3, None, None) == DONE
    assert arm_state(True, Seeds(1), 3, RUNNING, None) == RUNNING
    assert arm_state(True, Seeds(3), 3, RUNNING, None) == DONE
    assert arm_state(True, Seeds(3), 3, None, "shown") == SHOWN
    assert arm_state(True, none, 3, None, "dropped: too slow") == DROPPED


def test_pueue_jobs_reads_labels() -> None:
    """Jobs map to their setting and arm by label, and a running seed wins."""
    status: dict[str, dict[str, dict[str, object]]] = {
        "tasks": {
            "1": {"status": {"Running": None}, "label": "one · batch-mlp · seed0"},
            "2": {"status": {"Queued": None}, "label": "q12 · one · batch-mlp · seed1"},
            "3": {"status": {"Stashed": None}, "label": "two · batch-gbt · seed0"},
            "4": {"status": {"Done": None}, "label": "two · online-mlp · seed0"},
            "5": {"status": {"Queued": None}, "label": "review abc1234"},
        }
    }
    assert pueue_jobs(status) == {
        ("one", "batch-mlp"): RUNNING,
        ("two", "batch-gbt"): QUEUED,
    }


def test_board_cells(tmp_path: Path) -> None:
    """Each cell takes its state, seeds, issue link and column from the inputs."""
    seed(tmp_path, "one", "batch-mlp", 0, done=True)
    seed(tmp_path, "one", "batch-mlp", 1, done=True)
    seed(tmp_path, "one", "online-mlp", 0, done=True)
    seed(tmp_path, "two", "batch-gbt", 0, done=False)
    seed(tmp_path, "two", "online-mlp", 0, done=True)
    (tmp_path / "runs" / "one" / "status.toml").write_text('"batch-mlp" = "shown"\n')
    out = board(PLAN, CODE, tmp_path, {}, "now")
    assert out["schema"] == "dashboard.board/1"
    assert [r["arm"] for r in out["rows"]] == [
        "batch-mlp",
        "online-mlp",
        "batch-gbt",
        "batch-new",
    ]
    cells = {r["arm"]: r["cells"] for r in out["rows"]}
    assert cells["batch-mlp"]["one"]["state"] == SHOWN
    assert cells["online-mlp"]["one"]["state"] == PARTIAL
    assert cells["online-mlp"]["one"]["text"].endswith("1/2")
    assert cells["batch-gbt"]["one"]["state"] == NOT_APPLICABLE
    assert cells["batch-gbt"]["two"]["state"] == FAILED
    assert cells["batch-new"]["one"]["state"] == PLANNED
    assert cells["batch-new"]["one"]["links"][0]["text"] == "issue #7"
    assert cells["batch-new"]["two"]["state"] == NOT_PLANNED
    assert cells["online-mlp"]["two"]["state"] == PARTIAL
    assert arm_board.plan_problems(PLAN, CODE, tmp_path) == [
        "arm online-mlp has runs on two, which the plan does not list"
    ]
    assert out["columns"][0] == {"id": "one", "label": "one", "group": "T1 switching"}


def test_plan_problems() -> None:
    """Arms and settings the code lacks are reported, unless an issue proposes one."""
    plan = {
        "stage": [
            {
                "experiment": [
                    {
                        "setting": [
                            {
                                "name": "three",
                                "arms": ["gone", "batch-mlp"],
                                "not_applicable": ["batch-mlp", "missing"],
                            }
                        ]
                    }
                ]
            }
        ]
    }
    problems = plan_problems(plan, CODE)
    assert len(problems) == 4
    assert plan_problems(PLAN, CODE) == []


def test_the_plan_matches_the_runner() -> None:
    """The real plan matches the runner."""
    plan = tomllib.loads(arm_board.PLAN.read_text())
    code = parse_runner(arm_board.RUNNER.read_text())
    assert plan_problems(plan, code) == []


@pytest.mark.runs_data
def test_the_plan_lists_every_arm_with_runs() -> None:
    """The real plan lists every arm with committed runs. The pushers commit
    runs with no pull request, so this blocks none."""
    plan = tomllib.loads(arm_board.PLAN.read_text())
    code = parse_runner(arm_board.RUNNER.read_text())
    assert plan_problems(plan, code, arm_board.ROOT) == []


def test_main_writes_the_board(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The command writes the board for the real plan and runs."""
    monkeypatch.setattr(arm_board, "fetch_pueue", dict)
    out = tmp_path / "boards" / "arms.json"
    assert arm_board.main(["--out", str(out)]) == 0
    assert json.loads(out.read_text())["rows"]

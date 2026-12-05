"""Write the board of arm states: one row per arm, one column per setting.

The board reads:

- ``experiments/plan.toml``, the arms planned on each setting;
- ``ARMS`` and ``SETTINGS`` in ``experiments/run_settings.py``, the arms the
  code defines;
- the run folders under ``runs/``, and each setting's ``status.toml``;
- ``pueue status --json``, when pueue is installed, for the jobs that
  ``experiments/run.py`` queued on this machine.

Below the arms, a Scratch block holds one row per scratch topic and arm, from
``run.py --scratch``. Its finished and failed seeds come from the topics'
``runs/`` folders under ``$PROLEARN_SCRATCH``, and under
``$PROLEARN_SCRATCH_MIRROR``, when set, a dashboard's copy of Skipjack's
``$PROLEARN_SCRATCH_EXPORT``. Its jobs in flight come from pueue's
``scratch · <topic> · …`` labels. Scratch rows name no ``arm``, so a
dashboard never lists them as arms with no runs, and a scratch run never
changes a cell of the arms above.

Each cell is the furthest state its arm has reached on that setting. The
board is JSON, with the schema ``dashboard.board/1``, for a dashboard that
draws it. Plan entries the code does not have go to stderr.

Usage::

    uv run python experiments/board.py --out boards/prolearn-arms.json
    uv run python experiments/board.py          # print the board
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from run_files import finished, read_status

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT / "experiments" / "plan.toml"
RUNNER = ROOT / "experiments" / "run_settings.py"
REPO = "https://github.com/neurodata/prolearn"
SCHEMA = "dashboard.board/1"
SCRATCH = "Scratch"

# States, from the start of an arm's life to its end.
PLANNED = "planned"
CODED = "coded"
FAILED = "failed"
QUEUED = "queued"
RUNNING = "running"
PARTIAL = "some seeds"
DONE = "all seeds"
SHOWN = "shown"
DROPPED = "dropped"
NOT_APPLICABLE = "not applicable"
NOT_PLANNED = "not planned"
STATES = {  # label and color of each state, in legend order
    PLANNED: ("⚪ planned", "#8a8a8a"),
    CODED: ("🔵 coded", "#1e88e5"),
    FAILED: ("🔴 failed", "#e53935"),
    QUEUED: ("🟡 queued", "#c9a227"),
    RUNNING: ("🟡 running", "#f2c94c"),
    PARTIAL: ("🟢 some seeds", "#a5d6a7"),
    DONE: ("🟢 all seeds", "#66bb6a"),
    SHOWN: ("✅ shown", "#2e7d32"),
    DROPPED: ("✖ dropped", "#6d4c41"),
    NOT_APPLICABLE: ("🚫 N/A", "#4a2f2f"),
    NOT_PLANNED: ("- not planned", "#3a3631"),
}
# Row order: model groups in prolearn.plotting's family order, then batch
# before online, then time features in the legends' order.
MODEL_GROUPS = [
    ("MLPs", {"MLP"}),
    ("Trees", {"GBT", "ARF"}),
    ("Transformers", {"Transformer"}),
    ("CNNs", {"CNN"}),
    ("GRUs", {"GRU"}),
    ("Forecasters", {"Chronos-2", "DeepAR"}),
    ("LLMs", {"LLM"}),
]
TIME_ORDER = ["harmonic", None, "rotary", "polynomial", "harmonic-polynomial"]
PUEUE_RUNNING = {"running"}
PUEUE_WAITING = {"queued", "stashed", "paused", "locked"}

Table = dict[str, Any]  # a parsed TOML or JSON table
Spec = tuple[Any, ...]  # an ARMS entry: name, model, mode, time features


@dataclass
class Code:
    """What ``run_settings.py`` defines."""

    settings: set[str] = field(default_factory=set)
    specs: dict[str, Spec] = field(default_factory=dict)  # arm -> ARMS tuple


@dataclass
class Seeds:
    """The seeds of one arm on one setting."""

    finished: int = 0
    failed: int = 0


def parse_runner(text: str) -> Code:
    """Read the ``SETTINGS`` names and ``ARMS`` of ``run_settings.py``.

    The module imports torch, so it is parsed, not imported. ``ARMS`` is a
    literal.

    Parameters
    ----------
    text : str
        The source of ``run_settings.py``.

    Returns
    -------
    Code
        The setting names, and each arm's ``(name, model, mode, time)``.
    """
    code = Code()
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign):
            target, value = node.target, node.value
        else:
            continue
        name = getattr(target, "id", "")
        if name == "SETTINGS" and isinstance(value, ast.Dict):
            code.settings = {
                str(k.value) for k in value.keys if isinstance(k, ast.Constant)
            }
        elif name == "ARMS" and value is not None:
            code.specs = {
                arm: tuple(spec) for arm, spec in ast.literal_eval(value).items()
            }
    return code


def settings(plan: Table) -> list[tuple[Table, Table]]:
    """Every (experiment, setting) table of the plan, in its order.

    Parameters
    ----------
    plan : dict
        The parsed plan.

    Returns
    -------
    list of tuple of dict
        Each setting with the experiment that holds it.
    """
    return [
        (e, s)
        for stage in plan.get("stage", [])
        for e in stage.get("experiment", [])
        for s in e.get("setting", [])
    ]


def seed_target(plan: Table, setting: str) -> int | None:
    """The seeds a setting's arms should have, from the setting or its stage.

    Parameters
    ----------
    plan : dict
        The parsed plan.
    setting : str
        The setting's name.

    Returns
    -------
    int or None
        The target, or None when the plan sets none.
    """
    for stage in plan.get("stage", []):
        for e in stage.get("experiment", []):
            for s in e.get("setting", []):
                if s["name"] == setting:
                    return s.get("seeds", stage.get("seeds"))
    return None


def count_seeds(runs: Path, setting: str, arm: str) -> Seeds:
    """Count an arm's finished and failed seeds on a setting.

    Parameters
    ----------
    runs : Path
        The ``runs/`` folder.
    setting, arm : str
        The setting and the arm.

    Returns
    -------
    Seeds
        The counts.
    """
    out = Seeds()
    for folder in sorted((runs / setting / arm).glob("seed*")):
        if finished(folder):
            out.finished += 1
        elif (folder / "failed.json").exists():
            out.failed += 1
    return out


def ran(root: Path, setting: str) -> list[str]:
    """The arms with a seed folder or a ``status.toml`` line on a setting.

    Parameters
    ----------
    root : Path
        The repository, whose ``runs/`` folder holds the runs.
    setting : str
        The setting.

    Returns
    -------
    list of str
        The arms, sorted.
    """
    folder = root / "runs" / setting
    found = {p.parent.name for p in folder.glob("*/seed*")}
    return sorted(found | set(read_status(root, setting)))


def planned(s: Table, root: Path) -> list[str]:
    """A setting's planned arms, then any other arm that has runs there.

    Parameters
    ----------
    s : dict
        The setting's table in the plan.
    root : Path
        The repository.

    Returns
    -------
    list of str
        The arms the board shows a state for on this setting.
    """
    arms = list(s.get("arms", []))
    off = set(arms) | set(s.get("not_applicable", []))
    return arms + [arm for arm in ran(root, s["name"]) if arm not in off]


def pueue_jobs(status: Table) -> dict[tuple[str, str], str]:
    """Map (setting, arm) to running or queued, from the jobs' labels.

    ``experiments/run.py`` labels each job ``setting · arm · seedN``, with an
    optional ``qN · `` in front.

    Parameters
    ----------
    status : dict
        The output of ``pueue status --json``.

    Returns
    -------
    dict
        The state of each (setting, arm) with a job in flight.
    """
    out: dict[tuple[str, str], str] = {}
    for task in status.get("tasks", {}).values():
        state = task.get("status")
        state = next(iter(state), "") if isinstance(state, dict) else str(state or "")
        state = state.lower()
        parts = [p.strip() for p in (task.get("label") or "").split("·")]
        if parts and parts[0].startswith("q") and parts[0][1:].isdigit():
            parts = parts[1:]
        if len(parts) != 3 or not parts[2].startswith("seed"):
            continue
        key = (parts[0], parts[1])
        if state in PUEUE_RUNNING:
            out[key] = RUNNING
        elif state in PUEUE_WAITING and out.get(key) != RUNNING:
            out[key] = QUEUED
    return out


def scratch_jobs(status: Table) -> dict[tuple[str, str, str], str]:
    """Map (topic, setting, arm) to running or queued, from scratch labels.

    ``run.py --scratch`` labels each job ``scratch · topic · setting · arm ·
    seedN``, with an optional ``qN · `` before the setting.

    Parameters
    ----------
    status : dict
        The output of ``pueue status --json``.

    Returns
    -------
    dict
        The state of each (topic, setting, arm) with a job in flight.
    """
    out: dict[tuple[str, str, str], str] = {}
    for task in status.get("tasks", {}).values():
        state = task.get("status")
        state = next(iter(state), "") if isinstance(state, dict) else str(state or "")
        state = state.lower()
        parts = [p.strip() for p in (task.get("label") or "").split("·")]
        if len(parts) < 2 or parts[0] != "scratch":
            continue
        topic, parts = parts[1], parts[2:]
        if parts and parts[0].startswith("q") and parts[0][1:].isdigit():
            parts = parts[1:]
        if len(parts) != 3 or not parts[2].startswith("seed"):
            continue
        key = (topic, parts[0], parts[1])
        if state in PUEUE_RUNNING:
            out[key] = RUNNING
        elif state in PUEUE_WAITING and out.get(key) != RUNNING:
            out[key] = QUEUED
    return out


def scratch_roots() -> list[Path]:
    """The folders that hold scratch topics: ``$PROLEARN_SCRATCH``, by default
    ``$PROLEARN_CODE/scratch``, and ``$PROLEARN_SCRATCH_MIRROR`` when set.

    Returns
    -------
    list of Path
        The folders, each holding one folder per topic.
    """
    code = Path(os.environ.get("PROLEARN_CODE") or Path.home() / "prolearn-code")
    local = Path(os.environ.get("PROLEARN_SCRATCH") or code / "scratch")
    mirror = os.environ.get("PROLEARN_SCRATCH_MIRROR")
    return [local.expanduser(), *([Path(mirror).expanduser()] if mirror else [])]


def scratch_rows(
    roots: list[Path], names: list[str], jobs: dict[tuple[str, str, str], str]
) -> list[dict[str, Any]]:
    """The Scratch block: one row per topic and arm, one cell per setting it ran.

    A topic in more than one root, such as the Mac and Skipjack, counts the
    seeds of both, and a seed finished on either counts once. A cell is
    running or queued while a job is in flight, then some seeds with the
    finished count, then failed. A setting the topic never ran on that arm
    has no cell.

    Parameters
    ----------
    roots : list of Path
        The folders that hold topics.
    names : list of str
        The board's settings, in column order.
    jobs : dict
        :func:`scratch_jobs`'s result.

    Returns
    -------
    list of dict
        The rows, sorted by topic, then arm.
    """
    # Each seed's folder names, finished and failed, by topic, arm and setting.
    found: dict[tuple[str, str], dict[str, tuple[set[str], set[str]]]] = {}
    for root in roots:
        for runs in sorted(root.glob("*/runs")):
            topic = runs.parent.name
            for name in names:
                for folder in sorted((runs / name).glob("*/seed*")):
                    done = finished(folder)
                    if not (done or (folder / "failed.json").exists()):
                        continue
                    cell = found.setdefault((topic, folder.parent.name), {})
                    ok, bad = cell.setdefault(name, (set(), set()))
                    (ok if done else bad).add(folder.name)
    for topic, name, arm in jobs:
        if name in names:
            found.setdefault((topic, arm), {}).setdefault(name, (set(), set()))
    rows = []
    for topic, arm in sorted(found):
        cells = {}
        for name, (ok, bad) in found[topic, arm].items():
            count = Seeds(finished=len(ok), failed=len(bad - ok))
            job = jobs.get((topic, name, arm))
            if job:
                state = job
            elif count.finished:
                state = PARTIAL
            else:
                state = FAILED
            text = cell_text(state, count, None, None)
            links: list[dict[str, str]] = []
            cells[name] = {"state": state, "text": text, "links": links}
        rows.append({"label": f"{topic} · {arm}", "group": SCRATCH, "cells": cells})
    return rows


def arm_state(
    defined: bool,
    seeds: Seeds,
    target: int | None,
    job: str | None,
    status: str | None,
) -> str:
    """The state of one planned arm on one setting.

    A decision in ``status.toml`` comes first, then all seeds finished, then a
    job in flight, then some seeds finished, then a failed seed, then whether
    the code defines the arm.

    Parameters
    ----------
    defined : bool
        Whether ``ARMS`` defines the arm.
    seeds : Seeds
        Its seeds on the setting.
    target : int or None
        The seeds it should have.
    job : str or None
        ``RUNNING`` or ``QUEUED`` when a pueue job is in flight.
    status : str or None
        Its line in ``status.toml``, such as ``"shown"`` or
        ``"dropped: fails at both slopes"``.

    Returns
    -------
    str
        One of the states.
    """
    if status == SHOWN:
        return SHOWN
    if status and status.startswith(DROPPED):
        return DROPPED
    if seeds.finished and target and seeds.finished >= target:
        return DONE
    if job:
        return job
    if seeds.finished:
        return PARTIAL
    if seeds.failed:
        return FAILED
    return CODED if defined else PLANNED


def cell_text(state: str, seeds: Seeds, target: int | None, status: str | None) -> str:
    """A cell's words: its state, with finished seeds against the target.

    Parameters
    ----------
    state : str
        The cell's state.
    seeds : Seeds
        The arm's seeds on the setting.
    target : int or None
        The seeds it should have.
    status : str or None
        Its line in ``status.toml``, whose reason a dropped arm shows.

    Returns
    -------
    str
        The text.
    """
    text = STATES[state][0]
    if state == DROPPED and status and ":" in status:
        return f"{text}: {status.split(':', 1)[1].strip()}"
    if seeds.finished and state != NOT_APPLICABLE:
        text += f" {seeds.finished}/{target}" if target else f" {seeds.finished}"
    return text


def arm_order(
    arm: str, specs: dict[str, Spec], index: dict[str, int]
) -> tuple[Any, ...]:
    """Sort key: model group, batch before online, time features, ARMS order.

    Parameters
    ----------
    arm : str
        The arm.
    specs : dict
        ``ARMS``.
    index : dict
        Each arm's place in the plan, for arms ``ARMS`` lacks.

    Returns
    -------
    tuple
        The key.
    """
    _, model, mode, time = specs.get(arm) or (None, None, None, None)
    group = next(
        (i for i, (_, models) in enumerate(MODEL_GROUPS) if model in models),
        len(MODEL_GROUPS),
    )
    t = TIME_ORDER.index(time) if time in TIME_ORDER else len(TIME_ORDER)
    order = list(specs).index(arm) if arm in specs else len(specs) + index[arm]
    return (group, mode != "batch", t, order)


def model_group(arm: str, specs: dict[str, Spec]) -> str:
    """The name of an arm's model group, such as "Trees".

    Parameters
    ----------
    arm : str
        The arm.
    specs : dict
        ``ARMS``.

    Returns
    -------
    str
        The group's name, or "Other".
    """
    model = (specs.get(arm) or (None, None))[1]
    return next((g for g, models in MODEL_GROUPS if model in models), "Other")


def board(
    plan: Table,
    code: Code,
    root: Path,
    jobs: dict[tuple[str, str], str],
    now: str,
    scratch: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The board: one row per arm, one column per setting.

    The rows are the arms the plan names, and any arm with runs on a planned
    setting, so a run off the plan still shows. The rows of ``scratch``
    follow them.

    Parameters
    ----------
    plan : dict
        The parsed plan.
    code : Code
        What ``run_settings.py`` defines.
    root : Path
        The repository, whose ``runs/`` folder holds the runs.
    jobs : dict
        :func:`pueue_jobs`'s result.
    now : str
        When the board was written.
    scratch : list of dict, optional
        :func:`scratch_rows`'s result.

    Returns
    -------
    dict
        The board, as the dashboard reads it.
    """
    columns = settings(plan)
    shown = {s["name"]: planned(s, root) for _, s in columns}
    listed = list(
        dict.fromkeys(
            arm
            for _, s in columns
            for arm in [*shown[s["name"]], *s.get("not_applicable", [])]
        )
    )
    index = {arm: i for i, arm in enumerate(listed)}
    decided = {s["name"]: read_status(root, s["name"]) for _, s in columns}
    rows = []
    for arm in sorted(listed, key=lambda a: arm_order(a, code.specs, index)):
        cells = {}
        for _, s in columns:
            name = s["name"]
            if arm in shown[name]:
                seeds = count_seeds(root / "runs", name, arm)
                target = seed_target(plan, name)
                status = decided[name].get(arm)
                state = arm_state(
                    arm in code.specs, seeds, target, jobs.get((name, arm)), status
                )
                issue = s.get("issues", {}).get(arm)
                links = (
                    [{"text": f"issue #{issue}", "url": f"{REPO}/issues/{issue}"}]
                    if issue
                    else []
                )
                text = cell_text(state, seeds, target, status)
                cells[name] = {"state": state, "text": text, "links": links}
            else:
                state = (
                    NOT_APPLICABLE
                    if arm in s.get("not_applicable", [])
                    else NOT_PLANNED
                )
                cells[name] = {"state": state, "text": STATES[state][0], "links": []}
        spec = code.specs.get(arm)
        rows.append(
            {
                "label": spec[0] if spec else arm,
                "arm": arm,
                "group": model_group(arm, code.specs),
                "cells": cells,
            }
        )
    return {
        "schema": SCHEMA,
        "title": "prolearn: arms by experiment",
        "note": "Each cell is the furthest state its arm has reached on that "
        f"setting. Written by experiments/board.py at {now}.",
        "states": [
            {"id": state, "label": label, "color": color}
            for state, (label, color) in STATES.items()
        ],
        "columns": [
            {"id": s["name"], "label": s["label"], "group": f"{e['id']} {e['name']}"}
            for e, s in columns
        ],
        "rows": rows + (scratch or []),
    }


def plan_problems(plan: Table, code: Code, root: Path | None = None) -> list[str]:
    """Plan entries the code does not have, and runs the plan does not list.

    An arm the plan names must be in ``ARMS``, unless the setting's
    ``issues`` table names the issue that proposed it. A setting must be in
    ``SETTINGS``. With ``root``, an arm with runs on a setting must be in the
    setting's ``arms`` or ``not_applicable``.

    Parameters
    ----------
    plan : dict
        The parsed plan.
    code : Code
        What ``run_settings.py`` defines.
    root : Path, optional
        The repository, whose runs are checked against the plan.

    Returns
    -------
    list of str
        One line per problem.
    """
    out = []
    for _, s in settings(plan):
        name = s["name"]
        if name not in code.settings:
            out.append(f"the plan names setting {name}, which SETTINGS lacks")
        for arm in s.get("arms", []):
            if arm not in code.specs and arm not in s.get("issues", {}):
                out.append(
                    f"the plan names arm {arm} on {name}, which ARMS lacks "
                    "and no issue proposes"
                )
            if arm in s.get("not_applicable", []):
                out.append(f"the plan both plans arm {arm} on {name} and marks it N/A")
        for arm in s.get("not_applicable", []):
            if arm not in code.specs:
                out.append(f"the plan marks arm {arm} N/A on {name}, which ARMS lacks")
        if root is not None:
            for arm in planned(s, root)[len(s.get("arms", [])) :]:
                out.append(
                    f"arm {arm} has runs on {name}, which the plan does not list"
                )
    return out


def fetch_pueue() -> Table:
    """``pueue status --json``, or no jobs when pueue is missing or down.

    Returns
    -------
    dict
        pueue's status.
    """
    if not shutil.which("pueue"):
        return {}
    try:
        out = subprocess.run(
            ["pueue", "status", "--json"], check=True, capture_output=True, text=True
        ).stdout
        return json.loads(out)
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        return {}


def write(data: Table, path: Path) -> None:
    """Write the board under a temporary name, then move it into place.

    Parameters
    ----------
    data : dict
        The board.
    path : Path
        Where it goes. Its folder is made if missing.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    """Write the board, and report plan problems on stderr.

    Parameters
    ----------
    argv : list of str, optional
        The command-line arguments.

    Returns
    -------
    int
        0.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, help="the file to write; print if absent")
    args = parser.parse_args(argv)
    plan = tomllib.loads(PLAN.read_text())
    code = parse_runner(RUNNER.read_text())
    for line in plan_problems(plan, code, ROOT):
        print(f"board: {line}", file=sys.stderr)
    now = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    status = fetch_pueue()
    names = [s["name"] for _, s in settings(plan)]
    scratch = scratch_rows(scratch_roots(), names, scratch_jobs(status))
    data = board(plan, code, ROOT, pueue_jobs(status), now, scratch)
    if args.out:
        write(data, args.out)
    else:
        print(json.dumps(data, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

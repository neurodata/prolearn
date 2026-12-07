"""Read the published runs under ``results/``, as the figures draw them.

The experiment scripts import this module from beside them. It is not part of
the package. ``runboard publish`` writes ``results/<setting>/<arm>/seed<N>/``,
one folder per run, in the format ``run_output.py`` writes, less the
predictions and checkpoints:

- ``config.json``: the run's arm and seed, its entry without its ``series``
  as ``run``, the result file's ``setting``, ``reference`` and
  ``resources``, the run's ``environment``, and ``tree``, the git tree of the
  code that ran, which ``publish`` checked is on ``main``.
- ``metrics.jsonl``: one record per checkpoint.

A run is finished when ``metrics.jsonl`` has every checkpoint in
``config.json`` and the folder has no ``failed.json``.

``results/<setting>/status.toml`` marks each arm that has been decided on:
shown, which the docs draw, or dropped with a reason, as in
``"batch-mlp" = "shown"``. An arm missing from it is undecided.
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any

from prolearn.results import _validator

__all__ = [
    "export_result",
    "finished",
    "read_runs",
    "read_status",
    "shown",
    "write_status",
]

FOLDER = "results"
CONFIG_NAME = "config.json"
METRICS_NAME = "metrics.jsonl"
FAILED_NAME = "failed.json"
STATUS_NAME = "status.toml"
SHOWN = "shown"


def _records(folder: Path) -> list[dict[str, Any]]:
    """The run's records, by ``t``."""
    path = folder / METRICS_NAME
    if not path.exists():
        return []
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    return sorted(records, key=lambda record: record["t"])


def finished(folder: str | Path) -> bool:
    """Whether the run in ``folder`` has a record at every checkpoint, and
    did not fail."""
    folder = Path(folder)
    stored = folder / CONFIG_NAME
    if not stored.exists() or (folder / FAILED_NAME).exists():
        return False
    planned = json.loads(stored.read_text())["run"]["checkpoints"]
    reached = {record["t"] for record in _records(folder)}
    return set(planned) <= reached


def read_runs(
    root: str | Path,
    setting: str,
    *,
    only_finished: bool = True,
    with_failed: bool = True,
    arms: Collection[str] | None = None,
) -> dict[str, Any]:
    """A setting's runs, as a result file holds them.

    Parameters
    ----------
    root : str or Path
        The clone, which holds ``results/``.
    setting : str
        The setting's name.
    only_finished : bool, default=True
        Leave out runs that have not reached every checkpoint.
    with_failed : bool, default=True
        Keep runs that raised. Only matters with ``only_finished=False``.
    arms : collection of str, optional
        Keep only these arms' runs. By default, every arm's.

    Returns
    -------
    dict
        The result schema's ``schema_version``. ``setting``, ``reference``
        and ``resources`` from the newest run's ``config.json``. ``runs``,
        each run's entry with its ``environment`` and ``series``, by arm and
        then seed. With no runs, ``runs`` is empty and ``setting``,
        ``reference`` and ``resources`` are missing.
    """
    base = Path(root) / FOLDER / setting
    runs: list[dict[str, Any]] = []
    newest: tuple[float, dict[str, Any]] | None = None
    for stored in sorted(base.glob(f"*/seed*/{CONFIG_NAME}")):
        folder = stored.parent
        if arms is not None and folder.parent.name not in arms:
            continue
        if only_finished and not finished(folder):
            continue
        if not with_failed and (folder / FAILED_NAME).exists():
            continue
        config = json.loads(stored.read_text())
        environment = config.get("environment")
        run = {
            **config["run"],
            **({"environment": environment} if environment is not None else {}),
            "series": _records(folder),
        }
        runs.append(run)
        written = stored.stat().st_mtime
        if newest is None or written > newest[0]:
            newest = (written, config)
    schema = _validator().schema
    assert not isinstance(schema, bool), "the result schema is an object"
    version = schema["properties"]["schema_version"]["const"]
    result: dict[str, Any] = {"schema_version": version}
    if newest is not None:
        config = newest[1]
        result |= {k: config[k] for k in ("setting", "reference", "resources")}
    return {**result, "runs": runs}


def read_status(root: str | Path, setting: str) -> dict[str, str]:
    """Each decided arm of a setting, and its status, from ``status.toml``."""
    path = Path(root) / FOLDER / setting / STATUS_NAME
    if not path.exists():
        return {}
    return tomllib.loads(path.read_text())


def shown(root: str | Path, setting: str) -> set[str]:
    """The arms of a setting that the docs draw."""
    return {arm for arm, v in read_status(root, setting).items() if v == SHOWN}


def write_status(root: str | Path, setting: str, status: dict[str, str]) -> None:
    """Write ``status.toml``, one line per arm, sorted by arm.

    Raises
    ------
    ValueError
        If a status is neither ``shown`` nor ``dropped: <reason>``.
    """
    for arm, value in status.items():
        reason = value.removeprefix("dropped:").strip()
        if value != SHOWN and (not value.startswith("dropped:") or not reason):
            raise ValueError(f"{arm}: {value!r} is not shown or dropped: <reason>")
    path = Path(root) / FOLDER / setting / STATUS_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    # A JSON string is a TOML basic string, so json.dumps quotes both sides.
    path.write_text(
        "".join(
            f"{json.dumps(arm)} = {json.dumps(status[arm])}\n" for arm in sorted(status)
        )
    )


def export_result(
    result: dict[str, Any], root: str | Path, arm_of: Callable[[dict[str, Any]], str]
) -> list[Path]:
    """Write each run of a result file as a published run's folder.

    Parameters
    ----------
    result : dict
        A result file's contents.
    root : str or Path
        The clone, which holds ``results/``.
    arm_of : callable
        Gives a run's arm name, as the experiment script names it, from its
        entry.

    Returns
    -------
    list of Path
        Each run's folder.
    """
    header = {key: result[key] for key in ("setting", "reference", "resources")}
    folders = []
    for entry in result["runs"]:
        run = {k: v for k, v in entry.items() if k not in ("series", "environment")}
        arm = arm_of(entry)
        folder = Path(root) / FOLDER / header["setting"]["name"] / arm
        folder = folder / f"seed{entry['seed']}"
        folder.mkdir(parents=True, exist_ok=True)
        config = {
            "arm": arm,
            "seed": entry["seed"],
            "tree": None,
            "run": run,
            **header,
            "environment": entry.get("environment"),
        }
        (folder / CONFIG_NAME).write_text(json.dumps(config, indent=2))
        (folder / METRICS_NAME).write_text(
            "".join(json.dumps(record) + "\n" for record in entry["series"])
        )
        folders.append(folder)
    return folders

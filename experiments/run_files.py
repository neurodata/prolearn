"""Write each run as files, one per checkpoint, for the results that are pushed.

The experiment scripts import this module from beside them. It is not part of
the package. A results clone holds every run under ``runs/``, one folder per
seed, ``runs/<setting>/<arm>/seed<N>/``:

- ``run.json`` is written when the run starts, and again when it ends. It
  holds ``schema_version``, ``setting``, ``reference``, ``resources`` and
  ``run``, the run's entry without its ``series``. ``run.checkpoints`` lists
  every checkpoint the run will reach.
- ``step-<t>.json`` holds the record of checkpoint ``t``, as the entry's
  ``series`` holds it. ``t`` has 8 digits, as in ``step-00000250.json``.
- ``failed.json`` is written if the run raises. It holds the error and the
  host.

``runs/<setting>/status.toml`` marks each arm that has been decided on: shown,
which the docs draw, or dropped with a reason. An arm missing from it is
undecided. Its lines read ``"batch-mlp" = "shown"`` and
``"batch-mlp-legendre" = "dropped: fails at both slopes"``.

A run is finished when every checkpoint in ``run.checkpoints`` has its step
file. A run that starts clears its folder first, then writes the records of
the checkpoints it resumes from, so a rerun replaces the run before it and a
resumed run keeps its earlier checkpoints. Files are written under a
temporary name that starts with a dot and ends with ``.tmp``, then moved
into place, so a push never takes half a file. With ``push``, each write
also starts a push of the clone, which ``push_runs.spawn`` batches. Numbers
are rounded as
:func:`prolearn.results.write_result` rounds them.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import tomllib
import traceback
import uuid
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any

from push_runs import spawn
from run_folder import _write

from prolearn.results import _rounded, _validator

__all__ = [
    "RunFiles",
    "export_result",
    "finished",
    "read_runs",
    "read_status",
    "shown",
    "write_status",
]

SCHEMA_VERSION = 1
"""The version of the files' format."""

RUN_NAME = "run.json"
FAILED_NAME = "failed.json"


def step_name(t: int) -> str:
    """The name of the file that holds checkpoint ``t``."""
    return f"step-{t:08d}.json"


class RunFiles:
    """The files of one run, in a results clone.

    Parameters
    ----------
    root : str or Path
        The results clone. The run's folder is
        ``<root>/runs/<setting>/<arm>/seed<seed>/``.
    header : dict
        What ``run.json`` holds besides ``run``: ``setting``, with the
        setting's ``name``, and ``reference`` and ``resources``.
    arm : str
        The arm's name, as the experiment script names it.
    seed : int
        The run's seed.
    extra : dict, optional
        Fields added to the run's entry, such as its ``environment``.
    push : bool, default=False
        Start a push of ``root`` after each write, which does not wait for
        it.
    """

    def __init__(
        self,
        root: str | Path,
        header: dict[str, Any],
        arm: str,
        seed: int,
        extra: dict[str, Any] | None = None,
        push: bool = False,
    ) -> None:
        self.root = Path(root)
        self.header = header
        self.extra = extra or {}
        self.push = push
        self.path = (
            Path(root) / "runs" / header["setting"]["name"] / arm / f"seed{seed}"
        )

    def start(self, run: dict[str, Any], records: list[dict[str, Any]]) -> None:
        """Clear the folder, then write ``run.json`` and the records so far.

        Parameters
        ----------
        run : dict
            The run's entry, without ``series``.
        records : list of dict
            The records of the checkpoints the run resumes from, if any.
        """
        if self.path.exists():
            shutil.rmtree(self.path)
        self.path.mkdir(parents=True)
        self._finish(run)
        for record in records:
            self._checkpoint(record)
        self._push()

    def checkpoint(self, record: dict[str, Any]) -> None:
        """Write the record of one checkpoint."""
        self._checkpoint(record)
        self._push()

    def finish(self, run: dict[str, Any]) -> None:
        """Write ``run.json``, with the run's entry as it stands."""
        self._finish(run)
        self._push()

    def _checkpoint(self, record: dict[str, Any]) -> None:
        _write(self.path / step_name(int(record["t"])), _rounded(record))

    def _finish(self, run: dict[str, Any]) -> None:
        entry = {k: v for k, v in {**run, **self.extra}.items() if k != "series"}
        item = {"schema_version": SCHEMA_VERSION, **self.header, "run": entry}
        _write(self.path / RUN_NAME, _rounded(item))

    def _push(self) -> None:
        if self.push:
            spawn(self.root)

    def fail(self, error: BaseException) -> None:
        """Write ``failed.json``, naming the error and the host."""
        _write(
            self.path / FAILED_NAME,
            {
                "error": f"{type(error).__name__}: {error}",
                "traceback": "".join(traceback.format_exception(error)),
                "host": socket.gethostname(),
            },
        )
        self._push()


def _records(folder: Path) -> list[dict[str, Any]]:
    """The records in a run's folder, by checkpoint."""
    records = [json.loads(p.read_text()) for p in folder.glob("step-*.json")]
    return sorted(records, key=lambda record: record["t"])


def finished(folder: str | Path) -> bool:
    """Whether every checkpoint of the run in ``folder`` has its step file,
    and the run did not fail."""
    folder = Path(folder)
    stored = folder / RUN_NAME
    # A run can fail after its last checkpoint, so failed.json outranks the
    # step files.
    if not stored.exists() or (folder / FAILED_NAME).exists():
        return False
    planned = json.loads(stored.read_text())["run"]["checkpoints"]
    return all((folder / step_name(int(t))).exists() for t in planned)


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
        The results clone, which holds ``runs/``.
    setting : str
        The setting's name.
    only_finished : bool, default=True
        Leave out runs that have not reached every checkpoint.
    with_failed : bool, default=True
        Keep runs that raised. Only matters with ``only_finished=False``,
        since a run that raised is not finished.
    arms : collection of str, optional
        Keep only these arms' runs. By default, every arm's.

    Returns
    -------
    dict
        The result schema's ``schema_version``. ``setting``, ``reference``
        and ``resources`` from the newest run's ``run.json``. ``runs``,
        each run's entry with its ``series``, by arm and then seed. With no
        runs, ``runs`` is empty and ``setting``, ``reference`` and
        ``resources`` are missing.
    """
    base = Path(root) / "runs" / setting
    runs: list[dict[str, Any]] = []
    newest: tuple[float, dict[str, Any]] | None = None
    for stored in sorted(base.glob(f"*/seed*/{RUN_NAME}")):
        folder = stored.parent
        if arms is not None and folder.parent.name not in arms:
            continue
        if only_finished and not finished(folder):
            continue
        if not with_failed and (folder / FAILED_NAME).exists():
            continue
        item = json.loads(stored.read_text())
        runs.append({**item["run"], "series": _records(folder)})
        written = stored.stat().st_mtime
        if newest is None or written > newest[0]:
            newest = (written, item)
    schema = _validator().schema
    assert not isinstance(schema, bool), "the result schema is an object"
    version = schema["properties"]["schema_version"]["const"]
    result: dict[str, Any] = {"schema_version": version}
    if newest is not None:
        item = newest[1]
        result |= {k: item[k] for k in ("setting", "reference", "resources")}
    return {**result, "runs": runs}


STATUS_NAME = "status.toml"
SHOWN = "shown"
DROPPED = "dropped"


def read_status(root: str | Path, setting: str) -> dict[str, str]:
    """Each decided arm of a setting, and its status, from ``status.toml``."""
    path = Path(root) / "runs" / setting / STATUS_NAME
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
        reason = value.removeprefix(f"{DROPPED}:").strip()
        if value != SHOWN and (not value.startswith(f"{DROPPED}:") or not reason):
            raise ValueError(f"{arm}: {value!r} is not shown or dropped: <reason>")
    path = Path(root) / "runs" / setting / STATUS_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    # A JSON string is a TOML basic string, so json.dumps quotes both sides.
    text = "".join(
        f"{json.dumps(arm)} = {json.dumps(status[arm])}\n" for arm in sorted(status)
    )
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def export_result(
    result: dict[str, Any], root: str | Path, arm_of: Callable[[dict[str, Any]], str]
) -> list[Path]:
    """Write each run of a result file as the files of a finished run.

    Parameters
    ----------
    result : dict
        A result file's contents.
    root : str or Path
        The results clone.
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
    for run in result["runs"]:
        files = RunFiles(root, header, arm_of(run), run["seed"])
        files.start(run, run["series"])
        folders.append(files.path)
    return folders

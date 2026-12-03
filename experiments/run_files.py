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

A run is finished when every checkpoint in ``run.checkpoints`` has its step
file. A run that starts clears its folder first, then writes the records of
the checkpoints it resumes from, so a rerun replaces the run before it and a
resumed run keeps its earlier checkpoints. Files are written under a
temporary name that starts with a dot and ends with ``.tmp``, then moved
into place, so a push never takes half a file. Numbers are rounded as
:func:`prolearn.results.write_result` rounds them.
"""

from __future__ import annotations

import json
import shutil
import socket
import traceback
from pathlib import Path
from typing import Any

from run_folder import _write

from prolearn.results import _rounded

__all__ = ["RunFiles", "finished", "read_runs"]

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
    """

    def __init__(
        self,
        root: str | Path,
        header: dict[str, Any],
        arm: str,
        seed: int,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.header = header
        self.extra = extra or {}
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
        self.finish(run)
        for record in records:
            self.checkpoint(record)

    def checkpoint(self, record: dict[str, Any]) -> None:
        """Write the record of one checkpoint."""
        _write(self.path / step_name(int(record["t"])), _rounded(record))

    def finish(self, run: dict[str, Any]) -> None:
        """Write ``run.json``, with the run's entry as it stands."""
        entry = {k: v for k, v in {**run, **self.extra}.items() if k != "series"}
        item = {"schema_version": SCHEMA_VERSION, **self.header, "run": entry}
        _write(self.path / RUN_NAME, _rounded(item))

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


def _records(folder: Path) -> list[dict[str, Any]]:
    """The records in a run's folder, by checkpoint."""
    records = [json.loads(p.read_text()) for p in folder.glob("step-*.json")]
    return sorted(records, key=lambda record: record["t"])


def finished(folder: str | Path) -> bool:
    """Whether every checkpoint of the run in ``folder`` has its step file."""
    folder = Path(folder)
    stored = folder / RUN_NAME
    if not stored.exists():
        return False
    planned = json.loads(stored.read_text())["run"]["checkpoints"]
    return all((folder / step_name(int(t))).exists() for t in planned)


def read_runs(
    root: str | Path, setting: str, *, only_finished: bool = True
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

    Returns
    -------
    dict
        ``setting``, ``reference`` and ``resources`` from the newest run's
        ``run.json``, and ``runs``, each run's entry with its ``series``, by
        arm and then seed. With no runs, ``runs`` is empty and the rest is
        missing.
    """
    base = Path(root) / "runs" / setting
    runs: list[dict[str, Any]] = []
    newest: tuple[float, dict[str, Any]] | None = None
    for stored in sorted(base.glob(f"*/seed*/{RUN_NAME}")):
        folder = stored.parent
        if only_finished and not finished(folder):
            continue
        item = json.loads(stored.read_text())
        runs.append({**item["run"], "series": _records(folder)})
        written = stored.stat().st_mtime
        if newest is None or written > newest[0]:
            newest = (written, item)
    result: dict[str, Any] = {}
    if newest is not None:
        item = newest[1]
        result = {key: item[key] for key in ("setting", "reference", "resources")}
    return {**result, "runs": runs}

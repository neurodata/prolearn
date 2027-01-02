"""Write each run as one folder of JSON and JSON Lines files.

The experiment scripts import this module from beside them. It is not part of
the package. A run's folder is ``<root>/<setting>/<arm>/seed<N>/``:

- ``config.json`` names the run: its arm and seed, its entry without
  its ``series``, which holds the hyperparameters, the git state and every
  checkpoint the run will reach, the header of a result file, whose
  ``setting`` holds the setting's name and parameters, the
  environment, and ``tree``, the git tree of the prolearn code that ran, from
  ``$RUNBOARD_TREE``. It is written when the run starts, and again when it
  ends. A resumed run keeps the tree, resources and environment of the
  attempt that wrote its first lines, and lists the trees of later attempts
  that differ as ``resumed_tree``.
- ``metrics.jsonl`` holds one line per checkpoint, the checkpoint's record as
  the entry's ``series`` holds it.
- ``predictions.jsonl`` holds one line per checkpoint, ``{"t": ...,
  "predictions": [...], "instantaneous": [...]}``, with the prediction, a label
  or a number, for each future drawn from ``t``, in the order of the futures'
  rows, and of each sample of step ``t``, or ``null`` when the step has no
  instantaneous
  risk. The labels come from the setting and the seed, so any error-based
  metric can be computed again without a rerun.
- ``checkpoints/`` is the run's `run_folder.RunFolder`, which saves each
  checkpoint so a stopped run can resume.
- ``failed.json``, written only when the run raises, names the error and the
  host. A run that starts again removes it.

A run is finished when ``metrics.jsonl`` has a line for every checkpoint in
``config.json``. A run that starts keeps the lines of the checkpoints it
resumes from and drops the rest, so a rerun replaces the run before it. Each
line is flushed to disk as it is appended. A line cut short by a crash is
dropped when the run starts again.
"""

from __future__ import annotations

import json
import os
import socket
import traceback
import uuid
from pathlib import Path
from typing import Any

from run_folder import _sync_folder, _write

__all__ = ["RunOutput"]

CONFIG_NAME = "config.json"
METRICS_NAME = "metrics.jsonl"
PREDICTIONS_NAME = "predictions.jsonl"
CHECKPOINTS_NAME = "checkpoints"
FAILED_NAME = "failed.json"
TREE_ENV = "RUNBOARD_TREE"
"""Set by ``runboard launch`` to the git tree of the code a job runs."""


def _lines(path: Path) -> list[dict[str, Any]]:
    """The whole lines of a JSON Lines file, without a last line cut short."""
    if not path.exists():
        return []
    items = []
    for line in path.read_text().splitlines():
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return items


def _rewrite(path: Path, items: list[dict[str, Any]]) -> None:
    """Write ``items`` as JSON Lines under a temporary name, then move it
    into place."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(temporary, "x") as file:
            for item in items:
                file.write(json.dumps(item, allow_nan=False) + "\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    _sync_folder(path.parent)


def _append(path: Path, item: dict[str, Any]) -> None:
    """Append one line, and flush it to disk."""
    with open(path, "a") as file:
        file.write(json.dumps(item, allow_nan=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


class RunOutput:
    """The folder of one run.

    Parameters
    ----------
    root : str or Path
        The folder that holds every run's folder.
    header : dict
        A result file's ``setting``, ``reference`` and ``resources``.
    slug : str
        The arm.
    seed : int
        The seed.
    extra : dict, optional
        More keys for ``config.json``, such as ``environment``.
    """

    def __init__(
        self,
        root: str | Path,
        header: dict[str, Any],
        slug: str,
        seed: int,
        extra: dict[str, Any] | None = None,
    ) -> None:
        name = header["setting"]["name"]
        self.path = Path(root) / name / slug / f"seed{seed}"
        self.header = header
        self.slug = slug
        self.seed = seed
        self.extra = extra or {}
        self._config_now: dict[str, Any] | None = None

    @property
    def checkpoints(self) -> Path:
        """The run's `run_folder.RunFolder`."""
        return self.path / CHECKPOINTS_NAME

    def _config(self, run: dict[str, Any]) -> dict[str, Any]:
        return {
            "arm": self.slug,
            "seed": self.seed,
            "tree": os.environ.get(TREE_ENV) or None,
            "run": run,
            **self.header,
            **self.extra,
        }

    def start(self, run: dict[str, Any], restored: list[dict[str, Any]]) -> None:
        """Write the config, and keep the lines of the restored checkpoints.

        Parameters
        ----------
        run : dict
            The run's entry, without its ``series``.
        restored : list of dict
            The records of the checkpoints the run resumes from.
        """
        self.path.mkdir(parents=True, exist_ok=True)
        config = self._config(run)
        stored = self.path / CONFIG_NAME
        if restored and stored.exists():
            # The restored lines came from an earlier attempt, so the config
            # keeps that attempt's tree, resources and environment, and lists
            # the trees of later attempts that differ.
            first = json.loads(stored.read_text())
            for key in ("tree", "resources", *self.extra):
                if key in first:
                    config[key] = first[key]
            trees = list(first.get("resumed_tree", []))
            now = os.environ.get(TREE_ENV) or None
            if now != first.get("tree") and now not in trees:
                trees.append(now)
            if trees:
                config["resumed_tree"] = trees
        self._config_now = config
        if not restored:
            # First, so a stop here leaves no old lines under the new config.
            (self.path / METRICS_NAME).unlink(missing_ok=True)
            _sync_folder(self.path)
        _write(stored, config)
        (self.path / FAILED_NAME).unlink(missing_ok=True)
        _rewrite(self.path / METRICS_NAME, restored)
        kept = {int(record["t"]) for record in restored}
        latest: dict[int, dict[str, Any]] = {}
        for item in _lines(self.path / PREDICTIONS_NAME):
            if int(item["t"]) in kept:
                latest[int(item["t"])] = item
        _rewrite(self.path / PREDICTIONS_NAME, [latest[t] for t in sorted(latest)])

    def predictions(self, item: dict[str, Any]) -> None:
        """Append one checkpoint's predictions, as
        `evaluate_over_time`'s ``on_predictions`` gets them."""
        _append(self.path / PREDICTIONS_NAME, item)

    def checkpoint(self, record: dict[str, Any]) -> None:
        """Append one checkpoint's record."""
        _append(self.path / METRICS_NAME, record)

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

    def finish(self, run: dict[str, Any]) -> None:
        """Write the config again, with what the run learned as it ran, such
        as ``resumed_git``. It keeps the provenance :meth:`start` wrote."""
        config = self._config_now or self._config(run)
        _write(self.path / CONFIG_NAME, {**config, "run": run})

"""Save a run at each checkpoint, so a stopped run can resume.

The experiment scripts import this module from beside them. It is not part of
the package: the package gives the hooks a resume needs, the ``resume``
argument of `evaluate_over_time` and the meter's ``state_dict``, and this
module decides where a run is saved.

A run folder holds ``config.json``, which names the run, and one
``step-NNNNNNNN/`` folder per saved checkpoint. Each holds
``checkpoint.json``, with the checkpoint's record, the meter's training totals
and the git state of the code that wrote it, unrounded. A save writes the
marker ``.done`` last, so a folder without it is a save cut short, and a
resume skips it. Each file, and the folder that holds it, is flushed to disk
before the marker is written, so after a power loss a marker never stands
without its checkpoint. A save retried at a step whose folder is there already takes
a new name, ``step-NNNNNNNN-1``, and never writes over an earlier attempt.
Files are written under a temporary name and moved into place with
:func:`os.replace`.

``config.json`` is written once, by the run's first attempt, and keeps its
git state. A later attempt must describe the same run in every other field,
or it is refused. A lock held while the folder is open stops two jobs from
running one run at once.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Self

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

__all__ = ["RunFolder"]

CONFIG_NAME = "config.json"
"""The run's description, beside its ``step-*/`` folders."""

CHECKPOINT_NAME = "checkpoint.json"
"""A saved checkpoint's record, meter totals and git state."""

MARKER = ".done"
"""Written last, so its presence marks a finished save."""

LOCK_NAME = ".lock"
"""Held while a job runs the run."""


def _order(name: str) -> tuple[int, int]:
    """``(step, attempt)`` from a folder name such as ``step-00000050-1``."""
    step, _, attempt = name.removeprefix("step-").partition("-")
    return int(step), int(attempt or 0)


def _sync_folder(path: Path) -> None:
    """Flush a folder's entries to disk, so a rename or a new file in it
    survives a power loss. Windows cannot open a folder to flush it."""
    if sys.platform == "win32":  # pragma: no cover, CI runs on Linux
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sync_tree(root: Path) -> None:
    """Flush every file under ``root``, and every folder, to disk."""
    for folder, _, names in os.walk(root):
        for name in names:
            with open(Path(folder) / name, "rb") as file:
                os.fsync(file.fileno())
        _sync_folder(Path(folder))


def _write(path: Path, item: Any) -> None:
    """Write ``item`` as JSON under a temporary name, then move it into place.

    The file is flushed before the rename, and its folder after, so after a
    power loss the file holds all of ``item`` or is not there.
    """
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(temporary, "x") as file:
            json.dump(item, file, indent=2, allow_nan=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    _sync_folder(path.parent)


def _without_git(config: dict[str, Any]) -> dict[str, Any]:
    """``config`` without its git state, at the top or in its ``run``."""
    kept = {key: value for key, value in config.items() if key != "git"}
    if isinstance(kept.get("run"), dict):
        kept["run"] = {k: v for k, v in kept["run"].items() if k != "git"}
    return kept


class RunFolder:
    """A run's folder of saved checkpoints.

    Open it with ``with``, which takes its lock. The lock is released when
    the block ends.

    Parameters
    ----------
    path : str or Path
        The run's folder. Missing folders are created.
    config : dict
        What names the run, as JSON. It may hold ``git``, at the top or in a
        ``run`` entry, which may differ between attempts.
    fresh : bool, default=False
        Remove the run's saved checkpoints and its config first, so the run
        starts over.

    Raises
    ------
    RuntimeError
        On entry, if another job holds the run's lock.
    ValueError
        On entry, if the folder's config names another run.
    """

    def __init__(
        self, path: str | Path, config: dict[str, Any], *, fresh: bool = False
    ) -> None:
        self.path = Path(path)
        self.config = config
        self.fresh = fresh
        self._lock: IO[str] | None = None

    def __enter__(self) -> Self:
        """Take the lock, start over if ``fresh``, and check the config."""
        self.path.mkdir(parents=True, exist_ok=True)
        lock = open(self.path / LOCK_NAME, "a+")
        try:
            _try_lock(lock, self.path)
            if self.fresh:
                self.clear()
            stored = self.path / CONFIG_NAME
            if stored.exists():
                saved = json.loads(stored.read_text())
                if _without_git(saved) != _without_git(self.config):
                    raise ValueError(
                        f"{self.path} holds another run's checkpoints. "
                        "Start over to remove them"
                    )
                self.config = saved
            else:
                _write(stored, self.config)
        except BaseException:
            lock.close()
            raise
        self._lock = lock
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release the lock."""
        if self._lock is not None:
            self._lock.close()
            self._lock = None

    def clear(self) -> None:
        """Remove the config and every saved checkpoint, but keep the lock."""
        for item in self.path.iterdir():
            if item.name == LOCK_NAME:
                continue
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()

    def save(
        self,
        step: int,
        checkpoint: dict[str, Any],
        files: Callable[[Path], object] | None = None,
    ) -> Path:
        """Save one checkpoint, and mark it finished.

        Parameters
        ----------
        step : int
            The checkpoint's step.
        checkpoint : dict
            What to save, as JSON.
        files : callable, optional
            Called with the checkpoint's folder to write files of its own
            there, such as a learner's state. They are flushed to disk with
            the rest before the marker is written.

        Returns
        -------
        Path
            The checkpoint's folder.
        """
        base = f"step-{step:08d}"
        attempts = [
            _order(item.name)[1]
            for item in self.path.glob(f"{base}*")
            if item.name == base or item.name.startswith(f"{base}-")
        ]
        attempt = max(attempts, default=-1) + 1
        folder = self.path / (base if attempt == 0 else f"{base}-{attempt}")
        folder.mkdir()
        _sync_folder(self.path)
        _write(folder / CHECKPOINT_NAME, checkpoint)
        if files is not None:
            files(folder)
            _sync_tree(folder)
        # The marker goes down only after the checkpoint is on disk, and is
        # flushed itself, so a marker never survives without its checkpoint.
        with open(folder / MARKER, "x") as marker:
            os.fsync(marker.fileno())
        _sync_folder(folder)
        return folder

    def folders(self) -> list[Path]:
        """The finished checkpoints' folders, oldest first, the latest attempt
        at each step.

        Returns
        -------
        list of Path
            One folder per step.
        """
        latest: dict[int, tuple[int, Path]] = {}
        for marker in self.path.glob(f"step-*/{MARKER}"):
            step, attempt = _order(marker.parent.name)
            if step not in latest or attempt > latest[step][0]:
                latest[step] = (attempt, marker.parent)
        return [latest[step][1] for step in sorted(latest)]

    def finished(self) -> list[dict[str, Any]]:
        """The finished checkpoints, oldest first, the latest attempt at each step.

        Returns
        -------
        list of dict
            Each checkpoint as :meth:`save` got it.
        """
        return [
            json.loads((folder / CHECKPOINT_NAME).read_text())
            for folder in self.folders()
        ]

    def remove(self) -> None:
        """Remove the whole folder, once the run's result is saved elsewhere."""
        shutil.rmtree(self.path)


def _try_lock(lock: IO[str], path: Path) -> None:
    """Take ``lock`` at once, or raise if another job holds it."""
    try:
        if sys.platform == "win32":  # pragma: no cover, CI runs on Linux
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        raise RuntimeError(f"another job is running the run in {path}") from error

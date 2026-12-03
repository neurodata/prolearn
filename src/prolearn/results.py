"""Save and load result files.

A result file is JSON that records every run on one setting, every arm and
seed. ``setting`` names the setting and its parameters, ``reference`` gives
the Bayes and chance levels or why they are missing, ``resources`` holds the
energy source, the hardware, library versions, git commit and environment of
the file's first runs, and ``runs`` lists the runs. The environment gives
torch's thread count and the hash of ``uv.lock``. Each run names its
algorithm, family, time features, mode, seed and checkpoints, and its
``series`` holds one record per checkpoint. Arms added later append their
runs, and a run may record its own ``git`` commit and ``environment``, in
the shape of those in ``resources``. The
file stores no summaries over seeds: plotting computes them. The JSON Schema
``result.schema.json``, shipped with the package, fixes the fields.

:func:`write_result` rounds the numbers, then validates before it writes, so
no invalid file is saved. Each float keeps 4 significant figures, a float
under ``1e-12`` in absolute value is written as 0, a whole-number float is
kept as it is, and the total training FLOPs are written as an integer.
Means, such as the inference FLOPs per sample, stay floats. More digits than
these would claim precision the estimates lack.
It writes a new file in the same folder and renames it into place, so a
reader sees the old file or the new one, never part of one.
:func:`add_runs` adds runs to a file under a lock, so jobs that run at once
on one setting each keep their runs. :func:`read_result` validates what it
reads.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import sys
import uuid
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any

import jsonschema

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

__all__ = ["add_runs", "read_result", "write_result"]

SCHEMA_FILE = "result.schema.json"

SIGNIFICANT_FIGURES = 4
"""Significant figures each float in a result file keeps."""

ZERO = 1e-12
"""A float smaller than this in absolute value is written as 0."""

COUNTS = frozenset(
    {
        "train_flops",
        "updates",
        "state_bytes",
        "parameters",
        "model_bytes",
        "peak_memory_bytes",
        "device_peak_memory_bytes",
        "python_peak_memory_bytes",
        "worker_peak_memory_bytes",
        "input_tokens",
        "cached_input_tokens",
        "cache_write_input_tokens",
        "output_tokens",
        "reasoning_output_tokens",
        "api_calls",
        "bad_replies",
        "failed_calls",
        "unlabeled_samples",
    }
)
"""Readings that are totals of discrete things, written as integers.

Of these, only the training FLOPs are floats today: an estimate, such as a
forest's, may be fractional.
"""


@cache
def _validator() -> jsonschema.Draft202012Validator:
    schema = json.loads(files("prolearn").joinpath(SCHEMA_FILE).read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def _run_key(run: dict[str, Any]) -> tuple[Any, ...]:
    """The arm and seed of a run, which no two runs in a file share."""
    return tuple(
        run[field] for field in ("algorithm", "family", "time_features", "mode", "seed")
    )


def _validate(result: dict[str, Any]) -> None:
    """Check ``result`` against the schema and the rules it cannot express.

    Raises
    ------
    ValueError
        If the result is invalid. The message lists every error found.
    """
    errors = [
        f"{'/'.join(map(str, error.absolute_path)) or '(top)'}: {error.message}"
        for error in sorted(_validator().iter_errors(result), key=str)
    ]
    if not errors:
        seen: set[tuple[Any, ...]] = set()
        for i, run in enumerate(result["runs"]):
            times = [record["t"] for record in run["series"]]
            if times != run["checkpoints"]:
                errors.append(f"runs/{i}/series: the records' t must equal checkpoints")
            if any(later <= earlier for earlier, later in itertools.pairwise(times)):
                errors.append(f"runs/{i}/checkpoints: must increase strictly")
            key = _run_key(run)
            if key in seen:
                errors.append(f"runs/{i}: repeats the arm and seed of an earlier run")
            seen.add(key)
    if errors:
        raise ValueError("invalid result:\n" + "\n".join(errors))


def _round_float(value: float) -> float:
    """``value`` to :data:`SIGNIFICANT_FIGURES`, or 0 when under :data:`ZERO`."""
    if not math.isfinite(value):
        return value  # left for json.dumps to refuse
    if abs(value) < ZERO:
        return 0.0
    if value.is_integer():
        return value  # exact already, and maybe in an integer field
    rounded = float(f"{value:.{SIGNIFICANT_FIGURES}g}")
    # Near the largest float, rounding up overflows, so keep the value.
    return rounded if math.isfinite(rounded) else value


def _rounded(item: Any, key: str | None = None) -> Any:
    """A copy of ``item`` with its numbers rounded as :func:`write_result` does.

    ``key`` names the field that holds ``item``, so a reading in
    :data:`COUNTS` has its value written as an integer.
    """
    if isinstance(item, dict):
        rounded = {name: _rounded(value, name) for name, value in item.items()}
        value = item.get("value")
        reading = item.keys() == {"value", "status"}
        counted = key in COUNTS and reading and isinstance(value, float)
        if counted and math.isfinite(value):
            rounded["value"] = round(value)
        return rounded
    if isinstance(item, (list, tuple)):
        return [_rounded(value) for value in item]
    if isinstance(item, float):
        return _round_float(item)
    return item


def _refuse_constant(name: str) -> None:
    """Refuse NaN and Infinity, which JSON does not allow."""
    raise ValueError(f"invalid result:\n(top): {name} is not JSON compliant")


def write_result(path: str | Path, result: dict[str, Any]) -> Path:
    """Round a result's numbers, validate it and save it as JSON.

    Each float keeps 4 significant figures, and a float under ``1e-12`` in
    absolute value is written as 0. The total training FLOPs, a count, are
    written as an integer, as are the other counts if they come as floats. A
    float that is a whole number is kept as it is, since it holds no rounding
    noise and may sit in an integer field. ``result`` itself is not changed.

    Parameters
    ----------
    path : str or Path
        Where to save it. Missing parent folders are created.
    result : dict
        The result, with ``schema_version``, ``setting``, ``reference``,
        ``resources`` and ``runs``.

    Returns
    -------
    Path
        The path written.

    Raises
    ------
    ValueError
        If the result is invalid, before or after rounding. Nothing is written.
    """
    # Validate before rounding, so rounding cannot make an invalid value
    # valid, and after, in case it makes a valid one invalid.
    _validate(result)
    result = _rounded(result)
    _validate(result)
    try:
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    except TypeError as error:
        raise ValueError(f"invalid result:\n(top): {error}") from error
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A new file follows the umask, as one opened in place would, and a
    # replacement keeps the mode of the file it replaces.
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(temporary, "x") as file:
            file.write(text)
        if path.exists():
            os.chmod(temporary, path.stat().st_mode)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return path


@contextmanager
def _locked(path: Path) -> Generator[None]:
    """Hold an exclusive lock on ``path`` while the block runs.

    The lock is taken on ``<name>.lock`` beside the file, since the file
    itself is replaced, not rewritten. It is released when the lock file is
    closed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "a+") as lock:
        if sys.platform == "win32":  # pragma: no cover, CI runs on Linux
            lock.seek(0)
            while True:
                # LK_LOCK gives up after about 10 seconds, so try again.
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    continue
        else:
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def add_runs(
    path: str | Path,
    runs: list[dict[str, Any]],
    new: dict[str, Any],
    drop: Callable[[dict[str, Any]], bool] | None = None,
    restart: bool = False,
) -> Path:
    """Add runs to a result file, under a lock, and save it.

    The file is read, changed and written while a lock beside it is held, so
    two jobs that add runs to one file at once each keep their runs. Runs
    are only added and dropped, so a job never loses runs another job added
    while it ran.

    Parameters
    ----------
    path : str or Path
        The result file. Missing parent folders are created.
    runs : list of dict
        The runs to add, after the file's.
    new : dict
        The result to start the file with when there is none. Its runs come
        before ``runs``.
    drop : callable, optional
        Takes a run already in the file, and returns True to drop it before
        the new runs are added.
    restart : bool, default=False
        Start the file from ``new`` even when there is one, so the file's
        runs are dropped. The lock is still taken, so a job adding runs at
        the same time does not write the old runs back.

    Returns
    -------
    Path
        The path written.

    Raises
    ------
    ValueError
        If a new run repeats the arm and seed of a run the file keeps, or the
        result is otherwise invalid. Nothing is written.

    Notes
    -----
    A run in the file without its own ``git`` commit takes the file's, so it
    keeps its commit when runs from other commits join it.
    """
    path = Path(path)
    with _locked(path):
        result = read_result(path) if path.exists() and not restart else new
        kept = [run for run in result["runs"] if drop is None or not drop(run)]
        for run in kept:
            run.setdefault("git", result["resources"]["git"])
        present = {_run_key(run) for run in kept}
        repeated = sorted(
            f"{run['algorithm']} seed {run['seed']}"
            for run in runs
            if _run_key(run) in present
        )
        if repeated:
            raise ValueError(f"{path.name} already has runs of " + ", ".join(repeated))
        return write_result(path, {**result, "runs": [*kept, *runs]})


def read_result(path: str | Path) -> dict[str, Any]:
    """Load a result file and validate it.

    Parameters
    ----------
    path : str or Path
        The file to read.

    Returns
    -------
    dict
        The result.

    Raises
    ------
    ValueError
        If the file holds an invalid result.
    """
    result = json.loads(Path(path).read_text(), parse_constant=_refuse_constant)
    if not isinstance(result, dict):
        raise ValueError("invalid result:\n(top): must be a JSON object")
    _validate(result)
    return result

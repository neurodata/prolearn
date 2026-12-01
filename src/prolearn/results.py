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

:func:`write_result` validates before it writes, so no invalid file is saved.
:func:`read_result` validates what it reads.
"""

from __future__ import annotations

import itertools
import json
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any

import jsonschema

__all__ = ["read_result", "write_result"]

SCHEMA_FILE = "result.schema.json"


@cache
def _validator() -> jsonschema.Draft202012Validator:
    schema = json.loads(files("prolearn").joinpath(SCHEMA_FILE).read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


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
            key = tuple(
                run[field]
                for field in ("algorithm", "family", "time_features", "mode", "seed")
            )
            if key in seen:
                errors.append(f"runs/{i}: repeats the arm and seed of an earlier run")
            seen.add(key)
    if errors:
        raise ValueError("invalid result:\n" + "\n".join(errors))


def _refuse_constant(name: str) -> None:
    """Refuse NaN and Infinity, which JSON does not allow."""
    raise ValueError(f"invalid result:\n(top): {name} is not JSON compliant")


def write_result(path: str | Path, result: dict[str, Any]) -> Path:
    """Validate a result and save it as JSON.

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
        If the result is invalid. Nothing is written.
    """
    _validate(result)
    try:
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    except TypeError as error:
        raise ValueError(f"invalid result:\n(top): {error}") from error
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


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

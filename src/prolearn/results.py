"""Save and load result files.

A result file is JSON that records one run of one learner on one setting:
``run`` describes it, ``series`` holds one record per checkpoint,
``reference`` gives the Bayes and chance levels or why they are missing, and
``resources`` holds the meter's totals, the hardware, library versions and git
commit. The JSON Schema ``result.schema.json``, shipped with the package,
fixes the fields.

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
        times = [record["t"] for record in result["series"]]
        if times != result["run"]["checkpoints"]:
            errors.append("series: the records' t must equal run/checkpoints")
        if any(later <= earlier for earlier, later in itertools.pairwise(times)):
            errors.append("run/checkpoints: must increase strictly")
        last = {k: v for k, v in result["series"][-1].items() if k in _READINGS}
        if result["resources"]["totals"] != last:
            errors.append("resources/totals: must repeat the last record's readings")
    if errors:
        raise ValueError("invalid result:\n" + "\n".join(errors))


_READINGS = frozenset(
    {
        "train_flops",
        "train_seconds",
        "train_joules",
        "updates",
        "inference_flops",
        "inference_seconds",
        "inference_joules",
        "peak_memory_bytes",
        "device_peak_memory_bytes",
        "python_peak_memory_bytes",
        "state_bytes",
    }
)


def write_result(path: str | Path, result: dict[str, Any]) -> Path:
    """Validate a result and save it as JSON.

    Parameters
    ----------
    path : str or Path
        Where to save it. Missing parent folders are created.
    result : dict
        The result, with ``schema_version``, ``run``, ``series``,
        ``reference`` and ``resources``.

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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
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
    result = json.loads(Path(path).read_text())
    if not isinstance(result, dict):
        raise ValueError("invalid result:\n(top): must be a JSON object")
    _validate(result)
    return result

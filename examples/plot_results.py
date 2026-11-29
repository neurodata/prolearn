"""
Draw figures from result files
==============================

Write a synthetic result file for one setting, with two arms of one family,
one with time features and one without. Then draw risk over time, prospective
risk against cumulative training FLOPs, and the paired per-seed differences.

The risks here are made up, so the figures show only how plotting works.
"""

import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from prolearn.plotting import plot_paired_differences, plot_risk
from prolearn.resources import ResourceMeter
from prolearn.results import read_result, write_result

checkpoints = [20, 50, 100, 200, 500, 1000, 2000, 5000]
rng = np.random.default_rng(0)


def reading(value: float) -> dict[str, Any]:
    """A reading the meter would label measured."""
    return {"value": value, "status": "measured"}


def absent() -> dict[str, Any]:
    """A reading the meter did not take."""
    return {"value": None, "status": "absent"}


def make_run(
    algorithm: str, time_features: str | None, seed: int, floor: float
) -> dict[str, Any]:
    """One seed of one arm, with risk falling from chance toward ``floor``."""
    series = []
    for i, t in enumerate(checkpoints):
        risk = floor + (0.5 - floor) * np.exp(-t / 500) + rng.normal(0, 0.02)
        risk = float(np.clip(risk, 0, 1))
        series.append(
            {
                "t": t,
                "prospective_risk": risk,
                "instantaneous_risk": risk,
                "train_flops": reading(1e6 * t),
                "train_seconds": reading(1e-3 * t),
                "train_joules": absent(),
                "updates": reading(i + 1),
                "inference_flops": reading(1e3),
                "inference_seconds": reading(1e-6),
                "inference_joules": absent(),
                "peak_memory_bytes": reading(1e8),
                "device_peak_memory_bytes": absent(),
                "python_peak_memory_bytes": absent(),
                "state_bytes": reading(1e4),
            }
        )
    return {
        "algorithm": algorithm,
        "family": "batch MLP",
        "time_features": time_features,
        "mode": "batch",
        "seed": seed,
        "checkpoints": checkpoints,
        "series": series,
    }


with ResourceMeter() as meter:
    resources = meter.resources()
runs = [
    make_run(name, features, seed, floor)
    for name, features, floor in [
        ("MLP with time", "harmonic", 0.12),
        ("MLP without time", None, 0.3),
    ]
    for seed in range(5)
]
path = write_result(
    Path(tempfile.mkdtemp()) / "synthetic.json",
    {
        "schema_version": 2,
        "setting": {"name": "synthetic", "params": {}},
        "reference": {"bayes": {"value": 0.1}, "chance": {"value": 0.5}},
        "resources": resources,
        "runs": runs,
    },
)
result = read_result(path)

# %%
# Risk over time
# --------------
# The arm with time features is solid and the arm without is dashed. With one
# family, both are red.

figure, caption = plot_risk(result)
print(caption)

# %%
# Prospective risk against computation
# ------------------------------------

figure, caption = plot_risk(result, against="train_flops")

# %%
# Paired differences
# ------------------
# Each seed's difference is taken before the median, so the panel shows how
# often time features help on the same data.

figure, caption = plot_paired_differences(result)
print(caption)

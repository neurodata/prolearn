"""Run the MLP, batch and online, with and without time, on a task that flips.

The label is the sign of x, flipped in every second block of 20 steps, as in
the synthetic panel of Fig. 2 in De Silva et al. (NeurIPS 2024). Writes one
result file, holding every arm and seed, as
``docs/experiments/results/periodic.json``, or under the folder given as the
first argument. Each seed draws one stream of T + H steps, the same for every
arm, so their risks pair by seed. At each checkpoint the arm is scored on
K continuations: the stream's next H steps, and K - 1 drawn fresh. Run from
the repo root:

    uv run --extra torch python experiments/run_periodic.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np

from prolearn.datasets import make_periodic
from prolearn.model_selection import evaluate_over_time
from prolearn.nn import TorchMLPClassifier
from prolearn.preprocessing import SinusoidalTimeFeatures
from prolearn.prospective import ProspectiveClassifier
from prolearn.resources import ResourceMeter
from prolearn.results import write_result
from prolearn.weights import UniformWeights

RESULTS = Path(__file__).resolve().parents[1] / "docs" / "experiments" / "results"
N_STEPS = 1200
PERIOD = 20
HORIZON = 200
N_FUTURES = 100
BUFFER_SIZE = 8
LEARNING_RATE = 0.1
ONLINE_RATE_INIT = 0.3
ONLINE_RATE_MIN = 0.01
SEEDS = range(3)
# Every 50 steps from 0 to T, since the time axis is linear.
CHECKPOINTS = list(range(0, N_STEPS + 1, 50))
SETTING = "periodic"
ARMS: dict[str, tuple[str, Literal["batch", "online"], str | None]] = {
    "batch-mlp-harmonic": ("Pro-MLP", "batch", "harmonic"),
    "batch-mlp": ("MLP", "batch", None),
    "online-mlp-harmonic": ("Pro-OMLP", "online", "harmonic"),
    "online-mlp": ("OMLP", "online", None),
}


def split_stream(seed: int) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Draw one stream of T + H steps, and split it into past and futures.

    The learner trains on steps 1 to T. At checkpoint c it is scored on K
    continuations of H steps: future 0 is the stream's own steps c + 1 to
    c + H, and futures 1 to K - 1 are drawn fresh from step c on. The task
    depends on the step alone, so the stream's state at c is c itself.
    """
    X, y, t, fresh = make_periodic(
        N_STEPS + HORIZON,
        PERIOD,
        checkpoints=CHECKPOINTS,
        horizon=HORIZON,
        n_futures=N_FUTURES - 1,
        random_state=seed,
    )
    rows = np.concatenate([np.arange(c, c + HORIZON) for c in CHECKPOINTS])
    own = {
        "X": X[rows],
        "y": y[rows],
        "t": t[rows],
        "checkpoint": np.repeat(np.asarray(CHECKPOINTS), HORIZON),
        "future": np.zeros(rows.size, dtype=np.int64),
    }
    fresh = {**fresh, "future": fresh["future"] + 1}
    merged = {key: np.concatenate([own[key], fresh[key]]) for key in own}
    order = np.lexsort((merged["t"], merged["future"], merged["checkpoint"]))
    futures = {key: value[order] for key, value in merged.items()}
    return X[:N_STEPS], y[:N_STEPS], t[:N_STEPS], futures


def run(slug: str, seed: int) -> dict[str, Any]:
    """Run one arm on one seed, and return its run for the setting's file."""
    algorithm, mode, time_features = ARMS[slug]
    X, y, t, futures = split_stream(seed)
    model = TorchMLPClassifier(
        learning_rate_init=LEARNING_RATE if mode == "batch" else ONLINE_RATE_INIT,
        learning_rate="constant" if mode == "batch" else "invscaling",
        learning_rate_min=0.0 if mode == "batch" else ONLINE_RATE_MIN,
        early_stopping=mode == "batch",
        random_state=seed,
    )
    features = SinusoidalTimeFeatures() if time_features else None
    learner = ProspectiveClassifier(model, features)
    with ResourceMeter(torch_flops=True) as meter:
        series = evaluate_over_time(
            learner,
            X,
            y,
            t,
            futures,
            UniformWeights(HORIZON),
            mode=mode,
            buffer_size=BUFFER_SIZE,
            meter=meter,
        )
    return {
        "algorithm": algorithm,
        "family": f"{mode} MLP",
        "time_features": time_features,
        "mode": mode,
        "seed": seed,
        "checkpoints": CHECKPOINTS,
        "checkpoint_spacing": "linear",
        "weights": "uniform",
        "horizon": HORIZON,
        "n_futures": N_FUTURES,
        **({"buffer_size": BUFFER_SIZE} if mode == "online" else {}),
        **(
            {
                "max_iter": model.max_iter,
                "tol": model.tol,
                "n_iter_no_change": model.n_iter_no_change,
                "early_stopping": "prospective",
                "validation_fraction": model.validation_fraction,
            }
            if mode == "batch"
            else {}
        ),
        **(
            {"learning_rate": "constant", "learning_rate_init": LEARNING_RATE}
            if mode == "batch"
            else {
                "learning_rate": "invscaling",
                "learning_rate_init": ONLINE_RATE_INIT,
                "power_t": 0.5,
                "learning_rate_min": ONLINE_RATE_MIN,
            }
        ),
        "hidden_layer_sizes": list(model.hidden_layer_sizes),
        "series": series,
    }


def main() -> None:
    """Run every arm and seed, then write the setting's file.

    Every run finishes, and the git state is read, before the file is written,
    so a new result file does not mark the checkout dirty.
    """
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS
    with ResourceMeter() as meter:
        resources = meter.resources()
    result = {
        "schema_version": 2,
        "setting": {
            "name": SETTING,
            "params": {"n_steps": N_STEPS, "period": PERIOD},
        },
        "reference": {
            "bayes": {"value": 0.0},
            "chance": {"value": 0.5},
        },
        "resources": resources,
        "runs": [run(slug, seed) for slug in ARMS for seed in SEEDS],
    }
    print(write_result(out / f"{SETTING}.json", result))


if __name__ == "__main__":
    main()

"""Run the MLP, batch and online, with and without time, on two binary streams.

Writes one result file per stream, holding every arm and seed, as
``docs/experiments/results/<setting>.json``, or under the folder given as the
first argument. Each seed draws the same stream and futures for both arms, so
their risks pair by seed. Run from the repo root:

    uv run --extra torch python experiments/run_binary.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Literal

from prolearn.datasets import make_bernoulli
from prolearn.model_selection import evaluate_over_time
from prolearn.nn import TorchMLPClassifier
from prolearn.preprocessing import SinusoidalTimeFeatures
from prolearn.prospective import ProspectiveClassifier
from prolearn.resources import ResourceMeter
from prolearn.results import write_result
from prolearn.weights import UniformWeights

RESULTS = Path(__file__).resolve().parents[1] / "docs" / "experiments" / "results"
N_STEPS = 20
P = 0.2
HORIZON = 200
N_FUTURES = 100
BUFFER_SIZE = 8
# Both rates run once on these two settings, to choose one for the rest.
LEARNING_RATES = (0.1, 0.01)
SEEDS = range(5)
# t = 0, then 10 points spaced on a log scale from 1 to T, without repeats.
CHECKPOINTS = [0, *sorted({round(N_STEPS ** (i / 9)) for i in range(10)})]
SETTINGS = {"bernoulli": False, "alternating-bernoulli": True}
ARMS: dict[str, tuple[str, Literal["batch", "online"], str | None]] = {
    "batch-mlp-harmonic": ("batch MLP with time", "batch", "harmonic"),
    "batch-mlp": ("batch MLP without time", "batch", None),
    "online-mlp-harmonic": ("online MLP with time", "online", "harmonic"),
    "online-mlp": ("online MLP without time", "online", None),
}


def run(alternating: bool, slug: str, rate: float, seed: int) -> dict[str, Any]:
    """Run one arm on one seed, and return its run for the setting's file."""
    algorithm, mode, time_features = ARMS[slug]
    X, y, t, futures = make_bernoulli(
        N_STEPS,
        P,
        alternating=alternating,
        checkpoints=CHECKPOINTS,
        horizon=HORIZON,
        n_futures=N_FUTURES,
        random_state=seed,
    )
    model = TorchMLPClassifier(learning_rate=rate, random_state=seed)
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
        "algorithm": f"{algorithm}, rate {rate}",
        "family": f"{mode} MLP",
        "time_features": time_features,
        "mode": mode,
        "seed": seed,
        "checkpoints": CHECKPOINTS,
        "checkpoint_spacing": "log",
        "weights": "uniform",
        "horizon": HORIZON,
        "n_futures": N_FUTURES,
        **({"buffer_size": BUFFER_SIZE} if mode == "online" else {}),
        **(
            {
                "max_iter": model.max_iter,
                "tol": model.tol,
                "n_iter_no_change": model.n_iter_no_change,
            }
            if mode == "batch"
            else {}
        ),
        "learning_rate": rate,
        "hidden_layer_sizes": list(model.hidden_layer_sizes),
        "series": series,
    }


def main() -> None:
    """Run every setting, arm and seed, then write one file per setting.

    Every run finishes, and the git state is read, before any file is
    written, so a new result file does not mark the checkout dirty.
    """
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS
    with ResourceMeter() as meter:
        resources = meter.resources()
    results = {
        setting: {
            "schema_version": 2,
            "setting": {
                "name": setting,
                "params": {"n_steps": N_STEPS, "p": P, "alternating": alternating},
            },
            "reference": {
                "bayes": {"value": min(P, 1 - P)},
                "chance": {"value": 0.5},
            },
            "resources": resources,
            "runs": [
                run(alternating, slug, rate, seed)
                for rate in LEARNING_RATES
                for slug in ARMS
                for seed in SEEDS
            ],
        }
        for setting, alternating in SETTINGS.items()
    }
    for setting, result in results.items():
        print(write_result(out / f"{setting}.json", result))


if __name__ == "__main__":
    main()

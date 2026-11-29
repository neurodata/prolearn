"""Run the online MLP, with and without time features, on two binary streams.

Writes one result file per stream, arm and seed under
``docs/experiments/results/<setting>/``, or under the folder given as the
first argument. Each seed draws the same stream and futures for both arms, so
their risks pair by seed. Run from the repo root:

    uv run --extra torch python experiments/run_binary.py

A result file records whether the checkout had uncommitted changes, and
untracked result files count. To record a clean checkout, write to a folder
outside it, then copy the files in.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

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
LEARNING_RATE = 0.1
SEEDS = range(5)
CHECKPOINTS = list(range(N_STEPS + 1))
SETTINGS = {"bernoulli": False, "alternating-bernoulli": True}
ARMS = {
    "online-mlp-harmonic": ("online MLP with time", "harmonic"),
    "online-mlp": ("online MLP without time", None),
}


def run(setting: str, alternating: bool, slug: str, seed: int, out: Path) -> Path:
    """Run one arm on one seed and write its result file."""
    algorithm, time_features = ARMS[slug]
    X, y, t, futures = make_bernoulli(
        N_STEPS,
        P,
        alternating=alternating,
        checkpoints=CHECKPOINTS,
        horizon=HORIZON,
        n_futures=N_FUTURES,
        random_state=seed,
    )
    model = TorchMLPClassifier(learning_rate=LEARNING_RATE, random_state=seed)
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
            buffer_size=BUFFER_SIZE,
            meter=meter,
        )
        resources = meter.resources()
    result: dict[str, Any] = {
        "schema_version": 1,
        "run": {
            "setting": {
                "name": setting,
                "params": {"n_steps": N_STEPS, "p": P, "alternating": alternating},
            },
            "algorithm": algorithm,
            "family": "online MLP",
            "time_features": time_features,
            "mode": "online",
            "seed": seed,
            "checkpoints": CHECKPOINTS,
            "checkpoint_spacing": "linear",
            "weights": "uniform",
            "horizon": HORIZON,
            "n_futures": N_FUTURES,
            "buffer_size": BUFFER_SIZE,
            "learning_rate": LEARNING_RATE,
            "hidden_layer_sizes": list(model.hidden_layer_sizes),
        },
        "series": series,
        "reference": {
            "bayes": {"value": min(P, 1 - P)},
            "chance": {"value": 0.5},
        },
        "resources": resources,
    }
    return write_result(out / setting / f"{slug}-seed{seed}.json", result)


def main() -> None:
    """Run every setting, arm and seed."""
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS
    for setting, alternating in SETTINGS.items():
        for slug in ARMS:
            for seed in SEEDS:
                print(run(setting, alternating, slug, seed, out))


if __name__ == "__main__":
    main()

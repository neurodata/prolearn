"""Run the MLP and the trees, with and without time, on two binary streams.

The MLP runs batch and online. The gradient-boosted trees (GBT) run batch.

Writes one result file per stream, holding every arm and seed, as
``docs/experiments/results/<setting>.json``, or under the folder given as the
first argument. Each seed draws the same stream and futures for both arms, so
their risks pair by seed. Run from the repo root:

    uv run --all-extras python experiments/run_binary.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Literal

from prolearn.datasets import make_bernoulli
from prolearn.ensemble import HistGradientBoostingClassifier
from prolearn.model_selection import evaluate_over_time
from prolearn.nn import TorchMLPClassifier
from prolearn.preprocessing import SinusoidalTimeFeatures
from prolearn.prospective import ProspectiveClassifier
from prolearn.resources import ResourceMeter
from prolearn.results import write_result
from prolearn.weights import UniformWeights

RESULTS = Path(__file__).resolve().parents[1] / "docs" / "experiments" / "results"
N_STEPS = 200
P = 0.2
HORIZON = 200
N_FUTURES = 100
BUFFER_SIZE = 8
LEARNING_RATE = 0.1
ONLINE_RATE_INIT = 0.3
ONLINE_RATE_MIN = 0.01
SEEDS = range(100)
# t = 0, then 10 points spaced on a log scale from 1 to T, without repeats.
CHECKPOINTS = [0, *sorted({round(N_STEPS ** (i / 9)) for i in range(10)})]
SETTINGS = {"bernoulli": False, "alternating-bernoulli": True}
ARMS: dict[str, tuple[str, Literal["batch", "online"], str | None]] = {
    "batch-mlp-harmonic": ("Pro-MLP", "batch", "harmonic"),
    "batch-mlp": ("MLP", "batch", None),
    "online-mlp-harmonic": ("Pro-OMLP", "online", "harmonic"),
    "online-mlp": ("OMLP", "online", None),
    "batch-gbt-harmonic": ("Pro-GBT", "batch", "harmonic"),
    "batch-gbt": ("GBT", "batch", None),
}


def stream(alternating: bool, seed: int) -> tuple[Any, Any, Any, Any]:
    """The seed's stream and futures, the same for every arm."""
    return make_bernoulli(
        N_STEPS,
        P,
        alternating=alternating,
        checkpoints=CHECKPOINTS,
        horizon=HORIZON,
        n_futures=N_FUTURES,
        random_state=seed,
    )


def evaluate(
    learner: Any, mode: Any, alternating: bool, seed: int, **meter: Any
) -> Any:
    """Run a learner through the seed's stream, metered."""
    X, y, t, futures = stream(alternating, seed)
    with ResourceMeter(**meter) as resource_meter:
        return evaluate_over_time(
            learner,
            X,
            y,
            t,
            futures,
            UniformWeights(HORIZON),
            mode=mode,
            buffer_size=BUFFER_SIZE,
            meter=resource_meter,
        )


def shared(slug: str, seed: int) -> dict[str, Any]:
    """The fields of a run that every arm records."""
    algorithm, mode, time_features = ARMS[slug]
    return {
        "algorithm": algorithm,
        "time_features": time_features,
        "mode": mode,
        "seed": seed,
        "checkpoints": CHECKPOINTS,
        "checkpoint_spacing": "log",
        "weights": "uniform",
        "horizon": HORIZON,
        "n_futures": N_FUTURES,
    }


def run_gbt(alternating: bool, slug: str, seed: int) -> dict[str, Any]:
    """Run one tree arm on one seed, and return its run for the setting's file."""
    _, mode, time_features = ARMS[slug]
    model = HistGradientBoostingClassifier(
        early_stopping=True, flops="exact", random_state=seed
    )
    features = SinusoidalTimeFeatures() if time_features else None
    series = evaluate(ProspectiveClassifier(model, features), mode, alternating, seed)
    return {
        **shared(slug, seed),
        "family": "batch GBT",
        "max_iter": model.max_iter,
        "learning_rate": model.learning_rate,
        "max_leaf_nodes": model.max_leaf_nodes,
        "min_samples_leaf": model.min_samples_leaf,
        "max_bins": model.max_bins,
        "early_stopping": "prospective",
        "validation_fraction": model.validation_fraction,
        "flops": model.flops,
        "series": series,
    }


def run(alternating: bool, slug: str, seed: int) -> dict[str, Any]:
    """Run one arm on one seed, and return its run for the setting's file."""
    if "gbt" in slug:
        return run_gbt(alternating, slug, seed)
    _, mode, time_features = ARMS[slug]
    model = TorchMLPClassifier(
        learning_rate_init=LEARNING_RATE if mode == "batch" else ONLINE_RATE_INIT,
        learning_rate="constant" if mode == "batch" else "invscaling",
        learning_rate_min=0.0 if mode == "batch" else ONLINE_RATE_MIN,
        early_stopping=mode == "batch",
        random_state=seed,
    )
    features = SinusoidalTimeFeatures() if time_features else None
    learner = ProspectiveClassifier(model, features)
    series = evaluate(learner, mode, alternating, seed, torch_flops=True)
    return {
        **shared(slug, seed),
        "family": f"{mode} MLP",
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
            "runs": [run(alternating, slug, seed) for slug in ARMS for seed in SEEDS],
        }
        for setting, alternating in SETTINGS.items()
    }
    for setting, result in results.items():
        print(write_result(out / f"{setting}.json", result))


if __name__ == "__main__":
    main()

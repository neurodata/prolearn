"""Run the MLPs, the trees, the Transformers and the GRUs, with and without
time, on a task that changes over time.

Five settings, after Bai et al. (AGI 2025):

- ``periodic-poisson``, Fig. 2: the label is the sign of x, flipped in every
  second block of P = 10 steps, with a Poisson(1) number of samples per step.
- ``periodic-single``: the same task, with one sample per step.
- ``linear-drift``, Fig. 3: two classes whose intervals drift by 0.1 per
  step and never return, with 20 samples per step. It adds MLP arms with
  polynomial time features, which can extend a trend.
- ``linear-drift-steep``: the same task with a slope of 0.4. It runs every
  learner arm of the periodic settings as well. The forecasters read one
  value per step, so they do not run on it.
- ``linear-drift-steep-single``: steep drift with one sample per step, so
  the forecasters run on drift, beside the batch and online MLPs.

Writes one result file per setting, holding every arm and seed, as
``checkpoints/results/<setting>.json``, or under the folder given as the
second argument. The docs draw from ``runs/``, which ``--export`` writes.
With ``--arms``, it runs only the named arms and appends their runs to the
setting's file, or starts the file if it has none.
``--seeds`` does the same for the named seeds, so one setting's runs can
split across jobs that run at once. With ``--replace`` as well, it first
drops the earlier runs of those arms and seeds from the file. Jobs that run
at once on one setting each keep their runs, unless one runs without
``--arms`` or ``--seeds``, which starts a new file in place of the setting's.
Every run records the git commit it ran at. Each seed draws one stream of
T + H steps, the same for every arm, so their risks pair by seed. At each
checkpoint the arm is scored on K continuations: the stream's next H steps,
and K - 1 drawn fresh. Run from the repo root, naming the setting:

    uv run --extra torch --extra plot python experiments/run_settings.py \
        periodic-poisson --arms batch-gbt-harmonic,batch-gbt
    uv run --extra torch --extra plot python experiments/run_settings.py \
        periodic-poisson --arms batch-mlp,online-mlp --replace
    uv run --extra torch --extra plot python experiments/run_settings.py \
        linear-drift
    uv run --extra torch --extra plot python experiments/run_settings.py \
        linear-drift --arms batch-mlp --seeds 0
    uv run --extra torch --extra benchmarks --extra plot \
        python experiments/run_settings.py periodic-poisson \
        --arms online-arf-harmonic,online-arf
    uv run --extra torch --extra benchmarks --extra plot \
        python experiments/run_settings.py periodic-single \
        --arms batch-mlp-harmonic,batch-mlp

``--progress`` defaults to the environment variable ``PROLEARN_PROGRESS``,
when it is set and not empty, and ``--progress ""`` turns it off. If the
writer it names cannot be imported, the script stops before any run starts.
For example, to track every run with a tracker installed on its own:

    export PROLEARN_PROGRESS=tracker:writer
    uv run --extra torch --extra plot --with /path/to/tracker \
        python experiments/run_settings.py periodic-poisson

Each run saves its checkpoints as it goes, in a run folder under ``--runs``,
by default ``$PROLEARN_RUNS``, or ``checkpoints/`` in the repo. Point it outside the
worktree, so a run outlives its worktree. Run the same command again after a
stop, and each run picks up after its last saved checkpoint, and each
finished run is not run again. A batch learner is refit to that checkpoint,
and an online learner loads the state it saved there. ``--fresh`` starts
every run over. The run folders are removed once their runs are in the
result file.

``--track-as`` names the setting a progress writer files the runs under, in
place of the setting's name, and its run names follow with ``/`` as ``-``.

``--export`` names a results clone. Each run is written there as it goes,
one file per checkpoint, under ``runs/<setting>/<arm>/seed<N>/``, in the
format ``run_files.py`` describes. A rerun of an arm and seed replaces its
folder. ``push_runs.py`` pushes the new files from the clone, and a dashboard
that watches the clone redraws the figures from them.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import os
import shutil
import signal
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
from run_files import RunFiles
from run_folder import RunFolder
from scipy.stats import poisson

from prolearn.benchmarks import (
    ARFClassifier,
    AstraClassifier,
    Chronos2Classifier,
    DeepARClassifier,
    GemmaClassifier,
    QwenClassifier,
    WorkerClassifier,
)
from prolearn.datasets import make_linear_drift, make_periodic, make_xor_trunk
from prolearn.ensemble import HistGradientBoostingClassifier
from prolearn.model_selection import evaluate_over_time
from prolearn.nn import (
    TorchGRUClassifier,
    TorchMLPClassifier,
    TorchTransformerClassifier,
)
from prolearn.plotting import MARKERS, arm_styles
from prolearn.preprocessing import PolynomialTimeFeatures, SinusoidalTimeFeatures
from prolearn.prospective import ProspectiveClassifier
from prolearn.resources import ResourceMeter, hardware
from prolearn.results import add_runs, read_result
from prolearn.weights import UniformWeights

# Where result files go when no folder is named: gitignored, since the docs
# draw from runs/, which --export writes.
RESULTS = Path(__file__).resolve().parents[1] / "checkpoints" / "results"
N_FUTURES = 100
BUFFER_SIZE = 8
LEARNING_RATE = 0.3
ONLINE_SOLVER = "adagrad"
ONLINE_RATE = 0.1
SEEDS = range(5)
PROGRESS_ENV = "PROLEARN_PROGRESS"
RUNS_ENV = "PROLEARN_RUNS"
# Where run folders go when $PROLEARN_RUNS is not set: gitignored. The
# repo's runs/ holds the results pushed from each machine instead.
RUNS = Path(__file__).resolve().parents[1] / "checkpoints"
# The parameters that set how a worker runs, not what it computes.
LAUNCH_PARAMS = ("benchmarks_dir", "timeout", "log_file")
# The factor on nanochat's rates for the Transformers: its rates, unscaled.
TRANSFORMER_RATE_SCALE = 1.0
# Queries per online Transformer or GRU step: the latest 64 samples, which span more
# than one task block, so the model reads the task from the context.
ONLINE_QUERIES = 64
# Each setting's generator and its own arguments, length, samples per step,
# horizon, checkpoint spacing and arms. Checkpoints are evenly spaced, since
# the time axis is linear.

def make_xor_trunk_unrotated(*args: Any, rotate: bool = False, **kwargs: Any) -> Any:
    """XOR Trunk with its rotation undone, for scratch runs only (#281).

    ``x = Q z``, so ``x Q = z``: the samples are Trunk's own coordinates. An
    orthogonal map keeps every distance, so the Bayes risk is unchanged.
    """
    from prolearn.datasets._synthetic import _haar_rotation

    out = make_xor_trunk(*args, **kwargs)
    if rotate:
        return out
    q = _haar_rotation(kwargs["n_features"], kwargs.get("rotation_state", 999))
    out = (out[0] @ q, *out[1:])
    if len(out) == 4:
        out[3]["X"] = out[3]["X"] @ q
    return out



def make_xor_trunk_toeplitz(
    n_steps: int,
    n_features: int = 51,
    *,
    mean_scale: float = 0.5,
    noise_scale: float = 1.0,
    rho: float = 0.9,
    samples_per_step: Any = 1,
    checkpoints: Any = None,
    horizon: int | None = None,
    n_futures: int | None = None,
    random_state: Any = None,
) -> Any:
    """XOR Trunk with covariance S T S, T_ij = rho^|i-j|, unrotated. Scratch (#281).

    S holds Trunk's standard deviations, so rho = 0 is unrotated XOR Trunk.
    """
    from prolearn.datasets._synthetic import (
        _future_index,
        _repeat_by_count,
        _xor_trunk_moments,
    )

    index = _future_index(checkpoints, horizon, n_futures, n_steps)
    mean, flipped, variance = _xor_trunk_moments(n_features, mean_scale, noise_scale)
    i = np.arange(n_features)
    toeplitz = rho ** np.abs(i[:, None] - i[None, :])
    root = np.sqrt(variance)[:, None] * np.linalg.cholesky(toeplitz)
    rng = np.random.default_rng(random_state)

    def draw(steps: Any) -> Any:
        n = steps.size
        y = rng.integers(0, 2, n)
        sign = np.where(rng.random(n) < 0.5, -1.0, 1.0)
        centers = np.where(y[:, None] == 0, mean, flipped) * sign[:, None]
        z = centers + rng.standard_normal((n, n_features)) @ root.T
        return z, y.astype(np.int64)

    (t,) = _repeat_by_count(
        samples_per_step, rng, np.arange(1, n_steps + 1, dtype=np.int64)
    )
    X, y = draw(t)
    if index is None:
        return X, y, t
    checkpoint, future, future_t = _repeat_by_count(samples_per_step, rng, *index)
    future_X, future_y = draw(future_t)
    futures = {"X": future_X, "y": future_y, "t": future_t,
               "checkpoint": checkpoint, "future": future}
    return X, y, t, futures


SETTINGS: dict[str, dict[str, Any]] = {
    "periodic-poisson": {
        "generator": make_periodic,
        "params": {"period": 10},
        "n_steps": 500,
        "samples_per_step": poisson(1),
        "horizon": 200,
        "arms": [
            "batch-mlp-harmonic",
            "batch-mlp",
            "online-mlp-harmonic",
            "online-mlp",
            "batch-gbt-harmonic",
            "batch-gbt",
            "online-arf-harmonic",
            "online-arf",
            "batch-transformer-harmonic",
            "batch-transformer-rotary",
            "batch-transformer",
            "online-transformer-harmonic",
            "online-transformer-rotary",
            "online-transformer",
            "batch-gru",
            "online-gru",
            "batch-mlp-monomial-ahead",
            "batch-mlp-legendre-ahead",
            "batch-gbt-monomial-ahead",
            "batch-transformer-monomial-ahead",
            "online-mlp-monomial-ahead",
            "online-transformer-monomial-ahead",
            "online-arf-monomial-ahead",
            "batch-qwen",
            "batch-gemma",
            "batch-astra",
            "batch-transformer-small-harmonic",
            "batch-transformer-small-monomial-ahead",
            "batch-transformer-small-rotary",
            "batch-mlp-fourier-monomial-ahead",
        ],
    },
    "linear-drift": {
        "generator": make_linear_drift,
        "params": {"slope": 0.1},
        "n_steps": 500,
        "samples_per_step": 20,
        "horizon": 50,
        "arms": [
            "batch-mlp-harmonic",
            "batch-mlp",
            "online-mlp-harmonic",
            "online-mlp",
            "batch-mlp-monomial-ahead",
            "batch-mlp-legendre-ahead",
            # Rotary steps give relative position without a trend feature.
            "batch-transformer-rotary",
        ],
    },
    "linear-drift-steep": {
        "generator": make_linear_drift,
        "params": {"slope": 0.4},
        "n_steps": 500,
        "samples_per_step": 20,
        "horizon": 50,
        "arms": [
            "batch-mlp-harmonic",
            "batch-mlp",
            "online-mlp-harmonic",
            "online-mlp",
            "batch-mlp-monomial-ahead",
            "batch-mlp-legendre-ahead",
            "batch-transformer-harmonic",
            "batch-transformer-rotary",
            "online-mlp-monomial-ahead",
            "online-mlp-legendre-ahead",
            "batch-transformer",
            "batch-transformer-monomial-ahead",
            "batch-gbt-harmonic",
            "batch-gbt",
            "batch-gbt-monomial-ahead",
            "online-arf-harmonic",
            "online-arf",
            "online-transformer-harmonic",
            "online-transformer-rotary",
            "online-transformer",
            "batch-gru",
            "online-gru",
            "batch-transformer-small-harmonic",
            "batch-transformer-small-rotary",
            "batch-transformer-small",
            "batch-transformer-small-monomial-ahead",
            "online-transformer-monomial-ahead",
            "online-arf-monomial-ahead",
            "batch-mlp-fourier-monomial-ahead",
            "batch-qwen",
        ],
    },
    "linear-drift-steep-single": {
        "generator": make_linear_drift,
        "params": {"slope": 0.4},
        "n_steps": 500,
        "samples_per_step": 1,
        "horizon": 50,
        "arms": [
            "batch-mlp-monomial-ahead",
            "batch-mlp-harmonic",
            "batch-mlp",
            "online-mlp-monomial-ahead",
            "online-mlp",
            "batch-chronos2",
            "batch-deepar",
            "batch-deepar-small",
        ],
    },
    "periodic-single": {
        "generator": make_periodic,
        "params": {"period": 10},
        "n_steps": 500,
        "samples_per_step": 1,
        "horizon": 200,
        "arms": [
            "batch-mlp-harmonic",
            "batch-mlp",
            "online-mlp-harmonic",
            "online-mlp",
            "batch-gbt-harmonic",
            "batch-gbt",
            "online-arf-harmonic",
            "online-arf",
            "batch-transformer-harmonic",
            "batch-transformer-rotary",
            "batch-transformer",
            "online-transformer-harmonic",
            "online-transformer-rotary",
            "online-transformer",
            "batch-gru",
            "online-gru",
            "batch-chronos2",
            "batch-deepar",
            "batch-deepar-small",
            "batch-transformer-small-harmonic",
            "batch-transformer-small-rotary",
            "batch-transformer-small",
            "batch-transformer-small-rotary-context64",
            "batch-astra",
            "batch-qwen",
            "batch-gemma",
        ],
    },
    # Rotated XOR Trunk, on which each family's recipe is tuned (#281, #286).
    # Samples are i.i.d. across steps, so the risk at t = T averages
    # K x H = 20,000 fresh samples. Every linear rule scores chance. The Bayes
    # risk has no closed form: 0.1304 is the Bayes rule's error on 2 million
    # draws. Runs here stop after 30 epochs without a better held-out loss.
    "xor-trunk": {
        "generator": make_xor_trunk,
        "params": {
            "n_features": 51,
            "mean_scale": 0.5,
            "noise_scale": 1.0,
            "rotation_state": 999,
        },
        "n_steps": 500,
        "samples_per_step": 1,
        "horizon": 200,
        "bayes": 0.1304,
        "patience": 30,
        "arms": [
            "batch-mlp-adagrad-0.03",
            "batch-transformer-small-muon-1",
            "batch-gbt-0.01-7leaves",
            "batch-gbt-0.01-31leaves",
            "batch-gbt-0.01-127leaves",
            "batch-gbt-0.03-7leaves",
            "batch-gbt-0.03-31leaves",
            "batch-gbt-0.03-127leaves",
            "batch-gbt-0.1-7leaves",
            "batch-gbt-0.1-31leaves",
            "batch-gbt-0.1-127leaves",
            "batch-gbt-0.3-7leaves",
            "batch-gbt-0.3-31leaves",
            "batch-gbt-0.3-127leaves",
            "batch-gbt-1-7leaves",
            "batch-gbt-1-31leaves",
            "batch-gbt-1-127leaves",
            "batch-gru-small-sgd-0.01",
            "batch-gru-small-sgd-0.03",
            "batch-gru-small-sgd-0.1",
            "batch-gru-small-sgd-0.3",
            "batch-gru-small-sgd-1",
            "batch-gru-small-adagrad-0.003",
            "batch-gru-small-adagrad-0.01",
            "batch-gru-small-adagrad-0.03",
            "batch-gru-small-adagrad-0.1",
            "batch-gru-small-adagrad-0.3",
            "batch-gru-small-adamw-0.0001",
            "batch-gru-small-adamw-0.0003",
            "batch-gru-small-adamw-0.001",
            "batch-gru-small-adamw-0.003",
            "batch-gru-small-adamw-0.01",
            "batch-gru-small-adagrad-1",
            "batch-gru-small-adamw-0.03",
            "batch-ydf-default",
            "batch-ydf-better-default",
            "batch-ydf-benchmark-rank1",
            "batch-ydf-oblique-e1-d1",
            "batch-ydf-oblique-e1-d2",
            "batch-ydf-oblique-e1-d3",
            "batch-ydf-oblique-e1-d4",
            "batch-ydf-oblique-e1-d5",
            "batch-ydf-oblique-e1.5-d1",
            "batch-ydf-oblique-e1.5-d2",
            "batch-ydf-oblique-e1.5-d3",
            "batch-ydf-oblique-e1.5-d4",
            "batch-ydf-oblique-e1.5-d5",
            "batch-ydf-oblique-e2-d1",
            "batch-ydf-oblique-e2-d2",
            "batch-ydf-oblique-e2-d3",
            "batch-ydf-oblique-e2-d4",
            "batch-ydf-oblique-e2-d5",
            "batch-ydf-oblique-e2-d10",
            "batch-ydf-oblique-e2-d20",
            "batch-ydf-oblique-e2-d51",
            "batch-ydf-oblique-e2.5-d5",
            "batch-ydf-oblique-e2.5-d10",
            "batch-ydf-oblique-e2.5-d20",
            "batch-ydf-oblique-e2.5-d51",
            "batch-ydf-oblique-e3-d5",
            "batch-ydf-oblique-e3-d10",
            "batch-ydf-oblique-e3-d20",
            "batch-ydf-oblique-e3-d51",
            "batch-ydf-oblique-e3.5-d5",
            "batch-ydf-oblique-e3.5-d10",
            "batch-ydf-oblique-e3.5-d20",
            "batch-ydf-oblique-n51-d3",
            "batch-ydf-oblique-n100-d3",
            "batch-ydf-oblique-n200-d3",
            "batch-ydf-oblique-n500-d3",
            "batch-ydf-oblique-n1000-d3",
            "batch-ydf-oblique-n2000-d3",
            "batch-ydf-oblique-n5000-d3",
            "batch-ydf-oblique-n10000-d3",
            "batch-ydf-oblique-n20000-d3",
            "batch-ydf-oblique-n50000-d3",
            "batch-ydf-oblique-n100000-d3",
            "batch-ydf-oblique-n51-d10",
            "batch-ydf-oblique-n100-d10",
            "batch-ydf-oblique-n200-d10",
            "batch-ydf-oblique-n500-d10",
            "batch-ydf-oblique-n1000-d10",
            "batch-ydf-oblique-n2000-d10",
            "batch-ydf-oblique-n5000-d10",
            "batch-ydf-oblique-n10000-d10",
            "batch-ydf-oblique-n20000-d10",
            "batch-ydf-oblique-n50000-d10",
            "batch-ydf-oblique-n100000-d10",
            "batch-ydf-rf-n51-d10",
            "batch-ydf-rf-n100-d10",
            "batch-ydf-rf-n200-d10",
            "batch-ydf-rf-n500-d10",
            "batch-ydf-rf-n1000-d10",
            "batch-ydf-rf-n2000-d10",
            "batch-ydf-rf-n5000-d10",
            "batch-ydf-rf-default",
            "batch-ydf-rf-n51-d1",
            "batch-ydf-rf-n137-d1",
            "batch-ydf-rf-n364-d1",
            "batch-ydf-rf-n970-d1",
            "batch-ydf-rf-n2601-d1",
            "batch-ydf-rf-n51-d2.7",
            "batch-ydf-rf-n137-d2.7",
            "batch-ydf-rf-n364-d2.7",
            "batch-ydf-rf-n970-d2.7",
            "batch-ydf-rf-n2601-d2.7",
            "batch-ydf-rf-n51-d7.1",
            "batch-ydf-rf-n137-d7.1",
            "batch-ydf-rf-n364-d7.1",
            "batch-ydf-rf-n970-d7.1",
            "batch-ydf-rf-n2601-d7.1",
            "batch-ydf-rf-n51-d19",
            "batch-ydf-rf-n137-d19",
            "batch-ydf-rf-n364-d19",
            "batch-ydf-rf-n970-d19",
            "batch-ydf-rf-n2601-d19",
            "batch-ydf-rf-n51-d51",
            "batch-ydf-rf-n137-d51",
            "batch-ydf-rf-n364-d51",
            "batch-ydf-rf-n970-d51",
            "batch-ydf-rf-n2601-d51",
            "batch-gbt-0.03-7leaves-2min-log",
            "batch-gbt-0.03-31leaves-2min-log",
            "batch-gbt-0.1-7leaves-2min-log",
            "batch-gbt-0.1-31leaves-2min-log",
            "batch-gbt-0.3-7leaves-2min-log",
            "batch-gbt-0.3-31leaves-2min-log",
            "batch-gbt-0.03-7leaves-5min-log",
            "batch-gbt-0.03-31leaves-5min-log",
            "batch-gbt-0.1-7leaves-5min-log",
            "batch-gbt-0.1-31leaves-5min-log",
            "batch-gbt-0.3-7leaves-5min-log",
            "batch-gbt-0.3-31leaves-5min-log",
            "batch-gbt-0.03-7leaves-20min-log",
            "batch-gbt-0.03-31leaves-20min-log",
            "batch-gbt-0.1-7leaves-20min-log",
            "batch-gbt-0.1-31leaves-20min-log",
            "batch-gbt-0.3-7leaves-20min-log",
            "batch-gbt-0.3-31leaves-20min-log",
        ],
    },
    # XOR Trunk without its rotation, for scratch runs only (#281).
    "xor-trunk-unrotated": {
        "generator": make_xor_trunk_unrotated,
        "params": {
            "n_features": 51,
            "mean_scale": 0.5,
            "noise_scale": 1.0,
            "rotation_state": 999,
            "rotate": False,
        },
        "n_steps": 500,
        "samples_per_step": 1,
        "horizon": 200,
        "bayes": 0.1304,
        "patience": 30,
        "arms": [
            "batch-mlp-adagrad-0.03",
            "batch-transformer-small-muon-1",
            "batch-gru-small-adagrad-0.3",
            "batch-gbt-1-31leaves",
            "batch-ydf-default",
            "batch-ydf-oblique-n1000-d10",
            "batch-ydf-rf-default",
            "batch-ydf-rf-n51-d1",
            "batch-ydf-rf-n51-d2.7",
            "batch-ydf-rf-n51-d7.1",
            "batch-ydf-rf-n51-d19",
            "batch-ydf-rf-n51-d51",
            "batch-ydf-rf-n364-d1",
            "batch-ydf-rf-n364-d2.7",
            "batch-ydf-rf-n364-d7.1",
            "batch-ydf-rf-n364-d19",
            "batch-ydf-rf-n364-d51",
            "batch-ydf-rf-n2601-d1",
            "batch-ydf-rf-n2601-d2.7",
            "batch-ydf-rf-n2601-d7.1",
            "batch-ydf-rf-n2601-d19",
            "batch-ydf-rf-n2601-d51",
        ],
    },
    # XOR Trunk with Toeplitz covariance, rho = 0.9, unrotated. Scratch only (#281).
    # Bayes rule errs on none of 2 million draws.
    "xor-trunk-toeplitz": {
        "generator": make_xor_trunk_toeplitz,
        "params": {
            "n_features": 51,
            "mean_scale": 0.5,
            "noise_scale": 1.0,
            "rho": 0.9,
        },
        "n_steps": 500,
        "samples_per_step": 1,
        "horizon": 200,
        "bayes": 0.0,
        "patience": 30,
        "arms": [
            "batch-mlp-adagrad-0.03",
            "batch-transformer-small-muon-1",
            "batch-gru-small-adagrad-0.3",
            "batch-gbt-1-31leaves",
            "batch-ydf-default",
            "batch-ydf-oblique-n1000-d10",
            "batch-ydf-rf-default",
            "batch-ydf-rf-n51-d1",
            "batch-ydf-rf-n51-d2.7",
            "batch-ydf-rf-n51-d7.1",
            "batch-ydf-rf-n51-d19",
            "batch-ydf-rf-n51-d51",
            "batch-ydf-rf-n364-d1",
            "batch-ydf-rf-n364-d2.7",
            "batch-ydf-rf-n364-d7.1",
            "batch-ydf-rf-n364-d19",
            "batch-ydf-rf-n364-d51",
            "batch-ydf-rf-n2601-d1",
            "batch-ydf-rf-n2601-d2.7",
            "batch-ydf-rf-n2601-d7.1",
            "batch-ydf-rf-n2601-d19",
            "batch-ydf-rf-n2601-d51",
        ],
    },
}
# Each arm's name, model, mode and time features. A Transformer's "rotary"
# rotates attention by each token's step, and its "harmonic" adds the harmonic
# features of each token's step to that token, with attention on places.
ARMS: dict[str, tuple[str, str, Literal["batch", "online"], str | None]] = {
    "batch-mlp-harmonic": ("Pro-MLP", "MLP", "batch", "harmonic"),
    "batch-mlp": ("MLP", "MLP", "batch", None),
    "online-mlp-harmonic": ("Pro-OMLP", "MLP", "online", "harmonic"),
    "online-mlp": ("OMLP", "MLP", "online", None),
    "batch-gbt-harmonic": ("Pro-Forest", "GBT", "batch", "harmonic"),
    "batch-gbt": ("Forest", "GBT", "batch", None),
    "online-arf-harmonic": ("Pro-OForest", "ARF", "online", "harmonic"),
    "online-arf": ("OForest", "ARF", "online", None),
    "batch-transformer-harmonic": ("Pro-TF", "Transformer", "batch", "harmonic"),
    "batch-transformer-rotary": ("RoPE-TF", "Transformer", "batch", "rotary"),
    "batch-transformer": ("TF", "Transformer", "batch", None),
    "batch-transformer-small-harmonic": (
        "Pro-TF (small)",
        "Transformer",
        "batch",
        "harmonic",
    ),
    "batch-transformer-small-rotary": (
        "RoPE-TF (small)",
        "Transformer",
        "batch",
        "rotary",
    ),
    "batch-transformer-small": ("TF (small)", "Transformer", "batch", None),
    "batch-transformer-small-rotary-context64": (
        "RoPE-TF (small, context 64)",
        "Transformer",
        "batch",
        "rotary",
    ),
    "online-transformer-harmonic": ("Pro-OTF", "Transformer", "online", "harmonic"),
    "online-transformer-rotary": ("RoPE-OTF", "Transformer", "online", "rotary"),
    "online-transformer": ("OTF", "Transformer", "online", None),
    "batch-gru": ("GRU", "GRU", "batch", None),
    "online-gru": ("OGRU", "GRU", "online", None),
    "batch-chronos2": ("Chronos-2", "Chronos-2", "batch", None),
    "batch-deepar": ("DeepAR", "DeepAR", "batch", None),
    "batch-deepar-small": ("DeepAR (small)", "DeepAR", "batch", None),
    "batch-astra": ("Astra", "LLM", "batch", "steps"),
    "batch-qwen": ("Qwen", "LLM", "batch", "steps"),
    "batch-gemma": ("Gemma", "LLM", "batch", "steps"),
    "batch-mlp-monomial-ahead": ("Pro-MLP (monomial)", "MLP", "batch", "polynomial"),
    "batch-mlp-legendre-ahead": ("Pro-MLP (Legendre)", "MLP", "batch", "polynomial"),
    "online-mlp-monomial-ahead": (
        "Pro-OMLP (monomial)",
        "MLP",
        "online",
        "polynomial",
    ),
    "online-mlp-legendre-ahead": (
        "Pro-OMLP (Legendre)",
        "MLP",
        "online",
        "polynomial",
    ),
    "batch-transformer-monomial-ahead": (
        "Pro-TF (monomial)",
        "Transformer",
        "batch",
        "polynomial",
    ),
    "batch-transformer-small-monomial-ahead": (
        "Pro-TF (small, monomial)",
        "Transformer",
        "batch",
        "polynomial",
    ),
    "online-transformer-monomial-ahead": (
        "Pro-OTF (monomial)",
        "Transformer",
        "online",
        "polynomial",
    ),
    "batch-gbt-monomial-ahead": ("Pro-Forest (monomial)", "GBT", "batch", "polynomial"),
    "online-arf-monomial-ahead": (
        "Pro-OForest (monomial)",
        "ARF",
        "online",
        "polynomial",
    ),
    # The tuned recipes on XOR Trunk (#281): an arm names its optimizer and
    # rate, which ARM_OPTIONS sets.
    "batch-mlp-adagrad-0.03": ("MLP (AdaGrad 0.03)", "MLP", "batch", None),
    "batch-transformer-small-muon-1": (
        "TF (small, Muon 1x)",
        "Transformer",
        "batch",
        None,
    ),
    # The trees' grid on XOR Trunk (#281 Q20): rate by leaves per tree.
    "batch-gbt-0.01-7leaves": ("Forest (0.01, 7 leaves)", "GBT", "batch", None),
    "batch-gbt-0.01-31leaves": ("Forest (0.01, 31 leaves)", "GBT", "batch", None),
    "batch-gbt-0.01-127leaves": ("Forest (0.01, 127 leaves)", "GBT", "batch", None),
    "batch-gbt-0.03-7leaves": ("Forest (0.03, 7 leaves)", "GBT", "batch", None),
    "batch-gbt-0.03-31leaves": ("Forest (0.03, 31 leaves)", "GBT", "batch", None),
    "batch-gbt-0.03-127leaves": ("Forest (0.03, 127 leaves)", "GBT", "batch", None),
    "batch-gbt-0.1-7leaves": ("Forest (0.1, 7 leaves)", "GBT", "batch", None),
    "batch-gbt-0.1-31leaves": ("Forest (0.1, 31 leaves)", "GBT", "batch", None),
    "batch-gbt-0.1-127leaves": ("Forest (0.1, 127 leaves)", "GBT", "batch", None),
    "batch-gbt-0.3-7leaves": ("Forest (0.3, 7 leaves)", "GBT", "batch", None),
    "batch-gbt-0.3-31leaves": ("Forest (0.3, 31 leaves)", "GBT", "batch", None),
    "batch-gbt-0.3-127leaves": ("Forest (0.3, 127 leaves)", "GBT", "batch", None),
    "batch-gbt-1-7leaves": ("Forest (1, 7 leaves)", "GBT", "batch", None),
    "batch-gbt-1-31leaves": ("Forest (1, 31 leaves)", "GBT", "batch", None),
    "batch-gbt-0.03-7leaves-2min-log": ("Forest (0.03, 7 leaves, 2 min, log)", "GBT", "batch", None),
    "batch-gbt-0.03-31leaves-2min-log": ("Forest (0.03, 31 leaves, 2 min, log)", "GBT", "batch", None),
    "batch-gbt-0.1-7leaves-2min-log": ("Forest (0.1, 7 leaves, 2 min, log)", "GBT", "batch", None),
    "batch-gbt-0.1-31leaves-2min-log": ("Forest (0.1, 31 leaves, 2 min, log)", "GBT", "batch", None),
    "batch-gbt-0.3-7leaves-2min-log": ("Forest (0.3, 7 leaves, 2 min, log)", "GBT", "batch", None),
    "batch-gbt-0.3-31leaves-2min-log": ("Forest (0.3, 31 leaves, 2 min, log)", "GBT", "batch", None),
    "batch-gbt-0.03-7leaves-5min-log": ("Forest (0.03, 7 leaves, 5 min, log)", "GBT", "batch", None),
    "batch-gbt-0.03-31leaves-5min-log": ("Forest (0.03, 31 leaves, 5 min, log)", "GBT", "batch", None),
    "batch-gbt-0.1-7leaves-5min-log": ("Forest (0.1, 7 leaves, 5 min, log)", "GBT", "batch", None),
    "batch-gbt-0.1-31leaves-5min-log": ("Forest (0.1, 31 leaves, 5 min, log)", "GBT", "batch", None),
    "batch-gbt-0.3-7leaves-5min-log": ("Forest (0.3, 7 leaves, 5 min, log)", "GBT", "batch", None),
    "batch-gbt-0.3-31leaves-5min-log": ("Forest (0.3, 31 leaves, 5 min, log)", "GBT", "batch", None),
    "batch-gbt-0.03-7leaves-20min-log": ("Forest (0.03, 7 leaves, 20 min, log)", "GBT", "batch", None),
    "batch-gbt-0.03-31leaves-20min-log": ("Forest (0.03, 31 leaves, 20 min, log)", "GBT", "batch", None),
    "batch-gbt-0.1-7leaves-20min-log": ("Forest (0.1, 7 leaves, 20 min, log)", "GBT", "batch", None),
    "batch-gbt-0.1-31leaves-20min-log": ("Forest (0.1, 31 leaves, 20 min, log)", "GBT", "batch", None),
    "batch-gbt-0.3-7leaves-20min-log": ("Forest (0.3, 7 leaves, 20 min, log)", "GBT", "batch", None),
    "batch-gbt-0.3-31leaves-20min-log": ("Forest (0.3, 31 leaves, 20 min, log)", "GBT", "batch", None),
    "batch-gbt-1-127leaves": ("Forest (1, 127 leaves)", "GBT", "batch", None),
    "batch-ydf-default": ("Forest (YDF default)", "GBT", "batch", None),
    "batch-ydf-better-default": ("Forest (YDF better default)", "GBT", "batch", None),
    "batch-ydf-benchmark-rank1": ("Forest (YDF benchmark rank 1)", "GBT", "batch", None),
    "batch-ydf-oblique-e1-d1": ("Forest (YDF oblique, p^1, density 1)", "GBT", "batch", None),
    "batch-ydf-oblique-e1-d2": ("Forest (YDF oblique, p^1, density 2)", "GBT", "batch", None),
    "batch-ydf-oblique-e1-d3": ("Forest (YDF oblique, p^1, density 3)", "GBT", "batch", None),
    "batch-ydf-oblique-e1-d4": ("Forest (YDF oblique, p^1, density 4)", "GBT", "batch", None),
    "batch-ydf-oblique-e1-d5": ("Forest (YDF oblique, p^1, density 5)", "GBT", "batch", None),
    "batch-ydf-oblique-e1.5-d1": ("Forest (YDF oblique, p^1.5, density 1)", "GBT", "batch", None),
    "batch-ydf-oblique-e1.5-d2": ("Forest (YDF oblique, p^1.5, density 2)", "GBT", "batch", None),
    "batch-ydf-oblique-e1.5-d3": ("Forest (YDF oblique, p^1.5, density 3)", "GBT", "batch", None),
    "batch-ydf-oblique-e1.5-d4": ("Forest (YDF oblique, p^1.5, density 4)", "GBT", "batch", None),
    "batch-ydf-oblique-e1.5-d5": ("Forest (YDF oblique, p^1.5, density 5)", "GBT", "batch", None),
    "batch-ydf-oblique-e2-d1": ("Forest (YDF oblique, p^2, density 1)", "GBT", "batch", None),
    "batch-ydf-oblique-e2-d2": ("Forest (YDF oblique, p^2, density 2)", "GBT", "batch", None),
    "batch-ydf-oblique-e2-d3": ("Forest (YDF oblique, p^2, density 3)", "GBT", "batch", None),
    "batch-ydf-oblique-e2-d4": ("Forest (YDF oblique, p^2, density 4)", "GBT", "batch", None),
    "batch-ydf-oblique-e2-d5": ("Forest (YDF oblique, p^2, density 5)", "GBT", "batch", None),
    "batch-ydf-oblique-e2-d10": ("Forest (YDF oblique, p^2, density 10)", "GBT", "batch", None),
    "batch-ydf-oblique-e2-d20": ("Forest (YDF oblique, p^2, density 20)", "GBT", "batch", None),
    "batch-ydf-oblique-e2-d51": ("Forest (YDF oblique, p^2, density 51)", "GBT", "batch", None),
    "batch-ydf-oblique-e2.5-d5": ("Forest (YDF oblique, p^2.5, density 5)", "GBT", "batch", None),
    "batch-ydf-oblique-e2.5-d10": ("Forest (YDF oblique, p^2.5, density 10)", "GBT", "batch", None),
    "batch-ydf-oblique-e2.5-d20": ("Forest (YDF oblique, p^2.5, density 20)", "GBT", "batch", None),
    "batch-ydf-oblique-e2.5-d51": ("Forest (YDF oblique, p^2.5, density 51)", "GBT", "batch", None),
    "batch-ydf-oblique-e3-d5": ("Forest (YDF oblique, p^3, density 5)", "GBT", "batch", None),
    "batch-ydf-oblique-e3-d10": ("Forest (YDF oblique, p^3, density 10)", "GBT", "batch", None),
    "batch-ydf-oblique-e3-d20": ("Forest (YDF oblique, p^3, density 20)", "GBT", "batch", None),
    "batch-ydf-oblique-e3-d51": ("Forest (YDF oblique, p^3, density 51)", "GBT", "batch", None),
    "batch-ydf-oblique-e3.5-d5": ("Forest (YDF oblique, p^3.5, density 5)", "GBT", "batch", None),
    "batch-ydf-oblique-e3.5-d10": ("Forest (YDF oblique, p^3.5, density 10)", "GBT", "batch", None),
    "batch-ydf-oblique-e3.5-d20": ("Forest (YDF oblique, p^3.5, density 20)", "GBT", "batch", None),
    "batch-ydf-oblique-n51-d3": ("Forest (YDF oblique, 51 directions, density 3)", "GBT", "batch", None),
    "batch-ydf-oblique-n100-d3": ("Forest (YDF oblique, 100 directions, density 3)", "GBT", "batch", None),
    "batch-ydf-oblique-n200-d3": ("Forest (YDF oblique, 200 directions, density 3)", "GBT", "batch", None),
    "batch-ydf-oblique-n500-d3": ("Forest (YDF oblique, 500 directions, density 3)", "GBT", "batch", None),
    "batch-ydf-oblique-n1000-d3": ("Forest (YDF oblique, 1000 directions, density 3)", "GBT", "batch", None),
    "batch-ydf-oblique-n2000-d3": ("Forest (YDF oblique, 2000 directions, density 3)", "GBT", "batch", None),
    "batch-ydf-oblique-n5000-d3": ("Forest (YDF oblique, 5000 directions, density 3)", "GBT", "batch", None),
    "batch-ydf-oblique-n10000-d3": ("Forest (YDF oblique, 10000 directions, density 3)", "GBT", "batch", None),
    "batch-ydf-oblique-n20000-d3": ("Forest (YDF oblique, 20000 directions, density 3)", "GBT", "batch", None),
    "batch-ydf-oblique-n50000-d3": ("Forest (YDF oblique, 50000 directions, density 3)", "GBT", "batch", None),
    "batch-ydf-oblique-n100000-d3": ("Forest (YDF oblique, 100000 directions, density 3)", "GBT", "batch", None),
    "batch-ydf-oblique-n51-d10": ("Forest (YDF oblique, 51 directions, density 10)", "GBT", "batch", None),
    "batch-ydf-oblique-n100-d10": ("Forest (YDF oblique, 100 directions, density 10)", "GBT", "batch", None),
    "batch-ydf-oblique-n200-d10": ("Forest (YDF oblique, 200 directions, density 10)", "GBT", "batch", None),
    "batch-ydf-oblique-n500-d10": ("Forest (YDF oblique, 500 directions, density 10)", "GBT", "batch", None),
    "batch-ydf-oblique-n1000-d10": ("Forest (YDF oblique, 1000 directions, density 10)", "GBT", "batch", None),
    "batch-ydf-oblique-n2000-d10": ("Forest (YDF oblique, 2000 directions, density 10)", "GBT", "batch", None),
    "batch-ydf-oblique-n5000-d10": ("Forest (YDF oblique, 5000 directions, density 10)", "GBT", "batch", None),
    "batch-ydf-oblique-n10000-d10": ("Forest (YDF oblique, 10000 directions, density 10)", "GBT", "batch", None),
    "batch-ydf-oblique-n20000-d10": ("Forest (YDF oblique, 20000 directions, density 10)", "GBT", "batch", None),
    "batch-ydf-oblique-n50000-d10": ("Forest (YDF oblique, 50000 directions, density 10)", "GBT", "batch", None),
    "batch-ydf-oblique-n100000-d10": ("Forest (YDF oblique, 100000 directions, density 10)", "GBT", "batch", None),
    "batch-ydf-rf-n51-d10": ("Random forest (YDF oblique, 51 directions, density 10)", "GBT", "batch", None),
    "batch-ydf-rf-n100-d10": ("Random forest (YDF oblique, 100 directions, density 10)", "GBT", "batch", None),
    "batch-ydf-rf-n200-d10": ("Random forest (YDF oblique, 200 directions, density 10)", "GBT", "batch", None),
    "batch-ydf-rf-n500-d10": ("Random forest (YDF oblique, 500 directions, density 10)", "GBT", "batch", None),
    "batch-ydf-rf-n1000-d10": ("Random forest (YDF oblique, 1000 directions, density 10)", "GBT", "batch", None),
    "batch-ydf-rf-n2000-d10": ("Random forest (YDF oblique, 2000 directions, density 10)", "GBT", "batch", None),
    "batch-ydf-rf-default": ("Random forest (YDF default)", "GBT", "batch", None),
    "batch-ydf-rf-n5000-d10": ("Random forest (YDF oblique, 5000 directions, density 10)", "GBT", "batch", None),
    "batch-ydf-rf-n51-d1": ("Random forest (YDF oblique, 51 directions, density 1)", "GBT", "batch", None),
    "batch-ydf-rf-n137-d1": ("Random forest (YDF oblique, 137 directions, density 1)", "GBT", "batch", None),
    "batch-ydf-rf-n364-d1": ("Random forest (YDF oblique, 364 directions, density 1)", "GBT", "batch", None),
    "batch-ydf-rf-n970-d1": ("Random forest (YDF oblique, 970 directions, density 1)", "GBT", "batch", None),
    "batch-ydf-rf-n2601-d1": ("Random forest (YDF oblique, 2601 directions, density 1)", "GBT", "batch", None),
    "batch-ydf-rf-n51-d2.7": ("Random forest (YDF oblique, 51 directions, density 2.7)", "GBT", "batch", None),
    "batch-ydf-rf-n137-d2.7": ("Random forest (YDF oblique, 137 directions, density 2.7)", "GBT", "batch", None),
    "batch-ydf-rf-n364-d2.7": ("Random forest (YDF oblique, 364 directions, density 2.7)", "GBT", "batch", None),
    "batch-ydf-rf-n970-d2.7": ("Random forest (YDF oblique, 970 directions, density 2.7)", "GBT", "batch", None),
    "batch-ydf-rf-n2601-d2.7": ("Random forest (YDF oblique, 2601 directions, density 2.7)", "GBT", "batch", None),
    "batch-ydf-rf-n51-d7.1": ("Random forest (YDF oblique, 51 directions, density 7.1)", "GBT", "batch", None),
    "batch-ydf-rf-n137-d7.1": ("Random forest (YDF oblique, 137 directions, density 7.1)", "GBT", "batch", None),
    "batch-ydf-rf-n364-d7.1": ("Random forest (YDF oblique, 364 directions, density 7.1)", "GBT", "batch", None),
    "batch-ydf-rf-n970-d7.1": ("Random forest (YDF oblique, 970 directions, density 7.1)", "GBT", "batch", None),
    "batch-ydf-rf-n2601-d7.1": ("Random forest (YDF oblique, 2601 directions, density 7.1)", "GBT", "batch", None),
    "batch-ydf-rf-n51-d19": ("Random forest (YDF oblique, 51 directions, density 19)", "GBT", "batch", None),
    "batch-ydf-rf-n137-d19": ("Random forest (YDF oblique, 137 directions, density 19)", "GBT", "batch", None),
    "batch-ydf-rf-n364-d19": ("Random forest (YDF oblique, 364 directions, density 19)", "GBT", "batch", None),
    "batch-ydf-rf-n970-d19": ("Random forest (YDF oblique, 970 directions, density 19)", "GBT", "batch", None),
    "batch-ydf-rf-n2601-d19": ("Random forest (YDF oblique, 2601 directions, density 19)", "GBT", "batch", None),
    "batch-ydf-rf-n51-d51": ("Random forest (YDF oblique, 51 directions, density 51)", "GBT", "batch", None),
    "batch-ydf-rf-n137-d51": ("Random forest (YDF oblique, 137 directions, density 51)", "GBT", "batch", None),
    "batch-ydf-rf-n364-d51": ("Random forest (YDF oblique, 364 directions, density 51)", "GBT", "batch", None),
    "batch-ydf-rf-n970-d51": ("Random forest (YDF oblique, 970 directions, density 51)", "GBT", "batch", None),
    "batch-ydf-rf-n2601-d51": ("Random forest (YDF oblique, 2601 directions, density 51)", "GBT", "batch", None),
    # The small GRU's grid on XOR Trunk (#281 Q21): the MLP's solvers and rates.
    "batch-gru-small-sgd-0.01": ("GRU (small, SGD 0.01)", "GRU", "batch", None),
    "batch-gru-small-sgd-0.03": ("GRU (small, SGD 0.03)", "GRU", "batch", None),
    "batch-gru-small-sgd-0.1": ("GRU (small, SGD 0.1)", "GRU", "batch", None),
    "batch-gru-small-sgd-0.3": ("GRU (small, SGD 0.3)", "GRU", "batch", None),
    "batch-gru-small-sgd-1": ("GRU (small, SGD 1)", "GRU", "batch", None),
    "batch-gru-small-adagrad-0.003": (
        "GRU (small, AdaGrad 0.003)",
        "GRU",
        "batch",
        None,
    ),
    "batch-gru-small-adagrad-0.01": ("GRU (small, AdaGrad 0.01)", "GRU", "batch", None),
    "batch-gru-small-adagrad-0.03": ("GRU (small, AdaGrad 0.03)", "GRU", "batch", None),
    "batch-gru-small-adagrad-0.1": ("GRU (small, AdaGrad 0.1)", "GRU", "batch", None),
    "batch-gru-small-adagrad-0.3": ("GRU (small, AdaGrad 0.3)", "GRU", "batch", None),
    "batch-gru-small-adamw-0.0001": ("GRU (small, AdamW 0.0001)", "GRU", "batch", None),
    "batch-gru-small-adamw-0.0003": ("GRU (small, AdamW 0.0003)", "GRU", "batch", None),
    "batch-gru-small-adamw-0.001": ("GRU (small, AdamW 0.001)", "GRU", "batch", None),
    "batch-gru-small-adamw-0.003": ("GRU (small, AdamW 0.003)", "GRU", "batch", None),
    "batch-gru-small-adamw-0.01": ("GRU (small, AdamW 0.01)", "GRU", "batch", None),
    "batch-gru-small-adagrad-1": ("GRU (small, AdaGrad 1)", "GRU", "batch", None),
    "batch-gru-small-adamw-0.03": ("GRU (small, AdamW 0.03)", "GRU", "batch", None),
    # Both bases at once, each scaled by one over the root of its width (#234).
    "batch-mlp-fourier-monomial-ahead": (
        "Pro-MLP (Fourier + monomial)",
        "MLP",
        "batch",
        "harmonic-polynomial",
    ),
}
# The small Transformer arms' sizes, in place of the defaults (#180). With 16
# dimensions, one block and a feedforward of 32, the network has 2,946 weights
# with harmonic features, about as many as Pro-MLP's 2,786. A context of 8
# samples matches the online MLP's buffer of 8.
SMALL_TRANSFORMER: dict[str, int] = {
    "d_model": 16,
    "nhead": 2,
    "num_layers": 1,
    "dim_feedforward": 32,
    "context_length": 8,
}
SMALL_TRANSFORMER_ARMS = (
    "batch-transformer-small-harmonic",
    "batch-transformer-small-rotary",
    "batch-transformer-small",
    "batch-transformer-small-monomial-ahead",
)
# Each small Transformer arm's settings, in place of the defaults. RoPE-TF
# (small, context 64) keeps the small sizes with the default context of 64,
# to tell the context apart from the size (#180). With one sample per step, a
# context of 8 spans fewer steps than the 10 between the periodic task's
# switches, and one of 64 spans several switches.
SMALL_TRANSFORMER_SETTINGS: dict[str, dict[str, Any]] = {
    **dict.fromkeys(SMALL_TRANSFORMER_ARMS, SMALL_TRANSFORMER),
    "batch-transformer-small-rotary-context64": {
        **SMALL_TRANSFORMER,
        "context_length": 64,
    },
    # The size the XOR Trunk sweep tuned, with 2,946 parameters at 51 inputs.
    "batch-transformer-small-muon-1": {**SMALL_TRANSFORMER, "context_length": 64},
}
# The small GRU on XOR Trunk (#281 Q11, #274): widths that put it within 20%
# of Pro-MLP's 2,786 parameters at 51 inputs, with a context of 64 (Q10).
SMALL_GRU: dict[str, int] = {
    "hidden_size": 8,
    "num_layers": 1,
    "offset_width": 4,
    "head_width": 8,
    "context_length": 64,
}
# Each tuned arm's optimizer and rate, in place of the defaults.
ARM_OPTIONS: dict[str, dict[str, Any]] = {
    "batch-mlp-adagrad-0.03": {"solver": "adagrad", "learning_rate_init": 0.03},
    "batch-transformer-small-muon-1": {"learning_rate_scale": 1.0},
    "batch-gbt-0.01-7leaves": {
        "learning_rate": 0.01,
        "max_leaf_nodes": 7,
        "max_iter": 1000,
    },
    "batch-gbt-0.01-31leaves": {
        "learning_rate": 0.01,
        "max_leaf_nodes": 31,
        "max_iter": 1000,
    },
    "batch-gbt-0.01-127leaves": {
        "learning_rate": 0.01,
        "max_leaf_nodes": 127,
        "max_iter": 1000,
    },
    "batch-gbt-0.03-7leaves": {
        "learning_rate": 0.03,
        "max_leaf_nodes": 7,
        "max_iter": 1000,
    },
    "batch-gbt-0.03-31leaves": {
        "learning_rate": 0.03,
        "max_leaf_nodes": 31,
        "max_iter": 1000,
    },
    "batch-gbt-0.03-127leaves": {
        "learning_rate": 0.03,
        "max_leaf_nodes": 127,
        "max_iter": 1000,
    },
    "batch-gbt-0.1-7leaves": {
        "learning_rate": 0.1,
        "max_leaf_nodes": 7,
        "max_iter": 1000,
    },
    "batch-gbt-0.1-31leaves": {
        "learning_rate": 0.1,
        "max_leaf_nodes": 31,
        "max_iter": 1000,
    },
    "batch-gbt-0.1-127leaves": {
        "learning_rate": 0.1,
        "max_leaf_nodes": 127,
        "max_iter": 1000,
    },
    "batch-gbt-0.3-7leaves": {
        "learning_rate": 0.3,
        "max_leaf_nodes": 7,
        "max_iter": 1000,
    },
    "batch-gbt-0.3-31leaves": {
        "learning_rate": 0.3,
        "max_leaf_nodes": 31,
        "max_iter": 1000,
    },
    "batch-gbt-0.3-127leaves": {
        "learning_rate": 0.3,
        "max_leaf_nodes": 127,
        "max_iter": 1000,
    },
    "batch-gbt-1-7leaves": {"learning_rate": 1, "max_leaf_nodes": 7, "max_iter": 1000},
    "batch-gbt-1-31leaves": {
        "learning_rate": 1,
        "max_leaf_nodes": 31,
        "max_iter": 1000,
    },
    "batch-gbt-0.03-7leaves-2min-log": {
        "learning_rate": 0.03,
        "max_leaf_nodes": 7,
        "min_samples_leaf": 2,
        "max_iter": 1000,
        "validation_loss": "log_loss",
    },
    "batch-gbt-0.03-31leaves-2min-log": {
        "learning_rate": 0.03,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 2,
        "max_iter": 1000,
        "validation_loss": "log_loss",
    },
    "batch-gbt-0.1-7leaves-2min-log": {
        "learning_rate": 0.1,
        "max_leaf_nodes": 7,
        "min_samples_leaf": 2,
        "max_iter": 1000,
        "validation_loss": "log_loss",
    },
    "batch-gbt-0.1-31leaves-2min-log": {
        "learning_rate": 0.1,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 2,
        "max_iter": 1000,
        "validation_loss": "log_loss",
    },
    "batch-gbt-0.3-7leaves-2min-log": {
        "learning_rate": 0.3,
        "max_leaf_nodes": 7,
        "min_samples_leaf": 2,
        "max_iter": 1000,
        "validation_loss": "log_loss",
    },
    "batch-gbt-0.3-31leaves-2min-log": {
        "learning_rate": 0.3,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 2,
        "max_iter": 1000,
        "validation_loss": "log_loss",
    },
    "batch-gbt-0.03-7leaves-5min-log": {
        "learning_rate": 0.03,
        "max_leaf_nodes": 7,
        "min_samples_leaf": 5,
        "max_iter": 1000,
        "validation_loss": "log_loss",
    },
    "batch-gbt-0.03-31leaves-5min-log": {
        "learning_rate": 0.03,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 5,
        "max_iter": 1000,
        "validation_loss": "log_loss",
    },
    "batch-gbt-0.1-7leaves-5min-log": {
        "learning_rate": 0.1,
        "max_leaf_nodes": 7,
        "min_samples_leaf": 5,
        "max_iter": 1000,
        "validation_loss": "log_loss",
    },
    "batch-gbt-0.1-31leaves-5min-log": {
        "learning_rate": 0.1,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 5,
        "max_iter": 1000,
        "validation_loss": "log_loss",
    },
    "batch-gbt-0.3-7leaves-5min-log": {
        "learning_rate": 0.3,
        "max_leaf_nodes": 7,
        "min_samples_leaf": 5,
        "max_iter": 1000,
        "validation_loss": "log_loss",
    },
    "batch-gbt-0.3-31leaves-5min-log": {
        "learning_rate": 0.3,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 5,
        "max_iter": 1000,
        "validation_loss": "log_loss",
    },
    "batch-gbt-0.03-7leaves-20min-log": {
        "learning_rate": 0.03,
        "max_leaf_nodes": 7,
        "min_samples_leaf": 20,
        "max_iter": 1000,
        "validation_loss": "log_loss",
    },
    "batch-gbt-0.03-31leaves-20min-log": {
        "learning_rate": 0.03,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "max_iter": 1000,
        "validation_loss": "log_loss",
    },
    "batch-gbt-0.1-7leaves-20min-log": {
        "learning_rate": 0.1,
        "max_leaf_nodes": 7,
        "min_samples_leaf": 20,
        "max_iter": 1000,
        "validation_loss": "log_loss",
    },
    "batch-gbt-0.1-31leaves-20min-log": {
        "learning_rate": 0.1,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "max_iter": 1000,
        "validation_loss": "log_loss",
    },
    "batch-gbt-0.3-7leaves-20min-log": {
        "learning_rate": 0.3,
        "max_leaf_nodes": 7,
        "min_samples_leaf": 20,
        "max_iter": 1000,
        "validation_loss": "log_loss",
    },
    "batch-gbt-0.3-31leaves-20min-log": {
        "learning_rate": 0.3,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "max_iter": 1000,
        "validation_loss": "log_loss",
    },
    "batch-gbt-1-127leaves": {
        "learning_rate": 1,
        "max_leaf_nodes": 127,
        "max_iter": 1000,
    },
    "batch-gru-small-sgd-0.01": {
        **SMALL_GRU,
        "solver": "sgd",
        "learning_rate": 0.01,
        "weight_decay": 1e-5,
    },
    "batch-gru-small-sgd-0.03": {
        **SMALL_GRU,
        "solver": "sgd",
        "learning_rate": 0.03,
        "weight_decay": 1e-5,
    },
    "batch-gru-small-sgd-0.1": {
        **SMALL_GRU,
        "solver": "sgd",
        "learning_rate": 0.1,
        "weight_decay": 1e-5,
    },
    "batch-gru-small-sgd-0.3": {
        **SMALL_GRU,
        "solver": "sgd",
        "learning_rate": 0.3,
        "weight_decay": 1e-5,
    },
    "batch-gru-small-sgd-1": {
        **SMALL_GRU,
        "solver": "sgd",
        "learning_rate": 1,
        "weight_decay": 1e-5,
    },
    "batch-gru-small-adagrad-0.003": {
        **SMALL_GRU,
        "solver": "adagrad",
        "learning_rate": 0.003,
        "weight_decay": 1e-5,
    },
    "batch-gru-small-adagrad-0.01": {
        **SMALL_GRU,
        "solver": "adagrad",
        "learning_rate": 0.01,
        "weight_decay": 1e-5,
    },
    "batch-gru-small-adagrad-0.03": {
        **SMALL_GRU,
        "solver": "adagrad",
        "learning_rate": 0.03,
        "weight_decay": 1e-5,
    },
    "batch-gru-small-adagrad-0.1": {
        **SMALL_GRU,
        "solver": "adagrad",
        "learning_rate": 0.1,
        "weight_decay": 1e-5,
    },
    "batch-gru-small-adagrad-0.3": {
        **SMALL_GRU,
        "solver": "adagrad",
        "learning_rate": 0.3,
        "weight_decay": 1e-5,
    },
    "batch-gru-small-adamw-0.0001": {
        **SMALL_GRU,
        "solver": "adamw",
        "learning_rate": 0.0001,
        "weight_decay": 1e-5,
    },
    "batch-gru-small-adamw-0.0003": {
        **SMALL_GRU,
        "solver": "adamw",
        "learning_rate": 0.0003,
        "weight_decay": 1e-5,
    },
    "batch-gru-small-adamw-0.001": {
        **SMALL_GRU,
        "solver": "adamw",
        "learning_rate": 0.001,
        "weight_decay": 1e-5,
    },
    "batch-gru-small-adamw-0.003": {
        **SMALL_GRU,
        "solver": "adamw",
        "learning_rate": 0.003,
        "weight_decay": 1e-5,
    },
    "batch-gru-small-adamw-0.01": {
        **SMALL_GRU,
        "solver": "adamw",
        "learning_rate": 0.01,
        "weight_decay": 1e-5,
    },
    "batch-gru-small-adagrad-1": {
        **SMALL_GRU,
        "solver": "adagrad",
        "learning_rate": 1,
        "weight_decay": 1e-5,
    },
    "batch-gru-small-adamw-0.03": {
        **SMALL_GRU,
        "solver": "adamw",
        "learning_rate": 0.03,
        "weight_decay": 1e-5,
    },
}
# Each polynomial arm's basis. Every polynomial arm reads its features on a
# window from step 1 to H steps past the latest checkpoint or update.
POLYNOMIAL: dict[str, str] = {
    "batch-mlp-monomial-ahead": "monomial",
    "batch-mlp-legendre-ahead": "legendre",
    # Online, the window is fit again at every update, to the first step
    # seen and H past the latest, as the batch arm fits it at each checkpoint.
    "online-mlp-monomial-ahead": "monomial",
    "online-mlp-legendre-ahead": "legendre",
    # The Transformer fits the window itself, at each fit, as the MLP's
    # wrapper does, and online at each update.
    "batch-transformer-monomial-ahead": "monomial",
    "batch-transformer-small-monomial-ahead": "monomial",
    "online-transformer-monomial-ahead": "monomial",
    "batch-gbt-monomial-ahead": "monomial",
    # A Hoeffding tree learns each sample once, so each sample keeps the
    # features of the window at its arrival.
    "online-arf-monomial-ahead": "monomial",
    "batch-mlp-fourier-monomial-ahead": "monomial",
}


class AheadTimeFeatures(PolynomialTimeFeatures):
    """Polynomial features on a window fit to the steps seen, then H past them.

    The window runs from the first step `fit` sees to ``ahead`` steps past
    its last, so the steps a forecast scores fall inside it. It needs only
    the steps seen and the horizon, not the run's length.

    Parameters
    ----------
    basis : {"monomial", "legendre"}, default="monomial"
        As in `PolynomialTimeFeatures`.
    degree : int, default=4
        As in `PolynomialTimeFeatures`.
    ahead : int, default=0
        Steps the window runs past the last step seen.
    """

    def __init__(self, basis: str = "monomial", degree: int = 4, ahead: int = 0):
        super().__init__(basis, degree)
        self.ahead = ahead

    def fit(self, t: Any = None) -> AheadTimeFeatures:
        """Fit the window to ``t``, then extend it ``ahead`` steps.

        No steps leave no window. One step is enough when ``ahead`` is
        positive, since the extension gives the window its width.
        """
        self._check()
        if t is None:
            raise ValueError("the window comes from the steps, so pass t")
        steps = np.asarray(t, dtype=float)
        if steps.ndim != 1:
            raise ValueError("t must be one-dimensional")
        if steps.size == 0:
            self.__dict__.pop("window_", None)
            return self
        a, b = float(steps.min()), float(steps.max()) + self.ahead
        if not b > a:
            raise ValueError(f"the window ({a}, {b}) has width 0")
        self.window_ = (a, b)
        return self


class HarmonicAheadFeatures:
    """Harmonic and polynomial features side by side, each scaled (#234).

    The steps are those of the pseudocode the maintainer confirmed in #234,
    https://github.com/neurodata/prolearn/issues/234#issuecomment-7419299767.

    Step 1 is the harmonic features, step 2 the polynomial features on the
    window `AheadTimeFeatures` fits, and step 3 divides each set by the
    square root of its number of columns, so neither set outweighs the other
    by its width.

    Parameters
    ----------
    basis : {"monomial", "legendre"}, default="monomial"
        As in `PolynomialTimeFeatures`.
    degree : int, default=4
        As in `PolynomialTimeFeatures`.
    ahead : int, default=0
        As in `AheadTimeFeatures`.
    """

    def __init__(self, basis: str = "monomial", degree: int = 4, ahead: int = 0):
        self.basis = basis
        self.degree = degree
        self.ahead = ahead

    def fit(self, t: Any = None) -> HarmonicAheadFeatures:
        """Fit both sets. The polynomial window comes from ``t``."""
        self.harmonic_ = SinusoidalTimeFeatures().fit()  # #234 step 1
        self.polynomial_ = AheadTimeFeatures(self.basis, self.degree, self.ahead)
        self.polynomial_.fit(t)  # #234 step 2
        return self

    def transform(self, t: Any) -> np.ndarray:
        """The scaled harmonic columns, then the scaled polynomial columns."""
        if not hasattr(self, "harmonic_"):
            raise RuntimeError("the window comes from the steps, so call fit first")
        harmonic = self.harmonic_.transform(t)
        polynomial = self.polynomial_.transform(t)
        # #234 step 3: each set divided by the root of its width.
        return np.hstack(
            [
                harmonic / np.sqrt(harmonic.shape[1]),
                polynomial / np.sqrt(polynomial.shape[1]),
            ]
        )

    def fit_transform(self, t: Any) -> np.ndarray:
        """Fit, then transform."""
        return self.fit(t).transform(t)


# The forecasters: each runs in its own environment through a worker and
# reads the whole history at each checkpoint. Chronos-2 is pretrained and
# trains on nothing. DeepAR trains on the history from new initial weights,
# seeded by the run's seed. They read one sample per step, so only
# periodic-single.
FORECASTERS: dict[str, type[WorkerClassifier]] = {
    "Chronos-2": Chronos2Classifier,
    "DeepAR": DeepARClassifier,
}
TRAINED_FORECASTERS = {"DeepAR"}
# Each small DeepAR arm's sizes, in place of the defaults. One LSTM layer of
# 24 units has 2,768 weights, about as many as Pro-MLP's two layers of 32 on
# x and 50 harmonic features, against the default's 200,072.
SMALL_DEEPAR: dict[str, dict[str, int]] = {
    "batch-deepar-small": {"lstm_n_layers": 1, "lstm_hidden_size": 24},
}
# The license of each forecaster's weights, as its run records it.
WEIGHTS_LICENSES = {"Chronos-2": "Apache-2.0"}
# The language models: each reads the history as text at each checkpoint, and
# labels each future in context. Astra calls OpenAI's Responses API and bills
# by the token. Qwen serves Qwen3.5-0.8B with vLLM, which needs a Linux GPU,
# and takes the run's seed. Each runs only when --arms names it.
NAMED_ONLY = {"batch-astra", "batch-qwen", "batch-gemma"}
# The license of each open-weight language model's weights, as its run
# records it.
# Qwen answers without thinking, with the model card's sampling for that mode.
# With thinking on and capped at 2048 tokens it wrote no labels (issue 190).
QWEN_NO_THINKING = {"thinking_budget": 0, "temperature": 0.7, "top_p": 0.8}
# Qwen asks for at most this many query rows per call. Asked for all 200 rows
# of a future at once, it left most of them unlabeled (#190).
QWEN_ROWS_PER_CALL = 20
# Gemma answers without thinking, with the model card's sampling (issue 190).
GEMMA_NO_THINKING = {"thinking_budget": 0}
# The language models whose vLLM server runs on the job's GPU.
GPU_LANGUAGE_MODELS = {"Qwen", "Gemma"}
LANGUAGE_MODEL_LICENSES = {"Qwen": "Apache-2.0", "Gemma": "Apache-2.0"}
# Dollars per million tokens of gpt-6.2-astra, OpenAI's standard prices for
# requests under 272K input tokens, read from its model page on 2026-12-02.
ASTRA_PRICES = {"input": 8.0, "cached_input": 0.4, "cache_write": 10.0, "output": 40.0}
# Calls at once. A call that hits the API's rate limit waits and tries again.
ASTRA_CONCURRENCY = 4
# Each setting's colors by algorithm, which replace the family colors in its
# figures. The drift settings give each MLP arm with time its own color, since
# most of their MLP arms differ only in time features. Mostly Okabe and Ito's
# palette. Lavender and lime replace its dark blue, faint on the dark
# background, and its vermilion, close to the GRUs' orange. Light and mid gray
# mark the windows fit H steps ahead. MLP and OMLP take the MLPs' blue in
# every drift figure, even one of MLPs alone, and Pro-MLP and Pro-OMLP share
# yellow, so the Transformers' green and the GRUs' orange stay theirs, as in
# the periodic settings. The trees, the Transformers and the GRUs are left
# out, so they keep their family colors.
DRIFT_COLORS = {
    "MLP": "#56B4E9",
    "OMLP": "#56B4E9",
    "Pro-MLP": "#F0E442",
    "Pro-OMLP": "#F0E442",
    "Pro-MLP (monomial)": "#DDDDDD",
    "Pro-MLP (Legendre)": "#8C8C8C",
    # The online arms share their batch arms' colors, and its solid line marks
    # them online.
    "Pro-OMLP (monomial)": "#DDDDDD",
    "Pro-OMLP (Legendre)": "#8C8C8C",
    # Pro-MLP with both bases keeps Pro-MLP's yellow, for the pilot of #234.
    "Pro-MLP (Fourier + monomial)": "#F0E442",
}
PALETTES: dict[str, dict[str, str]] = {
    "linear-drift": DRIFT_COLORS,
    "linear-drift-steep": DRIFT_COLORS,
    "linear-drift-steep-single": DRIFT_COLORS,
}
# How each MLP and tree arm stops early: by the latest data with time
# features, and by data drawn at random without.
EARLY_STOPPING = {
    "Pro-MLP": "prospective",
    "MLP": "classical",
    "Pro-OMLP": "prospective",
    "OMLP": "classical",
    "Pro-Forest": "prospective",
    "Forest": "classical",
    "Pro-MLP (monomial)": "prospective",
    "Pro-MLP (Legendre)": "prospective",
    "Pro-OMLP (monomial)": "prospective",
    "Pro-OMLP (Legendre)": "prospective",
    "Pro-Forest (monomial)": "prospective",
    "Pro-MLP (Fourier + monomial)": "prospective",
    # The XOR Trunk tuning stopped every learner on the latest 20% (#281).
    "MLP (AdaGrad 0.03)": "prospective",
    "Forest (0.01, 7 leaves)": "prospective",
    "Forest (0.01, 31 leaves)": "prospective",
    "Forest (0.01, 127 leaves)": "prospective",
    "Forest (0.03, 7 leaves)": "prospective",
    "Forest (0.03, 31 leaves)": "prospective",
    "Forest (0.03, 127 leaves)": "prospective",
    "Forest (0.1, 7 leaves)": "prospective",
    "Forest (0.1, 31 leaves)": "prospective",
    "Forest (0.1, 127 leaves)": "prospective",
    "Forest (0.3, 7 leaves)": "prospective",
    "Forest (0.3, 31 leaves)": "prospective",
    "Forest (0.3, 127 leaves)": "prospective",
    "Forest (1, 7 leaves)": "prospective",
    "Forest (1, 31 leaves)": "prospective",
    "Forest (0.03, 7 leaves, 2 min, log)": "prospective",
    "Forest (0.03, 31 leaves, 2 min, log)": "prospective",
    "Forest (0.1, 7 leaves, 2 min, log)": "prospective",
    "Forest (0.1, 31 leaves, 2 min, log)": "prospective",
    "Forest (0.3, 7 leaves, 2 min, log)": "prospective",
    "Forest (0.3, 31 leaves, 2 min, log)": "prospective",
    "Forest (0.03, 7 leaves, 5 min, log)": "prospective",
    "Forest (0.03, 31 leaves, 5 min, log)": "prospective",
    "Forest (0.1, 7 leaves, 5 min, log)": "prospective",
    "Forest (0.1, 31 leaves, 5 min, log)": "prospective",
    "Forest (0.3, 7 leaves, 5 min, log)": "prospective",
    "Forest (0.3, 31 leaves, 5 min, log)": "prospective",
    "Forest (0.03, 7 leaves, 20 min, log)": "prospective",
    "Forest (0.03, 31 leaves, 20 min, log)": "prospective",
    "Forest (0.1, 7 leaves, 20 min, log)": "prospective",
    "Forest (0.1, 31 leaves, 20 min, log)": "prospective",
    "Forest (0.3, 7 leaves, 20 min, log)": "prospective",
    "Forest (0.3, 31 leaves, 20 min, log)": "prospective",
    "Forest (1, 127 leaves)": "prospective",
}


# Each setting is scored at this many even intervals of its T steps.
N_INTERVALS = 10


# The YDF oblique grid: benchmark_rank1 with these replaced (#281).
YDF_OBLIQUE = {
    "batch-ydf-oblique-e1-d1": {"sparse_oblique_num_projections_exponent": 1.0, "sparse_oblique_projection_density_factor": 1.0},
    "batch-ydf-oblique-e1-d2": {"sparse_oblique_num_projections_exponent": 1.0, "sparse_oblique_projection_density_factor": 2.0},
    "batch-ydf-oblique-e1-d3": {"sparse_oblique_num_projections_exponent": 1.0, "sparse_oblique_projection_density_factor": 3.0},
    "batch-ydf-oblique-e1-d4": {"sparse_oblique_num_projections_exponent": 1.0, "sparse_oblique_projection_density_factor": 4.0},
    "batch-ydf-oblique-e1-d5": {"sparse_oblique_num_projections_exponent": 1.0, "sparse_oblique_projection_density_factor": 5.0},
    "batch-ydf-oblique-e1.5-d1": {"sparse_oblique_num_projections_exponent": 1.5, "sparse_oblique_projection_density_factor": 1.0},
    "batch-ydf-oblique-e1.5-d2": {"sparse_oblique_num_projections_exponent": 1.5, "sparse_oblique_projection_density_factor": 2.0},
    "batch-ydf-oblique-e1.5-d3": {"sparse_oblique_num_projections_exponent": 1.5, "sparse_oblique_projection_density_factor": 3.0},
    "batch-ydf-oblique-e1.5-d4": {"sparse_oblique_num_projections_exponent": 1.5, "sparse_oblique_projection_density_factor": 4.0},
    "batch-ydf-oblique-e1.5-d5": {"sparse_oblique_num_projections_exponent": 1.5, "sparse_oblique_projection_density_factor": 5.0},
    "batch-ydf-oblique-e2-d1": {"sparse_oblique_num_projections_exponent": 2.0, "sparse_oblique_projection_density_factor": 1.0},
    "batch-ydf-oblique-e2-d2": {"sparse_oblique_num_projections_exponent": 2.0, "sparse_oblique_projection_density_factor": 2.0},
    "batch-ydf-oblique-e2-d3": {"sparse_oblique_num_projections_exponent": 2.0, "sparse_oblique_projection_density_factor": 3.0},
    "batch-ydf-oblique-e2-d4": {"sparse_oblique_num_projections_exponent": 2.0, "sparse_oblique_projection_density_factor": 4.0},
    "batch-ydf-oblique-e2-d5": {"sparse_oblique_num_projections_exponent": 2.0, "sparse_oblique_projection_density_factor": 5.0},
    # Round 2 lifts YDF's cap of 6000 directions, which p^2.25 passes.
    "batch-ydf-oblique-e2-d10": {"sparse_oblique_num_projections_exponent": 2.0, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 200000},
    "batch-ydf-oblique-e2-d20": {"sparse_oblique_num_projections_exponent": 2.0, "sparse_oblique_projection_density_factor": 20.0, "sparse_oblique_max_num_projections": 200000},
    "batch-ydf-oblique-e2-d51": {"sparse_oblique_num_projections_exponent": 2.0, "sparse_oblique_projection_density_factor": 51.0, "sparse_oblique_max_num_projections": 200000},
    "batch-ydf-oblique-e2.5-d5": {"sparse_oblique_num_projections_exponent": 2.5, "sparse_oblique_projection_density_factor": 5.0, "sparse_oblique_max_num_projections": 200000},
    "batch-ydf-oblique-e2.5-d10": {"sparse_oblique_num_projections_exponent": 2.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 200000},
    "batch-ydf-oblique-e2.5-d20": {"sparse_oblique_num_projections_exponent": 2.5, "sparse_oblique_projection_density_factor": 20.0, "sparse_oblique_max_num_projections": 200000},
    "batch-ydf-oblique-e2.5-d51": {"sparse_oblique_num_projections_exponent": 2.5, "sparse_oblique_projection_density_factor": 51.0, "sparse_oblique_max_num_projections": 200000},
    "batch-ydf-oblique-e3-d5": {"sparse_oblique_num_projections_exponent": 3.0, "sparse_oblique_projection_density_factor": 5.0, "sparse_oblique_max_num_projections": 200000},
    "batch-ydf-oblique-e3-d10": {"sparse_oblique_num_projections_exponent": 3.0, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 200000},
    "batch-ydf-oblique-e3-d20": {"sparse_oblique_num_projections_exponent": 3.0, "sparse_oblique_projection_density_factor": 20.0, "sparse_oblique_max_num_projections": 200000},
    "batch-ydf-oblique-e3-d51": {"sparse_oblique_num_projections_exponent": 3.0, "sparse_oblique_projection_density_factor": 51.0, "sparse_oblique_max_num_projections": 200000},
    # Round 3: 51^3.5 is about 950,000 directions, under this cap.
    "batch-ydf-oblique-e3.5-d5": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 5.0, "sparse_oblique_max_num_projections": 1000000},
    "batch-ydf-oblique-e3.5-d10": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 1000000},
    "batch-ydf-oblique-e3.5-d20": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 20.0, "sparse_oblique_max_num_projections": 1000000},
    "batch-ydf-oblique-n51-d3": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 3.0, "sparse_oblique_max_num_projections": 51},
    "batch-ydf-oblique-n100-d3": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 3.0, "sparse_oblique_max_num_projections": 100},
    "batch-ydf-oblique-n200-d3": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 3.0, "sparse_oblique_max_num_projections": 200},
    "batch-ydf-oblique-n500-d3": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 3.0, "sparse_oblique_max_num_projections": 500},
    "batch-ydf-oblique-n1000-d3": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 3.0, "sparse_oblique_max_num_projections": 1000},
    "batch-ydf-oblique-n2000-d3": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 3.0, "sparse_oblique_max_num_projections": 2000},
    "batch-ydf-oblique-n5000-d3": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 3.0, "sparse_oblique_max_num_projections": 5000},
    "batch-ydf-oblique-n10000-d3": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 3.0, "sparse_oblique_max_num_projections": 10000},
    "batch-ydf-oblique-n20000-d3": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 3.0, "sparse_oblique_max_num_projections": 20000},
    "batch-ydf-oblique-n50000-d3": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 3.0, "sparse_oblique_max_num_projections": 50000},
    "batch-ydf-oblique-n100000-d3": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 3.0, "sparse_oblique_max_num_projections": 100000},
    "batch-ydf-oblique-n51-d10": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 51},
    "batch-ydf-oblique-n100-d10": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 100},
    "batch-ydf-oblique-n200-d10": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 200},
    "batch-ydf-oblique-n500-d10": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 500},
    "batch-ydf-oblique-n1000-d10": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 1000},
    "batch-ydf-oblique-n2000-d10": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 2000},
    "batch-ydf-oblique-n5000-d10": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 5000},
    "batch-ydf-oblique-n10000-d10": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 10000},
    "batch-ydf-oblique-n20000-d10": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 20000},
    "batch-ydf-oblique-n50000-d10": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 50000},
    "batch-ydf-oblique-n100000-d10": {"sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 100000},
    "batch-ydf-rf-n51-d10": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 51},
    "batch-ydf-rf-n100-d10": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 100},
    "batch-ydf-rf-n200-d10": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 200},
    "batch-ydf-rf-n500-d10": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 500},
    "batch-ydf-rf-n1000-d10": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 1000},
    "batch-ydf-rf-n2000-d10": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 2000},
    "batch-ydf-rf-default": {},
    "batch-ydf-rf-n5000-d10": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 10.0, "sparse_oblique_max_num_projections": 5000},
    "batch-ydf-rf-n51-d1": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 1.0, "sparse_oblique_max_num_projections": 51},
    "batch-ydf-rf-n137-d1": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 1.0, "sparse_oblique_max_num_projections": 137},
    "batch-ydf-rf-n364-d1": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 1.0, "sparse_oblique_max_num_projections": 364},
    "batch-ydf-rf-n970-d1": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 1.0, "sparse_oblique_max_num_projections": 970},
    "batch-ydf-rf-n2601-d1": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 1.0, "sparse_oblique_max_num_projections": 2601},
    "batch-ydf-rf-n51-d2.7": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 2.7, "sparse_oblique_max_num_projections": 51},
    "batch-ydf-rf-n137-d2.7": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 2.7, "sparse_oblique_max_num_projections": 137},
    "batch-ydf-rf-n364-d2.7": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 2.7, "sparse_oblique_max_num_projections": 364},
    "batch-ydf-rf-n970-d2.7": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 2.7, "sparse_oblique_max_num_projections": 970},
    "batch-ydf-rf-n2601-d2.7": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 2.7, "sparse_oblique_max_num_projections": 2601},
    "batch-ydf-rf-n51-d7.1": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 7.1, "sparse_oblique_max_num_projections": 51},
    "batch-ydf-rf-n137-d7.1": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 7.1, "sparse_oblique_max_num_projections": 137},
    "batch-ydf-rf-n364-d7.1": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 7.1, "sparse_oblique_max_num_projections": 364},
    "batch-ydf-rf-n970-d7.1": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 7.1, "sparse_oblique_max_num_projections": 970},
    "batch-ydf-rf-n2601-d7.1": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 7.1, "sparse_oblique_max_num_projections": 2601},
    "batch-ydf-rf-n51-d19": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 19.0, "sparse_oblique_max_num_projections": 51},
    "batch-ydf-rf-n137-d19": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 19.0, "sparse_oblique_max_num_projections": 137},
    "batch-ydf-rf-n364-d19": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 19.0, "sparse_oblique_max_num_projections": 364},
    "batch-ydf-rf-n970-d19": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 19.0, "sparse_oblique_max_num_projections": 970},
    "batch-ydf-rf-n2601-d19": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 19.0, "sparse_oblique_max_num_projections": 2601},
    "batch-ydf-rf-n51-d51": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 51.0, "sparse_oblique_max_num_projections": 51},
    "batch-ydf-rf-n137-d51": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 51.0, "sparse_oblique_max_num_projections": 137},
    "batch-ydf-rf-n364-d51": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 51.0, "sparse_oblique_max_num_projections": 364},
    "batch-ydf-rf-n970-d51": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 51.0, "sparse_oblique_max_num_projections": 970},
    "batch-ydf-rf-n2601-d51": {"split_axis": "SPARSE_OBLIQUE", "sparse_oblique_normalization": "MIN_MAX", "sparse_oblique_num_projections_exponent": 3.5, "sparse_oblique_projection_density_factor": 51.0, "sparse_oblique_max_num_projections": 2601},
}


def checkpoints(setting: dict[str, Any]) -> list[int]:
    """Every T/10 steps from 0 to T, 11 checkpoints."""
    n_steps = setting["n_steps"]
    if n_steps % N_INTERVALS:
        raise ValueError(f"T = {n_steps} does not split into {N_INTERVALS} intervals")
    return list(range(0, n_steps + 1, n_steps // N_INTERVALS))


def time_features(slug: str, setting: dict[str, Any]) -> Any:
    """The arm's time features: harmonic, polynomial or none.

    A polynomial window is fit to the steps seen and runs H steps past the
    last, so it takes H but not T.
    """
    kind = ARMS[slug][3]
    if kind == "harmonic":
        return SinusoidalTimeFeatures()
    if kind == "polynomial":
        return AheadTimeFeatures(POLYNOMIAL[slug], ahead=setting["horizon"])
    if kind == "harmonic-polynomial":
        # #234 step 4 wraps the MLP in these features, as Pro-MLP.
        return HarmonicAheadFeatures(POLYNOMIAL[slug], ahead=setting["horizon"])
    return None


def job_gpu(slugs: list[str], device: str) -> str | None:
    """Name the GPU that the job's arms train on, or None if they use none.

    The job's ``resources`` come from a meter on the CPU, so they name no GPU
    unless this does. A Transformer trains on the device `transformer_device`
    picks from ``device``. A Qwen or Gemma arm's vLLM server, not this process, runs on
    the GPU, so the driver names it. A job of several arms records one GPU,
    as it records one machine.
    """
    if any(ARMS[slug][0] in GPU_LANGUAGE_MODELS for slug in slugs):
        return nvidia_gpu()
    if any(ARMS[slug][1] in ("Transformer", "MLP", "GRU") for slug in slugs):
        chosen = transformer_device(device)
        if chosen == "cuda":  # scratch GPU timing: the MLP and GRU follow
            os.environ["PROLEARN_TORCH_DEVICE"] = "cuda"
        if chosen != "cpu":
            return hardware(chosen).get("gpu")
    return None


def nvidia_gpu() -> str | None:
    """Name the job's first NVIDIA GPU from the driver, or None if none answers.

    ``nvidia-smi`` opens no CUDA context, so it takes none of the memory a
    vLLM server on the same GPU needs.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    names = out.strip().splitlines()
    return names[0].strip() if names else None


def split_stream(
    setting: dict[str, Any], seed: int
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Draw one stream of T + H steps, and split it into past and futures.

    The learner trains on the samples of steps 1 to T. At checkpoint c it is
    scored on K continuations of H steps: future 0 is the stream's own
    samples at steps c + 1 to c + H, and futures 1 to K - 1 are drawn fresh
    from step c on. The label rule depends on the step alone, so the stream's
    state at c is c itself. A step may hold several samples, or none.
    """
    n_steps, grid = setting["n_steps"], checkpoints(setting)
    horizon = setting["horizon"]
    X, y, t, fresh = setting["generator"](
        n_steps + horizon,
        **setting["params"],
        samples_per_step=setting["samples_per_step"],
        checkpoints=grid,
        horizon=horizon,
        n_futures=N_FUTURES - 1,
        random_state=seed,
    )
    starts = np.searchsorted(t, np.asarray(grid), side="right")
    stops = np.searchsorted(t, np.asarray(grid) + horizon, side="right")
    rows = np.concatenate([np.arange(a, b) for a, b in zip(starts, stops, strict=True)])
    own = {
        "X": X[rows],
        "y": y[rows],
        "t": t[rows],
        "checkpoint": np.repeat(np.asarray(grid), stops - starts),
        "future": np.zeros(rows.size, dtype=np.int64),
    }
    fresh = {**fresh, "future": fresh["future"] + 1}
    merged = {key: np.concatenate([own[key], fresh[key]]) for key in own}
    order = np.lexsort((merged["t"], merged["future"], merged["checkpoint"]))
    futures = {key: value[order] for key, value in merged.items()}
    past = t <= n_steps
    return X[past], y[past], t[past], futures


def mlp_params(model: TorchMLPClassifier, mode: str) -> dict[str, Any]:
    """The MLP's settings, as its run records them."""
    if mode == "online":
        return {
            "buffer_size": BUFFER_SIZE,
            "early_stopping": model.early_stopping,
            "validation_fraction": model.validation_fraction,
            "validation_loss": model.validation_loss,
            "max_partial_fit_steps": model.max_partial_fit_steps,
            "solver": model.solver,
            "learning_rate": "constant",
            "learning_rate_init": model.learning_rate_init,
            "weight_decay": model.weight_decay,
            "hidden_layer_sizes": list(model.hidden_layer_sizes),
        }
    return {
        "max_iter": model.max_iter,
        "tol": model.tol,
        "n_iter_no_change": model.n_iter_no_change,
        "early_stopping": model.early_stopping,
        "validation_fraction": model.validation_fraction,
        "validation_loss": model.validation_loss,
        "solver": model.solver,
        "learning_rate": "constant",
        "learning_rate_init": model.learning_rate_init,
        "weight_decay": model.weight_decay,
        "hidden_layer_sizes": list(model.hidden_layer_sizes),
    }


def transformer_device(choice: str = "auto") -> Literal["cpu", "cuda", "mps"]:
    """The device a Transformer runs on here.

    With ``"cpu"``, the CPU. With ``"auto"``, CUDA, then MPS, then the CPU,
    the rule of the Transformer's ``device="auto"``. The script picks the
    device itself, so the meter and the run record the same one.
    """
    if choice == "cpu":
        return "cpu"
    torch = importlib.import_module("torch")
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def transformer_params(
    model: TorchTransformerClassifier, mode: str, horizon: int
) -> dict[str, Any]:
    """The Transformer's settings, as its run records them."""
    params: dict[str, Any] = {
        "device": model.device,
        "d_model": model.d_model,
        "nhead": model.nhead,
        "num_layers": model.num_layers,
        "dim_feedforward": model.dim_feedforward,
        "context_length": model.context_length,
        "n_queries": model.n_queries,
        "positions": model.positions,
        "rope_base": model.rope_base,
        "learning_rate_scale": model.learning_rate_scale,
        "optimizer": "Muon and AdamW, at nanochat's rates",
    }
    if mode == "online":
        return {
            **params,
            "buffer_size": model.context_length + horizon + model.n_queries,
        }
    return {
        **params,
        "batch_size": model.batch_size,
        "max_iter": model.max_iter,
        "tol": model.tol,
        "n_iter_no_change": model.n_iter_no_change,
        "early_stopping": "prospective",
        "validation_fraction": model.validation_fraction,
        "validation_loss": model.validation_loss,
    }


def gru_params(model: TorchGRUClassifier, mode: str, horizon: int) -> dict[str, Any]:
    """The GRU's settings, as its run records them."""
    params: dict[str, Any] = {
        "hidden_size": model.hidden_size,
        "num_layers": model.num_layers,
        "context_length": model.context_length,
        "n_queries": model.n_queries,
        "offset_width": model.offset_width,
        "head_width": model.head_width,
        "solver": model.solver,
        "learning_rate": model.learning_rate,
        "weight_decay": model.weight_decay,
    }
    if mode == "online":
        return {
            **params,
            "buffer_size": model.context_length + horizon + model.n_queries,
        }
    return {
        **params,
        "batch_size": model.batch_size,
        "max_iter": model.max_iter,
        "tol": model.tol,
        "n_iter_no_change": model.n_iter_no_change,
        "early_stopping": "prospective",
        "validation_fraction": model.validation_fraction,
        "validation_loss": model.validation_loss,
    }


def gbt_params(model: HistGradientBoostingClassifier) -> dict[str, Any]:
    """The trees' settings, as their run records them."""
    return {
        "max_iter": model.max_iter,
        "early_stopping": model.early_stopping,
        "validation_fraction": model.validation_fraction,
        "validation_loss": model.validation_loss,
        "n_iter_no_change": model.n_iter_no_change,
        "tol": model.tol,
        "learning_rate": model.learning_rate,
        "max_leaf_nodes": model.max_leaf_nodes,
        "min_samples_leaf": model.min_samples_leaf,
        "flops": model.flops,
    }


def arf_params(model: ARFClassifier) -> dict[str, Any]:
    """The forest's settings, as its run records them. Its buffer holds one
    sample: it learns each new sample once, as it arrives."""
    return {
        "buffer_size": 1,
        "n_models": model.n_models,
        "max_features": model.max_features,
        "lambda_value": model.lambda_value,
        "grace_period": model.grace_period,
    }


def torch_threads() -> int | None:
    """This process's torch threads, or None without torch."""
    try:
        torch = importlib.import_module("torch")
    except ImportError:  # pragma: no cover - depends on the install
        return None
    return int(torch.get_num_threads())


def forecaster_params(model: WorkerClassifier, kind: str) -> dict[str, Any]:
    """The forecaster's settings, as its run records them.

    A pretrained forecaster records its weights' license. A trained one has
    no weights before the stream, so it records none.
    """
    licenses = (
        {"weights_license": WEIGHTS_LICENSES[kind]} if kind in WEIGHTS_LICENSES else {}
    )
    return {
        "worker": model.worker_name,
        "point_forecast": "median",
        **licenses,
        **{k: v for k, v in model.get_params().items() if k not in LAUNCH_PARAMS},
    }


def codex_version() -> str | None:
    """The version `codex --version` prints, or None without codex."""
    try:
        done = subprocess.run(
            ["codex", "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() or None


def language_model_params(model: WorkerClassifier) -> dict[str, Any]:
    """The language model's settings, as its run records them.

    The run records the worker, how the history reaches the model, and,
    when `codex` calls it, the version of `codex`.
    """
    params = model.get_params()
    return {
        "worker": model.worker_name,
        "context": "rows of t, x and y as text, then one future's rows of t and x",
        "number_format": "4 significant figures",
        **(
            {"codex_version": codex_version()}
            if params.get("backend") == "codex"
            else {}
        ),
        **{k: v for k, v in params.items() if k not in LAUNCH_PARAMS},
    }


def run(
    setting: dict[str, Any],
    slug: str,
    seed: int,
    git: dict[str, Any],
    callback: Callable[[dict[str, Any]], object] | None = None,
    device: str = "auto",
    on_checkpoint: Callable[[dict[str, Any]], object] | None = None,
    folder: Path | None = None,
    fresh: bool = False,
    files: RunFiles | None = None,
    last_only: bool = False,
) -> dict[str, Any]:
    """Run one arm on one seed, and return its run for the setting's file.

    ``callback``, if given, gets one dict per step from `evaluate_over_time`.
    ``on_checkpoint``, if given, gets the run as its file entry would hold it
    after each checkpoint, with the checkpoints and series so far.
    ``device`` is ``"auto"`` or ``"cpu"``, as `transformer_device` takes it.

    ``folder``, if given, is the run's `RunFolder`, which saves each
    checkpoint. A run picks up after the last checkpoint saved there, unless
    ``fresh``. A batch learner is refit to that checkpoint. An online learner
    saves its state in each checkpoint's ``learner/`` folder, and loads it
    from the last. The run keeps the git state of its first attempt. When
    a later attempt ran other code, the run lists that code's git states as
    ``resumed_git``.

    ``files``, if given, writes the run as files for a results clone: its
    entry when it starts, each checkpoint's record, its entry again when it
    ends, and ``failed.json`` if it raises an `Exception`.

    ``last_only`` scores the arm at the last checkpoint, t = T, alone, as a
    pilot does. Its risks there pair by seed with the full runs'.
    """
    algorithm, kind, mode, feature_kind = ARMS[slug]
    horizon = setting["horizon"]
    options = ARM_OPTIONS.get(slug, {})
    # A setting's patience, if it sets one, replaces each learner's default.
    patience = (
        {"n_iter_no_change": setting["patience"]} if "patience" in setting else {}
    )
    X, y, t, futures = split_stream(setting, seed)
    grid = checkpoints(setting)
    if slug in POLYNOMIAL:
        # A window fit to the data has no steps to fit before any data, so
        # this arm skips checkpoint 0. Its other checkpoints keep the same
        # futures as every other arm, so their risks still pair by seed.
        keep = futures["checkpoint"] != 0
        futures = {key: value[keep] for key, value in futures.items()}
        grid = [c for c in grid if c != 0]
    if last_only:
        keep = futures["checkpoint"] == grid[-1]
        futures = {key: value[keep] for key, value in futures.items()}
        grid = grid[-1:]
    model: Any
    torch_device: Literal["cpu", "cuda", "mps"] = "cpu"
    if slug.startswith("batch-ydf-rf-"):
        from ydf_scratch import YDFForestClassifier

        model = YDFForestClassifier(random_state=seed, options=YDF_OBLIQUE[slug])
        params = {"learner": "RandomForestLearner", **YDF_OBLIQUE[slug]}
    elif slug.startswith("batch-ydf-"):
        from ydf_scratch import YDFClassifier

        oblique = YDF_OBLIQUE.get(slug)
        template = (
            "benchmark_rank1"
            if oblique
            else slug.removeprefix("batch-ydf-").replace("-", "_")
        )
        model = YDFClassifier(
            template, random_state=seed, options=oblique, **patience
        )
        params = {"template": template, **(oblique or {}),
                  "max_iter": model.max_iter,
                  "n_iter_no_change": model.n_iter_no_change,
                  "validation_fraction": model.validation_fraction,
                  "validation_loss": "log_loss"}
    elif kind == "GBT":
        model = HistGradientBoostingClassifier(
            early_stopping=EARLY_STOPPING[algorithm],
            random_state=seed,
            **patience,
            **options,
        )
        params = gbt_params(model)
    elif kind == "Transformer":
        torch_device = transformer_device(device)
        arguments: dict[str, Any] = {
            "positions": "step" if feature_kind == "rotary" else "index",
            "time_features": time_features(slug, setting),
            "weights": UniformWeights(horizon),
            "learning_rate_scale": TRANSFORMER_RATE_SCALE,
            "n_queries": ONLINE_QUERIES if mode == "online" else 8,
            "early_stopping": mode == "batch",
            "random_state": seed,
            "device": torch_device,
            **SMALL_TRANSFORMER_SETTINGS.get(slug, {}),
            **patience,
            **options,
        }
        model = TorchTransformerClassifier(**arguments)
        params = transformer_params(model, mode, horizon)
    elif kind == "GRU":
        model = TorchGRUClassifier(
            weights=UniformWeights(horizon),
            n_queries=ONLINE_QUERIES if mode == "online" else 8,
            early_stopping=mode == "batch",
            random_state=seed,
            **patience,
            **options,
        )
        params = gru_params(model, mode, horizon)
    elif kind in FORECASTERS:
        if setting["samples_per_step"] != 1:
            raise ValueError(f"{algorithm} needs one sample per step")
        # A trained forecaster takes the run's seed, and the worker runs on
        # as many threads as this process, which its environment records.
        model = (
            DeepARClassifier(
                horizon=horizon,
                random_state=seed,
                n_threads=torch_threads(),
            ).set_params(**SMALL_DEEPAR.get(slug, {}))
            if kind in TRAINED_FORECASTERS
            else FORECASTERS[kind]()
        )
        params = forecaster_params(model, kind)
    elif kind == "LLM":
        model = (
            QwenClassifier(
                seed=seed,
                max_concurrency=ASTRA_CONCURRENCY,
                max_rows_per_call=QWEN_ROWS_PER_CALL,
                **QWEN_NO_THINKING,
            )
            if algorithm == "Qwen"
            else GemmaClassifier(
                seed=seed,
                max_concurrency=ASTRA_CONCURRENCY,
                max_rows_per_call=QWEN_ROWS_PER_CALL,
                **GEMMA_NO_THINKING,
            )
            if algorithm == "Gemma"
            else AstraClassifier(prices=ASTRA_PRICES, max_concurrency=ASTRA_CONCURRENCY)
        )
        params = language_model_params(model)
        if algorithm in LANGUAGE_MODEL_LICENSES:
            params["weights_license"] = LANGUAGE_MODEL_LICENSES[algorithm]
    elif kind == "ARF":
        # Import River before the meter starts, so that no run's training
        # time includes the import.
        importlib.import_module("river.forest")
        model = ARFClassifier(random_state=seed)
        params = arf_params(model)
    else:
        recipe: dict[str, Any] = {
            "solver": "sgd" if mode == "batch" else ONLINE_SOLVER,
            "learning_rate_init": LEARNING_RATE if mode == "batch" else ONLINE_RATE,
            **options,
        }
        model = TorchMLPClassifier(
            **recipe,
            early_stopping=EARLY_STOPPING[algorithm],
            random_state=seed,
            **patience,
        )
        params = mlp_params(model, mode)
    # The Transformer, the GRU, the forecasters and the language models read
    # steps themselves, so they need no wrapper.
    features = time_features(slug, setting)
    if isinstance(features, PolynomialTimeFeatures):
        params["time_feature_params"] = {
            "basis": features.basis,
            "degree": features.degree,
            "window": None if features.window is None else list(features.window),
        }
        if isinstance(features, AheadTimeFeatures):
            params["time_feature_params"]["ahead"] = features.ahead
    if isinstance(features, HarmonicAheadFeatures):
        params["time_feature_params"] = {
            "harmonic_features": SinusoidalTimeFeatures().n_features,
            "basis": features.basis,
            "degree": features.degree,
            "window": None,
            "ahead": features.ahead,
            "scale": "1/sqrt(columns), per set",
        }
    reads_steps = kind in ("Transformer", "GRU", "LLM") or kind in FORECASTERS
    learner: Any = model if reads_steps else ProspectiveClassifier(model, features)
    # A forecaster's worker closes when its run ends, even on an error.
    closing: contextlib.AbstractContextManager[object] = (
        contextlib.closing(model)
        if isinstance(model, WorkerClassifier)
        else contextlib.nullcontext()
    )
    torch_flops = kind in ("MLP", "Transformer", "GRU")
    run_ = {
        "algorithm": algorithm,
        "family": f"{mode} {kind}",
        "time_features": feature_kind,
        "mode": mode,
        "seed": seed,
        "checkpoints": grid,
        "checkpoint_spacing": "linear",
        "weights": "uniform",
        "horizon": horizon,
        "n_futures": N_FUTURES,
        **params,
        "git": git,
    }
    saved: RunFolder | None = None
    if folder is not None:
        saved = RunFolder(folder, {"run": run_}, fresh=fresh)
    with contextlib.ExitStack() as stack:
        restored: list[dict[str, Any]] = []
        if saved is not None:
            stack.enter_context(saved)
            run_ = {**run_, "git": saved.config["run"]["git"]}
            restored = saved.finished()
            if mode == "online" and restored and len(restored) < len(grid):
                # An online learner's state depends on every update before
                # the checkpoint, so it is loaded, not refit.
                learner.load(saved.folders()[-1] / "learner")
        series_so_far = [entry["record"] for entry in restored]
        stack.enter_context(closing)
        meter = stack.enter_context(
            ResourceMeter(torch_flops=torch_flops, device=torch_device)
        )
        if restored:
            meter.load_state_dict(restored[-1]["meter"])
        if files is not None:
            files.start(run_, series_so_far)

        def checkpoint(record: dict[str, Any]) -> None:
            if saved is not None:
                entry = {"record": record, "meter": meter.state_dict(), "git": git}
                learner_files = None
                if mode == "online":

                    def learner_files(folder: Path) -> None:
                        learner.save(folder / "learner")

                saved.save(record["t"], entry, learner_files)
            if files is not None:
                files.checkpoint(record)
            series_so_far.append(record)
            if on_checkpoint is not None:
                done = len(series_so_far)
                partial = {**run_, "checkpoints": grid[:done], "series": series_so_far}
                on_checkpoint(partial)

        try:
            series = evaluate_over_time(
                learner,
                X,
                y,
                t,
                futures,
                UniformWeights(horizon),
                mode=mode,
                buffer_size=params.get("buffer_size", BUFFER_SIZE),
                meter=meter,
                callback=callback,
                on_checkpoint=checkpoint,
                resume=series_so_far[:],
            )
        except Exception as error:
            if files is not None:
                files.fail(error)
            raise
        if saved is not None:
            others: list[dict[str, Any]] = []
            for entry in saved.finished():
                if entry["git"] != run_["git"] and entry["git"] not in others:
                    others.append(entry["git"])
            if others:
                run_ = {**run_, "resumed_git": others}
    if files is not None:
        files.finish(run_)
    return {**run_, "series": series}


def full_exports(clone: Path, name: str, plan: list[tuple[str, int]]) -> list[str]:
    """The runs in a results clone with more than one checkpoint.

    A run's export clears its folder, so a run scored at t = T alone would
    replace them. Each is named as ``<arm>/seed<N>``.
    """
    found = []
    for slug, seed in plan:
        stored = clone / "runs" / name / slug / f"seed{seed}" / "run.json"
        if stored.exists():
            checkpoints = json.loads(stored.read_text())["run"]["checkpoints"]
            if len(checkpoints) > 1:
                found.append(f"{slug}/seed{seed}")
    return found


def run_folder(root: Path, name: str, result: Path, slug: str, seed: int) -> Path:
    """The folder that saves a run's checkpoints.

    It names the setting, the arm and the seed, and ends with a hash of the
    result file's path, so jobs that write other result files, such as from
    other worktrees, keep runs of their own.
    """
    digest = hashlib.sha256(str(result.resolve()).encode()).hexdigest()[:8]
    return root / name / f"{slug}-seed{seed}-{digest}"


def arm_fields(slug: str) -> dict[str, Any]:
    """The arm's algorithm, family, mode and time features, as its runs hold them."""
    algorithm, kind, mode, feature_kind = ARMS[slug]
    return {
        "algorithm": algorithm,
        "family": f"{mode} {kind}",
        "mode": mode,
        "time_features": feature_kind,
    }


def tracker_styles(
    name: str, result: dict[str, Any], slugs: list[str]
) -> dict[str, dict[str, str]]:
    """Each planned arm's style for a progress tracker, keyed by slug.

    A tracker draws a setting's arms together, while the figures split them
    by result, which a tracker cannot know ahead of time. So the setting's
    arms are styled as one figure: the file's earlier arms first, then the
    planned ones, in order, by :func:`prolearn.plotting.arm_styles`. No two
    arms of a setting then share color, line style and marker, unless more
    arms share a color and line style than there are markers, as in a
    tuning grid. A tracker then takes the markers in turn again, where a
    figure would refuse. Each style adds ``label``, the arm's algorithm,
    which tells such arms apart.
    """
    keys = ("algorithm", "family", "mode", "time_features")
    arms: dict[tuple[Any, ...], dict[str, Any]] = {}
    for run_ in result["runs"]:
        arms.setdefault(tuple(run_[k] for k in keys), {k: run_[k] for k in keys})
    where = {}
    for slug in slugs:
        fields = arm_fields(slug)
        key = tuple(fields[k] for k in keys)
        arms.setdefault(key, fields)
        where[slug] = key
    styled: dict[tuple[Any, ...], dict[str, str]] = {}
    taken: dict[tuple[str, str], int] = {}
    for key, arm in arms.items():
        # Each arm alone gives its color and line style. Markers go in turn
        # within a color and line style, as arm_styles gives them, and repeat.
        (style,) = arm_styles([arm], PALETTES.get(name))
        group = (style["color"].lower(), style["dash"])
        rank = taken.get(group, 0)
        taken[group] = rank + 1
        styled[key] = {**style, "marker": MARKERS[rank % len(MARKERS)]}
    return {
        slug: {**styled[key], "label": ARMS[slug][0]} for slug, key in where.items()
    }


def tracker_levels(result: dict[str, Any]) -> dict[str, float]:
    """The file's chance and Bayes levels that have a value, for a tracker."""
    return {
        level: entry["value"]
        for level, entry in result["reference"].items()
        if level in ("chance", "bayes") and entry.get("value") is not None
    }


def describe(samples_per_step: Any) -> int | str:
    """A count as it is, or a distribution by name and parameters."""
    if isinstance(samples_per_step, int):
        return samples_per_step
    name = samples_per_step.dist.name
    args = ", ".join(str(a) for a in samples_per_step.args)
    return f"{name}({args})"


def load_writer(spec: str) -> Callable[..., Any]:
    """Import the function that ``MODULE:FUNCTION`` names."""
    module, _, name = spec.partition(":")
    if not module or not name:
        raise ValueError(f"--progress takes MODULE:FUNCTION, not {spec!r}")
    return getattr(importlib.import_module(module), name)


def arm_key(run_: dict[str, Any]) -> tuple[Any, ...]:
    """The fields that group runs into one arm in a figure."""
    return tuple(run_[k] for k in ("algorithm", "family", "time_features", "mode"))


def with_running(
    runs: list[dict[str, Any]], running: dict[str, Any]
) -> list[dict[str, Any]]:
    """``runs`` and ``running``, with the runs of its arm cut to its checkpoints.

    Every per-checkpoint value is in ``series``, so a cut run is the run as it
    stood at the running run's last checkpoint. If a run of the arm does not
    share those checkpoints, ``runs`` is returned as is.
    """
    n = len(running["checkpoints"])
    joined = []
    for run_ in runs:
        if arm_key(run_) == arm_key(running):
            if run_["checkpoints"][:n] != running["checkpoints"]:
                return runs
            checkpoints, series = run_["checkpoints"][:n], run_["series"][:n]
            run_ = {**run_, "checkpoints": checkpoints, "series": series}
        joined.append(run_)
    return [*joined, running]


def add_progress(parser: argparse.ArgumentParser, help: str) -> None:
    """Add ``--progress``, which defaults to ``$PROLEARN_PROGRESS``."""
    parser.add_argument(
        "--progress",
        metavar="MODULE:FUNCTION",
        default=os.environ.get(PROGRESS_ENV) or None,
        help=f"{help}. By default ${PROGRESS_ENV}, and '' for none",
    )


def check_progress(parser: argparse.ArgumentParser, spec: str | None) -> None:
    """Stop with a usage error if the writer ``spec`` names cannot be loaded.

    Called before any run starts, so a missing tracker stops the script at
    once instead of leaving its runs untracked.
    """
    if not spec:
        return
    try:
        load_writer(spec)
    except ModuleNotFoundError as error:
        parser.error(
            f"--progress {spec!r}, from the flag or ${PROGRESS_ENV}: "
            f"package {error.name!r} is not installed. Add it to the run, "
            f"as in uv run --with /path/to/{error.name}"
        )
    except (ImportError, AttributeError, ValueError) as error:
        parser.error(f"--progress {spec!r}: {error}")


def close_unrun(writer: Any) -> None:
    """Enter and leave a run's writer as interrupted, for a run never started."""
    with contextlib.suppress(BaseException), writer:
        raise KeyboardInterrupt


def main() -> None:
    """Run the named setting's arms and seeds, then write or extend its file.

    Every run finishes, and the git state is read, before the file is written,
    so a new result file does not mark the checkout dirty. With ``--arms`` or
    ``--seeds``, the new runs join the setting's file, or start it if there is
    none. They join under a lock, after the file is read again, so jobs that
    run at once on one setting each keep their runs. The file's earlier runs
    keep their own git commit, which a run from before runs recorded one takes
    from the file. Without either flag, the runs start a new file in place of
    the setting's.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "setting", nargs="?", default="periodic-poisson", choices=SETTINGS
    )
    parser.add_argument("out", nargs="?", type=Path, default=RESULTS)
    parser.add_argument(
        "--arms", help="comma-separated arms to run and append to the file"
    )
    parser.add_argument(
        "--seeds",
        help="comma-separated seeds to run and append to the file, "
        f"from {SEEDS.start} to {SEEDS.stop - 1}",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="with --arms or --seeds, drop the earlier runs of those arms and "
        "seeds from the file first",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu"),
        default="auto",
        help="where the Transformers run: CUDA, then MPS, then the CPU, or the CPU",
    )
    add_progress(
        parser,
        "a progress writer to import. It is called once per run, before "
        "the first run starts, with the run's name and its n_steps, "
        "setting, arm, seed and git state. Each run enters what it "
        "returns, and passes the value entered to evaluate_over_time "
        "as its callback. If a run raises, the writers of the runs not "
        "yet started are entered and left as interrupted",
    )
    parser.add_argument(
        "--runs",
        type=Path,
        default=Path(os.environ.get(RUNS_ENV) or RUNS),
        help="a folder for the run folders, which save each checkpoint so a "
        f"stopped run can resume. By default ${RUNS_ENV}, or checkpoints/ in the "
        "repo",
    )
    parser.add_argument(
        "--export",
        type=Path,
        help="a results clone, to write each run in as files, one per "
        "checkpoint, under runs/<setting>/<arm>/seed<N>/",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="with --export, start a push of the results clone after each write",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="start every run over, removing the checkpoints it saved before",
    )
    parser.add_argument(
        "--last-only",
        action="store_true",
        help="score each run at the last checkpoint alone, t = T, as a pilot",
    )
    parser.add_argument(
        "--track-as",
        help="the setting a progress writer files the runs under, by default "
        "the setting's name. A scratch run passes scratch/<topic>/<setting>, so "
        "its runs never mix with the setting's own",
    )
    args = parser.parse_args()
    check_progress(parser, args.progress)
    name, setting = args.setting, SETTINGS[args.setting]
    path = args.out / f"{name}.json"
    slugs = (
        args.arms.split(",")
        if args.arms
        else [slug for slug in setting["arms"] if slug not in NAMED_ONLY]
    )
    unknown = sorted(set(slugs) - set(setting["arms"]))
    if unknown:
        parser.error(f"arms not in {name}: {', '.join(unknown)}")
    if len(set(slugs)) < len(slugs):
        parser.error(f"--arms names an arm twice: {args.arms}")
    seeds = list(SEEDS)
    if args.seeds:
        try:
            seeds = [int(seed) for seed in args.seeds.split(",")]
        except ValueError:
            parser.error(f"--seeds takes whole numbers: {args.seeds}")
        if len(set(seeds)) < len(seeds):
            parser.error(f"--seeds names a seed twice: {args.seeds}")
        outside = sorted({seed for seed in seeds if seed not in SEEDS})
        if outside:
            parser.error(f"seeds not in {name}: {', '.join(map(str, outside))}")
    adding = bool(args.arms or args.seeds)
    if args.replace and not adding:
        parser.error("--replace needs --arms or --seeds")
    if args.push and args.export is None:
        parser.error("--push needs --export")
    plan = [(slug, seed) for slug in slugs for seed in seeds]
    if args.last_only and args.export is not None:
        full = full_exports(args.export, name, plan)
        if full:
            parser.error(
                "--last-only would replace these full runs in the results "
                f"clone: {', '.join(full)}"
            )
    folders = {
        (slug, seed): run_folder(args.runs, name, path, slug, seed)
        for slug, seed in plan
    }
    planned = {(ARMS[slug][0], seed) for slug, seed in plan}

    def drop(old: dict[str, Any]) -> bool:
        return (old["algorithm"], old["seed"]) in planned

    replace = drop if args.replace else None
    # The file as it was when the job started, which a tracker's styles and
    # levels come from.
    before: list[dict[str, Any]] = []
    if adding and path.exists():
        before = read_result(path)["runs"]
        if replace is not None:
            before = [run for run in before if not replace(run)]
    # The same check runs again when the runs are added. This one stops a
    # job that repeats a run before any training.
    present = {(run["algorithm"], run["seed"]) for run in before}
    repeated = sorted(present & planned)
    if repeated:
        parser.error(
            f"{path.name} already has "
            + ", ".join(f"{algorithm} seed {seed}" for algorithm, seed in repeated)
        )
    with ResourceMeter() as meter:
        resources = meter.resources()
    gpu = job_gpu(slugs, args.device)
    if gpu is not None:
        resources["hardware"]["gpu"] = gpu
    new: dict[str, Any] = {
        "schema_version": 2,
        "setting": {
            "name": name,
            "params": {
                "n_steps": setting["n_steps"],
                **setting["params"],
                "samples_per_step": describe(setting["samples_per_step"]),
            },
        },
        "reference": {
            "bayes": {"value": setting.get("bayes", 0.0)},
            "chance": {"value": 0.5},
        },
        "resources": resources,
        "runs": [],
    }
    git, environment = resources["git"], resources["environment"]
    header = {
        "setting": new["setting"],
        "reference": new["reference"],
        "resources": {k: v for k, v in resources.items() if k != "environment"},
    }
    runs: list[dict[str, Any]] = []
    shown = {**new, "runs": list(before)}
    # Every run's writer is made before the first run starts, so a tracker
    # can show the runs still waiting.
    writers: list[Any] = []
    started = 0
    try:
        if args.progress:
            make = load_writer(args.progress)
            styles = tracker_styles(name, shown, slugs)
            levels = tracker_levels(shown)
            track = args.track_as or name
            for slug, seed in plan:
                writers.append(
                    make(
                        f"{track.replace('/', '-')}-{slug}-seed{seed}",
                        n_steps=setting["n_steps"],
                        setting=track,
                        arm=slug,
                        seed=seed,
                        commit=git["sha"],
                        dirty=git["dirty"],
                        curve_metric="eval/prospective_risk",
                        style=styles[slug],
                        levels=levels,
                        hardware=hardware(
                            transformer_device(args.device)
                            if ARMS[slug][1] == "Transformer"
                            else "cpu"
                        ),
                    )
                )
        for i, (slug, seed) in enumerate(plan):
            writer = writers[i] if writers else contextlib.nullcontext()
            started = i + 1
            with writer as callback:
                record = run(
                    setting,
                    slug,
                    seed,
                    git,
                    callback,
                    device=args.device,
                    folder=folders[slug, seed],
                    fresh=args.fresh,
                    last_only=args.last_only,
                    files=None
                    if args.export is None
                    else RunFiles(
                        args.export,
                        header,
                        slug,
                        seed,
                        extra={"environment": environment},
                        push=args.push,
                    ),
                )
                # Each run records its environment, as it does its commit,
                # since runs appended to a file may come from another one.
                runs.append({**record, "environment": environment})
    except BaseException:
        # The runs that never started are left as interrupted, so no tracker
        # shows them waiting for good.
        for writer in writers[started:]:
            close_unrun(writer)
        raise
    print(add_runs(path, runs, new, drop=replace, restart=not adding))
    # The runs are in the result file now, so their checkpoints are not needed.
    for folder in folders.values():
        if folder.exists():
            shutil.rmtree(folder)


def stop(signum: int, frame: object) -> None:
    """Raise `SystemExit` for a signal, so the cleanup a stop runs runs too.

    Python ends on SIGTERM without unwinding, so without this a killed sweep
    would leave its unstarted runs waiting in a tracker. Later signals are
    ignored, so a second one does not cut that cleanup short.
    """
    signal.signal(signum, signal.SIG_IGN)
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    main()

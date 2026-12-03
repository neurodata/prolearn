"""Run the MLPs, the trees, the Transformers and the GRUs, with and without
time, on a task that changes over time.

Three settings, each from Bai et al. (AGI 2025):

- ``periodic-poisson``, Fig. 2: the label is the sign of x, flipped in every
  second block of P = 10 steps, with a Poisson(1) number of samples per step.
- ``periodic-single``: the same task, with one sample per step.
- ``linear-drift``, Fig. 3: two classes whose intervals drift by 0.1 per
  step and never return, with 20 samples per step. It adds MLP arms with
  polynomial time features, which can extend a trend.
- ``linear-drift-steep``: the same task with a slope of 0.4. It runs every
  learner arm of the periodic settings as well. The pretrained forecasters
  read one value per step, so they run on neither drift setting.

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

    uv run --extra torch --extra plot python experiments/run_periodic.py \
        periodic-poisson --arms batch-gbt-harmonic,batch-gbt
    uv run --extra torch --extra plot python experiments/run_periodic.py \
        periodic-poisson --arms batch-mlp,online-mlp --replace
    uv run --extra torch --extra plot python experiments/run_periodic.py \
        linear-drift
    uv run --extra torch --extra plot python experiments/run_periodic.py \
        linear-drift --arms batch-mlp --seeds 0
    uv run --extra torch --extra benchmarks --extra plot \
        python experiments/run_periodic.py periodic-poisson \
        --arms online-arf-harmonic,online-arf
    uv run --extra torch --extra benchmarks --extra plot \
        python experiments/run_periodic.py periodic-single \
        --arms batch-mlp-harmonic,batch-mlp

``--extra plot`` is needed only for ``--live``, below.

``--progress`` defaults to the environment variable ``PROLEARN_PROGRESS``,
when it is set and not empty, and ``--progress ""`` turns it off. If the
writer it names cannot be imported, the script stops before any run starts.
For example, to track every run with a tracker installed on its own:

    export PROLEARN_PROGRESS=tracker:writer
    uv run --extra torch --extra plot --with /path/to/tracker \
        python experiments/run_periodic.py periodic-poisson

Each run saves its checkpoints as it goes, in a run folder under ``--runs``,
by default ``$PROLEARN_RUNS``, or ``checkpoints/`` in the repo. Point it outside the
worktree, so a run outlives its worktree. Run the same command again after a
stop, and each run picks up after its last saved checkpoint, and each
finished run is not run again. A batch learner is refit to that checkpoint,
and an online learner loads the state it saved there. ``--fresh`` starts
every run over. The run folders are removed once their runs are in the
result file.

``--export`` names a results clone. Each run is written there as it goes,
one file per checkpoint, under ``runs/<setting>/<arm>/seed<N>/``, in the
format ``run_files.py`` describes. A rerun of an arm and seed replaces its
folder. ``push_runs.py`` pushes the new files from the clone.

``--live`` names a folder, by default ``$PROLEARN_LIVE``, for figures drawn
while the sweep runs. At each checkpoint of each run, the result so far is
written to ``<folder>/<setting>/result.json`` and ``draw_periodic.py``
redraws the setting's figures beside it, in a process of its own, so the run
does not wait. The figures are the Experiments page's, from fewer runs. They
need matplotlib: add ``--extra plot``. A sweep stopped by SIGTERM draws its
last checkpoint before it exits.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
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
    WorkerClassifier,
)
from prolearn.datasets import make_linear_drift, make_periodic
from prolearn.ensemble import HistGradientBoostingClassifier
from prolearn.model_selection import evaluate_over_time
from prolearn.nn import (
    TorchGRUClassifier,
    TorchMLPClassifier,
    TorchTransformerClassifier,
)
from prolearn.plotting import arm_styles
from prolearn.preprocessing import PolynomialTimeFeatures, SinusoidalTimeFeatures
from prolearn.prospective import ProspectiveClassifier
from prolearn.resources import ResourceMeter
from prolearn.results import _locked, add_runs, read_result, write_result
from prolearn.weights import UniformWeights

# Where result files go when no folder is named: gitignored, since the docs
# draw from runs/, which --export writes.
RESULTS = Path(__file__).resolve().parents[1] / "checkpoints" / "results"
N_FUTURES = 100
BUFFER_SIZE = 8
LEARNING_RATE = 0.3
ONLINE_SOLVER = "adagrad"
ONLINE_RATE = 0.1
# Online MLPs that train with their own learning rate and epochs per update.
# Pro-OMLP (Legendre) learns little at the shared settings. A sweep on seed 0
# of linear-drift-steep picked these: the only setting that reached the Bayes
# risk and stayed there. Higher rates diverged.
ONLINE_TUNED: dict[str, dict[str, float | int]] = {
    "Pro-OMLP (Legendre)": {"learning_rate_init": 1.0, "max_partial_fit_steps": 50},
}
SEEDS = range(3)
PROGRESS_ENV = "PROLEARN_PROGRESS"
LIVE_ENV = "PROLEARN_LIVE"
RUNS_ENV = "PROLEARN_RUNS"
# Where run folders go when $PROLEARN_RUNS is not set: gitignored. The
# repo's runs/ holds the results pushed from each machine instead.
RUNS = Path(__file__).resolve().parents[1] / "checkpoints"
DRAW = Path(__file__).resolve().with_name("draw_periodic.py")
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
            "batch-transformer-monomial-ahead",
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
            "batch-transformer-small-harmonic",
            "batch-transformer-small-rotary",
            "batch-transformer-small",
            "batch-transformer-small-rotary-context64",
            "batch-astra",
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
    "batch-astra": ("Astra", "LLM", "batch", "steps"),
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
)
# Each small Transformer arm's settings, in place of the defaults. RoPE-TF
# (small, context 64) keeps the small sizes with the default context of 64,
# to tell the context apart from the size (#180). With one sample per step, a
# context of 8 spans fewer steps than the 10 between the periodic task's
# switches, and one of 64 spans several switches.
SMALL_TRANSFORMER_SETTINGS: dict[str, dict[str, int]] = {
    **dict.fromkeys(SMALL_TRANSFORMER_ARMS, SMALL_TRANSFORMER),
    "batch-transformer-small-rotary-context64": {
        **SMALL_TRANSFORMER,
        "context_length": 64,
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
    # wrapper does.
    "batch-transformer-monomial-ahead": "monomial",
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
# The license of each forecaster's weights, as its run records it.
WEIGHTS_LICENSES = {"Chronos-2": "Apache-2.0"}
# The language models: each reads the history as text at each checkpoint, and
# labels each future in context. Astra calls OpenAI's Responses API and bills
# by the token, so it runs only when --arms names it.
LANGUAGE_MODELS: dict[str, type[AstraClassifier]] = {"Astra": AstraClassifier}
NAMED_ONLY = {"batch-astra"}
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
}
PALETTES: dict[str, dict[str, str]] = {
    "linear-drift": DRIFT_COLORS,
    "linear-drift-steep": DRIFT_COLORS,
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
}


# Each setting is scored at this many even intervals of its T steps.
N_INTERVALS = 10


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
    return None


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
    }


def gru_params(model: TorchGRUClassifier, mode: str, horizon: int) -> dict[str, Any]:
    """The GRU's settings, as its run records them."""
    params: dict[str, Any] = {
        "hidden_size": model.hidden_size,
        "num_layers": model.num_layers,
        "context_length": model.context_length,
        "n_queries": model.n_queries,
        "learning_rate": model.learning_rate,
        "optimizer": "AdamW, weight decay 0.01",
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
    }


def gbt_params(model: HistGradientBoostingClassifier) -> dict[str, Any]:
    """The trees' settings, as their run records them."""
    return {
        "max_iter": model.max_iter,
        "early_stopping": model.early_stopping,
        "validation_fraction": model.validation_fraction,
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
    """
    algorithm, kind, mode, feature_kind = ARMS[slug]
    horizon = setting["horizon"]
    X, y, t, futures = split_stream(setting, seed)
    grid = checkpoints(setting)
    if slug in POLYNOMIAL:
        # A window fit to the data has no steps to fit before any data, so
        # this arm skips checkpoint 0. Its other checkpoints keep the same
        # futures as every other arm, so their risks still pair by seed.
        keep = futures["checkpoint"] != 0
        futures = {key: value[keep] for key, value in futures.items()}
        grid = [c for c in grid if c != 0]
    model: Any
    torch_device: Literal["cpu", "cuda", "mps"] = "cpu"
    if kind == "GBT":
        model = HistGradientBoostingClassifier(
            early_stopping=EARLY_STOPPING[algorithm], random_state=seed
        )
        params = gbt_params(model)
    elif kind == "Transformer":
        torch_device = transformer_device(device)
        model = TorchTransformerClassifier(
            positions="step" if feature_kind == "rotary" else "index",
            time_features=time_features(slug, setting),
            weights=UniformWeights(horizon),
            learning_rate_scale=TRANSFORMER_RATE_SCALE,
            n_queries=ONLINE_QUERIES if mode == "online" else 8,
            early_stopping=mode == "batch",
            random_state=seed,
            device=torch_device,
            **SMALL_TRANSFORMER_SETTINGS.get(slug, {}),
        )
        params = transformer_params(model, mode, horizon)
    elif kind == "GRU":
        model = TorchGRUClassifier(
            weights=UniformWeights(horizon),
            n_queries=ONLINE_QUERIES if mode == "online" else 8,
            early_stopping=mode == "batch",
            random_state=seed,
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
            )
            if kind in TRAINED_FORECASTERS
            else FORECASTERS[kind]()
        )
        params = forecaster_params(model, kind)
    elif kind == "LLM":
        model = LANGUAGE_MODELS[algorithm](
            prices=ASTRA_PRICES, max_concurrency=ASTRA_CONCURRENCY
        )
        params = language_model_params(model)
    elif kind == "ARF":
        # Import River before the meter starts, so that no run's training
        # time includes the import.
        importlib.import_module("river.forest")
        model = ARFClassifier(random_state=seed)
        params = arf_params(model)
    else:
        training: dict[str, Any] = (
            {"solver": "sgd", "learning_rate_init": LEARNING_RATE}
            if mode == "batch"
            else {
                "solver": ONLINE_SOLVER,
                "learning_rate_init": ONLINE_RATE,
                **ONLINE_TUNED.get(algorithm, {}),
            }
        )
        model = TorchMLPClassifier(
            early_stopping=EARLY_STOPPING[algorithm],
            random_state=seed,
            **training,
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
    arms of a setting then share color, line style and marker. Each style
    adds ``label``, the arm's algorithm.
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
    styled = dict(
        zip(arms, arm_styles(list(arms.values()), PALETTES.get(name)), strict=True)
    )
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


def merge_jobs(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The runs of every live job of a setting, as one figure shows them.

    Each job holds its finished runs, earlier runs from the result file among
    them, and its running run or ``None``. A finished run held by several
    jobs appears once, and a running run takes the place of a finished copy.
    A run running in two jobs at once, which two jobs given the same seeds
    start, appears once, with its longer series. Each running run then joins
    by `with_running`, longest first, so an arm with several running seeds
    is cut to the checkpoints all of them reached. A running run off its
    arm's checkpoints is left out, as `with_running` leaves it.
    """
    finished: dict[tuple[Any, ...], dict[str, Any]] = {}
    running: dict[tuple[Any, ...], dict[str, Any]] = {}
    for job in jobs:
        for run_ in job["runs"]:
            finished.setdefault((*arm_key(run_), run_["seed"]), run_)
        run_ = job["running"]
        if run_ is not None:
            key = (*arm_key(run_), run_["seed"])
            if len(run_["checkpoints"]) > len(
                running.get(key, {"checkpoints": []})["checkpoints"]
            ):
                running[key] = run_
    runs = [run_ for key, run_ in finished.items() if key not in running]
    for run_ in sorted(running.values(), key=lambda r: -len(r["checkpoints"])):
        runs = with_running(runs, run_)
    return runs


def started(pid: int) -> str | None:
    """When process ``pid`` started, as ``ps`` gives it, or ``None`` if none runs.

    With the pid, it names a process, since a pid alone may be reused. The
    time is in UTC and the C locale, so jobs with other settings agree on it.
    """
    shown = subprocess.run(
        ["ps", "-o", "lstart=", "-p", str(pid)],
        capture_output=True, text=True, check=False,
        env={**os.environ, "LC_ALL": "C", "TZ": "UTC"},
    )  # fmt: skip
    return shown.stdout.strip() or None


def alive(job: Path) -> bool:
    """Whether the job that wrote ``job`` may still be running.

    The job runs if a process with its pid runs on its host, started when
    it did. A job on another host is taken to be running, since its process
    cannot be checked from here, and so is one whose file cannot be read.
    A file that is not a job's is taken to be a dead job's.
    """
    try:
        text = job.read_text()
    except OSError:
        return True
    try:
        owner = json.loads(text)["job"]
        if owner["host"] != socket.gethostname():
            return True
        pid = int(owner["pid"])
    except (ValueError, KeyError, TypeError):
        return False
    now = started(pid) if pid > 0 else None
    return now is not None and now == owner.get("started")


class LiveFigures:
    """Write the result so far and redraw its figures as runs go.

    Several jobs of one setting, such as seeds split across queue slots, may
    run at once, and they share the folder ``folder / name``. Each job saves
    its runs in a file of its own there, ``job-<host>-<pid>.json``, and leaves
    the other jobs' files alone. Each redraw merges every job's file, by
    `merge_jobs`, into ``result.json`` beside them, and draws its figures.
    So the figures change whenever any job saves a checkpoint. An arm's seeds
    must share checkpoints in a figure, so the arm's finished seeds are cut
    to its running seeds' checkpoints. Each redraw runs ``draw_periodic.py``
    in a process of its own, and training never waits for one: while a
    redraw runs, later results are saved, and the next update after it
    draws them.
    """

    def __init__(self, folder: Path, name: str) -> None:
        self.folder = folder / name
        self.name = name
        self.drawing: subprocess.Popen[bytes] | None = None
        self.stale = False
        pid = os.getpid()
        self.owner = {"host": socket.gethostname(), "pid": pid, "started": started(pid)}
        self.job = self.folder / f"job-{self.owner['host']}-{pid}.json"
        with self.locked():
            self.save({"runs": []}, None)
            # The files of jobs that have ended, from this sweep or an
            # earlier one, are removed. Their finished runs are in the result
            # file, which a job that adds runs to it starts from.
            others = [job for job in self.folder.glob("job-*.json") if job != self.job]
            running = False
            for job in others:
                if alive(job):
                    running = True
                else:
                    job.unlink(missing_ok=True)
            # Figures from an earlier sweep would pass for this one's, but
            # those of a job still running are this sweep's.
            if not running:
                for old in [*self.folder.glob("*.svg"), self.folder / "result.json"]:
                    old.unlink(missing_ok=True)

    def locked(self) -> contextlib.AbstractContextManager[None]:
        """Hold the folder's lock, so jobs change its files one at a time.

        Without it, a job could replace ``result.json`` with a merge older
        than the one another job just wrote.
        """
        self.folder.mkdir(parents=True, exist_ok=True)
        return _locked(self.folder / "result.json")

    def save(self, result: dict[str, Any], running: dict[str, Any] | None) -> None:
        """Save this job's runs, and ``running`` if any, to its own file."""
        self.folder.mkdir(parents=True, exist_ok=True)
        partial = self.job.with_name(f".{self.job.name}.tmp")
        partial.write_text(
            json.dumps(
                {"job": self.owner, "runs": result["runs"], "running": running},
                allow_nan=False,
            )
        )
        os.replace(partial, self.job)

    def update(
        self, result: dict[str, Any], running: dict[str, Any] | None = None
    ) -> None:
        """Save ``result``, with ``running`` if it has a checkpoint, and redraw.

        Every live job's runs are merged into the drawn result, by
        `merge_jobs`.
        """
        if running is not None and not running["series"]:
            running = None
        with self.locked():
            self.save(result, running)
            jobs = []
            for job in sorted(self.folder.glob("job-*.json")):
                with contextlib.suppress(OSError, ValueError, KeyError):
                    saved = json.loads(job.read_text())
                    jobs.append({"runs": saved["runs"], "running": saved["running"]})
            runs = merge_jobs(jobs)
            if not runs:
                return
            write_result(self.folder / "result.json", {**result, "runs": runs})
        self.stale = True
        if self.drawing is None or self.drawing.poll() is not None:
            self.draw()

    def draw(self) -> None:
        """Start drawing the saved result."""
        self.stale = False
        self.drawing = subprocess.Popen(
            [sys.executable, str(DRAW), self.name, "--result",
             str(self.folder / "result.json"), "--out", str(self.folder)],
            stdout=subprocess.DEVNULL,
        )  # fmt: skip

    def wait(self) -> None:
        """Wait for the redraws, then draw the latest saved result if needed.

        A redraw that failed, as one killed with the sweep does, is run again.
        """
        if self.drawing is not None and self.drawing.wait() != 0:
            self.stale = True
        if self.stale:
            self.draw()
            assert self.drawing is not None
            self.drawing.wait()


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
        "--live",
        default=os.environ.get(LIVE_ENV) or None,
        help="a folder for the setting's figures, redrawn after each run. "
        f"By default ${LIVE_ENV}, and '' for none",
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
        "--fresh",
        action="store_true",
        help="start every run over, removing the checkpoints it saved before",
    )
    args = parser.parse_args()
    check_progress(parser, args.progress)
    args.live = Path(args.live) if args.live else None
    if args.live is not None and importlib.util.find_spec("matplotlib") is None:
        parser.error(
            f"--live {str(args.live)!r}, from the flag or ${LIVE_ENV}, draws "
            "figures with matplotlib: add --extra plot"
        )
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
    plan = [(slug, seed) for slug in slugs for seed in seeds]
    folders = {
        (slug, seed): run_folder(args.runs, name, path, slug, seed)
        for slug, seed in plan
    }
    planned = {(ARMS[slug][0], seed) for slug, seed in plan}

    def drop(old: dict[str, Any]) -> bool:
        return (old["algorithm"], old["seed"]) in planned

    replace = drop if args.replace else None
    # The file as it was when the job started, which the live figures show
    # with the new runs.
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
            "bayes": {"value": 0.0},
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
    live = LiveFigures(args.live, name) if args.live is not None else None
    if live is not None:
        live.update(shown)
    # Every run's writer is made before the first run starts, so a tracker
    # can show the runs still waiting.
    writers: list[Any] = []
    started = 0
    try:
        if args.progress:
            make = load_writer(args.progress)
            styles = tracker_styles(name, shown, slugs)
            levels = tracker_levels(shown)
            for slug, seed in plan:
                writers.append(
                    make(
                        f"{name}-{slug}-seed{seed}",
                        n_steps=setting["n_steps"],
                        setting=name,
                        arm=slug,
                        seed=seed,
                        commit=git["sha"],
                        dirty=git["dirty"],
                        curve_metric="eval/prospective_risk",
                        style=styles[slug],
                        levels=levels,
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
                    on_checkpoint=None
                    if live is None
                    else functools.partial(live.update, shown),
                    folder=folders[slug, seed],
                    fresh=args.fresh,
                    files=None
                    if args.export is None
                    else RunFiles(
                        args.export,
                        header,
                        slug,
                        seed,
                        extra={"environment": environment},
                    ),
                )
                # Each run records its environment, as it does its commit,
                # since runs appended to a file may come from another one.
                runs.append({**record, "environment": environment})
                shown["runs"].append(runs[-1])
            if live is not None:
                live.update(shown)
    except BaseException:
        # The runs that never started are left as interrupted, so no tracker
        # shows them waiting for good.
        for writer in writers[started:]:
            close_unrun(writer)
        raise
    finally:
        if live is not None:
            live.wait()
    print(add_runs(path, runs, new, drop=replace, restart=not adding))
    # The runs are in the result file now, so their checkpoints are not needed.
    for folder in folders.values():
        if folder.exists():
            shutil.rmtree(folder)


def stop(signum: int, frame: object) -> None:
    """Raise `SystemExit` for a signal, so the cleanup a stop runs runs too.

    Python ends on SIGTERM without unwinding, so without this a killed sweep
    would skip its last live redraw, and leave its unstarted runs waiting in
    a tracker. Later signals are ignored, so a second one does not cut that
    cleanup short.
    """
    signal.signal(signum, signal.SIG_IGN)
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    main()

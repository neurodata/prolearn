"""Run the MLPs, the trees, the Transformers and the GRUs, with and without
time, on a task that changes over time.

The settings, after Bai et al. (AGI 2025), and two for tuning:

- ``periodic-poisson``, Fig. 2: the label is the sign of x, flipped in every
  second block of P = 10 steps, with a Poisson(1) number of samples per step.
- ``periodic-single``: the same task, with one sample per step.
- ``linear-drift-steep``, Fig. 3 at a slope of 0.4: two classes whose
  intervals drift by 0.4 per step and never return, with 20 samples per
  step. It adds MLP arms with polynomial time features, which can extend a
  trend, and runs every learner arm of the periodic settings as well. The
  forecasters read one value per step, so they do not run on it.
- ``linear-drift-steep-single``: steep drift with one sample per step, so
  the forecasters run on drift, beside the batch and online MLPs.
- ``periodic-drift``: periodic and drifting at once, with 20 samples per
  step.
- ``xor-trunk`` and ``block-parity``: the tuning settings, with one sample
  of many inputs per step.
- ``foraging``: the control task, where an agent acts and pays a cost. Its
  losses are costs per step. DQN runs in its own environment.
- ``hierarchical-markov``: Scenario 3 of De Silva et al. (NeurIPS 2024), a
  hierarchical Markov process over tasks on 2-D inputs, as their code draws
  it.

Writes each run as one folder, ``<setting>/<arm>/seed<N>/``, under
``--folders``, in the format ``run_output.py`` describes: ``config.json``,
``metrics.jsonl``, ``predictions.jsonl`` with the predicted label of every
evaluated sample, ``checkpoints/``, and ``failed.json`` if the run raises.
``--folders`` is by default ``$PROLEARN_RUNS``, or ``checkpoints/folders/`` in
the repo. The docs draw from ``results/``, which ``runboard publish`` writes
from these folders.
With ``--arms``, it runs only the named arms. ``--seeds`` does the same for
the named seeds, so one setting's runs can split across jobs that run at once.
Every run records the git commit it ran at. Each seed draws one stream of
T + H steps, the same for every arm, so their risks pair by seed. At each
checkpoint the arm is scored on K continuations: the stream's next H steps,
and K - 1 drawn fresh. Run from the repo root, naming the setting:

    uv run --extra torch --extra plot python experiments/run_settings.py \
        periodic-poisson --arms batch-gbt-harmonic,batch-gbt
    uv run --extra torch --extra plot python experiments/run_settings.py \
        periodic-poisson --arms batch-mlp,online-mlp
    uv run --extra torch --extra plot python experiments/run_settings.py \
        linear-drift-steep
    uv run --extra torch --extra plot python experiments/run_settings.py \
        linear-drift-steep --arms batch-mlp --seeds 0
    uv run --extra torch --extra baselines --extra plot \
        python experiments/run_settings.py periodic-poisson \
        --arms online-arf-harmonic,online-arf
    uv run --extra torch --extra baselines --extra plot \
        python experiments/run_settings.py periodic-single \
        --arms batch-mlp-harmonic,batch-mlp

Each run saves its checkpoints as it goes, in its folder's ``checkpoints/``.
Point ``--folders`` outside the worktree, so a run outlives its worktree. Run
the same command again after a stop, and each run picks up after its last
saved checkpoint, and each finished run is not run again. A batch learner is
refit to that checkpoint, and an online learner loads the state it saved
there. ``--fresh`` starts every run over. A DQN run takes seconds, so it
always starts over.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import importlib
import json
import os
import subprocess
import tempfile
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from arms import ARMS, CONTROL_ARMS, GPU_KINDS, NAMED_ONLY, SETTING_ARMS
from run_folder import RunFolder
from run_output import RunOutput
from scipy.stats import poisson

from prolearn.baselines import (
    _CALLER_VARIABLES,
    ARFClassifier,
    AstraClassifier,
    Chronos2Classifier,
    DeepARClassifier,
    GemmaClassifier,
    QwenClassifier,
    WorkerClassifier,
    YDFObliqueClassifier,
)
from prolearn.control import ProspectiveController, control_over_time
from prolearn.datasets import (
    make_block_parity,
    make_hierarchical_markov,
    make_linear_drift,
    make_periodic,
    make_periodic_drift,
    make_periodic_regression,
    make_xor_trunk,
)
from prolearn.ensemble import HistGradientBoostingClassifier
from prolearn.environments import Foraging
from prolearn.model_selection import evaluate_over_time
from prolearn.nn import (
    TorchGRUClassifier,
    TorchMLPClassifier,
    TorchMLPRegressor,
    TorchTransformerClassifier,
)
from prolearn.nn._device import resolve_device
from prolearn.preprocessing import PolynomialTimeFeatures, SinusoidalTimeFeatures
from prolearn.prospective import ProspectiveClassifier, ProspectiveRegressor
from prolearn.resources import ResourceMeter, hardware
from prolearn.results import _validate, _validator
from prolearn.weights import UniformWeights

N_FUTURES = 100
BUFFER_SIZE = 8
LEARNING_RATE = 0.3
ONLINE_SOLVER = "adagrad"
ONLINE_RATE = 0.1
# The online MLP holds out one or two steps, a few samples each, so its stopping
# scores them by the cross-entropy. The batch learners keep the 0-1 loss (#281).
ONLINE_VALIDATION_LOSS = "log_loss"
SEEDS = range(5)
BASELINES = Path(__file__).resolve().parents[1] / "baselines"
FOLDERS_ENV = "PROLEARN_RUNS"
# Where run folders go when $PROLEARN_RUNS is not set: gitignored.
FOLDERS = Path(__file__).resolve().parents[1] / "checkpoints" / "folders"
# The parameters that set how a worker runs, not what it computes.
LAUNCH_PARAMS = ("baselines_dir", "timeout", "log_file")
# The factor on nanochat's rates for the Transformers: its rates, unscaled.
TRANSFORMER_RATE_SCALE = 1.0
# Queries per online Transformer or GRU step: the latest 64 samples, which span more
# than one task block, so the model reads the task from the context.
ONLINE_QUERIES = 64
# Each setting's generator and its own arguments, length, samples per step,
# horizon, checkpoint spacing and arms. Checkpoints are evenly spaced, since
# the time axis is linear. A setting may also give its loss, the 0-1 loss if
# not, its Bayes and chance levels, 0 and 0.5 if not, and a batch MLP's step
# size in place of LEARNING_RATE.
# A control setting gives its environment in place of a generator, and its
# checkpoints, every 10 steps, since its runs take seconds. Its Bayes and
# chance levels are the losses of the best policy and of random moves, averaged
# over every cell and phase.
SETTINGS: dict[str, dict[str, Any]] = {
    "foraging": {
        "environment": Foraging,
        "params": Foraging().get_params(),
        "n_steps": 1000,
        "n_warm_up": 200,
        "horizon": 100,
        "checkpoints": list(range(10, 1001, 10)),
        "loss": "cost",
        "bayes": -2.3967,
        "chance": -0.3550,
        "arms": SETTING_ARMS["foraging"],
    },
    "periodic-poisson": {
        "generator": make_periodic,
        "params": {"period": 10},
        "n_steps": 500,
        "samples_per_step": poisson(1),
        "horizon": 200,
        "arms": SETTING_ARMS["periodic-poisson"],
    },
    "linear-drift-steep": {
        "generator": make_linear_drift,
        "params": {"slope": 0.4},
        "n_steps": 500,
        "samples_per_step": 20,
        "horizon": 50,
        "arms": SETTING_ARMS["linear-drift-steep"],
    },
    "linear-drift-steep-single": {
        "generator": make_linear_drift,
        "params": {"slope": 0.4},
        "n_steps": 500,
        "samples_per_step": 1,
        "horizon": 50,
        "arms": SETTING_ARMS["linear-drift-steep-single"],
    },
    "periodic-single": {
        "generator": make_periodic,
        "params": {"period": 10},
        "n_steps": 500,
        "samples_per_step": 1,
        "horizon": 200,
        "arms": SETTING_ARMS["periodic-single"],
    },
    # The regression version of periodic-single: the slope changes sign at each
    # switch (#389). The targets have variance 1, so always predicting 0 scores
    # 1, the chance level. The Bayes risk is the noise's variance. At
    # LEARNING_RATE, training on the squared error diverged on some seeds in a
    # NumPy copy of the network, so it trains at a third of that.
    "periodic-regression": {
        "generator": make_periodic_regression,
        "params": {"period": 10, "slope": 0.6514, "noise": 0.1},
        "n_steps": 500,
        "samples_per_step": 1,
        "horizon": 200,
        "loss": "squared_error",
        "bayes": 0.01,
        "chance": 1.0,
        "learning_rate_init": 0.1,
        "arms": SETTING_ARMS["periodic-regression"],
    },
    # Periodic and drifting at once: Gaussian sides 2 above and below a
    # boundary that moves 0.4 per step, with labels that flip every 10 steps
    # (#235). The Bayes risk is Phi(-2).
    "periodic-drift": {
        "generator": make_periodic_drift,
        "params": {"slope": 0.4, "period": 10, "signal": 2.0},
        "n_steps": 500,
        "samples_per_step": 20,
        "horizon": 50,
        "bayes": 0.02275,
        "arms": SETTING_ARMS["periodic-drift"],
    },
    # Rotated XOR Trunk, on which each family's recipe is tuned (#281, #286).
    # Samples are i.i.d. across steps, so the risk at t = T averages
    # K x H = 20,000 fresh samples. Every linear rule scores chance. The Bayes
    # risk is xor_trunk_bayes_risk's, to 6 places. Runs here stop after 30
    # epochs without a better held-out error.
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
        "bayes": 0.130049,
        "patience": 30,
        "arms": SETTING_ARMS["xor-trunk"],
    },
    # Scenario 3 of De Silva et al. (2024), as their code draws it, with
    # their period of 20 (#235). The quadrant and the step's place in its
    # block fix the label, so the Bayes risk is 0.
    "hierarchical-markov": {
        "generator": make_hierarchical_markov,
        "params": {"period": 20},
        "n_steps": 500,
        "samples_per_step": 1,
        "horizon": 200,
        "arms": SETTING_ARMS["hierarchical-markov"],
    },
    # Block parity: one block of each size from 2 to 9, then 7 noise
    # coordinates, at signal 2. It is the tuning setting, and no experiment
    # runs it (#318). The Bayes risk is block_parity_bayes_risk's.
    "block-parity": {
        "generator": make_block_parity,
        "params": {},
        "n_steps": 500,
        "samples_per_step": 1,
        "horizon": 200,
        "bayes": 0.000137,
        "patience": 30,
        "arms": SETTING_ARMS["block-parity"],
    },
}
# The small Transformer arms' sizes, in place of the defaults (#180). With 16
# dimensions, one block and a feedforward of 32, the network has 2,946 weights
# with harmonic features, about as many as Pro-MLP's 2,786. A context of 8
# samples matches the online MLP's buffer of 8 steps at one sample per step.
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
# Each small Transformer arm's settings, in place of the defaults. RoPE-Transformer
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


def fixed_epochs(n: int) -> dict[str, int]:
    """Train ``n`` epochs: a patience as long keeps the training loss from
    stopping training sooner."""
    return {"max_iter": n, "n_iter_no_change": n}


# The periodic-drift recipe, one for every time encoding (#235): AdaGrad at
# rate 3 and weight decay 1e-4, for 500 epochs with no early stopping.
LONG_MLP: dict[str, Any] = {
    "solver": "adagrad",
    "learning_rate_init": 3.0,
    "weight_decay": 1e-4,
    **fixed_epochs(500),
    "early_stopping": False,
}
# Each tuned arm's optimizer and rate, in place of the defaults.
ARM_OPTIONS: dict[str, dict[str, Any]] = {
    # One hidden layer, as wide as gives each arm about 2,786 weights, the
    # tuned Pro-MLP's count: 51 inputs with Fourier features, 5 with
    # monomials and 55 with both.
    "batch-mlp-long-harmonic": {**LONG_MLP, "hidden_layer_sizes": (52,)},
    "batch-mlp-long-monomial-ahead": {**LONG_MLP, "hidden_layer_sizes": (348,)},
    "batch-mlp-long-fourier-monomial-ahead": {**LONG_MLP, "hidden_layer_sizes": (48,)},
    "batch-mlp-adagrad-0.03": {"solver": "adagrad", "learning_rate_init": 0.03},
    # The block parity recipe (#281 Q49), stopped as the tuning stopped it.
    "batch-mlp-tuned-harmonic": {
        "solver": "adagrad",
        "learning_rate_init": 0.3,
        "weight_decay": 0.03,
        "hidden_layer_sizes": (52,),
        "n_iter_no_change": 10,
        "min_iter": 5,
    },
    "batch-transformer-tuned-harmonic": {
        "d_model": 20,
        "nhead": 2,
        "num_layers": 1,
        "dim_feedforward": 4,
        "context_length": 8,
        "learning_rate_scale": 16.0,
        "weight_decay": 0.1,
        "n_iter_no_change": 10,
        "min_iter": 5,
    },
    # Round 1's best cell with a rate below 1 (#281 Q49): rate 1 left the
    # tree count, chosen on the latest steps, unstable on periodic-poisson.
    "batch-gbt-tuned-harmonic": {
        "learning_rate": 0.3,
        "max_leaf_nodes": 31,
        "max_iter": 45,
        "min_samples_leaf": 10,
    },
    "batch-gru-tuned": {
        **SMALL_GRU,
        "solver": "adagrad",
        "learning_rate": 0.3,
        "weight_decay": 0.03,
        "n_iter_no_change": 10,
        "min_iter": 5,
    },
    "batch-ydf-tuned-harmonic": {
        "learning_rate": 0.05,
        "max_leaf_nodes": 31,
        "max_iter": 45,
        "min_samples_leaf": 5,
        "projection_density": 2.0,
        "n_directions": 1000,
    },
    "batch-transformer-small-muon-1": {"learning_rate_scale": 1.0},
    # The trees' grid on XOR Trunk (#281 Q20): five rates by three leaf counts.
    **{
        f"batch-gbt-{rate}-{leaves}leaves": {
            "learning_rate": rate,
            "max_leaf_nodes": leaves,
            "max_iter": 1000,
        }
        for rate in (0.01, 0.03, 0.1, 0.3, 1)
        for leaves in (7, 31, 127)
    },
    # The small GRU's grid on XOR Trunk (#281 Q21): five rates per solver.
    **{
        f"batch-gru-small-{solver}-{rate}": {
            **SMALL_GRU,
            "solver": solver,
            "learning_rate": rate,
            "weight_decay": 1e-5,
        }
        for solver, rates in (
            ("sgd", (0.01, 0.03, 0.1, 0.3, 1)),
            ("adagrad", (0.003, 0.01, 0.03, 0.1, 0.3)),
            ("adamw", (0.0001, 0.0003, 0.001, 0.003, 0.01)),
        )
        for rate in rates
    },
}
# Without time features, each tuned arm keeps its Fourier arm's recipe (#281 Q60).
for _slug in (
    "batch-mlp-tuned",
    "batch-transformer-tuned",
    "batch-gbt-tuned",
    "batch-ydf-tuned",
):
    ARM_OPTIONS[_slug] = ARM_OPTIONS[_slug + "-harmonic"]
# Pro-GRU takes the tuned GRU's recipe (#274, #281 Q57).
ARM_OPTIONS["batch-gru-tuned-harmonic"] = ARM_OPTIONS["batch-gru-tuned"]
# The typical GRU and Transformer, each within 5% of Pro-MLP's 2,786
# parameters: AdamW at 3e-3.
TYPICAL: dict[str, Any] = {
    "context_length": 64,
    "weight_decay": 0.0,
}
# Two GRU layers of 16 and a head of 8, 2,802 parameters, for 100 epochs with no
# early stopping.
ARM_OPTIONS["batch-gru-step"] = {
    **TYPICAL,
    **fixed_epochs(100),
    "early_stopping": False,
    "rollout": True,
    "hidden_size": 16,
    "num_layers": 2,
    "head_width": 8,
    "solver": "adamw",
    "learning_rate": 0.003,
}
# One block of width 16 with one head and a feedforward of 48, 2,658
# parameters, with the harmonic rotary ladder of its pseudocode. It stops as the
# tuned Pro-MLP does, by the error on the latest 20% of steps.
ARM_OPTIONS["batch-transformer-rope"] = {
    **TYPICAL,
    "max_iter": 100,
    "n_iter_no_change": 10,
    "min_iter": 5,
    "d_model": 16,
    "nhead": 1,
    "num_layers": 1,
    "dim_feedforward": 48,
    "rope_base": "harmonic",
    "rope_stride": 3,
    "solver": "adamw",
    "learning_rate_init": 0.003,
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
    "batch-mlp-long-monomial-ahead": "monomial",
    "batch-mlp-long-fourier-monomial-ahead": "monomial",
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
# seeded by the run's seed. They read one sample per step, so they run only
# on the settings with one sample per step.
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
# The license of each pretrained model's weights, by its name, as its run
# records it: the forecasters and the open-weight language models.
WEIGHTS_LICENSES = {
    "Chronos-2": "Apache-2.0",
    "Qwen": "Apache-2.0",
    "Gemma": "Apache-2.0",
}
# The language models: each reads the history as text at each checkpoint, and
# labels each future in context. Astra calls OpenAI's Responses API and bills
# by the token. Qwen serves Qwen3.5-0.8B with vLLM, which needs a Linux GPU,
# and takes the run's seed. Each runs only when --arms names it.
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
# Dollars per million tokens of gpt-6.2-astra, OpenAI's standard prices for
# requests under 272K input tokens, read from its model page on 2026-12-02.
ASTRA_PRICES = {"input": 8.0, "cached_input": 0.4, "cache_write": 10.0, "output": 40.0}
# Calls at once. A call that hits the API's rate limit waits and tries again.
ASTRA_CONCURRENCY = 4


def early_stopping(slug: str) -> str:
    """How an MLP or tree arm stops early, unless its recipe says otherwise.

    An arm with time features stops on the latest data. So does every arm on
    XOR Trunk, as its tuning did (#281). Any other arm stops on data drawn at
    random.
    """
    if ARMS[slug][3] is not None or slug in SETTING_ARMS["xor-trunk"]:
        return "prospective"
    return "classical"


# Each setting is scored at this many even intervals of its T steps.
N_INTERVALS = 10


def checkpoints(setting: dict[str, Any]) -> list[int]:
    """The setting's own, or every T/10 steps from 0 to T, 11 checkpoints."""
    if "checkpoints" in setting:
        return setting["checkpoints"]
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
    unless this does. A network of a kind in ``GPU_KINDS`` trains on the
    device `network_device` picks from ``device``. A Qwen or Gemma arm's vLLM
    server, not this process, runs on the GPU, so the driver names it. A job
    of several arms records one GPU, as it records one machine.
    """
    if any(ARMS[slug][0] in GPU_LANGUAGE_MODELS for slug in slugs):
        return nvidia_gpu()
    if any(ARMS[slug][1] in GPU_KINDS for slug in slugs):
        chosen = network_device(device)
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
    from step c on, each from the stream's state at c. A step may hold several
    samples, or none.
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


def validation_loss(model: Any) -> str:
    """The loss that early stopping scores held-out steps by. A regressor has
    no parameter for it, since it always takes the squared error."""
    return getattr(model, "validation_loss", "squared_error")


def stopping_params(model: Any, early_stopping: str | bool) -> dict[str, Any]:
    """How a batch network trains and stops, as its run records it."""
    return {
        "max_iter": model.max_iter,
        "tol": model.tol,
        "n_iter_no_change": model.n_iter_no_change,
        "min_iter": model.min_iter,
        "early_stopping": early_stopping,
        "validation_fraction": model.validation_fraction,
        "validation_loss": validation_loss(model),
    }


def mlp_params(model: Any, mode: str) -> dict[str, Any]:
    """The MLP's settings, as its run records them."""
    recipe = {
        "solver": model.solver,
        "learning_rate": "constant",
        "learning_rate_init": model.learning_rate_init,
        "weight_decay": model.weight_decay,
        "hidden_layer_sizes": list(model.hidden_layer_sizes),
    }
    if mode == "online":
        return {
            "buffer_size": BUFFER_SIZE,
            "buffer_unit": "steps",
            "early_stopping": model.early_stopping,
            "validation_fraction": model.validation_fraction,
            "validation_loss": model.validation_loss,
            "max_partial_fit_steps": model.max_partial_fit_steps,
            **recipe,
        }
    return {**stopping_params(model, model.early_stopping), **recipe}


def context_params(
    model: TorchTransformerClassifier | TorchGRUClassifier,
    mode: str,
    horizon: int,
) -> dict[str, Any]:
    """What the Transformer and the GRU both record: online, the samples
    each update holds, and in batch, how each fit trains and stops."""
    if mode == "online":
        assert model.n_queries is not None
        return {
            "buffer_size": model.context_length + horizon + model.n_queries,
            "buffer_unit": "samples",
        }
    return {
        "batch_size": model.batch_size,
        **stopping_params(model, "prospective" if model.early_stopping else False),
    }


def network_device(choice: str = "auto") -> Literal["cpu", "cuda", "mps"]:
    """The device a network of a kind in ``GPU_KINDS`` runs on here, by the
    networks' own rule. The script picks it itself, so the meter and the run
    record the same one."""
    if choice == "cpu":
        return "cpu"
    chosen = resolve_device(importlib.import_module("torch"), choice)
    return cast(Literal["cpu", "cuda", "mps"], chosen)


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
        "rope_stride": model.rope_stride,
    }
    # The Muon recipe records what its runs always have. A single solver
    # records its own name and rate in place of the recipe's (#281).
    if model.solver == "muon":
        params["learning_rate_scale"] = model.learning_rate_scale
        params["optimizer"] = "Muon and AdamW, at nanochat's rates"
    else:
        params["solver"] = model.solver
        params["learning_rate_init"] = model.learning_rate_init
        params["optimizer"] = f"{model.solver}, weight decay 1e-5"
    if mode == "batch":
        params["weight_decay"] = model.weight_decay
    return {**params, **context_params(model, mode, horizon)}


def gru_params(model: TorchGRUClassifier, mode: str, horizon: int) -> dict[str, Any]:
    """The GRU's settings, as its run records them."""
    params: dict[str, Any] = {
        "hidden_size": model.hidden_size,
        "num_layers": model.num_layers,
        "context_length": model.context_length,
        "n_queries": model.n_queries,
        "offset_width": model.offset_width,
        "head_width": model.head_width,
        "rollout": model.rollout,
        "device": model.device,
        "solver": model.solver,
        "learning_rate": model.learning_rate,
        "weight_decay": model.weight_decay,
    }
    return {**params, **context_params(model, mode, horizon)}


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


def ydf_params(model: YDFObliqueClassifier) -> dict[str, Any]:
    """The oblique trees' settings, as their run records them."""
    return {
        "learner": "YDF GradientBoostedTreesLearner, sparse oblique splits",
        "max_iter": model.max_iter,
        "early_stopping": "prospective",
        "validation_fraction": model.validation_fraction,
        "validation_loss": "zero_one_loss",
        "learning_rate": model.learning_rate,
        "max_leaf_nodes": model.max_leaf_nodes,
        "min_samples_leaf": model.min_samples_leaf,
        "projection_density": model.projection_density,
        "n_directions": model.n_directions,
    }


def arf_params(model: ARFClassifier) -> dict[str, Any]:
    """The forest's settings, as its run records them. Its buffer holds one
    sample: it learns each new sample once, as it arrives."""
    return {
        "buffer_size": 1,
        "buffer_unit": "samples",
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


def arm_fields(slug: str) -> dict[str, Any]:
    """The arm's algorithm, family, mode and time features, as its runs hold them."""
    algorithm, kind, mode, feature_kind = ARMS[slug]
    return {
        "algorithm": algorithm,
        "family": f"{mode} {kind}",
        "mode": mode,
        "time_features": feature_kind,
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
    last_only: bool = False,
    output: RunOutput | None = None,
) -> dict[str, Any]:
    """Run one arm on one seed, and return its run for the setting's file.

    ``callback``, if given, gets one dict per step from `evaluate_over_time`.
    ``on_checkpoint``, if given, gets the run as its file entry would hold it
    after each checkpoint, with the checkpoints and series so far.
    ``device`` is ``"auto"`` or ``"cpu"``, as `network_device` takes it.

    ``folder``, if given, is the run's `RunFolder`, which saves each
    checkpoint. A run picks up after the last checkpoint saved there, unless
    ``fresh``. A batch learner is refit to that checkpoint. An online learner
    saves its state in each checkpoint's ``learner/`` folder, and loads it
    from the last. The run keeps the git state of its first attempt. When
    a later attempt ran other code, the run lists that code's git states as
    ``resumed_git``.

    ``output``, if given, writes the run as one folder: its config when it
    starts and ends, each checkpoint's record and predicted labels, and
    ``failed.json`` if it raises an `Exception`.

    ``last_only`` scores the arm at the last checkpoint, t = T, alone, as a
    pilot does. Its risks there pair by seed with the full runs'.
    """
    algorithm, kind, mode, feature_kind = ARMS[slug]
    loss = setting.get("loss", "zero_one_loss")
    regression = loss == "squared_error"
    if regression and (kind, mode) != ("MLP", "batch"):
        raise ValueError(f"{slug} has no regressor: only the batch MLP has one")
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
    torch_device = network_device(device) if kind in GPU_KINDS else "cpu"
    # What the Transformer and GRU, the context learners, are built with.
    context_arguments: dict[str, Any] = {
        "weights": UniformWeights(horizon),
        "n_queries": ONLINE_QUERIES if mode == "online" else 8,
        "early_stopping": mode == "batch",
        "time_features": time_features(slug, setting),
        "random_state": seed,
        "device": torch_device,
    }
    if kind == "YDF":
        model = YDFObliqueClassifier(random_state=seed, **options)
        params = ydf_params(model)
    elif kind == "GBT":
        tree_arguments: dict[str, Any] = {
            "early_stopping": early_stopping(slug),
            **patience,
            **options,
        }
        model = HistGradientBoostingClassifier(**tree_arguments, random_state=seed)
        params = gbt_params(model)
    elif kind == "Transformer":
        arguments: dict[str, Any] = {
            **context_arguments,
            "positions": "step" if feature_kind == "rotary" else "index",
            "solver": "muon",
            "learning_rate_scale": TRANSFORMER_RATE_SCALE,
            **SMALL_TRANSFORMER_SETTINGS.get(slug, {}),
            **patience,
            **options,
        }
        model = TorchTransformerClassifier(**arguments)
        params = transformer_params(model, mode, horizon)
    elif kind == "GRU":
        gru_arguments: dict[str, Any] = {
            **context_arguments,
            **patience,
            **options,
        }
        model = TorchGRUClassifier(**gru_arguments)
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
        if algorithm in WEIGHTS_LICENSES:
            params["weights_license"] = WEIGHTS_LICENSES[algorithm]
    elif kind == "ARF":
        # Import River before the meter starts, so that no run's training
        # time includes the import.
        importlib.import_module("river.forest")
        model = ARFClassifier(random_state=seed)
        params = arf_params(model)
    else:
        recipe: dict[str, Any] = {
            "solver": "sgd" if mode == "batch" else ONLINE_SOLVER,
            "learning_rate_init": setting.get("learning_rate_init", LEARNING_RATE)
            if mode == "batch"
            else ONLINE_RATE,
            "early_stopping": early_stopping(slug),
            **({} if mode == "batch" else {"validation_loss": ONLINE_VALIDATION_LOSS}),
            **patience,
            **options,
        }
        network = TorchMLPRegressor if regression else TorchMLPClassifier
        model = network(**recipe, random_state=seed)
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
    wrapper = ProspectiveRegressor if regression else ProspectiveClassifier
    learner: Any = model if reads_steps else wrapper(model, features)
    # A forecaster's worker closes when its run ends, even on an error.
    closing: contextlib.AbstractContextManager[object] = (
        contextlib.closing(model)
        if isinstance(model, WorkerClassifier)
        else contextlib.nullcontext()
    )
    torch_flops = kind in ("MLP", "Transformer", "GRU")
    run_ = {
        **arm_fields(slug),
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
        if output is not None:
            output.start(run_, series_so_far)

        def checkpoint(record: dict[str, Any]) -> None:
            if saved is not None:
                entry = {"record": record, "meter": meter.state_dict(), "git": git}
                learner_files = None
                if mode == "online":

                    def learner_files(folder: Path) -> None:
                        learner.save(folder / "learner")

                saved.save(record["t"], entry, learner_files)
            if output is not None:
                output.checkpoint(record)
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
                buffer_unit=params.get("buffer_unit", "steps"),
                loss=loss,
                meter=meter,
                callback=callback,
                on_checkpoint=checkpoint,
                on_predictions=None if output is None else output.predictions,
                resume=series_so_far[:],
            )
        except Exception as error:
            if output is not None:
                output.fail(error)
            raise
        if saved is not None:
            others: list[dict[str, Any]] = []
            for entry in saved.finished():
                if entry["git"] != run_["git"] and entry["git"] not in others:
                    others.append(entry["git"])
            if others:
                run_ = {**run_, "resumed_git": others}
    if output is not None:
        output.finish(run_)
    return {**run_, "series": series}


# PLuC's MLP trains for a fixed number of epochs (#392 Q16).
PLUC_EPOCHS = 750
PLUC_MLP: dict[str, Any] = {
    "solver": "adamw",
    "learning_rate_init": 3e-3,
    "hidden_layer_sizes": (64, 64),
    "batch_size": 64,
    "max_iter": PLUC_EPOCHS,
    "n_iter_no_change": PLUC_EPOCHS,
}


class CountedController(ProspectiveController):
    """PLuC with an MLP, which works out the FLOPs of each fit.

    Counting every operation makes a fit about six times slower, and a run has
    800 fits. An epoch's FLOPs are proportional to its samples, so this counts
    one epoch on one sample and multiplies.
    """

    flops_status_ = "measured"

    def fit(self, positions: Any, actions: Any, costs: Any) -> CountedController:
        """Train, and set ``flops_`` to the fit's FLOPs."""
        super().fit(positions, actions, costs)
        if not hasattr(self, "epoch_flops_"):
            network = copy.deepcopy(self.estimator)
            network.set_params(max_iter=1, n_iter_no_change=1)
            phi = None if self.time_features is None else self.time_features.fit([1])
            with ResourceMeter(torch_flops=True) as meter:
                with meter.measure("learn"):
                    network.fit(
                        np.zeros((1, self.n_positions)),
                        np.zeros(1),
                        phi=None if phi is None else phi.transform([1]),
                    )
                self.epoch_flops_ = meter.totals()["train_flops"]["value"]
        # The step costs have t samples and the costs-to-go t - 1.
        samples = 2 * len(positions) - 1
        self.flops_ = self.epoch_flops_ * self.estimator.max_iter * samples
        return self


def run_planner(
    setting: dict[str, Any],
    slug: str,
    seed: int,
    git: dict[str, Any],
    output: RunOutput,
    *,
    fresh: bool = False,
    last_only: bool = False,
) -> None:
    """Run PLuC on one seed, and write its run folder.

    Each checkpoint saves the actions so far, so a stopped run resumes after
    its last one. A run that fails leaves ``failed.json``.
    """
    agent = CountedController(
        TorchMLPRegressor(**PLUC_MLP, random_state=seed), time_features(slug, setting)
    )
    grid = checkpoints(setting)[-1:] if last_only else checkpoints(setting)
    run_ = {
        **arm_fields(slug),
        "seed": seed,
        "checkpoints": grid,
        "horizon": setting["horizon"],
        "n_warm_up": setting["n_warm_up"],
        "gamma": agent.discount,
        "planning_horizon": agent.planning_horizon,
        "batch_size": agent.estimator.batch_size,
        **mlp_params(agent.estimator, "batch"),
        "git": git,
    }
    with RunFolder(output.checkpoints, {"run": run_}, fresh=fresh) as saved:
        run_ = {**run_, "git": saved.config["run"]["git"]}
        restored = saved.finished()
        records = [entry["record"] for entry in restored]

        def checkpoint(record: dict[str, Any], actions: list[int]) -> None:
            entry = {"record": record, "meter": meter.state_dict(), "git": git}
            saved.save(record["t"], {**entry, "actions": actions})
            output.checkpoint(record)

        with ResourceMeter() as meter:
            if restored:
                meter.load_state_dict(restored[-1]["meter"])
            output.start(run_, records)
            try:
                result = control_over_time(
                    agent,
                    setting["environment"](**setting["params"]),
                    n_steps=setting["n_steps"],
                    n_warm_up=setting["n_warm_up"],
                    checkpoints=grid,
                    horizon=setting["horizon"],
                    random_state=seed,
                    meter=meter,
                    on_checkpoint=checkpoint,
                    resume=(records, restored[-1]["actions"]) if restored else None,
                )
            except Exception as error:
                output.fail(error)
                raise
        run_["positions"] = result["positions"].tolist()
        others = [e["git"] for e in saved.finished() if e["git"] != run_["git"]]
        if others:
            run_["resumed_git"] = [
                g for k, g in enumerate(others) if g not in others[:k]
            ]
    output.finish(run_)


def run_control(
    setting: dict[str, Any],
    slug: str,
    seed: int,
    git: dict[str, Any],
    output: RunOutput,
    *,
    last_only: bool = False,
) -> None:
    """Run one control arm on one seed, and write its run folder.

    The arm's ``train.py`` runs in its own environment, and its resources and
    its lock file are the run's. A run takes seconds, so it saves no state and
    always starts over. One that fails, or whose output is not
    a valid result with one record per checkpoint, leaves ``failed.json``.
    """
    grid = checkpoints(setting)[-1:] if last_only else checkpoints(setting)
    plan = {
        **arm_fields(slug),
        "seed": seed,
        "checkpoints": grid,
        "horizon": setting["horizon"],
        "n_warm_up": setting["n_warm_up"],
        "git": git,
    }
    output.start(plan, [])
    folder = BASELINES / CONTROL_ARMS[slug]
    # Variables that would point uv or Python at this process's environment.
    env = {k: v for k, v in os.environ.items() if k not in _CALLER_VARIABLES}
    try:
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch) / "run.json"
            subprocess.run(
                [
                    *("uv", "run", "-q", "--project", str(folder), "--locked"),
                    *("python", str(folder / "train.py")),
                    *("--seed", str(seed)),
                    *("--n-steps", str(setting["n_steps"])),
                    *("--n-warm-up", str(setting["n_warm_up"])),
                    *("--horizon", str(setting["horizon"])),
                    *("--checkpoints", ",".join(map(str, grid))),
                    *("--out", str(out)),
                ],
                env=env,
                check=True,
            )
            done = json.loads(out.read_text())
        resources = done["resources"]
        environment = {
            **resources.pop("environment"),
            "uv_lock_sha256": sha256((folder / "uv.lock").read_bytes()).hexdigest(),
        }
        output.extra = {**output.extra, "environment": environment}
        output.header = {**output.header, "resources": {**resources, "git": git}}
        # The plan wins, so the output cannot drop a checkpoint from it.
        run_ = {**done["run"], **plan}
        schema = cast("dict[str, Any]", _validator().schema)
        _validate(
            {
                "schema_version": schema["properties"]["schema_version"]["const"],
                **output.header,
                "runs": [{**run_, "series": done["series"]}],
            }
        )
        output.start(run_, [])
        for record in done["series"]:
            output.checkpoint(record)
    except Exception as error:
        output.fail(error)
        raise


def describe(samples_per_step: Any) -> int | str:
    """A count as it is, or a distribution by name and parameters."""
    if isinstance(samples_per_step, int):
        return samples_per_step
    name = samples_per_step.dist.name
    args = ", ".join(str(a) for a in samples_per_step.args)
    return f"{name}({args})"


def main() -> None:
    """Run the named setting's arms and seeds, each in its own run folder.

    The git state is read once, before the first run starts, and every run
    records it. ``--arms`` and ``--seeds`` select the runs. Each run writes
    only its own folder, so jobs that run at once on one setting each keep
    their runs.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "setting", nargs="?", default="periodic-poisson", choices=SETTINGS
    )
    parser.add_argument("--arms", help="comma-separated arms to run")
    parser.add_argument(
        "--seeds",
        help=f"comma-separated seeds to run, from {SEEDS.start} to {SEEDS.stop - 1}",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu"),
        default="auto",
        help="where the Transformers and GRUs run: CUDA, then MPS, then the CPU, "
        "or the CPU",
    )
    parser.add_argument(
        "--folders",
        type=Path,
        default=Path(os.environ.get(FOLDERS_ENV) or FOLDERS),
        help="a folder to write each run in as one folder, "
        "<setting>/<arm>/seed<N>/, with config.json, metrics.jsonl, "
        "predictions.jsonl and checkpoints/, which save each checkpoint so a "
        f"stopped run can resume. By default ${FOLDERS_ENV}, or "
        "checkpoints/folders/ in the repo",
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
    args = parser.parse_args()
    name, setting = args.setting, SETTINGS[args.setting]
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
    plan = [(slug, seed) for slug in slugs for seed in seeds]
    with ResourceMeter() as meter:
        resources = meter.resources()
    gpu = job_gpu(slugs, args.device)
    if gpu is not None:
        resources["hardware"]["gpu"] = gpu
    git, environment = resources["git"], resources["environment"]
    header = {
        "setting": {
            "name": name,
            "params": {
                "n_steps": setting["n_steps"],
                **setting["params"],
                **(
                    {"samples_per_step": describe(setting["samples_per_step"])}
                    if "samples_per_step" in setting
                    else {}
                ),
            },
            # Absent, it is the 0-1 loss.
            **({"loss": setting["loss"]} if "loss" in setting else {}),
        },
        "reference": {
            "bayes": {"value": setting.get("bayes", 0.0)},
            "chance": {"value": setting.get("chance", 0.5)},
        },
        "resources": {k: v for k, v in resources.items() if k != "environment"},
    }
    outputs = {
        (slug, seed): RunOutput(
            args.folders, header, slug, seed, extra={"environment": environment}
        )
        for slug, seed in plan
    }
    for slug, seed in plan:
        if slug in CONTROL_ARMS:
            run_control(
                setting,
                slug,
                seed,
                git,
                outputs[slug, seed],
                last_only=args.last_only,
            )
            continue
        if "environment" in setting:
            run_planner(
                setting,
                slug,
                seed,
                git,
                outputs[slug, seed],
                fresh=args.fresh,
                last_only=args.last_only,
            )
            continue
        run(
            setting,
            slug,
            seed,
            git,
            device=args.device,
            folder=outputs[slug, seed].checkpoints,
            fresh=args.fresh,
            last_only=args.last_only,
            output=outputs[slug, seed],
        )


if __name__ == "__main__":
    main()

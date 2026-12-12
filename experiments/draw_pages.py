"""Draw the figures, the table and the reproduce commands of the result pages.

Each result page under ``docs/experiments/`` makes one claim. :data:`PAGES`
maps each page to its figures, and each figure to its panels, one setting
and the arms it draws. Everything a page shows comes from that map: its
figures, their captions, and the ``experiments/run_settings.py`` commands that rerun
its arms. A panel draws only the arms of the map that
``results/<setting>/`` publishes and that have a finished seed, and
the commands list only those, so a page never lists an arm it does not draw.

The script writes, into ``docs/experiments/figures/``:

- ``<stem>.svg`` for each figure, and ``<stem>.inc``, the figure and its
  caption as Markdown, which the page includes. The caption ends with how
  many seeds the figure draws, so it stays true as seeds land.
- ``<page>-reproduce.inc``, the page's ``run_settings.py`` commands.
- ``generality.inc``, the table of where each learner works.

A figure with nothing to draw writes an ``.inc`` that says so, so a page
builds before its runs land. ``pages.json`` lists each page's figures, in
page order: each figure's file, caption, and the arms and seeds each panel
draws. The docs site serves it beside the pages.
Run from the repo root, as the docs build does:

    uv run python experiments/draw_pages.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from result_folders import finished, read_runs, shown
from run_settings import ARMS
from scipy import stats

from prolearn import _draw
from prolearn.datasets import make_periodic
from prolearn.plotting import MARKERS, save_svg
from prolearn.preprocessing import PolynomialTimeFeatures, SinusoidalTimeFeatures

# Risk above chance, 0.5, is worse than a coin, so the risk axes stop a little
# above it. Single seeds above this are cut off at the top.
RISK_TOP = 0.6

# An arm beats chance when its prospective risk over the last quarter of its
# run is below chance by a one-sided t-test over seeds at this level, and its
# mean there is at least this margin below chance. Each seed gives its mean
# over the checkpoints in that quarter, so one noisy checkpoint does not
# decide. The margin keeps out arms at chance whose seeds happen to agree
# closely, such as 0.497 to 0.498.
ALPHA = 0.05
MARGIN = 0.05
LAST_SHARE = 0.25


def late_risk(run: dict[str, Any]) -> float | None:
    """A run's mean prospective risk over the last quarter of its checkpoints.

    The quarter runs from three quarters of the run's last checkpoint step
    on. Checkpoints with no reading are skipped. A run with no reading there
    has none.
    """
    last = run["series"][-1]["t"]
    values = [
        r["prospective_risk"]
        for r in run["series"]
        if r["t"] >= (1 - LAST_SHARE) * last and r["prospective_risk"] is not None
    ]
    return float(np.mean(values)) if values else None


def beats_chance(runs: list[dict[str, Any]], chance: float) -> bool:
    """Whether one arm's seeds end significantly below chance.

    Each run gives one reading, its :func:`late_risk`. An arm with fewer than
    two seeds, or with a run that has no reading, does not beat chance.
    """
    readings = [late_risk(run) for run in runs]
    late = [value for value in readings if value is not None]
    if len(late) < 2 or len(late) < len(readings):
        return False
    if np.mean(late) > chance - MARGIN:
        return False
    if np.ptp(late) == 0:
        return True
    return bool(stats.ttest_1samp(late, chance, alternative="less").pvalue < ALPHA)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "experiments" / "figures"

# Each setting's name in panel titles and tables.
SETTING_TITLES = {
    "periodic-single": "Switching, one sample per step",
    "periodic-poisson": "Switching, Poisson samples",
    "linear-drift-steep": "Steep drift",
    "linear-drift-steep-single": "Steep drift, one sample per step",
}
# Whether each setting has one sample per step. The forecasters read one
# value per step, so they cannot run on the others. linear-drift-steep-single
# is not in run_settings.SETTINGS until #233 merges, so this is stated here,
# and a test checks it against SETTINGS where both have the setting.
ONE_SAMPLE = {
    "periodic-single": True,
    "periodic-poisson": False,
    "linear-drift-steep": False,
    "linear-drift-steep-single": True,
}
DRIFT = ("linear-drift-steep", "linear-drift-steep-single")
# The harmonic arms are named for their basis on a figure that also holds
# polynomial arms, so "Pro-MLP" never stands beside "Pro-MLP (monomial)".
FOURIER = {
    "Pro-MLP": "Pro-MLP (Fourier)",
    "Pro-OMLP": "Pro-OMLP (Fourier)",
    "Pro-TF": "Pro-TF (Fourier)",
    "Pro-OTF": "Pro-OTF (Fourier)",
    "Pro-TF (small)": "Pro-TF (Fourier, small)",
    "Pro-Forest": "Pro-Forest (Fourier)",
    "Pro-OForest": "Pro-OForest (Fourier)",
}
MIDWAY_LABEL = "Boundary fitted midway"


@dataclass(frozen=True)
class Panel:
    """One panel: a setting and the arms it draws, by run_settings.py's arm names."""

    setting: str
    arms: tuple[str, ...]
    title: str = ""


@dataclass(frozen=True)
class RiskFigure:
    """Prospective risk of each panel's arms, against the step or FLOPs.

    ``caption`` opens with the take-home message. ``tasks`` draws one
    switching panel with a stream's samples above the risk, and task B's
    steps shaded in both. ``renames``
    relabels algorithms in the legend.
    ``midway`` draws the risk of a boundary fitted midway on each drift
    panel. ``row_legends`` puts a legend under each row of panels, of that
    row's arms, for rows that draw different models.

    Color marks the family. Line style marks the figure's one contrast: the
    arms in ``dashed`` are dashed, and the rest solid. Line width marks size:
    the arms in ``thin`` are thin, and when there are any, the rest thick.
    """

    stem: str
    panels: tuple[Panel, ...]
    caption: str
    alt: str
    against: str = "t"
    columns: int = 2
    midway: bool = False
    row_legends: bool = False
    tasks: bool = False
    renames: tuple[tuple[str, str], ...] = ()
    dashed: tuple[str, ...] = ()
    thin: tuple[str, ...] = ()


@dataclass(frozen=True)
class SizeFigure:
    """One dot per seed of each panel's arms: ``kind`` is ``"flops"`` (late
    risk against training FLOPs) or ``"weights"`` (late risk against
    parameter count)."""

    stem: str
    panels: tuple[Panel, ...]
    caption: str
    alt: str
    kind: str
    columns: int = 1


@dataclass(frozen=True)
class Page:
    """A result page and its figures, in page order."""

    slug: str
    figures: tuple[RiskFigure | SizeFigure, ...] = field(default_factory=tuple)


# The size figures' arms: each class at its working encoding, in batch, on
# switching with one sample per step, where every class runs.
SIZE_PANELS = (
    Panel(
        "periodic-single",
        (
            "batch-mlp-harmonic",
            "batch-gbt-harmonic",
            "batch-transformer-harmonic",
            "batch-transformer-small-harmonic",
            "batch-gru",
            "batch-deepar",
        ),
    ),
)


def online_row(
    family: str, switching: tuple[str, str], drift: tuple[str, str]
) -> tuple[Panel, Panel]:
    """One row of the online figure: a family's batch and online arms, with
    Fourier features on switching and monomials on drift."""
    return (
        Panel("periodic-poisson", switching, f"Switching, {family}"),
        Panel("linear-drift-steep", drift, f"Steep drift, {family}"),
    )


PAGES: tuple[Page, ...] = (
    Page(
        "prospective-learning",
        (
            RiskFigure(
                "r1-risk",
                (
                    Panel(
                        "periodic-poisson",
                        ("batch-mlp-tuned-harmonic", "batch-mlp-tuned"),
                    ),
                ),
                caption=(
                    "An MLP that reads time approaches the Bayes risk on the "
                    "switching task, and the same MLP without time stays at "
                    "chance. Top: one stream's samples, input against step, "
                    "filled for label 1 and hollow for label 0. The shaded "
                    "steps flip each input's label. Bottom: Pro-MLP starts at "
                    "chance, "
                    "falls steeply, and levels off near the Bayes risk. MLP "
                    "sees each input labeled both ways equally often, so it "
                    "stays on the chance line."
                ),
                alt=(
                    "One stream of the switching setting, and prospective "
                    "risk over time for the "
                    "MLP with and without time features"
                ),
                columns=1,
                tasks=True,
                renames=(("Pro-MLP (tuned)", "Pro-MLP"), ("MLP (tuned)", "MLP")),
                dashed=("batch-mlp-tuned",),
            ),
        ),
    ),
    Page(
        "infinitely-many-tasks",
        (
            RiskFigure(
                "r2-encoding",
                (
                    Panel(
                        "periodic-poisson",
                        ("batch-mlp-harmonic", "batch-mlp-monomial-ahead"),
                    ),
                    Panel(
                        "linear-drift-steep",
                        ("batch-mlp-harmonic", "batch-mlp-monomial-ahead"),
                    ),
                ),
                caption=(
                    "Each time encoding works on one task and fails on the "
                    "other. On the switching task (left), Fourier features "
                    "reach the Bayes risk and monomials stay at chance. On "
                    "steep drift (right), monomials let the MLP forecast the "
                    "drift, and Fourier features do not."
                ),
                alt=(
                    "Prospective risk over time on the switching task and on "
                    "steep drift, for the MLP with Fourier and with monomial "
                    "time features"
                ),
                dashed=("batch-mlp-monomial-ahead",),
                midway=True,
            ),
        ),
    ),
    Page(
        "trees",
        (
            RiskFigure(
                "r7-trees",
                (
                    Panel(
                        "periodic-poisson",
                        ("batch-gbt-harmonic", "batch-gbt-monomial-ahead"),
                    ),
                    Panel(
                        "linear-drift-steep",
                        ("batch-gbt-harmonic", "batch-gbt-monomial-ahead"),
                    ),
                ),
                caption=(
                    "With Fourier features the forest leaves chance on the "
                    "switching task (left), and with monomials it does not. On "
                    "steep drift (right), it stays at chance with either."
                ),
                alt=(
                    "Prospective risk over time on the switching task and on "
                    "steep drift, for the forest with Fourier and with "
                    "monomial time features"
                ),
                dashed=("batch-gbt-monomial-ahead",),
                midway=True,
            ),
        ),
    ),
    Page(
        "context-learning",
        (
            RiskFigure(
                "r3-switching",
                (
                    Panel(
                        "periodic-single",
                        (
                            "batch-transformer-harmonic",
                            "batch-transformer-rotary",
                            "batch-transformer",
                            "batch-gru",
                        ),
                    ),
                ),
                caption=(
                    "The Transformers that read time leave chance, with Fourier "
                    "features or rotary steps. TF and the GRU, without time, "
                    "stay at chance."
                ),
                alt=(
                    "Prospective risk over time on the switching task with one "
                    "sample per step, for three batch Transformers and the GRU"
                ),
                columns=1,
                dashed=("batch-transformer", "batch-gru"),
            ),
            RiskFigure(
                "r3-typical",
                (
                    Panel(
                        "periodic-single",
                        ("batch-gru-step", "batch-transformer-rope"),
                    ),
                ),
                caption=(
                    "A GRU and a Transformer of about Pro-MLP's size, without "
                    "time features, on the switching task."
                ),
                alt=(
                    "Prospective risk over time on the switching task with one "
                    "sample per step, for the GRU and TF at Pro-MLP's size"
                ),
                columns=1,
            ),
            RiskFigure(
                "r3-gru",
                (
                    Panel(
                        "periodic-poisson",
                        ("batch-gru-tuned-harmonic", "batch-gru-tuned"),
                    ),
                ),
                caption=(
                    "Pro-GRU leaves chance and ends near the Bayes risk. The "
                    "GRU, without time features, stays at chance."
                ),
                alt=(
                    "Prospective risk over time on the switching task with "
                    "Poisson samples per step, for the tuned GRU with and "
                    "without Fourier features"
                ),
                columns=1,
                dashed=("batch-gru-tuned",),
            ),
            RiskFigure(
                "r3-small",
                (
                    Panel(
                        "periodic-single",
                        (
                            "batch-transformer-harmonic",
                            "batch-transformer-small-harmonic",
                        ),
                        "Fourier features",
                    ),
                    Panel(
                        "periodic-single",
                        (
                            "batch-transformer-rotary",
                            "batch-transformer-small-rotary",
                        ),
                        "Rotary steps",
                    ),
                ),
                caption=(
                    "With Fourier features, a Transformer of about Pro-MLP's "
                    "size (thin) learns as the full-size one (thick) does. "
                    "With rotary steps, the small one stays at chance."
                ),
                alt=(
                    "Prospective risk over time on the switching task with one "
                    "sample per step, for full-size and small Transformers"
                ),
                thin=(
                    "batch-transformer-small-harmonic",
                    "batch-transformer-small-rotary",
                ),
            ),
            RiskFigure(
                "r3-drift",
                (
                    Panel(
                        "linear-drift-steep",
                        (
                            "batch-transformer-monomial-ahead",
                            "batch-transformer-rotary",
                            "batch-transformer",
                            "batch-gru",
                        ),
                    ),
                ),
                caption=(
                    "On drift, Pro-TF (monomial) and the GRU reach the Bayes "
                    "risk, and RoPE-TF swings between the Bayes risk and "
                    "chance. TF ends near a boundary fitted midway."
                ),
                alt=(
                    "Prospective risk over time on steep drift, for three batch "
                    "Transformers and the GRU"
                ),
                columns=1,
                midway=True,
                dashed=("batch-transformer", "batch-gru"),
            ),
        ),
    ),
    Page(
        "forecasters",
        (
            RiskFigure(
                "r4-risk",
                (
                    Panel(
                        "periodic-single",
                        (
                            "batch-mlp-harmonic",
                            "batch-deepar",
                            "batch-deepar-small",
                            "batch-chronos2",
                        ),
                    ),
                    Panel(
                        "linear-drift-steep-single",
                        (
                            "batch-mlp-monomial-ahead",
                            "batch-deepar",
                            "batch-deepar-small",
                            "batch-chronos2",
                        ),
                    ),
                ),
                caption=(
                    "On the switching task (left), DeepAR leaves chance late, "
                    "and DeepAR (small, thin) and Chronos-2 stay at chance. On "
                    "steep drift (right), Chronos-2 is near the Bayes risk from "
                    "its first checkpoint, and DeepAR gets there slowly."
                ),
                alt=(
                    "Prospective risk over time on the switching task and on "
                    "steep drift, both with one sample per step, for Pro-MLP, "
                    "DeepAR at two sizes and Chronos-2"
                ),
                midway=True,
                thin=("batch-deepar-small",),
            ),
        ),
    ),
    Page(
        "online-learning",
        (
            RiskFigure(
                "r5-online",
                (
                    *online_row(
                        "MLPs",
                        ("batch-mlp-harmonic", "online-mlp-harmonic"),
                        ("batch-mlp-monomial-ahead", "online-mlp-monomial-ahead"),
                    ),
                    *online_row(
                        "forests",
                        ("batch-gbt-harmonic", "online-arf-harmonic"),
                        ("batch-gbt-monomial-ahead", "online-arf-monomial-ahead"),
                    ),
                    *online_row(
                        "Transformers",
                        ("batch-transformer-harmonic", "online-transformer-harmonic"),
                        (
                            "batch-transformer-monomial-ahead",
                            "online-transformer-monomial-ahead",
                        ),
                    ),
                    Panel(
                        "periodic-poisson",
                        ("batch-gru", "online-gru"),
                        "Switching, GRUs",
                    ),
                    Panel(
                        "linear-drift-steep",
                        ("batch-gru", "online-gru"),
                        "Steep drift, GRUs",
                    ),
                ),
                caption=(
                    "Online, each family does what it does in batch, except "
                    "the GRU on drift. Batch is solid and online dashed. Rows: "
                    "the MLPs, the forests, the Transformers and the GRUs."
                ),
                alt=(
                    "Prospective risk over time, batch and online, of the MLPs, "
                    "forests, Transformers and GRUs on the switching task and "
                    "on steep drift"
                ),
                midway=True,
                row_legends=True,
                dashed=(
                    "online-mlp-harmonic",
                    "online-mlp-monomial-ahead",
                    "online-arf-harmonic",
                    "online-arf-monomial-ahead",
                    "online-transformer-harmonic",
                    "online-transformer-monomial-ahead",
                    "online-gru",
                ),
            ),
        ),
    ),
    Page(
        "size-and-cost",
        (
            SizeFigure(
                "r6-flops",
                SIZE_PANELS,
                caption=(
                    "Low risk comes at the cheap end of training FLOPs with the "
                    "MLP and the forest. The Transformers sit far to their "
                    "right, and DeepAR farthest."
                ),
                alt="Late prospective risk against total training FLOPs, per seed",
                kind="flops",
            ),
            SizeFigure(
                "r6-weights",
                SIZE_PANELS,
                caption=(
                    "Low risk comes at a few thousand parameters and at a "
                    "hundred thousand. For the forest these are the split "
                    "features, thresholds and leaf values that prediction reads."
                ),
                alt="Late prospective risk against parameter count, per seed",
                kind="weights",
            ),
        ),
    ),
)

# The generality table: each learner, by the arms that make it, one per time
# encoding, and the columns, one per setting.
# The generality table's columns, by title, and the setting each reads. The
# forecasters run only with one sample per step, so their cells read the
# same task with one sample per step instead.
GENERALITY_COLUMNS = {
    "Switching": "periodic-poisson",
    "Steep drift": "linear-drift-steep",
}
FORECASTER_SETTINGS = {
    "periodic-poisson": "periodic-single",
    "linear-drift-steep": "linear-drift-steep-single",
}
# The generality table: a section per family, a row per time encoding, and
# each row's batch arm and online arm, None where the family has none.
GENERALITY_SECTIONS: tuple[tuple[str, tuple[tuple[str, str, str | None], ...]], ...] = (
    (
        "MLPs",
        (
            ("Fourier", "batch-mlp-harmonic", "online-mlp-harmonic"),
            ("monomial", "batch-mlp-monomial-ahead", "online-mlp-monomial-ahead"),
        ),
    ),
    (
        "Forests",
        (
            ("Fourier", "batch-gbt-harmonic", "online-arf-harmonic"),
            ("monomial", "batch-gbt-monomial-ahead", "online-arf-monomial-ahead"),
        ),
    ),
    (
        "Transformers",
        (
            ("Fourier", "batch-transformer-harmonic", "online-transformer-harmonic"),
            (
                "monomial",
                "batch-transformer-monomial-ahead",
                "online-transformer-monomial-ahead",
            ),
            ("rotary", "batch-transformer-rotary", "online-transformer-rotary"),
        ),
    ),
    (
        "Transformers (small)",
        (
            ("Fourier", "batch-transformer-small-harmonic", None),
            ("monomial", "batch-transformer-small-monomial-ahead", None),
            ("rotary", "batch-transformer-small-rotary", None),
        ),
    ),
    ("GRUs", (("query offsets", "batch-gru", "online-gru"),)),
    (
        "Forecasters",
        (
            ("DeepAR", "batch-deepar", None),
            ("DeepAR (small)", "batch-deepar-small", None),
            ("Chronos-2", "batch-chronos2", None),
        ),
    ),
    (
        "Language models",
        (
            ("Qwen", "batch-qwen", None),
            ("Gemma", "batch-gemma", None),
            ("Astra", "batch-astra", None),
        ),
    ),
)
FORECASTERS = {"batch-deepar", "batch-deepar-small", "batch-chronos2"}
ENCODING = {"harmonic": "Fourier", "rotary": "rotary"}


# Reading the runs.


@cache
def arm_result(root: Path, setting: str, arm: str) -> dict[str, Any] | None:
    """The finished runs of one shown arm, as a result file holds them.

    ``None`` when the arm is not shown or has no finished run.
    """
    if arm not in shown(root, setting):
        return None
    result = read_runs(root, setting, arms={arm})
    return result if result["runs"] else None


def panel_result(
    root: Path,
    panel: Panel,
    names: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """The panel's runs as one result, and the arms they come from.

    ``names`` renames algorithms, such as Pro-MLP to Pro-MLP (Fourier).
    """
    runs: list[dict[str, Any]] = []
    drawn: list[str] = []
    base: dict[str, Any] | None = None
    for arm in panel.arms:
        result = arm_result(root, panel.setting, arm)
        if result is None:
            continue
        base = base or result
        drawn.append(arm)
        for run in result["runs"]:
            name = run["algorithm"]
            runs.append({**run, "algorithm": (names or {}).get(name, name)})
    if base is None:
        return None, []
    return {**base, "runs": runs}, drawn


def figure_names(figure: RiskFigure | SizeFigure) -> dict[str, str]:
    """The renames for a figure: Fourier labels when it holds polynomial
    arms, and a risk figure's own ``renames``."""
    polynomial = any(
        ARMS[arm][3] == "polynomial" for p in figure.panels for arm in p.arms
    )
    names = dict(FOURIER) if polynomial else {}
    if isinstance(figure, RiskFigure):
        names.update(figure.renames)
    return names


# Reference levels.


def midway_risk(slope: float, horizon: int) -> float:
    """The prospective risk of a boundary fitted midway between the classes.

    On :func:`prolearn.datasets.make_linear_drift`, the lower class is uniform
    on a unit interval 10 to 11 below the boundary. A boundary fixed at the
    checkpoint's misplaces the share ``clip(slope * d - 10, 0, 1)`` of that
    class ``d`` steps ahead, and the upper class never. Half the samples are
    in each class, and the risk weighs the horizon's steps uniformly.
    """
    offsets = np.arange(1, horizon + 1)
    return float(0.5 * np.mean(np.clip(slope * offsets - 10.0, 0.0, 1.0)))


# Weight counts, from each run's architecture. Every setting here has one
# input and two classes.
N_INPUTS = 1
N_CLASSES = 2


def time_width(run: Mapping[str, Any]) -> int:
    """How many time features the run's model reads beside its inputs."""
    kind = run["time_features"]
    if kind == "harmonic":
        return SinusoidalTimeFeatures().n_features
    params = run.get("time_feature_params", {})
    polynomial = PolynomialTimeFeatures(degree=params.get("degree", 4)).n_features
    if kind == "polynomial":
        return polynomial
    # Fourier and monomial features side by side.
    if kind == "harmonic-polynomial":
        return SinusoidalTimeFeatures().n_features + polynomial
    return 0


def weight_count(run: Mapping[str, Any]) -> int | None:
    """The trained parameters of the run's network, from its architecture.

    The MLP counts each layer's weights and biases. The Transformer counts
    its input and label embeddings, its blocks, its head and its two scales
    per block, as :mod:`prolearn.nn._transformer` builds them. The GRU counts
    its recurrent layers, its offset embedding of one row per step of the
    horizon, none with ``rollout``, and its head, at its recorded widths, as
    :mod:`prolearn.nn._gru` builds them. ``None`` for other learners.
    """
    kind = run["family"].split(maxsplit=1)[1]
    if kind == "MLP":
        sizes = [N_INPUTS + time_width(run), *run["hidden_layer_sizes"], N_CLASSES]
        return sum((a + 1) * b for a, b in itertools.pairwise(sizes))
    if kind == "Transformer":
        d, layers, ff = run["d_model"], run["num_layers"], run["dim_feedforward"]
        n_in = N_INPUTS + time_width(run)
        block = 4 * d * d + 2 * d * ff
        return (
            n_in * d + (N_CLASSES + 1) * d + layers * block + d * N_CLASSES + 2 * layers
        )
    if kind == "GRU":
        hidden, layers = run["hidden_size"], run["num_layers"]
        rollout = bool(run.get("rollout", False))
        query = N_INPUTS + time_width(run)
        n_in = query + N_CLASSES + rollout
        gru = sum(
            3 * (hidden * (n_in if i == 0 else hidden) + hidden * hidden + 2 * hidden)
            for i in range(layers)
        )
        offset = 0 if rollout else run.get("offset_width", 64)
        width = run.get("head_width", 64)
        head = (hidden + query + offset + 1) * width + (width + 1) * N_CLASSES
        return gru + run["horizon"] * offset + head
    return None


def size_of(run: Mapping[str, Any]) -> tuple[float | None, bool]:
    """The run's size, and whether it is a tree count.

    A network's size is its weight count, from :func:`weight_count`. A
    forest's is the count its runs record at their last checkpoint, which
    counts the trees' nodes and leaf values, not weights. A forecaster's is
    the weight count its worker records, when its runs record one.
    """
    count = weight_count(run)
    if count is not None:
        return float(count), False
    value = (run["series"][-1].get("parameters") or {}).get("value")
    if run["family"].split(maxsplit=1)[1] in ("GBT", "ARF"):
        return (float(value) if value else None), True
    # A forecaster's worker records the weights it predicts with.
    return (float(value) if value else None), False


def total_flops(run: Mapping[str, Any]) -> float | None:
    """The run's training FLOPs at its last checkpoint, if positive."""
    value = (run["series"][-1].get("train_flops") or {}).get("value")
    return float(value) if value else None


# Drawing.


def panel_grid(n: int, columns: int, height: float) -> tuple[Figure, list[Any]]:
    """A figure 7.2 inches wide with ``n`` panels in ``columns`` columns."""
    rows = math.ceil(n / columns)
    with _draw.style():
        figure, axes = plt.subplots(
            rows,
            columns,
            figsize=(_draw.MAX_WIDTH, height * rows + 0.9),
            layout="constrained",
            squeeze=False,
            sharey=True,
        )
    flat = list(axes.ravel())
    for extra in flat[n:]:
        figure.delaxes(extra)
    return figure, flat[:n]


def panel_rows(
    n: int, columns: int, height: float
) -> tuple[Figure, list[tuple[Any, list[Any]]]]:
    """A figure 7.2 inches wide with ``n`` panels in ``columns`` columns, each
    row a subfigure with room for a legend of its own below it. Returns the
    figure and each row's subfigure and axes."""
    n_rows = math.ceil(n / columns)
    with _draw.style():
        figure = plt.figure(
            figsize=(_draw.MAX_WIDTH, (height + 0.9) * n_rows), layout="constrained"
        )
        rows: list[tuple[Any, list[Any]]] = []
        subs = figure.subfigures(n_rows, 1, squeeze=False)
        for i, sub in enumerate(np.ravel(subs)):
            axes = list(np.ravel(sub.subplots(1, columns, sharey=True, squeeze=False)))
            count = min(columns, n - i * columns)
            for extra in axes[count:]:
                sub.delaxes(extra)
            rows.append((sub, axes[:count]))
    return figure, rows


# The classes as in the generator examples: circles of one size, y = 0 hollow
# in mid gray and y = 1 filled in the ink.
LABEL_STYLES = ((0, "#8a8f99", "none"), (1, _draw.INK, _draw.INK))


def task_grid() -> tuple[Figure, list[Any], list[Any]]:
    """A figure 7.2 inches wide: a stream's samples above the risk panel.
    Returns the figure, the risk axes, and the samples axes."""
    with _draw.style():
        figure = plt.figure(figsize=(_draw.MAX_WIDTH, 4.4), layout="constrained")
        rows = figure.add_gridspec(2, 1, height_ratios=(2, 5))
        risk = figure.add_subplot(rows[1])
        samples = figure.add_subplot(rows[0], sharex=risk)
    return figure, [risk], [samples]


def shade_task_b(ax: Any, period: int, n_steps: int) -> None:
    """Shade the steps of task B, which :func:`prolearn.datasets.make_periodic`
    makes active from step :math:`P + 1` to :math:`2P`, and every :math:`2P`
    steps after. Step :math:`t` spans :math:`t \\pm 1/2`, as in the generator
    examples."""
    for start in range(period, n_steps, 2 * period):
        ax.axvspan(
            start + 0.5,
            min(start + period, n_steps) + 0.5,
            color=_draw.INK,
            alpha=0.22,
            lw=0,
            zorder=0,
        )


def draw_tasks(axes: Sequence[Any], risk: Any, params: Mapping[str, Any]) -> None:
    """Draw one stream of the switching setting, input against step, and
    shade task B's steps in it and behind the risk."""
    (samples,) = axes
    period, n_steps = params["period"], params["n_steps"]
    with _draw.style():
        X, y, t = make_periodic(
            n_steps, period, samples_per_step=stats.poisson(1), random_state=0
        )
        for label, edge, face in LABEL_STYLES:
            keep = y == label
            samples.scatter(
                t[keep],
                X[keep, 0],
                s=6,
                edgecolors=edge,
                facecolors=face,
                marker="o",
                linewidths=0.6,
                label=f"y = {label}",
            )
        samples.set_ylim(-2.4, 2.4)
        samples.set_yticks([-2, 0, 2])
        samples.set_ylabel("Input")
        samples.tick_params(axis="x", labelbottom=False)
        shade_task_b(samples, period, n_steps)
        shade_task_b(risk, period, n_steps)


def arm_key(arm: _draw.Arm) -> tuple[Any, ...]:
    """What makes an arm the same arm across panels."""
    return (arm.algorithm, arm.family, arm.time_features, arm.mode)


def styled(
    arms: Sequence[_draw.Arm],
) -> tuple[dict[tuple[Any, ...], tuple[str, str, str]], dict[tuple[Any, ...], str]]:
    """Each arm's style and label, fixed across a figure's panels."""
    unique = list({arm_key(arm): arm for arm in arms}.values())
    styles = _draw.colors(unique)
    names = _draw.labels(unique)
    return (
        {arm_key(a): styles[a] for a in unique},
        {arm_key(a): names[a] for a in unique},
    )


# Line widths when a figure contrasts sizes: thick for full size, thin for
# small.
THICK = 3.0
THIN = 1.0


def contrast_styles(
    arms: Sequence[_draw.Arm], spec: RiskFigure, names: Mapping[str, str]
) -> tuple[
    dict[tuple[Any, ...], tuple[str, str, str]],
    dict[tuple[Any, ...], str],
    dict[tuple[Any, ...], float],
]:
    """Each arm's style, label and line width, fixed across a figure's panels.

    The color is the family's, unshaded. The figure's ``dashed`` arms are
    dashed and the rest solid. Its ``thin`` arms are thin, and the rest thick
    when there are any. Arms that share all three take markers in turn.
    """
    unique = list({arm_key(arm): arm for arm in arms}.values())
    labels = _draw.labels(unique)

    def named(slugs: Sequence[str]) -> set[str]:
        return {names.get(ARMS[s][0], ARMS[s][0]) for s in slugs}

    dashed, thin = named(spec.dashed), named(spec.thin)
    styles: dict[tuple[Any, ...], tuple[str, str, str]] = {}
    widths: dict[tuple[Any, ...], float] = {}
    taken: dict[tuple[str, str, float], int] = {}
    for arm in unique:
        color = _draw.FAMILY_COLORS[arm.family]
        dash = "--" if arm.algorithm in dashed else "-"
        width = THIN if arm.algorithm in thin else THICK if thin else _draw.MEDIAN_WIDTH
        look = (color, dash, width)
        count = taken.get(look, 0)
        if count == len(MARKERS):
            raise ValueError(
                f"{arm.algorithm}: more than {len(MARKERS)} arms share color "
                f"{color}, line style {dash!r} and width {width}"
            )
        taken[look] = count + 1
        styles[arm_key(arm)] = (color, dash, MARKERS[count])
        widths[arm_key(arm)] = width
    return styles, {arm_key(a): labels[a] for a in unique}, widths


def legend(
    figure: Figure,
    axes: Sequence[Any],
    arms: Sequence[_draw.Arm],
    handles: Mapping[str, Any] | None = None,
) -> None:
    """One legend below the panels, a column per model, by the house rule.

    ``handles`` replaces the handles the axes give for these labels, as the
    size figures' markers do. The reference lines take a last column.
    """
    unique = list({arm_key(arm): arm for arm in arms}.values())
    labels = _draw.labels(unique)
    columns = _draw.legend_columns(unique, labels)
    entries: dict[str, Any] = dict(handles or {})
    for ax in axes:
        for handle, name in zip(*ax.get_legend_handles_labels(), strict=True):
            entries.setdefault(name, handle)
    placed = {name for column in columns for name in column}
    rest: list[str | None] = [name for name in entries if name not in placed]
    # Each column's model, by its color, so a model's columns fold together.
    model = {labels[arm]: _draw.FAMILY_COLORS.get(arm.family) for arm in unique}
    kept = [
        ([name if name in entries else None for name in column], key)
        for column, key in [
            *((c, next((model[n] for n in c if n in model), None)) for c in columns),
            (rest, None),
        ]
    ]
    kept = [(g, key) for g, key in kept if any(g)]
    fitted_legend(figure, entries, [g for g, _ in kept], [k for _, k in kept])


def fitted_legend(
    figure: Figure,
    entries: Mapping[str, Any],
    groups: list[list[str | None]],
    models: Sequence[str | None] | None = None,
) -> None:
    """Draw the legend's columns, stacking columns until it fits the width.

    ``models`` names each column's model. While the legend is wider than the
    figure, each model's columns first fold into one, every model at once,
    its other time features below its Fourier arms and the arms without
    time, so the models stay laid out alike. Next, the reference lines move
    below the last model's column. Past that, the two neighboring columns
    whose stack is shortest become one column, the first above the second.
    """
    groups = [[n for n in g if n is not None] for g in groups]
    keys = list(models) if models is not None else [None] * len(groups)
    while True:
        with _draw.style():
            drawn = _draw.draw_legend(figure, entries, groups)
        figure.canvas.draw()
        if drawn.get_window_extent().width <= figure.bbox.width or len(groups) < 2:
            return
        drawn.remove()
        folded: list[list[str | None]] = []
        folded_keys: list[str | None] = []
        for group, key in zip(groups, keys, strict=True):
            if key is not None and folded_keys and folded_keys[-1] == key:
                folded[-1] = folded[-1] + group
            else:
                folded.append(group)
                folded_keys.append(key)
        if len(folded) < len(groups):
            groups, keys = folded, folded_keys
            continue
        # The reference lines, the last column, move below the last model
        # column, before any two models share one.
        if len(groups) > 2 and keys[-1] is None and keys[-2] is not None:
            groups[-2:] = [groups[-2] + groups[-1]]
            keys[-2:] = [None]
            continue
        pair = min(
            range(len(groups) - 1),
            key=lambda i: len(groups[i]) + len(groups[i + 1]),
        )
        groups[pair : pair + 2] = [groups[pair] + groups[pair + 1]]
        keys[pair : pair + 2] = [None]


def draw_risk(
    root: Path, spec: RiskFigure
) -> tuple[Figure | None, str, dict[str, list[str]]]:
    """Draw a risk figure. Returns it, its seeds note, and the arms drawn
    per setting. The figure is ``None`` when no panel has a run."""
    names = figure_names(spec)
    parts = [panel_result(root, p, names) for p in spec.panels]
    drawn: dict[str, list[str]] = {}
    for panel, (_, arms) in zip(spec.panels, parts, strict=True):
        drawn.setdefault(panel.setting, [])
        drawn[panel.setting] += [a for a in arms if a not in drawn[panel.setting]]
    if not any(result for result, _ in parts):
        return None, "", drawn
    log = spec.against != "t"
    groups: list[list[_draw.Arm]] = []
    for result, _ in parts:
        if result is None:
            groups.append([])
            continue
        if log:
            result = {
                **result,
                "runs": [r for r in result["runs"] if total_flops(r) is not None],
            }
        groups.append(_draw.group(_draw.expand(result)) if result["runs"] else [])
    every = [arm for group in groups for arm in group]
    styles, labels, widths = contrast_styles(every, spec, names)
    task_axes: list[Any] = []
    if spec.tasks:
        figure, axes, task_axes = task_grid()
        rows = [(figure, axes)]
    elif spec.row_legends:
        figure, rows = panel_rows(len(spec.panels), spec.columns, 2.7)
    else:
        figure, axes = panel_grid(len(spec.panels), spec.columns, 2.7)
        rows = [(figure, axes)]
    axes = [ax for _, row in rows for ax in row]
    with _draw.style():
        for ax, panel, group, (result, _) in zip(
            axes, spec.panels, groups, parts, strict=True
        ):
            draw_panel(ax, panel, group, result, styles, labels, spec, log, widths)
        if task_axes:
            result = next(r for r, _ in parts if r is not None)
            draw_tasks(task_axes, axes[0], result["setting"]["params"])
        for _, row in rows:
            for ax in row[1:]:
                ax.set_ylabel("")
    start = 0
    for holder, row in rows:
        row_arms = [arm for group in groups[start : start + len(row)] for arm in group]
        legend(holder, row, row_arms)
        start += len(row)
    counts = [len(arm.results) for arm in every]
    note = _draw.seeds_note(counts, "Curves show", "arm") if counts else ""
    return figure, note, drawn


def draw_panel(
    ax: Any,
    panel: Panel,
    arms: Sequence[_draw.Arm],
    result: Mapping[str, Any] | None,
    styles: Mapping[tuple[Any, ...], tuple[str, str, str]],
    labels: Mapping[tuple[Any, ...], str],
    spec: RiskFigure,
    log: bool,
    widths: Mapping[tuple[Any, ...], float] | None = None,
) -> None:
    """One panel of a risk figure, with chance, Bayes and the arms' curves."""
    _draw.set_title(ax, panel.title or SETTING_TITLES[panel.setting], loc="left")
    if result is None or not arms:
        ax.text(0.5, 0.5, "No shown runs yet", ha="center", transform=ax.transAxes)
        ax.set_xticks([])
        return
    reference = result["reference"]
    chance, bayes = reference["chance"]["value"], reference["bayes"]["value"]
    xs = {arm_key(a): _draw.values(a, spec.against) for a in arms}
    zero = (
        _draw.zero_stand_in(np.concatenate([np.ravel(x) for x in xs.values()]))
        if log
        else None
    )
    for arm in arms:
        color, dash, marker = styles[arm_key(arm)]
        _draw.draw_curve(
            ax,
            _draw.with_stand_in(xs[arm_key(arm)], zero),
            _draw.values(arm, "prospective_risk"),
            color=color,
            linestyle=dash,
            marker=marker,
            label=labels[arm_key(arm)],
            linewidth=(widths or {}).get(arm_key(arm), _draw.MEDIAN_WIDTH),
        )
    ax.axhline(chance, label=_draw.CHANCE_LABEL, **_draw.CHANCE_STYLE)
    levels = [chance]
    if bayes is not None:
        ax.axhline(bayes, label=_draw.BAYES_LABEL, **_draw.BAYES_STYLE)
        levels.append(bayes)
    if spec.midway and panel.setting in DRIFT:
        params = result["setting"]["params"]
        level = midway_risk(params["slope"], result["runs"][0]["horizon"])
        ax.axhline(level, label=MIDWAY_LABEL, color=_draw.MUTED, lw=1.0, ls="-.")
    x_all = np.concatenate(
        [np.ravel(_draw.with_stand_in(x, zero)) for x in xs.values()]
    )
    _draw.bound(ax, "x", float(np.nanmin(x_all)), float(np.nanmax(x_all)), log=log)
    if zero is not None:
        _draw.mark_zero(ax, zero)
    risk_axis(ax, levels)
    ax.set_xlabel(_draw.x_label(spec.against, log=log))
    ax.set_ylabel("Prospective risk")


def risk_axis(ax: Any, levels: Sequence[float]) -> None:
    """Stop the risk axis a little above chance, ticked at 0 and the levels.

    The top is left unlabeled, since it marks no level of its own.
    """
    _draw.bound(ax, "y", 0.0, RISK_TOP, log=False)
    ax.set_yticks(sorted({0.0, *levels}))


SIZE_LABELS = {
    "flops": ("Total training FLOPs, log scale", "Late prospective risk"),
    "weights": ("Parameters, log scale", "Late prospective risk"),
}
TREE_MARKER = "*"


def size_points(run: Mapping[str, Any], kind: str) -> tuple[float, float] | None:
    """The run's dot on a size figure, or ``None`` if it has no reading."""
    size, _ = size_of(run)
    if kind == "flops":
        x, y = total_flops(run), late_risk(dict(run))
    else:
        x, y = size, late_risk(dict(run))
    if x is None or y is None or x <= 0:
        return None
    return x, y


def draw_size(
    root: Path, spec: SizeFigure
) -> tuple[Figure | None, str, dict[str, list[str]]]:
    """Draw a size figure: one dot per seed, the family's color, filled for
    batch arms and hollow for online, as their curves are solid and dashed,
    trees as stars."""
    names = figure_names(spec)
    parts = [panel_result(root, p, names) for p in spec.panels]
    drawn = {p.setting: arms for p, (_, arms) in zip(spec.panels, parts, strict=True)}
    if not any(result for result, _ in parts):
        return None, "", drawn
    groups = [
        _draw.group(_draw.expand(result)) if result else [] for result, _ in parts
    ]
    every = [arm for group in groups for arm in group]
    styles, labels = styled(every)
    figure, axes = panel_grid(len(spec.panels), spec.columns, 2.3)
    handles: dict[str, Any] = {}
    seeds: list[int] = []
    left_out = 0
    with _draw.style():
        for ax, panel, group, (result, _) in zip(
            axes, spec.panels, groups, parts, strict=True
        ):
            _draw.set_title(ax, SETTING_TITLES[panel.setting], loc="left")
            xs: list[float] = []
            for arm in group:
                color, _, marker = styles[arm_key(arm)]
                tree = arm.family.split(maxsplit=1)[1] in ("GBT", "ARF")
                marker = TREE_MARKER if tree else (marker or "o")
                fill = color if arm.mode == "batch" else "none"
                seeds.append(len(arm.results))
                for view in arm.results:
                    point = size_points(
                        {**view["run"], "series": view["series"]}, spec.kind
                    )
                    if point is None:
                        left_out += 1
                        continue
                    xs.append(point[0])
                    ax.plot(
                        *point,
                        marker=marker,
                        color=color,
                        mfc=fill,
                        markersize=_draw.MARKER_SIZE + 1,
                        linestyle="none",
                        label=labels[arm_key(arm)],
                    )
                handles.setdefault(
                    labels[arm_key(arm)],
                    Line2D(
                        [],
                        [],
                        marker=marker,
                        color=color,
                        mfc=fill,
                        markersize=_draw.MARKER_SIZE + 1,
                        linestyle="none",
                    ),
                )
            x_label = SIZE_LABELS[spec.kind][0]
            if xs:
                _draw.bound(ax, "x", min(xs) / 2, max(xs) * 2, log=True)
            if result is not None:
                reference = result["reference"]
                chance = reference["chance"]["value"]
                bayes = reference["bayes"]["value"]
                ax.axhline(chance, label=_draw.CHANCE_LABEL, **_draw.CHANCE_STYLE)
                levels = [chance]
                if bayes is not None:
                    ax.axhline(bayes, label=_draw.BAYES_LABEL, **_draw.BAYES_STYLE)
                    levels.append(bayes)
                risk_axis(ax, levels)
            ax.set_xlabel(x_label)
        axes[0].set_ylabel(SIZE_LABELS[spec.kind][1])
        for ax in axes[1:]:
            ax.set_ylabel("")
    legend(figure, axes, every, handles)
    low, high = (min(seeds), max(seeds)) if seeds else (0, 0)
    count = f"{low}" if low == high else f"{low} to {high}"
    note = f"One dot per seed, {count} seeds per arm."
    if left_out:
        note += f" {left_out} seeds have no reading for this figure and are left out."
    return figure, note, drawn


# Writing.


def write_whole(path: Path, text: str) -> None:
    """Write a text file whole, then move it into place."""
    partial = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    partial.write_text(text)
    os.replace(partial, path)


def figure_block(
    spec: RiskFigure | SizeFigure, number: int, note: str, made: bool
) -> str:
    """The figure and its caption, as the page includes them."""
    if not made:
        return f"_**Figure {number}.** No shown runs yet. {spec.caption}_\n"
    caption = " ".join(filter(None, [spec.caption, note]))
    return (
        f"![{spec.alt}](figures/{spec.stem}.svg)\n\n_**Figure {number}.** {caption}_\n"
    )


def reproduce(drawn: Mapping[str, Sequence[str]]) -> str:
    """The ``run_settings.py`` commands that rerun the arms a page draws.

    Each runs every seed of its arms and writes them under ``reproduced/``,
    which git ignores, in the layout of ``results/``. Only ``runboard
    publish`` writes ``results/``.
    """
    lines = [
        f"uv run --extra torch --extra plot --extra baselines python "
        f"experiments/run_settings.py {setting} --arms {','.join(arms)} "
        f"--folders reproduced"
        for setting, arms in drawn.items()
        if arms
    ]
    if not lines:
        return "No arm is drawn yet.\n"
    return "```bash\n" + "\n".join(lines) + "\n```\n"


def arm_seeds(root: Path, setting: str, arm: str) -> dict[str, Any] | None:
    """The seeds an arm's figures draw, those of them that finished, and the
    last checkpoint all of them reached. ``None`` when it draws none."""
    result = arm_result(root, setting, arm)
    if result is None:
        return None
    seeds = sorted({run["seed"] for run in result["runs"]})
    folder = Path(root) / "results" / setting / arm
    return {
        "seeds": seeds,
        "finished": [s for s in seeds if finished(folder / f"seed{s}")],
        "reached": min(run["checkpoints"][-1] for run in result["runs"]),
    }


def figure_panels(root: Path, spec: RiskFigure | SizeFigure) -> list[dict[str, Any]]:
    """Each panel's setting, and the seeds of each arm it draws."""
    panels = []
    for panel in spec.panels:
        arms = {}
        for arm in panel.arms:
            seeds = arm_seeds(root, panel.setting, arm)
            if seeds is not None:
                arms[arm] = seeds
        panels.append({"setting": panel.setting, "arms": arms})
    return panels


def draw_page(
    root: Path, page: Page, out: Path
) -> tuple[dict[str, list[str]], list[dict[str, Any]]]:
    """Draw a page's figures and write its includes.

    Returns the arms drawn, and each figure's entry in ``pages.json``.
    """
    drawn: dict[str, list[str]] = {}
    entries: list[dict[str, Any]] = []
    for number, spec in enumerate(page.figures, start=1):
        panels = figure_panels(root, spec)
        entry: dict[str, Any] = {"stem": spec.stem, "panels": panels}
        entries.append(entry)
        if isinstance(spec, RiskFigure):
            figure, note, arms = draw_risk(root, spec)
        else:
            figure, note, arms = draw_size(root, spec)
        entry["file"] = f"{spec.stem}.svg" if figure is not None else None
        entry["caption"] = " ".join(filter(None, [spec.caption, note]))
        for setting, names in arms.items():
            drawn.setdefault(setting, [])
            drawn[setting] += [a for a in names if a not in drawn[setting]]
        if figure is not None:
            path = out / f"{spec.stem}.svg"
            partial = save_svg(
                figure, path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
            )
            plt.close(figure)
            os.replace(partial, path)
        write_whole(
            out / f"{spec.stem}.inc",
            figure_block(spec, number, note, figure is not None),
        )
    write_whole(out / f"{page.slug}-reproduce.inc", reproduce(drawn))
    return drawn, entries


def bar(setting: str, result: Mapping[str, Any]) -> float:
    """The risk a learner must beat in a setting: what a learner without time
    can reach.

    On the switching tasks that is chance, since each input is labeled both
    ways in equal measure. On drift it is the risk of a boundary fitted
    midway, by :func:`midway_risk`, since a learner without time can track
    where the classes are.
    """
    if setting in DRIFT:
        slope = result["setting"]["params"]["slope"]
        return midway_risk(slope, result["runs"][0]["horizon"])
    return result["reference"]["chance"]["value"]


def verdict(root: Path, setting: str, arms: Sequence[str]) -> str:
    """A generality cell: whether a learner beats the setting's bar, and with
    which time encoding.

    "Cannot run" when the learner needs one sample per step and the setting
    has more. "Not run" when none of its arms is shown with a finished run.
    "Works" when an arm beats :func:`bar` by the pages' rule, as
    :func:`beats_chance` decides it with the bar in place of
    chance, naming the encodings that do. Otherwise "fails".
    """
    if set(arms) & FORECASTERS and not ONE_SAMPLE[setting]:
        return "cannot run"
    working: list[str] = []
    ran = False
    for arm in arms:
        result = arm_result(root, setting, arm)
        if result is None:
            continue
        ran = True
        if beats_chance(result["runs"], bar(setting, result)):
            working.append(encoding(arm))
    if not ran:
        return "not run"
    if not working:
        return "fails"
    named = [w for w in working if w]
    return "works" + (f" ({', '.join(named)})" if len(arms) > 1 and named else "")


def encoding(arm: str) -> str:
    """The name of an arm's time encoding, for the generality table."""
    kind = ARMS[arm][3]
    if kind == "polynomial":
        return ARMS[arm][0].rsplit("(", 1)[1].rstrip(")")
    return ENCODING.get(kind or "", "")


# Each verdict's mark in the generality table, with the key the page shows.
# A learner that did not run, or cannot, shows a dash.
MARKS = {
    "works": "🟢",
    "fails": "🔴",
    "cannot run": "\u2013",
    "not run": "\u2013",
}


def mark(cell: str) -> str:
    """A verdict as its colored mark, followed by the encodings that work."""
    for verdict_, symbol in MARKS.items():
        if cell == verdict_ or cell.startswith(f"{verdict_} ("):
            named = cell.removeprefix(verdict_).strip(" ()")
            return f"{symbol} {named}".strip()
    raise ValueError(f"no mark for {cell!r}")


def glyph(cell: str, mode: str) -> str:
    """A verdict as an HTML span: a dot in the verdict's color, filled for the
    batch arm and outlined for the online arm, or a dash for an arm that did
    not run. The page's stylesheet draws the dots."""
    kind = cell.split(" (")[0]
    if kind in ("not run", "cannot run"):
        return '<span class="none">\u2013</span>'
    return f'<span class="dot {kind} {mode}"></span>'


def generality(root: Path) -> str:
    """The generality table, as an HTML block for the page: its key above it,
    a section per family with a rule above each, a row per time encoding, and
    in each cell the batch arm's mark, then the online arm's."""
    titles = list(GENERALITY_COLUMNS)
    key = (
        "<ul>"
        "<li>Color marks the verdict:<ul>"
        f"<li>Green {glyph('works', 'batch')}: beats what a learner without "
        "time reaches</li>"
        f"<li>Red {glyph('fails', 'batch')}: does not</li></ul></li>"
        "<li>Fill marks the mode:<ul>"
        f"<li>Filled {glyph('works', 'batch')}: batch</li>"
        f"<li>Outline {glyph('works', 'online')}: online</li></ul></li>"
        f"<li>{glyph('not run', 'batch')}: not run</li>"
        "</ul>"
    )
    head = "".join(f"<th>{t}</th>" for t in titles)
    body: list[str] = []
    for section, rows in GENERALITY_SECTIONS:
        body.append(
            f'<tr class="section"><th colspan="{len(titles) + 1}">{section}</th></tr>'
        )
        for label, batch, online in rows:
            cells = []
            for setting in GENERALITY_COLUMNS.values():
                if batch in FORECASTERS:
                    setting = FORECASTER_SETTINGS[setting]
                marks = [
                    glyph(verdict(root, setting, (arm,)), mode)
                    if arm
                    else glyph("not run", mode)
                    for arm, mode in ((batch, "batch"), (online, "online"))
                ]
                cells.append(f"<td>{' '.join(marks)}</td>")
            body.append(f"<tr><td>{label}</td>{''.join(cells)}</tr>")
    table = (
        '<table class="generality">'
        f"<thead><tr><th></th>{head}</tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table>"
    )
    return (
        "```{raw} html\n"
        f'<div class="generality generality-key">{key}</div>\n{table}\n'
        "```\n"
    )


def pages_and_arms() -> Iterator[tuple[str, str, str]]:
    """Every page, setting and arm the map names."""
    for page in PAGES:
        for spec in page.figures:
            for panel in spec.panels:
                for arm in panel.arms:
                    yield page.slug, panel.setting, arm


PAGES_NAME = "pages.json"


def draw_all(root: Path, out: Path) -> None:
    """Draw every page and the generality table into ``out``, and list them
    in ``pages.json``."""
    out.mkdir(parents=True, exist_ok=True)
    listed = []
    for page in PAGES:
        _, entries = draw_page(root, page, out)
        listed.append({"slug": page.slug, "figures": entries})
    write_whole(out / "generality.inc", generality(root))
    drawn: dict[str, Any] = {
        "drawn": datetime.now(UTC).isoformat(timespec="seconds"),
        "pages": listed,
    }
    arm_result.cache_clear()
    write_whole(out / PAGES_NAME, json.dumps(drawn, indent=1) + "\n")


def main() -> None:
    """Draw the result pages' figures, table and commands."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--runs", type=Path, default=ROOT, help="the clone whose results/ to draw"
    )
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    draw_all(args.runs, args.out)


if __name__ == "__main__":
    main()

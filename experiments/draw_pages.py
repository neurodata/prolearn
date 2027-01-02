"""Draw the figures and the reproduce commands of the result pages.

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
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
from result_folders import finished, read_runs, shown
from run_settings import ARMS, SETTINGS

from prolearn import _draw
from prolearn.environments import Foraging
from prolearn.plotting import MARKERS, save_svg
from prolearn.preprocessing import PolynomialTimeFeatures, SinusoidalTimeFeatures

# Risk above chance is worse than guessing, so the risk axes stop a little
# above it, at this multiple of chance. Single seeds above this are cut off
# at the top.
RISK_MARGIN = 1.2
# The top of the size figure's risk axis, whose chance level is 0.5.
RISK_TOP = RISK_MARGIN * 0.5

# Late risk is the mean over the last quarter of a run's checkpoints.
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


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "experiments" / "figures"

# Each setting's name in panel titles and tables.
SETTING_TITLES = {
    "periodic-single": "Switching, one sample per step",
    "periodic-poisson": "Switching, Poisson samples",
    "periodic-regression": "Switching regression",
    "linear-drift-steep": "Drift",
    "linear-drift-steep-single": "Drift, one sample per step",
    "hierarchical-markov": "Hierarchical Markov",
    "foraging": "Foraging",
}
DRIFT = ("linear-drift-steep", "linear-drift-steep-single")
HIERARCHICAL = ("hierarchical-markov",)
# The harmonic arms are named for their basis on a figure that also holds
# polynomial arms, so "Pro-MLP" never stands beside "Pro-MLP (monomial)".
FOURIER = {
    "Pro-MLP": "Pro-MLP (Fourier)",
    "Pro-OMLP": "Pro-OMLP (Fourier)",
    "Pro-Transformer": "Pro-Transformer (Fourier)",
    "Pro-OTransformer": "Pro-OTransformer (Fourier)",
    "Pro-Transformer (large)": "Pro-Transformer (Fourier, large)",
    "Pro-Forest": "Pro-Forest (Fourier)",
    "Pro-OForest": "Pro-OForest (Fourier)",
}
MIDWAY_LABEL = "Boundary fitted midway"
BLIND_LABEL = "Bayes-optimal without time"


@dataclass(frozen=True)
class Panel:
    """One panel: a setting and the arms it draws, by run_settings.py's arm names."""

    setting: str
    arms: tuple[str, ...]
    title: str = ""


@dataclass(frozen=True)
class RiskFigure:
    """Prospective risk of each panel's arms, against the step.

    ``caption`` opens with the take-home message. ``tasks`` draws a stream
    of the first panel's setting above the risk panels, and on switching
    shades task B's steps in each. ``renames``
    relabels algorithms in the legend.
    ``midway`` draws the risk of a boundary fitted midway on each drift
    panel. ``blind`` draws the Bayes risk of a rule that does not read
    the step, where the page states it. ``row_legends`` puts a legend under
    each row of panels, of that row's arms, for rows that draw different
    models.

    Color marks the family. Line style marks the figure's one contrast: the
    arms in ``dashed`` are dashed, and the rest solid. Line width marks size:
    the arms in ``thin`` are thin, and when there are any, the rest thick.
    """

    stem: str
    panels: tuple[Panel, ...]
    caption: str
    alt: str
    columns: int = 2
    midway: bool = False
    blind: float | None = None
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
    renames: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ControlFigure:
    """Where the best policy and one seed of an arm go, above the arm's
    prospective loss, on one time axis.

    Its one panel names a control setting and one arm. The seed drawn is the
    middle one by mean loss after the warm-up.
    """

    stem: str
    panels: tuple[Panel]
    caption: str
    alt: str


Spec = RiskFigure | SizeFigure | ControlFigure


@dataclass(frozen=True)
class Page:
    """A result page and its figures, in page order."""

    slug: str
    figures: tuple[Spec, ...] = field(default_factory=tuple)


# The size figure's arms: each class at its working encoding, in batch, on
# switching with one sample per step, where every class runs.
SIZE_PANELS = (
    Panel(
        "periodic-single",
        (
            "batch-mlp-harmonic",
            "batch-gbt-harmonic",
            "batch-ydf-tuned-harmonic",
            "batch-transformer-rope",
            "batch-gru-step",
            "batch-deepar-small",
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
        Panel("linear-drift-steep", drift, f"Drift, {family}"),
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
                    "Top: one stream's samples, filled for label 1 and hollow "
                    "for label 0, with the steps of task B shaded. MLP sits on "
                    "the chance line throughout, since each input is labeled "
                    "both ways in equal measure. Pro-MLP falls below chance and ends "
                    "near the Bayes risk."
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
        "regression",
        (
            RiskFigure(
                "r9-regression",
                (Panel("periodic-regression", ("batch-mlp-harmonic", "batch-mlp")),),
                caption=(
                    "Top: one stream's targets, filled where the input is positive "
                    "and hollow where it is negative, with the steps of task B "
                    "shaded. MLP stays on the chance line throughout. Pro-MLP falls "
                    "below chance and toward the Bayes risk."
                ),
                alt=(
                    "One stream of the switching regression setting, and "
                    "prospective squared error over time for the MLP with and "
                    "without time features"
                ),
                columns=1,
                tasks=True,
                dashed=("batch-mlp",),
            ),
        ),
    ),
    Page(
        "infinitely-many-tasks",
        (
            RiskFigure(
                "r2-drift",
                (
                    Panel(
                        "linear-drift-steep",
                        ("batch-mlp-monomial-ahead", "batch-mlp"),
                    ),
                ),
                caption=(
                    "Top: every fifth step of one stream. MLP stays near "
                    "chance. Pro-MLP (monomial) falls below the line of a "
                    "boundary fitted midway within a few checkpoints, and its "
                    "seeds spread widely."
                ),
                alt=(
                    "One stream of drift, and prospective risk over time "
                    "for the MLP with and without monomial time features"
                ),
                columns=1,
                tasks=True,
                midway=True,
                dashed=("batch-mlp",),
            ),
        ),
    ),
    Page(
        "hierarchical-markov",
        (
            RiskFigure(
                "r8-hierarchical",
                (
                    Panel(
                        "hierarchical-markov",
                        ("batch-mlp-tuned-harmonic", "batch-mlp-tuned"),
                    ),
                ),
                caption=(
                    "MLP reaches the Bayes risk of a rule that does not read "
                    "the step, 0.25, and stays there. Pro-MLP falls below it "
                    "and keeps falling toward the Bayes risk of 0. Above, one "
                    "stream by the quadrant of its input, given as the signs "
                    "of its two coordinates. Task 1 holds the shaded steps, and "
                    "task 0 or 2 the rest. The middle two quadrants hold both "
                    "labels."
                ),
                alt=(
                    "One stream of the hierarchical Markov setting, and "
                    "prospective risk over time for the MLP with and without "
                    "time features"
                ),
                tasks=True,
                columns=1,
                blind=0.25,
                renames=(("Pro-MLP (tuned)", "Pro-MLP"), ("MLP (tuned)", "MLP")),
                dashed=("batch-mlp-tuned",),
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
                        (
                            "batch-gbt-harmonic",
                            "batch-gbt",
                            "batch-ydf-tuned-harmonic",
                            "batch-mlp-tuned-harmonic",
                        ),
                    ),
                ),
                caption=(
                    "Forest stays at chance. Pro-Forest falls below chance and ends "
                    "near the Bayes risk. Pro-Oblique Forest splits on sparse "
                    "combinations of its inputs. Pro-MLP, from "
                    "[the first page](prospective-learning.md), is drawn for "
                    "comparison."
                ),
                alt=(
                    "One stream of the switching setting, and prospective risk "
                    "over time for the forest with and without Fourier "
                    "features, for the oblique forest with them, and for "
                    "Pro-MLP"
                ),
                columns=1,
                tasks=True,
                renames=(
                    ("Pro-MLP (tuned)", "Pro-MLP"),
                    ("Pro-Oblique Forest (tuned)", "Pro-Oblique Forest"),
                ),
                dashed=("batch-gbt",),
            ),
        ),
    ),
    Page(
        "online-learning",
        (
            RiskFigure(
                "r5-online",
                (
                    Panel(
                        "periodic-poisson",
                        (
                            "online-mlp-harmonic",
                            "online-mlp",
                            "batch-mlp-tuned-harmonic",
                        ),
                    ),
                ),
                caption=(
                    "OMLP stays at chance. Pro-OMLP falls below chance, and ends "
                    "above the batch Pro-MLP of "
                    "[the first page](prospective-learning.md), drawn for "
                    "contrast."
                ),
                alt=(
                    "One stream of the switching setting, and prospective risk "
                    "over time for the online MLP with and without Fourier "
                    "features, and for the batch Pro-MLP"
                ),
                columns=1,
                tasks=True,
                renames=(("Pro-MLP (tuned)", "Pro-MLP"),),
                dashed=("online-mlp",),
            ),
        ),
    ),
    Page(
        "context-learning",
        (
            RiskFigure(
                "r3-context",
                (
                    Panel(
                        "periodic-single",
                        (
                            "batch-transformer-rope",
                            "batch-gru-step",
                            "batch-mlp-harmonic",
                        ),
                    ),
                ),
                caption=(
                    "The Transformer and the GRU, each about Pro-MLP's size, "
                    "fall below chance before Pro-MLP and approach the "
                    "Bayes risk. By step 150 the Transformer is far below "
                    "chance on every seed, and the GRU is still at chance on "
                    "some. On some seeds the "
                    "GRU's risk jumps back toward chance late in the run. "
                    "Pro-MLP is the baseline."
                ),
                alt=(
                    "One stream of the switching setting with one sample per "
                    "step, and prospective risk over time for the "
                    "Transformer, the GRU and "
                    "Pro-MLP"
                ),
                columns=1,
                tasks=True,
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
                            "batch-deepar-small",
                            "batch-deepar",
                            "batch-chronos2",
                        ),
                        "Switching",
                    ),
                    Panel(
                        "linear-drift-steep-single",
                        (
                            "batch-mlp-monomial-ahead",
                            "batch-deepar-small",
                            "batch-deepar",
                            "batch-chronos2",
                        ),
                        "Drift",
                    ),
                ),
                caption=(
                    "Top: one stream of each setting, with the steps of task B "
                    "shaded on switching. Left: on switching, Chronos-2 and "
                    "DeepAR stay at chance, DeepAR (large) falls below it late, and "
                    "Pro-MLP (Fourier) ends near the Bayes risk. Right: on "
                    "drift, Chronos-2 reaches the Bayes risk by step 100, "
                    "before Pro-MLP (monomial). DeepAR (large) reaches it by "
                    "step 500, and DeepAR stays near the line of a boundary "
                    "fitted midway."
                ),
                alt=(
                    "One stream each of switching and drift, with one sample "
                    "per step, and prospective risk over time on each for "
                    "Pro-MLP, DeepAR at two sizes and Chronos-2"
                ),
                tasks=True,
                thin=("batch-deepar-small",),
                columns=2,
                midway=True,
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
                    "Pro-MLP and Pro-Forest train on the fewest FLOPs. "
                    "Transformer reaches the lowest late risk. Pro-Oblique Forest "
                    "stays below 0.05 on every seed, at about 12 times Pro-Forest's "
                    "FLOPs. GRU's late risk varies "
                    "widely across seeds. DeepAR stays near chance, and "
                    "DeepAR (large) falls below it at the highest cost. "
                    "A dot's area grows with the agent's size, "
                    "which the legend gives."
                ),
                alt="Late prospective risk against total training FLOPs, per seed",
                kind="flops",
                renames=(("Pro-Oblique Forest (tuned)", "Pro-Oblique Forest"),),
            ),
        ),
    ),
    Page(
        "control",
        (
            ControlFigure(
                "r10-control",
                (Panel("foraging", ("dqn",)),),
                caption=(
                    "Top: the best policy's cell at each step. Middle: the cell of "
                    "one DQN seed, the median one by its mean loss after the first "
                    "200 steps, which are random. Bottom: the prospective loss per "
                    "step, the mean cost over the next 100 steps with the policy "
                    "frozen. Lower is better."
                ),
                alt=(
                    "Three panels on one time axis. The best policy moves between "
                    "the patches throughout. One seed of DQN moves at random for "
                    "200 steps, then settles on patch B. The median prospective "
                    "loss of DQN falls to the level of the best policy without "
                    "time and stays there"
                ),
            ),
        ),
    ),
)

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
        # A run keeps the name its arm had when it ran. The legend takes the
        # arm's name now, so a renamed arm draws under its new name.
        name = ARMS[arm][0]
        for run in result["runs"]:
            runs.append({**run, "algorithm": (names or {}).get(name, name)})
    if base is None:
        return None, []
    return {**base, "runs": runs}, drawn


def figure_names(figure: RiskFigure | SizeFigure) -> dict[str, str]:
    """The renames for a figure: Fourier labels when it holds polynomial
    arms, and the figure's own ``renames``."""
    polynomial = any(
        ARMS[arm][3] == "polynomial" for p in figure.panels for arm in p.arms
    )
    names = dict(FOURIER) if polynomial else {}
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


# Weight counts, from each run's architecture. Every setting has two
# classes, and one input unless SETTING_INPUTS says otherwise.
N_INPUTS = 1
# Settings whose samples have more input coordinates than N_INPUTS.
SETTING_INPUTS = {"hierarchical-markov": 2}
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


def weight_count(run: Mapping[str, Any], setting: str = "") -> int | None:
    """The trained parameters of the run's network, from its architecture.

    The MLP counts each layer's weights and biases. The Transformer counts
    its input and label embeddings, its blocks, its head and its two scales
    per block, as :mod:`prolearn.nn._transformer` builds them. The GRU counts
    its recurrent layers, its offset embedding of one row per step of the
    horizon, none with ``rollout``, and its head, at its recorded widths, as
    :mod:`prolearn.nn._gru` builds them. ``None`` for other learners.
    ``setting`` names the run's setting, for its number of inputs.
    """
    kind = run["family"].split(maxsplit=1)[1]
    n_inputs = SETTING_INPUTS.get(setting, N_INPUTS)
    if kind == "MLP":
        regression = SETTINGS.get(setting, {}).get("loss") == "squared_error"
        n_outputs = 1 if regression else N_CLASSES
        if "environment" in SETTINGS.get(setting, {}):
            # It reads the cell, one-hot, and values each action.
            env = SETTINGS[setting]["environment"](**SETTINGS[setting]["params"])
            n_inputs, n_outputs = env.n_cells, env.n_actions
        sizes = [n_inputs + time_width(run), *run["hidden_layer_sizes"], n_outputs]
        return sum((a + 1) * b for a, b in itertools.pairwise(sizes))
    if kind == "Transformer":
        d, layers, ff = run["d_model"], run["num_layers"], run["dim_feedforward"]
        n_in = n_inputs + time_width(run)
        block = 4 * d * d + 2 * d * ff
        return (
            n_in * d + (N_CLASSES + 1) * d + layers * block + d * N_CLASSES + 2 * layers
        )
    if kind == "GRU":
        hidden, layers = run["hidden_size"], run["num_layers"]
        rollout = bool(run.get("rollout", False))
        query = n_inputs + time_width(run)
        n_in = query + N_CLASSES
        gru = sum(
            3 * (hidden * (n_in if i == 0 else hidden) + hidden * hidden + 2 * hidden)
            for i in range(layers)
        )
        offset = 0 if rollout else run.get("offset_width", 64)
        width = run.get("head_width", 64)
        head = (hidden + query + offset + 1) * width + (width + 1) * N_CLASSES
        return gru + run["horizon"] * offset + head
    return None


# The model kinds that are trees, sized by nodes and drawn as stars.
TREE_KINDS = ("GBT", "ARF", "YDF")


def size_of(run: Mapping[str, Any], setting: str) -> tuple[float | None, bool]:
    """The run's size, and whether it is a tree count.

    A network's size is its weight count, from :func:`weight_count`. A
    forest's is the count its runs record at their last checkpoint, which
    counts the trees' nodes and leaf values, not weights. A forecaster's is
    the weight count its worker records, when its runs record one.
    ``setting`` names the run's setting.
    """
    count = weight_count(run, setting)
    if count is not None:
        return float(count), False
    value = (run["series"][-1].get("parameters") or {}).get("value")
    if run["family"].split(maxsplit=1)[1] in TREE_KINDS:
        return (float(value) if value else None), True
    # A forecaster's worker records the weights it predicts with.
    return (float(value) if value else None), False


def total_flops(run: Mapping[str, Any]) -> float | None:
    """The run's training FLOPs at its last checkpoint, if positive."""
    value = (run["series"][-1].get("train_flops") or {}).get("value")
    return float(value) if value else None


# Drawing.


def merge_drawn(drawn: dict[str, list[str]], setting: str, arms: Sequence[str]) -> None:
    """Add ``arms`` to the arms drawn on ``setting``, each once, in order."""
    known = drawn.setdefault(setting, [])
    known += [a for a in arms if a not in known]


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


def task_grid(n: int = 1) -> tuple[Figure, list[Any], list[Any]]:
    """A figure 7.2 inches wide: ``n`` risk panels side by side, each below a
    stream of its setting. Returns the figure, the risk axes, and the samples
    axes."""
    with _draw.style():
        figure = plt.figure(figsize=(_draw.MAX_WIDTH, 4.4), layout="constrained")
        rows = figure.add_gridspec(2, n, height_ratios=(2, 5))
        risks = [figure.add_subplot(rows[1, i]) for i in range(n)]
        samples = [
            figure.add_subplot(rows[0, i], sharex=risk) for i, risk in enumerate(risks)
        ]
    return figure, risks, samples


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


# On drift a stream has 20 samples a step, so the stream panel draws
# every fifth step, and the drift reads as two bands.
DRIFT_EVERY = 5


def shade_switching(ax: Any, setting: str) -> None:
    """Shade task B's steps on ``ax`` when ``setting`` switches between two
    tasks every period. The hierarchical Markov setting has a period but
    three tasks, so it is not shaded."""
    spec = SETTINGS[setting]
    if "period" in spec["params"] and setting not in HIERARCHICAL:
        shade_task_b(ax, spec["params"]["period"], spec["n_steps"])


# The hierarchical Markov quadrants, as the signs of the two coordinates, in
# the generator's order, which goes around the square.
QUADRANTS = (
    "\N{MINUS SIGN} +",
    "\N{MINUS SIGN} \N{MINUS SIGN}",
    "+ \N{MINUS SIGN}",
    "+ +",
)


def quadrant_height(X: Any) -> Any:
    """Each two-coordinate input's angle in quarter turns, from 0 at the start
    of the generator's quadrant 0, so quadrant ``q`` spans ``q`` to ``q + 1``."""
    return (np.arctan2(X[:, 1], X[:, 0]) / (np.pi / 2) - 1) % 4


def draw_tasks(samples: Any, setting: str) -> None:
    """Draw one stream of a setting on ``samples``, as run_settings.py draws
    seed 0's, input against step. On a switching setting, shade task B's
    steps. The hierarchical Markov input has two coordinates, so its height
    is its angle, one band per quadrant, and task 1's steps are shaded. On a
    regression setting the height is the target, a circle is filled where the
    input is positive, and a line draws the true mean target of each sign of
    the input."""
    spec = SETTINGS[setting]
    params, n_steps = spec["params"], spec["n_steps"]
    with _draw.style():
        X, y, t = spec["generator"](
            n_steps, **params, samples_per_step=spec["samples_per_step"], random_state=0
        )
        if setting in DRIFT:
            keep = t % DRIFT_EVERY == 0
            X, y, t = X[keep], y[keep], t[keep]
        height = quadrant_height(X) if setting in HIERARCHICAL else X[:, 0]
        name = "y = {}"
        if spec.get("loss") == "squared_error":
            height, y = y, (X[:, 0] > 0).astype(int)
            name = "1{{x > 0}} = {}"
        for label, edge, face in LABEL_STYLES:
            keep = y == label
            samples.scatter(
                t[keep],
                height[keep],
                s=9,
                edgecolors=edge,
                facecolors=face,
                marker="o",
                linewidths=0.9,
                label=name.format(label),
            )
        samples.set_ylabel("Input")
        samples.tick_params(axis="x", labelbottom=False)
        if setting in HIERARCHICAL:
            samples.set_ylabel("Quadrant")
            samples.set_ylim(0, 4)
            samples.set_yticks([0.5, 1.5, 2.5, 3.5], QUADRANTS)
            # Task 1 holds the second half of each block.
            shade_task_b(samples, params["period"] // 2, n_steps)
            return
        if "period" not in params:
            return
        samples.set_ylim(-2.4, 2.4)
        samples.set_yticks([-2, 0, 2])
        if spec.get("loss") == "squared_error":
            samples.set_ylabel("Target")
            edges = np.arange(0, n_steps + 1, params["period"])
            signs = np.where(np.arange(edges.size - 1) % 2 == 0, 1, -1)
            # |x| is uniform on [1, 2], so its mean is 1.5.
            for (_, color, _), mean in zip(LABEL_STYLES, (-1.5, 1.5), strict=True):
                samples.stairs(
                    signs * params["slope"] * mean,
                    edges + 0.5,
                    baseline=None,
                    color=color,
                    lw=1.2,
                )
        shade_switching(samples, setting)


def arm_key(arm: _draw.Arm) -> tuple[Any, ...]:
    """What makes an arm the same arm across panels."""
    return (arm.algorithm, arm.family, arm.time_features, arm.mode)


def unique_arms(arms: Sequence[_draw.Arm]) -> list[_draw.Arm]:
    """Each arm once, by :func:`arm_key`, in the order it first appears."""
    return list({arm_key(arm): arm for arm in arms}.values())


def styled(
    arms: Sequence[_draw.Arm],
) -> tuple[dict[tuple[Any, ...], tuple[str, str, str]], dict[tuple[Any, ...], str]]:
    """Each arm's style and label, fixed across a figure's panels. The color is
    the family's, unshaded, as in the risk figures."""
    unique = unique_arms(arms)
    palette = {arm.algorithm: _draw.FAMILY_COLORS[arm.family] for arm in unique}
    styles = _draw.colors(unique, palette)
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
    unique = unique_arms(arms)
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
    sizes: Mapping[str, str] | None = None,
) -> None:
    """One legend below the panels, a column per model, by the house rule.

    ``handles`` replaces the handles the axes give for these labels, as the
    size figures' markers do. ``sizes`` gives the size that follows a label.
    The reference lines take a last column.
    """
    unique = unique_arms(arms)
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
    fitted_legend(figure, entries, [g for g, _ in kept], [k for _, k in kept], sizes)


def fitted_legend(
    figure: Figure,
    entries: Mapping[str, Any],
    groups: list[list[str | None]],
    models: Sequence[str | None] | None = None,
    sizes: Mapping[str, str] | None = None,
) -> None:
    """Draw the legend's columns, stacking columns until it fits the width.

    ``models`` names each column's model. While the legend is wider than the
    figure, each model's columns first fold into one, every model at once,
    its other time features below its Fourier arms and the arms without
    time, so the models stay laid out alike. Next, the reference lines move
    below the last model's column. Past that, the two neighboring columns
    whose stack is shortest become one column, the first above the second.
    ``sizes`` is written after each label before the width is measured.
    """
    groups = [[n for n in g if n is not None] for g in groups]
    keys = list(models) if models is not None else [None] * len(groups)
    while True:
        with _draw.style():
            drawn = _draw.draw_legend(figure, entries, groups)
        for text in drawn.get_texts():
            if sizes and text.get_text() in sizes:
                text.set_text(f"{text.get_text()}, {sizes[text.get_text()]}")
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
        merge_drawn(drawn, panel.setting, arms)
    if not any(result for result, _ in parts):
        return None, "", drawn
    groups = [
        _draw.group(_draw.expand(result)) if result else [] for result, _ in parts
    ]
    every = [arm for group in groups for arm in group]
    styles, labels, widths = contrast_styles(every, spec, names)
    task_axes: list[Any] = []
    if spec.tasks:
        figure, axes, task_axes = task_grid(len(spec.panels))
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
            draw_panel(ax, panel, group, result, styles, labels, spec, widths)
        for samples, panel in zip(
            task_axes, spec.panels if spec.tasks else (), strict=True
        ):
            draw_tasks(samples, panel.setting)
        for row in [*(row for _, row in rows), task_axes]:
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
    widths: Mapping[tuple[Any, ...], float] | None = None,
) -> None:
    """One panel of a risk figure, with chance, Bayes and the arms' curves."""
    _draw.set_title(ax, panel.title or SETTING_TITLES[panel.setting], loc="left")
    if result is None or not arms:
        ax.text(0.5, 0.5, "No shown runs yet", ha="center", transform=ax.transAxes)
        ax.set_xticks([])
        return
    shade_switching(ax, panel.setting)
    xs = {arm_key(a): _draw.values(a, "t") for a in arms}
    for arm in arms:
        color, dash, marker = styles[arm_key(arm)]
        _draw.draw_curve(
            ax,
            xs[arm_key(arm)],
            _draw.values(arm, "prospective_risk"),
            color=color,
            linestyle=dash,
            marker=marker,
            label=labels[arm_key(arm)],
            linewidth=(widths or {}).get(arm_key(arm), _draw.MEDIAN_WIDTH),
        )
    levels = reference_lines(ax, result["reference"])
    if spec.midway and panel.setting in DRIFT:
        params = result["setting"]["params"]
        level = midway_risk(params["slope"], result["runs"][0]["horizon"])
        ax.axhline(level, label=MIDWAY_LABEL, color=_draw.MUTED, lw=1.0, ls="-.")
    if spec.blind is not None:
        ax.axhline(spec.blind, label=BLIND_LABEL, color=_draw.MUTED, lw=1.0, ls="-.")
        levels = [*levels, spec.blind]
    x_all = np.concatenate([np.ravel(x) for x in xs.values()])
    _draw.bound(ax, "x", float(np.nanmin(x_all)), float(np.nanmax(x_all)), log=False)
    risk_axis(ax, levels)
    ax.set_xlabel(_draw.x_label("t", log=False))
    ax.set_ylabel("Prospective risk")


def reference_lines(ax: Any, reference: Mapping[str, Any]) -> list[float]:
    """Draw the chance level, and the Bayes level when it is known. Returns
    the levels drawn."""
    chance, bayes = reference["chance"]["value"], reference["bayes"]["value"]
    ax.axhline(chance, label=_draw.CHANCE_LABEL, **_draw.CHANCE_STYLE)
    if bayes is None:
        return [chance]
    ax.axhline(bayes, label=_draw.BAYES_LABEL, **_draw.BAYES_STYLE)
    return [chance, bayes]


def risk_axis(ax: Any, levels: Sequence[float]) -> None:
    """Stop the risk axis a little above chance, ticked at 0 and the levels.

    ``levels`` starts with chance, as :func:`reference_lines` returns it.
    The top is left unlabeled, since it marks no level of its own.
    """
    _draw.bound(ax, "y", 0.0, RISK_MARGIN * levels[0], log=False)
    # A level too close to 0 would print over its tick. The legend names it.
    apart = [level for level in levels if level > 0.02 * levels[0]]
    ax.set_yticks(sorted({0.0, *apart}))


SIZE_LABELS = {
    "flops": ("Total training FLOPs, log scale", "Late prospective risk, log scale"),
    "weights": ("Parameters, log scale", "Late prospective risk, log scale"),
}
TREE_MARKER = "*"


# The size figure's smallest dot and its legend's dots, in points across, and
# a dot's outline, which is always opaque. A batch dot's fill is slightly
# transparent, so a large dot does not hide the dots under it.
DOT_SIZE = 9.0
DOT_EDGE = 1.5
DOT_FILL = 0.6
# A dot's area grows as this power of its size. Sizes span two decades, so
# at power 1 the smallest dots would be specks beside the largest.
DOT_POWER = 0.5
# The line figures' "x" has no fill, so a dot takes this marker instead.
DOT_MARKERS = {"x": "D"}


def size_label(count: float, tree: bool) -> str:
    """A size for a legend entry: weights as parameters, a forest's count as
    tree values, to one significant figure."""
    rounded = float(f"{count:.1g}")
    short = f"{rounded / 1000:g}k" if rounded >= 1000 else f"{rounded:g}"
    return f"{short} {'tree values' if tree else 'parameters'}"


def size_points(
    run: Mapping[str, Any], kind: str, setting: str
) -> tuple[float, float] | None:
    """The run's dot on a size figure, or ``None`` if it has no reading."""
    size, _ = size_of(run, setting)
    x = total_flops(run) if kind == "flops" else size
    y = late_risk(dict(run))
    if x is None or y is None or x <= 0:
        return None
    return x, y


def draw_size(
    root: Path, spec: SizeFigure
) -> tuple[Figure | None, str, dict[str, list[str]]]:
    """Draw a size figure: one dot per seed, the family's color, filled for
    batch arms and hollow for online, as their curves are solid and dashed,
    trees as stars.

    Late risk is on a log axis, so risks a decade apart read apart. The axis
    has no place for 0, so it draws no Bayes line, and a seed whose late
    risk is 0 sits at the bottom of the axis, as the caption says.

    A dot's area grows with its run's size, by :func:`size_of`, and
    each learner's legend entry gives its median size. A seed that records
    no size takes its arm's median."""
    names = figure_names(spec)
    parts = [panel_result(root, p, names) for p in spec.panels]
    drawn: dict[str, list[str]] = {}
    for panel, (_, arms) in zip(spec.panels, parts, strict=True):
        merge_drawn(drawn, panel.setting, arms)
    if not any(result for result, _ in parts):
        return None, "", drawn
    groups = [
        _draw.group(_draw.expand(result)) if result else [] for result, _ in parts
    ]
    every = [arm for group in groups for arm in group]
    styles, labels = styled(every)
    figure, axes = panel_grid(len(spec.panels), spec.columns, 3.0)
    handles: dict[str, Any] = {}
    seeds: list[int] = []
    left_out = 0
    at_zero = 0
    counts: dict[str, tuple[float, bool]] = {}
    with _draw.style():
        for ax, panel, group, (result, _) in zip(
            axes, spec.panels, groups, parts, strict=True
        ):
            _draw.set_title(ax, SETTING_TITLES[panel.setting], loc="left")
            xs: list[float] = []
            points: list[tuple[tuple[float, float], dict[str, Any]]] = []
            for arm in group:
                color, _, marker = styles[arm_key(arm)]
                runs = [{**v["run"], "series": v["series"]} for v in arm.results]
                sizes = [size_of(run, panel.setting) for run in runs]
                known = [n for n, _ in sizes if n is not None]
                middle = float(np.median(known)) if known else None
                if middle is not None:
                    tree_count = sizes[0][1]
                    counts[labels[arm_key(arm)]] = (middle, tree_count)
                tree = arm.family.split(maxsplit=1)[1] in TREE_KINDS
                marker = TREE_MARKER if tree else DOT_MARKERS.get(marker, marker or "o")
                # Batch dots fill faintly, so overlapping seeds stay apart.
                # The legend's marker takes the same fill.
                fill = to_rgba(color, DOT_FILL) if arm.mode == "batch" else "none"
                seeds.append(len(arm.results))
                for run, (count, _) in zip(runs, sizes, strict=True):
                    point = size_points(run, spec.kind, panel.setting)
                    if point is None:
                        left_out += 1
                        continue
                    xs.append(point[0])
                    size = count or middle
                    points.append(
                        (
                            point,
                            {
                                "marker": marker,
                                "color": color,
                                "mfc": fill,
                                "mec": color,
                                "mew": DOT_EDGE,
                                "size": size,
                                "linestyle": "none",
                                "label": labels[arm_key(arm)],
                            },
                        )
                    )
                handles.setdefault(
                    labels[arm_key(arm)],
                    Line2D(
                        [],
                        [],
                        marker=marker,
                        color=color,
                        mfc=fill,
                        mec=color,
                        mew=DOT_EDGE,
                        markersize=DOT_SIZE,
                        linestyle="none",
                    ),
                )
            ys = np.array([y for (_, y), _ in points])
            positive = ys[ys > 0]
            floor = (
                10 ** math.floor(math.log10(positive.min())) if positive.size else 1e-3
            )
            sizes = [st["size"] for _, st in points if st["size"]]
            least = min(sizes) if sizes else 1.0
            for (x, y), style in points:
                at_zero += int(y <= 0)
                size = style.pop("size") or least
                style["markersize"] = DOT_SIZE * (size / least) ** (DOT_POWER / 2)
                # A seed at the edge of the axes is drawn whole, over the line.
                ax.plot(x, max(y, floor), clip_on=False, zorder=3, **style)
            x_label = SIZE_LABELS[spec.kind][0]
            if xs:
                _draw.bound(ax, "x", min(xs) / 2, max(xs) * 2, log=True)
            _draw.bound(ax, "y", floor, RISK_TOP, log=True)
            decades = [10.0**k for k in range(round(math.log10(floor)), 0)]
            ax.set_yticks(decades, [f"{d:g}" for d in decades])
            ax.yaxis.set_minor_formatter(NullFormatter())
            if result is not None:
                chance = result["reference"]["chance"]["value"]
                ax.axhline(chance, label=_draw.CHANCE_LABEL, **_draw.CHANCE_STYLE)
            ax.set_xlabel(x_label)
        axes[0].set_ylabel(SIZE_LABELS[spec.kind][1])
        for ax in axes[1:]:
            ax.set_ylabel("")
    sized = {name: size_label(*count) for name, count in counts.items()}
    legend(figure, axes, every, handles, sized)
    low, high = (min(seeds), max(seeds)) if seeds else (0, 0)
    count = f"{low}" if low == high else f"{low} to {high}"
    note = f"One dot per seed, {count} seeds per arm."
    if left_out:
        note += f" {left_out} seeds have no reading for this figure and are left out."
    if at_zero:
        subject = "1 seed" if at_zero == 1 else f"{at_zero} seeds"
        verb = "sits" if at_zero == 1 else "sit"
        note += f" {subject} with a late risk of 0 {verb} at the bottom of the axis."
    return figure, note, drawn


# Writing.


def best_path(env: Foraging, n_steps: int, horizon: int) -> list[int]:
    """The best policy's cell at each step, looking ``horizon`` steps ahead."""
    cells = [env.start]
    for t in range(1, n_steps):
        cells.append(env.move(cells[-1], env.best_action(cells[-1], t, horizon)))
    return cells


def blind_loss(env: Foraging, horizon: int) -> float:
    """The loss of staying on a patch, the best a policy can do without time.

    It is the mean over every phase, from the first patch.
    """

    def stay(x: int, t: int) -> Any:
        return np.array([0.0, 1.0, 0.0])

    costs = [
        env.policy_cost(stay, env.patches[0], t, horizon)
        for t in range(1, env.period + 1)
    ]
    return float(np.mean(costs)) / horizon


def draw_control(
    root: Path, spec: ControlFigure
) -> tuple[Figure | None, str, dict[str, list[str]]]:
    """Draw a control figure. Returns it, its seeds note, and the arms drawn
    per setting. The figure is ``None`` when its arm has no run."""
    (panel,) = spec.panels
    (arm,) = panel.arms
    result = arm_result(root, panel.setting, arm)
    if result is None:
        return None, "", {panel.setting: []}
    runs, setting = result["runs"], SETTINGS[panel.setting]
    env, horizon = setting["environment"](**setting["params"]), setting["horizon"]
    steps = np.arange(1, setting["n_steps"] + 1)
    at = np.array(runs[0]["checkpoints"])
    loss = np.array([[r["prospective_risk"] for r in run["series"]] for run in runs])
    late = loss[:, at > setting["n_warm_up"]].mean(axis=1)
    middle_run = runs[int(np.argsort(late, kind="stable")[len(runs) // 2])]
    name, color = ARMS[arm][0], _draw.FAMILY_COLORS[runs[0]["family"]]
    if ARMS[arm][3] is None:
        name += " without time"
    levels = (
        ("Random", result["reference"]["chance"]["value"], ":"),
        ("Optimal without time", blind_loss(env, horizon), "--"),
        ("Optimal", result["reference"]["bayes"]["value"], "-"),
    )
    with _draw.style():
        figure, (top, middle, bottom) = plt.subplots(
            3, 1, figsize=(7.2, 6.2), sharex=True, layout="constrained",
            height_ratios=(1, 1, 1.9),
        )  # fmt: skip
        best = best_path(env, steps.size, horizon)
        for ax, cells, ink, title in (
            (top, best, _draw.INK, "Optimal"),
            (middle, middle_run["positions"], color, f"{name}, one seed"),
        ):
            ax.plot(steps, cells, color=ink, lw=1)
            ax.set_ylim(-0.5, env.n_cells - 0.5)
            ax.set_yticks(
                env.patches,
                [f"{c} ({n})" for c, n in zip(env.patches, "AB", strict=True)],
            )
            ax.set_ylabel("Cell")
            _draw.set_title(ax, title, loc="left")
        for label, level, line in levels:
            below = label == "Optimal without time"
            bottom.axhline(level, color=_draw.INK, lw=1.1, ls=line)
            bottom.text(
                steps.size - 10, level + (-0.06 if below else 0.05), label,
                ha="right", va="top" if below else "bottom", color=_draw.INK,
            )  # fmt: skip
        median, low, high = _draw.summarize(loss)
        bottom.fill_between(at, low, high, color=color, alpha=_draw.BAND_ALPHA, lw=0)
        bottom.plot(at, median, color=color, lw=2)
        bottom.text(300, -0.95, name, color=color, va="bottom")
        bottom.set_xlim(1, steps.size)
        bottom.set_xticks([1, *range(200, steps.size + 1, 200)])
        bottom.set_ylim(-2.6, 0.1)
        bottom.set_yticks([0, -1, -2])
        bottom.set_xlabel("Time step")
        bottom.set_ylabel("Loss per step")
        _draw.set_title(bottom, "Prospective loss", loc="left")
        figure.align_ylabels()
    note = _draw.seeds_note([len(runs)], "The curve shows", "arm")
    return figure, note, {panel.setting: [arm]}


def write_whole(path: Path, text: str) -> None:
    """Write a text file whole, then move it into place."""
    partial = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    partial.write_text(text)
    os.replace(partial, path)


def full_caption(spec: Spec, note: str) -> str:
    """The figure's caption, then its seeds note."""
    return " ".join(filter(None, [spec.caption, note]))


def figure_block(spec: Spec, note: str, made: bool) -> str:
    """The figure and its caption, as the page includes them."""
    if not made:
        return f"_No shown runs yet. {spec.caption}_\n"
    caption = full_caption(spec, note)
    return f"![{spec.alt}](figures/{spec.stem}.svg)\n\n_{caption}_\n"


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


def figure_panels(root: Path, spec: Spec) -> list[dict[str, Any]]:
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
    for spec in page.figures:
        panels = figure_panels(root, spec)
        entry: dict[str, Any] = {"stem": spec.stem, "panels": panels}
        entries.append(entry)
        if isinstance(spec, RiskFigure):
            figure, note, arms = draw_risk(root, spec)
        elif isinstance(spec, ControlFigure):
            figure, note, arms = draw_control(root, spec)
        else:
            figure, note, arms = draw_size(root, spec)
        entry["file"] = f"{spec.stem}.svg" if figure is not None else None
        entry["caption"] = full_caption(spec, note)
        for setting, names in arms.items():
            merge_drawn(drawn, setting, names)
        if figure is not None:
            path = out / f"{spec.stem}.svg"
            partial = save_svg(
                figure, path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
            )
            plt.close(figure)
            os.replace(partial, path)
        write_whole(
            out / f"{spec.stem}.inc",
            figure_block(spec, note, figure is not None),
        )
    write_whole(out / f"{page.slug}-reproduce.inc", reproduce(drawn))
    return drawn, entries


def pages_and_arms() -> Iterator[tuple[str, str, str]]:
    """Every page, setting and arm the map names."""
    for page in PAGES:
        for spec in page.figures:
            for panel in spec.panels:
                for arm in panel.arms:
                    yield page.slug, panel.setting, arm


PAGES_NAME = "pages.json"


def draw_all(root: Path, out: Path) -> None:
    """Draw every page into ``out``, and list them in ``pages.json``."""
    out.mkdir(parents=True, exist_ok=True)
    listed = []
    for page in PAGES:
        _, entries = draw_page(root, page, out)
        listed.append({"slug": page.slug, "figures": entries})
    drawn: dict[str, Any] = {
        "drawn": datetime.now(UTC).isoformat(timespec="seconds"),
        "pages": listed,
    }
    arm_result.cache_clear()
    write_whole(out / PAGES_NAME, json.dumps(drawn, indent=1) + "\n")


def main() -> None:
    """Draw the result pages' figures and commands."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--runs", type=Path, default=ROOT, help="the clone whose results/ to draw"
    )
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    draw_all(args.runs, args.out)


if __name__ == "__main__":
    main()

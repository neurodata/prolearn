"""Draw figures from result files.

Every figure is drawn from result dicts, as :func:`prolearn.results.read_result`
returns them, never from a live run, so restyling a figure needs no rerun.
Each function returns the figure and a caption note. The note gives the seed
count, says what the band or thin lines show, and explains a missing reference
level.

The rules each figure follows:

- A file is one seed. Files that share ``setting``, ``algorithm``, ``family``,
  ``time_features`` and ``mode`` form one arm, and every seed of an arm has
  the same checkpoints.
- Color marks the method family, from :data:`FAMILY_COLORS`. A figure with one
  family draws it in :data:`SINGLE_FAMILY_COLOR`. Line style marks the time
  features, from :data:`LINE_STYLES`.
- Each curve is the median over seeds. Above 3 seeds an interquartile band
  surrounds it. With 3 or fewer, each seed is a thin line.
- The chance level is a thin gray dotted line, and the Bayes-optimal level a
  thin black dashed line. A figure whose files lack a chance level is refused.
  A missing Bayes level is named in the caption note.
- A linear axis is ticked at its minimum and maximum, and at zero when it
  includes zero. An end tick closer to zero than 1.5 tick-label heights
  is dropped, so its label does not touch the zero label.
- A log axis has a long tick at each decade and short unlabeled ticks at 2
  to 9 within it, with every decade, or every second or third, labeled in
  plain numbers or words such as "1 million". FLOPs and joules are on log
  axes. Time is on a log axis when ``run.checkpoint_spacing`` is ``"log"``
  or, when the file does not say, when the last gap between checkpoints is
  at least 4 times the first.
- Tick labels are 12 pt on a 6.5-inch figure, scaled to the figure's width,
  and other text is 10 pt. No text is smaller than 10 pt.

Plotting needs matplotlib, installed with ``pip install prolearn[plot]``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = [
    "FAMILY_COLORS",
    "LINE_STYLES",
    "SINGLE_FAMILY_COLOR",
    "plot_paired_differences",
    "plot_risk",
    "save_svg",
]

FAMILY_COLORS: Mapping[str, str] = MappingProxyType(
    {
        "batch MLP": "#0072B2",
        "online MLP": "#56B4E9",
        "batch GBT": "#009E73",
        "batch CNN": "#CC79A7",
        "online CNN": "#E69F00",
    }
)
"""The color of each method family, from the Okabe-Ito palette.

A family not listed here is refused, so each family keeps one color in every
figure.
"""

SINGLE_FAMILY_COLOR = "#CC3311"
"""The red of a figure with one family, from Paul Tol's vibrant scheme."""

LINE_STYLES: Mapping[str | None, str] = MappingProxyType(
    {None: "--", "harmonic": "-", "polynomial": "-."}
)
"""The line style for each value of ``run.time_features``.

Without time features an arm is dashed, with harmonic features solid, and
with polynomial features dash-dot.
"""

AGAINST = ("t", "train_flops", "train_joules")
"""The x axes :func:`plot_risk` accepts."""


def _draw() -> ModuleType:
    """Import the drawing code, which needs matplotlib."""
    try:
        from prolearn import _draw
    except ImportError as error:
        raise ImportError(
            "prolearn.plotting needs matplotlib. "
            "Install it with `pip install prolearn[plot]`."
        ) from error
    return _draw


def plot_risk(
    results: Sequence[Mapping[str, Any]],
    *,
    against: str = "t",
    ax: Axes | Sequence[Axes] | None = None,
) -> tuple[Figure, str]:
    """Draw risk over time, or prospective risk against computation.

    Parameters
    ----------
    results : sequence of dict
        Result dicts, one per seed and arm, all on one setting.
    against : {"t", "train_flops", "train_joules"}, default="t"
        The x axis. With ``"t"``, two panels share a y axis: prospective risk
        on the left and instantaneous risk on the right. Otherwise one panel
        shows prospective risk against cumulative training FLOPs or joules.
        Each seed is drawn at its own reading, and the median at the median
        reading.
    ax : Axes or sequence of two Axes, optional
        Where to draw: two axes for ``"t"``, one otherwise. By default a new
        figure 7.2 inches wide or less is made.

    Returns
    -------
    figure : Figure
        The figure drawn on.
    caption : str
        A note for the caption: the seed count, what the band or thin lines
        show, and why the Bayes level is missing, if it is.

    Raises
    ------
    ValueError
        If a file is invalid or lacks a chance level, the files span several
        settings or disagree on a reference level, an arm's seeds differ in
        checkpoints, a family or time feature has no fixed style, or a
        computation reading is absent.
    ImportError
        If matplotlib is not installed.
    """
    if against not in AGAINST:
        raise ValueError(f"against must be one of {AGAINST}, not {against!r}")
    return _draw().plot_risk(results, against=against, ax=ax)


def plot_paired_differences(
    results: Sequence[Mapping[str, Any]],
    *,
    pairs: Sequence[tuple[str, str]] | None = None,
    ax: Sequence[Axes] | None = None,
) -> tuple[Figure, str]:
    """Draw per-seed differences in prospective risk between pairs of arms.

    Each panel shows one pair: at each checkpoint, the median over seeds of
    the first arm's prospective risk minus the second's, with seeds paired by
    ``run.seed``, and a line at zero.

    Parameters
    ----------
    results : sequence of dict
        Result dicts, one per seed and arm, all on one setting.
    pairs : sequence of (str, str), optional
        Pairs of algorithm names, each naming one arm. By default each arm
        with time features is paired with its time-ablated twin: the arm of
        the same family and mode with ``time_features`` of ``None``.
    ax : sequence of Axes, optional
        One axes per pair. By default a new figure 7.2 inches wide is made,
        with two panels per row.

    Returns
    -------
    figure : Figure
        The figure drawn on.
    caption : str
        A note for the caption: the seed count and what the band or thin
        lines show.

    Raises
    ------
    ValueError
        If a file is invalid or lacks a chance level, no pair is found, a name
        matches no arm or several, a seed is missing from one arm of a pair,
        or the two arms differ in checkpoints.
    ImportError
        If matplotlib is not installed.
    """
    return _draw().plot_paired_differences(results, pairs=pairs, ax=ax)


def save_svg(figure: Figure, path: str | Path) -> Path:
    """Save a figure as SVG, with text kept as text.

    Parameters
    ----------
    figure : Figure
        The figure to save.
    path : str or Path
        Where to save it. Missing parent folders are created.

    Returns
    -------
    Path
        The path written.

    Raises
    ------
    ImportError
        If matplotlib is not installed.
    """
    return _draw().save_svg(figure, path)

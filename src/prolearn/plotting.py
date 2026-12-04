"""Draw figures from result files.

Every figure is drawn from one setting's result file, as
:func:`prolearn.results.read_result` returns it, never from a live run, so
restyling a figure needs no rerun. Each function returns the figure and a
caption note. The note gives the seed count, says that the band is the
interquartile range, and explains a missing reference level.

The rules each figure follows:

- A file holds one setting. Its runs that share ``algorithm``, ``family``,
  ``time_features`` and ``mode`` form one arm, one run per seed, and every
  seed of an arm has the same checkpoints.
- Color marks the model, from :data:`FAMILY_COLORS`, which gives a batch
  family and its online counterpart one color. A figure of one model draws
  it in :data:`SINGLE_FAMILY_COLOR`. Line style marks the mode, from
  :data:`MODE_STYLES`. Markers carry no meaning of their own. They only tell
  apart arms that share a color and line style, in the order of
  :data:`MARKERS`.
- Each curve is the median over seeds, and a band shows the interquartile
  range, by numpy's default interpolation. Neither is smoothed.
- The chance level is a thin gray dotted line, and the Bayes-optimal level a
  thin dashed line in the ink color. A figure whose file lacks a chance level
  is refused. A missing Bayes level is named in the caption note.
- A linear axis is ticked at its minimum and maximum, and at zero when it
  includes zero. An end tick closer to zero than 1.5 tick-label heights
  is dropped, so its label does not touch the zero label.
- A log axis has a long tick at each decade and short unlabeled ticks at 2
  to 9 within it. Every decade is labeled with an SI prefix, such as 1k,
  10k or 1M, and m or µ below 1, while the unit stays in the axis title.
  FLOPs and joules are on log axes, and time on a linear axis, whatever the
  checkpoints' spacing. A log axis draws 0, such as the FLOPs at
  ``t = 0``, left of an axis break marked ``//``, ticked and labeled 0.
- Every figure is 7.2 inches wide. Its legend gives each batch family a
  column with its online counterpart below it, such as batch MLP above
  online MLP. Within a family the arm with time features comes above the arm
  without, and the chance and Bayes-optimal levels share a last column.
- Figures are drawn for a dark page: an opaque near-black background,
  ``#05070b``, with light ink, ``#f4f7fb``. The same figure shows on a light
  page as a dark panel.
- Labels, ticks and legends are set in New Computer Modern 10 Book, and panel
  titles in New Computer Modern Sans 10 Bold. Both ship with the package,
  under the GUST Font License.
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
    "MARKERS",
    "MODE_STYLES",
    "SINGLE_FAMILY_COLOR",
    "VARIANT_TINT",
    "arm_styles",
    "plot_paired_differences",
    "plot_risk",
    "save_svg",
]

FAMILY_COLORS: Mapping[str, str] = MappingProxyType(
    {
        "batch MLP": "#56B4E9",
        "online MLP": "#56B4E9",
        "batch GBT": "#EE6677",
        "online ARF": "#EE6677",
        "batch Transformer": "#009E73",
        "online Transformer": "#009E73",
        "batch CNN": "#CC79A7",
        "online CNN": "#CC79A7",
        "batch GRU": "#E69F00",
        "online GRU": "#E69F00",
        "batch Chronos-2": "#F0E442",
        "batch DeepAR": "#6A3D9A",
        "batch LLM": "#AA3377",
    }
)
"""The color of each method family, one per model: the MLPs blue, the trees
red, the Transformers green, the CNNs pink, the GRUs orange and the
pretrained forecaster Chronos-2 yellow, and the recurrent forecaster DeepAR
purple, and the language models that label each future in context, such as
Astra, wine. Each online family is listed just after its batch counterpart, and
the two share a color. Chronos-2 and DeepAR each have a batch family alone.
The blue, green, pink, orange and yellow are from the Okabe-Ito palette, the
red from Paul Tol's bright scheme, the purple from ColorBrewer's Paired
scheme, and the wine from Paul Tol's bright scheme.

A family not listed here is refused, so each family keeps one color in every
figure.
"""

VARIANT_TINT = 0.5
"""How far toward white an arm's color moves when its time features are
neither harmonic nor absent, such as rotary steps: half way. Such arms take a
legend column of their own, and the lighter shade tells them apart from the
arms with harmonic features in the same mode."""

SINGLE_FAMILY_COLOR = "#CC3311"
"""The red of a figure with one model, from Paul Tol's vibrant scheme."""

MODE_STYLES: Mapping[str, str] = MappingProxyType({"batch": "--", "online": "-"})
"""The line style for each value of ``run.mode``: batch dashed, online solid.

Dotted is left to the chance line.
"""

MARKERS: tuple[str, ...] = ("", "x", "o", "s", "^", "D", "v", "P")
"""The markers that tell apart arms sharing a color and line style.

Among the arms of a figure that share a color and line style, the first the
figure meets has no marker, the second crosses, the third circles, and so on.
An arm alone in its color and line style has no marker. Markers say nothing
about an arm, such as its time features.
"""

_TIME_FEATURES: tuple[str | None, ...] = (
    "harmonic",
    None,
    "rotary",
    "polynomial",
    "harmonic-polynomial",
    "steps",
)
"""The values of ``run.time_features`` the figures know, in legend order.

``"harmonic-polynomial"`` marks harmonic and polynomial features side by
side, as Pro-MLP (Fourier + monomial) reads them. ``"steps"`` marks a
language model that reads each sample's raw step as text, such as Astra or
Qwen.
"""

AGAINST = ("t", "train_flops", "train_joules")
"""The x axes :func:`plot_risk` accepts."""


def arm_styles(
    arms: Sequence[Mapping[str, Any]], palette: Mapping[str, str] | None = None
) -> list[dict[str, str]]:
    """Return each arm's color, line style and marker, as the figures draw it.

    This is the rule every risk figure follows, so a tracker such as a live
    dashboard can draw arms the same way. It needs no matplotlib.

    Parameters
    ----------
    arms : sequence of dict
        Each arm's ``family``, ``mode`` and ``time_features``, and
        ``algorithm`` when ``palette`` is given, as a result file's runs
        hold them. List the arms in the order the figure meets them: arms
        that share a color and line style take markers in that order.
    palette : dict, optional
        Maps an algorithm to a color that replaces its family's.

    Returns
    -------
    list of dict
        One dict per arm, in order, with ``color`` (a hex string), ``dash``
        (from :data:`MODE_STYLES`) and ``marker`` (from :data:`MARKERS`).

    Raises
    ------
    ValueError
        If an arm's family, mode or time features have no fixed style, or
        more arms share a color and line style than :data:`MARKERS` holds.

    Notes
    -----
    A figure of one family draws it in :data:`SINGLE_FAMILY_COLOR`. Time
    features other than harmonic or none move the color
    :data:`VARIANT_TINT` toward white. Arms that share the resulting color,
    after ``palette``, and line style take :data:`MARKERS` in turn, so no two
    arms share color, line style and marker.
    """
    for arm in arms:
        name = _arm_name(arm)
        if arm.get("family") not in FAMILY_COLORS:
            raise ValueError(
                f"{name}: family {arm.get('family')!r} has no fixed color. "
                f"Known families: {', '.join(FAMILY_COLORS)}"
            )
        if arm.get("mode") not in MODE_STYLES:
            raise ValueError(f"{name}: mode {arm.get('mode')!r} has no line style")
        if arm.get("time_features") not in _TIME_FEATURES:
            raise ValueError(
                f"{name}: time features {arm.get('time_features')!r} have no "
                "fixed shade"
            )
    single = len({FAMILY_COLORS[arm["family"]] for arm in arms}) == 1
    styles: list[dict[str, str]] = []
    taken: dict[tuple[str, str], int] = {}
    for arm in arms:
        plain = arm["time_features"] in ("harmonic", None)
        color = _tint(
            SINGLE_FAMILY_COLOR if single else FAMILY_COLORS[arm["family"]],
            0.0 if plain else VARIANT_TINT,
        )
        if palette and arm.get("algorithm") in palette:
            color = palette[arm["algorithm"]]
        dash = MODE_STYLES[arm["mode"]]
        rank = taken.get((color.lower(), dash), 0)
        if rank == len(MARKERS):
            raise ValueError(
                f"{_arm_name(arm)}: more than {len(MARKERS)} arms share color "
                f"{color} and line style {dash!r}"
            )
        taken[(color.lower(), dash)] = rank + 1
        styles.append({"color": color, "dash": dash, "marker": MARKERS[rank]})
    return styles


def _arm_name(arm: Mapping[str, Any]) -> str:
    """Describe an arm in an error message."""
    return (
        f"arm {arm.get('algorithm')!r} (family {arm.get('family')!r}, "
        f"mode {arm.get('mode')!r}, time features {arm.get('time_features')!r})"
    )


def _tint(color: str, amount: float) -> str:
    """Move a ``#rrggbb`` color toward white by ``amount``, from 0 to 1.

    Rounds as matplotlib's ``to_hex`` does, so figures and trackers agree.
    """
    channels = (int(color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return "#" + "".join(
        format(round((c + (1.0 - c) * amount) * 255), "02x") for c in channels
    )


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
    result: Mapping[str, Any],
    *,
    against: str = "t",
    instantaneous: bool = True,
    ax: Axes | Sequence[Axes] | None = None,
) -> tuple[Figure, str]:
    """Draw risk over time, or prospective risk against computation.

    Parameters
    ----------
    result : dict
        One setting's result file, with a run per arm and seed.
    against : {"t", "train_flops", "train_joules"}, default="t"
        The x axis. With ``"t"``, two panels share a y axis: prospective risk
        on the left and instantaneous risk on the right. Otherwise one panel
        shows prospective risk against cumulative training FLOPs or joules.
        Each seed is drawn at its own reading, and the center curve at the
        center of the readings, by the same rule as the risks. A reading of 0,
        such as at ``t = 0``, is drawn left of an axis break and labeled 0.
    instantaneous : bool, default=True
        Whether ``against="t"`` adds the instantaneous-risk panel. With
        ``False``, one panel shows prospective risk over time. Ignored for the
        other x axes, which draw prospective risk alone.
    ax : Axes or sequence of two Axes, optional
        Where to draw: two axes for ``"t"`` with ``instantaneous=True``, one
        otherwise. By default a new figure 7.2 inches wide is made.

    Returns
    -------
    figure : Figure
        The figure drawn on.
    caption : str
        A note for the caption: the seed count, that the band is the
        interquartile range, and why the Bayes level is missing, if it is.

    Raises
    ------
    ValueError
        If the file is invalid or lacks a chance level, an arm's seeds differ in
        checkpoints, a family or time feature has no fixed style, or a
        computation reading is absent.
    ImportError
        If matplotlib is not installed.
    """
    if against not in AGAINST:
        raise ValueError(f"against must be one of {AGAINST}, not {against!r}")
    return _draw().plot_risk(
        result, against=against, instantaneous=instantaneous, ax=ax
    )


def plot_paired_differences(
    result: Mapping[str, Any],
    *,
    pairs: Sequence[tuple[str, str]] | None = None,
    ax: Sequence[Axes] | None = None,
) -> tuple[Figure, str]:
    """Draw per-seed differences in prospective risk between pairs of arms.

    Each panel shows one pair: at each checkpoint, the median over seeds of
    the first arm's prospective risk minus the second's, with seeds paired by
    each run's ``seed``, and a line at zero.

    Parameters
    ----------
    result : dict
        One setting's result file, with a run per arm and seed.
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
        A note for the caption: the seed count, and that the band is the
        interquartile range.

    Raises
    ------
    ValueError
        If the file is invalid or lacks a chance level, no pair is found, a name
        matches no arm or several, a seed is missing from one arm of a pair,
        or the two arms differ in checkpoints.
    ImportError
        If matplotlib is not installed.
    """
    return _draw().plot_paired_differences(result, pairs=pairs, ax=ax)


def save_svg(figure: Figure, path: str | Path) -> Path:
    """Save a figure as SVG, with text kept as text and its fonts embedded.

    Each font face the text uses is embedded as a WOFF subset that holds
    only the characters drawn in it, so the file renders the same wherever it
    is opened.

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

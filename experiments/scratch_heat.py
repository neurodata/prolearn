"""Draw a heat map of a prototype sweep, one panel per learner.

Usage::

    uv run --extra plot python experiments/scratch_heat.py SETTING ROOT... --out STEM

Each ``ROOT`` is a folder that holds ``<setting>/<arm>/seed<N>/`` run folders:
a launch's ``$RUNBOARD_RUNS/prolearn/folders/<snapshot>``, a copy of one on
the Mac, or a kept ``runs/<snapshot>`` in neurodata/prolearn-dev. It reads
every finished run of ``SETTING`` in them, as
:func:`result_folders.finished` judges it, and scores each by its risk at its
last checkpoint, t = T.

Arms whose runs record the same family and the same parameter names form one
learner, drawn as its own panel. The parameters whose values differ across a
learner's arms lay out its cells: the one with the most values gives the
columns, the next the rows, and each value of any others gets a panel of its
own. A learner with one varying parameter, or none, is one row. Each cell
shows the mean risk over seeds in percent, the paired gap to the learner's
best cell with its standard error over the seeds both share, and the seed
count. It writes ``STEM.png`` and ``STEM.svg`` and prints one line per cell.

A prototype's results back no figure, page or claim: the map is for the
maintainer, in chat. Write it outside every checkout.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from result_folders import CONFIG_NAME, _records, finished

# Fields every run records that say how it was run, not which cell it is.
NOT_PARAMETERS = frozenset(
    {
        "algorithm",
        "family",
        "seed",
        "checkpoints",
        "checkpoint_spacing",
        "git",
        "environment",
        "series",
        "positions",  # where a control run's agent went
    }
)


@dataclass
class Arm:
    """One arm's finished runs: its parameters and each seed's risk at t = T."""

    name: str
    family: str
    params: dict[str, Any]
    risks: dict[int, float] = field(default_factory=dict)
    cost: bool = False  # its risks are costs per step, not error rates

    def text(self, risk: float, sign: str = "") -> str:
        """A risk as percent, or a cost per step as it is."""
        return f"{risk:{sign}.2f}" if self.cost else f"{100 * risk:{sign}.1f}"


@dataclass
class Panel:
    """One panel: a learner's cells for one value of its extra parameters."""

    title: str
    row_key: str | None
    col_key: str | None
    rows: list[Any]
    cols: list[Any]
    cells: dict[tuple[Any, Any], Arm]
    best: Arm


def _key(value: Any) -> str:
    """A value as text that compares equal exactly when the values do."""
    return json.dumps(value, sort_keys=True)


def _order(values: Sequence[Any]) -> list[Any]:
    """Distinct values, numbers first in increasing order, then the rest as text."""
    distinct = {_key(v): v for v in values}.values()
    numbers = sorted(
        v for v in distinct if isinstance(v, int | float) and not isinstance(v, bool)
    )
    others = sorted((v for v in distinct if v not in numbers), key=_key)
    return [*numbers, *others]


def last_risk(folder: Path) -> tuple[dict[str, Any], float] | None:
    """A run folder's config and its risk at its last checkpoint, if finished."""
    if not finished(folder):
        return None
    config = json.loads((folder / CONFIG_NAME).read_text())
    last = config["run"]["checkpoints"][-1]
    record = next(r for r in _records(folder) if r["t"] == last)
    return config, float(record["prospective_risk"])


def read_arms(
    roots: Sequence[Path], setting: str, patterns: Sequence[str] = ("*",)
) -> tuple[list[Arm], dict[str, float]]:
    """Every arm with a finished seed, and the setting's reference levels.

    A seed finished in more than one root counts once, from the first root.

    Parameters
    ----------
    roots : sequence of Path
        Folders that hold ``<setting>/<arm>/seed<N>/`` run folders.
    setting : str
        The setting.
    patterns : sequence of str
        Shell patterns an arm's name must match one of.

    Returns
    -------
    arms : list of Arm
        The arms, by name.
    reference : dict of str to float
        ``bayes`` and ``chance``, where the runs record them.
    """
    arms: dict[str, Arm] = {}
    reference: dict[str, float] = {}
    for root in roots:
        base = root / setting
        if not base.is_dir():
            continue
        for folder in sorted(base.glob("*/seed*")):
            name = folder.parent.name
            if not any(fnmatch.fnmatch(name, p) for p in patterns):
                continue
            if not folder.name.removeprefix("seed").isdigit():
                continue
            done = last_risk(folder)
            if done is None:
                continue
            config, risk = done
            run = config["run"]
            for level, entry in config.get("reference", {}).items():
                if entry.get("value") is not None:
                    reference[level] = float(entry["value"])
            # A cell is found by its parameters, so a list becomes a tuple.
            params = {
                k: tuple(v) if isinstance(v, list) else v
                for k, v in run.items()
                if k not in NOT_PARAMETERS
            }
            cost = config.get("setting", {}).get("loss") == "cost"
            arm = arms.setdefault(name, Arm(name, run["family"], params, cost=cost))
            arm.risks.setdefault(int(folder.name.removeprefix("seed")), risk)
    return sorted(arms.values(), key=lambda a: a.name), reference


def mean(arm: Arm) -> float:
    """The arm's mean risk over its seeds."""
    return float(np.mean(list(arm.risks.values())))


def gap(arm: Arm, best: Arm) -> tuple[float, float | None, int]:
    """The mean paired gap to ``best`` over shared seeds, its SE, and their count.

    The SE is None with fewer than two shared seeds.
    """
    shared = sorted(set(arm.risks) & set(best.risks))
    if not shared:
        return math.nan, None, 0
    diffs = np.array([arm.risks[s] - best.risks[s] for s in shared])
    se = float(diffs.std(ddof=1) / math.sqrt(diffs.size)) if diffs.size > 1 else None
    return float(diffs.mean()), se, diffs.size


def panels(arms: Sequence[Arm]) -> list[Panel]:
    """Lay out the arms as panels, one learner at a time.

    Parameters
    ----------
    arms : sequence of Arm
        Arms with at least one finished seed.

    Returns
    -------
    list of Panel
        The panels, by family and then by title.
    """
    learners: dict[tuple[str, frozenset[str]], list[Arm]] = {}
    for arm in arms:
        learners.setdefault((arm.family, frozenset(arm.params)), []).append(arm)
    out: list[Panel] = []
    for (family, _), group in sorted(learners.items(), key=lambda kv: kv[0][0]):
        names = sorted(group[0].params)
        varying = [k for k in names if len({_key(a.params[k]) for a in group}) > 1]
        varying.sort(key=lambda k: (-len({_key(a.params[k]) for a in group}), k))
        col_key = varying[0] if varying else None
        row_key = varying[1] if len(varying) > 1 else None
        extra = varying[2:]
        best = min(group, key=mean)
        split: dict[str, list[Arm]] = {}
        for arm in group:
            label = ", ".join(f"{k} = {arm.params[k]}" for k in extra)
            split.setdefault(label, []).append(arm)
        for label in sorted(split):
            members = split[label]
            cols = _order([a.params[col_key] for a in members]) if col_key else [None]
            rows = _order([a.params[row_key] for a in members]) if row_key else [None]
            cells = {
                (
                    a.params[row_key] if row_key else None,
                    a.params[col_key] if col_key else None,
                ): a
                for a in members
            }
            # Without a varying parameter, each arm is its own column.
            if col_key is None and len(members) > 1:
                cols = [a.name for a in members]
                cells = {(None, a.name): a for a in members}
            title = family if not label else f"{family}: {label}"
            out.append(Panel(title, row_key, col_key, rows, cols, cells, best))
    return out


def cell_text(arm: Arm, best: Arm) -> str:
    """A cell's lines: mean risk, gap to the best (SE), seeds."""
    if arm is best:
        note = "best"
    else:
        mean_gap, se, _ = gap(arm, best)
        note = "" if math.isnan(mean_gap) else arm.text(mean_gap, "+")
        if se is not None:
            note += f" ({arm.text(se)})"
    return f"{arm.text(mean(arm))}\n{note}\nn={len(arm.risks)}"


def draw(
    figure_panels: Sequence[Panel], reference: dict[str, float], stem: Path
) -> list[Path]:
    """Draw the panels in one column and save them as PNG and SVG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    low = reference.get("bayes", 0.0)
    high = reference.get("chance", 1.0)
    heights = [1.2 + 0.9 * len(p.rows) for p in figure_panels]
    width = max(6.0, 1.3 * max(len(p.cols) for p in figure_panels) + 2.5)
    fig, axes = plt.subplots(
        len(figure_panels),
        1,
        figsize=(width, sum(heights)),
        gridspec_kw={"height_ratios": heights},
        constrained_layout=True,
        squeeze=False,
    )
    for ax, panel in zip(axes[:, 0], figure_panels, strict=True):
        grid = np.full((len(panel.rows), len(panel.cols)), np.nan)
        for i, row in enumerate(panel.rows):
            for j, col in enumerate(panel.cols):
                arm = panel.cells.get((row, col))
                if arm is None:
                    continue
                grid[i, j] = mean(arm)
                dark = grid[i, j] > low + 0.6 * (high - low)
                ax.text(
                    j,
                    i,
                    cell_text(arm, panel.best),
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if dark else "black",
                )
        ax.imshow(grid, cmap="viridis_r", vmin=low, vmax=high, aspect="auto")
        ax.set_xticks(range(len(panel.cols)), [str(c) for c in panel.cols])
        ax.set_yticks(
            range(len(panel.rows)),
            [str(r) for r in panel.rows] if panel.row_key else [""],
        )
        ax.set_xlabel(panel.col_key or "arm")
        ax.set_ylabel(panel.row_key or "")
        ax.set_title(panel.title)
        for side in ax.spines.values():
            side.set_visible(False)
    if figure_panels[0].best.cost:
        levels = f"cost per step at t = T, from Bayes {low:.2f} to chance {high:.2f}"
    else:
        levels = (
            f"risk at t = T, from Bayes {100 * low:.1f}% to chance {100 * high:.0f}%"
        )
    label = f"mean {levels}"
    image = axes[0, 0].images[0]
    fig.colorbar(image, ax=axes[:, 0].tolist(), label=label)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".png"), stem.with_suffix(".svg")]
    fig.savefig(paths[0], dpi=150)
    fig.savefig(paths[1])
    plt.close(fig)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    """Draw a prototype sweep's heat map and print its cells."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("setting")
    parser.add_argument(
        "roots", nargs="+", type=Path, help="folders that hold SETTING's run folders"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="write STEM.png and STEM.svg"
    )
    parser.add_argument(
        "--arms", nargs="+", default=["*"], help="shell patterns of arms to draw"
    )
    args = parser.parse_args(argv)
    arms, reference = read_arms(args.roots, args.setting, args.arms)
    if not arms:
        parser.error(f"no finished runs of {args.setting} in the roots")
    stem = args.out
    laid_out = panels(arms)
    for panel in laid_out:
        for arm in sorted(panel.cells.values(), key=mean):
            mean_gap, se, _ = gap(arm, panel.best)
            print(
                f"{panel.title} | {arm.name} | n={len(arm.risks)} | "
                f"mean {mean(arm):.4f} | gap {mean_gap:+.4f}"
                + ("" if se is None else f" ({se:.4f})")
            )
    for path in draw(laid_out, reference, stem):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

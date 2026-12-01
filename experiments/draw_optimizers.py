"""Analyze and draw the optimizer sweep of issue 97 from its result file.

For each learner, it takes each arm's mean prospective risk over checkpoints
per seed, and the paired difference from the learner's default arm on each
seed. Each difference gets its mean, a two-sided paired t interval and a
p-value. The intervals are simultaneous 95% intervals over the learner's two
comparisons, by Bonferroni: each is a 97.5% interval. The p-values are
Holm-adjusted over the same two. It reports the median over seeds of
cumulative training FLOPs at the last step, and the median paired ratio to
the default. The rule, fixed before the run: an arm replaces the default if
its mean difference is below -0.01 and its interval excludes zero.

Writes a table to stdout as Markdown and draws risk over time per arm, one
panel per learner, to ``docs/experiments/figures/``. Run from the repo root:

    uv run --extra plot python experiments/draw_optimizers.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from prolearn import _draw
from prolearn.plotting import SINGLE_FAMILY_COLOR, save_svg
from prolearn.results import read_result

DOCS = Path(__file__).resolve().parents[1] / "docs" / "experiments"
NAME = "periodic-poisson-optimizers"
ALPHA = 0.05
THRESHOLD = 0.01
# The default arm is solid. Further variants take further line styles, apart
# from the dashes of the Bayes and chance lines.
VARIANT_STYLES = ("-", "-.", (0, (6, 1.5, 1, 1.5, 1, 1.5)))


def value(reading: Any) -> float:
    """A risk or reading, bare or as ``{"value": ...}``."""
    return float(reading["value"] if isinstance(reading, dict) else reading)


def by_arm(result: dict[str, Any]) -> dict[str, dict[int, dict[str, Any]]]:
    """Each arm's runs, by seed."""
    arms: dict[str, dict[int, dict[str, Any]]] = {}
    for run in result["runs"]:
        arms.setdefault(run["arm"], {})[run["seed"]] = run
    return arms


def analyze(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Each non-default arm's paired comparison with its learner's default."""
    arms = by_arm(result)
    rows: list[dict[str, Any]] = []
    learners: dict[str, list[str]] = {}
    for slug, runs in arms.items():
        learners.setdefault(next(iter(runs.values()))["learner"], []).append(slug)
    for learner, slugs in learners.items():
        default = next(s for s in slugs if next(iter(arms[s].values()))["default"])
        group: list[dict[str, Any]] = []
        for slug in slugs:
            if slug == default:
                continue
            seeds = sorted(set(arms[slug]) & set(arms[default]))
            if len(seeds) != len(arms[slug]) or len(seeds) != len(arms[default]):
                raise ValueError(f"{slug} and {default} differ in seeds")

            def mean_risk(run: dict[str, Any]) -> float:
                return float(
                    np.mean([value(r["prospective_risk"]) for r in run["series"]])
                )

            def flops(run: dict[str, Any]) -> float:
                return value(run["series"][-1]["train_flops"])

            diff = np.array(
                [mean_risk(arms[slug][s]) - mean_risk(arms[default][s]) for s in seeds]
            )
            ratio = np.array(
                [flops(arms[slug][s]) / flops(arms[default][s]) for s in seeds]
            )
            n = diff.size
            se = diff.std(ddof=1) / np.sqrt(n)
            p = float(2 * stats.t.sf(abs(diff.mean()) / se, n - 1))
            group.append(
                {
                    "learner": learner,
                    "arm": slug,
                    "default": default,
                    "n": n,
                    "mean": float(diff.mean()),
                    "sd": float(diff.std(ddof=1)),
                    "se": float(se),
                    "p": p,
                    "flops": float(np.median([flops(arms[slug][s]) for s in seeds])),
                    "default_flops": float(
                        np.median([flops(arms[default][s]) for s in seeds])
                    ),
                    "ratio": float(np.median(ratio)),
                }
            )
        # Bonferroni intervals, simultaneous at 95% over the m comparisons.
        m = len(group)
        for row in group:
            half = stats.t.ppf(1 - ALPHA / (2 * m), row["n"] - 1) * row["se"]
            row["low"], row["high"] = row["mean"] - half, row["mean"] + half
            row["replaces"] = row["mean"] < -THRESHOLD and row["high"] < 0
        # Holm-adjusted p-values: the k-th smallest is scaled by m - k, and
        # each is at least the one before it.
        running = 0.0
        for k, row in enumerate(sorted(group, key=lambda r: r["p"])):
            running = max(running, min(1.0, (m - k) * row["p"]))
            row["p_holm"] = running
        rows.extend(group)
    return rows


def table(rows: list[dict[str, Any]]) -> str:
    """The comparisons as a Markdown table."""
    lines = [
        "| Learner | Arm | Minus default | Simultaneous 95% interval | Holm p "
        "| Paired SD "
        "| Median FLOPs | FLOPs ratio | Replaces default |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['learner']} | {r['arm']} | {r['mean']:+.3f} "
            f"| {r['low']:+.3f} to {r['high']:+.3f} | {r['p_holm']:.3g} "
            f"| {r['sd']:.3f} "
            f"| {r['flops']:.3g} (default {r['default_flops']:.3g}) "
            f"| {r['ratio']:.2f} | {'yes' if r['replaces'] else 'no'} |"
        )
    return "\n".join(lines)


def figure(result: dict[str, Any]) -> plt.Figure:
    """Mean prospective risk over seeds against time, a panel per learner."""
    arms = by_arm(result)
    learners: dict[str, list[str]] = {}
    for slug, runs in arms.items():
        learners.setdefault(next(iter(runs.values()))["learner"], []).append(slug)
    for slugs in learners.values():
        slugs.sort(key=lambda s: not next(iter(arms[s].values()))["default"])
    bayes = result["reference"]["bayes"]["value"]
    chance = result["reference"]["chance"]["value"]
    with _draw.style():
        fig, axes = plt.subplots(
            1, len(learners), figsize=(7.2, 3.2), sharey=True, layout="constrained"
        )
        for ax, (learner, slugs) in zip(
            np.atleast_1d(axes), learners.items(), strict=True
        ):
            for style, slug in zip(VARIANT_STYLES, slugs, strict=False):
                runs = list(arms[slug].values())
                t = [r["t"] for r in runs[0]["series"]]
                risk = np.array(
                    [
                        [value(r["prospective_risk"]) for r in run["series"]]
                        for run in runs
                    ]
                )
                label = slug.split("-", 1)[1]
                if runs[0]["default"]:
                    label += " (default)"
                ax.plot(
                    t,
                    risk.mean(axis=0),
                    color=SINGLE_FAMILY_COLOR,
                    linestyle=style,
                    label=label,
                )
            ax.axhline(bayes, label=_draw.BAYES_LABEL, **_draw.BAYES_STYLE)
            ax.axhline(chance, label=_draw.CHANCE_LABEL, **_draw.CHANCE_STYLE)
            ax.set_xlabel("Time t")
            _draw.set_title(ax, learner, loc="left")
            ax.legend(loc="upper right", frameon=False)
        np.atleast_1d(axes)[0].set_ylabel("Prospective risk")
    return fig


def main() -> None:
    """Print the comparisons and draw the figure.

    The first argument is the result file, and the second the figure's
    folder. With no arguments, they are the committed file and the docs'
    figures. A result file given alone gets its figure beside it.
    """
    default = DOCS / "results" / f"{NAME}.json"
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    if len(sys.argv) > 2:
        out = Path(sys.argv[2])
    else:
        out = DOCS / "figures" if path == default else path.parent
    result = read_result(path)
    print(table(analyze(result)))
    n = len({run["seed"] for run in result["runs"]})
    print(
        save_svg(figure(result), out / f"{NAME}-risk.svg"),
        f"Mean over {n} seeds.",
    )


if __name__ == "__main__":
    main()

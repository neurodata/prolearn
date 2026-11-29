"""Draw the figures of the binary-stream experiments from their result files.

Writes SVGs under ``docs/experiments/figures/``. Run from the repo root after
``run_binary.py``:

    uv run --extra plot python experiments/draw_binary.py

The result files also hold runs at a learning rate of 0.01, which ran once
to choose the rate. The figures draw the runs at the chosen rate, 0.1, and
name each arm without its rate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from prolearn.plotting import plot_paired_differences, plot_risk, save_svg
from prolearn.results import read_result

DOCS = Path(__file__).resolve().parents[1] / "docs" / "experiments"
SETTINGS = ("bernoulli", "alternating-bernoulli")
CHOSEN_RATE = 0.1


def at_rate(result: dict[str, Any], rate: float) -> dict[str, Any]:
    """The setting's file with only the runs at one rate, named without it."""
    suffix = f", rate {rate}"
    runs = [
        {**run, "algorithm": run["algorithm"].removesuffix(suffix)}
        for run in result["runs"]
        if run["learning_rate"] == rate
    ]
    return {**result, "runs": runs}


def main() -> None:
    """Draw each setting's figures."""
    figures = DOCS / "figures"
    for setting in SETTINGS:
        result = read_result(DOCS / "results" / f"{setting}.json")
        chosen = at_rate(result, CHOSEN_RATE)
        drawn = {
            "risk": plot_risk(chosen),
            "flops": plot_risk(chosen, against="train_flops"),
            "paired": plot_paired_differences(chosen),
        }
        for name, (figure, caption) in drawn.items():
            print(save_svg(figure, figures / f"{setting}-{name}.svg"), caption)


if __name__ == "__main__":
    main()

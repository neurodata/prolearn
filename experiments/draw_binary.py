"""Draw the figures of the binary-stream experiments from their result files.

Writes SVGs under ``docs/experiments/figures/``. Run from the repo root after
``run_binary.py``:

    uv run --extra plot python experiments/draw_binary.py

The runs at the chosen learning rate get risk over time, risk against
training FLOPs and the paired differences. The runs at the other rate get
risk over time, to compare.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from prolearn.plotting import plot_paired_differences, plot_risk, save_svg
from prolearn.results import read_result

DOCS = Path(__file__).resolve().parents[1] / "docs" / "experiments"
SETTINGS = ("bernoulli", "alternating-bernoulli")
CHOSEN_RATE = 0.1
OTHER_RATE = 0.01


def at_rate(result: dict[str, Any], rate: float) -> dict[str, Any]:
    """The setting's file with only the runs at one learning rate."""
    runs = [run for run in result["runs"] if run["learning_rate"] == rate]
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
            f"risk-rate{OTHER_RATE}": plot_risk(at_rate(result, OTHER_RATE)),
        }
        for name, (figure, caption) in drawn.items():
            print(save_svg(figure, figures / f"{setting}-{name}.svg"), caption)


if __name__ == "__main__":
    main()

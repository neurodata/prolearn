"""Draw the figures of the binary-stream experiments from their result files.

Writes SVGs under ``docs/experiments/figures/``. Run from the repo root after
``run_binary.py``:

    uv run --extra plot python experiments/draw_binary.py
"""

from __future__ import annotations

from pathlib import Path

from prolearn.plotting import plot_paired_differences, plot_risk, save_svg
from prolearn.results import read_result

DOCS = Path(__file__).resolve().parents[1] / "docs" / "experiments"
SETTINGS = ("bernoulli", "alternating-bernoulli")


def main() -> None:
    """Draw each setting's figures."""
    figures = DOCS / "figures"
    for setting in SETTINGS:
        result = read_result(DOCS / "results" / f"{setting}.json")
        drawn = {
            "risk": plot_risk(result),
            "flops": plot_risk(result, against="train_flops"),
            "paired": plot_paired_differences(result),
        }
        for name, (figure, caption) in drawn.items():
            print(save_svg(figure, figures / f"{setting}-{name}.svg"), caption)


if __name__ == "__main__":
    main()

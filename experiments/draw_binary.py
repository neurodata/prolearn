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
    """Draw risk over time and over FLOPs, and the paired differences."""
    for setting in SETTINGS:
        result = read_result(DOCS / "results" / f"{setting}.json")
        figure, caption = plot_risk(result)
        print(save_svg(figure, DOCS / "figures" / f"{setting}-risk.svg"), caption)
        figure, caption = plot_risk(result, against="train_flops")
        print(save_svg(figure, DOCS / "figures" / f"{setting}-flops.svg"), caption)
        figure, caption = plot_paired_differences(result)
        print(save_svg(figure, DOCS / "figures" / f"{setting}-paired.svg"), caption)


if __name__ == "__main__":
    main()

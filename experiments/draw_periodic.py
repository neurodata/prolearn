"""Draw the figures of the periodic-task experiment from its result file.

Writes SVGs under ``docs/experiments/figures/``. Run from the repo root after
``run_periodic.py``:

    uv run --extra plot python experiments/draw_periodic.py
"""

from __future__ import annotations

from pathlib import Path

from prolearn.plotting import plot_paired_differences, plot_risk, save_svg
from prolearn.results import read_result

DOCS = Path(__file__).resolve().parents[1] / "docs" / "experiments"
SETTING = "periodic"


def main() -> None:
    """Draw the setting's figures, without the instantaneous panel at 3 seeds."""
    result = read_result(DOCS / "results" / f"{SETTING}.json")
    drawn = {
        "risk": plot_risk(result, instantaneous=False),
        "flops": plot_risk(result, against="train_flops"),
        "paired": plot_paired_differences(result),
    }
    for name, (figure, caption) in drawn.items():
        print(save_svg(figure, DOCS / "figures" / f"{SETTING}-{name}.svg"), caption)


if __name__ == "__main__":
    main()

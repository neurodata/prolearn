"""A fake pretrained forecaster, used only in tests of ForecasterModel.

Its forecast at each step ahead is the known input's first column, or the
history's mean label where the input is missing. It counts one FLOP per
forecast step.
"""

from __future__ import annotations

import json
import sys

from prolearn_worker import claim_stdout, serve

claim_stdout()

import numpy as np  # noqa: E402
from prolearn_worker.forecast import ForecasterModel  # noqa: E402


class EchoForecaster(ForecasterModel):
    """Forecast the input ahead, or the mean label where it is missing."""

    def forecast(
        self, y: np.ndarray, X: np.ndarray, futures: list[np.ndarray]
    ) -> tuple[list[np.ndarray], float]:
        """Echo each future's first input column."""
        out = [np.where(np.isnan(f[:, 0]), y.mean(), f[:, 0]) for f in futures]
        return out, float(sum(len(f) for f in futures))


if __name__ == "__main__":
    serve(EchoForecaster(**json.loads(sys.argv[1])))

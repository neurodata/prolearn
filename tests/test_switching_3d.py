"""The regression page's rotatable figure shows the package's own stream."""

from __future__ import annotations

import json
import re

import numpy as np
from _helpers import ROOT
from run_settings import SETTINGS

from prolearn.datasets import make_periodic_regression


def test_the_samples_are_the_generators() -> None:
    """The page's samples are the stream its comment names."""
    page = (ROOT / "docs" / "_static" / "switching-3d.html").read_text()
    found = re.search(r'id="samples">(.*?)</script>', page, re.DOTALL)
    assert found
    drawn = np.array(json.loads(found[1]))
    # The page draws its sheets and tells the tasks apart by these constants.
    constants = re.search(r"SLOPE = ([\d.]+), PERIOD = (\d+), STEPS = (\d+);", page)
    assert constants
    slope, period, steps = float(constants[1]), int(constants[2]), int(constants[3])
    params = SETTINGS["periodic-regression"]["params"]
    assert (slope, period) == (params["slope"], params["period"])
    X, y, t = make_periodic_regression(
        steps, period, slope, samples_per_step=4, random_state=0
    )
    np.testing.assert_allclose(drawn, np.column_stack([t, X[:, 0], y]), atol=0.0051)

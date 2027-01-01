"""The regression page's rotatable figure shows the package's own stream."""

from __future__ import annotations

import json
import re

import numpy as np
from _helpers import ROOT

from prolearn.datasets import make_periodic_regression


def test_the_samples_are_the_generators() -> None:
    """The page's samples are the stream its comment names."""
    page = (ROOT / "docs" / "_static" / "switching-3d.html").read_text()
    found = re.search(r'id="samples">(.*?)</script>', page, re.DOTALL)
    assert found
    drawn = np.array(json.loads(found[1]))
    X, y, t = make_periodic_regression(
        40, 10, 0.6514, samples_per_step=4, random_state=0
    )
    np.testing.assert_allclose(drawn, np.column_stack([t, X[:, 0], y]), atol=0.0051)

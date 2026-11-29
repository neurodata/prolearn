"""Tests for the weights over future offsets."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from prolearn.weights import UniformWeights


@given(st.integers(1, 10_000))
def test_uniform_weights(horizon: int) -> None:
    """Uniform weights are equal, one per offset, and sum to 1."""
    w = UniformWeights(horizon).to_array()
    assert w.shape == (horizon,)
    assert np.all(w == w[0])
    assert w.sum() == pytest.approx(1)


@pytest.mark.parametrize("horizon", [0, -1, 2.5, True])
def test_invalid_horizon(horizon: object) -> None:
    """The horizon must be a positive integer."""
    with pytest.raises(ValueError, match="horizon"):
        UniformWeights(horizon)  # type: ignore[arg-type]


def test_repr() -> None:
    """The repr shows the horizon."""
    assert repr(UniformWeights(5)) == "UniformWeights(horizon=5)"

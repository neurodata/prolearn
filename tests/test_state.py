"""Tests for saving and loading a learner's state."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from prolearn._state import load_state, save_state
from prolearn.preprocessing import SinusoidalTimeFeatures
from prolearn.prospective import ProspectiveClassifier


class Plain:
    """A learner without torch state."""

    coef_: np.ndarray
    _rng: np.random.Generator
    _network: object

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale


def test_only_learned_attributes_are_saved(tmp_path: Path) -> None:
    """Attributes named as learned are saved, and parameters are not."""
    learner = Plain(scale=2.0)
    learner.coef_ = np.arange(3.0)
    learner._rng = np.random.default_rng(0)
    learner._rng.random()
    save_state(learner, tmp_path)
    loaded = Plain(scale=5.0)
    load_state(loaded, tmp_path)
    assert loaded.scale == 5.0
    assert np.array_equal(loaded.coef_, learner.coef_)
    assert loaded._rng.random() == learner._rng.random()


def test_torch_state_needs_a_rebuild(tmp_path: Path) -> None:
    """Saved torch state cannot load without a way to build its modules."""
    torch = pytest.importorskip("torch")
    learner = Plain()
    learner._network = torch.nn.Linear(2, 1)
    save_state(learner, tmp_path, ("_network",))
    with pytest.raises(ValueError, match="nothing rebuilds it"):
        load_state(Plain(), tmp_path)


def test_a_wrapper_saves_only_after_partial_fit(tmp_path: Path) -> None:
    """ProspectiveClassifier saves the state partial_fit builds."""
    learner = ProspectiveClassifier(object(), SinusoidalTimeFeatures())
    with pytest.raises(RuntimeError, match="call it first"):
        learner.save(tmp_path)

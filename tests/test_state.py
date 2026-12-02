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
    loaded = Plain(scale=2.0)
    load_state(loaded, tmp_path)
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


def test_a_learner_made_with_other_parameters_is_refused(tmp_path: Path) -> None:
    """Loading into a learner made with other parameters, which would
    continue the run as another learner, is refused, and names them. Learned
    attributes of a parameter object, which a learner may fit in place, do
    not count."""
    learner = Plain(scale=2.0)
    learner.coef_ = np.zeros(1)
    save_state(learner, tmp_path)
    with pytest.raises(ValueError, match="other parameters: scale"):
        load_state(Plain(scale=3.0), tmp_path)
    features = SinusoidalTimeFeatures()
    fitted = Plain(scale=features)  # type: ignore[arg-type]
    fitted.scale.fit([1, 2, 3])  # type: ignore[attr-defined]
    save_state(fitted, tmp_path / "fitted")
    load_state(Plain(scale=SinusoidalTimeFeatures()), tmp_path / "fitted")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="other parameters: scale"):
        load_state(
            Plain(scale=SinusoidalTimeFeatures(n_features=4)),  # type: ignore[arg-type]
            tmp_path / "fitted",
        )


def test_a_wrapper_refuses_other_time_features(tmp_path: Path) -> None:
    """ProspectiveClassifier refuses to load into one with other time
    features, which would compute other features for the resumed run."""
    pytest.importorskip("torch")
    from prolearn.nn import TorchMLPClassifier

    learner = ProspectiveClassifier(
        TorchMLPClassifier(random_state=0), SinusoidalTimeFeatures()
    )
    learner.partial_fit(np.zeros((2, 1)), [0, 1], t=[1, 2], classes=[0, 1])
    learner.save(tmp_path)
    other = ProspectiveClassifier(
        TorchMLPClassifier(random_state=0), SinusoidalTimeFeatures(n_features=4)
    )
    with pytest.raises(ValueError, match="time_features"):
        other.load(tmp_path)


def test_a_loaded_learner_keeps_this_machines_device(tmp_path: Path) -> None:
    """The device a learner runs on is the one this machine picks, not the
    one it was saved on, so a run saved on a GPU resumes on the CPU."""
    pytest.importorskip("torch")
    import pickle

    from prolearn.nn import TorchTransformerClassifier
    from prolearn.weights import UniformWeights

    def make() -> TorchTransformerClassifier:
        return TorchTransformerClassifier(
            d_model=8, nhead=2, num_layers=1, dim_feedforward=8, context_length=4,
            n_queries=2, weights=UniformWeights(2), early_stopping=False,
            random_state=0, device="cpu",
        )  # fmt: skip

    learner = make()
    learner.partial_fit(np.zeros((4, 1)), [0, 1, 0, 1], t=[1, 2, 3, 4], classes=[0, 1])
    learner.save(tmp_path)
    state_file = tmp_path / "state.pkl"
    saved = pickle.loads(state_file.read_bytes())
    saved["learned"]["_device"] = "cuda"  # as if saved on a GPU
    state_file.write_bytes(pickle.dumps(saved))
    loaded = make().load(tmp_path)
    assert loaded._device == "cpu"
    assert np.array_equal(
        loaded.predict(np.zeros((2, 1)), t=[5, 6]),
        learner.predict(np.zeros((2, 1)), t=[5, 6]),
    )

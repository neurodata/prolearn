"""Save a learner's learned state to a folder, and load it into a new one.

A learner's learned state is its attributes whose names start or end with an
underscore, as scikit-learn names them. The parameters it was made with are
not saved: ``load`` takes a learner made with the same ones. Torch modules
and optimizers are saved by their ``state_dict``, in ``torch.pt``, and read
back with ``weights_only=True``, so no torch object is pickled whole. Every
other learned attribute, such as arrays, counts and the NumPy generator, is
pickled in ``state.pkl``. Load only folders you saved: unpickling runs code.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

STATE_NAME = "state.pkl"
"""The pickled attributes."""

TORCH_NAME = "torch.pt"
"""The ``state_dict`` of each torch module and optimizer."""


def _learned(learner: Any, skip: Iterable[str]) -> dict[str, Any]:
    """The learned attributes of ``learner``, without those in ``skip``."""
    state = learner.__getstate__()
    skipped = set(skip)
    return {
        name: value
        for name, value in state.items()
        if (name.startswith("_") or name.endswith("_")) and name not in skipped
    }


def save_state(learner: Any, path: str | Path, torch_names: Iterable[str] = ()) -> None:
    """Save ``learner``'s learned state in the folder ``path``.

    Parameters
    ----------
    learner : object
        The learner.
    path : str or Path
        The folder. It is created if missing.
    torch_names : iterable of str, default=()
        The attributes that hold a torch module or optimizer, or a list of
        them. They are saved by ``state_dict``.
    """
    folder = Path(path)
    folder.mkdir(parents=True, exist_ok=True)
    names = [name for name in torch_names if hasattr(learner, name)]
    with open(folder / STATE_NAME, "wb") as file:
        pickle.dump(_learned(learner, names), file)
    if names:
        torch = _torch()
        saved: dict[str, Any] = {}
        for name in names:
            value = getattr(learner, name)
            if isinstance(value, list):
                saved[name] = [item.state_dict() for item in value]
            else:
                saved[name] = value.state_dict()
        torch.save(saved, folder / TORCH_NAME)


def load_state(
    learner: Any,
    path: str | Path,
    rebuild: Callable[[dict[str, Any]], None] | None = None,
    device: Callable[[], str] | None = None,
) -> None:
    """Load the state that :func:`save_state` saved into ``learner``.

    Parameters
    ----------
    learner : object
        A learner made with the same parameters as the one saved.
    path : str or Path
        The folder.
    rebuild : callable, optional
        Called with the saved attributes, when torch state was saved, to
        build the modules and optimizers with the saved shapes before their
        state is loaded.
    device : callable, optional
        Returns the device to load torch state onto, after ``rebuild``. By
        default, the CPU.
    """
    folder = Path(path)
    with open(folder / STATE_NAME, "rb") as file:
        state = pickle.load(file)
    stored = folder / TORCH_NAME
    if stored.exists():
        if rebuild is None:
            raise ValueError(f"{folder} holds torch state, but nothing rebuilds it")
        rebuild(state)
        torch = _torch()
        where = device() if device is not None else "cpu"
        saved = torch.load(stored, map_location=where, weights_only=True)
        for name, value in saved.items():
            target = getattr(learner, name)
            if isinstance(value, list):
                for item, item_state in zip(target, value, strict=True):
                    item.load_state_dict(item_state)
            else:
                target.load_state_dict(value)
    vars(learner).update(state)


def _torch() -> Any:
    import torch

    return torch

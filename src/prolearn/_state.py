"""Save a learner's learned state to a folder, and load it into a new one.

A learner's learned state is its attributes whose names start or end with an
underscore, as scikit-learn names them. The parameters it was made with are
not loaded: ``load`` takes a learner made with the same ones, and refuses one
made with others, which would continue the run as another learner. Torch modules
and optimizers are saved by their ``state_dict``, in ``torch.pt``, and read
back with ``weights_only=True``, so no torch object is pickled whole. Every
other learned attribute, such as arrays, counts and the NumPy generator, is
pickled in ``state.pkl``. Load only folders you saved: unpickling runs code.
"""

from __future__ import annotations

import importlib
import pickle
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

STATE_NAME = "state.pkl"
"""The pickled attributes."""

TORCH_NAME = "torch.pt"
"""The ``state_dict`` of each torch module and optimizer."""


def _is_learned(name: str) -> bool:
    """Whether an attribute is learned or private: its name starts or ends
    with an underscore."""
    return name.startswith("_") or name.endswith("_")


def describe(value: Any) -> Any:
    """A plain description of a parameter, to compare two learners' by.

    Numbers, strings and ``None`` stand for themselves, sequences and dicts
    are described item by item, arrays by their values, and other objects by
    their class name and their parameters, the attributes neither learned
    nor private. The class's module is left out,
    since a class defined in a script is ``__main__``'s when it runs.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [describe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): describe(item) for key, item in value.items()}
    if hasattr(value, "tolist"):
        return ["array", value.tolist()]
    if hasattr(value, "__dict__"):
        # Only an object's own parameters: a learner may fit one in place,
        # as the Transformer does its time features.
        own = {
            name: item
            for name, item in vars(value).items()
            if not _is_learned(name)
        }
        return {"class": type(value).__qualname__, **describe(own)}
    return ["object", type(value).__qualname__]


def params(learner: Any) -> dict[str, Any]:
    """The description of ``learner``'s parameters: the attributes that are
    neither learned nor private."""
    return {
        name: describe(value)
        for name, value in vars(learner).items()
        if not _is_learned(name)
    }


def check_params(learner: Any, saved: dict[str, Any], folder: Path) -> None:
    """Refuse to load into a learner whose parameters differ from the saved."""
    now = params(learner)
    differ = sorted(name for name in saved.keys() | now.keys()
                    if saved.get(name) != now.get(name))  # fmt: skip
    if differ:
        raise ValueError(
            f"{folder} was saved by a {type(learner).__name__} made with other "
            f"parameters: {', '.join(differ)}"
        )


def _learned(learner: Any, skip: Iterable[str]) -> dict[str, Any]:
    """The learned attributes of ``learner``, without those in ``skip``."""
    state = learner.__getstate__()
    skipped = set(skip)
    return {
        name: value
        for name, value in state.items()
        if _is_learned(name) and name not in skipped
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
    saved_state = {"params": params(learner), "learned": _learned(learner, names)}
    with open(folder / STATE_NAME, "wb") as file:
        pickle.dump(saved_state, file)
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
    keep: Iterable[str] = (),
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
    keep : iterable of str, default=()
        Learned attributes that ``rebuild`` sets for this machine, such as
        the device, and that the saved ones do not replace.

    Raises
    ------
    ValueError
        If ``learner`` was made with other parameters than the saved one.
    """
    folder = Path(path)
    with open(folder / STATE_NAME, "rb") as file:
        saved_state = pickle.load(file)
    check_params(learner, saved_state["params"], folder)
    kept = set(keep)
    state = {k: v for k, v in saved_state["learned"].items() if k not in kept}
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
    return importlib.import_module("torch")

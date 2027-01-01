"""The checks and the held-out split that the learners share.

Every learner with early stopping trains on its training loss, the
cross-entropy, and scores its held-out samples by the validation loss
chosen by its ``validation_loss`` parameter. The names follow
``sklearn.metrics``: ``"zero_one_loss"`` and ``"log_loss"``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

VALIDATION_LOSSES = ("zero_one_loss", "log_loss")

# The least probability the log loss reads, as scikit-learn's log_loss
# clips: a sample's log loss is at most -log(_EPS), about 34.5.
_EPS = 1e-15


def check_finite(array: NDArray[Any], name: str) -> None:
    """Refuse NaN or infinity in ``array``, as scikit-learn's estimators do.

    The online learners call it every step, so it reads the array once when
    the array is finite.

    Parameters
    ----------
    array : ndarray
        The values to check. An empty array passes.
    name : str
        The argument's name, for the message.

    Raises
    ------
    ValueError
        If a value is NaN or infinite.
    """
    if not np.isfinite(array).all():
        kind = "NaN" if np.isnan(array).any() else "infinity"
        raise ValueError(f"{name} contains {kind}")


def check_validation_loss(validation_loss: Any) -> str:
    """Return ``validation_loss``, or refuse a name it does not know.

    Parameters
    ----------
    validation_loss : str
        ``"zero_one_loss"`` or ``"log_loss"``.

    Returns
    -------
    str
        The name, checked.
    """
    if validation_loss not in VALIDATION_LOSSES:
        raise ValueError(
            "validation_loss must be 'zero_one_loss' or 'log_loss', "
            f"not {validation_loss!r}"
        )
    return str(validation_loss)


def validation_losses(
    log_proba: NDArray[np.float64],
    column: NDArray[np.int64],
    validation_loss: str,
) -> NDArray[np.float64]:
    """Each held-out sample's validation loss.

    Parameters
    ----------
    log_proba : ndarray of shape (n_samples, n_classes)
        Each sample's log probability of each class. Entries may be
        ``-inf``.
    column : ndarray of shape (n_samples,)
        The column of each sample's label in ``log_proba``, or -1 for a
        label the model never saw, which has probability 0.
    validation_loss : {"zero_one_loss", "log_loss"}
        ``"zero_one_loss"`` is 1 where the most probable class, the first on
        ties, is not the label, and 0 where it is. ``"log_loss"`` is the
        negative log probability of the label, with the probability clipped
        below at 1e-15 as scikit-learn's ``log_loss`` clips.

    Returns
    -------
    ndarray of shape (n_samples,)
        Each sample's loss, as float64.
    """
    log_proba = np.asarray(log_proba, dtype=np.float64)
    column = np.asarray(column, dtype=np.int64)
    name = check_validation_loss(validation_loss)
    if name == "zero_one_loss":
        return (np.argmax(log_proba, axis=1) != column).astype(np.float64)
    rows = np.arange(column.size)
    label = np.where(column >= 0, log_proba[rows, np.maximum(column, 0)], -np.inf)
    return -np.maximum(label, np.log(_EPS))


def check_early_stopping(
    early_stopping: Any,
    validation_fraction: float,
    validation_loss: Any = None,
    refit: Any = True,
) -> str | None:
    """The early-stopping rule, or None, checking its settings.

    ``True`` means ``"prospective"``, and ``False`` or None means no early
    stopping. The other settings are checked only with a rule. A regressor has
    no ``validation_loss`` to check, and leaves it None.
    """
    rule = early_stopping
    if rule is True:
        rule = "prospective"
    if rule is False or rule is None:
        return None
    if rule not in ("prospective", "classical"):
        raise ValueError(
            "early_stopping must be False, True, 'prospective' or "
            f"'classical', not {rule!r}"
        )
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must lie strictly between 0 and 1")
    if validation_loss is not None:
        check_validation_loss(validation_loss)
    if not isinstance(refit, bool):
        raise ValueError(f"refit must be True or False, not {refit!r}")
    return str(rule)


def check_batch_fit(
    n_samples: int, y: Any, classes: Any, steps: Any
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    """Check a batch fit's ``y``, ``classes`` and ``steps``.

    Returns the labels, the sorted unique classes, by default those in ``y``,
    and each sample's step, by default its row.
    """
    labels = np.asarray(y)
    if labels.shape != (n_samples,):
        raise ValueError("y must have one label per row of X")
    if classes is None:
        if labels.size == 0:
            raise ValueError("classes must be given when y is empty")
        classes = labels
    return labels, np.unique(classes), check_steps(n_samples, steps)


def check_steps(n_samples: int, steps: Any) -> NDArray[Any]:
    """Each sample's step, its row by default. Refuses ones not finite or decreasing."""
    order = np.arange(n_samples) if steps is None else np.asarray(steps)
    if order.shape != (n_samples,):
        raise ValueError("steps must have one step per row of X")
    check_finite(order, "steps")
    # Compared directly, since differences of unsigned integers wrap.
    if np.any(order[1:] < order[:-1]):
        raise ValueError("steps must never decrease")
    return order


def hold_out(
    order: NDArray[Any],
    validation_fraction: float,
    rule: str,
    rng: np.random.Generator | None = None,
) -> NDArray[np.bool_] | None:
    """Which samples a fit or an online update holds out, as whole steps.

    ``"prospective"`` holds out the latest steps, ``"classical"`` steps drawn
    from ``rng``. Returns None when the share leaves no step to hold out or
    none to train on.
    """
    distinct = np.unique(order)
    r = math.ceil(validation_fraction * distinct.size)
    if r == 0 or distinct.size - r < 1:
        return None
    if rule == "prospective":
        return order >= distinct[-r]
    assert rng is not None
    return np.isin(order, rng.choice(distinct, size=r, replace=False))


def step_means(steps: NDArray[Any], losses: NDArray[np.float64]) -> NDArray[Any]:
    """Each distinct step's mean loss, in the order of the sorted steps."""
    _, position = np.unique(steps, return_inverse=True)
    return np.bincount(position, weights=losses) / np.bincount(position)


def label_index(classes: NDArray[Any], labels: NDArray[Any]) -> NDArray[np.int64]:
    """Each label's index in the sorted ``classes``, refusing unknown labels."""
    index = np.searchsorted(classes, labels)
    if np.any(index >= classes.size) or np.any(
        classes[np.minimum(index, classes.size - 1)] != labels
    ):
        raise ValueError("y has a label outside classes_")
    return index.astype(np.int64)

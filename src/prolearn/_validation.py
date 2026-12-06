"""The validation loss that early stopping scores on held-out samples.

Every learner with early stopping trains on its training loss, the
cross-entropy, and scores its held-out samples by the validation loss
chosen by its ``validation_loss`` parameter. The names follow
``sklearn.metrics``: ``"zero_one_loss"`` and ``"log_loss"``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

VALIDATION_LOSSES = ("zero_one_loss", "log_loss")

# The least probability the log loss reads, as scikit-learn's log_loss
# clips: a sample's log loss is at most -log(_EPS), about 34.5.
_EPS = 1e-15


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

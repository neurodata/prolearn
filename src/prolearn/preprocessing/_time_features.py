"""Sinusoidal time features."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


class SinusoidalTimeFeatures:
    r"""Map each step :math:`t` to sines and cosines of it.

    With :math:`J` frequencies :math:`\omega_1, \ldots, \omega_J`, the
    features of :math:`t` are
    :math:`(\sin \omega_1 t, \ldots, \sin \omega_J t, \cos \omega_1 t, \ldots,
    \cos \omega_J t)`, so ``n_features`` is :math:`2J`. The harmonic
    frequencies are :math:`\omega_j = \pi / j`, so frequency :math:`j` has
    period :math:`2j` steps. Every feature lies in :math:`[-1, 1]`.

    Parameters
    ----------
    frequencies : {"harmonic"}, default="harmonic"
        The set of frequencies.
    n_features : int, default=50
        The number of features, an even number at least 2.

    Attributes
    ----------
    frequencies_ : ndarray of shape (n_features // 2,)
        The frequencies :math:`\omega_j`, set by :meth:`fit`.

    Notes
    -----
    The features depend on :math:`t` alone, so :meth:`fit` learns nothing
    from the data.
    """

    def __init__(self, frequencies: str = "harmonic", n_features: int = 50) -> None:
        self.frequencies = frequencies
        self.n_features = n_features

    def fit(self, t: ArrayLike | None = None) -> SinusoidalTimeFeatures:
        """Set the frequencies.

        Parameters
        ----------
        t : array-like of shape (n_samples,), optional
            Ignored, and accepted for the transformer interface.

        Returns
        -------
        SinusoidalTimeFeatures
            This transformer.
        """
        if self.frequencies != "harmonic":
            raise ValueError(
                f"frequencies must be 'harmonic', not {self.frequencies!r}"
            )
        n = self.n_features
        if isinstance(n, bool) or not isinstance(n, int) or n < 2 or n % 2:
            raise ValueError(f"n_features must be an even integer >= 2, not {n!r}")
        self.frequencies_ = np.pi / np.arange(1, n // 2 + 1)
        return self

    def transform(self, t: ArrayLike) -> NDArray[np.float64]:
        """Compute the features of each step.

        Parameters
        ----------
        t : array-like of shape (n_samples,)
            The steps.

        Returns
        -------
        ndarray of shape (n_samples, n_features)
            The sines, then the cosines.
        """
        if not hasattr(self, "frequencies_"):
            self.fit()
        steps = np.asarray(t, dtype=np.float64)
        if steps.ndim != 1:
            raise ValueError("t must be one-dimensional")
        angles = np.outer(steps, self.frequencies_)
        return np.hstack([np.sin(angles), np.cos(angles)])

    def fit_transform(self, t: ArrayLike) -> NDArray[np.float64]:
        """Fit, then transform.

        Parameters
        ----------
        t : array-like of shape (n_samples,)
            The steps.

        Returns
        -------
        ndarray of shape (n_samples, n_features)
            The sines, then the cosines.
        """
        return self.fit(t).transform(t)

    def __repr__(self) -> str:
        """Show the parameters."""
        params: dict[str, Any] = {
            "frequencies": self.frequencies,
            "n_features": self.n_features,
        }
        inner = ", ".join(f"{key}={value!r}" for key, value in params.items())
        return f"SinusoidalTimeFeatures({inner})"

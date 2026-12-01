"""Sinusoidal and polynomial time features."""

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


class PolynomialTimeFeatures:
    r"""Map each step :math:`t` to polynomials of it, on a window.

    A window :math:`(a, b)` scales the step to
    :math:`\tilde t = 2 (t - a) / (b - a) - 1`, so the window maps to
    :math:`[-1, 1]`, and steps outside it map outside. The features of
    :math:`t` are :math:`(P_1(\tilde t), \ldots, P_D(\tilde t))`, with
    :math:`D` the ``degree``: the powers :math:`P_k(\tilde t) = \tilde t^k`,
    or the Legendre polynomials of degree :math:`k`, which are orthogonal on
    :math:`[-1, 1]`. There is no constant feature, so ``n_features`` is
    :math:`D`. Unlike sines and cosines, polynomials keep rising or falling
    past the steps they were fit on, so a model can extend a trend.

    Parameters
    ----------
    basis : {"monomial", "legendre"}, default="monomial"
        The polynomials.
    degree : int, default=4
        The highest degree :math:`D`, at least 1.
    window : tuple of (float, float) or None, default=None
        The window :math:`(a, b)`, with :math:`a < b`. ``None`` takes it from
        the steps :meth:`fit` sees, their least and greatest, which is
        min-max scaling. A pair fixes it, so :meth:`fit` learns nothing.

    Attributes
    ----------
    window_ : tuple of (float, float)
        The window used, set by :meth:`fit`.
    n_features : int
        The number of features, equal to ``degree``.

    Notes
    -----
    With ``window=None``, refitting on later steps changes the features of a
    fixed step. :class:`prolearn.prospective.ProspectiveClassifier` refits a
    copy at each :meth:`~prolearn.prospective.ProspectiveClassifier.fit`, and
    its ``partial_fit`` cannot fit one, so this case is batch only.
    """

    def __init__(
        self,
        basis: str = "monomial",
        degree: int = 4,
        window: tuple[float, float] | None = None,
    ) -> None:
        self.basis = basis
        self.degree = degree
        self.window = window

    @property
    def n_features(self) -> int:
        """The number of features, equal to ``degree``."""
        return self.degree

    def _check(self) -> None:
        if self.basis not in ("monomial", "legendre"):
            raise ValueError(
                f"basis must be 'monomial' or 'legendre', not {self.basis!r}"
            )
        d = self.degree
        if isinstance(d, bool) or not isinstance(d, int) or d < 1:
            raise ValueError(f"degree must be an integer >= 1, not {d!r}")

    def fit(self, t: ArrayLike | None = None) -> PolynomialTimeFeatures:
        """Set the window.

        Parameters
        ----------
        t : array-like of shape (n_samples,), optional
            The steps. Required when ``window`` is ``None``, and ignored
            otherwise. With ``window=None`` and no steps, there is no window,
            and :meth:`transform` takes only empty steps until a later fit.

        Returns
        -------
        PolynomialTimeFeatures
            This transformer.
        """
        self._check()
        if self.window is not None:
            a, b = (float(edge) for edge in self.window)
            if not (np.isfinite(a) and np.isfinite(b) and a < b):
                raise ValueError(
                    f"window must be finite with start < stop, not {self.window!r}"
                )
        else:
            if t is None:
                raise ValueError("window=None needs the steps t to fit on")
            steps = _steps(t)
            if steps.size == 0:
                # Before any data there is no window, as for a model with no
                # samples to fit.
                self.__dict__.pop("window_", None)
                return self
            a, b = float(steps.min()), float(steps.max())
            if a == b:
                raise ValueError(f"every step is {a:g}, so the window has width 0")
        self.window_ = (a, b)
        return self

    def transform(self, t: ArrayLike) -> NDArray[np.float64]:
        r"""Compute the features of each step.

        Parameters
        ----------
        t : array-like of shape (n_samples,)
            The steps.

        Returns
        -------
        ndarray of shape (n_samples, degree)
            :math:`P_1(\tilde t)` through :math:`P_D(\tilde t)`.
        """
        steps = _steps(t)
        if steps.size == 0:
            return np.empty((0, self.degree))
        if not hasattr(self, "window_"):
            if self.window is None:
                raise RuntimeError(
                    "window=None takes the window from the steps, so call fit "
                    "before transform"
                )
            self.fit()
        a, b = self.window_
        scaled = 2.0 * (steps - a) / (b - a) - 1.0
        if self.basis == "legendre":
            columns = np.polynomial.legendre.legvander(scaled, self.degree)
        else:
            columns = np.polynomial.polynomial.polyvander(scaled, self.degree)
        return np.asarray(columns[:, 1:], dtype=np.float64)

    def fit_transform(self, t: ArrayLike) -> NDArray[np.float64]:
        r"""Fit, then transform.

        Parameters
        ----------
        t : array-like of shape (n_samples,)
            The steps.

        Returns
        -------
        ndarray of shape (n_samples, degree)
            :math:`P_1(\tilde t)` through :math:`P_D(\tilde t)`.
        """
        return self.fit(t).transform(t)

    def __repr__(self) -> str:
        """Show the parameters."""
        return (
            f"PolynomialTimeFeatures(basis={self.basis!r}, degree={self.degree!r}, "
            f"window={self.window!r})"
        )


def _steps(t: ArrayLike) -> NDArray[np.float64]:
    steps = np.asarray(t, dtype=np.float64)
    if steps.ndim != 1:
        raise ValueError("t must be one-dimensional")
    return steps

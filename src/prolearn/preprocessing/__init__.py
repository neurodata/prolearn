"""Features of time.

A prospective learner reads the time of each sample as an input. The classes
here turn a step :math:`t` into a vector :math:`\\phi(t)`, in the style of a
scikit-learn transformer.
"""

from prolearn.preprocessing._time_features import (
    PolynomialTimeFeatures,
    SinusoidalTimeFeatures,
)

__all__ = ["PolynomialTimeFeatures", "SinusoidalTimeFeatures"]

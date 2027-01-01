"""Read and set a learner's parameters, as scikit-learn does.

With :class:`ParamsMixin`, ``sklearn.base.clone`` copies a learner. The mixin
stands in for ``sklearn.base.BaseEstimator``, which would make importing any
learner import scikit-learn. The package imports scikit-learn only inside the
functions that use it.
"""

from __future__ import annotations

import inspect
from typing import Any, Self


class ParamsMixin:
    """Gives a class ``get_params`` and ``set_params``.

    The parameters are the arguments of ``__init__``, which must store each
    one unchanged in an attribute of the same name.
    """

    @classmethod
    def _get_param_names(cls) -> list[str]:
        signature = inspect.signature(cls.__init__)
        return sorted(
            p.name
            for p in signature.parameters.values()
            if p.name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        )

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return the parameters, as scikit-learn does.

        Parameters
        ----------
        deep : bool, default=True
            Whether to add the parameters of each parameter that has
            ``get_params`` itself, named ``<parameter>__<its parameter>``,
            such as ``estimator__max_iter``.

        Returns
        -------
        dict
            Each parameter's name and value.
        """
        params = {name: getattr(self, name) for name in self._get_param_names()}
        if deep:
            for name, value in list(params.items()):
                if hasattr(value, "get_params") and not isinstance(value, type):
                    for inner, inner_value in value.get_params().items():
                        params[f"{name}__{inner}"] = inner_value
        return params

    def set_params(self, **params: Any) -> Self:
        """Set parameters, as scikit-learn does.

        An unknown name of this object's own is refused before any parameter
        is set. A nested name is checked by the parameter it belongs to, after
        this object's own are set, so a refused one leaves those changed.

        Parameters
        ----------
        **params
            The parameters to set. ``<parameter>__<its parameter>`` sets a
            parameter of a parameter, after any given for the whole one.

        Returns
        -------
        object
            This object.
        """
        valid = self._get_param_names()
        nested: dict[str, dict[str, Any]] = {}
        own: dict[str, Any] = {}
        for key, value in params.items():
            name, separator, inner = key.partition("__")
            if name not in valid:
                raise ValueError(
                    f"invalid parameter {name!r} for {type(self).__name__}: "
                    f"its parameters are {', '.join(valid)}"
                )
            if separator:
                nested.setdefault(name, {})[inner] = value
            else:
                own[name] = value
        for name, value in own.items():
            setattr(self, name, value)
        for name, inner_params in nested.items():
            target = getattr(self, name)
            if not hasattr(target, "set_params"):
                raise ValueError(
                    f"invalid parameter {name}__{next(iter(inner_params))!s} for "
                    f"{type(self).__name__}: {name} is {target!r}, which has no "
                    "set_params"
                )
            target.set_params(**inner_params)
        return self

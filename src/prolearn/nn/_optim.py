"""The single optimizers the torch learners name by ``solver``."""

from __future__ import annotations

from typing import Any

MOMENTUM = 0.9
"""The SGD momentum."""

NESTEROV = True
"""Whether SGD uses Nesterov momentum."""

WEIGHT_DECAY = 1e-5
"""The MLP's weight decay, which the Transformer's single solvers share (#281)."""


def make_optimizer(
    torch: Any,
    solver: str,
    params: Any,
    *,
    lr: float,
    weight_decay: float,
    momentum: float = MOMENTUM,
    nesterov: bool = NESTEROV,
    **adamw: Any,
) -> Any:
    """The SGD, AdamW or Adagrad optimizer that ``solver`` names.

    ``adamw`` passes more arguments to ``AdamW``, such as ``betas`` and ``eps``.
    """
    if solver == "sgd":
        return torch.optim.SGD(
            params,
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
        )
    if solver == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, **adamw)
    if solver == "adagrad":
        return torch.optim.Adagrad(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"solver must be 'sgd', 'adamw' or 'adagrad', not {solver!r}")

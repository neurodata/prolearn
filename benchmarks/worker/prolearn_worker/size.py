"""The size of a torch network: its weights, and the bytes prediction reads.

prolearn's own nets count theirs the same way, in ``prolearn.nn._size``.
"""

from __future__ import annotations

from typing import Any


def network_size(network: Any) -> tuple[int, int]:
    """Count a network's weights and its ``state_dict``'s bytes.

    Parameters
    ----------
    network : torch.nn.Module
        The network.

    Returns
    -------
    parameters : int
        The weights, ``sum(p.numel())`` over the parameters.
    model_bytes : int
        The bytes of the tensors in the network's ``state_dict``, at their
        stored precision, each storage counted once. Optimizer state is not
        in it.
    """
    parameters = sum(p.numel() for p in network.parameters())
    storages = {}
    for tensor in network.state_dict().values():
        storage = tensor.untyped_storage()
        storages[storage.data_ptr()] = storage.nbytes()
    return int(parameters), int(sum(storages.values()))

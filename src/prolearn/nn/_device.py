"""The device rule the torch networks share."""

from __future__ import annotations

from typing import Any


def cuda_available(torch: Any) -> bool:
    """Whether torch finds CUDA. Tests replace it to hide or fake a GPU."""
    return bool(torch.cuda.is_available())


def mps_available(torch: Any) -> bool:
    """Whether torch finds MPS. Tests replace it to hide or fake a GPU."""
    return bool(torch.backends.mps.is_available())


def resolve_device(torch: Any, device: str) -> str:
    """The torch device ``device`` names: with ``"auto"``, CUDA, then MPS,
    then the CPU."""
    if device == "auto":
        if cuda_available(torch):
            return "cuda"
        if mps_available(torch):
            return "mps"
        return "cpu"
    try:
        return str(torch.device(device))
    except RuntimeError as error:
        raise ValueError(
            f"device must be 'auto' or a torch device, not {device!r}"
        ) from error


class DeviceMixin:
    """Gives a torch learner ``device_``, the device its network runs on."""

    _device: str

    @property
    def device_(self) -> str:
        """The device the network runs on, set when the network is set up."""
        try:
            return self._device
        except AttributeError:
            raise AttributeError("device_ is set by fit or partial_fit") from None

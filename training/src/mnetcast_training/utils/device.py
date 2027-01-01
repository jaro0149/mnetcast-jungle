# Copyright (c) 2026 Jaroslav Tóth
"""Where the network runs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mnetcast_training.settings import DeviceName


class DeviceError(ValueError):
    """The device that the settings ask for cannot be used."""


def choose_device(name: DeviceName) -> torch.device:
    """Find the device that the settings ask for.

    Args:
        name: the setting; ``auto`` takes the GPU if there is one that CUDA can use.

    Returns:
        The device, to move the network and its inputs to.

    Raises:
        DeviceError: if the settings insist on CUDA and it cannot be used.

    """
    available = torch.cuda.is_available()
    if name == "cuda" and not available:
        message = "The device is set to cuda, but PyTorch finds no usable GPU; use auto or cpu, or check the driver"
        raise DeviceError(message)
    return torch.device("cuda" if available and name != "cpu" else "cpu")


def describe_device(device: torch.device) -> str:
    """Name a device for the user.

    Returns:
        Its type, and which GPU it is.

    """
    return f"{device.type} ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else device.type

# Copyright (c) 2026 Jaroslav Tóth
"""Tests of the choice of the device."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from mnetcast_training.utils.device import choose_device, describe_device

if TYPE_CHECKING:
    from mnetcast_training.settings import DeviceName


@pytest.mark.parametrize(
    ("name", "gpu", "expected"),
    [
        ("auto", True, "cuda"),
        ("auto", False, "cpu"),
        ("cpu", True, "cpu"),
        ("cpu", False, "cpu"),
        ("cuda", True, "cuda"),
    ],
)
def test_the_setting_and_the_machine_decide(
    monkeypatch: pytest.MonkeyPatch, name: DeviceName, expected: str, *, gpu: bool
) -> None:
    """Take the GPU if there is one, unless the settings say otherwise."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpu)

    assert choose_device(name) == torch.device(expected)


def test_a_missing_gpu_is_an_error_if_it_was_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not train slowly on the CPU without saying so."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(ValueError, match="no usable GPU"):
        choose_device("cuda")


def test_a_device_is_named_for_the_user(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tell which GPU it is."""

    def name(_: torch.device) -> str:
        return "RTX"

    monkeypatch.setattr(torch.cuda, "get_device_name", name)
    assert describe_device(torch.device("cuda")) == "cuda (RTX)"
    assert describe_device(torch.device("cpu")) == "cpu"

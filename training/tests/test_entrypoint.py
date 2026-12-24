# Copyright (c) 2026 Jaroslav Tóth
"""Tests for the training package entry point."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mnetcast_training.cli import main

if TYPE_CHECKING:
    import pytest


def test_prints_placeholder_message(capsys: pytest.CaptureFixture[str]) -> None:
    """Ensure the placeholder message is printed."""
    main()

    assert capsys.readouterr().out == "Hello from training!\n"

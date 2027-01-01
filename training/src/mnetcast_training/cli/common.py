# Copyright (c) 2026 Jaroslav Tóth
"""What several commands need: the settings, and errors that say what to do."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from mnetcast_training.settings import load_settings
from mnetcast_training.simulator import SimulatorUnavailableError

if TYPE_CHECKING:
    from mnetcast_training.settings import Settings

_START_SIMULATOR = """
Start the simulator, from the root of the repository:
  docker build -t mnetcast-simulator simulator
  docker run --rm -d --name mnetcast-simulator -p 127.0.0.1:8080:8080 mnetcast-simulator
If it runs at another address, set MNETCAST_TRAINING_SIMULATOR__URL."""


def settings_or_exit() -> Settings:
    """Load the settings, and end the process with the reason if they are wrong.

    Returns:
        The settings.

    """
    try:
        return load_settings()
    except ValueError as error:
        sys.exit(f"The settings are wrong: {error}")


def explain(error: Exception) -> str:
    """Describe a failure to the user.

    Returns:
        The message of the error, and how to start the simulator if that is what is missing.

    """
    return f"{error}{_START_SIMULATOR}" if isinstance(error, SimulatorUnavailableError) else str(error)

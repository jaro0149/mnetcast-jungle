# Copyright (c) 2026 Jaroslav Tóth
"""The commands ``training train`` and ``training resume``."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from mnetcast_training.cli.common import explain, settings_or_exit
from mnetcast_training.cli.display import RunDisplay
from mnetcast_training.model import ModelFileError
from mnetcast_training.run import RunError, resume_run, start_run
from mnetcast_training.simulator import ScenarioSamplingError, SimulatorError
from mnetcast_training.store import StoreError
from mnetcast_training.utils.device import DeviceError

if TYPE_CHECKING:
    from collections.abc import Callable

    from mnetcast_training.run import RunOutcome


def train() -> None:
    """Start a run; progress goes to stderr."""
    settings = settings_or_exit()
    _follow(
        lambda display: start_run(settings, begin=display.begin, report=display.report, evaluated=display.evaluated)
    )


def resume(run: str | None) -> None:
    """Continue a run; progress goes to stderr."""
    settings = settings_or_exit()
    _follow(
        lambda display: resume_run(
            settings, run, begin=display.begin, report=display.report, evaluated=display.evaluated
        )
    )


def _follow(training: Callable[[RunDisplay], RunOutcome]) -> None:
    """Train, and say how the run ended and how to go on."""
    with RunDisplay() as display:
        try:
            outcome = training(display)
        except (SimulatorError, ScenarioSamplingError, StoreError, RunError, ModelFileError, DeviceError) as error:
            message = f"Training stopped: {explain(error)}"
            display.end(message)
            run = display.run
            sys.exit(message if run is None else f"{message}\n{_resume_hint(run)}")
        except KeyboardInterrupt:
            sys.exit("Training stopped before the run started")
        ending = "finished" if outcome.finished else "suspended"
        if outcome.stopped_improving:
            ending = "finished early, because it stopped improving"
        message = (
            f"Run {outcome.name} {ending}: {outcome.steps} steps, {outcome.episodes} episodes, "
            f"{outcome.updates} updates"
        )
        if best := outcome.best:
            message += (
                f"\nBest model: {best.path}, after {best.steps} steps, "
                f"with a median improvement of {best.improvement:+.2f} on validation networks"
            )
        display.end(message)
    sys.stdout.write(f"{message}\n" if outcome.finished else f"{message}\n{_resume_hint(outcome.name)}\n")


def _resume_hint(run: str) -> str:
    return f"Resume it: uv run training resume {run}"

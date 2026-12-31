# Copyright (c) 2026 Jaroslav Tóth
"""The commands ``training train`` and ``training resume``."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from rich.console import Console

from mnetcast_training.model import ModelFileError
from mnetcast_training.run import RunError, resume_run, start_run
from mnetcast_training.settings import load_settings
from mnetcast_training.simulator import ScenarioSamplingError, SimulatorError
from mnetcast_training.store import StoreError

if TYPE_CHECKING:
    from collections.abc import Callable

    from mnetcast_training.run import EpisodeReport, RunOutcome


def train() -> None:
    """Start a run; progress goes to stderr."""
    settings = load_settings()
    progress = Console(stderr=True)

    def start(begun: list[str]) -> RunOutcome:
        def begin(name: str) -> None:
            begun.append(name)
            progress.print(f"Run {name} started", soft_wrap=True)

        return start_run(settings, begin=begin, report=_episode_printer(progress))

    _follow(start)


def resume(run: str | None) -> None:
    """Continue a run; progress goes to stderr."""
    settings = load_settings()
    progress = Console(stderr=True)

    def go_on(begun: list[str]) -> RunOutcome:
        def begin(name: str, ignored: tuple[str, ...]) -> None:
            begun.append(name)
            progress.print(f"Run {name} resumed", soft_wrap=True)
            if ignored:
                progress.print(f"The run keeps its own values of: {', '.join(ignored)}", soft_wrap=True)

        return resume_run(settings, run, begin=begin, report=_episode_printer(progress))

    _follow(go_on)


def _episode_printer(progress: Console) -> Callable[[EpisodeReport], None]:
    def report(episode: EpisodeReport) -> None:
        loss = episode.loss
        shown_loss = "-" if loss is None else f"{loss:.3g}"
        progress.print(
            f"step {episode.steps}, episode {episode.episodes}, update {episode.updates}: {episode.routers} routers, "
            f"improvement {episode.improvement:+.2f}, exploration {episode.exploration_rate:.2f}, loss {shown_loss}",
            soft_wrap=True,  # One line per episode, also in a file.
        )

    return report


def _follow(training: Callable[[list[str]], RunOutcome]) -> None:
    """Train, and say how the run ended and how to go on.

    Args:
        training: adds the name of the run to the list once the run can be resumed.

    """
    begun: list[str] = []
    try:
        outcome = training(begun)
    except (SimulatorError, ScenarioSamplingError, StoreError, RunError, ModelFileError) as error:
        sys.exit("\n".join([f"Training stopped: {error}", *map(_resume_hint, begun)]))
    except KeyboardInterrupt:
        sys.exit("Training stopped before the run started")
    counts = f"{outcome.steps} steps, {outcome.episodes} episodes, {outcome.updates} updates"
    if outcome.finished:
        sys.stdout.write(f"Run {outcome.name} finished: {counts}\n")
    else:
        sys.stdout.write(f"Run {outcome.name} suspended: {counts}\n{_resume_hint(outcome.name)}\n")


def _resume_hint(run: str) -> str:
    return f"Resume it: uv run training resume {run}"

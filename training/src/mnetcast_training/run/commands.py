# Copyright (c) 2026 Jaroslav Tóth
"""Starts and resumes runs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple, cast

import torch

from mnetcast_training.device import choose_device
from mnetcast_training.engine import TrainingEngine
from mnetcast_training.run.directory import RunDirectory, RunError
from mnetcast_training.run.signals import StopSignal
from mnetcast_training.run.state import TrainingState
from mnetcast_training.run.trainer import Trainer
from mnetcast_training.store import open_store

if TYPE_CHECKING:
    from collections.abc import Callable

    from mnetcast_training.run.trainer import EpisodeReport
    from mnetcast_training.settings import Settings


class RunOutcome(NamedTuple):
    """How a run stands after this process.

    Attributes:
        name: of the run.
        finished: whether it has all its steps; otherwise it was suspended.
        steps: the actions so far.
        episodes: the episodes so far.
        updates: the updates so far.

    """

    name: str
    finished: bool
    steps: int
    episodes: int
    updates: int


def start_run(
    settings: Settings, *, begin: Callable[[str], None], report: Callable[[EpisodeReport], None]
) -> RunOutcome:
    """Train a new network until the run is finished, or suspended by Ctrl+C.

    Args:
        settings: of the run.
        begin: called with the name of the run, as soon as it can be resumed.
        report: called after every episode.

    Returns:
        How the run ended.

    """
    with StopSignal(settings.run.repeated_signal_seconds) as signal, TrainingEngine(settings) as engine:
        engine.client.check_health()  # Before a run that never did anything is left behind.
        state = _prepare(settings)
        run = RunDirectory.create(settings.paths.runs, settings)
        with run.locked():
            run.save(state)
            begin(run.name)
            return _train(run, state, engine, signal, report)


def resume_run(
    current: Settings,
    name: str | None,
    *,
    begin: Callable[[str, tuple[str, ...]], None],
    report: Callable[[EpisodeReport], None],
) -> RunOutcome:
    """Go on with a run from its latest checkpoint, with the settings it was started with.

    Args:
        current: the settings of this process, which only say where the runs are.
        name: the run, or None for the one started last.
        begin: called with the name of the run, and the settings whose current values are ignored.
        report: called after every episode.

    Returns:
        How the run ended.

    Raises:
        RunError: if there is no such run, or it is finished or still working.

    """
    run = RunDirectory.find(current.paths.runs, name)
    with run.locked():
        settings, stored = run.load()
        with StopSignal(settings.run.repeated_signal_seconds) as signal, TrainingEngine(settings) as engine:
            engine.client.check_health()
            state = _prepare(settings)
            state.load_state_dict(stored)
            if state.finished:
                message = f"Run {run.name} is finished: it has all its {settings.run.steps} steps"
                raise RunError(message)
            begin(run.name, _different(current.model_dump(mode="json"), settings.model_dump(mode="json")))
            return _train(run, state, engine, signal, report)


def _prepare(settings: Settings) -> TrainingState:
    torch.set_num_threads(settings.run.cpu_threads)
    return TrainingState(settings, open_store(settings.paths.data), choose_device(settings.device))


def _train(
    run: RunDirectory,
    state: TrainingState,
    engine: TrainingEngine,
    signal: StopSignal,
    report: Callable[[EpisodeReport], None],
) -> RunOutcome:
    trainer = Trainer(
        state,
        engine.sampler,
        open_store(state.settings.paths.data),
        run_name=run.name,
        known=engine.catalogue.entries,
    )
    trainer.run(stopped=lambda: signal.requested, save=lambda: run.save(state), report=report)
    return RunOutcome(run.name, state.finished, state.steps, state.episodes, state.updates)


def _different(current: dict[str, Any], saved: dict[str, Any], section: str = "") -> tuple[str, ...]:
    """Compare settings.

    Returns:
        The names of those with another value, such as ``model.layers``.

    """
    names: list[str] = []
    for name, value in saved.items():
        if isinstance(value, dict):
            names.extend(_different(current[name], cast("dict[str, Any]", value), f"{section}{name}."))
        elif current[name] != value:
            names.append(section + name)
    return tuple(names)

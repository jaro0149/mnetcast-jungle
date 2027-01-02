# Copyright (c) 2026 Jaroslav Tóth
"""Starts and resumes runs."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from mnetcast_training.engine import TrainingEngine
from mnetcast_training.run.directory import RunDirectory, RunError
from mnetcast_training.run.evaluation import (
    Evaluation,
    EvaluationStoppedError,
    Validator,
    add_evaluation,
    read_evaluations,
    typical_improvement,
)
from mnetcast_training.run.metrics import MetricsLog, read_metrics
from mnetcast_training.run.trainer import Trainer
from mnetcast_training.store import open_store
from mnetcast_training.utils.device import describe_device

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mnetcast_training.engine import TrainingState
    from mnetcast_training.run.metrics import EpisodeMetrics
    from mnetcast_training.run.trainer import EpisodeReport
    from mnetcast_training.settings import Settings


class RunStart(NamedTuple):
    """A run that begins to train, and can be resumed from now on.

    Attributes:
        name: of the run.
        settings: of the run.
        device: where the network is trained, in words.
        log: the file for what the command shows.
        resumed: whether it goes on from a checkpoint.
        steps: the actions so far.
        ignored: the settings whose current values differ from those of the run.

    """

    name: str
    settings: Settings
    device: str
    log: Path
    resumed: bool
    steps: int
    ignored: tuple[str, ...] = ()


class RunOutcome(NamedTuple):
    """How a run stands after this process.

    Attributes:
        name: of the run.
        finished: whether it has all its steps; otherwise it was suspended.
        steps: the actions so far.
        episodes: the episodes so far.
        updates: the updates so far.
        stopped_improving: whether it is finished because its evaluations did not get better any more.
        best: how the best network did and when, if the run was evaluated.

    """

    name: str
    finished: bool
    steps: int
    episodes: int
    updates: int
    stopped_improving: bool = False
    best: BestModel | None = None


class BestModel(NamedTuple):
    """The network of a run that had the best result on the validation networks.

    Attributes:
        path: its file, for `load_model`.
        steps: the actions that it was trained on.
        improvement: the median of what it earned per episode.

    """

    path: Path
    steps: int
    improvement: float


class RunEvaluation(NamedTuple):
    """An evaluation that the run did itself.

    Attributes:
        evaluation: the result.
        best: the best network so far, which may be this one.

    """

    evaluation: Evaluation
    best: BestModel


class RunMetrics(NamedTuple):
    """What a run has written down about its episodes and evaluations.

    Attributes:
        name: of the run.
        episodes: the oldest first.
        evaluations: the comparisons with the baselines, the oldest first.
        plots: the directory for drawings of them; it may not exist yet.

    """

    name: str
    episodes: tuple[EpisodeMetrics, ...]
    evaluations: tuple[Evaluation, ...]
    plots: Path


def start_run(
    settings: Settings,
    *,
    begin: Callable[[RunStart], None],
    report: Callable[[EpisodeReport], None],
    evaluated: Callable[[RunEvaluation], None],
) -> RunOutcome:
    """Train a new network until the run is finished, or suspended by Ctrl+C.

    Args:
        settings: of the run.
        begin: called as soon as the run can be resumed.
        report: called after every episode.
        evaluated: called after every evaluation.

    Returns:
        How the run ended.

    """
    with TrainingEngine(settings, training=True) as engine:
        # Only now, because a run that never did anything would be left behind if the engine could not start.
        run = RunDirectory.create(settings.paths.runs, settings)
        with run.locked():
            run.save(engine.state)
            begin(_start(run, engine))
            return _train(run, engine, report, evaluated)


def resume_run(
    current: Settings,
    name: str | None,
    *,
    begin: Callable[[RunStart], None],
    report: Callable[[EpisodeReport], None],
    evaluated: Callable[[RunEvaluation], None],
) -> RunOutcome:
    """Go on with a run from its latest checkpoint, with the settings it was started with.

    Args:
        current: the settings of this process, which only say where the runs are.
        name: the run, or None for the one started last.
        begin: called before the first action.
        report: called after every episode.
        evaluated: called after every evaluation.

    Returns:
        How the run ended.

    Raises:
        RunError: if there is no such run, or it is finished or still working.

    """
    run = RunDirectory.find(current.paths.runs, name)
    with run.locked():
        settings, stored = run.load()
        with TrainingEngine(settings, training=True) as engine:
            engine.state.load_state_dict(stored)
            if engine.state.finished:
                reason = "stopped improving" if engine.state.stopped_improving else "has all its steps"
                message = f"Run {run.name} is finished: it {reason}, after {engine.state.steps} of {settings.run.steps}"
                raise RunError(message)
            ignored = _different(current.model_dump(mode="json"), settings.model_dump(mode="json"))
            begin(_start(run, engine)._replace(resumed=True, ignored=ignored))
            return _train(run, engine, report, evaluated)


def load_metrics(runs: Path, name: str | None) -> RunMetrics:
    """Read the metrics of a run, which may be working at the moment.

    Args:
        runs: the directory of all runs.
        name: the run, or None for the one started last.

    Returns:
        The metrics.

    Raises:
        RunError: if there is no such run, or its metrics cannot be read.

    """
    run = RunDirectory.find(runs, name)
    try:
        return RunMetrics(run.name, read_metrics(run.metrics), read_evaluations(run.evaluations), run.plots)
    except ValueError as error:
        message = f"The metrics of run {run.name} cannot be read: {error}"
        raise RunError(message) from error


def _start(run: RunDirectory, engine: TrainingEngine) -> RunStart:
    device = describe_device(next(engine.state.network.parameters()).device)
    return RunStart(run.name, engine.settings, device, run.log, resumed=False, steps=engine.state.steps)


def _train(
    run: RunDirectory,
    engine: TrainingEngine,
    report: Callable[[EpisodeReport], None],
    evaluated: Callable[[RunEvaluation], None],
) -> RunOutcome:
    state = engine.state
    validator = Validator(engine.settings, engine.sampler)
    metrics = MetricsLog(run.metrics, state.episodes)

    def note(episode: EpisodeReport) -> None:
        metrics.add(episode)
        report(episode)

    def evaluate() -> None:
        try:
            networks = validator.evaluate(state.network, stopped=lambda: engine.stop_requested)
        except EvaluationStoppedError:
            return  # It is still due, so the resumed run begins with it.
        evaluation = Evaluation(
            time=datetime.now(tz=UTC),
            run=run.name,
            steps=state.steps,
            updates=state.updates,
            networks=networks,
            min_advantage=engine.settings.evaluation.min_advantage,
        )
        add_evaluation(run.evaluations, evaluation)
        if state.validation.note_evaluation(typical_improvement(networks), state.steps, state.updates):
            run.save_best(state)
        if best := _best(run, state):
            evaluated(RunEvaluation(evaluation, best))

    trainer = Trainer(
        state,
        engine.sampler,
        open_store(engine.settings.paths.data),
        run_name=run.name,
        known=engine.catalogue.entries,
    )
    trainer.run(stopped=lambda: engine.stop_requested, save=lambda: run.save(state), report=note, evaluate=evaluate)
    return RunOutcome(
        run.name,
        state.finished,
        state.steps,
        state.episodes,
        state.updates,
        stopped_improving=state.stopped_improving,
        best=_best(run, state),
    )


def _best(run: RunDirectory, state: TrainingState) -> BestModel | None:
    progress = state.validation
    return None if progress.best is None else BestModel(run.best, progress.best_steps, progress.best)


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

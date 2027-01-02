# Copyright (c) 2026 Jaroslav Tóth
"""Tests of training in several sessions at once."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import pytest
import torch

from mnetcast_training.engine import TrainingState
from mnetcast_training.run.trainer import EpisodeReport, Trainer
from mnetcast_training.settings import ModelSettings, load_settings
from mnetcast_training.simulator import SimulatorError
from mnetcast_training.store import open_store
from tests.unit.fake_scenarios import FakeScenarios, entry_for
from tests.unit.fake_session import CompleteSession

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mnetcast_training.simulator import Transition
    from mnetcast_training.store import DataStore, Episode
    from tests.unit.fake_session import FakeSession

pytestmark = pytest.mark.usefixtures("one_thread")

STEPS_PER_EPISODE = 3
SESSIONS = 3
STEPS = 60
WARMUP_STEPS = 20
FAILING_SEED = 8


class _FailingSession(CompleteSession):
    """Loses the simulator in the second step."""

    @override
    def step(self, action_index: int) -> Transition:
        if self.version == 1:
            message = "gone"
            raise SimulatorError(message)
        return super().step(action_index)


class _Run:
    """A trainer with everything around it."""

    def __init__(
        self,
        path: Path,
        session_for: Callable[[int], FakeSession] = lambda _: CompleteSession(),
        *,
        every_steps: int = 0,
        patience: int = 0,
    ) -> None:
        settings = load_settings()
        self.settings = settings.model_copy(
            update={
                "evaluation": settings.evaluation.model_copy(update={"every_steps": every_steps, "patience": patience}),
                "simulator": settings.simulator.model_copy(update={"parallel_sessions": SESSIONS}),
                "model": ModelSettings(hidden_size=16, layers=1, attention_heads=2, score_unit=1.0),
                "learning": settings.learning.model_copy(update={"batch_size": 2, "updates_per_step": 0.5}),
                "run": settings.run.model_copy(
                    update={
                        "steps": STEPS,
                        "steps_per_episode": STEPS_PER_EPISODE,
                        "episodes_per_session": 2,
                        "warmup_steps": WARMUP_STEPS,
                    }
                ),
            }
        )
        self.store: DataStore = open_store(path)
        self.scenarios = FakeScenarios(session_for)
        self.state = TrainingState(self.settings, self.store, torch.device("cpu"))
        self.reports: list[EpisodeReport] = []
        self.saved: list[int] = []

    def train(
        self,
        stopped: Callable[[], bool] = lambda: False,
        report: Callable[[EpisodeReport], None] | None = None,
        evaluate: Callable[[], None] = lambda: None,
    ) -> None:
        """Run a trainer to its end."""
        trainer = Trainer(self.state, self.scenarios, self.store, run_name="test", known=[entry_for(6)])
        trainer.run(
            stopped=stopped,
            save=lambda: self.saved.append(self.state.steps),
            report=report or self.reports.append,
            evaluate=evaluate,
        )

    def episodes(self) -> list[Episode]:
        """Read everything that was stored.

        Returns:
            The episodes.

        """
        return [
            self.store.episode(scenario_id, episode_id)
            for scenario_id in self.store.scenario_ids
            for episode_id in self.store.episode_ids(scenario_id)
        ]


def test_a_run_trains_until_it_has_its_steps(tmp_path: Path) -> None:
    """Count every stored step, keep the ratio of updates, and use new networks."""
    run = _Run(tmp_path)

    run.train()

    state, episodes = run.state, run.episodes()
    # Every session may finish a step, and then the one that it was just told, before the end is noticed.
    assert STEPS <= state.steps < STEPS + 2 * SESSIONS
    assert state.steps == sum(episode.info.length for episode in episodes) == len(state.buffer)
    assert state.updates == (state.steps - WARMUP_STEPS) // 2
    assert state.episodes == len(episodes) == len(run.reports) == len(state.buffer.episodes)
    assert run.saved == [state.steps]
    assert run.scenarios.open_now == 0
    assert sorted(run.scenarios.opened) == list(range(7, 7 + len(run.scenarios.opened)))
    assert run.reports[-1].steps == state.steps
    last = run.reports[-1]
    assert last.latest is not None
    assert last.speed.steps_per_second > 0
    assert all(sum(report.actions.values()) == report.length for report in run.reports)
    learned = [report.learned for report in run.reports if report.learned]
    assert learned
    assert run.reports[0].learned is None
    assert 0 <= last.speed.waiting_share <= 1
    session = CompleteSession()
    session.version = last.length
    assert last.reward == session.reward().total
    assert 0 < last.seconds_to_checkpoint <= run.settings.run.checkpoint_seconds
    assert {episode.info.policy for episode in episodes} == {"dqn"}
    assert all(episode.info.truncated for episode in episodes)
    assert {episode.info.model_version for episode in episodes} >= {"test:0"}


def test_a_stopped_run_keeps_open_episodes(tmp_path: Path) -> None:
    """Store what every session has done so far, delete the sessions, and only then save."""
    run = _Run(tmp_path)
    early, later = 10, 30

    run.train(stopped=lambda: run.state.steps >= early)

    assert early <= run.state.steps < early + 2 * SESSIONS
    assert run.state.steps == sum(episode.info.length for episode in run.episodes())
    assert run.saved == [run.state.steps]
    assert run.scenarios.open_now == 0

    run.train(stopped=lambda: run.state.steps >= later)
    assert run.state.steps == sum(episode.info.length for episode in run.episodes())
    assert run.state.updates == (run.state.steps - 20) // 2


def test_a_failure_of_the_simulator_suspends_the_run(tmp_path: Path) -> None:
    """Save the complete steps of all sessions before the error is raised."""
    run = _Run(tmp_path, lambda seed: _FailingSession() if seed == FAILING_SEED else CompleteSession())

    with pytest.raises(SimulatorError, match="gone"):
        run.train()

    assert run.state.steps == sum(episode.info.length for episode in run.episodes())
    assert 1 in {episode.info.length for episode in run.episodes()}
    assert run.saved == [run.state.steps]
    assert run.scenarios.open_now == 0


def test_another_error_deletes_the_sessions_and_saves_nothing(tmp_path: Path) -> None:
    """Do not wait forever for sessions that wait for an answer."""
    run = _Run(tmp_path)

    def fail(_: EpisodeReport) -> None:
        message = "broken"
        raise ValueError(message)

    with pytest.raises(ValueError, match="broken"):
        run.train(report=fail)

    assert not run.saved
    assert run.scenarios.open_now == 0


def test_the_run_is_evaluated_on_the_way_and_at_its_end(tmp_path: Path) -> None:
    """Write a checkpoint after each evaluation, so that it counts after a crash."""
    every = 25
    run = _Run(tmp_path, every_steps=every)
    evaluated: list[int] = []

    def evaluate() -> None:
        run.state.validation.note_evaluation(1.0, run.state.steps, run.state.updates)
        evaluated.append(run.state.steps)

    run.train(evaluate=evaluate)

    for steps, earliest in zip(evaluated, (every, 2 * every, STEPS), strict=True):
        assert earliest <= steps < earliest + 2 * SESSIONS
    assert run.saved == [*evaluated, run.state.steps]


def test_a_run_ends_early_without_gains(tmp_path: Path) -> None:
    """Count only evaluations in a row that are not better than the best."""
    run = _Run(tmp_path, every_steps=10, patience=2)
    results = iter([1.0, 0.5, 2.0, 2.0, 1.5, 9.0])

    run.train(
        evaluate=lambda: _ignore(
            run.state.validation.note_evaluation(next(results), run.state.steps, run.state.updates)
        )
    )

    assert run.state.stopped_improving
    assert run.state.finished
    assert (run.state.validation.best, run.state.validation.without_gain) == (2.0, 2)
    assert next(results) == pytest.approx(9.0)


def test_a_failed_evaluation_suspends_the_run(tmp_path: Path) -> None:
    """Keep what was learned, and evaluate again when the run goes on."""
    run = _Run(tmp_path, every_steps=25)

    def fail() -> None:
        message = "gone"
        raise SimulatorError(message)

    with pytest.raises(SimulatorError, match="gone"):
        run.train(evaluate=fail)

    assert run.saved == [run.state.steps]
    assert run.state.evaluation_due
    assert run.scenarios.open_now == 0


def _ignore(_: object) -> None:
    pass


def test_checkpoints_are_written_on_the_way(tmp_path: Path) -> None:
    """Save again whenever the time is over."""
    run = _Run(tmp_path)
    run.state.settings = run.settings.model_copy(
        update={"run": run.settings.run.model_copy(update={"checkpoint_seconds": 1e-9})}
    )

    run.train()

    assert len(run.saved) > STEPS / SESSIONS / 2
    assert run.saved == sorted(run.saved)

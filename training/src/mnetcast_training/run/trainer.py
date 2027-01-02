# Copyright (c) 2026 Jaroslav Tóth
"""Lets the network act in several sessions at once, and trains it with what happens there.

One thread per session carries out the actions. The thread that calls `Trainer.run` does everything with the network: it
answers the sessions that wait for an action together, and then runs the updates that are due for the actions so far. So
the sessions wait when the updates take longer, which keeps the ratio of updates to actions.
"""

from __future__ import annotations

import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from queue import Empty, SimpleQueue
from statistics import fmean
from typing import TYPE_CHECKING, NamedTuple

import torch

from mnetcast_training.graph import GraphBuilder, ModelInput
from mnetcast_training.rl import UpdateResult, improvement
from mnetcast_training.run.schedules import exploration_rate, largest_network
from mnetcast_training.run.speed import SpeedMeter
from mnetcast_training.simulator import ScenarioSamplingError, SimulatorError, next_seed
from mnetcast_training.store import EpisodeRecorder, StaticNetwork

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from concurrent.futures import Future

    from mnetcast_training.engine import TrainingState
    from mnetcast_training.run.speed import Speed
    from mnetcast_training.simulator import CatalogueEntry, NetworkSession, ScenarioProvider
    from mnetcast_training.store import DataStore

_POLICY = "dqn"


class EpisodeReport(NamedTuple):
    """How the run stood when an episode was stored.

    Attributes:
        steps: the actions so far.
        episodes: the episodes so far, with this one.
        updates: the updates so far.
        routers: the size of the episode's network.
        length: the actions of the episode.
        reward: of the state at its end.
        improvement: what its actions earned together.
        actions: how many of them were of each type.
        exploration_rate: the current share of random actions.
        latest: the latest update since the run was started or resumed, if there was one.
        learned: the mean of the updates since the episode before, if there were any.
        speed: of the last while.
        seconds_to_checkpoint: until the next one is due.

    """

    steps: int
    episodes: int
    updates: int
    routers: int
    length: int
    reward: float
    improvement: float
    actions: dict[str, int]
    exploration_rate: float
    latest: UpdateResult | None
    learned: UpdateResult | None
    speed: Speed
    seconds_to_checkpoint: float


class _Question(NamedTuple):
    """A session waits for an action; None as the answer ends its episode and the session."""

    state: ModelInput
    answer: SimpleQueue[int | None]


class _StepDone(NamedTuple):
    """An action was carried out."""


class _EpisodeStored(NamedTuple):
    scenario_id: str
    episode_id: str
    routers: int
    length: int
    reward: float
    improvement: float
    actions: dict[str, int]


class _SessionOver(NamedTuple):
    """The session is deleted, or could not be opened."""

    result: Future[None]


type _Event = _StepDone | _EpisodeStored | _SessionOver


class Trainer:
    """Trains until the run has all its steps, or something asks it to stop."""

    def __init__(
        self,
        state: TrainingState,
        scenarios: ScenarioProvider,
        store: DataStore,
        *,
        run_name: str,
        known: Iterable[CatalogueEntry],
    ) -> None:
        """Prepare to go on from a state.

        Args:
            state: what is trained.
            scenarios: where the networks come from.
            store: where the episodes go; the state reads them from it.
            run_name: names the model in the stored episodes.
            known: the networks sampled before; the seeds of new ones follow theirs.

        """
        self._state = state
        self._settings = state.settings
        self._scenarios = scenarios
        self._store = store
        self._run_name = run_name
        self._next_seed = next_seed(known)
        self._messages: SimpleQueue[_Question | _Event] = SimpleQueue()
        self._waiting: list[_Question] = []
        self._events: deque[_Event] = deque()
        self._open_sessions = 0
        self._due_updates = 0
        self._failure: Exception | None = None
        self._latest: UpdateResult | None = None
        self._unreported: list[UpdateResult] = []
        self._speed = SpeedMeter(self._settings.run.speed_seconds, state.steps, state.updates)
        self._saved = time.monotonic()

    def run(
        self,
        *,
        stopped: Callable[[], bool],
        save: Callable[[], None],
        report: Callable[[EpisodeReport], None],
        evaluate: Callable[[], None],
    ) -> None:
        """Train; afterwards all sessions are deleted and the state is saved.

        When it stops early, every session finishes its current step, and its episode is stored as far as it went. A
        failure of the simulator does the same before it is raised. After any other error, nothing is saved.

        Args:
            stopped: whether to stop early.
            save: writes a checkpoint; called from time to time and at the end.
            report: called after every episode.
            evaluate: called when an evaluation is due, and followed by a checkpoint; the open sessions wait for it.

        """
        with ThreadPoolExecutor(max_workers=self._settings.simulator.parallel_sessions) as workers:
            try:
                self._train(workers, stopped, save, report, evaluate)
            finally:
                self._close_sessions()  # Before the executor waits for its threads.
        self._note_events(report)
        self._update()
        save()
        if self._failure is not None:
            raise self._failure

    def _train(
        self,
        workers: ThreadPoolExecutor,
        stopped: Callable[[], bool],
        save: Callable[[], None],
        report: Callable[[EpisodeReport], None],
        evaluate: Callable[[], None],
    ) -> None:
        while not (stopped() or self._state.finished or self._failure):
            while self._open_sessions < self._settings.simulator.parallel_sessions:
                self._open_session(workers)
            self._receive()
            self._note_events(report)
            self._answer()
            self._update()
            evaluated = self._evaluate(evaluate)
            if evaluated or not self._seconds_to_checkpoint():
                save()
                self._saved = time.monotonic()

    def _evaluate(self, evaluate: Callable[[], None]) -> bool:
        """Evaluate the network if it is time to.

        Returns:
            Whether it was; a failure of the simulator ends the run like one during training.

        """
        if not self._state.evaluation_due:
            return False
        try:
            with self._speed.leaving_out():
                evaluate()
        except (SimulatorError, ScenarioSamplingError) as error:
            self._failure = error
        return not self._state.evaluation_due

    def _seconds_to_checkpoint(self) -> float:
        return max(0.0, self._saved + self._settings.run.checkpoint_seconds - time.monotonic())

    def _open_session(self, workers: ThreadPoolExecutor) -> None:
        ceiling = largest_network(self._settings.curriculum, self._settings.scenarios, self._state.steps)
        session = workers.submit(self._act, self._next_seed, ceiling)
        self._next_seed += 1
        self._open_sessions += 1
        session.add_done_callback(lambda result: self._messages.put(_SessionOver(result)))

    def _receive(self) -> None:
        """Wait for a message, and take those that are there too."""
        with self._speed.waiting():
            messages = [self._messages.get()]
        with suppress(Empty):
            while True:
                messages.append(self._messages.get_nowait())
        for message in messages:
            if isinstance(message, _Question):
                self._waiting.append(message)
            else:
                self._events.append(message)

    def _answer(self) -> None:
        rate = exploration_rate(self._settings.exploration, self._state.steps)
        actions = self._state.agent.choose([question.state for question in self._waiting], rate)
        for question, action in zip(self._waiting, actions, strict=True):
            question.answer.put(action)
        self._waiting.clear()

    def _update(self) -> None:
        while self._due_updates:
            result = self._state.update()
            self._latest = result
            self._unreported.append(result)
            self._due_updates -= 1

    def _note_events(self, report: Callable[[EpisodeReport], None]) -> None:
        while self._events:
            self._note(self._events.popleft(), report)

    def _note(self, message: _Event, report: Callable[[EpisodeReport], None]) -> None:
        """Count what happened in a session."""
        state = self._state
        if isinstance(message, _StepDone):
            self._due_updates += state.count_step()
        elif isinstance(message, _EpisodeStored):
            state.add_episode(message.scenario_id, message.episode_id)
            report(
                EpisodeReport(
                    steps=state.steps,
                    episodes=state.episodes,
                    updates=state.updates,
                    routers=message.routers,
                    length=message.length,
                    reward=message.reward,
                    improvement=message.improvement,
                    actions=message.actions,
                    exploration_rate=exploration_rate(self._settings.exploration, state.steps),
                    latest=self._latest,
                    learned=self._learned(),
                    speed=self._speed.measure(state.steps, state.updates),
                    seconds_to_checkpoint=self._seconds_to_checkpoint(),
                )
            )
        else:
            self._open_sessions -= 1
            error = message.result.exception()
            if isinstance(error, (SimulatorError, ScenarioSamplingError)):
                self._failure = self._failure or error
            elif error is not None:
                raise error

    def _learned(self) -> UpdateResult | None:
        if not self._unreported:
            return None
        mean = UpdateResult(*(fmean(values) for values in zip(*self._unreported, strict=True)))
        self._unreported.clear()
        return mean

    def _close_sessions(self) -> None:
        """End every episode after its current step, and wait until the sessions are deleted.

        What happens in the meantime is only kept: counting it could fail, and leave the other sessions without an
        answer.
        """
        while True:
            for question in self._waiting:
                question.answer.put(None)
            self._waiting.clear()
            if self._open_sessions == sum(isinstance(event, _SessionOver) for event in self._events):
                return
            self._receive()

    def _act(self, seed: int, max_routers: int) -> None:
        """Play the episodes of one session, in a thread of its own."""
        with self._scenarios.open(seed, max_routers=max_routers) as sampled:
            session = sampled.session
            scenario_id = self._store.add_scenario(sampled.entry.request, session)
            builder = GraphBuilder(StaticNetwork.of(session))
            for _ in range(self._settings.run.episodes_per_session):
                session.reset()
                if not self._play(session, scenario_id, builder):
                    return

    def _play(self, session: NetworkSession, scenario_id: str, builder: GraphBuilder) -> bool:
        """Play and store one episode.

        Returns:
            Whether the session may go on with another one.

        """
        model_version = f"{self._run_name}:{self._state.updates}"  # When the episode began; it learns on the way.
        recorder = EpisodeRecorder(session)
        reward = session.reward()
        earned = 0.0
        types: Counter[str] = Counter()
        answer: SimpleQueue[int | None] = SimpleQueue()
        try:
            while recorder.length < self._settings.run.steps_per_episode:
                graph = builder.from_observation(recorder.observation)
                allowed = builder.actions_in(graph, torch.tensor(recorder.mask.mask))
                self._messages.put(_Question(ModelInput(graph, allowed), answer))
                action = answer.get()
                if action is None:
                    return False
                following = recorder.step(action).reward
                self._messages.put(_StepDone())
                earned += improvement(reward, following)
                types[session.actions.actions[action].type] += 1
                reward = following
            return True
        finally:
            if recorder.length:
                # Truncated even at its full length, because the policy could have gone on.
                episode = recorder.episode(
                    policy=_POLICY, seed=self._settings.run.seed, truncated=True, model_version=model_version
                )
                episode_id = self._store.add_episode(scenario_id, episode)
                self._messages.put(
                    _EpisodeStored(
                        scenario_id,
                        episode_id,
                        session.info.routers,
                        recorder.length,
                        reward.total,
                        earned,
                        dict(types),
                    )
                )

# Copyright (c) 2026 Jaroslav Tóth
"""Tests of filling the data store with episodes of the baseline policies."""

from __future__ import annotations

from contextlib import contextmanager
from threading import Lock
from typing import TYPE_CHECKING, override

import pytest

from mnetcast_training.collection import CollectedNetwork, collect_episodes, next_seed
from mnetcast_training.settings import load_settings
from mnetcast_training.simulator import (
    ActionMask,
    CatalogueEntry,
    CatalogueStatus,
    SampledScenario,
    ScenarioProvider,
    ScenarioSplit,
    SessionInfo,
    SimulatorError,
)
from mnetcast_training.store import open_store
from tests.unit.fake_session import ACTIONS, WEIGHTS, FakeSession, request_with

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from mnetcast_training.settings import Settings
    from mnetcast_training.simulator import Transition

NETWORKS = 5
STEPS = 3
FIRST_SEED = 7


class _Session(FakeSession):
    """Also can be reset, and tries actions."""

    info = SessionInfo.model_construct(routers=3)

    @override
    def mask(self) -> ActionMask:
        return ActionMask(size=len(ACTIONS), mask=(True,) * len(ACTIONS))

    def reset(self) -> None:
        """Go back to the start."""
        self.version = 0

    def try_action(self, action_index: int) -> Transition:
        """Find that every action makes things worse.

        Returns:
            The state after the next one.

        """
        trial = FakeSession(self.weights)
        trial.version = self.version
        return trial.step(action_index)


class _FailingSession(_Session):
    """Loses the simulator in the middle of the second episode."""

    steps = 0

    @override
    def step(self, action_index: int) -> Transition:
        self.steps += 1
        if self.steps > STEPS + 1:
            message = "gone"
            raise SimulatorError(message)
        return super().step(action_index)


class _Scenarios(ScenarioProvider):
    def __init__(self, failing_seed: int | None = None) -> None:
        self.failing_seed = failing_seed
        self.opened: list[int] = []
        self.open_now = 0
        self._lock = Lock()

    @override
    @contextmanager
    def open(
        self, seed: int, split: ScenarioSplit = ScenarioSplit.TRAINING, *, max_routers: int | None = None
    ) -> Generator[SampledScenario]:
        with self._lock:
            self.opened.append(seed)
            self.open_now += 1
        session = _FailingSession() if seed == self.failing_seed else _Session()
        try:
            yield SampledScenario(_entry(seed, split), session.network_session)
        finally:
            with self._lock:
                self.open_now -= 1


def _entry(seed: int, split: ScenarioSplit = ScenarioSplit.TRAINING) -> CatalogueEntry:
    return CatalogueEntry(
        request_id=str(seed),
        target_routers=3,
        split=split,
        seed=seed,
        attempt=0,
        request=request_with(WEIGHTS, seed=seed),
        status=CatalogueStatus.ACCEPTED,
        actual_routers=3,
    )


def _settings(networks: int = NETWORKS, parallel: int = 3) -> Settings:
    settings = load_settings()
    collection = settings.collection.model_copy(
        update={"networks": networks, "steps_per_episode": STEPS, "greedy_tries": 2}
    )
    simulator = settings.simulator.model_copy(update={"parallel_sessions": parallel})
    return settings.model_copy(update={"collection": collection, "simulator": simulator})


def test_every_policy_acts_on_every_network(tmp_path: Path) -> None:
    """Store one episode per policy, each from the initial state, and report in the order of the seeds."""
    store = open_store(tmp_path)
    scenarios = _Scenarios()
    reported: list[CollectedNetwork] = []

    collected = collect_episodes(scenarios, store, _settings(), first_seed=FIRST_SEED, report=reported.append)

    assert [network.seed for network in collected] == list(range(FIRST_SEED, FIRST_SEED + NETWORKS))
    assert tuple(reported) == collected
    assert set(store.scenario_ids) == {network.scenario_id for network in collected}
    for network in collected:
        episodes = [
            store.episode(network.scenario_id, episode_id) for episode_id in store.episode_ids(network.scenario_id)
        ]
        assert [episode.info.policy for episode in episodes] == ["noop", "random", "greedy"] == [*network.improvements]
        for episode in episodes:
            assert (episode.info.length, episode.info.seed, episode.info.truncated) == (STEPS, network.seed, True)
            assert episode.metrics.select(["lost_viewers"])[:, 0].tolist() == list(range(STEPS + 1))
    assert scenarios.open_now == 0


def test_failure_keeps_complete_episodes_and_closes_every_session(tmp_path: Path) -> None:
    """Pass the error on, and do not start the remaining networks."""
    store = open_store(tmp_path)
    scenarios = _Scenarios(failing_seed=0)

    with pytest.raises(SimulatorError, match="gone"):
        collect_episodes(scenarios, store, _settings(networks=1000, parallel=1), first_seed=0)

    (first, *_) = store.scenario_ids
    lengths = {len(store.episode_ids(scenario_id)) for scenario_id in store.scenario_ids}
    assert first
    assert 1 in lengths, "the failed network keeps its first episode"
    assert scenarios.open_now == 0
    assert len(scenarios.opened) < NETWORKS


def test_interruption_ends_the_networks_in_work(tmp_path: Path) -> None:
    """Close the sessions before the interruption reaches the caller."""
    scenarios = _Scenarios()

    def interrupt(_: CollectedNetwork) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        collect_episodes(scenarios, open_store(tmp_path), _settings(networks=1000), first_seed=0, report=interrupt)

    assert scenarios.open_now == 0
    assert len(scenarios.opened) < NETWORKS * 4


def test_next_run_continues_with_new_seeds() -> None:
    """Ignore the seeds of other splits, and start at 0."""
    assert next_seed([]) == 0
    assert next_seed([_entry(-5)]) == 0
    known = [_entry(FIRST_SEED - 1), _entry(2), _entry(90, ScenarioSplit.TEST)]
    assert next_seed(known) == FIRST_SEED

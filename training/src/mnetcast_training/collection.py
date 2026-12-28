# Copyright (c) 2026 Jaroslav Tóth
"""Fills the data store with episodes of the baseline policies."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event
from typing import TYPE_CHECKING

from mnetcast_training.rl import baseline_policies, improvement
from mnetcast_training.simulator import ScenarioSplit
from mnetcast_training.store import EpisodeRecorder

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from mnetcast_training.rl import Policy
    from mnetcast_training.settings import Settings
    from mnetcast_training.simulator import CatalogueEntry, NetworkSession, ScenarioProvider
    from mnetcast_training.store import DataStore, Episode


@dataclass(frozen=True)
class CollectedNetwork:
    """A stored scenario with one episode of each policy.

    Attributes:
        seed: the scenario's seed.
        scenario_id: its id in the store.
        routers: the network's size.
        improvements: by policy, what the actions of its episode earned together.

    """

    seed: int
    scenario_id: str
    routers: int
    improvements: dict[str, float]


class _StoppedError(Exception):
    """The collection ends early, so an unfinished episode is given up."""


def next_seed(entries: Iterable[CatalogueEntry]) -> int:
    """Continue after the training scenarios that are known already.

    Returns:
        The first seed that was not used, at least 0.

    """
    used = [entry.seed for entry in entries if entry.split == ScenarioSplit.TRAINING]
    return max([-1, *used]) + 1


def collect_episodes(
    scenarios: ScenarioProvider,
    store: DataStore,
    settings: Settings,
    *,
    first_seed: int,
    report: Callable[[CollectedNetwork], None] = lambda _: None,
) -> tuple[CollectedNetwork, ...]:
    """Let every baseline policy act on new training networks, several of them at the same time.

    Each policy starts from the initial state of the same network, so their results can be compared. If a call fails or
    the caller is interrupted, the networks in work end after their current step; complete episodes stay stored.

    Args:
        scenarios: where the networks come from.
        store: where the episodes go.
        settings: how many networks and steps, and how many sessions at the same time.
        first_seed: the seed of the first network; the others follow.
        report: called with each network, in the order of the seeds.

    Returns:
        The networks, in the order of the seeds.

    """
    stopped = Event()
    collection = settings.collection

    def collect(seed: int) -> CollectedNetwork:
        _check(stopped)
        with scenarios.open(seed) as sampled:
            session = sampled.session
            scenario_id = store.add_scenario(sampled.entry.request, session)
            improvements: dict[str, float] = {}
            for policy in baseline_policies(seed, greedy_tries=collection.greedy_tries):
                session.reset()
                episode, improvements[policy.name] = _run(session, policy, seed, collection.steps_per_episode, stopped)
                store.add_episode(scenario_id, episode)
            return CollectedNetwork(seed, scenario_id, session.info.routers, improvements)

    collected: list[CollectedNetwork] = []
    parallel = settings.simulator.parallel_sessions
    seeds = range(first_seed, first_seed + collection.networks)
    with ThreadPoolExecutor(max_workers=parallel) as workers:
        try:
            for network in workers.map(collect, seeds, buffersize=parallel):
                collected.append(network)
                report(network)
        finally:
            stopped.set()  # Before the executor waits for its threads.
    return tuple(collected)


def _run(session: NetworkSession, policy: Policy, seed: int, steps: int, stopped: Event) -> tuple[Episode, float]:
    """Record an episode from the initial state.

    Returns:
        The episode, and what its actions earned together.

    """
    recorder = EpisodeRecorder(session)
    reward = session.reward()
    earned = 0.0
    for _ in range(steps):
        _check(stopped)
        following = recorder.step(policy.choose(session, recorder.observation, recorder.mask)).reward
        earned += improvement(reward, following)
        reward = following
    return recorder.episode(policy=policy.name, seed=seed, truncated=True), earned


def _check(stopped: Event) -> None:
    if stopped.is_set():
        raise _StoppedError

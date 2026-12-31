# Copyright (c) 2026 Jaroslav Tóth
"""A data store in memory, and random episodes to put into it."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import numpy as np

from mnetcast_training.settings import RewardSettings
from mnetcast_training.store import DataStore, Episode, EpisodeInfo, ScenarioInfo, StoredScenario, Table
from tests.unit.fake_session import WEIGHTS, request_with

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mnetcast_training.simulator import CreateSessionRequest, FeatureTable, NetworkSession
    from tests.unit.random_network import RandomNetwork

TERMS = tuple(RewardSettings.model_fields)
EQUAL_WEIGHTS = RewardSettings.model_validate(dict.fromkeys(TERMS, 1.0))


class MemoryStore(DataStore):
    """Keeps what tests put into it."""

    def __init__(self) -> None:
        """Start empty."""
        self._scenarios: dict[str, StoredScenario] = {}
        self._episodes: dict[str, list[Episode]] = {}

    def put(self, sample: RandomNetwork, *episodes: Episode) -> list[tuple[str, str]]:
        """Store a network with episodes on it.

        Returns:
            The scenario and episode id of each episode.

        """
        scenario_id = f"scenario-{len(self._scenarios)}"
        info = ScenarioInfo(
            schema_version=0,
            scenario_id=scenario_id,
            request=request_with(WEIGHTS),
            simulator_settings={},
            routers=len(sample.network.router_names),
            links=len(sample.network.link_names),
            streams=len(sample.network.stream_names),
            actions=len(sample.network.action_type),
        )
        self._scenarios[scenario_id] = StoredScenario(info, sample.network)
        return [(scenario_id, self.add_episode(scenario_id, episode)) for episode in episodes]

    @property
    @override
    def scenario_ids(self) -> tuple[str, ...]:
        return tuple(self._scenarios)

    @override
    def episode_ids(self, scenario_id: str) -> tuple[str, ...]:
        return tuple(str(row) for row in range(len(self._episodes[scenario_id])))

    @override
    def add_scenario(self, request: CreateSessionRequest, session: NetworkSession) -> str:
        raise NotImplementedError

    @override
    def scenario(self, scenario_id: str) -> StoredScenario:
        return self._scenarios[scenario_id]

    @override
    def add_episode(self, scenario_id: str, episode: Episode) -> str:
        episodes = self._episodes.setdefault(scenario_id, [])
        episodes.append(episode)
        return str(len(episodes) - 1)

    @override
    def episode(self, scenario_id: str, episode_id: str) -> Episode:
        return self._episodes[scenario_id][int(episode_id)]


def random_episode(
    sample: RandomNetwork, actions: Sequence[int], earned: Sequence[float], *, truncated: bool = True, seed: int = 0
) -> Episode:
    """Make an episode whose states differ in their features, with every action allowed.

    Args:
        sample: the network.
        actions: the action taken in each state.
        earned: what each action earns, if all weights are 1.
        truncated: whether the episode was cut off.
        seed: decides the features.

    Returns:
        The episode.

    """
    states, count = len(actions) + 1, len(sample.network.action_type)
    seen = sample.observation
    rng = np.random.default_rng(seed)

    def table(features: FeatureTable) -> Table:
        shape = (states, features.rows, features.columns)
        return Table(features.names, rng.random(shape).astype(np.float32))

    routers, links, streams, global_ = (table(part) for part in (seen.routers, seen.links, seen.streams, seen.global_))
    penalties = np.zeros((states, len(TERMS)))
    penalties[:, TERMS.index("loss")] = 100 - np.cumsum([0, *earned])
    entries = np.array(seen.tree_entries, np.int32).reshape(-1, 2)
    overrides = np.array(seen.rpf_overrides, np.int32).reshape(-1, 3)
    return Episode(
        info=EpisodeInfo(
            schema_version=0,
            policy="test",
            model_version=None,
            seed=seed,
            length=len(actions),
            truncated=truncated,
            actions=count,
            router_features=routers.names,
            link_features=links.names,
            stream_features=streams.names,
            global_features=global_.names,
            reward_terms=TERMS,
            metrics=(),
        ),
        routers=routers,
        links=links,
        streams=streams,
        global_=Table(global_.names, global_.values[:, 0]),
        stream_sources=np.tile(np.array(seen.stream_sources, np.int32), (states, 1)),
        stream_rendezvous_points=np.tile(np.array(seen.stream_rendezvous_points, np.int32), (states, 1)),
        tree_entries=np.tile(entries, (states, 1)),
        tree_fan_out=np.tile(np.array(seen.tree_fan_out, np.int32), states),
        tree_offsets=np.arange(states + 1) * len(entries),
        rpf_overrides=np.tile(overrides, (states, 1)),
        rpf_override_offsets=np.arange(states + 1) * len(overrides),
        packed_masks=np.packbits(np.ones((states, count), np.bool_), axis=1),
        actions=np.array(actions, np.int32),
        rewards=Table(TERMS, penalties),
        metrics=Table((), np.zeros((states, 0))),
    )

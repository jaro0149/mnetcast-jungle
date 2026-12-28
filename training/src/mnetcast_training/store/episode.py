# Copyright (c) 2026 Jaroslav Tóth
"""One sequence of actions on a scenario, from its initial state, with everything seen on the way."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from pydantic import BaseModel, ConfigDict

from mnetcast_training.settings import RewardSettings
from mnetcast_training.simulator import NetworkSummary, session_reward_weights
from mnetcast_training.store.schema import SCHEMA_VERSION, Table

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from mnetcast_training.simulator import (
        ActionMask,
        FeatureTable,
        NetworkSession,
        Observation,
        Reward,
        Transition,
    )

_REWARD_TERMS = tuple(RewardSettings.model_fields)
# The rendezvous points are names; which ones are active also follows from the streams' rendezvous points.
_METRICS = tuple(name for name in NetworkSummary.model_fields if name != "active_rendezvous_points")


class EpisodeInfo(BaseModel):
    """The readable part of a stored episode.

    Attributes:
        schema_version: the version of the layout.
        policy: what chose the actions.
        model_version: which model, if the policy is one.
        seed: the seed of the policy.
        length: the number of actions.
        truncated: whether the episode was cut off, instead of ended by the policy.
        actions: the size of the action space.
        router_features: the columns of the router table.
        link_features: the columns of the link table.
        stream_features: the columns of the stream table.
        global_features: the columns of the global table.
        reward_terms: the columns of the reward table.
        metrics: the columns of the metrics table.

    """

    model_config = ConfigDict(frozen=True, protected_namespaces=())

    schema_version: int
    policy: str
    model_version: str | None
    seed: int
    length: int
    truncated: bool
    actions: int
    router_features: tuple[str, ...]
    link_features: tuple[str, ...]
    stream_features: tuple[str, ...]
    global_features: tuple[str, ...]
    reward_terms: tuple[str, ...]
    metrics: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class Episode:
    """The states of an episode and the actions between them.

    There is one state more than there are actions: action ``i`` leads from state ``i`` to state ``i + 1``. The first
    axis of every array is the state or the action, except for the tree entries and the RPF overrides, which `tree` and
    `overrides` give by state.

    Attributes:
        info: the policy, the length and the names of the columns.
        routers: the features per state and router.
        links: the features per state and link direction.
        streams: the features per state and stream.
        global_: the features per state.
        stream_sources: per state and stream, the router of its source.
        stream_rendezvous_points: per state and stream, the router of its rendezvous point, or -1.
        tree_entries: the stream and router of each tree entry, of all states one after the other.
        tree_fan_out: the fan-out of each tree entry.
        tree_offsets: where the entries of each state start, and the end of the last.
        rpf_overrides: the router, upstream and neighbor of each RPF override, of all states one after the other.
        rpf_override_offsets: where the overrides of each state start, and the end of the last.
        packed_masks: the allowed actions per state, eight in a byte; `mask` unpacks them.
        actions: the index of each action.
        rewards: the penalties per state at weight 1; the reconfiguration is that of the action leading to the state.
        metrics: the network-wide figures per state.

    """

    info: EpisodeInfo
    routers: Table
    links: Table
    streams: Table
    global_: Table
    stream_sources: NDArray[np.int32]
    stream_rendezvous_points: NDArray[np.int32]
    tree_entries: NDArray[np.int32]
    tree_fan_out: NDArray[np.int32]
    tree_offsets: NDArray[np.int64]
    rpf_overrides: NDArray[np.int32]
    rpf_override_offsets: NDArray[np.int64]
    packed_masks: NDArray[np.uint8]
    actions: NDArray[np.int32]
    rewards: Table
    metrics: Table

    def mask(self, state: int) -> NDArray[np.bool_]:
        """Read which actions are allowed in a state.

        Returns:
            One value per action.

        """
        return np.unpackbits(self.packed_masks[state], count=self.info.actions).astype(np.bool_)

    def tree(self, state: int) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
        """Read the multicast trees of a state.

        Returns:
            The stream and router of each entry, and its fan-out.

        """
        entries = slice(self.tree_offsets[state], self.tree_offsets[state + 1])
        return self.tree_entries[entries], self.tree_fan_out[entries]

    def overrides(self, state: int) -> NDArray[np.int32]:
        """Read the RPF overrides in force in a state.

        Returns:
            The router, the upstream and the neighbor of each.

        """
        return self.rpf_overrides[self.rpf_override_offsets[state] : self.rpf_override_offsets[state + 1]]

    @classmethod
    def from_arrays(cls, info: EpisodeInfo, arrays: Mapping[str, NDArray[Any]]) -> Self:
        """Restore what `arrays` gave.

        Returns:
            The episode.

        """
        return cls(
            info=info,
            routers=Table(info.router_features, arrays["routers"]),
            links=Table(info.link_features, arrays["links"]),
            streams=Table(info.stream_features, arrays["streams"]),
            global_=Table(info.global_features, arrays["global"]),
            stream_sources=arrays["stream_sources"],
            stream_rendezvous_points=arrays["stream_rendezvous_points"],
            tree_entries=arrays["tree_entries"],
            tree_fan_out=arrays["tree_fan_out"],
            tree_offsets=arrays["tree_offsets"],
            rpf_overrides=arrays["rpf_overrides"],
            rpf_override_offsets=arrays["rpf_override_offsets"],
            packed_masks=arrays["packed_masks"],
            actions=arrays["actions"],
            rewards=Table(info.reward_terms, arrays["rewards"]),
            metrics=Table(info.metrics, arrays["metrics"]),
        )

    def arrays(self) -> dict[str, NDArray[Any]]:
        """Name the arrays, to store them.

        Returns:
            The arrays by name.

        """
        return {
            "routers": self.routers.values,
            "links": self.links.values,
            "streams": self.streams.values,
            "global": self.global_.values,
            "stream_sources": self.stream_sources,
            "stream_rendezvous_points": self.stream_rendezvous_points,
            "tree_entries": self.tree_entries,
            "tree_fan_out": self.tree_fan_out,
            "tree_offsets": self.tree_offsets,
            "rpf_overrides": self.rpf_overrides,
            "rpf_override_offsets": self.rpf_override_offsets,
            "packed_masks": self.packed_masks,
            "actions": self.actions,
            "rewards": self.rewards.values,
            "metrics": self.metrics.values,
        }


@dataclass(frozen=True)
class _State:
    observation: Observation
    mask: ActionMask
    reward: Reward
    metrics: NetworkSummary


class EpisodeRecorder:
    """Carries out the actions of one episode in a session, and keeps what they led to.

    After an error, the recorder still holds the complete steps before it.
    """

    def __init__(self, session: NetworkSession) -> None:
        """Read the initial state.

        Raises:
            ValueError: if the session is not in its initial state, or its reward is calibrated, which hides the weights
                that the terms have to be divided by.

        """
        if session.version != 0:
            message = (
                f"An episode starts in the initial state, but the session is at version {session.version}; reset it"
            )
            raise ValueError(message)
        if session.calibrated:
            message = (
                "The rewards of a calibrated session cannot be stored, because its weights are not in its settings"
            )
            raise ValueError(message)
        self._session = session
        self._weights = session_reward_weights(session.settings())
        self._actions: list[int] = []
        self._states = [_State(session.observe(), session.mask(), session.reward(), session.state().summary)]

    @property
    def observation(self) -> Observation:
        """What an agent sees of the current state."""
        return self._states[-1].observation

    @property
    def mask(self) -> ActionMask:
        """Which actions are allowed in the current state."""
        return self._states[-1].mask

    @property
    def length(self) -> int:
        """The number of actions so far."""
        return len(self._actions)

    def step(self, action_index: int) -> Transition:
        """Carry out an action and read the state it leads to.

        Returns:
            What the action led to.

        """
        transition = self._session.step(action_index)
        state = _State(self._session.observe(), self._session.mask(), transition.reward, transition.metrics)
        self._states.append(state)
        self._actions.append(action_index)
        return transition

    def episode(self, *, policy: str, seed: int, truncated: bool, model_version: str | None = None) -> Episode:
        """Put the steps so far together.

        Args:
            policy: what chose the actions.
            seed: the seed of the policy.
            truncated: whether the episode was cut off, instead of ended by the policy.
            model_version: which model, if the policy is one.

        Returns:
            The episode, ready to be stored.

        Raises:
            ValueError: if there is no step.

        """
        if not self._actions:
            message = "An episode needs at least one step"
            raise ValueError(message)
        observations = [state.observation for state in self._states]
        routers = _features([observation.routers for observation in observations])
        links = _features([observation.links for observation in observations])
        streams = _features([observation.streams for observation in observations])
        global_ = _features([observation.global_ for observation in observations])
        tables = (routers, links, streams, Table(global_.names, global_.values[:, 0]))
        weights = np.array([getattr(self._weights, term) for term in _REWARD_TERMS])
        rewards = np.array([[getattr(state.reward, term) for term in _REWARD_TERMS] for state in self._states])
        info = EpisodeInfo(
            schema_version=SCHEMA_VERSION,
            policy=policy,
            model_version=model_version,
            seed=seed,
            length=self.length,
            truncated=truncated,
            actions=self.mask.size,
            router_features=routers.names,
            link_features=links.names,
            stream_features=streams.names,
            global_features=global_.names,
            reward_terms=_REWARD_TERMS,
            metrics=_METRICS,
        )
        sizes = [len(observation.tree_fan_out) for observation in observations]
        overrides = [np.array(observation.rpf_overrides, np.int32).reshape(-1, 3) for observation in observations]
        return Episode(
            info,
            *tables,
            stream_sources=np.array([observation.stream_sources for observation in observations], np.int32),
            stream_rendezvous_points=np.array(
                [observation.stream_rendezvous_points for observation in observations], np.int32
            ),
            tree_entries=np.concatenate([
                np.array(observation.tree_entries, np.int32).reshape(-1, 2) for observation in observations
            ]),
            tree_fan_out=np.concatenate([np.array(observation.tree_fan_out, np.int32) for observation in observations]),
            tree_offsets=np.cumsum([0, *sizes], dtype=np.int64),
            rpf_overrides=np.concatenate(overrides),
            rpf_override_offsets=np.cumsum([0, *map(len, overrides)], dtype=np.int64),
            packed_masks=np.packbits([state.mask.mask for state in self._states], axis=1),
            actions=np.array(self._actions, np.int32),
            rewards=Table(_REWARD_TERMS, rewards / weights),
            metrics=Table(
                _METRICS,
                np.array([[getattr(state.metrics, name) for name in _METRICS] for state in self._states], np.float64),
            ),
        )


def _features(tables: Sequence[FeatureTable]) -> Table:
    """Stack the feature tables of all states.

    Returns:
        One table with the state as its first axis.

    """
    first = tables[0]
    values = np.array([table.values for table in tables], np.float32)
    return Table(first.names, values.reshape(len(tables), first.rows, first.columns))

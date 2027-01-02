# Copyright (c) 2026 Jaroslav Tóth
"""Stored episodes as samples to learn from."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

from mnetcast_training.graph import GraphBuilder, ModelInput
from mnetcast_training.rl.reward import improvements, most_to_gain

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from mnetcast_training.settings import LearningSettings, RewardSettings
    from mnetcast_training.store import DataStore, Episode


class Experience(NamedTuple):
    """An action, and what it and the few actions after it led to.

    Attributes:
        before: the state, with only the action that was taken in it.
        gain: what the actions earned together, the later ones discounted.
        after: the state after them, with all actions that are allowed there.
        discount: how much the best score in that state counts; 0 if the policy ended the episode there.
        limit: the most that actions can still earn from that state.

    """

    before: ModelInput
    gain: float
    after: ModelInput
    discount: float
    limit: float


@dataclass(frozen=True)
class _StoredEpisode:
    episode: Episode
    earned: NDArray[np.float64]
    limits: NDArray[np.float64]


@dataclass(frozen=True)
class _Network:
    builder: GraphBuilder
    episodes: deque[_StoredEpisode] = field(default_factory=deque[_StoredEpisode])


class ReplayBuffer:
    """The latest episodes of a data store, kept in memory to draw samples from; it serves one thread.

    A sample is drawn in two steps: a network, and then one of the actions on it. So every network counts the same, no
    matter how many steps it has.
    """

    def __init__(self, store: DataStore, settings: LearningSettings, weights: RewardSettings) -> None:
        """Start empty.

        Args:
            store: has the episodes.
            settings: how many steps to keep, and how to add up what they earned.
            weights: of the terms of the reward; the stored ones have none.

        """
        self._store = store
        self._settings = settings
        self._weights = weights
        self._networks: dict[str, _Network] = {}
        self._order: deque[tuple[str, str]] = deque()
        self._steps = 0

    def __len__(self) -> int:
        """Count the actions to draw from.

        Returns:
            Their number.

        """
        return self._steps

    @property
    def episodes(self) -> tuple[tuple[str, str], ...]:
        """The scenario and episode ids in the buffer, the first added first; adding them again restores it."""
        return tuple(self._order)

    def add(self, scenario_id: str, episode_id: str) -> None:
        """Read an episode from the store, and drop the oldest ones that are more than the capacity.

        The latest episode stays, even if it is longer than the capacity.

        Raises:
            ValueError: if the episode is in the buffer already.

        """
        if (scenario_id, episode_id) in self._order:
            message = f"Episode {episode_id} of scenario {scenario_id} is in the replay buffer already"
            raise ValueError(message)
        episode = self._store.episode(scenario_id, episode_id)
        stored = _StoredEpisode(
            episode,
            earned=improvements(episode.rewards, self._weights),
            limits=most_to_gain(episode.rewards, self._weights),
        )
        network = self._networks.get(scenario_id)
        if network is None:
            network = _Network(GraphBuilder(self._store.scenario(scenario_id).network))
            self._networks[scenario_id] = network
        network.episodes.append(stored)
        self._order.append((scenario_id, episode_id))
        self._steps += episode.info.length
        while self._steps > self._settings.replay_capacity and len(self._order) > 1:
            self._drop_oldest()

    def sample(self, count: int, random: np.random.Generator) -> list[Experience]:
        """Draw actions, independently of each other, so the same one can come twice.

        Args:
            count: how many.
            random: decides which.

        Returns:
            The samples.

        Raises:
            ValueError: if the buffer is empty.

        """
        if not self._networks:
            message = "The replay buffer is empty; add an episode first"
            raise ValueError(message)
        # In the order of `episodes`, so that a restored buffer draws the same samples.
        networks = [self._networks[scenario_id] for scenario_id in dict.fromkeys(name for name, _ in self._order)]
        return [self._draw(networks[random.integers(len(networks))], random) for _ in range(count)]

    def _drop_oldest(self) -> None:
        scenario_id, _ = self._order.popleft()
        episodes = self._networks[scenario_id].episodes
        self._steps -= episodes.popleft().episode.info.length  # each network has its episodes in the same order
        if not episodes:
            del self._networks[scenario_id]

    def _draw(self, network: _Network, random: np.random.Generator) -> Experience:
        ends = np.cumsum([stored.episode.info.length for stored in network.episodes])
        step = int(random.integers(ends[-1]))
        position = int(np.searchsorted(ends, step, side="right"))
        stored = network.episodes[position]
        return self._experience(network.builder, stored, step - int(ends[position]) + stored.episode.info.length)

    def _experience(self, builder: GraphBuilder, stored: _StoredEpisode, step: int) -> Experience:
        episode, discount = stored.episode, self._settings.discount
        last = min(step + self._settings.return_steps, episode.info.length)
        gain = sum(discount**later * float(earned) for later, earned in enumerate(stored.earned[step:last]))
        before = builder.from_episode(episode, step)
        after = builder.from_episode(episode, last)
        # Nothing follows when a policy ended the episode. One that was cut off could have gone on.
        ended = last == episode.info.length and not episode.info.truncated
        return Experience(
            before=ModelInput(before, builder.actions_in(before, torch.tensor([int(episode.actions[step])]))),
            gain=gain,
            after=ModelInput(after, builder.actions_in(after, torch.as_tensor(episode.mask(last)))),
            discount=0.0 if ended else discount ** (last - step),
            limit=float(stored.limits[last]),
        )

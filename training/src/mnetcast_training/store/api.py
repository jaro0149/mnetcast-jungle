# Copyright (c) 2026 Jaroslav Tóth
"""What the rest of the package uses to keep simulator data and read it again, wherever it is kept."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mnetcast_training.simulator import CreateSessionRequest, NetworkSession
    from mnetcast_training.store.episode import Episode
    from mnetcast_training.store.scenario import StoredScenario


class DataStore(ABC):
    """Scenarios and their episodes.

    A scenario is a network with its traffic and actions, and is stored once. An episode is one sequence of actions on
    it; a scenario has any number of them. To collect, call `add_scenario`, record with an `EpisodeRecorder`, and call
    `add_episode`. To train, go through `scenario_ids` and `episode_ids`, and read with `scenario` and `episode`.

    Every implementation shows a scenario or an episode only when it is complete, and lets several threads and processes
    read and write at once. Reading unknown ids or data of another schema version raises a `StoreError`.
    """

    @property
    @abstractmethod
    def scenario_ids(self) -> tuple[str, ...]:
        """The stored scenarios."""

    @abstractmethod
    def episode_ids(self, scenario_id: str) -> tuple[str, ...]:
        """List the stored episodes of a scenario.

        Returns:
            Their ids, the oldest first.

        """

    @abstractmethod
    def add_scenario(self, request: CreateSessionRequest, session: NetworkSession) -> str:
        """Store what does not change about a scenario, unless it is stored already.

        Args:
            request: what the session was created from.
            session: a session on the network.

        Returns:
            The scenario's id.

        Raises:
            StoreError: if the stored scenario has another network or other simulator settings. The request does not
                contain the settings of the server, so the same request can give another network after they change.

        """

    @abstractmethod
    def scenario(self, scenario_id: str) -> StoredScenario:
        """Read a scenario.

        Returns:
            The scenario.

        """

    @abstractmethod
    def add_episode(self, scenario_id: str, episode: Episode) -> str:
        """Store an episode of a stored scenario.

        Returns:
            The episode's id; ids sort by the time of storing.

        Raises:
            StoreError: if the scenario is not stored, without which the episode could not be understood.

        """

    @abstractmethod
    def episode(self, scenario_id: str, episode_id: str) -> Episode:
        """Read an episode.

        Returns:
            The episode.

        """

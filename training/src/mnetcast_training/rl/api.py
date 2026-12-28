# Copyright (c) 2026 Jaroslav Tóth
"""What chooses the actions of an episode."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mnetcast_training.simulator import ActionMask, NetworkSession, Observation


class Policy(ABC):
    """A rule that chooses the next action; it serves one episode after the other, in one thread."""

    @property
    @abstractmethod
    def name(self) -> str:
        """What stored episodes and reports call the policy."""

    @abstractmethod
    def choose(self, session: NetworkSession, observation: Observation, mask: ActionMask) -> int:
        """Choose an action for the current state, without carrying it out.

        Args:
            session: the network; a policy may read it and try actions, but not change it.
            observation: what an agent sees of the current state.
            mask: the actions allowed in it.

        Returns:
            The index of an allowed action.

        """

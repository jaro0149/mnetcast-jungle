# Copyright (c) 2026 Jaroslav Tóth
"""Everything that a run has learned and counted, which is what a checkpoint keeps."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from mnetcast_training.model import ActionValueNetwork, check_features, feature_names
from mnetcast_training.rl import DqnLearner, ExploringAgent, ReplayBuffer, UpdateSchedule

if TYPE_CHECKING:
    from mnetcast_training.rl import UpdateResult
    from mnetcast_training.settings import Settings
    from mnetcast_training.store import DataStore


class TrainingState:
    """The network, what trains it, and how far the run is; it serves one thread.

    Attributes:
        settings: of the run.
        network: the network that is trained.
        agent: chooses actions with it.
        buffer: the episodes to learn from.
        steps: the actions carried out so far, in all sessions together.
        episodes: the episodes stored so far, those that were cut short included.
        updates: the updates of the network so far.

    """

    def __init__(self, settings: Settings, store: DataStore, device: torch.device) -> None:
        """Begin with random weights and an empty buffer.

        Args:
            settings: of the run.
            store: has the episodes to learn from.
            device: where the network is trained.

        """
        self.settings = settings
        torch.default_generator.manual_seed(settings.run.seed)
        self.network = ActionValueNetwork(settings.model).to(device)
        self.buffer = ReplayBuffer(store, settings.learning, settings.reward)
        self.steps = self.episodes = self.updates = 0
        self._random = np.random.default_rng(settings.run.seed)
        self.agent = ExploringAgent(self.network, self._random, settings.learning.max_batch_elements)
        self._learner = DqnLearner(self.network, settings.learning)
        self._schedule = UpdateSchedule(settings.learning.updates_per_step)

    @property
    def finished(self) -> bool:
        """Whether the run has all its steps."""
        return self.steps >= self.settings.run.steps

    def add_episode(self, scenario_id: str, episode_id: str) -> None:
        """Learn from a stored episode from now on."""
        self.buffer.add(scenario_id, episode_id)
        self.episodes += 1

    def count_step(self) -> int:
        """Count an action carried out in the simulator.

        Returns:
            How many updates are due for it. The steps before the first update is allowed earn none.

        """
        self.steps += 1
        if self.steps <= self.settings.run.warmup_steps or not len(self.buffer):
            return 0
        return self._schedule.updates_after(1)

    def update(self) -> UpdateResult:
        """Train the network with one batch of samples.

        Returns:
            How the update went.

        """
        result = self._learner.update(self.buffer.sample(self.settings.learning.batch_size, self._random))
        self.updates += 1
        return result

    def state_dict(self) -> dict[str, Any]:
        """Name everything needed to go on exactly here, in types that PyTorch loads without running code.

        Returns:
            The state; its tensors change with the next update.

        """
        return {
            "features": feature_names(),
            "learner": self._learner.state_dict(),
            "random": self._random.bit_generator.state,
            "steps": self.steps,
            "episodes": self.episodes,
            "updates": self.updates,
            "scheduled_steps": self._schedule.steps,
            "replay": list(self.buffer.episodes),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Go on from what `state_dict` gave; call it on a new object with the same settings."""
        check_features(state["features"])
        self._learner.load_state_dict(state["learner"])
        self._random.bit_generator.state = state["random"]
        self.steps, self.episodes, self.updates = state["steps"], state["episodes"], state["updates"]
        self._schedule = UpdateSchedule(self.settings.learning.updates_per_step, steps=state["scheduled_steps"])
        for scenario_id, episode_id in state["replay"]:
            self.buffer.add(scenario_id, episode_id)

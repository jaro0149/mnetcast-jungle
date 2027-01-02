# Copyright (c) 2026 Jaroslav Tóth
"""Everything that a run has learned and counted, which is what a checkpoint keeps."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from mnetcast_training.model import ActionValueNetwork, check_features, feature_names
from mnetcast_training.rl import DqnLearner, ExploringAgent, ReplayBuffer, UpdateSchedule

if TYPE_CHECKING:
    from mnetcast_training.rl import UpdateResult
    from mnetcast_training.settings import Settings
    from mnetcast_training.store import DataStore


@dataclass
class ValidationProgress:
    """What the evaluations of a run on validation networks have shown so far.

    Attributes:
        steps: of the run at the latest evaluation.
        best: the best result.
        best_steps: of the run when it had that result.
        best_updates: of its network at that time.
        without_gain: the evaluations since then.

    """

    steps: int = 0
    best: float | None = None
    best_steps: int = 0
    best_updates: int = 0
    without_gain: int = 0

    def note_evaluation(self, result: float, steps: int, updates: int) -> bool:
        """Note an evaluation.

        Returns:
            Whether it is the best one so far.

        """
        self.steps = steps
        if self.best is not None and result <= self.best:
            self.without_gain += 1
            return False
        self.best, self.best_steps, self.best_updates, self.without_gain = result, steps, updates, 0
        return True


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
        validation: how the evaluations of the run went.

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
        self.validation = ValidationProgress()
        self._random = np.random.default_rng(settings.run.seed)
        self.agent = ExploringAgent(self.network, self._random, settings.learning.max_batch_elements)
        self._learner = DqnLearner(self.network, settings.learning)
        self._schedule = UpdateSchedule(settings.learning.updates_per_step)

    @property
    def finished(self) -> bool:
        """Whether the run has all its steps, or has stopped improving."""
        return self.steps >= self.settings.run.steps or self.stopped_improving

    @property
    def stopped_improving(self) -> bool:
        """Whether as many evaluations in a row were without a gain as the settings allow."""
        patience = self.settings.evaluation.patience
        return bool(patience) and self.validation.without_gain >= patience

    @property
    def evaluation_due(self) -> bool:
        """Whether the run should be evaluated now: after every so many steps, and at its end."""
        every, done = self.settings.evaluation.every_steps, self.validation.steps
        if not every or self.steps == done:
            return False
        return self.steps // every > done // every or self.steps >= self.settings.run.steps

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
            "validation": asdict(self.validation),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Go on from what `state_dict` gave; call it on a new object with the same settings."""
        check_features(state["features"])
        self._learner.load_state_dict(state["learner"])
        self._random.bit_generator.state = state["random"]
        self.steps, self.episodes, self.updates = state["steps"], state["episodes"], state["updates"]
        self._schedule = UpdateSchedule(self.settings.learning.updates_per_step, steps=state["scheduled_steps"])
        # Runs from before they evaluated themselves have none.
        self.validation = ValidationProgress(**state.get("validation", {}))
        for scenario_id, episode_id in state["replay"]:
            self.buffer.add(scenario_id, episode_id)

# Copyright (c) 2026 Jaroslav Tóth
"""Chooses actions with the network that is being trained, and sometimes at random."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from mnetcast_training.graph import batches

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mnetcast_training.graph import ActionTable, ModelInput
    from mnetcast_training.model import ActionValueNetwork


class ExploringAgent:
    """Chooses for many sessions at once, because the network scores joined states faster than one after the other.

    A random action is drawn like that of the random baseline: first a type and then an action of it, because most
    actions are of a single type.
    """

    def __init__(self, network: ActionValueNetwork, random: np.random.Generator, max_batch_elements: int) -> None:
        """Use a network, also while it is trained.

        Args:
            network: scores the actions.
            random: decides when to explore, and what to try then.
            max_batch_elements: how much the network reads at once.

        """
        self._network = network
        self._random = random
        self._max_batch_elements = max_batch_elements

    def choose(self, states: Sequence[ModelInput], exploration_rate: float) -> list[int]:
        """Choose an action for each state.

        Args:
            states: single states, each with all actions that are allowed in it.
            exploration_rate: the probability of a random action.

        Returns:
            The simulator's index of an allowed action per state.

        """
        explored = [bool(self._random.random() < exploration_rate) for _ in states]
        best = iter(self._best([state for state, random in zip(states, explored, strict=True) if not random]))
        return [
            self._draw(state.actions) if random else next(best) for state, random in zip(states, explored, strict=True)
        ]

    def _best(self, states: Sequence[ModelInput]) -> list[int]:
        device = next(self._network.parameters()).device
        chosen: list[int] = []
        for batch in batches(states, self._max_batch_elements):
            graph, allowed = batch.to(device)
            chosen.extend(map(int, allowed.index[self._network.best_rows(graph, allowed)].cpu().numpy()))
        return chosen

    def _draw(self, allowed: ActionTable) -> int:
        types = allowed.type.numpy()
        rows = np.flatnonzero(types == self._random.choice(np.unique(types)))
        return int(allowed.index[int(self._random.choice(rows))])

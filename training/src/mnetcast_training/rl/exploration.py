# Copyright (c) 2026 Jaroslav Tóth
"""Chooses actions with a network, and sometimes at random while it is being trained."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

import numpy as np
import torch

from mnetcast_training.graph import GraphBuilder, ModelInput, batches
from mnetcast_training.rl.api import Policy
from mnetcast_training.store import StaticNetwork

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mnetcast_training.graph import ActionTable
    from mnetcast_training.model import ActionValueNetwork
    from mnetcast_training.simulator import ActionMask, NetworkSession, Observation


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
        best = iter(
            _best_actions(
                self._network,
                [state for state, random in zip(states, explored, strict=True) if not random],
                self._max_batch_elements,
            )
        )
        return [
            self._draw(state.actions) if random else next(best) for state, random in zip(states, explored, strict=True)
        ]

    def _draw(self, allowed: ActionTable) -> int:
        types = allowed.type.numpy()
        rows = np.flatnonzero(types == self._random.choice(np.unique(types)))
        return int(allowed.index[int(self._random.choice(rows))])


class ModelPolicy(Policy):
    """Takes the action that a trained network scores best, if it is worth it; for one session at a time."""

    NAME: ClassVar = "model"

    def __init__(self, network: ActionValueNetwork, max_batch_elements: int, *, min_advantage: float) -> None:
        """Use a network, which several policies may share.

        Args:
            network: scores the actions.
            max_batch_elements: how much the network reads at once.
            min_advantage: what an action must be worth more than doing nothing, in units of the reward. Small
                differences are mostly errors of the network, and every useless action costs something.

        """
        self._network = network
        self._max_batch_elements = max_batch_elements
        self._min_advantage = min_advantage
        self._builder: tuple[NetworkSession, GraphBuilder] | None = None

    @property
    @override
    def name(self) -> str:
        return self.NAME

    @override
    def choose(self, session: NetworkSession, observation: Observation, mask: ActionMask) -> int:
        builder = self._builder_for(session)
        graph = builder.from_observation(observation)
        state = ModelInput(graph, builder.actions_in(graph, torch.tensor(mask.mask)))
        return _best_actions(self._network, [state], self._max_batch_elements, self._min_advantage)[0]

    def _builder_for(self, session: NetworkSession) -> GraphBuilder:
        """Prepare a network only once, because that takes longer than a choice.

        Returns:
            The builder.

        """
        if self._builder is not None and self._builder[0] is session:
            return self._builder[1]
        builder = GraphBuilder(StaticNetwork.of(session))
        self._builder = session, builder
        return builder


def _best_actions(
    network: ActionValueNetwork, states: Sequence[ModelInput], max_batch_elements: int, min_advantage: float = 0.0
) -> list[int]:
    device = next(network.parameters()).device
    chosen: list[int] = []
    for batch in batches(states, max_batch_elements):
        graph, allowed = batch.to(device)
        rows = network.best_rows(graph, allowed, min_advantage=min_advantage)
        chosen.extend(map(int, allowed.index[rows].cpu().numpy()))
    return chosen

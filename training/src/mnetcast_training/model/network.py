# Copyright (c) 2026 Jaroslav Tóth
"""Estimates what each action is worth."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from mnetcast_training.graph import ACTION_TYPES, ARGUMENT_FEATURES, DISTANCE_FEATURES, GLOBAL_FEATURES, NODE_FEATURES
from mnetcast_training.model.encoder import GraphEncoder

if TYPE_CHECKING:
    from torch import Tensor
    from torch_geometric.data import HeteroData

    from mnetcast_training.graph import ActionTable
    from mnetcast_training.settings import ModelSettings

# What the score of each type of action depends on, by the names of the action table: the nodes that the action touches,
# and its numbers. NoOp is missing, because the other scores are relative to it.
_NODES = {"stream": "stream"} | dict.fromkeys(("router", "rendezvous_point", "upstream", "neighbor"), "router")
_NUMBERS = {"argument": len(ARGUMENT_FEATURES), "distance": len(DISTANCE_FEATURES)}
_HEAD_INPUTS = {
    "UseSourceTree": ("stream", "distance"),
    "MoveRendezvousPoint": ("stream", "rendezvous_point", "distance"),
    "SetBidirectional": ("stream", "argument"),
    "SetMofrr": ("router", "argument"),
    "SetSptThreshold": ("router", "argument"),
    "SetRpfOverride": ("router", "upstream", "neighbor"),
    "RemoveRpfOverride": ("router", "upstream", "neighbor"),
}


class ActionValueNetwork(nn.Module):
    """Scores actions in a state: the Q-values of reinforcement learning, in units of the reward.

    A score is the value of doing nothing in the state plus the advantage of the action over that. So the score of an
    action does not depend on which others are scored with it, and training needs to score only the action taken.

    The order of routers, streams and actions does not matter, and neither does their number. The initial weights are
    random: call ``torch.manual_seed`` before to repeat them.
    """

    def __init__(self, settings: ModelSettings) -> None:
        """Create a network that has learned nothing yet."""
        super().__init__()
        size = settings.hidden_size
        self._encoder = GraphEncoder(settings)
        self._summary = nn.Sequential(nn.Linear(len(GLOBAL_FEATURES) + size * len(NODE_FEATURES), size), nn.GELU())
        self._value = _head(size, size)
        self._advantages = nn.ModuleDict({
            name: _head(size + sum(_NUMBERS.get(column, size) for column in columns), size)
            for name, columns in _HEAD_INPUTS.items()
        })

    def forward(self, graph: HeteroData, actions: ActionTable) -> Tensor:
        """Score actions.

        Args:
            graph: the state.
            actions: the actions to score, from ``GraphBuilder.actions_in``; usually only allowed ones.

        Returns:
            A score per row of the actions.

        """
        nodes: dict[str, Tensor] = self._encoder(graph)
        means = [nodes[node_type].mean(dim=0, keepdim=True) for node_type in NODE_FEATURES]
        summary: Tensor = self._summary(torch.cat([graph.global_x, *means], dim=1))
        value: Tensor = self._value(summary)
        # An action without such a node has the row -1: the zeros at the end.
        padded = {name: nn.functional.pad(embeddings, (0, 0, 0, 1)) for name, embeddings in nodes.items()}
        scores = value[0].expand(len(actions))
        for name, columns in _HEAD_INPUTS.items():
            rows = torch.nonzero(actions.type == ACTION_TYPES.index(name))[:, 0]
            inputs = [summary.expand(len(rows), -1)]
            for column in columns:
                values: Tensor = getattr(actions, column)[rows]
                inputs.append(padded[_NODES[column]][values] if column in _NODES else values)
            advantage: Tensor = self._advantages[name](torch.cat(inputs, dim=1))
            scores = scores.index_add(0, rows, advantage[:, 0])
        return scores

    def best_action(self, graph: HeteroData, allowed: ActionTable) -> int:
        """Choose the action with the highest score.

        Args:
            graph: the state.
            allowed: the actions to choose from.

        Returns:
            The simulator's index of the action.

        """
        with torch.no_grad():
            scores: Tensor = self(graph, allowed)
        return int(allowed.index[scores.argmax()])


def _head(inputs: int, size: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, size), nn.GELU(), nn.Linear(size, 1))

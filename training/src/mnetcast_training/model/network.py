# Copyright (c) 2026 Jaroslav Tóth
"""Estimates what each action is worth."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn
from torch_geometric.nn import global_mean_pool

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
_NO_OP = ACTION_TYPES.index("NoOp")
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

    The scores are compressed, ``sign(x) * log(1 + |x| / unit)``, with the unit of the settings; `expand` converts them
    back. Rewards far below the unit stay in proportion, and much larger ones come closer together.

    A score is the value of doing nothing in the state plus the advantage of the action over that. So the score of an
    action does not depend on which others are scored with it, and training needs to score only the action taken.

    The order of routers, streams and actions does not matter, and neither does their number. The initial weights are
    random: call ``torch.manual_seed`` before to repeat them.
    """

    def __init__(self, settings: ModelSettings) -> None:
        """Create a network that has learned nothing yet."""
        super().__init__()
        size = settings.hidden_size
        self._unit = settings.score_unit
        self._encoder = GraphEncoder(settings)
        self._summary = nn.Sequential(nn.Linear(len(GLOBAL_FEATURES) + size * len(NODE_FEATURES), size), nn.GELU())
        self._value = _head(size, size)
        self._advantages = nn.ModuleDict({
            name: _head(size + sum(_NUMBERS.get(column, size) for column in columns), size)
            for name, columns in _HEAD_INPUTS.items()
        })

    def forward(self, graph: HeteroData, actions: ActionTable) -> Tensor:
        """Score actions.

        A `ModelInput` has both arguments: ``network(*inputs)``.

        Args:
            graph: the state, or several joined.
            actions: the actions to score, from ``GraphBuilder.actions_in``; usually only allowed ones.

        Returns:
            A score per row of the actions.

        """
        nodes: dict[str, Tensor] = self._encoder(graph)
        states = len(graph.global_x)
        # Only joined states say which one a node belongs to.
        means = [global_mean_pool(nodes[name], graph[name].get("batch"), states) for name in NODE_FEATURES]
        summary: Tensor = self._summary(torch.cat([graph.global_x, *means], dim=1))
        value: Tensor = self._value(summary)
        # An action without such a node has the row -1: the zeros at the end.
        padded = {name: nn.functional.pad(embeddings, (0, 0, 0, 1)) for name, embeddings in nodes.items()}
        scores = value[actions.state, 0]
        for name, columns in _HEAD_INPUTS.items():
            rows = torch.nonzero(actions.type == ACTION_TYPES.index(name))[:, 0]
            inputs = [summary[actions.state[rows]]]
            for column in columns:
                values: Tensor = getattr(actions, column)[rows]
                inputs.append(padded[_NODES[column]][values] if column in _NODES else values)
            advantage: Tensor = self._advantages[name](torch.cat(inputs, dim=1))
            scores = scores.index_add(0, rows, advantage[:, 0])
        return scores

    def compress(self, values: Tensor) -> Tensor:
        """Convert values in units of the reward to the scale of the scores.

        Returns:
            The scores, in the same order.

        """
        return values.sign() * (values.abs() / self._unit).log1p()

    def expand(self, scores: Tensor) -> Tensor:
        """Convert scores to units of the reward.

        Returns:
            The values, in the same order.

        """
        return scores.sign() * scores.abs().expm1() * self._unit

    def best_rows(self, graph: HeteroData, allowed: ActionTable, *, min_advantage: float = 0.0) -> Tensor:
        """Choose the action with the highest score in every state, and the first of equal ones.

        Args:
            graph: the state, or several joined.
            allowed: the actions to choose from.
            min_advantage: what the best action must be worth more than ``NoOp``, in units of the reward; otherwise
                ``NoOp`` is chosen, if it is allowed.

        Returns:
            Per state, the row of the action in the table; ``allowed.index`` has the simulator's index of it.

        Raises:
            ValueError: if a state has no action to choose from, or a score is not a number.

        """
        with torch.no_grad():
            scores: Tensor = self(graph, allowed)
        states, rows = len(graph.global_x), len(allowed)
        highest = scores.new_full((states,), -torch.inf).scatter_reduce(0, allowed.state, scores, "amax")
        best = torch.nonzero(scores == highest[allowed.state])[:, 0]
        first = best.new_full((states,), rows).scatter_reduce(0, allowed.state[best], best, "amin")
        if bool((first == rows).any()):
            message = "A state has no action to choose from, or a score in it is not a number"
            raise ValueError(message)
        if min_advantage > 0:
            idle = torch.nonzero(allowed.type == _NO_OP)[:, 0]
            state = allowed.state[idle]
            too_little = self.expand(highest[state]) - self.expand(scores[idle]) <= min_advantage
            first[state[too_little]] = idle[too_little]
        return first


def _head(inputs: int, size: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, size), nn.GELU(), nn.Linear(size, 1))

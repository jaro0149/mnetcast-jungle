# Copyright (c) 2026 Jaroslav Tóth
"""Several states as one input of a neural network."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, NamedTuple, cast

from torch_geometric.data import Batch, HeteroData

from mnetcast_training.graph.actions import ActionTable
from mnetcast_training.graph.schema import EDGE_FEATURES, NODE_FEATURES, ROUTER, STREAM

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    import torch
    from torch_geometric.data.data import BaseData


class ModelInput(NamedTuple):
    """What a network reads: one state or several, and the actions to score in them.

    Several states are one graph whose parts are not connected, so they do not influence each other. They may be of
    different networks.

    Attributes:
        graph: the states; ``global_x`` has a row for each.
        actions: the actions, each with the state it belongs to.

    """

    graph: HeteroData
    actions: ActionTable

    @classmethod
    def joined(cls, inputs: Sequence[ModelInput]) -> ModelInput:
        """Join states.

        Args:
            inputs: at least one, each with a single state.

        Returns:
            All of them, with states and actions in the given order.

        """
        graphs: list[BaseData] = []
        graphs.extend(part.graph for part in inputs)
        rows = [(len(part.graph[ROUTER].x), len(part.graph[STREAM].x)) for part in inputs]
        graph = cast("HeteroData", cast("object", Batch.from_data_list(graphs)))
        return cls(graph, ActionTable.joined([part.actions for part in inputs], rows))

    @property
    def size(self) -> int:
        """The number of nodes, edges and actions, which the memory needed grows with."""
        nodes = sum(len(self.graph[node_type].x) for node_type in NODE_FEATURES)
        edges = sum(self.graph[edge_type].edge_index.shape[1] for edge_type in EDGE_FEATURES)
        return nodes + edges + len(self.actions)

    def to(self, device: torch.device) -> ModelInput:
        """Copy to a device, unless it is there already.

        Returns:
            The input on the device; this one stays where it is.

        """
        # PyTorch Geometric moves a graph in place, but graphs of a network share tensors.
        return ModelInput(copy(self.graph).to(device), self.actions.to(device))


def batches(inputs: Iterable[ModelInput], max_size: int) -> Iterator[ModelInput]:
    """Join states to batches that fit into memory, however large the networks are.

    Args:
        inputs: single states.
        max_size: the largest `ModelInput.size` of a batch. A state that is larger on its own gets a batch for itself.

    Yields:
        The batches, which together have all states in the given order.

    """
    waiting: list[ModelInput] = []
    total = 0
    for state in inputs:
        size = state.size
        if waiting and total + size > max_size:
            yield ModelInput.joined(waiting)
            waiting, total = [], 0
        waiting.append(state)
        total += size
    if waiting:
        yield ModelInput.joined(waiting)

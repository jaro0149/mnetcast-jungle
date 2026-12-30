# Copyright (c) 2026 Jaroslav Tóth
"""Turns a graph into an embedding per node."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn
from torch_geometric.nn import HeteroConv, MessagePassing, SAGEConv, TransformerConv

from mnetcast_training.graph import EDGE_FEATURES, NODE_FEATURES, SINGLE_MESSAGE_EDGES

if TYPE_CHECKING:
    from torch import Tensor
    from torch_geometric.data import HeteroData

    from mnetcast_training.graph import EdgeType
    from mnetcast_training.settings import ModelSettings


class GraphEncoder(nn.Module):
    """Lets every node learn about its surroundings, one step along the edges per layer."""

    def __init__(self, settings: ModelSettings) -> None:
        """Create the layers with random weights."""
        super().__init__()
        self._inputs = nn.ModuleDict({
            node_type: nn.Linear(len(names), settings.hidden_size) for node_type, names in NODE_FEATURES.items()
        })
        self._layers = nn.ModuleList(_Layer(settings) for _ in range(settings.layers))
        self._norms = _norms(settings)

    def forward(self, graph: HeteroData) -> dict[str, Tensor]:
        """Embed the nodes.

        Returns:
            By type of node, an embedding per row.

        """
        nodes: dict[str, Tensor] = {name: self._inputs[name](features) for name, features in graph.x_dict.items()}
        for layer in self._layers:
            nodes = layer(nodes, graph)
        return {name: self._norms[name](embeddings) for name, embeddings in nodes.items()}


class _Layer(nn.Module):
    """One exchange of messages over all edges, added to what the nodes know already."""

    def __init__(self, settings: ModelSettings) -> None:
        super().__init__()
        self._norms = _norms(settings)
        self._messages = HeteroConv({edge_type: _message(edge_type, settings) for edge_type in EDGE_FEATURES})
        self._activation = nn.GELU()

    def forward(self, nodes: dict[str, Tensor], graph: HeteroData) -> dict[str, Tensor]:
        normalized: dict[str, Tensor] = {name: self._norms[name](embeddings) for name, embeddings in nodes.items()}
        messages: dict[str, Tensor] = self._messages(
            normalized, graph.edge_index_dict, edge_attr_dict=graph.edge_attr_dict
        )
        return {name: embeddings + self._activation(messages[name]) for name, embeddings in nodes.items()}


def _message(edge_type: EdgeType, settings: ModelSettings) -> MessagePassing:
    """Choose how the messages over a type of edge are made.

    Returns:
        Attention, which weighs a node's messages against each other and adds the features of the edge to each; or just
        the message, where there is only one, because the weights of the attention would never learn.

    """
    size, heads = settings.hidden_size, settings.attention_heads
    if edge_type in SINGLE_MESSAGE_EDGES:
        return SAGEConv((size, size), size, root_weight=False)
    # GATv2Conv would use the features only to compare edges: a router could not tell that its only link is overloaded.
    return TransformerConv((size, size), size // heads, heads, edge_dim=len(EDGE_FEATURES[edge_type]) or None)


def _norms(settings: ModelSettings) -> nn.ModuleDict:
    return nn.ModuleDict({node_type: nn.LayerNorm(settings.hidden_size) for node_type in NODE_FEATURES})

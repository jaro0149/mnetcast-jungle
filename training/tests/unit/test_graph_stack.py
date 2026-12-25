# Copyright (c) 2026 Jaroslav Tóth
"""Tests that Python, PyTorch and PyTorch Geometric work together."""

from __future__ import annotations

import torch
from torch_geometric.data import HeteroData  # pyright: ignore[reportMissingTypeStubs]
from torch_geometric.nn import GATv2Conv, HeteroConv  # pyright: ignore[reportMissingTypeStubs]

ROUTERS = 4
STREAMS = 2
WIDTH = 8

LINK = ("router", "link", "router")
TREE = ("stream", "tree", "router")
REVERSE_TREE = ("router", "reverse_tree", "stream")


def _network() -> HeteroData:
    """Build routers in a ring, and streams that each reach two of them.

    Returns:
        The network with random features.

    """
    data = HeteroData()
    data["router"].x = torch.randn(ROUTERS, 16)
    data["stream"].x = torch.randn(STREAMS, 15)
    data[LINK].edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
    data[LINK].edge_attr = torch.randn(4, 7)
    tree = torch.tensor([[0, 0, 1, 1], [0, 1, 2, 3]])
    fan_out = torch.randn(4, 1)
    data[TREE].edge_index = tree
    data[TREE].edge_attr = fan_out
    data[REVERSE_TREE].edge_index = tree.flip(0)
    data[REVERSE_TREE].edge_attr = fan_out
    return data


def test_heterogeneous_gatv2_layer_runs_and_learns() -> None:
    """Run a GATv2 layer with edge features over every edge type, and check that gradients reach its parameters."""
    data = _network()
    layer = HeteroConv({
        LINK: GATv2Conv((16, 16), WIDTH, edge_dim=7, add_self_loops=False),
        TREE: GATv2Conv((15, 16), WIDTH, edge_dim=1, add_self_loops=False),
        REVERSE_TREE: GATv2Conv((16, 15), WIDTH, edge_dim=1, add_self_loops=False),
    })

    embeddings = layer(data.x_dict, data.edge_index_dict, data.edge_attr_dict)
    loss = torch.cat([embeddings["router"], embeddings["stream"]]).square().sum()
    loss.backward()  # pyright: ignore[reportUnknownMemberType]

    assert embeddings["router"].shape == (ROUTERS, WIDTH)
    assert embeddings["stream"].shape == (STREAMS, WIDTH)
    assert all(parameter.grad is not None for parameter in layer.parameters())

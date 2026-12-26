# Copyright (c) 2026 Jaroslav Tóth
"""Tests that Python, PyTorch and PyTorch Geometric work together."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any, Protocol, cast

import torch

if TYPE_CHECKING:
    from collections.abc import Iterable

hetero_data = cast("type[Any]", import_module("torch_geometric.data").HeteroData)
gatv2_conv = cast("type[Any]", import_module("torch_geometric.nn").GATv2Conv)
hetero_conv = cast("type[Any]", import_module("torch_geometric.nn").HeteroConv)

ROUTERS = 4
STREAMS = 2
WIDTH = 8

LINK = ("router", "link", "router")
TREE = ("stream", "tree", "router")
REVERSE_TREE = ("router", "reverse_tree", "stream")


class _FeatureStore(Protocol):
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor


class _GraphData(Protocol):
    @property
    def x_dict(self) -> dict[str, torch.Tensor]: ...

    @property
    def edge_index_dict(self) -> dict[tuple[str, str, str], torch.Tensor]: ...

    @property
    def edge_attr_dict(self) -> dict[tuple[str, str, str], torch.Tensor]: ...

    def __getitem__(self, key: str | tuple[str, str, str]) -> _FeatureStore: ...


class _Layer(Protocol):
    def __call__(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        edge_attr_dict: dict[tuple[str, str, str], torch.Tensor],
    ) -> dict[str, torch.Tensor]: ...

    def parameters(self) -> Iterable[torch.Tensor]: ...


def _network() -> _GraphData:
    """Build routers in a ring, and streams that each reach two of them.

    Returns:
        The network with random features.

    """
    data = cast("_GraphData", hetero_data())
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
    layer = cast(
        "_Layer",
        hetero_conv({
            LINK: gatv2_conv((16, 16), WIDTH, edge_dim=7, add_self_loops=False),
            TREE: gatv2_conv((15, 16), WIDTH, edge_dim=1, add_self_loops=False),
            REVERSE_TREE: gatv2_conv((16, 15), WIDTH, edge_dim=1, add_self_loops=False),
        }),
    )

    embeddings = layer(data.x_dict, data.edge_index_dict, data.edge_attr_dict)
    loss = torch.cat([embeddings["router"], embeddings["stream"]]).square().sum()
    torch.autograd.backward(loss)

    assert embeddings["router"].shape == (ROUTERS, WIDTH)
    assert embeddings["stream"].shape == (STREAMS, WIDTH)
    assert all(parameter.grad is not None for parameter in layer.parameters())

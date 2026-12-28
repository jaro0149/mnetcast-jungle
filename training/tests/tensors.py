# Copyright (c) 2026 Jaroslav Tóth
"""Reads and compares tensors in tests."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch

if TYPE_CHECKING:
    from torch import Tensor
    from torch_geometric.data import HeteroData


def values(tensor: Tensor) -> list[Any]:
    """Convert a tensor to numbers, whose types PyTorch does not declare.

    Returns:
        The numbers, in a list per dimension.

    """
    return cast("Any", tensor).tolist()


def assert_same_graph(graph: HeteroData, expected: HeteroData) -> None:
    """Compare all nodes, edges and features, bit by bit."""
    ours, theirs = _tensors(graph), _tensors(expected)
    assert ours.keys() == theirs.keys()
    different = [name for name, tensor in ours.items() if not torch.equal(tensor, theirs[name])]
    assert not different


def _tensors(graph: HeteroData) -> dict[str, Tensor]:
    nodes = {f"{node_type} x": tensor for node_type, tensor in graph.x_dict.items()}
    edges = {f"{edge_type} index": tensor for edge_type, tensor in graph.edge_index_dict.items()}
    features = {f"{edge_type} attr": tensor for edge_type, tensor in graph.edge_attr_dict.items()}
    return {"global": graph.global_x, **nodes, **edges, **features}

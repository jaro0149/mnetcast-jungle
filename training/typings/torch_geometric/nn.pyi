# Copyright (c) 2026 Jaroslav Tóth
# The part of PyTorch Geometric's layers that is used here; the library has no type information of its own.

from collections.abc import Mapping

from torch import Tensor
from torch.nn import Module

type _EdgeType = tuple[str, str, str]

class MessagePassing(Module): ...

class TransformerConv(MessagePassing):
    def __init__(
        self,
        in_channels: int | tuple[int, int],
        out_channels: int,
        heads: int = ...,
        *,
        edge_dim: int | None = ...,
    ) -> None: ...

class SAGEConv(MessagePassing):
    def __init__(self, in_channels: int | tuple[int, int], out_channels: int, *, root_weight: bool = ...) -> None: ...

class HeteroConv(Module):
    def __init__(self, convs: Mapping[_EdgeType, MessagePassing], aggr: str | None = ...) -> None: ...
    def forward(
        self,
        x_dict: dict[str, Tensor],
        edge_index_dict: dict[_EdgeType, Tensor],
        *,
        edge_attr_dict: dict[_EdgeType, Tensor],
    ) -> dict[str, Tensor]: ...

def global_mean_pool(x: Tensor, batch: Tensor | None, size: int | None = ...) -> Tensor: ...

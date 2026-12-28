# Copyright (c) 2026 Jaroslav Tóth
# The part of PyTorch Geometric's data classes that is used here; the library has no type information of its own.

from torch import Tensor

type _EdgeType = tuple[str, str, str]

class _Storage:
    x: Tensor
    edge_index: Tensor
    edge_attr: Tensor
    num_nodes: int

class HeteroData:
    global_x: Tensor
    def __init__(self) -> None: ...
    def __getitem__(self, key: str | _EdgeType) -> _Storage: ...
    @property
    def node_types(self) -> list[str]: ...
    @property
    def edge_types(self) -> list[_EdgeType]: ...
    @property
    def x_dict(self) -> dict[str, Tensor]: ...
    @property
    def edge_index_dict(self) -> dict[_EdgeType, Tensor]: ...
    @property
    def edge_attr_dict(self) -> dict[_EdgeType, Tensor]: ...
    def validate(self, raise_on_error: bool = ...) -> bool: ...

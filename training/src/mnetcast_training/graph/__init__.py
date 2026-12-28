# Copyright (c) 2026 Jaroslav Tóth
"""States of a network as graphs that a neural network reads; import from here, not from the modules inside.

- `GraphBuilder` turns the states of one network into `HeteroData`, live ones and stored ones alike.
- `ActionTable` names what each action touches, by the rows of that graph.
- `NODE_FEATURES`, `EDGE_FEATURES`, `GLOBAL_FEATURES`, `ACTION_TYPES` and `ARGUMENT_FEATURES` say what the columns and
  the types mean, and so which sizes a model needs.
"""

from mnetcast_training.graph.actions import ActionTable
from mnetcast_training.graph.builder import GraphBuilder
from mnetcast_training.graph.schema import (
    ACTION_TYPES,
    ARGUMENT_FEATURES,
    EDGE_FEATURES,
    GLOBAL_FEATURES,
    NODE_FEATURES,
    EdgeType,
)

__all__ = [
    "ACTION_TYPES",
    "ARGUMENT_FEATURES",
    "EDGE_FEATURES",
    "GLOBAL_FEATURES",
    "NODE_FEATURES",
    "ActionTable",
    "EdgeType",
    "GraphBuilder",
]

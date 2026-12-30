# Copyright (c) 2026 Jaroslav Tóth
"""States of a network as graphs that a neural network reads; import from here, not from the modules inside.

- `GraphBuilder` turns the states of one network into `HeteroData`, live ones and stored ones alike.
- `ActionTable` names what each action touches, by the rows of that graph.
- `ModelInput` is a graph with the actions to score in it; `batches` joins many into batches of a limited size.
- `NODE_FEATURES`, `EDGE_FEATURES`, `GLOBAL_FEATURES`, `ACTION_TYPES`, `ARGUMENT_FEATURES` and `DISTANCE_FEATURES` say
  what the columns and the types mean, and so which sizes a model needs.
- `SINGLE_MESSAGE_EDGES` are the types of edges that attention is of no use for.
"""

from mnetcast_training.graph.actions import ActionTable
from mnetcast_training.graph.batch import ModelInput, batches
from mnetcast_training.graph.builder import GraphBuilder
from mnetcast_training.graph.schema import (
    ACTION_TYPES,
    ARGUMENT_FEATURES,
    DISTANCE_FEATURES,
    EDGE_FEATURES,
    GLOBAL_FEATURES,
    NODE_FEATURES,
    SINGLE_MESSAGE_EDGES,
    EdgeType,
)

__all__ = [
    "ACTION_TYPES",
    "ARGUMENT_FEATURES",
    "DISTANCE_FEATURES",
    "EDGE_FEATURES",
    "GLOBAL_FEATURES",
    "NODE_FEATURES",
    "SINGLE_MESSAGE_EDGES",
    "ActionTable",
    "EdgeType",
    "GraphBuilder",
    "ModelInput",
    "batches",
]

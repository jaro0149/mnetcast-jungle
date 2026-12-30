# Copyright (c) 2026 Jaroslav Tóth
"""Tests of joining states to batches."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from mnetcast_training.graph import GraphBuilder, ModelInput, batches
from tests.tensors import assert_same_graph, values
from tests.unit.random_network import random_network

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch import Tensor

ROUTERS = (12, 20, 11)
NODE_COLUMNS = {"stream": "stream"} | dict.fromkeys(("router", "rendezvous_point", "upstream", "neighbor"), "router")


@pytest.fixture
def states() -> list[ModelInput]:
    """Give a state of each of several networks, with all of its actions.

    Returns:
        The states.

    """
    result: list[ModelInput] = []
    for routers in ROUTERS:
        sample = random_network(routers)
        builder = GraphBuilder(sample.network)
        graph = builder.from_observation(sample.observation)
        result.append(ModelInput(graph, builder.actions_in(graph, torch.arange(len(sample.network.action_type)))))
    return result


def test_actions_still_name_their_own_nodes(states: list[ModelInput]) -> None:
    """Find the features of the same routers and streams by the rows of the joined table."""
    batch = ModelInput.joined(states)

    assert batch.graph.validate()
    assert len(batch.graph.global_x) == len(states)
    for number, state in enumerate(states):
        actions = batch.actions.select(batch.actions.state == number)
        for column, node_type in NODE_COLUMNS.items():
            joined_rows, rows = getattr(actions, column), getattr(state.actions, column)
            assert torch.equal(joined_rows < 0, rows < 0)
            named = rows >= 0
            features = batch.graph[node_type].x[joined_rows[named]]
            assert torch.equal(features, state.graph[node_type].x[rows[named]])
        for column in ("index", "type", "argument", "distance"):
            assert torch.equal(getattr(actions, column), getattr(state.actions, column))


def test_batches_are_limited_by_size(states: list[ModelInput]) -> None:
    """Fill each batch as far as the limit allows, and keep the order."""
    sizes = [state.size for state in states]

    assert _routers(batches(states, sizes[0] + sizes[1])) == [[12, 20], [11]]
    assert _routers(batches(states, sizes[0] + sizes[1] - 1)) == [[12], [20, 11]]
    assert _routers(batches(states, sum(sizes))) == [[12, 20, 11]]


def test_a_state_above_the_limit_gets_its_own_batch(states: list[ModelInput]) -> None:
    """Lose no state, even if the limit is too small for any."""
    assert _routers(batches(states, 1)) == [[12], [20], [11]]
    assert not list(batches([], 1))


def test_the_size_counts_nodes_edges_and_actions(states: list[ModelInput]) -> None:
    """Add up what the joined states need."""
    graph, actions = states[0]
    edges = sum(index.shape[1] for index in graph.edge_index_dict.values())

    assert states[0].size == len(graph["router"].x) + len(graph["stream"].x) + edges + len(actions)
    assert ModelInput.joined(states).size == sum(state.size for state in states)


def test_joining_leaves_the_states_as_they_are(states: list[ModelInput]) -> None:
    """Copy, because the graphs of a network share tensors."""
    sample = random_network(ROUTERS[0])

    ModelInput.joined(states)

    assert_same_graph(states[0].graph, GraphBuilder(sample.network).from_observation(sample.observation))
    assert not states[0].actions.state.any()


def _routers(joined: Iterable[ModelInput]) -> list[list[int]]:
    """Recognize the states of each batch.

    Returns:
        Per batch, the number of routers of each state.

    """
    return [values(torch.bincount(_owners(batch))) for batch in joined]


def _owners(batch: ModelInput) -> Tensor:
    owners = batch.graph["router"].get("batch")
    assert owners is not None
    return owners

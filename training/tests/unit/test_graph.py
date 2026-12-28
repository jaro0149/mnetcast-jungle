# Copyright (c) 2026 Jaroslav Tóth
"""Tests of the graphs and action tables on a hand-made network of three routers in a row."""

from __future__ import annotations

from dataclasses import replace
from math import log1p, log10
from typing import TYPE_CHECKING, override

import numpy as np
import pytest
import torch

from mnetcast_training.graph import (
    ACTION_TYPES,
    ARGUMENT_FEATURES,
    EDGE_FEATURES,
    GLOBAL_FEATURES,
    NODE_FEATURES,
    ActionTable,
    GraphBuilder,
)
from mnetcast_training.simulator import FeatureTable, Observation
from mnetcast_training.store import EpisodeRecorder, MissingColumnError, StaticNetwork
from tests.tensors import assert_same_graph, values
from tests.unit.fake_session import ACTIONS, FakeSession

if TYPE_CHECKING:
    from torch_geometric.data import HeteroData

    from mnetcast_training.graph import EdgeType

LINK_COLUMNS = 8
STREAM_ONE_TREE = (0, 1, 0, 2)
NO_ROUTER = -1


def _features(names: tuple[str, ...], rows: int, start: float) -> FeatureTable:
    """Make a table of numbered values, with the columns in reverse and an unknown one in front.

    Returns:
        A table where column ``c`` of the given names has the value ``start + 100 * row + c``.

    """
    numbers = tuple(
        value
        for row in range(rows)
        for value in (-1.0, *(start + 100 * row + column for column in reversed(range(len(names)))))
    )
    return FeatureTable(names=("new", *reversed(names)), rows=rows, columns=len(names) + 1, values=numbers)


class _GraphSession(FakeSession):
    """The hand-made network with the simulator's features; a step removes the rendezvous point and the overrides."""

    @override
    def observe(self) -> Observation:
        router_names = tuple(name for name in NODE_FEATURES["router"] if name != "log_degree")
        link_names = EDGE_FEATURES["router", "link", "router"][:LINK_COLUMNS]
        stream_names = tuple(name.removeprefix("log_") for name in NODE_FEATURES["stream"])
        start = 1000.0 * self.version
        return Observation(
            routers=_features(router_names, 3, start),
            links=_features(link_names, 4, start),
            streams=_features(stream_names, 2, start),
            link_ends=(0, 1, 1, 0, 2, 1, 1, 2),
            stream_sources=(0, 2),
            stream_rendezvous_points=(NO_ROUTER if self.version else 1, NO_ROUTER),
            tree_entries=(*STREAM_ONE_TREE, 1, 2),
            tree_fan_out=(2, 1, 3),
            rpf_overrides=() if self.version else (0, 2, 1, 1, 0, 2),
            **{"global": _features(GLOBAL_FEATURES, 1, start)},
        )


@pytest.fixture
def session() -> _GraphSession:
    """Give the network in its initial state.

    Returns:
        The session.

    """
    return _GraphSession()


@pytest.fixture
def builder(session: _GraphSession) -> GraphBuilder:
    """Give the builder of the network.

    Returns:
        The builder.

    """
    return GraphBuilder(StaticNetwork.of(session.network_session))


def _edges(graph: HeteroData, edge_type: EdgeType) -> list[tuple[int, ...]]:
    return [tuple(pair) for pair in values(graph[edge_type].edge_index.T)]


def _numbered(start: float, columns: int) -> list[float]:
    return [start + column for column in range(columns)]


def test_nodes_have_the_observed_features_by_name(session: _GraphSession, builder: GraphBuilder) -> None:
    """Put the columns into the order of the schema, whatever the simulator's order is, and add the degree."""
    graph = builder.from_observation(session.observe())

    routers, streams = graph["router"].x, graph["stream"].x
    assert routers.shape == (3, len(NODE_FEATURES["router"]))
    assert values(routers[2, :-1]) == _numbered(200, routers.shape[1] - 1)
    assert values(routers[:, -1]) == pytest.approx([log1p(1), log1p(2), log1p(1)])
    assert streams.shape == (2, len(NODE_FEATURES["stream"]))
    delay = NODE_FEATURES["stream"].index("log_max_delay")
    expected = _numbered(100, streams.shape[1])
    expected[delay] = log1p(expected[delay])
    assert values(streams[1]) == pytest.approx(expected)
    assert values(graph.global_x) == [_numbered(0, len(GLOBAL_FEATURES))]
    assert {tensor.dtype for tensor in (routers, streams, graph.global_x)} == {torch.float32}


def test_links_carry_the_features_of_both_directions(session: _GraphSession, builder: GraphBuilder) -> None:
    """Let a router know the load of the links it receives from and sends on."""
    graph = builder.from_observation(session.observe())

    link = ("router", "link", "router")
    assert _edges(graph, link) == [(0, 1), (1, 0), (2, 1), (1, 2)]
    features = graph[link].edge_attr
    own, opposite = features[:, :LINK_COLUMNS], features[:, LINK_COLUMNS:]
    assert values(own[:, 0]) == [0, 100, 200, 300]
    assert values(opposite[:, 0]) == [100, 0, 300, 200]
    assert values(opposite[3]) == _numbered(200, LINK_COLUMNS)


@pytest.mark.parametrize(
    ("name", "edges", "counts"),
    [
        ("tree", [(0, 1), (0, 2), (1, 2)], [2, 1, 3]),
        ("source", [(0, 0), (1, 2)], None),
        ("rendezvous_point", [(0, 1)], None),
        ("receiver", [(0, 2), (0, 1), (1, 0)], [5, 1, 2]),
    ],
)
def test_streams_are_connected_in_both_directions(
    session: _GraphSession, builder: GraphBuilder, name: str, edges: list[tuple[int, int]], counts: list[int] | None
) -> None:
    """Connect a stream with its tree, source, rendezvous point and receivers; not every one has a rendezvous point."""
    graph = builder.from_observation(session.observe())
    there, back = ("stream", name, "router"), ("router", f"reverse_{name}", "stream")

    assert _edges(graph, there) == edges
    assert _edges(graph, back) == [(router, stream) for stream, router in edges]
    for edge_type in (there, back):
        if counts is None:
            assert edge_type not in graph.edge_attr_dict
        else:
            assert values(graph[edge_type].edge_attr) == [[pytest.approx(log1p(count))] for count in counts]


def test_overrides_connect_their_router_with_the_upstream_and_the_neighbor(
    session: _GraphSession, builder: GraphBuilder
) -> None:
    """Show where an RPF override leads to, with both edges of an override at the same position."""
    graph = builder.from_observation(session.observe())

    for name, edges in (("override_upstream", [(0, 2), (1, 0)]), ("override_neighbor", [(0, 1), (1, 2)])):
        assert _edges(graph, ("router", name, "router")) == edges
        assert _edges(graph, ("router", f"reverse_{name}", "router")) == [(end, start) for start, end in edges]


def test_every_graph_has_every_type(session: _GraphSession, builder: GraphBuilder) -> None:
    """Keep the types and sizes of the schema when there is no rendezvous point and no RPF override."""
    session.version = 1
    graph = builder.from_observation(session.observe())

    assert _edges(graph, ("stream", "rendezvous_point", "router")) == []
    assert _edges(graph, ("router", "override_neighbor", "router")) == []
    assert set(graph.node_types) == set(NODE_FEATURES)
    assert set(graph.edge_types) == set(EDGE_FEATURES)
    widths = {edge_type: features.shape[1] for edge_type, features in graph.edge_attr_dict.items()}
    assert widths == {edge_type: len(names) for edge_type, names in EDGE_FEATURES.items() if names}
    assert graph.validate()


def test_stored_states_give_the_graphs_of_the_live_ones(session: _GraphSession, builder: GraphBuilder) -> None:
    """Train on the same input that the policy saw."""
    recorder = EpisodeRecorder(session.network_session)
    live = [builder.from_observation(recorder.observation)]
    recorder.step(1)
    live.append(builder.from_observation(recorder.observation))
    episode = recorder.episode(policy="test", seed=0, truncated=True)

    for state, expected in enumerate(live):
        assert_same_graph(builder.from_episode(episode, state), expected)
    assert not torch.equal(live[0]["router"].x, live[1]["router"].x)


def test_a_state_of_another_network_or_without_a_feature_is_refused(
    session: _GraphSession, builder: GraphBuilder
) -> None:
    """Fail instead of building a graph that means something else."""
    observation = session.observe()
    other = observation.model_copy(update={"routers": _features(("rp_candidate",), 5, 0)})
    old = observation.model_copy(update={"streams": _features(("bandwidth",), 2, 0)})

    with pytest.raises(ValueError, match="one network"):
        builder.from_observation(other)
    with pytest.raises(MissingColumnError, match="unprotected"):
        builder.from_observation(old)


def test_actions_name_what_they_touch(builder: GraphBuilder) -> None:
    """Give every action its row in the simulator's order, with -1 for what it does not have."""
    actions = builder.actions

    assert len(actions) == len(ACTIONS)
    assert [ACTION_TYPES[number] for number in values(actions.type)] == [action.type for action in ACTIONS]
    assert values(actions.stream) == [-1, 1, 0, 0, -1, -1, -1, -1, -1]
    assert values(actions.router) == [-1, -1, -1, -1, 1, 1, 2, 0, -1]
    assert values(actions.rendezvous_point) == [-1, -1, 2, -1, -1, -1, -1, -1, -1]
    assert values(actions.upstream) == [-1, -1, -1, -1, -1, -1, -1, 2, -1]
    assert values(actions.neighbor) == [-1, -1, -1, -1, -1, -1, -1, 1, -1]
    assert actions.argument.shape == (len(ACTIONS), len(ARGUMENT_FEATURES))
    assert values(actions.argument[:, 0]) == [0, 0, 0, 0, 1, 0, 1, 0, 0]
    assert values(actions.argument[:, 1]) == pytest.approx([0, 0, 0, 0, 0, 0, log10(500) / 12, 0, 0])


def test_switching_every_stream_differs_from_never_switching(session: _GraphSession) -> None:
    """Tell a threshold of 0 from none."""
    network = StaticNetwork.of(session.network_session)
    thresholds = network.action_threshold_bps.copy()
    thresholds[6] = 0

    actions = ActionTable.of(replace(network, action_threshold_bps=thresholds))

    assert values(actions.argument[5]) == [0, 0]
    assert values(actions.argument[6]) == [1, 0]


def test_allowed_actions_can_be_selected(builder: GraphBuilder) -> None:
    """Take rows by a mask or by index."""
    allowed = torch.tensor([False, False, True, False, False, False, False, True, False])

    for chosen in (builder.actions.select(allowed), builder.actions.select(torch.tensor([2, 7]))):
        assert len(chosen) == len(chosen.argument) == int(allowed.sum())
        assert values(chosen.stream) == [0, -1]
        assert values(chosen.neighbor) == [-1, 1]


def test_an_unknown_type_of_action_is_refused(session: _GraphSession) -> None:
    """Do not number a type that no model was trained on."""
    network = StaticNetwork.of(session.network_session)
    names = np.array(["Reboot", *network.action_type_names[1:]])

    with pytest.raises(ValueError, match="Reboot"):
        ActionTable.of(replace(network, action_type_names=names))

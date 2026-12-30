# Copyright (c) 2026 Jaroslav Tóth
"""Turns the states of a network into graphs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch_geometric.data import HeteroData

from mnetcast_training.graph.actions import ActionTable
from mnetcast_training.graph.distances import RoutingDistances
from mnetcast_training.graph.schema import (
    ACTION_TYPES,
    GLOBAL_FEATURES,
    LINK,
    LOGARITHMIC_STREAM_FEATURE,
    OBSERVED_LINK_FEATURES,
    OBSERVED_ROUTER_FEATURES,
    OBSERVED_STREAM_FEATURES,
    OVERRIDE_NEIGHBOR,
    OVERRIDE_UPSTREAM,
    RECEIVER,
    RENDEZVOUS_POINT,
    ROUTER,
    SOURCE,
    STREAM,
    TREE,
    EdgeType,
    reverse_of,
)
from mnetcast_training.store import Table

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from torch import Tensor

    from mnetcast_training.simulator import FeatureTable, Observation
    from mnetcast_training.store import Episode, StaticNetwork

_REMOVE_OVERRIDE = ACTION_TYPES.index("RemoveRpfOverride")
_LOGARITHMIC_COLUMN = OBSERVED_STREAM_FEATURES.index(LOGARITHMIC_STREAM_FEATURE)


@dataclass(frozen=True, eq=False)
class _State:
    """A state, wherever it comes from."""

    routers: Table
    links: Table
    streams: Table
    global_: Table
    sources: NDArray[np.int32]
    rendezvous_points: NDArray[np.int32]
    tree_entries: NDArray[np.int32]
    tree_fan_out: NDArray[np.int32]
    rpf_overrides: NDArray[np.int32]


class GraphBuilder:
    """Builds the graphs of one network's states.

    Routers and streams are nodes, in the order of the observation's rows. Links connect routers; a stream is connected
    to the routers of its tree, its source, its rendezvous point and its receivers, in both directions. A router with an
    RPF override is connected to the upstream it is for and to the neighbor it leads to; edge ``i`` of both types is the
    same override. The network-wide features are in ``global_x``. Every graph has all types of nodes and edges, even
    if a type has no edge.

    The graphs share the tensors that do not change, so do not modify a graph in place. A state of another network
    raises a ``ValueError``, and one without a feature that the graph needs a ``MissingColumnError``.
    """

    def __init__(self, network: StaticNetwork) -> None:
        """Prepare what is the same in every state.

        Args:
            network: a stored network, or ``StaticNetwork.of(session)`` for a live one.

        """
        self._routers = len(network.router_names)
        self._streams = len(network.stream_names)
        self._network = network
        self._distances = RoutingDistances(network)
        self._action_cache: tuple[NDArray[np.int64], ActionTable] | None = None
        ends = network.link_ends
        self._links = _edges(ends)
        self._log_degree = np.log1p(np.bincount(ends[:, 0], minlength=self._routers)).astype(np.float32)
        self._receivers = _edges(network.receivers)
        self._log_viewers = _log_column(network.receiver_viewers)

    def actions_in(self, graph: HeteroData, which: Tensor) -> ActionTable:
        """Describe some actions in a state, such as the allowed ones, which are few of all.

        Args:
            graph: a state of the network, from this builder.
            which: the simulator's indices of the actions, or a mask with one value per action.

        Returns:
            A row for each of them, in the given order.

        """
        actions = self._all_actions(graph).select(which)
        neighbor = actions.neighbor.clone()
        router, upstream = graph[OVERRIDE_UPSTREAM].edge_index
        removals = torch.nonzero(actions.type == _REMOVE_OVERRIDE)[:, 0]
        row, override = torch.nonzero(
            (actions.router[removals, None] == router) & (actions.upstream[removals, None] == upstream), as_tuple=True
        )
        neighbor[removals[row]] = graph[OVERRIDE_NEIGHBOR].edge_index[1, override]
        return replace(actions, neighbor=neighbor)

    def from_observation(self, observation: Observation) -> HeteroData:
        """Build the graph of a live state.

        Returns:
            The graph.

        """
        return self._graph(
            _State(
                routers=_table(observation.routers),
                links=_table(observation.links),
                streams=_table(observation.streams),
                global_=_table(observation.global_),
                sources=np.array(observation.stream_sources, np.int32),
                rendezvous_points=np.array(observation.stream_rendezvous_points, np.int32),
                tree_entries=np.array(observation.tree_entries, np.int32).reshape(-1, 2),
                tree_fan_out=np.array(observation.tree_fan_out, np.int32),
                rpf_overrides=np.array(observation.rpf_overrides, np.int32).reshape(-1, 3),
            )
        )

    def from_episode(self, episode: Episode, state: int) -> HeteroData:
        """Build the graph of a stored state.

        Args:
            episode: an episode on this network.
            state: the number of actions before the state.

        Returns:
            The same graph as the live state gave.

        """
        entries, fan_out = episode.tree(state)
        return self._graph(
            _State(
                routers=_row(episode.routers, state),
                links=_row(episode.links, state),
                streams=_row(episode.streams, state),
                global_=Table(episode.global_.names, episode.global_.values[state][None]),
                sources=episode.stream_sources[state],
                rendezvous_points=episode.stream_rendezvous_points[state],
                tree_entries=entries,
                tree_fan_out=fan_out,
                rpf_overrides=episode.overrides(state),
            )
        )

    def _all_actions(self, graph: HeteroData) -> ActionTable:
        """Describe every action, again only if a source has moved, which is not expected.

        Returns:
            The table of all actions.

        """
        sources = np.full(self._streams, -1, np.int64)
        streams, routers = graph[SOURCE].edge_index.numpy()
        sources[streams] = routers
        if self._action_cache is not None:
            known_sources, known_actions = self._action_cache
            if np.array_equal(known_sources, sources):
                return known_actions
        actions = ActionTable.of(self._network, self._distances, sources)
        self._action_cache = sources, actions
        return actions

    def _graph(self, state: _State) -> HeteroData:
        self._check_size(state)
        graph = HeteroData()
        routers = np.column_stack([state.routers.select(OBSERVED_ROUTER_FEATURES), self._log_degree])
        graph[ROUTER].x = _floats(routers)
        streams = state.streams.select(OBSERVED_STREAM_FEATURES)
        streams[:, _LOGARITHMIC_COLUMN] = np.log1p(streams[:, _LOGARITHMIC_COLUMN])
        graph[STREAM].x = _floats(streams)
        graph.global_x = _floats(state.global_.select(GLOBAL_FEATURES))

        links = state.links.select(OBSERVED_LINK_FEATURES)
        # The two directions of a link are neighboring rows.
        opposite = links.reshape(-1, 2, links.shape[1])[:, ::-1].reshape(links.shape)
        graph[LINK].edge_index = self._links
        graph[LINK].edge_attr = _floats(np.concatenate([links, opposite], axis=1))

        _connect(graph, TREE, _edges(state.tree_entries), _log_column(state.tree_fan_out))
        _connect(graph, SOURCE, _edges(_present(state.sources)))
        _connect(graph, RENDEZVOUS_POINT, _edges(_present(state.rendezvous_points)))
        _connect(graph, RECEIVER, self._receivers, self._log_viewers)
        _connect(graph, OVERRIDE_UPSTREAM, _edges(state.rpf_overrides[:, [0, 1]]))
        _connect(graph, OVERRIDE_NEIGHBOR, _edges(state.rpf_overrides[:, [0, 2]]))
        return graph

    def _check_size(self, state: _State) -> None:
        expected = (self._routers, self._links.shape[1], self._streams)
        actual = tuple(len(table.values) for table in (state.routers, state.links, state.streams))
        if actual != expected:
            message = (
                f"The state has {actual} routers, link directions and streams, but the network has {expected}; "
                "a builder serves one network"
            )
            raise ValueError(message)


def _table(features: FeatureTable) -> Table:
    return Table(features.names, np.array(features.values, np.float32).reshape(features.rows, features.columns))


def _row(table: Table, state: int) -> Table:
    return Table(table.names, table.values[state])


def _connect(graph: HeteroData, edge_type: EdgeType, edges: Tensor, features: Tensor | None = None) -> None:
    """Add edges and those that lead back, with the same features."""
    back = reverse_of(edge_type)
    graph[edge_type].edge_index = edges
    graph[back].edge_index = edges.flip(0)
    if features is not None:
        graph[edge_type].edge_attr = features
        graph[back].edge_attr = features


def _present(routers: NDArray[np.int32]) -> NDArray[np.integer[Any]]:
    """Pair each stream with its router, without the streams that have none.

    Returns:
        A stream and a router per row.

    """
    streams = np.flatnonzero(routers >= 0)
    return np.stack([streams, routers[streams]], axis=1)


def _edges(pairs: NDArray[np.integer[Any]]) -> Tensor:
    return torch.as_tensor(np.ascontiguousarray(pairs.T, np.int64))


def _log_column(counts: NDArray[np.integer[Any]]) -> Tensor:
    return _floats(np.log1p(counts)[:, None])


def _floats(values: NDArray[np.floating[Any]]) -> Tensor:
    return torch.as_tensor(np.ascontiguousarray(values, np.float32))

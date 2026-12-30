# Copyright (c) 2026 Jaroslav Tóth
"""How far the routers of a network are from each other, by the metrics that its routing follows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from mnetcast_training.store import StaticNetwork


class RoutingDistances:
    """The distances that decide how long a multicast tree is, for every place its root could be.

    A distance of 1 is the average between two routers of the network, because metrics have no unit. Every distance is
    that of the way a join takes, from the router that asks for the stream; the stream comes back on the same way. A
    router without a path counts as being as far away as the farthest that has one. Failed links are not left out.
    """

    def __init__(self, network: StaticNetwork) -> None:
        """Find the shortest paths between all routers."""
        self._between = _relative(_shortest(len(network.router_names), network.link_ends, network.link_metric))
        streams, routers = network.receivers.T
        # Receivers without viewers count too, but hardly.
        viewers = np.maximum(network.receiver_viewers, 1e-3)[:, None]
        to_root = self._between[routers]
        shape = (len(network.stream_names), len(network.router_names))
        total, weights = np.zeros(shape), np.zeros((shape[0], 1))
        np.add.at(total, streams, to_root * viewers)
        np.add.at(weights, streams, viewers)
        self._mean = total / np.maximum(weights, 1e-3)
        self._max = np.zeros(shape)
        np.maximum.at(self._max, streams, to_root)

    def of_trees(
        self, streams: NDArray[np.integer[Any]], roots: NDArray[np.integer[Any]], sources: NDArray[np.integer[Any]]
    ) -> NDArray[np.floating[Any]]:
        """Measure trees, one per row.

        Args:
            streams: the stream of each tree.
            roots: the router that its receivers join towards.
            sources: the router of the stream's source.

        Returns:
            Per tree, the distance from the root to the source, and the mean over the viewers and the maximum of the
            distances from the receivers to the root.

        """
        return np.stack([self._between[roots, sources], self._mean[streams, roots], self._max[streams, roots]], axis=1)


def _shortest(
    routers: int, ends: NDArray[np.integer[Any]], metric: NDArray[np.integer[Any]]
) -> NDArray[np.floating[Any]]:
    """Extend the paths from all routers by one link at a time, until none gets shorter.

    Returns:
        The distance from each router (row) to each router (column); infinite without a path.

    """
    distances = np.full((routers, routers), np.inf)
    np.fill_diagonal(distances, 0)
    if not len(ends):
        return distances
    order = np.argsort(ends[:, 1], kind="stable")
    start, end, cost = ends[order, 0], ends[order, 1], metric[order]
    reached, first = np.unique(end, return_index=True)
    while True:
        extended = np.minimum.reduceat(distances[:, start] + cost, first, axis=1)
        shorter = np.minimum(distances[:, reached], extended)
        if np.array_equal(shorter, distances[:, reached]):
            return distances
        distances[:, reached] = shorter


def _relative(distances: NDArray[np.floating[Any]]) -> NDArray[np.floating[Any]]:
    others = distances[np.isfinite(distances) & (distances > 0)]
    if not others.size:
        return np.zeros_like(distances)
    return np.minimum(distances, others.max()) / others.mean()

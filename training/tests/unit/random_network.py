# Copyright (c) 2026 Jaroslav Tóth
"""Networks of any size with random links, traffic and features, and the same networks with other router numbers."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from mnetcast_training.graph import ACTION_TYPES, EDGE_FEATURES, GLOBAL_FEATURES, NODE_FEATURES
from mnetcast_training.simulator import FeatureTable, Observation
from mnetcast_training.store import StaticNetwork

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

_ROUTER_COLUMNS = ("action_router", "action_rendezvous_point", "action_upstream", "action_neighbor")


@dataclass(frozen=True)
class RandomNetwork:
    """A network and one state of it."""

    network: StaticNetwork
    observation: Observation

    def renumbered(self, order: NDArray[np.int64]) -> RandomNetwork:
        """Give the routers other rows, and change nothing else.

        Args:
            order: per new row, the old one.

        Returns:
            The same network and state.

        """
        new_row = np.append(np.argsort(order), -1).astype(np.int32)  # the last one keeps -1 for "none"
        network, seen = self.network, self.observation
        receivers = network.receivers.copy()
        receivers[:, 1] = new_row[receivers[:, 1]]
        moved = {name: new_row[getattr(network, name)] for name in _ROUTER_COLUMNS}
        tree = np.array(seen.tree_entries).reshape(-1, 2)
        tree[:, 1] = new_row[tree[:, 1]]
        features = np.array(seen.routers.values).reshape(len(order), -1)[order]
        return RandomNetwork(
            replace(
                network,
                router_names=network.router_names[order],
                router_is_candidate=network.router_is_candidate[order],
                link_ends=new_row[network.link_ends],
                receivers=receivers,
                **moved,
            ),
            seen.model_copy(
                update={
                    "routers": seen.routers.model_copy(update={"values": tuple(features.ravel().tolist())}),
                    "link_ends": _numbers(new_row[list(seen.link_ends)]),
                    "stream_sources": _numbers(new_row[list(seen.stream_sources)]),
                    "stream_rendezvous_points": _numbers(new_row[list(seen.stream_rendezvous_points)]),
                    "tree_entries": _numbers(tree),
                    "rpf_overrides": _numbers(new_row[list(seen.rpf_overrides)]),
                }
            ),
        )


def random_network(routers: int, *, seed: int = 0) -> RandomNetwork:
    """Connect the routers in a ring with shortcuts, and offer every type of action.

    Returns:
        The network, with as many links and streams per router as the simulator's.

    """
    rng = np.random.default_rng(seed)
    streams = max(2, routers * 2 // 5)
    ring = np.stack([np.arange(routers), (np.arange(routers) + 1) % routers], axis=1)
    shortcuts = np.stack([ring[:, 0], (ring[:, 0] + rng.integers(2, routers - 1, routers)) % routers], axis=1)
    links = np.concatenate([ring, shortcuts])
    ends = np.stack([links, links[:, ::-1]], axis=1).reshape(-1, 2)
    receivers = np.stack([np.repeat(np.arange(streams), 4), rng.integers(0, routers, 4 * streams)], axis=1)
    sources = rng.integers(0, routers, streams)
    # Routers with several overrides, and several that lead to the same router.
    overrides = np.array([(0, 3, 1), (0, 4, routers - 1), (2, 3, 1)])
    actions = _actions(routers, streams, overrides)
    names = [str(router) for router in range(routers)]
    network = StaticNetwork(
        router_names=np.array(names),
        router_subscribers=np.zeros(routers, np.int64),
        router_is_candidate=np.arange(routers) % 3 == 0,
        link_names=np.array([str(link) for link in range(len(links))]),
        link_capacity_bps=np.ones(len(links), np.int64),
        link_ends=ends.astype(np.int32),
        link_metric=rng.integers(1, 1000, len(ends)),
        stream_names=np.array([str(stream) for stream in range(streams)]),
        stream_bandwidth_bps=np.ones(streams, np.int64),
        receivers=receivers.astype(np.int32),
        receiver_viewers=rng.integers(0, 50, len(receivers)),
        action_type_names=np.array(ACTION_TYPES),
        action_type=actions[:, 0],
        action_stream=actions[:, 1],
        action_router=actions[:, 2],
        action_rendezvous_point=actions[:, 3],
        action_upstream=actions[:, 4],
        action_neighbor=actions[:, 5],
        action_enabled=actions[:, 6].astype(np.int8),
        action_threshold_bps=np.full(len(actions), -1),
    )
    tree = np.unique(np.concatenate([receivers, np.stack([np.arange(streams), sources], axis=1)]), axis=0)
    observation = Observation(
        routers=_features(rng, routers, [name for name in NODE_FEATURES["router"] if name != "log_degree"]),
        links=_features(
            rng,
            len(ends),
            [name for name in EDGE_FEATURES["router", "link", "router"] if not name.startswith("reverse_")],
        ),
        streams=_features(rng, streams, [name.removeprefix("log_") for name in NODE_FEATURES["stream"]]),
        link_ends=_numbers(ends),
        stream_sources=_numbers(sources),
        stream_rendezvous_points=_numbers(np.where(np.arange(streams) % 2, sources * 3 % routers, -1)),
        tree_entries=_numbers(tree),
        tree_fan_out=_numbers(rng.integers(1, 5, len(tree))),
        rpf_overrides=_numbers(overrides),
        **{"global": _features(rng, 1, GLOBAL_FEATURES)},
    )
    return RandomNetwork(network, observation)


def _actions(routers: int, streams: int, overrides: NDArray[np.int64]) -> NDArray[np.int32]:
    """List the actions.

    Returns:
        Per action, its type, stream, router, rendezvous point, upstream, neighbor and whether it turns something on.

    """
    number = ACTION_TYPES.index
    rows = [(number("NoOp"), -1, -1, -1, -1, -1, -1)]
    for stream in range(streams):
        rows.append((number("UseSourceTree"), stream, -1, -1, -1, -1, -1))
        rows += [(number("MoveRendezvousPoint"), stream, -1, router, -1, -1, -1) for router in range(0, routers, 3)]
        rows += [(number("SetBidirectional"), stream, -1, -1, -1, -1, on) for on in (1, 0)]
    for router in range(routers):
        rows += [(number("SetMofrr"), -1, router, -1, -1, -1, on) for on in (1, 0)]
        rows.append((number("SetSptThreshold"), -1, router, -1, -1, -1, -1))
    for router, upstream, neighbor in overrides.tolist():
        rows += [
            (number("RemoveRpfOverride"), -1, router, -1, upstream, -1, -1),
            (number("SetRpfOverride"), -1, router, -1, upstream, neighbor, -1),
        ]
    return np.array(rows, np.int32)


def _features(rng: np.random.Generator, rows: int, names: Sequence[str]) -> FeatureTable:
    values = tuple(rng.random(rows * len(names)).tolist())
    return FeatureTable(names=tuple(names), rows=rows, columns=len(names), values=values)


def _numbers(array: NDArray[np.integer[Any]]) -> tuple[int, ...]:
    return tuple(array.ravel().tolist())

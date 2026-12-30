# Copyright (c) 2026 Jaroslav Tóth
"""What the columns of a graph mean, in their order.

A trained model depends on these names and their order. The simulator's features are described in its
``ObservationEncoder``, which already scales them. A name that starts with ``log_`` stands for ``log(1 + value)``.
"""

from __future__ import annotations

type EdgeType = tuple[str, str, str]

ROUTER = "router"
STREAM = "stream"

LINK: EdgeType = (ROUTER, "link", ROUTER)
# An RPF override is an edge of each type, at the same position in both.
OVERRIDE_UPSTREAM: EdgeType = (ROUTER, "override_upstream", ROUTER)
OVERRIDE_NEIGHBOR: EdgeType = (ROUTER, "override_neighbor", ROUTER)
TREE: EdgeType = (STREAM, "tree", ROUTER)
SOURCE: EdgeType = (STREAM, "source", ROUTER)
RENDEZVOUS_POINT: EdgeType = (STREAM, "rendezvous_point", ROUTER)
RECEIVER: EdgeType = (STREAM, "receiver", ROUTER)

OBSERVED_ROUTER_FEATURES = (
    "rp_candidate",
    "failed",
    "rp_streams",
    "mofrr",
    "spt_threshold_set",
    "spt_threshold",
    "streams",
    "replicating_streams",
    "replication_utilization",
    "forwarding_utilization",
    "fabric_utilization",
    "route_table_utilization",
    "outgoing_table_utilization",
    "software_replication",
    "viewers",
    "lost_viewers",
)
OBSERVED_LINK_FEATURES = (
    "down",
    "utilization",
    "multicast_utilization",
    "capacity",
    "delay",
    "metric",
    "streams",
    "loss",
)
OBSERVED_STREAM_FEATURES: tuple[str, ...] = (
    "bandwidth",
    "budget",
    "viewers",
    "receivers",
    "has_intent",
    "shared_tree",
    "bidirectional",
    "unreached",
    "loss",
    "over_budget",
    "max_delay",
    "max_jitter",
    "replication_points",
    "tree_routers",
    "unprotected",
)
# The delay over the budget is mostly far below 1, but above 1,000 behind an overloaded queue.
LOGARITHMIC_STREAM_FEATURE = "max_delay"
GLOBAL_FEATURES = (
    "max_link_utilization",
    "p95_link_utilization",
    "max_utilization",
    "viewer_loss_rate",
    "over_budget",
    "unprotected",
    "min_replication_headroom",
    "min_state_table_headroom",
    "multicast_link_bandwidth",
    "active_rendezvous_points",
    "links_down",
    "routers_failed",
)

NODE_FEATURES: dict[str, tuple[str, ...]] = {
    ROUTER: (*OBSERVED_ROUTER_FEATURES, "log_degree"),
    STREAM: tuple(f"log_{name}" if name == LOGARITHMIC_STREAM_FEATURE else name for name in OBSERVED_STREAM_FEATURES),
}


def reverse_of(edge_type: EdgeType) -> EdgeType:
    """Name the edges that lead back.

    Returns:
        The edge type with its ends swapped.

    """
    start, name, end = edge_type
    return end, f"reverse_{name}", start


_TWO_WAY_EDGE_FEATURES: dict[EdgeType, tuple[str, ...]] = {
    TREE: ("log_fan_out",),
    SOURCE: (),
    RENDEZVOUS_POINT: (),
    RECEIVER: ("log_viewers",),
    OVERRIDE_UPSTREAM: (),
    OVERRIDE_NEIGHBOR: (),
}
# A message over a link carries both directions, or a router would not know the load of the links it sends on.
EDGE_FEATURES: dict[EdgeType, tuple[str, ...]] = {
    LINK: (*OBSERVED_LINK_FEATURES, *(f"reverse_{name}" for name in OBSERVED_LINK_FEATURES)),
    **_TWO_WAY_EDGE_FEATURES,
    **{reverse_of(edge_type): names for edge_type, names in _TWO_WAY_EDGE_FEATURES.items()},
}

# A node gets at most one message over each of these edges: a stream has one source and one rendezvous point.
SINGLE_MESSAGE_EDGES = frozenset({reverse_of(SOURCE), reverse_of(RENDEZVOUS_POINT)})

# The position is the number of the type in every scenario; append new types at the end.
ACTION_TYPES = (
    "NoOp",
    "UseSourceTree",
    "MoveRendezvousPoint",
    "SetBidirectional",
    "SetMofrr",
    "SetSptThreshold",
    "SetRpfOverride",
    "RemoveRpfOverride",
)
ARGUMENT_FEATURES = ("on", "threshold")
DISTANCE_FEATURES = ("root_to_source", "mean_receiver_to_root", "max_receiver_to_root")

# Copyright (c) 2026 Jaroslav Tóth
"""A session on a hand-made network of three routers in a row, without a simulator.

Its reward is the given penalties times the weights of its settings, as in the simulator.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast, override

from mnetcast_training.graph import EDGE_FEATURES, GLOBAL_FEATURES, NODE_FEATURES
from mnetcast_training.simulator import NetworkSession, Receiver
from mnetcast_training.simulator.models import (
    Action,
    ActionMask,
    ActionSpace,
    CreateSessionRequest,
    FeatureTable,
    Interface,
    Link,
    NetworkSummary,
    Observation,
    Reconfiguration,
    Reward,
    Router,
    SessionInfo,
    State,
    StateRequest,
    Stream,
    Topology,
    TopologyRequest,
    Transition,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic import JsonValue

TERMS = ("loss", "delay", "jitter", "efficiency", "headroom", "reconfiguration", "protection", "switchover")
WEIGHTS: dict[str, float] = {term: 2.0 + row for row, term in enumerate(TERMS)}
ACTIONS = (
    Action(index=0, type="NoOp"),
    Action(index=1, type="UseSourceTree", stream_id="s2"),
    Action(index=2, type="MoveRendezvousPoint", stream_id="s1", rendezvous_point="r3"),
    Action(index=3, type="SetBidirectional", stream_id="s1", enabled=False),
    Action(index=4, type="SetMofrr", router="r2", enabled=True),
    Action(index=5, type="SetSptThreshold", router="r2", threshold=None),
    Action(index=6, type="SetSptThreshold", router="r3", threshold=500),
    Action(index=7, type="SetRpfOverride", router="r1", upstream="r3", neighbor="r2"),
    Action(index=8, type="NoOp"),
)


def request_with(weights: dict[str, float], *, seed: int = 11) -> CreateSessionRequest:
    """Ask for the network.

    Returns:
        The request.

    """
    return CreateSessionRequest(
        topology=TopologyRequest(cluster_count=1, mean_galaxy_size=3, mean_cluster_size=1, seed=seed),
        state=StateRequest(
            mean_interface_load=0.4,
            stream_count=2,
            mean_stream_bandwidth=1000,
            mean_subscribers_per_stream=1,
            mean_replication_points_per_stream=1,
            seed=12,
        ),
        settings={"environment": {"actionMaskLookahead": False, "rewardWeights": dict[str, "JsonValue"](weights)}},
    )


def penalties(version: int) -> dict[str, float]:
    """Choose penalties at weight 1 that differ between terms and states.

    Returns:
        The penalties; the initial state has no reconfiguration.

    """
    raw = {term: 0.1 * row + version for row, term in enumerate(TERMS)}
    return raw if version else raw | {"reconfiguration": 0.0}


class FakeSession:
    """What the store and the recorder use of a `NetworkSession`."""

    def __init__(self, weights: dict[str, float] | None = None, *, extra_feature: bool = False) -> None:
        """Start in the initial state."""
        self.weights = WEIGHTS if weights is None else weights
        self.version = 0
        self.calibrated = False
        self.extra_feature = extra_feature
        self.capacity = 100
        self.environment: dict[str, JsonValue] = {"actionMaskLookahead": False}
        port = Interface(
            name="e0", speed_bps=9, shaping_rate_bps=None, subscribers=4, transit_provider=None, linked=True
        )
        self.actions = ActionSpace(size=len(ACTIONS), actions=ACTIONS)
        self.receivers = ((Receiver("r3", "e1", 5), Receiver("r2", "e1", 1)), (Receiver("r1", "e1", 2),))
        self.streams = tuple(
            Stream(
                index=row,
                id=f"s{row + 1}",
                group="g",
                source=None,
                bandwidth_bps=1000 * (row + 1),
                packet_size_bytes=1,
                dscp=0,
                max_delay=None,
                viewers=1,
                receivers=1,
                source_port=None,
                rendezvous_point=None,
                bidirectional=False,
                tree_routers=1,
                replication_points=(),
            )
            for row in range(2)
        )
        self._routers = tuple(
            Router(id=name, site=None, rendezvous_point_candidate=name != "r1", interfaces=(port, port))
            for name in ("r1", "r2", "r3")
        )

    @property
    def network_session(self) -> NetworkSession:
        """The same object, for code that expects the whole interface."""
        return cast("NetworkSession", cast("Any", self))

    @property
    def topology(self) -> Topology:
        """Two links: r1 to r2, and r3 to r2."""
        links = tuple(
            Link(
                id=name,
                a=f"{start}:e0:1",
                b="r2:e0",
                capacity_bps=self.capacity,
                delay="1ms",
                metric_from_a=10,
                metric_from_b=20,
                bundle=None,
            )
            for name, start in (("l1", "r1"), ("l2", "r3"))
        )
        return Topology(name="net", rendezvous_point_candidates=("r2", "r3"), routers=self._routers, links=links)

    def settings(self) -> dict[str, JsonValue]:
        """Give the settings, with one value among the weights that is none.

        Returns:
            The settings.

        """
        weights: dict[str, JsonValue] = {**self.weights, "headroomThreshold": 0.8}
        return {"environment": {**self.environment, "rewardWeights": weights, "calibration": {"seed": 1}}}

    def observe(self) -> Observation:
        """Give numbered features, and trees and RPF overrides that grow by one entry with every step.

        Returns:
            The observation.

        """
        entries = self.version + 1
        return Observation(
            routers=self._table(3, ("load", "viewers")),
            links=self._table(4, ("utilization",)),
            streams=self._table(2, ("bandwidth",)),
            link_ends=(0, 1, 1, 0, 2, 1, 1, 2),
            stream_sources=(0, 2),
            stream_rendezvous_points=(1, -1),
            tree_entries=(1, 2) * entries,
            tree_fan_out=(self.version,) * entries,
            rpf_overrides=(0, 2, 1) * self.version,
            **{"global": self._table(1, ("loss", "streams"))},
        )

    def _table(self, rows: int, names: tuple[str, ...]) -> FeatureTable:
        names = ("new", *names) if self.extra_feature else names
        values = tuple(
            -1.0 if name == "new" else 100.0 * self.version + 10 * row + names[::-1].index(name)
            for row in range(rows)
            for name in names
        )
        return FeatureTable(names=names, rows=rows, columns=len(names), values=values)

    def mask(self) -> ActionMask:
        """Allow the actions whose index has the parity of the version.

        Returns:
            The mask.

        """
        return ActionMask(size=len(ACTIONS), mask=tuple(row % 2 == self.version % 2 for row in range(len(ACTIONS))))

    def reward(self) -> Reward:
        """Weigh the penalties.

        Returns:
            The reward.

        """
        terms = {term: self.weights[term] * penalty for term, penalty in penalties(self.version).items()}
        return Reward(**terms, total=-sum(terms.values()))

    def _summary(self) -> NetworkSummary:
        return NetworkSummary(
            max_link_utilization=0.5,
            p95_link_utilization=0.4,
            multicast_link_bandwidth_bps=7,
            active_rendezvous_points=("r2",),
            viewers=8,
            lost_viewers=float(self.version),
            viewer_loss_rate=0,
            viewers_over_budget=0,
            unprotected_viewers=0,
            min_replication_headroom=1,
            min_state_table_headroom=1,
            max_utilization=0.5,
        )

    def state(self) -> State:
        """Summarize the current state.

        Returns:
            The figures.

        """
        return State(version=self.version, streams=2, viewers=8, summary=self._summary())

    def step(self, action_index: int) -> Transition:
        """Go to the next version.

        Returns:
            What the action led to.

        """
        self.version += 1
        return Transition(
            version=self.version,
            committed=True,
            action=ACTIONS[action_index],
            reward=self.reward(),
            reconfiguration=Reconfiguration(
                changed_streams=(),
                changed_routers=(),
                added_entries=0,
                removed_entries=0,
                modified_entries=0,
                control_state_changes=0,
                configured_routers=(),
            ),
            metrics=self._summary(),
        )


class CompleteSession(FakeSession):
    """Has all features that a graph needs, and can be reset."""

    info = SessionInfo.model_construct(routers=3)

    @override
    def observe(self) -> Observation:
        links = [name for name in EDGE_FEATURES["router", "link", "router"] if not name.startswith("reverse_")]
        return (
            super()
            .observe()
            .model_copy(
                update={
                    "routers": self._features(3, [name for name in NODE_FEATURES["router"] if name != "log_degree"]),
                    "links": self._features(4, links),
                    "streams": self._features(2, [name.removeprefix("log_") for name in NODE_FEATURES["stream"]]),
                    "global_": self._features(1, GLOBAL_FEATURES),
                }
            )
        )

    def _features(self, rows: int, names: Sequence[str]) -> FeatureTable:
        values = (0.1 * self.version,) * (rows * len(names))
        return FeatureTable(names=tuple(names), rows=rows, columns=len(names), values=values)

    def reset(self) -> None:
        """Go back to the start."""
        self.version = 0

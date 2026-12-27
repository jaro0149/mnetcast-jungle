# Copyright (c) 2026 Jaroslav Tóth
"""What does not change about a scenario: its request, its network and its actions."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, JsonValue

from mnetcast_training.simulator.models import CreateSessionRequest

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from numpy.typing import NDArray

    from mnetcast_training.simulator.session import NetworkSession

NONE = -1


class ScenarioInfo(BaseModel):
    """The readable part of a stored scenario.

    Attributes:
        schema_version: the version of the layout.
        scenario_id: the hash of the request.
        request: what the network was created from, without the reward weights.
        simulator_settings: what the simulator built the session from, also without them.
        routers: the number of routers.
        links: the number of links, each of which has two rows, one per direction.
        streams: the number of streams.
        actions: the number of actions.

    """

    model_config = ConfigDict(frozen=True)

    schema_version: int
    scenario_id: str
    request: CreateSessionRequest
    simulator_settings: dict[str, JsonValue]
    routers: int
    links: int
    streams: int
    actions: int


@dataclass(frozen=True, eq=False)
class StaticNetwork:
    """The network, its receivers and its actions as arrays.

    Routers, streams and link directions are named by their row, in the order of the observation's rows; `NONE` stands
    for no router or stream. Link delays are left out, because they are a feature of every observation.

    Attributes:
        router_names: the id of each router.
        router_subscribers: the subscribers behind each router.
        router_is_candidate: whether each router can be a rendezvous point.
        link_names: the id of each link.
        link_capacity_bps: the capacity of each link.
        link_ends: per link direction, the routers it goes from and to.
        link_metric: per link direction, its routing metric.
        stream_names: the id of each stream.
        stream_bandwidth_bps: the bandwidth of each stream.
        receivers: per receiver, its stream and router.
        receiver_viewers: per receiver, the viewers behind it.
        action_type_names: the names that `action_type` refers to.
        action_type: per action, its type.
        action_stream: per action, the stream it changes.
        action_router: per action, the router it configures.
        action_rendezvous_point: per action, the router that becomes the rendezvous point.
        action_upstream: per action, the upstream router of an RPF override.
        action_neighbor: per action, the neighbor of an RPF override.
        action_enabled: per action, whether it turns something on (1) or off (0).
        action_threshold_bps: per action, the SPT threshold; `NONE` in a ``SetSptThreshold`` means "never switch".

    """

    router_names: NDArray[np.str_]
    router_subscribers: NDArray[np.int64]
    router_is_candidate: NDArray[np.bool_]
    link_names: NDArray[np.str_]
    link_capacity_bps: NDArray[np.int64]
    link_ends: NDArray[np.int32]
    link_metric: NDArray[np.int64]
    stream_names: NDArray[np.str_]
    stream_bandwidth_bps: NDArray[np.int64]
    receivers: NDArray[np.int32]
    receiver_viewers: NDArray[np.int64]
    action_type_names: NDArray[np.str_]
    action_type: NDArray[np.int32]
    action_stream: NDArray[np.int32]
    action_router: NDArray[np.int32]
    action_rendezvous_point: NDArray[np.int32]
    action_upstream: NDArray[np.int32]
    action_neighbor: NDArray[np.int32]
    action_enabled: NDArray[np.int8]
    action_threshold_bps: NDArray[np.int64]

    @classmethod
    def of(cls, session: NetworkSession) -> Self:
        """Describe the network of a session.

        Returns:
            The arrays.

        """
        routers = session.topology.routers
        links = session.topology.links
        actions = session.actions.actions
        router_row = {router.id: row for row, router in enumerate(routers)}
        stream_row = {stream.id: row for row, stream in enumerate(session.streams)}
        ends = [tuple(router_row[port.split(":", 1)[0]] for port in (link.a, link.b)) for link in links]
        received = [
            (row, router_row[receiver.router], receiver.viewers)
            for row, receivers in enumerate(session.receivers)
            for receiver in receivers
        ]
        type_names = sorted({action.type for action in actions})

        def router_rows(names: Iterable[str | None]) -> NDArray[np.int32]:
            return np.array([NONE if name is None else router_row[name] for name in names], np.int32)

        return cls(
            router_names=np.array([router.id for router in routers], np.str_),
            router_subscribers=np.array(
                [sum(interface.subscribers for interface in router.interfaces) for router in routers], np.int64
            ),
            router_is_candidate=np.array([router.rendezvous_point_candidate for router in routers], np.bool_),
            link_names=np.array([link.id for link in links], np.str_),
            link_capacity_bps=np.array([link.capacity_bps for link in links], np.int64),
            link_ends=np.array([pair for a, b in ends for pair in ((a, b), (b, a))], np.int32).reshape(-1, 2),
            link_metric=np.array(
                [metric for link in links for metric in (link.metric_from_a, link.metric_from_b)], np.int64
            ),
            stream_names=np.array([stream.id for stream in session.streams], np.str_),
            stream_bandwidth_bps=np.array([stream.bandwidth_bps for stream in session.streams], np.int64),
            receivers=np.array([(stream, router) for stream, router, _ in received], np.int32).reshape(-1, 2),
            receiver_viewers=np.array([viewers for _, _, viewers in received], np.int64),
            action_type_names=np.array(type_names, np.str_),
            action_type=np.array([type_names.index(action.type) for action in actions], np.int32),
            action_stream=np.array(
                [NONE if action.stream_id is None else stream_row[action.stream_id] for action in actions], np.int32
            ),
            action_router=router_rows(action.router for action in actions),
            action_rendezvous_point=router_rows(action.rendezvous_point for action in actions),
            action_upstream=router_rows(action.upstream for action in actions),
            action_neighbor=router_rows(action.neighbor for action in actions),
            action_enabled=np.array(
                [NONE if action.enabled is None else int(action.enabled) for action in actions], np.int8
            ),
            action_threshold_bps=np.array(
                [NONE if action.threshold is None else action.threshold for action in actions], np.int64
            ),
        )

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, NDArray[Any]]) -> Self:
        """Restore what `arrays` gave.

        Returns:
            The network.

        """
        return cls(**{field.name: arrays[field.name] for field in fields(cls)})

    def arrays(self) -> dict[str, NDArray[Any]]:
        """Name the arrays, to store them.

        Returns:
            The arrays by field name.

        """
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def same_as(self, other: StaticNetwork) -> bool:
        """Compare every array.

        Returns:
            Whether both describe the same network.

        """
        others = other.arrays()
        return all(np.array_equal(array, others[name]) for name, array in self.arrays().items())


@dataclass(frozen=True)
class StoredScenario:
    """A scenario read from the store."""

    info: ScenarioInfo
    network: StaticNetwork

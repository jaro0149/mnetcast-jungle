# Copyright (c) 2026 Jaroslav Tóth
"""Requests and responses of the simulator's REST API.

The meaning of each field is documented in the simulator, in ``ApiDto.kt``. Names are snake_case here and camelCase in
JSON. A field that is missing from a response is an error; one that is unknown here is ignored, so that the simulator
can add fields.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, JsonValue
from pydantic.alias_generators import to_camel


class ApiModel(BaseModel):
    """A JSON object of the API."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, frozen=True)


class TopologyRequest(ApiModel):
    """Which topology to generate; the sizes are means."""

    cluster_count: int
    mean_galaxy_size: float
    mean_cluster_size: float
    seed: int


class StateRequest(ApiModel):
    """Which traffic to generate on the topology; the bandwidth is in bit/s."""

    mean_interface_load: float
    stream_count: int
    mean_stream_bandwidth: int
    mean_subscribers_per_stream: float
    mean_replication_points_per_stream: float
    seed: int


class FailureScenario(ApiModel):
    """A failure that the reward weighs."""

    failed_links: tuple[str, ...] = ()
    failed_routers: tuple[str, ...] = ()
    weight: float


class CreateSessionRequest(ApiModel):
    """What a session is created from.

    ``settings`` overrides the simulator's ``environment`` and ``generators`` settings, by the names the simulator uses.
    """

    topology: TopologyRequest
    state: StateRequest
    failure_scenarios: tuple[FailureScenario, ...] = ()
    settings: dict[str, JsonValue] = {}


class CalibrateRequest(ApiModel):
    """How to calibrate the reward; ``None`` keeps the session's setting."""

    target: float | None = None
    walks: int | None = None
    walk_length: int | None = None
    actions_per_state: int | None = None
    seed: int | None = None


class SessionInfo(ApiModel):
    """The size and progress of a session."""

    topology: str
    routers: int
    links: int
    rendezvous_point_candidates: int
    streams: int
    version: int
    calibrated: bool


class Session(ApiModel):
    """A session and the id that later calls name it by."""

    id: str
    info: SessionInfo


class Interface(ApiModel):
    """One interface of a router."""

    name: str
    speed_bps: int
    shaping_rate_bps: int | None
    subscribers: int
    transit_provider: str | None
    linked: bool


class Router(ApiModel):
    """One router of a topology."""

    id: str
    site: str | None
    rendezvous_point_candidate: bool
    interfaces: tuple[Interface, ...]


class Link(ApiModel):
    """One link; ``a`` and ``b`` name its interfaces."""

    id: str
    a: str
    b: str
    capacity_bps: int
    delay: str
    metric_from_a: int
    metric_from_b: int
    bundle: str | None


class Topology(ApiModel):
    """The network; routers and links are in the order of the observation's rows, with two rows per link."""

    name: str
    rendezvous_point_candidates: tuple[str, ...]
    routers: tuple[Router, ...]
    links: tuple[Link, ...]


class Stream(ApiModel):
    """One stream in the current state."""

    index: int
    id: str
    group: str
    source: str | None
    bandwidth_bps: int
    packet_size_bytes: int
    dscp: int
    max_delay: str | None
    viewers: int
    receivers: int
    source_port: str | None
    rendezvous_point: str | None
    bidirectional: bool
    tree_routers: int
    replication_points: tuple[str, ...]


class StreamIntent(ApiModel):
    """What a stream asks for; ``viewers`` counts them per receiver port."""

    source_port: str
    receivers: tuple[str, ...]
    viewers: dict[str, int]
    rendezvous_point: str | None
    bidirectional: bool


class ReceiverQuality(ApiModel):
    """What one receiver gets of a stream."""

    receiver: str
    reached: bool
    expected_delay_nanos: float | None
    jitter_nanos: float | None
    loss_rate: float
    viewers: int
    within_budget: bool


class StreamDetail(ApiModel):
    """One stream with its receivers; the forwarding entries and findings of the response are left out."""

    index: int
    id: str
    group: str
    bandwidth_bps: int
    max_delay: str | None
    intent: StreamIntent | None
    quality: tuple[ReceiverQuality, ...]
    errors: int
    warnings: int


class Action(ApiModel):
    """One numbered action; which arguments it has depends on its type.

    A ``SetSptThreshold`` whose ``threshold`` is ``None`` means "never switch".
    """

    index: int
    type: str
    stream_id: str | None = None
    rendezvous_point: str | None = None
    router: str | None = None
    enabled: bool | None = None
    threshold: int | None = None
    upstream: str | None = None
    neighbor: str | None = None


class ActionSpace(ApiModel):
    """Every numbered action of a session; they do not change."""

    size: int
    actions: tuple[Action, ...]


class FeatureTable(ApiModel):
    """A table of features, stored row by row."""

    names: tuple[str, ...]
    rows: int
    columns: int
    values: tuple[float, ...]


class Observation(ApiModel):
    """What an agent sees of the current state; indices are rows of the tables, and -1 means none."""

    routers: FeatureTable
    links: FeatureTable
    streams: FeatureTable
    global_: FeatureTable = Field(alias="global")
    link_ends: tuple[int, ...]
    stream_sources: tuple[int, ...]
    stream_rendezvous_points: tuple[int, ...]
    tree_entries: tuple[int, ...]
    tree_fan_out: tuple[int, ...]
    rpf_overrides: tuple[int, ...]


class ActionMask(ApiModel):
    """Which actions are allowed in the current state, by action index."""

    size: int
    mask: tuple[bool, ...]


class Reward(ApiModel):
    """The weighted penalties of a state; ``total`` is minus their sum."""

    loss: float
    delay: float
    jitter: float
    efficiency: float
    headroom: float
    reconfiguration: float
    protection: float
    switchover: float
    total: float


class Reconfiguration(ApiModel):
    """What an action changed in the routers."""

    changed_streams: tuple[str, ...]
    changed_routers: tuple[str, ...]
    added_entries: int
    removed_entries: int
    modified_entries: int
    control_state_changes: int
    configured_routers: tuple[str, ...]


class NetworkSummary(ApiModel):
    """The network-wide figures of a state."""

    max_link_utilization: float
    p95_link_utilization: float
    multicast_link_bandwidth_bps: int
    active_rendezvous_points: tuple[str, ...]
    viewers: int
    lost_viewers: float
    viewer_loss_rate: float
    viewers_over_budget: int
    unprotected_viewers: int
    min_replication_headroom: float
    min_state_table_headroom: float
    max_utilization: float


class State(ApiModel):
    """The current state in figures; the response's multicast policy is left out."""

    version: int
    streams: int
    viewers: int
    summary: NetworkSummary


class Transition(ApiModel):
    """An action carried out, and the state it led to."""

    version: int
    committed: bool
    action: Action
    reward: Reward
    reconfiguration: Reconfiguration
    metrics: NetworkSummary


class RewardWeights(ApiModel):
    """The weights of the reward's terms."""

    loss: float
    delay: float
    jitter: float
    efficiency: float
    headroom: float
    headroom_threshold: float
    reconfiguration: float
    protection: float
    switchover: float
    per_viewer: bool
    max_delay_excess: float


class Calibration(ApiModel):
    """The calibrated weights, and what they were derived from."""

    weights: RewardWeights
    change: dict[str, float]
    uncalibrated: tuple[str, ...]
    transitions: int


class ApiErrorBody(ApiModel):
    """The body of every error response."""

    status: int
    message: str

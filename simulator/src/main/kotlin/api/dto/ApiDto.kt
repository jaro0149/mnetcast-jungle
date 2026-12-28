package sk.open.mnetcast.jungle.simulator.api.dto

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonElement
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction
import sk.open.mnetcast.jungle.simulator.settings.FailureScenario
import sk.open.mnetcast.jungle.simulator.settings.RewardWeights
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.mbps

/*
 * Request and response bodies of the REST API. Every response writes its defaults, so a client always sees the
 * full shape; unknown request fields are ignored. Bandwidths are numbers of bit/s (a string with an SI unit is
 * accepted on input), durations are strings ("100ms"), delays inside quality reports are nanosecond numbers.
 */

// ---------------------------------------------------------------- requests

/**
 * [POST /sessions]: generate a topology and a state on it, and create the session.
 *
 * @property topology parameters of the [sk.open.mnetcast.jungle.simulator.generator.topology.GalaxyTopologyGenerator].
 * @property state parameters of the [sk.open.mnetcast.jungle.simulator.generator.state.NetworkStateGenerator].
 * @property failureScenarios failures the reward weighs the switchover window of; each costs one extra evaluation
 * per reward.
 * @property calibrate when given, calibrate the reward weights before the first response (see
 * [POST /session/calibrate]).
 * @property settings the server settings to override in this session, in the shape of
 * [sk.open.mnetcast.jungle.simulator.api.session.SessionSettings] with only the fields to change; they cannot be changed once the session exists.
 */
@Serializable
data class CreateSessionRequest(
    val topology: TopologyRequest = TopologyRequest(),
    val state: StateRequest = StateRequest(),
    val failureScenarios: List<FailureScenario> = emptyList(),
    val calibrate: CalibrateRequest? = null,
    val settings: JsonElement? = null,
)

/**
 * Parameters of the topology generator; [seed] `null` generates a new random topology every time.
 *
 * @property name name of the generated topology.
 * @property clusterCount exact number of clusters of galaxies; positive.
 * @property meanGalaxySize mean number of routers in a galaxy; positive.
 * @property meanClusterSize mean number of galaxies in a cluster; positive.
 * @property seed seed for a repeatable topology; `null` = random.
 */
@Serializable
data class TopologyRequest(
    val name: String = "galaxy-universe",
    val clusterCount: Int = 4,
    val meanGalaxySize: Double = 12.0,
    val meanClusterSize: Double = 2.0,
    val seed: Long? = null,
)

/**
 * Parameters of the network state generator; [seed] `null` generates a new random state every time.
 *
 * @property meanInterfaceLoad mean background utilization of the edge ports, in `0.0..1.0`.
 * @property streamCount exact number of multicast streams; not negative.
 * @property meanStreamBandwidth mean layer-3 bandwidth of a stream; positive.
 * @property meanSubscribersPerStream mean number of receivers of a stream; positive (each stream gets at least two).
 * @property meanReplicationPointsPerStream mean number of replication points of a stream's tree; at least 1.
 * @property seed seed for a repeatable state; `null` = random.
 */
@Serializable
data class StateRequest(
    val meanInterfaceLoad: Double = 0.4,
    val streamCount: Int = 100,
    @Serializable(with = BandwidthCodec::class)
    val meanStreamBandwidth: Bandwidth = 20.mbps,
    val meanSubscribersPerStream: Double = 6.0,
    val meanReplicationPointsPerStream: Double = 2.0,
    val seed: Long? = null,
)

/**
 * [POST /session/step]: apply one action. Exactly one of [actionIndex] and [action] must be given.
 *
 * @property actionIndex an index into the session's action space (see `GET /session/actions`).
 * @property action an [ActionCodec] object, for actions outside the numbered space.
 * @property commit `false` evaluates the action without advancing the session (a what-if: the next step starts
 * from the same state again).
 */
@Serializable
data class StepRequest(
    val actionIndex: Int? = null,
    val action: JsonElement? = null,
    val commit: Boolean = true,
)

/**
 * [POST /session/calibrate] overrides; every `null` keeps the value from the session's settings
 * ([sk.open.mnetcast.jungle.simulator.api.session.SessionSettings]).
 *
 * @property target the typical change of the whole reward an action should make.
 * @property walks the number of random walks from the session's initial state.
 * @property walkLength the states visited per walk.
 * @property actionsPerState the random allowed actions sampled in every state of a walk.
 * @property seed the seed of the walks.
 */
@Serializable
data class CalibrateRequest(
    val target: Double? = null,
    val walks: Int? = null,
    val walkLength: Int? = null,
    val actionsPerState: Int? = null,
    val seed: Long? = null,
)

// ---------------------------------------------------------------- responses

/**
 * `GET /health`.
 *
 * @property status `ok` while the server is up.
 */
@Serializable
data class HealthInfo(
    val status: String = "ok",
)

/**
 * What [POST /sessions], `GET /session` and `POST /session/reset` return; the session's id is in the
 * `Session-Id` header of the response, and the state's evaluation figures are in `GET /session/state`.
 *
 * @property topology name of the session's topology.
 * @property routers number of routers.
 * @property links number of links.
 * @property rendezvousPointCandidates number of routers configured as candidate rendezvous points.
 * @property streams number of multicast streams in the current state.
 * @property version number of committed steps since the session was created or last reset.
 * @property calibrated `true` once the reward weights have been calibrated.
 */
@Serializable
data class SessionInfo(
    val topology: String,
    val routers: Int,
    val links: Int,
    val rendezvousPointCandidates: Int,
    val streams: Int,
    val version: Long,
    val calibrated: Boolean,
)

/**
 * One session of `GET /sessions`. The list covers many sessions, so their ids are in the body.
 *
 * @property id the session's id, to send in the `Session-Id` header.
 * @property info the session.
 */
@Serializable
data class SessionEntry(
    val id: String,
    val info: SessionInfo,
)

/**
 * `GET /session/topology`.
 *
 * @property name name of the topology.
 * @property rendezvousPointCandidates ids of the routers configured as candidate rendezvous points.
 * @property routers the routers, in the order of the observation's router rows.
 * @property links the links, in the order of the observation's link rows (two rows per link).
 */
@Serializable
data class TopologyInfo(
    val name: String,
    val rendezvousPointCandidates: List<String>,
    val routers: List<RouterInfo>,
    val links: List<LinkInfo>,
)

/**
 * One router of a [TopologyInfo].
 *
 * @property id router id, unique within the topology.
 * @property site the building (point of presence) the router stands in; `null` = unknown.
 * @property rendezvousPointCandidate `true` if the router may serve as a stream's rendezvous point.
 * @property interfaces the router's interfaces, over all its slots.
 */
@Serializable
data class RouterInfo(
    val id: String,
    val site: String?,
    val rendezvousPointCandidate: Boolean,
    val interfaces: List<InterfaceInfo>,
)

/**
 * One interface of a [RouterInfo]; [linked] `false` marks an edge port (source, receiver or host).
 *
 * @property name interface name, unique within the router (e.g. `eth1/0`).
 * @property speedBps physical line rate in one direction, bit/s.
 * @property shapingRateBps port shaper, the most the port sends in total, bit/s; `null` = the full [speedBps].
 * @property subscribers subscribers (households, users) behind an edge port; 0 = none or unknown.
 * @property transitProvider name of the outside network a transit port connects to; `null` for an ordinary port.
 * @property linked `true` if a link is attached to the interface.
 */
@Serializable
data class InterfaceInfo(
    val name: String,
    val speedBps: Long,
    val shapingRateBps: Long?,
    val subscribers: Int,
    val transitProvider: String?,
    val linked: Boolean,
)

/**
 * One link of a [TopologyInfo]; [metricFromA] and [metricFromB] are the effective routing costs of the two directions.
 *
 * @property id link id, unique within the topology.
 * @property a one endpoint, as `router:interface`.
 * @property b the other endpoint, as `router:interface`.
 * @property capacityBps capacity of the link (the slower of its two ports), bit/s.
 * @property delay propagation and transmission-equipment delay, as a duration string.
 * @property metricFromA routing cost of sending from [a] to [b].
 * @property metricFromB routing cost of sending from [b] to [a].
 * @property bundle id of the link bundle the link is a member of; `null` = standalone link.
 */
@Serializable
data class LinkInfo(
    val id: String,
    val a: String,
    val b: String,
    val capacityBps: Long,
    val delay: String,
    val metricFromA: Int,
    val metricFromB: Int,
    val bundle: String?,
)

/**
 * `GET /session/state`: the current state and its evaluation.
 *
 * @property version the session's version the state belongs to.
 * @property streams number of multicast streams.
 * @property viewers viewers of all streams (the same as [NetworkSummaryInfo.viewers]).
 * @property summary the network-wide figures of the state.
 * @property policy the routers' multicast configuration in the state.
 */
@Serializable
data class StateInfo(
    val version: Long,
    val streams: Int,
    val viewers: Long,
    val summary: NetworkSummaryInfo,
    val policy: MulticastPolicyInfo,
)

/**
 * The network-wide figures of [sk.open.mnetcast.jungle.simulator.runtime.networkSummary].
 *
 * @property maxLinkUtilization highest egress utilization of a port with a link; 0 without links.
 * @property p95LinkUtilization 95th percentile (nearest rank) of the egress utilizations of ports with a link.
 * @property multicastLinkBandwidthBps multicast on all links (bandwidth × hops of all trees), bit/s; lower means
 * more efficient trees.
 * @property activeRendezvousPoints routers that are the rendezvous point of at least one stream.
 * @property viewers viewers of all streams.
 * @property lostViewers viewers' worth of lost streams: each viewer weighted by its loss rate.
 * @property viewerLossRate [lostViewers] / [viewers]; 0 without viewers.
 * @property viewersOverBudget viewers not getting their stream within its delay budget, unreached ones included.
 * @property unprotectedViewers viewers that a single link or transit-router failure would cut off until the network
 * re-converges.
 * @property minReplicationHeadroom smallest `1 − replication utilization` of a replicating router; negative when
 * overloaded, 1 if no router replicates.
 * @property minStateTableHeadroom smallest `1 − state-table utilization` of a router with multicast state; negative
 * when the tables overflow, 1 if no router holds state.
 * @property maxUtilization highest utilization of any link (egress), router fabric or replication engine: what the
 * headroom term of the reward compares with its threshold.
 */
@Serializable
data class NetworkSummaryInfo(
    val maxLinkUtilization: Double,
    val p95LinkUtilization: Double,
    val multicastLinkBandwidthBps: Long,
    val activeRendezvousPoints: List<String>,
    val viewers: Long,
    val lostViewers: Double,
    val viewerLossRate: Double,
    val viewersOverBudget: Long,
    val unprotectedViewers: Long,
    val minReplicationHeadroom: Double,
    val minStateTableHeadroom: Double,
    val maxUtilization: Double,
)

/**
 * The routers' multicast configuration ([sk.open.mnetcast.jungle.simulator.runtime.MulticastPolicy]); thresholds in bit/s.
 *
 * @property mofrr routers with multicast-only fast reroute on: they keep a standby copy of every unidirectional tree.
 * @property sptThresholds per last-hop router, the stream bandwidth above which it switches from the shared to the
 * shortest-path tree (0 = every stream); routers not listed never switch.
 * @property rpfOverrides static RPF routes.
 */
@Serializable
data class MulticastPolicyInfo(
    val mofrr: List<String>,
    val sptThresholds: Map<String, Long>,
    val rpfOverrides: List<RpfOverrideInfo>,
)

/**
 * One static RPF route.
 *
 * @property router router the route is configured on.
 * @property upstream router the lookup is for: a source's router, or a rendezvous point.
 * @property neighbor adjacent router to send joins to and accept the stream from, instead of the unicast next hop.
 */
@Serializable
data class RpfOverrideInfo(
    val router: String,
    val upstream: String,
    val neighbor: String,
)

/**
 * One stream of `GET /session/streams`; [index] is its row in the observation's stream table.
 *
 * @property index position of the stream in the state.
 * @property id stream id, unique within the state.
 * @property group multicast group address.
 * @property source source address of (S,G) state; `null` if not given.
 * @property bandwidthBps average layer-3 rate, bit/s.
 * @property packetSizeBytes average layer-3 packet size, bytes.
 * @property dscp DSCP marking (0..63); decides the egress queue.
 * @property maxDelay delay budget, as a duration string; `null` = no budget.
 * @property viewers viewers behind all receivers; 0 without an intent.
 * @property receivers number of receiver ports; 0 without an intent.
 * @property sourcePort edge port the stream enters on, as `router:interface`; `null` without an intent.
 * @property rendezvousPoint router the shared tree runs through; `null` on a shortest-path tree or without an intent.
 * @property bidirectional `true` on a bidirectional shared tree (Bidir-PIM).
 * @property treeRouters number of routers with a forwarding entry for the stream.
 * @property replicationPoints routers where the tree's paths to the receivers split.
 */
@Serializable
data class StreamInfo(
    val index: Int,
    val id: String,
    val group: String,
    val source: String?,
    val bandwidthBps: Long,
    val packetSizeBytes: Long,
    val dscp: Int,
    val maxDelay: String?,
    val viewers: Int,
    val receivers: Int,
    val sourcePort: String?,
    val rendezvousPoint: String?,
    val bidirectional: Boolean,
    val treeRouters: Int,
    val replicationPoints: List<String>,
)

/**
 * `GET /session/streams/{streamId}`: one stream in full, with its evaluation.
 *
 * @property index position of the stream in the state: its row in the observation's stream table.
 * @property id stream id, unique within the state.
 * @property group multicast group address.
 * @property source source address of (S,G) state; `null` if not given.
 * @property bandwidthBps average layer-3 rate, bit/s.
 * @property packetSizeBytes average layer-3 packet size, bytes.
 * @property dscp DSCP marking (0..63); decides the egress queue.
 * @property burstBytes token-bucket depth where the stream enters the network: the most it sends above its average
 * rate, bytes.
 * @property peakRateBps the fastest the stream sends while bursting, bit/s; `null` = line rate.
 * @property maxDelay delay budget, as a duration string; `null` = no budget.
 * @property intent what the stream should do; `null` for a stream known only by its forwarding state.
 * @property forwarding the stream's forwarding entries, one per router of its tree.
 * @property controlState PIM state the stream keeps on routers beyond [forwarding] (shared trees only).
 * @property quality per-receiver figures of the stream's delay report.
 * @property errors number of findings of severity `ERROR`.
 * @property warnings number of findings of severity `WARNING`.
 * @property findings problems found on the way; `null` unless asked for (`?findings=true`).
 */
@Serializable
data class StreamDetailInfo(
    val index: Int,
    val id: String,
    val group: String,
    val source: String?,
    val bandwidthBps: Long,
    val packetSizeBytes: Long,
    val dscp: Int,
    val burstBytes: Long,
    val peakRateBps: Long?,
    val maxDelay: String?,
    val intent: IntentInfo?,
    val forwarding: List<ForwardingEntryInfo>,
    val controlState: List<ControlStateInfo>,
    val quality: List<ReceiverQualityInfo>,
    val errors: Int,
    val warnings: Int,
    val findings: List<FindingInfo>?,
)

/**
 * What a stream should do: where it enters, who wants it, which tree carries it ([sk.open.mnetcast.jungle.simulator.runtime.MulticastIntent]).
 *
 * @property sourcePort edge port the stream enters on, as `router:interface`.
 * @property receivers edge ports that want the stream, as `router:interface`.
 * @property viewers per receiver port, the subscribers watching the stream behind it; a receiver not listed has one.
 * @property rendezvousPoint router the shared tree runs through; `null` = shortest-path tree from the source.
 * @property bidirectional `true` to carry the stream on a bidirectional shared tree (Bidir-PIM).
 */
@Serializable
data class IntentInfo(
    val sourcePort: String,
    val receivers: List<String>,
    val viewers: Map<String, Int>,
    val rendezvousPoint: String?,
    val bidirectional: Boolean,
)

/**
 * One router's forwarding state for a stream ([sk.open.mnetcast.jungle.simulator.runtime.MulticastForwardingEntry]).
 *
 * @property router router holding the state.
 * @property incoming interface the stream arrives on (the RPF interface, or the edge port of a connected source).
 * @property outgoing interfaces the stream is replicated to.
 * @property kind the routing entry the state belongs to: `SOURCE_SPECIFIC` (S,G), `SHARED` (*,G) or `GROUP_RANGE`
 * (*,G/M of a bidirectional tree).
 * @property standby MoFRR's second incoming interface, receiving a standby copy; `null` = none.
 */
@Serializable
data class ForwardingEntryInfo(
    val router: String,
    val incoming: String,
    val outgoing: List<String>,
    val kind: String,
    val standby: String?,
)

/**
 * PIM state a stream keeps on a router without being forwarded there ([sk.open.mnetcast.jungle.simulator.runtime.MulticastControlState]).
 *
 * @property router router holding the state.
 * @property kind `SHARED` for (*,G) join state, `SOURCE_SPECIFIC` for (S,G,rpt) prune state.
 * @property outgoing interfaces of the (*,G) state; empty for prune state.
 */
@Serializable
data class ControlStateInfo(
    val router: String,
    val kind: String,
    val outgoing: List<String>,
)

/**
 * How one receiver gets a stream; delays in nanoseconds, `null` where infinite (an unreached receiver).
 *
 * @property receiver the receiver port, as `router:interface`.
 * @property reached `false` for a receiver that the tree does not reach.
 * @property expectedDelayNanos expected delay from the first router of the tree to the receiver port.
 * @property jitterNanos delay variation at the receiver port.
 * @property lossRate share of the stream's packets lost on the way, in `0..1`; 1 if not [reached].
 * @property viewers subscribers watching the stream behind the receiver: its weight in the reward.
 * @property withinBudget `true` if the receiver is reached within the stream's delay budget (or the stream has none).
 */
@Serializable
data class ReceiverQualityInfo(
    val receiver: String,
    val reached: Boolean,
    val expectedDelayNanos: Double?,
    val jitterNanos: Double?,
    val lossRate: Double,
    val viewers: Int,
    val withinBudget: Boolean,
)

/**
 * One problem found on a stream's way ([sk.open.mnetcast.jungle.simulator.runtime.QosFinding]).
 *
 * @property code what the problem is ([sk.open.mnetcast.jungle.simulator.runtime.FindingCode] name); also defines
 * the meaning of [magnitude].
 * @property severity how serious it is: `WARNING` or `ERROR`.
 * @property at the interface where it happens, as `router:interface`.
 * @property magnitude size of the problem, usually a loss rate; `null` when it is infinite.
 * @property message human-readable description.
 */
@Serializable
data class FindingInfo(
    val code: String,
    val severity: String,
    val at: String,
    val magnitude: Double?,
    val message: String,
)

/**
 * `GET /session/actions`: the numbered action space.
 *
 * @property size number of actions.
 * @property actions every action, at its index.
 */
@Serializable
data class ActionsInfo(
    val size: Int,
    val actions: List<ActionInfo>,
)

/**
 * `POST /session/observe`: one feature table of an [sk.open.mnetcast.jungle.simulator.env.Observation].
 *
 * @property names feature names, one per column.
 * @property rows number of rows.
 * @property columns number of features per row.
 * @property values `rows × columns` values, row by row.
 */
@Serializable
data class FeatureTableInfo(
    val names: List<String>,
    val rows: Int,
    val columns: Int,
    val values: List<Float>,
)

/**
 * `POST /session/observe`: what an agent sees of the current state. Rows follow the fixed orders documented
 * on [sk.open.mnetcast.jungle.simulator.env.Observation].
 *
 * @property routers features per router.
 * @property links features per link direction: row `2i` from `links[i].a` to `links[i].b`, row `2i + 1` back.
 * @property streams features per stream.
 * @property global network-wide features, one row.
 * @property linkEnds per link direction, the router rows it goes from and to: `[from0, to0, from1, to1, …]`.
 * @property streamSources per stream, the router row of its source; -1 without an intent.
 * @property streamRendezvousPoints per stream, the router row of its rendezvous point; -1 on a source tree.
 * @property treeEntries the stream × router incidence of the forwarding trees: `[stream0, router0, stream1, …]`, one
 * pair per forwarding entry.
 * @property treeFanOut per pair of [treeEntries], the entry's number of outgoing interfaces.
 * @property rpfOverrides the static RPF routes in force: `[router0, upstream0, neighbor0, router1, …]`, the router rows
 * of where the route is set, where it leads to and the next router on the way.
 */
@Serializable
data class ObservationInfo(
    val routers: FeatureTableInfo,
    val links: FeatureTableInfo,
    val streams: FeatureTableInfo,
    val global: FeatureTableInfo,
    val linkEnds: List<Int>,
    val streamSources: List<Int>,
    val streamRendezvousPoints: List<Int>,
    val treeEntries: List<Int>,
    val treeFanOut: List<Int>,
    val rpfOverrides: List<Int>,
)

/**
 * `POST /session/mask`: which of the action space's actions are allowed in the current state.
 *
 * @property size number of actions.
 * @property mask `mask[i]` is `true` when action `i` is allowed.
 * @property reasons why each masked action is masked (index as string, [sk.open.mnetcast.jungle.simulator.env.MaskReason]
 * name); only with `?reasons=true`.
 */
@Serializable
data class MaskInfo(
    val size: Int,
    val mask: List<Boolean>,
    val reasons: Map<String, String>? = null,
)

/**
 * `POST /session/step`: one action carried out.
 *
 * @property version the session's version after the step; unchanged by a what-if.
 * @property committed `true` if the session moved to the new state, `false` for a what-if.
 * @property action the action carried out.
 * @property reward the reward of the new state, reached by the action.
 * @property reconfiguration what the action changed in the routers.
 * @property metrics the network-wide figures of the new state.
 */
@Serializable
data class TransitionInfo(
    val version: Long,
    val committed: Boolean,
    val action: ActionInfo,
    val reward: RewardInfo,
    val reconfiguration: ReconfigurationInfo,
    val metrics: NetworkSummaryInfo,
)

/**
 * The reward of a state, term by term; [total] is the reward (0 is best, never positive). Every term is a penalty
 * already multiplied by its weight.
 *
 * @property loss α term: viewer-weighted loss.
 * @property delay β term: viewer-weighted delay above budget.
 * @property jitter γ term: viewer-weighted jitter.
 * @property efficiency δ term: multicast bandwidth on links.
 * @property headroom ε term: highest utilization above the headroom threshold.
 * @property reconfiguration ζ term: routers the action changed.
 * @property protection η term: unprotected viewers.
 * @property switchover θ term: quality during the switchover windows of the failure scenarios.
 * @property total minus the sum of all terms.
 */
@Serializable
data class RewardInfo(
    val loss: Double,
    val delay: Double,
    val jitter: Double,
    val efficiency: Double,
    val headroom: Double,
    val reconfiguration: Double,
    val protection: Double,
    val switchover: Double,
    val total: Double,
)

/**
 * What an action changed in the routers ([sk.open.mnetcast.jungle.simulator.env.Reconfiguration]).
 *
 * @property changedStreams ids of the streams whose forwarding or control state changed, appeared or went away.
 * @property changedRouters routers with any change: forwarding entries, control state, or configuration.
 * @property addedEntries forwarding entries on routers that had none for the stream before.
 * @property removedEntries forwarding entries gone from routers that now have none for the stream.
 * @property modifiedEntries forwarding entries present before and after but different.
 * @property controlStateChanges control state entries added, removed or changed.
 * @property configuredRouters routers whose static RPF routes, SPT threshold or MoFRR setting changed.
 */
@Serializable
data class ReconfigurationInfo(
    val changedStreams: List<String>,
    val changedRouters: List<String>,
    val addedEntries: Int,
    val removedEntries: Int,
    val modifiedEntries: Int,
    val controlStateChanges: Int,
    val configuredRouters: List<String>,
)

/**
 * `POST /session/calibrate`: the calibrated reward weights and what the calibration measured.
 *
 * @property weights the calibrated weights, now the session's.
 * @property change per term (`RewardTerm` name), the root mean square of the change a sampled action made to it at
 * weight 1: the scale its weight divides by.
 * @property uncalibrated terms no sampled action changed; they keep the session's weight.
 * @property transitions number of actions sampled.
 */
@Serializable
data class CalibrationInfo(
    val weights: RewardWeights,
    val change: Map<String, Double>,
    val uncalibrated: List<String>,
    val transitions: Int,
)

/**
 * An error response.
 *
 * @property status the HTTP status code.
 * @property message what went wrong.
 */
@Serializable
data class ApiError(
    val status: Int,
    val message: String,
)

/**
 * One action as the API writes and reads it: `type` names the action (the [EnvironmentAction] class name), the other
 * fields are its arguments, only those the action has:
 *
 * | `type`                | arguments                                       |
 * |-----------------------|-------------------------------------------------|
 * | `NoOp`                | none                                            |
 * | `UseSourceTree`       | `streamId`                                      |
 * | `MoveRendezvousPoint` | `streamId`, `rendezvousPoint`                   |
 * | `SetBidirectional`    | `streamId`, `enabled`                           |
 * | `SetMofrr`            | `router`, `enabled`                             |
 * | `SetSptThreshold`     | `router`, `threshold` (`null` = never switch)   |
 * | `SetRpfOverride`      | `router`, `upstream`, `neighbor`                |
 * | `RemoveRpfOverride`   | `router`, `upstream`                            |
 *
 * @property index the action's number in the [sk.open.mnetcast.jungle.simulator.env.ActionSpace]; -1 when it is
 * reported outside the space (an explicit action that the space does not number).
 * @property type the action's class name.
 */
@Serializable
data class ActionInfo(
    val index: Int,
    val type: String,
    val streamId: String? = null,
    val rendezvousPoint: String? = null,
    val router: String? = null,
    val enabled: Boolean? = null,
    @Serializable(with = BandwidthCodec::class)
    val threshold: Bandwidth? = null,
    val upstream: String? = null,
    val neighbor: String? = null,
)

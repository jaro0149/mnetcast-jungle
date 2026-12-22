package sk.open.mnetcast.jungle.simulator.api

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonElement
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
 * [POST /sessions/{id}/calibrate]).
 */
@Serializable
data class CreateSessionRequest(
    val topology: TopologyRequest = TopologyRequest(),
    val state: StateRequest = StateRequest(),
    val failureScenarios: List<FailureScenario> = emptyList(),
    val calibrate: CalibrateRequest? = null,
)

/** Parameters of the topology generator; [seed] `null` generates a new random topology every time. */
@Serializable
data class TopologyRequest(
    val name: String = "galaxy-universe",
    val clusterCount: Int = 4,
    val meanGalaxySize: Double = 12.0,
    val meanClusterSize: Double = 2.0,
    val seed: Long? = null,
)

/** Parameters of the network state generator; [seed] `null` generates a new random state every time. */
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
 * [POST /sessions/{id}/step]: apply one action. Exactly one of [actionIndex] and [action] must be given.
 *
 * @property actionIndex an index into the session's action space (see `GET /sessions/{id}/actions`).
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
 * [POST /sessions/{id}/calibrate] overrides; every `null` keeps the value from the server's settings
 * (`MNETCAST_ENV_REWARD_CALIBRATION_*` variables).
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

/** `GET /health`. */
@Serializable
data class HealthInfo(
    val status: String = "ok",
)

/** What [POST /sessions] and `GET /sessions/{id}` return; the state's evaluation figures are in `GET .../state`. */
@Serializable
data class SessionInfo(
    val id: String,
    val topology: String,
    val routers: Int,
    val links: Int,
    val rendezvousPointCandidates: Int,
    val streams: Int,
    val version: Long,
    val calibrated: Boolean,
)

/** `GET /sessions/{id}/topology`. */
@Serializable
data class TopologyInfo(
    val name: String,
    val rendezvousPointCandidates: List<String>,
    val routers: List<RouterInfo>,
    val links: List<LinkInfo>,
)

/** One router of a [TopologyInfo]. */
@Serializable
data class RouterInfo(
    val id: String,
    val site: String?,
    val rendezvousPointCandidate: Boolean,
    val interfaces: List<InterfaceInfo>,
)

/** One interface of a [RouterInfo]; [linked] `false` marks an edge port (source, receiver or host). */
@Serializable
data class InterfaceInfo(
    val name: String,
    val speedBps: Long,
    val shapingRateBps: Long?,
    val subscribers: Int,
    val transitProvider: String?,
    val linked: Boolean,
)

/** One link of a [TopologyInfo]; [metricFromA] and [metricFromB] are the effective routing costs of the two directions. */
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

/** `GET /sessions/{id}/state`: the current state and its evaluation. */
@Serializable
data class StateInfo(
    val version: Long,
    val streams: Int,
    val viewers: Long,
    val summary: NetworkSummaryInfo,
    val policy: MulticastPolicyInfo,
)

/** The network-wide figures of [sk.open.mnetcast.jungle.simulator.runtime.NetworkState.networkSummary]. */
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

/** The routers' multicast configuration ([sk.open.mnetcast.jungle.simulator.runtime.MulticastPolicy]); thresholds in bit/s. */
@Serializable
data class MulticastPolicyInfo(
    val mofrr: List<String>,
    val sptThresholds: Map<String, Long>,
    val rpfOverrides: List<RpfOverrideInfo>,
)

/** One static RPF route. */
@Serializable
data class RpfOverrideInfo(
    val router: String,
    val upstream: String,
    val neighbor: String,
)

/** One stream of `GET /sessions/{id}/streams`; [index] is its row in the observation's stream table. */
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
 * `GET /sessions/{id}/streams/{streamId}`: one stream in full, with its evaluation.
 *
 * @property quality per-receiver figures of the stream's delay report.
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

/** What a stream should do: where it enters, who wants it, which tree carries it ([sk.open.mnetcast.jungle.simulator.runtime.MulticastIntent]). */
@Serializable
data class IntentInfo(
    val sourcePort: String,
    val receivers: List<String>,
    val viewers: Map<String, Int>,
    val rendezvousPoint: String?,
    val bidirectional: Boolean,
)

/** One router's forwarding state for a stream ([sk.open.mnetcast.jungle.simulator.runtime.MulticastForwardingEntry]). */
@Serializable
data class ForwardingEntryInfo(
    val router: String,
    val incoming: String,
    val outgoing: List<String>,
    val kind: String,
    val standby: String?,
)

/** PIM state a stream keeps on a router without being forwarded there ([sk.open.mnetcast.jungle.simulator.runtime.MulticastControlState]). */
@Serializable
data class ControlStateInfo(
    val router: String,
    val kind: String,
    val outgoing: List<String>,
)

/** How one receiver gets a stream; delays in nanoseconds, `null` where infinite (an unreached receiver). */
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

/** One problem found on a stream's way ([sk.open.mnetcast.jungle.simulator.runtime.QosFinding]). */
@Serializable
data class FindingInfo(
    val code: String,
    val severity: String,
    val at: String,
    val magnitude: Double,
    val message: String,
)

/** `GET /sessions/{id}/actions`: the numbered action space. */
@Serializable
data class ActionsInfo(
    val size: Int,
    val actions: List<ActionInfo>,
)

/** `POST /sessions/{id}/observe`: one feature table of an [sk.open.mnetcast.jungle.simulator.env.Observation]. */
@Serializable
data class FeatureTableInfo(
    val names: List<String>,
    val rows: Int,
    val columns: Int,
    val values: FloatArray,
)

/**
 * `POST /sessions/{id}/observe`: what an agent sees of the current state. Rows follow the fixed orders documented
 * on [sk.open.mnetcast.jungle.simulator.env.Observation].
 */
@Serializable
data class ObservationInfo(
    val routers: FeatureTableInfo,
    val links: FeatureTableInfo,
    val streams: FeatureTableInfo,
    val global: FeatureTableInfo,
    val linkEnds: IntArray,
    val streamSources: IntArray,
    val streamRendezvousPoints: IntArray,
    val treeEntries: IntArray,
    val treeFanOut: IntArray,
)

/**
 * `POST /sessions/{id}/mask`: which of the action space's actions are allowed in the current state.
 *
 * @property mask `mask[i]` is `true` when action `i` is allowed.
 * @property reasons why each masked action is masked (index as string, [sk.open.mnetcast.jungle.simulator.env.MaskReason]
 * name); only with `?reasons=true`.
 */
@Serializable
data class MaskInfo(
    val size: Int,
    val mask: BooleanArray,
    val reasons: Map<String, String>? = null,
)

/** `POST /sessions/{id}/step`: one action carried out. */
@Serializable
data class TransitionInfo(
    val version: Long,
    val committed: Boolean,
    val action: ActionInfo,
    val reward: RewardInfo,
    val reconfiguration: ReconfigurationInfo,
    val metrics: NetworkSummaryInfo,
)

/** The reward of a state, term by term; [total] is the reward (0 is best, never positive). */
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

/** What an action changed in the routers ([sk.open.mnetcast.jungle.simulator.env.Reconfiguration]). */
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

/** `POST /sessions/{id}/calibrate`: the calibrated reward weights and what the calibration measured. */
@Serializable
data class CalibrationInfo(
    val weights: RewardWeights,
    val change: Map<String, Double>,
    val uncalibrated: List<String>,
    val transitions: Int,
)

/** An error response: [status] the HTTP status, [message] what went wrong. */
@Serializable
data class ApiError(
    val status: Int,
    val message: String,
)

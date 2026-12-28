package sk.open.mnetcast.jungle.simulator.settings

import kotlinx.serialization.Serializable
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction
import sk.open.mnetcast.jungle.simulator.routing.FlowKey
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds

/**
 * Consistent, reusable policy for each [sk.open.mnetcast.jungle.simulator.env.MulticastEnvironment].
 *
 * @property actionMaskLookahead mask every action by building its trees first
 * ([sk.open.mnetcast.jungle.simulator.env.ActionMasker.lookahead]).
 * @property actionMaskOverridesBehindLoss allow static RPF routes only directly behind an overloaded link, and only without
 * cutting receivers off ([sk.open.mnetcast.jungle.simulator.env.ActionMasker.overridesBehindLoss]).
 */
@Serializable
data class EnvironmentSettings(
    val actionSpace: ActionSpaceSettings = ActionSpaceSettings(),
    val rewardWeights: RewardWeights = RewardWeights(),
    val calibration: RewardCalibrationSettings = RewardCalibrationSettings(),
    val routingTieBreak: EcmpTieBreak = EcmpTieBreak.HIGHEST_NEIGHBOR,
    val exactControlPlane: Boolean = false,
    val actionMaskLookahead: Boolean = false,
    val actionMaskOverridesBehindLoss: Boolean = false,
    @Serializable(with = DurationSerializer::class)
    val observationDelayScale: Duration = 100.milliseconds,
)

/**
 * Which levers an [sk.open.mnetcast.jungle.simulator.env.ActionSpace] offers.
 *
 * @property noOp include [EnvironmentAction.NoOp] (index 0).
 * @property treeActions per stream: [EnvironmentAction.UseSourceTree] and a [EnvironmentAction.MoveRendezvousPoint]
 * to every RP candidate.
 * @property bidirectional per stream: [EnvironmentAction.SetBidirectional] on and off (needs [treeActions] to be useful).
 * @property mofrr per router: [EnvironmentAction.SetMofrr] on and off.
 * @property sptThresholds the thresholds a last-hop router (one with endpoint ports) can be set to with
 * [EnvironmentAction.SetSptThreshold]; `null` = never switch, [Bandwidth.ZERO] = switch every stream. Empty: no SPT actions.
 * @property rpfOverrides per router, upstream and adjacent neighbor: [EnvironmentAction.SetRpfOverride]; per router and upstream:
 * [EnvironmentAction.RemoveRpfOverride]. Upstreams are the routers of the streams' sources and the RP candidates, the only routers
 * an RPF lookup is made towards.
 */
@Serializable
data class ActionSpaceSettings(
    val noOp: Boolean = true,
    val treeActions: Boolean = true,
    val bidirectional: Boolean = true,
    val mofrr: Boolean = true,
    @Serializable(with = NullableBandwidthListSerializer::class)
    val sptThresholds: List<Bandwidth?> = listOf(null, Bandwidth.ZERO),
    val rpfOverrides: Boolean = true,
)

/**
 * How a router picks one of several equal-cost next hops.
 *
 * Unicast traffic is spread over all of them; a multicast stream, however, must arrive on exactly one
 * interface (RPF), so one is chosen per stream.
 */
@Serializable
enum class EcmpTieBreak {
    /**
     * The neighbor with the highest address, for every flow, as classic PIM does: the highest
     * [sk.open.mnetcast.jungle.simulator.model.NetworkInterface.address] at the neighbor's end of the adjacency (of any working member
     * of a bundle). Neighbors without addresses rank below those with one, and among themselves by router id. All
     * streams towards one source share the same path.
     */
    HIGHEST_NEIGHBOR,

    /** A neighbor chosen by the [FlowKey.hash] (PIM ECMP multipath): streams spread over the equal-cost paths. */
    FLOW_HASH,
}

package sk.open.mnetcast.jungle.simulator.settings

import kotlinx.serialization.Serializable
import sk.open.mnetcast.jungle.simulator.model.Defaults
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.PacketRate
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.kpps
import kotlin.time.Duration
import kotlin.time.Duration.Companion.microseconds
import kotlin.time.Duration.Companion.nanoseconds

/**
 * Variation of router settings around the model defaults.
 *
 * Numeric settings move in whole steps: `default x (1 + offset x step)`, where the offset is a Gaussian with
 * [offsetStandardDeviation], rounded and clamped to -2..2, so the default is the most common value. Enumerated
 * settings move to a neighbouring value the same way, with [enumStandardDeviation]. Capacities never fall below
 * what the router's ports need.
 *
 * @property offsetStandardDeviation spread of the step offsets of numeric settings.
 * @property enumStandardDeviation spread of the index offsets of enumerated settings (scheduler, congestion
 * management, fabric priority, replication architecture, VOQ multicast queueing).
 * @property capacityStep step of fabric bandwidth, forwarding and replication rates and buffer sizes.
 * @property parameterStep step of per-port buffer guarantees, the buffer alpha, fabric speedup, QoS weights and
 * queue shaping fractions.
 * @property baselineLatencyStep step of the router's baseline latency.
 * @property fabricLatencyStep step of the fabric latency of multi-engine routers (default 2 us).
 * @property coreVoqBufferProbability chance that an engine of a core or bridge router has a deep VOQ buffer
 * instead of an on-chip shared buffer.
 * @property voqBufferProbability the same for the other routers.
 * @property roleHardwareModelProbability chance that a non-core router is labelled with a role-specific hardware
 * model. A label only.
 * @property roleQosProbability chance that a router's QoS policy uses its role profile: extra DSCP values and, on
 * access and transport routers, a shaped strict-priority video queue.
 * @property coreRendezvousPointProbability chance that a core router is a rendezvous point candidate. The first
 * core router always is, so every generated topology has at least one.
 * @property rendezvousPointProbability the same for transport and bridge routers; access and island routers
 * never are.
 * @property multicastRouteLimit typical number of multicast routes a core, transport or bridge router can hold;
 * varied with [capacityStep]. Lower it to make state limits bind for the generated number of streams.
 * @property multicastOutgoingInterfaceLimit the same for outgoing-interface entries.
 * @property accessMulticastStateShare share of both limits that access and island routers get (smaller boxes).
 * @property softwareReplicationProbability chance that an access or island router replicates multicast in software
 * ([sk.open.mnetcast.jungle.simulator.model.MulticastReplication.softwareLatency]); 0 = never (the default; then no random draw
 * is made, so seeds give the same topologies as without this setting).
 * @property softwareReplicationLatency CPU-path latency of such a router.
 * @property softwareReplicationJitter standard deviation of that latency on an idle CPU.
 * @property softwareReplicationThroughput replication throughput ceiling of such a router.
 * @property softwareReplicationRate replication rate ceiling of such a router.
 */
@Serializable
data class GalaxyRouterSettings(
    val offsetStandardDeviation: Double = 1.0,
    val enumStandardDeviation: Double = 0.7,
    val capacityStep: Double = 0.2,
    val parameterStep: Double = 0.25,
    @Serializable(with = DurationSerializer::class)
    val baselineLatencyStep: Duration = 100.nanoseconds,
    @Serializable(with = DurationSerializer::class)
    val fabricLatencyStep: Duration = 250.nanoseconds,
    val coreVoqBufferProbability: Double = 0.3,
    val voqBufferProbability: Double = 0.05,
    val roleHardwareModelProbability: Double = 0.18,
    val roleQosProbability: Double = 0.24,
    val coreRendezvousPointProbability: Double = 0.5,
    val rendezvousPointProbability: Double = 0.1,
    val multicastRouteLimit: Int = Defaults.MULTICAST_ROUTE_LIMIT,
    val multicastOutgoingInterfaceLimit: Int = Defaults.MULTICAST_OUTGOING_INTERFACE_LIMIT,
    val accessMulticastStateShare: Double = 0.25,
    val softwareReplicationProbability: Double = 0.0,
    @Serializable(with = DurationSerializer::class)
    val softwareReplicationLatency: Duration = 100.microseconds,
    @Serializable(with = DurationSerializer::class)
    val softwareReplicationJitter: Duration = 20.microseconds,
    @Serializable(with = BandwidthSerializer::class)
    val softwareReplicationThroughput: Bandwidth = 2.gbps,
    @Serializable(with = PacketRateSerializer::class)
    val softwareReplicationRate: PacketRate = 300.kpps,
) {
    init {
        require(offsetStandardDeviation.isFinite() && offsetStandardDeviation >= 0.0) { "Offset standard deviation must be >= 0" }
        require(enumStandardDeviation.isFinite() && enumStandardDeviation >= 0.0) { "Enum standard deviation must be >= 0" }
        require(capacityStep in 0.0..0.45) { "Capacity step must be in [0, 0.45] so two steps down stay positive" }
        require(parameterStep in 0.0..0.45) { "Parameter step must be in [0, 0.45] so two steps down stay positive" }
        require(!baselineLatencyStep.isNegative() && !fabricLatencyStep.isNegative()) { "Latency steps must not be negative" }
        requireFraction(coreVoqBufferProbability, "core VOQ buffer probability")
        requireFraction(voqBufferProbability, "VOQ buffer probability")
        requireFraction(roleHardwareModelProbability, "role hardware model probability")
        requireFraction(roleQosProbability, "role QoS probability")
        requireFraction(coreRendezvousPointProbability, "core rendezvous point probability")
        requireFraction(rendezvousPointProbability, "rendezvous point probability")
        require(multicastRouteLimit > 0 && multicastOutgoingInterfaceLimit > 0) { "Multicast state limits must be positive" }
        require(accessMulticastStateShare > 0.0 && accessMulticastStateShare <= 1.0) { "Access multicast state share must be in (0, 1]" }
        requireFraction(softwareReplicationProbability, "software replication probability")
        require(!softwareReplicationLatency.isNegative()) { "Software replication latency must not be negative" }
        require(!softwareReplicationJitter.isNegative()) { "Software replication jitter must not be negative" }
        require(softwareReplicationThroughput > Bandwidth.ZERO && softwareReplicationRate > PacketRate.ZERO) {
            "Software replication ceilings must be positive"
        }
    }
}

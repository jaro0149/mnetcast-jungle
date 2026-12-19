package sk.open.topology.builder

import sk.open.topology.model.Defaults
import sk.open.topology.model.InterfaceRef
import sk.open.topology.model.RouterId
import sk.open.topology.model.Topology
import sk.open.topology.runtime.InterfaceLoad
import sk.open.topology.runtime.MulticastForwardingEntry
import sk.open.topology.runtime.MulticastStream
import sk.open.topology.runtime.NetworkState
import sk.open.topology.runtime.TrafficProfile
import sk.open.topology.units.Bandwidth
import sk.open.topology.units.DataSize
import sk.open.topology.units.sum
import kotlin.time.Duration

/**
 * Entry point of the runtime-state DSL: builds a [NetworkState] snapshot for [topology]
 * and validates every reference against it ([NetworkState.validateAgainst]).
 *
 * Example:
 * ```
 * val state = networkState(topo) {
 *     // 2 Gbps (S,G) stream: source behind edge1:eth0/0, receivers behind edge2.
 *     stream("tv-ch1") {
 *         source = "10.1.0.10"
 *         group = "232.1.1.1"
 *         bandwidth = 2.gbps
 *         packetSize = 1316.bytes
 *         forward("edge1", from = "eth0/0", "eth1/0")              // towards core1
 *         forward("core1", from = "eth1/1", "eth1/2")              // towards edge2
 *         forward("edge2", from = "eth1/0", "eth0/0", "eth0/1")    // two receivers
 *     }
 *
 *     interfaceLoad("edge2", "eth0/0") { backgroundTraffic = 7.gbps }
 * }
 * ```
 *
 * @throws IllegalArgumentException if a stream is incomplete or a reference does not exist in [topology].
 */
fun networkState(
    topology: Topology,
    block: NetworkStateBuilder.() -> Unit,
): NetworkState = NetworkStateBuilder(topology).apply(block).build()

/** Top-level builder of a [NetworkState]. Obtain via [networkState]. */
@TopologyDsl
class NetworkStateBuilder internal constructor(
    private val topology: Topology,
) {
    private val streams = mutableListOf<MulticastStream>()
    private val interfaceLoads = LinkedHashMap<InterfaceRef, InterfaceLoad>()

    /**
     * Declares an active multicast stream with its forwarding tree.
     *
     * @param id stream id ([MulticastStream.id]), unique within the snapshot.
     * @param block stream settings; [StreamBuilder.group] and [StreamBuilder.bandwidth] are mandatory.
     */
    fun stream(
        id: String,
        block: StreamBuilder.() -> Unit,
    ) {
        streams += StreamBuilder(id).apply(block).build()
    }

    /**
     * Sets the load of one interface. Calling it again for the same interface replaces the previous value.
     *
     * ```
     * interfaceLoad("core1", "eth1/2") { backgroundTraffic = 40.gbps }
     * ```
     */
    fun interfaceLoad(
        routerId: RouterId,
        interfaceName: String,
        block: InterfaceLoadBuilder.() -> Unit,
    ) {
        interfaceLoads[InterfaceRef(routerId, interfaceName)] = InterfaceLoadBuilder().apply(block).build()
    }

    internal fun build() =
        NetworkState(topology.name, streams.toList(), interfaceLoads.toMap())
            .also { it.validateAgainst(topology) }
}

/**
 * Builder of one [MulticastStream]. Obtain via [NetworkStateBuilder.stream].
 *
 * @property id stream id; read-only.
 */
@TopologyDsl
class StreamBuilder internal constructor(
    val id: String,
) {
    /** Multicast group address ([MulticastStream.group]). **Mandatory.** */
    var group: String? = null

    /** Source address ([MulticastStream.source]); leave `null` for shared-tree (*,G) state. */
    var source: String? = null

    /** Average stream rate ([MulticastStream.bandwidth]). **Mandatory.** */
    var bandwidth: Bandwidth? = null

    /** Average packet size ([MulticastStream.packetSize]). Default: [Defaults.STREAM_PACKET_SIZE]. */
    var packetSize: DataSize = Defaults.STREAM_PACKET_SIZE

    /** DSCP marking ([MulticastStream.dscp]), selects the egress queue. Default: [Defaults.STREAM_DSCP] (AF41). */
    var dscp: Int = Defaults.STREAM_DSCP

    /** Token-bucket depth ([MulticastStream.burst]); `null` = one [packetSize], a perfectly paced stream. */
    var burst: DataSize? = null

    /** Fastest rate while bursting ([MulticastStream.peakRate]); `null` = no limit. */
    var peakRate: Bandwidth? = null

    /** Delay budget from the first router to each receiver port ([MulticastStream.maxDelay]); `null` = none. */
    var maxDelay: Duration? = null

    private val entries = mutableListOf<MulticastForwardingEntry>()

    /**
     * Adds the forwarding state of this stream on one router: packets arrive on [from] and are
     * replicated to every interface in [to]. Call once per router on the distribution tree.
     *
     * ```
     * forward("core1", from = "eth1/1", "eth1/2", "eth1/3")   // fan-out 2 on core1
     * ```
     *
     * @param routerId router holding the state.
     * @param from incoming interface name.
     * @param to outgoing interface names (at least one, not including [from]).
     */
    fun forward(
        routerId: RouterId,
        from: String,
        vararg to: String,
    ) {
        entries += MulticastForwardingEntry(routerId, from, to.toSet())
    }

    internal fun build() =
        MulticastStream(
            id = id,
            group = requireNotNull(group) { "Stream $id: group is required" },
            source = source,
            bandwidth = requireNotNull(bandwidth) { "Stream $id: bandwidth is required" },
            packetSize = packetSize,
            dscp = dscp,
            forwarding = entries.toList(),
            burst = burst ?: packetSize,
            peakRate = peakRate,
            maxDelay = maxDelay,
        )
}

/** Builder of an [InterfaceLoad]. Obtain via [NetworkStateBuilder.interfaceLoad]. All values default to idle. */
@TopologyDsl
class InterfaceLoadBuilder internal constructor() {
    /**
     * Total non-stream egress traffic competing with modelled streams ([InterfaceLoad.backgroundTraffic]).
     * `null` = the sum of the rates given with [background].
     */
    var backgroundTraffic: Bandwidth? = null

    /** Total non-stream receive traffic on this interface, besides multicast streams arriving on it. */
    var ingressBackgroundTraffic: Bandwidth = Bandwidth.ZERO

    /** Background traffic per queue id ([InterfaceLoad.backgroundByQueue]). Assign a map, or add entries with [background]. */
    var backgroundByQueue: Map<Int, TrafficProfile> = emptyMap()

    /**
     * Puts [rate] of background traffic with [burst] into queue [queueId], replacing an earlier value for
     * that queue. Background not given per queue is in the port's default queue.
     *
     * ```
     * backgroundTraffic = 7.gbps                         // total; 5.9 Gbps left for the default queue
     * background(1, 1.gbps, burst = 128.kilobytes)
     * background(2, 100.mbps, burst = 9.kilobytes)
     * ```
     */
    fun background(
        queueId: Int,
        rate: Bandwidth,
        burst: DataSize = DataSize.ZERO,
    ) {
        backgroundByQueue = backgroundByQueue + (queueId to TrafficProfile(rate, burst))
    }

    /**
     * Average layer-3 packet size of the background traffic ([InterfaceLoad.backgroundPacketSize]); `null` =
     * unknown, and the background does not count towards the router's forwarding load.
     */
    var backgroundPacketSize: DataSize? = null

    internal fun build() =
        InterfaceLoad(
            backgroundTraffic = backgroundTraffic ?: backgroundByQueue.values.map { it.rate }.sum(),
            backgroundByQueue = backgroundByQueue,
            backgroundPacketSize = backgroundPacketSize,
            ingressBackgroundTraffic = ingressBackgroundTraffic,
        )
}

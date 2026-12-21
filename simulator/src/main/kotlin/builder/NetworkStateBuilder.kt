package sk.open.mnetcast.jungle.simulator.builder

import sk.open.mnetcast.jungle.simulator.model.Defaults
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane
import sk.open.mnetcast.jungle.simulator.routing.Routing
import sk.open.mnetcast.jungle.simulator.runtime.InterfaceLoad
import sk.open.mnetcast.jungle.simulator.runtime.MulticastControlState
import sk.open.mnetcast.jungle.simulator.runtime.MulticastForwardingEntry
import sk.open.mnetcast.jungle.simulator.runtime.MulticastIntent
import sk.open.mnetcast.jungle.simulator.runtime.MulticastPolicy
import sk.open.mnetcast.jungle.simulator.runtime.MulticastStream
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.runtime.TrafficProfile
import sk.open.mnetcast.jungle.simulator.runtime.UnicastTrafficMatrix
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.DataSize
import sk.open.mnetcast.jungle.simulator.units.sum
import kotlin.time.Duration

/**
 * Entry point of the runtime-state DSL: builds a [NetworkState] snapshot for [topology]
 * and, unless [validate] is `false`, validates every reference against it ([NetworkState.validateAgainst]).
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
 * @param topology the topology the snapshot belongs to.
 * @param validate `false` skips [NetworkState.validateAgainst], for callers whose states are valid by
 * construction (e.g. trees from [sk.open.mnetcast.jungle.simulator.routing.MulticastTreeBuilder]) and that build many states,
 * such as a simulation loop. An invalid unchecked state can make later analysis throw or report nonsense.
 * @throws IllegalArgumentException if a stream is incomplete, or (when validating) a reference does not exist
 * in [topology].
 */
fun networkState(
    topology: Topology,
    validate: Boolean = true,
    block: NetworkStateBuilder.() -> Unit,
): NetworkState = NetworkStateBuilder(topology).apply(block).build(validate)

/** Top-level builder of a [NetworkState]. Obtain via [networkState]. */
@TopologyDsl
class NetworkStateBuilder internal constructor(
    private val topology: Topology,
) {
    /**
     * Routing used for streams that declare an intent ([StreamBuilder.sourcePort], [StreamBuilder.receivers])
     * but no forwarding entries: their tree is computed with it. Default: `Routing(topology)`, created when
     * first needed. Set it before declaring such streams to use failed links or another ECMP tie-break.
     */
    var routing: Routing? = null

    /**
     * Unicast demands behind the background ([NetworkState.backgroundMatrix]); `null` = background given only
     * per interface. Setting it does not fill the interface loads: apply
     * [sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane.rerouteBackground] to the built state to derive them.
     */
    var backgroundMatrix: UnicastTrafficMatrix? = null

    /**
     * The routers' multicast configuration ([NetworkState.multicastPolicy]): static RPF routes and SPT thresholds.
     * Set it before declaring streams whose tree is computed from their intent, so that it applies to them.
     */
    var multicastPolicy: MulticastPolicy = MulticastPolicy.NONE

    private val streams = mutableListOf<MulticastStream>()
    private val interfaceLoads = LinkedHashMap<InterfaceRef, InterfaceLoad>()

    /**
     * Declares an active multicast stream with its forwarding tree. A stream that declares its intent
     * ([StreamBuilder.sourcePort] and [StreamBuilder.receivers]) and no forwarding entries gets the tree the
     * intent asks for, computed with [routing]:
     * ```
     * stream("tv") {
     *     group = "232.1.1.1"; source = "10.0.0.1"; bandwidth = 8.mbps
     *     sourcePort = InterfaceRef("headend", "eth0/0")
     *     receivers(InterfaceRef("edge1", "eth0/1"), InterfaceRef("edge2", "eth0/1"))
     *     rendezvousPoint = "core2"                       // optional: shared tree through core2
     *     bidirectional = true                            // optional: Bidir-PIM through it
     * }
     * ```
     *
     * @param id stream id ([MulticastStream.id]), unique within the snapshot.
     * @param block stream settings; [StreamBuilder.group] and [StreamBuilder.bandwidth] are mandatory.
     */
    fun stream(
        id: String,
        block: StreamBuilder.() -> Unit,
    ) {
        val stream = StreamBuilder(id).apply(block).build()
        streams += if (stream.intent != null && stream.forwarding.isEmpty()) controlPlane().rebuild(stream, multicastPolicy) else stream
    }

    private fun controlPlane(): MulticastControlPlane {
        val routing = routing ?: Routing(topology).also { routing = it }
        return MulticastControlPlane(routing)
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

    internal fun build(validate: Boolean = true) =
        NetworkState(topology.name, streams.toList(), interfaceLoads.toMap(), backgroundMatrix, multicastPolicy)
            .also { if (validate) it.validateAgainst(topology) }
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

    /**
     * Edge port the stream enters on ([MulticastIntent.sourcePort]). Setting it gives the stream an intent,
     * so its tree can be rebuilt by [sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane].
     */
    var sourcePort: InterfaceRef? = null

    /** Rendezvous point of a shared tree ([MulticastIntent.rendezvousPoint]); `null` = shortest-path tree. Needs [sourcePort]. */
    var rendezvousPoint: RouterId? = null

    /** `true` for a bidirectional tree through [rendezvousPoint] ([MulticastIntent.bidirectional]). */
    var bidirectional: Boolean = false

    private val receiverPorts = linkedSetOf<InterfaceRef>()

    /** Adds receiver ports to the intent ([MulticastIntent.receivers]). Needs [sourcePort]. */
    fun receivers(vararg ports: InterfaceRef) {
        receiverPorts += ports
    }

    /** Adds receiver ports to the intent ([MulticastIntent.receivers]). Needs [sourcePort]. */
    fun receivers(ports: Iterable<InterfaceRef>) {
        receiverPorts += ports
    }

    private val viewerCounts = linkedMapOf<InterfaceRef, Int>()

    /**
     * Adds receiver [port] watched by [count] subscribers there ([MulticastIntent.viewers]); receivers added with
     * [receivers] have one. Needs [sourcePort].
     */
    fun receiver(
        port: InterfaceRef,
        count: Int,
    ) {
        receiverPorts += port
        viewerCounts[port] = count
    }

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
     * @param to outgoing interface names (not including [from]).
     * @param standby MoFRR standby interface ([MulticastForwardingEntry.standby]), by name; `null` = none.
     */
    fun forward(
        routerId: RouterId,
        from: String,
        vararg to: String,
        standby: String? = null,
    ) {
        entries += MulticastForwardingEntry(routerId, from, to.toSet(), standby = standby)
    }

    /**
     * Adds ready-made forwarding entries, e.g. the [sk.open.mnetcast.jungle.simulator.routing.MulticastTree.entries] of a tree
     * computed by [sk.open.mnetcast.jungle.simulator.routing.MulticastTreeBuilder]:
     * ```
     * forward(MulticastTreeBuilder(routing).sourceTree(source, receivers, FlowKey(source = "10.0.0.1", group = "232.1.1.1")).entries)
     * ```
     */
    fun forward(entries: Iterable<MulticastForwardingEntry>) {
        this.entries += entries
    }

    private val control = mutableListOf<MulticastControlState>()

    /**
     * Adds routing state the stream needs without being forwarded with it ([MulticastStream.controlState]), e.g.
     * the [sk.open.mnetcast.jungle.simulator.routing.MulticastTree.controlState] of a shared tree. Counts against state limits only.
     */
    fun controlState(states: Iterable<MulticastControlState>) {
        control += states
    }

    private fun intent(): MulticastIntent? {
        val port = sourcePort
        if (port == null) {
            require(receiverPorts.isEmpty() && rendezvousPoint == null) { "Stream $id: receivers and rendezvous point need a source port" }
            return null
        }
        return MulticastIntent(port, receiverPorts.toSet(), rendezvousPoint, viewerCounts.filterValues { it != 1 }, bidirectional)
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
            intent = intent(),
            controlState = control.toList(),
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

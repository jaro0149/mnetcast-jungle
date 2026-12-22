package sk.open.mnetcast.jungle.simulator.runtime

import sk.open.mnetcast.jungle.simulator.model.Defaults
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.ReplicationArchitecture
import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.DataSize
import sk.open.mnetcast.jungle.simulator.units.PacketRate
import sk.open.mnetcast.jungle.simulator.units.sum
import kotlin.math.floor
import kotlin.time.Duration

/*
 * Runtime (load-specific) part of the model: everything that changes with traffic
 * and multicast membership: active streams with their distribution trees and the
 * background traffic competing with them.
 *
 * It refers to the static model (sk.open.mnetcast.jungle.simulator.model) only via ids/refs, so one
 * Topology can be combined with many NetworkState snapshots (e.g. a time series,
 * or what-if scenarios). Use NetworkState.validateAgainst to check the references.
 */

/**
 * Multicast forwarding state of one stream on one router: the incoming interface and
 * the outgoing interface list (OIL), as found in the router's MFIB.
 *
 * Example: a stream entering `core1` on `eth1/1` and replicated to `eth1/2` and `eth1/3`:
 * ```
 * MulticastForwardingEntry("core1", incoming = "eth1/1", outgoing = setOf("eth1/2", "eth1/3"))  // fanOut = 2
 * ```
 *
 * @property routerId router holding this state.
 * @property incoming name of the interface the stream arrives on (the RPF interface for the
 * source or rendezvous point, or the edge port of a directly connected source).
 * @property outgoing names of the interfaces the stream is replicated to; must not contain [incoming]. Empty only
 * where the stream ends without being sent on: the rendezvous point of a bidirectional tree that no receiver
 * joined through (traffic always flows up to it).
 * @property kind the routing entry this state belongs to: (S,G) by default; (*,G) on the routers of a shared tree
 * between the rendezvous point and the receivers; [MulticastRouteKind.GROUP_RANGE] where a bidirectional tree only
 * sends the stream up to the rendezvous point. Streams of one group share a (*,G) entry on a router (see
 * [NetworkState.multicastRouteTable]).
 * @property standby MoFRR's second incoming interface: the router also joins the stream from another upstream
 * neighbor and receives a second copy there, which it drops while the copy on [incoming] arrives (it switches to it
 * when [incoming]'s upstream fails, without waiting for PIM to re-converge). The standby copy loads the links and
 * the receive port it crosses. `null` = none. Not [incoming] and not in [outgoing].
 */
data class MulticastForwardingEntry(
    val routerId: RouterId,
    val incoming: String,
    val outgoing: Set<String>,
    val kind: MulticastRouteKind = MulticastRouteKind.SOURCE_SPECIFIC,
    val standby: String? = null,
) {
    init {
        require(incoming !in outgoing) { "$routerId: incoming interface $incoming is also in outgoing list" }
        require(standby == null || (standby != incoming && standby !in outgoing)) {
            "$routerId: standby interface $standby must be neither the incoming interface nor an outgoing one"
        }
    }

    /** [standby] as a globally unique reference; `null` without one. */
    val standbyRef: InterfaceRef? = standby?.let { InterfaceRef(routerId, it) }

    /** Number of outgoing copies made on this router (`F_s` for this router in the replication demand formula). */
    val fanOut: Int get() = outgoing.size

    /** [incoming] as a globally unique reference. */
    val incomingRef: InterfaceRef = InterfaceRef(routerId, incoming)

    /** [outgoing] as globally unique references. */
    val outgoingRefs: List<InterfaceRef> = outgoing.map { InterfaceRef(routerId, it) }
}

/**
 * An active multicast stream - (S,G) or (*,G) - together with its distribution tree,
 * expressed as one [MulticastForwardingEntry] per router the stream traverses.
 *
 * The forwarding tree is runtime state: it changes with receiver joins/leaves and with
 * routing changes. It is supplied as input here (e.g. taken from MFIB dumps), or computed from the
 * stream's [intent] (source port, receivers, rendezvous point) by
 * [sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane], which also rebuilds it after an action.
 *
 * Example: a 2 Gbps stream of 1000 B packets replicated to 8 ports on
 * one router has [packetRate] 250 kpps and causes 2 M copies/s and 16 Gbps of replication load.
 * ```
 * MulticastStream(
 *     id = "tv-ch1",
 *     group = "232.1.1.1",
 *     source = "10.1.0.10",
 *     bandwidth = 2.gbps,
 *     packetSize = 1000.bytes,
 *     forwarding = listOf(MulticastForwardingEntry("r1", "eth0/0", (1..8).map { "eth1/$it" }.toSet())),
 * )
 * ```
 *
 * @property id identifier unique within the [NetworkState].
 * @property group multicast group address, e.g. `"232.1.1.1"` or `"ff3e::1"`. Not validated as an address.
 * @property source source address for source-specific (S,G) state; `null` for shared-tree (*,G) state.
 * @property bandwidth average layer-3 stream rate (positive), excluding Ethernet framing overhead.
 * @property packetSize average layer-3 packet size (IP header and payload; positive). The frame on each
 * port adds Ethernet framing ([sk.open.mnetcast.jungle.simulator.model.NetworkInterface.frameSize]). Together with [bandwidth]
 * it determines [packetRate], which matters for forwarding-rate and replication-rate limits.
 * @property dscp DSCP marking (0..63); decides the egress queue via [sk.open.mnetcast.jungle.simulator.model.QosPolicy.queueFor].
 * @property forwarding per-router forwarding state; at most one entry per router.
 * @property burst token-bucket depth: the most data the stream sends above its average [bandwidth], i.e.
 * in any interval `t` it sends at most `burst + bandwidth x t`. At least [packetSize]; the default
 * (one packet) describes a perfectly paced constant-rate stream. Video encoders typically burst one
 * frame (tens to hundreds of kB). Bursts grow on every hop where the stream is queued; this is the
 * burst where it enters the network.
 * @property peakRate the fastest the stream sends while bursting; `null` = no limit (back-to-back at
 * line rate). At least [bandwidth]. Tightens the queueing bound on the router where the stream enters
 * ([entryPoints]); after it the stream may have been queued and leave at line rate, so the peak rate no
 * longer holds.
 * @property maxDelay delay budget: the most a packet may take from arriving at the first router of the
 * tree to leaving the port towards a receiver; `null` = no budget. Positive. Checked by
 * [endToEndDelay].
 * @property intent source port, receiver ports and tree type the [forwarding] implements; `null` for streams
 * known only by their forwarding state, which cannot be rebuilt. Receivers it lists but the tree does not
 * reach are reported by [endToEndDelay].
 * @property controlState routing state the stream needs on routers beyond [forwarding] without being forwarded
 * with it there: the (*,G) and (S,G,rpt) prune state PIM keeps for a shared tree. Counts against multicast state
 * limits only ([NetworkState.multicastRouteTable]). Set by [sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane] from the
 * tree it builds; empty for shortest-path trees.
 */
data class MulticastStream(
    val id: String,
    val group: String,
    val source: String? = null,
    val bandwidth: Bandwidth,
    val packetSize: DataSize = Defaults.STREAM_PACKET_SIZE,
    val dscp: Int = Defaults.STREAM_DSCP,
    val forwarding: List<MulticastForwardingEntry> = emptyList(),
    val burst: DataSize = packetSize,
    val peakRate: Bandwidth? = null,
    val maxDelay: Duration? = null,
    val intent: MulticastIntent? = null,
    val controlState: List<MulticastControlState> = emptyList(),
) {
    private val entryByRouter: Map<RouterId, MulticastForwardingEntry> = forwarding.associateBy { it.routerId }

    init {
        require(bandwidth > Bandwidth.ZERO) { "Stream $id: bandwidth must be positive" }
        require(packetSize > DataSize.ZERO) { "Stream $id: packet size must be positive" }
        require(dscp in 0..63) { "Stream $id: DSCP must be in 0..63" }
        require(burst >= packetSize) { "Stream $id: burst $burst must be at least the packet size $packetSize" }
        require(peakRate == null || peakRate >= bandwidth) { "Stream $id: peak rate must be at least the bandwidth" }
        require(maxDelay == null || maxDelay.isPositive()) { "Stream $id: delay budget must be positive" }
        require(entryByRouter.size == forwarding.size) { "Stream $id: more than one forwarding entry per router" }
    }

    /**
     * The stream as it enters the network: [bandwidth], [burst], [peakRate] and one [packetSize] on top of
     * the peak rate.
     */
    val profile: TrafficProfile get() = TrafficProfile(bandwidth, burst, peakRate, packetSize)

    /** Packet rate excluding framing overhead: `bandwidth / (packetSize * 8)` (`PPS_s` in the replication demand formula). */
    val packetRate: PacketRate get() = bandwidth.packetRate(packetSize)

    /** Positions of [forwarding]'s entries and outgoing interfaces, for per-stream arrays; built on first use. */
    internal val layout: StreamLayout by lazy(LazyThreadSafetyMode.PUBLICATION) { StreamLayout(forwarding) }

    /** The forwarding entry of this stream on [routerId], or `null` if the stream does not traverse it. */
    fun entryAt(routerId: RouterId): MulticastForwardingEntry? = entryByRouter[routerId]

    /** Number of outgoing copies on [routerId]; 0 if the stream does not traverse it. */
    fun fanOutAt(routerId: RouterId): Int = entryAt(routerId)?.fanOut ?: 0

    /** Routers where the tree branches: forwarding entries with more than one outgoing interface. */
    val replicationPoints: List<RouterId> get() = forwarding.filter { it.fanOut > 1 }.map { it.routerId }

    /** Ports where copies leave the network: outgoing interfaces without a link in [topology]. */
    fun receiverPorts(topology: Topology): Set<InterfaceRef> =
        forwarding.flatMap { it.outgoingRefs }.filter { topology.linkAt(it) == null }.toSet()

    /** Receivers of the [intent] that the tree does not reach (e.g. no route after a failure); empty without an intent. */
    fun unreachedReceivers(topology: Topology): Set<InterfaceRef> = intent?.let { it.receivers - receiverPorts(topology) }.orEmpty()

    /**
     * Forwarding entries where the stream enters the tree: those whose incoming interface is not fed by
     * the copies of another entry over a link of [topology]. Usually one; empty if the entries form a loop.
     */
    fun entryPoints(topology: Topology): List<MulticastForwardingEntry> {
        entryPointCache?.let { (cachedFor, entries) -> if (cachedFor === topology) return entries }
        val fed = forwarding.flatMap { entry -> entry.outgoingRefs.mapNotNull { out -> topology.linkAt(out)?.otherEnd(out) } }.toSet()
        return forwarding.filter { it.incomingRef !in fed }.also { entryPointCache = topology to it }
    }

    /** [entryPoints] for the last topology asked about; a stream is immutable. Not part of equality or `copy`. */
    @Volatile
    private var entryPointCache: Pair<Topology, List<MulticastForwardingEntry>>? = null

    /** The numbers in [topology] of the routers and interfaces of this stream's layout. */
    internal fun ports(topology: Topology): StreamPorts {
        portCache?.let { (cachedFor, ports) -> if (cachedFor === topology) return ports }
        return StreamPorts(topology, this).also { portCache = topology to it }
    }

    /** [ports] for the last topology asked about. Not part of equality or `copy`. */
    @Volatile
    private var portCache: Pair<Topology, StreamPorts>? = null

    /** This stream's [StreamProtection] in [topology] ([protection]); it depends on the forwarding alone. */
    internal fun protection(topology: Topology): StreamProtection {
        protectionCache?.let { (cachedFor, protection) -> if (cachedFor === topology) return protection }
        return protectionOf(this, topology).also { protectionCache = topology to it }
    }

    /** [protection] for the last topology asked about. Not part of equality or `copy`. */
    @Volatile
    private var protectionCache: Pair<Topology, StreamProtection>? = null
}

/**
 * Traffic described by a token bucket with an optional peak rate: in any interval `t` it sends at most
 * `min(maxPacket + peakRate x t, burst + rate x t)`. The input of
 * [sk.open.mnetcast.jungle.simulator.model.Router.queueingDelayBound]. Profiles of traffic sharing a queue add up
 * ([plus], [sum]).
 *
 * Example: `TrafficProfile(rate = 1.gbps, burst = 32.kilobytes)`, or a video encoder sending 64 kB frames
 * at up to 10 Gbps: `TrafficProfile(2.gbps, 64.kilobytes, peakRate = 10.gbps, maxPacket = 1400.bytes)`.
 *
 * @property rate long-term average rate. Not negative.
 * @property burst the most data sent above [rate]. Not negative; zero = perfectly smooth.
 * @property peakRate the fastest the traffic is sent; `null` = no limit. At least [rate].
 * @property maxPacket data sent at once on top of [peakRate], usually one packet. Not negative, at most
 * [burst]. Used only with a peak rate.
 */
data class TrafficProfile(
    val rate: Bandwidth,
    val burst: DataSize = DataSize.ZERO,
    val peakRate: Bandwidth? = null,
    val maxPacket: DataSize = DataSize.ZERO,
) {
    init {
        require(rate >= Bandwidth.ZERO) { "Traffic rate must not be negative" }
        require(burst >= DataSize.ZERO) { "Traffic burst must not be negative" }
        require(peakRate == null || peakRate >= rate) { "Traffic peak rate $peakRate must be at least the rate $rate" }
        require(maxPacket >= DataSize.ZERO && maxPacket <= burst) { "Traffic max packet $maxPacket must be in 0..$burst" }
    }

    /**
     * The peak rate that bounds this traffic: [peakRate], or [rate] for smooth traffic (no [burst]),
     * which never sends faster than its rate. `null` if the traffic can burst at any speed.
     */
    val effectivePeakRate: Bandwidth? get() = peakRate ?: rate.takeIf { burst == DataSize.ZERO }

    /** The same traffic without its peak-rate limit. */
    fun withoutPeakRate() = copy(peakRate = null, maxPacket = DataSize.ZERO)

    /**
     * Aggregate of two flows sharing a queue: rates, bursts and max packets add up; the peak rates add up
     * if both flows have one ([effectivePeakRate]), otherwise the aggregate has none.
     */
    operator fun plus(other: TrafficProfile): TrafficProfile {
        val peak = effectivePeakRate?.let { a -> other.effectivePeakRate?.let { b -> a + b } }
        return TrafficProfile(
            rate = rate + other.rate,
            burst = burst + other.burst,
            peakRate = peak,
            maxPacket = if (peak == null) DataSize.ZERO else maxPacket + other.maxPacket,
        )
    }

    companion object {
        /** No traffic; the identity for [plus]. */
        val NONE = TrafficProfile(Bandwidth.ZERO)
    }
}

/** Aggregate of all profiles (see [TrafficProfile.plus]). [TrafficProfile.NONE] for an empty collection. */
fun Iterable<TrafficProfile>.sum(): TrafficProfile = fold(TrafficProfile.NONE, TrafficProfile::plus)

/**
 * Offered load on one interface besides the modelled streams. Multicast load is derived from
 * [NetworkState.streams]; [backgroundTraffic] adds competing non-multicast egress traffic and
 * [ingressBackgroundTraffic] adds non-multicast receive traffic.
 *
 * @property backgroundTraffic total non-stream egress traffic (unicast, unmodelled multicast, ...)
 * competing with the modelled multicast streams for this port. Not negative.
 * @property ingressBackgroundTraffic total non-stream receive traffic on this port, besides the
 * multicast streams arriving on it. Compared with physical port speed, independently of egress shaping. Not negative.
 * @property backgroundByQueue the part of [backgroundTraffic] in each egress queue, with its burst, keyed by
 * [sk.open.mnetcast.jungle.simulator.model.QueueConfig.id]. The rates must not add up to more than [backgroundTraffic]; the
 * rest ([unassignedBackground]) is in the port's default queue
 * ([sk.open.mnetcast.jungle.simulator.model.QosPolicy.defaultQueueId]) with no burst. Queue ids are checked against the port's
 * QoS policy by [NetworkState.validateAgainst]. See [NetworkState.backgroundInQueue].
 * @property backgroundPacketSize average layer-3 packet size of [backgroundTraffic]; `null` = unknown. Positive.
 * Gives [backgroundPacketRate], which counts towards the router's forwarding load
 * ([NetworkState.forwardingDemand]). Typical values: ~350 B for an Internet mix (IMIX), ~1400 B for bulk
 * transfers, 64-128 B for VoIP or market data.
 * @property backgroundMix reference queue mix used when the background rate changes ([withBackground]); `null`
 * = the current [backgroundByQueue]. Set by [withBackground], so a port whose background was squeezed to zero
 * gets its mix back when the background returns.
 * @property backgroundFromFabric the part of [backgroundTraffic] that reaches the port from another forwarding
 * engine of its router, through the switch fabric; `null` = unknown, then all of it is assumed to
 * ([NetworkState.fabricDemand]). Set by re-routing the [NetworkState.backgroundMatrix].
 * @property ingressBackgroundToFabric the part of [ingressBackgroundTraffic] that the port's engine sends into
 * the fabric towards ports on other engines; `null` = unknown, then none is counted.
 *
 * Example: 7 Gbps of background, of which 1 Gbps of unmodelled IPTV is in queue 1 and 100 Mbps of
 * routing protocols in queue 2; the remaining 5.9 Gbps is best effort in the default queue. Packets
 * average 500 B, so the port's background is 1.75 Mpps:
 * ```
 * InterfaceLoad(
 *     backgroundTraffic = 7.gbps,
 *     backgroundByQueue = mapOf(
 *         1 to TrafficProfile(1.gbps, burst = 128.kilobytes),
 *         2 to TrafficProfile(100.mbps, burst = 9.kilobytes),
 *     ),
 *     backgroundPacketSize = 500.bytes,
 * )
 * ```
 */
data class InterfaceLoad(
    val backgroundTraffic: Bandwidth = Bandwidth.ZERO,
    val backgroundByQueue: Map<Int, TrafficProfile> = emptyMap(),
    val backgroundPacketSize: DataSize? = null,
    val ingressBackgroundTraffic: Bandwidth = Bandwidth.ZERO,
    val backgroundMix: BackgroundMix? = null,
    val backgroundFromFabric: Bandwidth? = null,
    val ingressBackgroundToFabric: Bandwidth? = null,
) {
    init {
        require(backgroundTraffic >= Bandwidth.ZERO) { "Background traffic must not be negative" }
        require(backgroundFromFabric == null || backgroundFromFabric in Bandwidth.ZERO..backgroundTraffic) {
            "Background from the fabric ($backgroundFromFabric) must be in 0..$backgroundTraffic"
        }
        require(ingressBackgroundToFabric == null || ingressBackgroundToFabric in Bandwidth.ZERO..ingressBackgroundTraffic) {
            "Ingress background to the fabric ($ingressBackgroundToFabric) must be in 0..$ingressBackgroundTraffic"
        }
        require(ingressBackgroundTraffic >= Bandwidth.ZERO) { "Ingress background traffic must not be negative" }
        require(backgroundPacketSize == null || backgroundPacketSize > DataSize.ZERO) { "Background packet size must be positive" }
        val assigned = backgroundByQueue.values.map { it.rate }.sum()
        require(assigned <= backgroundTraffic) {
            "Background traffic assigned to queues ($assigned) exceeds the total background traffic ($backgroundTraffic)"
        }
    }

    /** Background traffic not assigned to a queue in [backgroundByQueue]; it is in the port's default queue. */
    val unassignedBackground: Bandwidth get() = backgroundTraffic - backgroundByQueue.values.map { it.rate }.sum()

    /** Packet rate of [backgroundTraffic] at [backgroundPacketSize]; `null` if the packet size is unknown. */
    val backgroundPacketRate: PacketRate? get() = backgroundPacketSize?.let { backgroundTraffic.packetRate(it) }

    /**
     * This load with the background changed to [egress] and [ingress], e.g. after it was re-routed. The traffic
     * keeps its queue mix: the per-queue profiles of the [backgroundMix] (or, the first time, of this load) are
     * scaled by `egress / mix total`, with their bursts and peak rates (never below their largest packet). The
     * mix is kept in the result, so it survives a background squeezed to zero and every change scales from the
     * same reference. A port that never had background puts it in the default queue (and keeps that as its mix),
     * so applying the same change twice gives the same load. [fromFabric] and [toFabric] replace
     * [backgroundFromFabric] and [ingressBackgroundToFabric] (capped at [egress] and [ingress]).
     */
    fun withBackground(
        egress: Bandwidth,
        ingress: Bandwidth,
        fromFabric: Bandwidth? = null,
        toFabric: Bandwidth? = null,
    ): InterfaceLoad {
        val mix = backgroundMix ?: BackgroundMix.of(this) ?: egress.takeIf { it > Bandwidth.ZERO }?.let { BackgroundMix(it, emptyMap()) }
        return copy(
            backgroundTraffic = egress,
            backgroundByQueue = mix?.scaledTo(egress).orEmpty(),
            ingressBackgroundTraffic = ingress,
            backgroundMix = mix,
            backgroundFromFabric = fromFabric?.let { minOf(it, egress) },
            ingressBackgroundToFabric = toFabric?.let { minOf(it, ingress) },
        )
    }
}

/**
 * How background traffic splits over the egress queues of a port, kept as a reference while its rate changes
 * ([InterfaceLoad.withBackground]).
 *
 * @property total background rate the profiles belong to; positive.
 * @property byQueue per-queue profiles at [total]; their rates add up to at most [total], the rest is in the
 * default queue.
 */
data class BackgroundMix(
    val total: Bandwidth,
    val byQueue: Map<Int, TrafficProfile>,
) {
    init {
        require(total > Bandwidth.ZERO) { "Background mix total must be positive" }
        require(byQueue.values.map { it.rate }.sum() <= total) { "Background mix queues exceed its total $total" }
    }

    /** [byQueue] scaled from [total] to [rate]; queues that round to zero are left out. */
    fun scaledTo(rate: Bandwidth): Map<Int, TrafficProfile> {
        val factor = rate.bitsPerSecond.toDouble() / total.bitsPerSecond
        return byQueue
            .mapValues { (_, profile) ->
                val scaled = Bandwidth(floor(profile.rate.bitsPerSecond * factor).toLong())
                TrafficProfile(
                    rate = scaled,
                    burst = maxOf(profile.maxPacket, DataSize(floor(profile.burst.bytes * factor).toLong())),
                    peakRate = profile.peakRate?.let { maxOf(scaled, Bandwidth(floor(it.bitsPerSecond * factor).toLong())) },
                    maxPacket = profile.maxPacket,
                )
            }.filterValues { it.rate > Bandwidth.ZERO }
    }

    companion object {
        /** The mix of [load]'s current background; `null` if it has none. */
        fun of(load: InterfaceLoad): BackgroundMix? =
            load.backgroundTraffic.takeIf { it > Bandwidth.ZERO }?.let { BackgroundMix(it, load.backgroundByQueue) }
    }
}

/**
 * Snapshot of the runtime state of a [Topology] at one point in time.
 *
 * Besides holding the data it implements the per-resource demand formulas of
 * the forwarding model, which should be checked as **separate** constraints:
 *
 * | Constraint                  | Demand function                      | Compare with                                      |
 * |-----------------------------|--------------------------------------|---------------------------------------------------|
 * | egress port bandwidth       | [egressDemand] / [egressUtilization] | [sk.open.mnetcast.jungle.simulator.model.NetworkInterface.egressRate] |
 * | ingress port bandwidth      | [ingressDemand] / [ingressUtilization] | [sk.open.mnetcast.jungle.simulator.model.NetworkInterface.speed] |
 * | replication packet rate     | [replicationDemand]                | [sk.open.mnetcast.jungle.simulator.model.MulticastReplication.rate] |
 * | replication bandwidth       | [replicationThroughputDemand]      | [sk.open.mnetcast.jungle.simulator.model.MulticastReplication.throughput] |
 * | engine fabric links, core   | [fabricDemand]                     | [sk.open.mnetcast.jungle.simulator.model.Router.fabricUplinkOf], [sk.open.mnetcast.jungle.simulator.model.RouterHardware.switchFabricBandwidth] |
 * | forwarding packet rate      | [forwardingDemand]                 | [sk.open.mnetcast.jungle.simulator.model.RouterHardware.forwardingRate] |
 * | multicast routing entries   | [multicastRoutes]                  | [sk.open.mnetcast.jungle.simulator.model.MulticastReplication.maxRoutes] |
 * | outgoing-interface entries  | [outgoingInterfaceEntries]         | [sk.open.mnetcast.jungle.simulator.model.MulticastReplication.maxOutgoingInterfaces] |
 *
 * The bandwidth and packet-rate demands take a [StreamDelivery]. By default ([StreamDelivery.OFFERED]) every
 * stream counts at its full rate: the offered load. With [delivery] a stream counts only with the share that
 * gets there, so packets dropped upstream do not load the hops behind.
 *
 * Example:
 * ```
 * val state = networkState(topo) { stream("tv") { group = "232.1.1.1"; bandwidth = 2.gbps; forward("r1", from = "eth0/0", "eth0/1") } }
 * state.multicastEgress(InterfaceRef("r1", "eth0/1"))   // 2 Gbps
 * state.replicationDemand("r1")                          // ~178.6 kpps (1400 B default packets)
 * ```
 *
 * @property topologyName [Topology.name] of the topology this snapshot belongs to.
 * @property streams active multicast streams with their forwarding trees; ids must be unique.
 * @property interfaceLoads load per interface; interfaces not listed are idle.
 * @property backgroundMatrix the unicast demands the background of [interfaceLoads] was routed from; `null` if
 * the background is given only per interface, in which case it cannot follow routing changes
 * ([sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane.rerouteBackground]).
 * @property multicastPolicy the routers' multicast configuration the trees were built with: static RPF routes and
 * SPT switchover thresholds. [sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane] builds every tree with it.
 */
data class NetworkState(
    val topologyName: String,
    val streams: List<MulticastStream> = emptyList(),
    val interfaceLoads: Map<InterfaceRef, InterfaceLoad> = emptyMap(),
    val backgroundMatrix: UnicastTrafficMatrix? = null,
    val multicastPolicy: MulticastPolicy = MulticastPolicy.NONE,
) {
    /**
     * Result of the last evaluation of this instance against a topology (e.g. [delivery]); not part of the state,
     * equality or [copy]. A state is immutable, so the result stays valid while the topology is the same object.
     */
    @Volatile
    private var evaluation: Pair<Topology, Any>? = null

    /**
     * Where the next evaluation's fixed point starts: the delivery a predecessor of this state settled on, with
     * the streams that changed since taken out ([withStream], [withInterfaceLoads]). Not part of the state.
     */
    @Volatile
    private var startDelivery: Pair<Topology, StreamDelivery>? = null

    /** The delivery [settle]-like evaluations of this state against [topology] start from. */
    internal fun startingDelivery(topology: Topology): StreamDelivery =
        startDelivery?.takeIf { it.first === topology }?.second ?: StreamDelivery.OFFERED

    /** This state's settled delivery, or else the one it would start from, minus streams [changed]. */
    private fun handOver(changed: Set<String>): Pair<Topology, StreamDelivery>? {
        val settled = evaluation?.let { (topology, result) -> (result as? Delivered)?.let { topology to it.delivery } }
        return (settled ?: startDelivery)?.let { (topology, delivery) -> topology to delivery.without(changed) }
    }

    /** Lookup index over [streams] and [interfaceLoads]; built on first use, or handed over by [withStream]. */
    @Volatile
    private var indexCache: StateIndex? = null

    private val index: StateIndex get() = indexCache ?: StateIndex.of(streams, interfaceLoads).also { indexCache = it }

    /** [compute] for [topology], or the result of the last call with the same topology object. */
    internal fun <T : Any> evaluated(
        topology: Topology,
        compute: () -> T,
    ): T {
        evaluation?.let { (cachedFor, result) ->
            @Suppress("UNCHECKED_CAST")
            if (cachedFor === topology) return result as T
        }
        return compute().also { evaluation = topology to it }
    }

    /**
     * The stream with [id].
     *
     * @throws NoSuchElementException if there is none.
     */
    fun stream(id: String): MulticastStream = index.position[id]?.let(streams::get) ?: throw NoSuchElementException("No stream '$id'")

    /**
     * This state with [stream] in place of the stream with the same id. Equal to `copy(streams = …)` with that
     * one stream replaced, but cheaper to evaluate: the lookup index of this state, if it was built, is updated
     * for the one stream instead of being rebuilt, and the evaluation ([endToEndDelays], [delivery]) starts
     * from the delivery this state settled on, with only [stream] starting over from its offered load. The fixed
     * point is then reached in a few rounds; it may differ from a cold start within the fixed point's tolerance.
     * Use it for actions that change a single stream.
     *
     * @throws NoSuchElementException if there is no stream with that id.
     */
    fun withStream(stream: MulticastStream): NetworkState {
        val position = index.position[stream.id] ?: throw NoSuchElementException("No stream '${stream.id}'")
        val old = streams[position]
        val next = copy(streams = streams.toMutableList().also { it[position] = stream })
        next.indexCache = index.replaced(position, old, stream)
        next.startDelivery = handOver(setOf(stream.id))
        return next
    }

    /**
     * This state with [policy] as its [multicastPolicy], keeping the lookup index and where the evaluation starts.
     * The trees are not rebuilt: use [sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane.applyPolicy] for that.
     */
    fun withMulticastPolicy(policy: MulticastPolicy): NetworkState {
        val next = copy(multicastPolicy = policy)
        next.indexCache = indexCache
        next.startDelivery = handOver(emptySet())
        return next
    }

    /**
     * This state with [loads] as its [interfaceLoads]; like `copy(interfaceLoads = loads)`, but keeping the
     * lookup index of the streams, and starting the evaluation from the delivery this state settled on (see
     * [withStream]).
     */
    fun withInterfaceLoads(loads: Map<InterfaceRef, InterfaceLoad>): NetworkState {
        val next = copy(interfaceLoads = loads)
        indexCache?.let { next.indexCache = it.withLoads(loads) }
        next.startDelivery = handOver(emptySet())
        return next
    }

    /**
     * This state without the history that speeds up its evaluation: equal to it and keeping its lookup index, but
     * evaluated from scratch, from every stream's offered load. Equal states without history evaluate to identical
     * results whatever actions led to them; a warm-started state ([withStream]) only agrees within the fixed
     * point's tolerance. States from the constructor or [copy] have no history.
     */
    fun withoutHistory(): NetworkState {
        val next = copy()
        next.indexCache = indexCache
        return next
    }

    /** Streams replicated out of interface [ref] (`S_j` in the per-link bandwidth formula), in [streams] order. */
    fun streamsOut(ref: InterfaceRef): List<MulticastStream> = index.out[ref].orEmpty().map(streams::get)

    /** Streams arriving on interface [ref] at their forwarding router, or as a MoFRR standby copy, in [streams] order. */
    fun streamsIn(ref: InterfaceRef): List<MulticastStream> = index.into[ref].orEmpty().map(streams::get)

    /** Streams with a forwarding entry on [routerId], in [streams] order. */
    fun streamsAt(routerId: RouterId): List<MulticastStream> = index.at[routerId].orEmpty().map(streams::get)

    /**
     * Streams that need multicast state on [routerId], in [streams] order: those with a forwarding entry there,
     * those whose [MulticastIntent.rendezvousPoint] it is, and those with [MulticastStream.controlState] there.
     */
    fun streamsWithStateAt(routerId: RouterId): List<MulticastStream> =
        (index.at[routerId].orEmpty() + index.stateOnly[routerId].orEmpty()).distinct().sorted().map(streams::get)

    /**
     * Multicast egress load of interface j: `B_egress,j = sum of B_s over all streams s in S_j`, each with the
     * share [StreamDelivery.offeredAt] the queue of j.
     */
    fun multicastEgress(
        ref: InterfaceRef,
        delivery: StreamDelivery = StreamDelivery.OFFERED,
    ): Bandwidth = streamsOut(ref).map { it.bandwidth * delivery.offeredAt(it, ref) }.sum()

    /**
     * Multicast receive load of interface [ref]: the sum of streams whose forwarding entry arrives there, each
     * with the share [StreamDelivery.arrivingAt] the router, and of the MoFRR standby copies received there
     * ([MulticastForwardingEntry.standby]), each with the share [StreamDelivery.standbyAt] the router.
     */
    fun multicastIngress(
        ref: InterfaceRef,
        delivery: StreamDelivery = StreamDelivery.OFFERED,
    ): Bandwidth =
        streamsIn(ref)
            .map {
                val share =
                    if (it.entryAt(ref.routerId)?.incoming == ref.interfaceName) {
                        delivery.arrivingAt(it, ref.routerId)
                    } else {
                        delivery.standbyAt(it, ref.routerId)
                    }
                it.bandwidth * share
            }.sum()

    /** Total egress demand of [ref]: [multicastEgress] + [InterfaceLoad.backgroundTraffic]. */
    fun egressDemand(
        ref: InterfaceRef,
        delivery: StreamDelivery = StreamDelivery.OFFERED,
    ): Bandwidth = multicastEgress(ref, delivery) + (interfaceLoads[ref]?.backgroundTraffic ?: Bandwidth.ZERO)

    /** Total receive demand of [ref]: [multicastIngress] + [InterfaceLoad.ingressBackgroundTraffic]. */
    fun ingressDemand(
        ref: InterfaceRef,
        delivery: StreamDelivery = StreamDelivery.OFFERED,
    ): Bandwidth = multicastIngress(ref, delivery) + (interfaceLoads[ref]?.ingressBackgroundTraffic ?: Bandwidth.ZERO)

    /**
     * [egressDemand] relative to the [sk.open.mnetcast.jungle.simulator.model.NetworkInterface.egressRate] of [ref] in
     * [topology] (its speed, or its port shaper). Values above 1.0 mean the port is overloaded: queues
     * grow and packets are eventually dropped.
     *
     * @throws NoSuchElementException if [ref] does not exist in [topology].
     */
    fun egressUtilization(
        topology: Topology,
        ref: InterfaceRef,
        delivery: StreamDelivery = StreamDelivery.OFFERED,
    ): Double = egressDemand(ref, delivery) / topology.interfaceAt(ref).egressRate

    /**
     * [ingressDemand] relative to the physical [sk.open.mnetcast.jungle.simulator.model.NetworkInterface.speed] of [ref] in
     * [topology]. Receive-side utilization is independent of egress shaping; values above 1.0 mean the
     * offered traffic exceeds the interface's receive capacity.
     *
     * @throws NoSuchElementException if [ref] does not exist in [topology].
     */
    fun ingressUtilization(
        topology: Topology,
        ref: InterfaceRef,
        delivery: StreamDelivery = StreamDelivery.OFFERED,
    ): Double = ingressDemand(ref, delivery) / topology.interfaceAt(ref).speed

    /**
     * Streams replicated out of [ref] that are classified into queue [queueId] of the port's effective
     * QoS policy. Together with [backgroundInQueue] they are the traffic of the queue.
     *
     * @throws NoSuchElementException if [ref] does not exist in [topology].
     */
    fun streamsInQueue(
        topology: Topology,
        ref: InterfaceRef,
        queueId: Int,
    ): List<MulticastStream> {
        val router = topology.router(ref.routerId)
        val policy = router.qosOf(router.interfaceNamed(ref.interfaceName))
        return streamsOut(ref).filter { policy.queueFor(it.dscp).id == queueId }
    }

    /**
     * Background traffic of [ref] in queue [queueId]: its [InterfaceLoad.backgroundByQueue] entry, plus
     * the [InterfaceLoad.unassignedBackground] if [queueId] is the port's default queue.
     * [TrafficProfile.NONE] if the interface has no load.
     *
     * @throws NoSuchElementException if [ref] does not exist in [topology].
     */
    fun backgroundInQueue(
        topology: Topology,
        ref: InterfaceRef,
        queueId: Int,
    ): TrafficProfile {
        val load = interfaceLoads[ref] ?: return TrafficProfile.NONE
        val router = topology.router(ref.routerId)
        val defaultQueue = router.qosOf(router.interfaceNamed(ref.interfaceName)).defaultQueueId
        val assigned = load.backgroundByQueue[queueId] ?: TrafficProfile.NONE
        return if (queueId == defaultQueue) assigned + TrafficProfile(load.unassignedBackground) else assigned
    }

    /**
     * Logical replication demand on router [routerId]: `R_copies = sum of PPS_s * F_s`, where `F_s`
     * is the stream's fan-out on that router. A workload metric, not necessarily the number of
     * physical ASIC copy operations. Each stream counts with the share [StreamDelivery.arrivingAt] the router.
     */
    fun replicationDemand(
        routerId: RouterId,
        delivery: StreamDelivery = StreamDelivery.OFFERED,
    ): PacketRate = streamsAt(routerId).map { it.packetRate * (it.fanOutAt(routerId) * delivery.arrivingAt(it, routerId)) }.sum()

    /** Aggregate replicated output bandwidth on router [routerId]: `sum of B_s * F_s`, with the share arriving there. */
    fun replicationThroughputDemand(
        routerId: RouterId,
        delivery: StreamDelivery = StreamDelivery.OFFERED,
    ): Bandwidth = streamsAt(routerId).map { it.bandwidth * (it.fanOutAt(routerId) * delivery.arrivingAt(it, routerId)) }.sum()

    /**
     * The multicast routing table of router [routerId], one [MulticastRoute] per entry, in order of the first
     * stream needing it:
     * - (S,G) per group and source it forwards on a shortest-path tree or a shared tree's source branch,
     * - (*,G) per group it forwards on a shared tree below the rendezvous point, however many sources the group
     *   has there,
     * - the (*,G) and an (S,G) per source of every group it is the [MulticastIntent.rendezvousPoint] of, even
     *   when the shared tree was pruned past it.
     *
     * Streams of the same entry share one outgoing interface list, the union of theirs.
     * - the [MulticastStream.controlState] of each stream: (*,G) and (S,G,rpt) prune state PIM keeps for a shared
     *   tree where the stream is not forwarded that way (also on routers off its tree).
     */
    fun multicastRouteTable(routerId: RouterId): List<MulticastRoute> = routeTable(routerId, streamsWithStateAt(routerId))

    /**
     * Multicast routing entries on router [routerId]: the size of its [multicastRouteTable]. Compare with
     * [sk.open.mnetcast.jungle.simulator.model.MulticastReplication.maxRoutes].
     */
    fun multicastRoutes(routerId: RouterId): Int = multicastRouteTable(routerId).size

    /**
     * Outgoing-interface entries on router [routerId]: the size of all outgoing interface lists of its
     * [multicastRouteTable] (streams sharing an entry share their interfaces). Compare with
     * [sk.open.mnetcast.jungle.simulator.model.MulticastReplication.maxOutgoingInterfaces].
     */
    fun outgoingInterfaceEntries(routerId: RouterId): Int = multicastRouteTable(routerId).sumOf { it.outgoing.size }

    /**
     * Routers of [topology] whose multicast state tables overflow: more [multicastRoutes] or
     * [outgoingInterfaceEntries] than their [sk.open.mnetcast.jungle.simulator.model.MulticastReplication] limits allow. Streams
     * beyond the limit cannot be installed there and are not forwarded.
     */
    fun multicastStateOverflows(topology: Topology): List<RouterId> =
        topology.routers
            .filter {
                val limits = it.hardware.replication
                multicastRoutes(it.id) > limits.maxRoutes || outgoingInterfaceEntries(it.id) > limits.maxOutgoingInterfaces
            }.map { it.id }

    /**
     * Packets per second router [routerId] has to forward, compared with
     * [sk.open.mnetcast.jungle.simulator.model.RouterHardware.forwardingRate]:
     * - the [MulticastStream.packetRate] of every stream it has forwarding state for (one lookup per packet
     *   received, however many copies are made), with the share [StreamDelivery.arrivingAt] the router,
     * - the [InterfaceLoad.backgroundPacketRate] of each of its ports: every background packet sent out of a
     *   port was forwarded once by this router.
     *
     * Ports whose background has no [InterfaceLoad.backgroundPacketSize] are not counted, so unless every
     * loaded port of the router has one, the result is a lower bound.
     *
     * Example: a 2 Gbps stream of 1000 B packets (250 kpps) plus 7 Gbps of 500 B background on one port
     * (1.75 Mpps) gives 2 Mpps.
     */
    fun forwardingDemand(
        routerId: RouterId,
        delivery: StreamDelivery = StreamDelivery.OFFERED,
    ): PacketRate {
        val multicast = streamsAt(routerId).map { it.packetRate * delivery.arrivingAt(it, routerId) }.sum()
        return multicast + backgroundPacketRateAt(routerId)
    }

    /** The background part of [forwardingDemand]: the known background packet rates of [routerId]'s ports. */
    internal fun backgroundPacketRateAt(routerId: RouterId): PacketRate =
        index.loadsAt[routerId]
            .orEmpty()
            .mapNotNull { it.backgroundPacketRate }
            .sum()

    /**
     * Fabric load of router [routerId]: per forwarding engine and for the fabric core, including
     * who loses when an engine's fabric links are overloaded. See [FabricDemand] and
     * [EngineFabricDemand] for the result.
     *
     * **Multicast** (uncredited). For every stream on the router, outgoing ports on the engine where
     * the stream enters are switched locally and do not use the fabric. For ports on other
     * ("remote") engines, the copies depend on
     * [sk.open.mnetcast.jungle.simulator.model.RouterHardware.replication]'s architecture:
     *
     * | Architecture | Sent into the fabric by the ingress engine | Delivered to each remote egress engine |
     * |--------------|--------------------------------------------|----------------------------------------|
     * | `INGRESS`    | `B x remote ports`                         | `B x its ports in the OIL`             |
     * | `EGRESS`     | `B x remote engines`                       | `B`                                    |
     * | `FABRIC`     | `B` (if there is any remote engine)        | `B`                                    |
     *
     * **Unicast** (credited). Delivered from the fabric to a port's engine: the port's
     * [InterfaceLoad.backgroundFromFabric], the part of its background that comes from another engine (known
     * once the [backgroundMatrix] was routed); where that is unknown, all its
     * [InterfaceLoad.backgroundTraffic] (worst case). Sent into the fabric by a port's engine: its
     * [InterfaceLoad.ingressBackgroundToFabric], or nothing where unknown. Both are capped at the port speed.
     * On a single-engine router there is no fabric, so nothing is counted.
     *
     * Example: on `core1` (FABRIC replication, speedup 1.5), a 2 Gbps stream enters on engine 1
     * and leaves on two ports of engine 1 and one port each of engines 2 and 3:
     * ```
     * engine 1: to fabric 2 Gbps (one copy, replicated by the fabric), local ports need no fabric
     * engine 2: from fabric 2 Gbps
     * engine 3: from fabric 2 Gbps
     * core:     4 Gbps delivered
     * ```
     *
     * Each stream counts with the share [StreamDelivery.arrivingAt] the router.
     *
     * @throws NoSuchElementException if [routerId], or an interface this snapshot refers to on
     * it, does not exist in [topology].
     */
    fun fabricDemand(
        topology: Topology,
        routerId: RouterId,
        delivery: StreamDelivery = StreamDelivery.OFFERED,
    ): FabricDemand {
        val router = topology.router(routerId)
        val hw = router.hardware
        val engineIds = hw.forwardingEngines.map { it.id }
        val multicastTo = engineIds.associateWith { Bandwidth.ZERO }.toMutableMap()
        val multicastFrom = engineIds.associateWith { Bandwidth.ZERO }.toMutableMap()

        for (stream in streamsAt(routerId)) {
            val entry = stream.entryAt(routerId) ?: continue
            val ingressEngine = router.engineOf(router.interfaceNamed(entry.incoming)).id
            val remotePortsByEngine =
                entry.outgoing
                    .groupBy { router.engineOf(router.interfaceNamed(it)).id }
                    .filterKeys { it != ingressEngine }
            if (remotePortsByEngine.isEmpty()) continue
            val b = stream.bandwidth * delivery.arrivingAt(stream, routerId)
            val (toFabric, perEngine) =
                when (hw.replication.architecture) {
                    ReplicationArchitecture.INGRESS -> {
                        b * remotePortsByEngine.values.sumOf { it.size } to { ports: Int -> b * ports }
                    }

                    ReplicationArchitecture.EGRESS -> {
                        b * remotePortsByEngine.size to { _: Int -> b }
                    }

                    ReplicationArchitecture.FABRIC -> {
                        b to { _: Int -> b }
                    }
                }
            multicastTo.merge(ingressEngine, toFabric, Bandwidth::plus)
            remotePortsByEngine.forEach { (engine, ports) -> multicastFrom.merge(engine, perEngine(ports.size), Bandwidth::plus) }
        }

        val hasFabric = engineIds.size > 1
        val engines =
            engineIds.map { id ->
                val ports = router.interfacesOn(id)

                fun unicast(part: (InterfaceLoad) -> Bandwidth) =
                    if (!hasFabric) {
                        Bandwidth.ZERO
                    } else {
                        ports.map { iface -> minOf(interfaceLoads[router.ref(iface.name)]?.let(part) ?: Bandwidth.ZERO, iface.speed) }.sum()
                    }
                EngineFabricDemand(
                    engineId = id,
                    uplinkCapacity = router.fabricUplinkOf(id),
                    multicastToFabric = multicastTo.getValue(id),
                    unicastFromFabric = unicast { it.backgroundFromFabric ?: it.backgroundTraffic },
                    unicastToFabric = unicast { it.ingressBackgroundToFabric ?: Bandwidth.ZERO },
                    multicastFromFabric = multicastFrom.getValue(id),
                    priority = hw.multicastFabricPriority,
                )
            }
        return FabricDemand(routerId, hw.switchFabricBandwidth, engines)
    }

    /**
     * Checks that this snapshot belongs to [topology] ([topologyName] equals [Topology.name]) and that
     * every reference in it exists there: routers and interfaces of all forwarding entries, stream intents,
     * interface-load keys and the [backgroundMatrix] (whose ports must be edge ports). Also checks that stream ids are unique and that each [MulticastStream.intent]
     * fits its stream: its ports are edge ports, its rendezvous point is a candidate router, the tree enters on its source
     * port and leaves only on its receivers. All problems are reported at once.
     *
     * The builder ([sk.open.mnetcast.jungle.simulator.builder.networkState]) calls this unless told not to.
     *
     * @throws IllegalArgumentException listing all problems found.
     */
    fun validateAgainst(topology: Topology) {
        val problems =
            buildList {
                if (topologyName != topology.name) {
                    add("snapshot is of topology '$topologyName'")
                }

                fun check(
                    ref: InterfaceRef,
                    ctx: String,
                ) {
                    val router = topology.routerOrNull(ref.routerId)
                    if (router == null) {
                        add("$ctx: unknown router '${ref.routerId}'")
                    } else if (router.interfaceOrNull(ref.interfaceName) == null) {
                        add("$ctx: unknown interface '$ref'")
                    }
                }
                for (s in streams) {
                    val before = size
                    for (e in s.forwarding) {
                        check(e.incomingRef, "stream ${s.id}")
                        e.standbyRef?.let { check(it, "stream ${s.id} standby") }
                        e.outgoingRefs.forEach { check(it, "stream ${s.id}") }
                    }
                    for ((routerId, _, outgoing) in s.controlState) {
                        if (topology.routerOrNull(routerId) == null) add("stream ${s.id} control state: unknown router '$routerId'")
                        outgoing.forEach { check(InterfaceRef(routerId, it), "stream ${s.id} control state") }
                    }
                    val intent = s.intent ?: continue
                    val ports = intent.receivers + intent.sourcePort
                    ports.forEach { check(it, "stream ${s.id} intent") }
                    ports
                        .filter { topology.linkAt(it) != null }
                        .forEach { add("stream ${s.id} intent: $it is connected by a link, not an edge port") }
                    intent.rendezvousPoint?.let { rp ->
                        when (topology.routerOrNull(rp)?.rendezvousPointCandidate) {
                            null -> add("stream ${s.id} intent: unknown rendezvous point '$rp'")
                            false -> add("stream ${s.id} intent: '$rp' is not a rendezvous point candidate")
                            true -> Unit
                        }
                    }
                    if (size == before && s.forwarding.isNotEmpty()) {
                        if (s.forwarding.none { it.incomingRef == intent.sourcePort }) {
                            add("stream ${s.id}: the tree does not enter on the intent's source port ${intent.sourcePort}")
                        }
                        (s.receiverPorts(topology) - intent.receivers).forEach {
                            add("stream ${s.id}: the tree sends copies to $it, which is not a receiver of its intent")
                        }
                    }
                }
                interfaceLoads.keys.forEach { check(it, "interface load") }
                for ((ref, load) in interfaceLoads) {
                    val router = topology.routerOrNull(ref.routerId) ?: continue
                    val iface = router.interfaceOrNull(ref.interfaceName) ?: continue
                    val policy = router.qosOf(iface)
                    (
                        load.backgroundByQueue.keys +
                            load.backgroundMix
                                ?.byQueue
                                ?.keys
                                .orEmpty()
                    ).filter { id -> policy.queues.none { it.id == id } }
                        .forEach { add("interface load $ref: queue $it is not in QoS policy ${policy.name}") }
                }
                streams
                    .groupingBy { it.id }
                    .eachCount()
                    .filterValues { it > 1 }
                    .keys
                    .forEach { add("duplicate stream id '$it'") }
                backgroundMatrix?.let { matrix ->
                    (matrix.demands.flatMap { listOf(it.from, it.to) }.toSet() + matrix.transitRouters)
                        .filter { topology.routerOrNull(it) == null }
                        .forEach { add("background matrix: unknown router '$it'") }
                    (matrix.ingressShares.keys + matrix.egressShares.keys).forEach { ref ->
                        check(ref, "background matrix")
                        if (topology.linkAt(ref) != null) add("background matrix: $ref is connected by a link, not an edge port")
                    }
                }
                addAll(multicastPolicy.problemsIn(topology))
            }
        require(problems.isEmpty()) { "Network state does not match topology '${topology.name}':\n  " + problems.joinToString("\n  ") }
    }
}

/**
 * Lookup index of a [NetworkState]: stream positions in [NetworkState.streams] per port and router, kept in
 * ascending order so that results come in stream order. [replaced] updates it for one changed stream.
 */
private class StateIndex(
    val position: Map<String, Int>,
    val out: Map<InterfaceRef, List<Int>>,
    val into: Map<InterfaceRef, List<Int>>,
    val at: Map<RouterId, List<Int>>,
    val stateOnly: Map<RouterId, List<Int>>,
    val loadsAt: Map<RouterId, List<InterfaceLoad>>,
) {
    /** This index with the stream at [position] changed from [old] to [new]. */
    fun replaced(
        position: Int,
        old: MulticastStream,
        new: MulticastStream,
    ): StateIndex {
        val out = this.out.toMutableMap()
        val into = this.into.toMutableMap()
        val at = this.at.toMutableMap()
        val stateOnly = this.stateOnly.toMutableMap()
        keys(old).let { (o, i, a, r) ->
            o.forEach { out.without(it, position) }
            i.forEach { into.without(it, position) }
            a.forEach { at.without(it, position) }
            r.forEach { stateOnly.without(it, position) }
        }
        keys(new).let { (o, i, a, r) ->
            o.forEach { out.with(it, position) }
            i.forEach { into.with(it, position) }
            a.forEach { at.with(it, position) }
            r.forEach { stateOnly.with(it, position) }
        }
        val ids = if (old.id == new.id) this.position else this.position - old.id + (new.id to position)
        return StateIndex(ids, out, into, at, stateOnly, loadsAt)
    }

    /** This index with the loads of [loads]. */
    fun withLoads(loads: Map<InterfaceRef, InterfaceLoad>): StateIndex =
        StateIndex(position, out, into, at, stateOnly, loadsByRouter(loads))

    companion object {
        fun of(
            streams: List<MulticastStream>,
            loads: Map<InterfaceRef, InterfaceLoad>,
        ): StateIndex {
            val out = HashMap<InterfaceRef, MutableList<Int>>()
            val into = HashMap<InterfaceRef, MutableList<Int>>()
            val at = HashMap<RouterId, MutableList<Int>>()
            val stateOnly = HashMap<RouterId, MutableList<Int>>()
            streams.forEachIndexed { position, stream ->
                val (o, i, a, r) = keys(stream)
                o.forEach { out.getOrPut(it, ::mutableListOf) += position }
                i.forEach { into.getOrPut(it, ::mutableListOf) += position }
                a.forEach { at.getOrPut(it, ::mutableListOf) += position }
                r.forEach { stateOnly.getOrPut(it, ::mutableListOf) += position }
            }
            val positions = HashMap<String, Int>()
            streams.forEachIndexed { position, stream -> positions.putIfAbsent(stream.id, position) }
            return StateIndex(positions, out, into, at, stateOnly, loadsByRouter(loads))
        }

        private fun loadsByRouter(loads: Map<InterfaceRef, InterfaceLoad>): Map<RouterId, List<InterfaceLoad>> =
            loads.entries.groupBy({ it.key.routerId }, { it.value })

        /** Outgoing ports, incoming ports, routers with an entry, and routers with state only (RP, control state) of [stream]. */
        private fun keys(stream: MulticastStream): Keys =
            Keys(
                stream.forwarding.flatMap { it.outgoingRefs }.distinct(),
                stream.forwarding.flatMap { listOfNotNull(it.incomingRef, it.standbyRef) }.distinct(),
                stream.forwarding.map { it.routerId },
                (listOfNotNull(stream.intent?.rendezvousPoint) + stream.controlState.map { it.routerId }).distinct(),
            )

        private fun <K> MutableMap<K, List<Int>>.without(
            key: K,
            position: Int,
        ) {
            val list = get(key) ?: return
            val left = list - position
            if (left.isEmpty()) remove(key) else put(key, left)
        }

        private fun <K> MutableMap<K, List<Int>>.with(
            key: K,
            position: Int,
        ) {
            val list = get(key).orEmpty()
            val at = list.binarySearch(position)
            if (at < 0) put(key, list.toMutableList().also { it.add(-at - 1, position) })
        }
    }

    private data class Keys(
        val out: List<InterfaceRef>,
        val into: List<InterfaceRef>,
        val at: List<RouterId>,
        val stateOnly: List<RouterId>,
    )
}

/** An evaluation result that carries the settled [StreamDelivery] of its state, handed on to successors. */
internal interface Delivered {
    val delivery: StreamDelivery
}

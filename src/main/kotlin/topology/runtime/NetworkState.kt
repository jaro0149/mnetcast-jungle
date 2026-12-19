package sk.open.topology.runtime

import sk.open.topology.model.Defaults
import sk.open.topology.model.InterfaceRef
import sk.open.topology.model.ReplicationArchitecture
import sk.open.topology.model.RouterId
import sk.open.topology.model.Topology
import sk.open.topology.units.Bandwidth
import sk.open.topology.units.DataSize
import sk.open.topology.units.PacketRate
import sk.open.topology.units.sum
import kotlin.time.Duration

/*
 * Runtime (load-specific) part of the model: everything that changes with traffic
 * and multicast membership: active streams with their distribution trees and the
 * background traffic competing with them.
 *
 * It refers to the static model (sk.open.topology.model) only via ids/refs, so one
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
 * @property outgoing names of the interfaces the stream is replicated to. Must not be empty and
 * must not contain [incoming].
 */
data class MulticastForwardingEntry(
    val routerId: RouterId,
    val incoming: String,
    val outgoing: Set<String>,
) {
    init {
        require(outgoing.isNotEmpty()) { "$routerId: outgoing interface list must not be empty" }
        require(incoming !in outgoing) { "$routerId: incoming interface $incoming is also in outgoing list" }
    }

    /** Number of outgoing copies made on this router (`F_s` for this router in the replication demand formula). */
    val fanOut: Int get() = outgoing.size

    /** [incoming] as a globally unique reference. */
    val incomingRef: InterfaceRef get() = InterfaceRef(routerId, incoming)

    /** [outgoing] as globally unique references. */
    val outgoingRefs: List<InterfaceRef> get() = outgoing.map { InterfaceRef(routerId, it) }
}

/**
 * An active multicast stream - (S,G) or (*,G) - together with its distribution tree,
 * expressed as one [MulticastForwardingEntry] per router the stream traverses.
 *
 * The forwarding tree is runtime state: it changes with receiver joins/leaves and with
 * routing changes. It is supplied as input here (e.g. taken from MFIB dumps or computed
 * by a separate PIM/RPF model).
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
 * port adds that port's [sk.open.topology.model.NetworkInterface.l2Overhead]. Together with [bandwidth]
 * it determines [packetRate], which matters for forwarding-rate and replication-rate limits.
 * @property dscp DSCP marking (0..63); decides the egress queue via [sk.open.topology.model.QosPolicy.queueFor].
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
) {
    init {
        require(bandwidth > Bandwidth.ZERO) { "Stream $id: bandwidth must be positive" }
        require(packetSize > DataSize.ZERO) { "Stream $id: packet size must be positive" }
        require(dscp in 0..63) { "Stream $id: DSCP must be in 0..63" }
        require(burst >= packetSize) { "Stream $id: burst $burst must be at least the packet size $packetSize" }
        require(peakRate == null || peakRate >= bandwidth) { "Stream $id: peak rate must be at least the bandwidth" }
        require(maxDelay == null || maxDelay.isPositive()) { "Stream $id: delay budget must be positive" }
        val routers = forwarding.map { it.routerId }
        require(routers.size == routers.toSet().size) { "Stream $id: more than one forwarding entry per router" }
    }

    /**
     * The stream as it enters the network: [bandwidth], [burst], [peakRate] and one [packetSize] on top of
     * the peak rate.
     */
    val profile: TrafficProfile get() = TrafficProfile(bandwidth, burst, peakRate, packetSize)

    /** Packet rate excluding framing overhead: `bandwidth / (packetSize * 8)` (`PPS_s` in the replication demand formula). */
    val packetRate: PacketRate get() = bandwidth.packetRate(packetSize)

    /** The forwarding entry of this stream on [routerId], or `null` if the stream does not traverse it. */
    fun entryAt(routerId: RouterId): MulticastForwardingEntry? = forwarding.firstOrNull { it.routerId == routerId }

    /** Number of outgoing copies on [routerId]; 0 if the stream does not traverse it. */
    fun fanOutAt(routerId: RouterId): Int = entryAt(routerId)?.fanOut ?: 0

    /**
     * Forwarding entries where the stream enters the tree: those whose incoming interface is not fed by
     * the copies of another entry over a link of [topology]. Usually one; empty if the entries form a loop.
     */
    fun entryPoints(topology: Topology): List<MulticastForwardingEntry> {
        val fed = forwarding.flatMap { entry -> entry.outgoingRefs.mapNotNull { out -> topology.linkAt(out)?.otherEnd(out) } }.toSet()
        return forwarding.filter { it.incomingRef !in fed }
    }
}

/**
 * Traffic described by a token bucket with an optional peak rate: in any interval `t` it sends at most
 * `min(maxPacket + peakRate x t, burst + rate x t)`. The input of
 * [sk.open.topology.model.Router.queueingDelayBound]. Profiles of traffic sharing a queue add up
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
 * [sk.open.topology.model.QueueConfig.id]. The rates must not add up to more than [backgroundTraffic]; the
 * rest ([unassignedBackground]) is in the port's default queue
 * ([sk.open.topology.model.QosPolicy.defaultQueueId]) with no burst. Queue ids are checked against the port's
 * QoS policy by [NetworkState.validateAgainst]. See [NetworkState.backgroundInQueue].
 * @property backgroundPacketSize average layer-3 packet size of [backgroundTraffic]; `null` = unknown. Positive.
 * Gives [backgroundPacketRate], which counts towards the router's forwarding load
 * ([NetworkState.forwardingDemand]). Typical values: ~350 B for an Internet mix (IMIX), ~1400 B for bulk
 * transfers, 64-128 B for VoIP or market data.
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
) {
    init {
        require(backgroundTraffic >= Bandwidth.ZERO) { "Background traffic must not be negative" }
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
}

/**
 * Snapshot of the runtime state of a [Topology] at one point in time.
 *
 * Besides holding the data it implements the per-resource demand formulas of
 * the forwarding model, which should be checked as **separate** constraints:
 *
 * | Constraint                  | Demand function                      | Compare with                                      |
 * |-----------------------------|--------------------------------------|---------------------------------------------------|
 * | egress port bandwidth       | [egressDemand] / [egressUtilization] | [sk.open.topology.model.NetworkInterface.egressRate] |
 * | ingress port bandwidth      | [ingressDemand] / [ingressUtilization] | [sk.open.topology.model.NetworkInterface.speed] |
 * | replication packet rate     | [replicationDemand]                | [sk.open.topology.model.MulticastReplication.rate] |
 * | replication bandwidth       | [replicationThroughputDemand]      | [sk.open.topology.model.MulticastReplication.throughput] |
 * | engine fabric links, core   | [fabricDemand]                     | [sk.open.topology.model.Router.fabricUplinkOf], [sk.open.topology.model.RouterHardware.switchFabricBandwidth] |
 * | forwarding packet rate      | [forwardingDemand]                 | [sk.open.topology.model.RouterHardware.forwardingRate] |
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
 */
data class NetworkState(
    val topologyName: String,
    val streams: List<MulticastStream> = emptyList(),
    val interfaceLoads: Map<InterfaceRef, InterfaceLoad> = emptyMap(),
) {
    /** Streams replicated out of interface [ref] (`S_j` in the per-link bandwidth formula). */
    fun streamsOut(ref: InterfaceRef): List<MulticastStream> =
        streams.filter { s -> s.entryAt(ref.routerId)?.outgoing?.contains(ref.interfaceName) == true }

    /** Streams arriving on interface [ref] at their forwarding router. */
    fun streamsIn(ref: InterfaceRef): List<MulticastStream> = streams.filter { s -> s.entryAt(ref.routerId)?.incoming == ref.interfaceName }

    /** Multicast egress load of interface j: `B_egress,j = sum of B_s over all streams s in S_j`. */
    fun multicastEgress(ref: InterfaceRef): Bandwidth = streamsOut(ref).map { it.bandwidth }.sum()

    /** Multicast receive load of interface [ref]: the sum of streams whose forwarding entry arrives there. */
    fun multicastIngress(ref: InterfaceRef): Bandwidth = streamsIn(ref).map { it.bandwidth }.sum()

    /** Total egress demand of [ref]: [multicastEgress] + [InterfaceLoad.backgroundTraffic]. */
    fun egressDemand(ref: InterfaceRef): Bandwidth = multicastEgress(ref) + (interfaceLoads[ref]?.backgroundTraffic ?: Bandwidth.ZERO)

    /** Total receive demand of [ref]: [multicastIngress] + [InterfaceLoad.ingressBackgroundTraffic]. */
    fun ingressDemand(ref: InterfaceRef): Bandwidth =
        multicastIngress(ref) + (interfaceLoads[ref]?.ingressBackgroundTraffic ?: Bandwidth.ZERO)

    /**
     * [egressDemand] relative to the [sk.open.topology.model.NetworkInterface.egressRate] of [ref] in
     * [topology] (its speed, or its port shaper). Values above 1.0 mean the port is overloaded: queues
     * grow and packets are eventually dropped.
     *
     * @throws NoSuchElementException if [ref] does not exist in [topology].
     */
    fun egressUtilization(
        topology: Topology,
        ref: InterfaceRef,
    ): Double = egressDemand(ref) / topology.interfaceAt(ref).egressRate

    /**
     * [ingressDemand] relative to the physical [sk.open.topology.model.NetworkInterface.speed] of [ref] in
     * [topology]. Receive-side utilization is independent of egress shaping; values above 1.0 mean the
     * offered traffic exceeds the interface's receive capacity.
     *
     * @throws NoSuchElementException if [ref] does not exist in [topology].
     */
    fun ingressUtilization(
        topology: Topology,
        ref: InterfaceRef,
    ): Double = ingressDemand(ref) / topology.interfaceAt(ref).speed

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
     * physical ASIC copy operations.
     */
    fun replicationDemand(routerId: RouterId): PacketRate = streams.map { it.packetRate * it.fanOutAt(routerId) }.sum()

    /** Aggregate replicated output bandwidth on router [routerId]: `sum of B_s * F_s`. */
    fun replicationThroughputDemand(routerId: RouterId): Bandwidth = streams.map { it.bandwidth * it.fanOutAt(routerId) }.sum()

    /**
     * Packets per second router [routerId] has to forward, compared with
     * [sk.open.topology.model.RouterHardware.forwardingRate]:
     * - the [MulticastStream.packetRate] of every stream it has forwarding state for (one lookup per packet
     *   received, however many copies are made),
     * - the [InterfaceLoad.backgroundPacketRate] of each of its ports: every background packet sent out of a
     *   port was forwarded once by this router.
     *
     * Ports whose background has no [InterfaceLoad.backgroundPacketSize] are not counted, so unless every
     * loaded port of the router has one, the result is a lower bound.
     *
     * Example: a 2 Gbps stream of 1000 B packets (250 kpps) plus 7 Gbps of 500 B background on one port
     * (1.75 Mpps) gives 2 Mpps.
     */
    fun forwardingDemand(routerId: RouterId): PacketRate {
        val multicast = streams.filter { it.entryAt(routerId) != null }.map { it.packetRate }.sum()
        val background =
            interfaceLoads
                .filterKeys { it.routerId == routerId }
                .values
                .mapNotNull { it.backgroundPacketRate }
                .sum()
        return multicast + background
    }

    /**
     * Fabric load of router [routerId]: per forwarding engine and for the fabric core, including
     * who loses when an engine's fabric links are overloaded. See [FabricDemand] and
     * [EngineFabricDemand] for the result.
     *
     * **Multicast** (uncredited). For every stream on the router, outgoing ports on the engine where
     * the stream enters are switched locally and do not use the fabric. For ports on other
     * ("remote") engines, the copies depend on
     * [sk.open.topology.model.RouterHardware.replication]'s architecture:
     *
     * | Architecture | Sent into the fabric by the ingress engine | Delivered to each remote egress engine |
     * |--------------|--------------------------------------------|----------------------------------------|
     * | `INGRESS`    | `B x remote ports`                         | `B x its ports in the OIL`             |
     * | `EGRESS`     | `B x remote engines`                       | `B`                                    |
     * | `FABRIC`     | `B` (if there is any remote engine)        | `B`                                    |
     *
     * **Unicast** (credited). [InterfaceLoad.backgroundTraffic] of each port, capped at the port
     * speed, is counted as delivered from the fabric to the port's engine. Where it enters the
     * router is unknown, so it is assumed to come from another engine (worst case). It is not
     * counted in the to-fabric direction. On a single-engine router there is no fabric, so
     * nothing is counted.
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
     * @throws NoSuchElementException if [routerId], or an interface this snapshot refers to on
     * it, does not exist in [topology].
     */
    fun fabricDemand(
        topology: Topology,
        routerId: RouterId,
    ): FabricDemand {
        val router = topology.router(routerId)
        val hw = router.hardware
        val engineIds = hw.forwardingEngines.map { it.id }
        val multicastTo = engineIds.associateWith { Bandwidth.ZERO }.toMutableMap()
        val multicastFrom = engineIds.associateWith { Bandwidth.ZERO }.toMutableMap()

        for (stream in streams) {
            val entry = stream.entryAt(routerId) ?: continue
            val ingressEngine = router.engineOf(router.interfaceNamed(entry.incoming)).id
            val remotePortsByEngine =
                entry.outgoing
                    .groupBy { router.engineOf(router.interfaceNamed(it)).id }
                    .filterKeys { it != ingressEngine }
            if (remotePortsByEngine.isEmpty()) continue
            val b = stream.bandwidth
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
                val unicast =
                    if (!hasFabric) {
                        Bandwidth.ZERO
                    } else {
                        ports
                            .map { iface ->
                                minOf(interfaceLoads[router.ref(iface.name)]?.backgroundTraffic ?: Bandwidth.ZERO, iface.speed)
                            }.sum()
                    }
                EngineFabricDemand(
                    engineId = id,
                    uplinkCapacity = router.fabricUplinkOf(id),
                    multicastToFabric = multicastTo.getValue(id),
                    unicastFromFabric = unicast,
                    multicastFromFabric = multicastFrom.getValue(id),
                    priority = hw.multicastFabricPriority,
                )
            }
        return FabricDemand(routerId, hw.switchFabricBandwidth, engines)
    }

    /**
     * Checks that this snapshot belongs to [topology] ([topologyName] equals [Topology.name]) and that
     * every reference in it exists there: routers and interfaces of all forwarding entries and
     * interface-load keys. Also checks that stream ids are unique. All problems are reported at once.
     *
     * The builder ([sk.open.topology.builder.networkState]) calls this automatically.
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
                    for (e in s.forwarding) {
                        check(e.incomingRef, "stream ${s.id}")
                        e.outgoingRefs.forEach { check(it, "stream ${s.id}") }
                    }
                }
                interfaceLoads.keys.forEach { check(it, "interface load") }
                for ((ref, load) in interfaceLoads) {
                    val router = topology.routerOrNull(ref.routerId) ?: continue
                    val iface = router.interfaceOrNull(ref.interfaceName) ?: continue
                    val policy = router.qosOf(iface)
                    load.backgroundByQueue.keys
                        .filter { id -> policy.queues.none { it.id == id } }
                        .forEach { add("interface load $ref: queue $it is not in QoS policy ${policy.name}") }
                }
                streams
                    .groupingBy { it.id }
                    .eachCount()
                    .filterValues { it > 1 }
                    .keys
                    .forEach { add("duplicate stream id '$it'") }
            }
        require(problems.isEmpty()) { "Network state does not match topology '${topology.name}':\n  " + problems.joinToString("\n  ") }
    }
}

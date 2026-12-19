package sk.open.topology.runtime

import sk.open.topology.model.CongestionManagement
import sk.open.topology.model.InterfaceRef
import sk.open.topology.model.Link
import sk.open.topology.model.NetworkInterface
import sk.open.topology.model.QueueConfig
import sk.open.topology.model.Router
import sk.open.topology.model.RouterId
import sk.open.topology.model.Topology
import sk.open.topology.units.Bandwidth
import sk.open.topology.units.DataSize
import sk.open.topology.units.bytes
import sk.open.topology.units.sum
import kotlin.time.Duration

/*
 * End-to-end delay of a multicast stream along its distribution tree, and checks of how the
 * QoS policy of every hop treats it.
 *
 * The delay of one hop (router + the link behind its egress port) is
 *
 *   Router.transitDelay           forwarding latency, fabric latency, egress serialization
 * + Router.queueingDelayBound     egress queue, for the stream and everything sharing its queue
 * + Link.delay                    propagation + transmission equipment
 *
 * and a receiver's delay is the sum over the hops from the router where the stream enters to the
 * port towards the receiver. The fixed part (transit + link) is the delay of a packet that never
 * waits; the queueing part is the worst-case variation on top of it.
 */

/** How serious a [QosFinding] is. */
enum class Severity {
    /** The stream is delivered, but not as the policy intends, or part of its delay is not modelled. */
    WARNING,

    /** Packets of the stream are dropped, or its delay is unbounded or over its budget. */
    ERROR,
}

/**
 * One problem found by [endToEndDelay].
 *
 * @property severity how serious it is.
 * @property at the interface where it happens: usually an ingress or egress port of a hop.
 * @property message human-readable description.
 */
data class QosFinding(
    val severity: Severity,
    val at: InterfaceRef,
    val message: String,
) {
    override fun toString() = "$severity at $at: $message"
}

/**
 * Delay of one hop of a stream: through router [routerId] from [ingress] to [egress], then over the
 * link behind [egress] (if any).
 *
 * @property routerId router of the hop.
 * @property ingress interface the stream arrives on.
 * @property egress interface the copy leaves on.
 * @property queue egress queue the stream is classified into on [egress].
 * @property arrivingBurst burst of the stream when it reaches this hop: its
 * [MulticastStream.burst] plus what queueing on earlier hops added.
 * @property transitDelay [Router.transitDelay] from [ingress] to [egress].
 * @property queueingDelay [Router.queueingDelayBound] of [queue] for all its traffic;
 * [Duration.INFINITE] if unbounded.
 * @property link link behind [egress]; `null` if [egress] is an edge port towards receivers.
 */
data class HopDelay(
    val routerId: RouterId,
    val ingress: String,
    val egress: String,
    val queue: QueueConfig,
    val arrivingBurst: DataSize,
    val transitDelay: Duration,
    val queueingDelay: Duration,
    val link: Link?,
) {
    /** [egress] as a global reference. */
    val egressRef: InterfaceRef get() = InterfaceRef(routerId, egress)

    /** [Link.delay] of [link]; zero at an edge port. */
    val linkDelay: Duration get() = link?.delay ?: Duration.ZERO

    /** Delay of a packet that does not wait in the queue: [transitDelay] + [linkDelay]. */
    val fixedDelay: Duration get() = transitDelay + linkDelay

    /** Upper bound of the hop's delay: [fixedDelay] + [queueingDelay]. */
    val delayBound: Duration get() = fixedDelay + queueingDelay
}

/**
 * Path of a stream from the router where it enters to one receiver port.
 *
 * @property receiver edge port the last hop sends the stream out of.
 * @property hops hops in order from the first router; the last one's [HopDelay.egress] is [receiver].
 */
data class ReceiverPath(
    val receiver: InterfaceRef,
    val hops: List<HopDelay>,
) {
    /** Delay of a packet that never waits: the sum of [HopDelay.fixedDelay]. */
    val fixedDelay: Duration get() = hops.fold(Duration.ZERO) { sum, hop -> sum + hop.fixedDelay }

    /** Most a packet can wait in queues: the sum of [HopDelay.queueingDelay]. Also the bound of the delay variation (jitter). */
    val queueingDelay: Duration get() = hops.fold(Duration.ZERO) { sum, hop -> sum + hop.queueingDelay }

    /** Upper bound of the end-to-end delay: [fixedDelay] + [queueingDelay]; [Duration.INFINITE] if a queue is unbounded. */
    val delayBound: Duration get() = fixedDelay + queueingDelay
}

/**
 * Result of [endToEndDelay] for one stream.
 *
 * @property streamId [MulticastStream.id].
 * @property maxDelay the stream's delay budget ([MulticastStream.maxDelay]).
 * @property receivers one path per receiver port reached by the tree.
 * @property findings problems found on the way, errors and warnings, in the order found.
 */
data class StreamDelayReport(
    val streamId: String,
    val maxDelay: Duration?,
    val receivers: List<ReceiverPath>,
    val findings: List<QosFinding>,
) {
    /** Largest [ReceiverPath.delayBound]; zero if there are no receivers. */
    val worstCaseDelay: Duration get() = receivers.maxOfOrNull { it.delayBound } ?: Duration.ZERO

    /** Smallest [ReceiverPath.fixedDelay]: the fastest any receiver can get a packet. Zero if there are no receivers. */
    val bestCaseDelay: Duration get() = receivers.minOfOrNull { it.fixedDelay } ?: Duration.ZERO

    /** Findings of [Severity.ERROR]. */
    val errors: List<QosFinding> get() = findings.filter { it.severity == Severity.ERROR }

    /** `true` if there is no error: every receiver gets the stream within its budget, without drops. */
    val isCompliant: Boolean get() = errors.isEmpty()
}

/**
 * Computes the end-to-end delay of stream [streamId] to each of its receivers and checks every hop.
 *
 * **Path.** The tree is walked from each forwarding entry whose incoming interface is not fed by
 * another entry (the router where the stream enters). An outgoing interface with a link leads to the
 * next router; one without a link is a receiver port and ends a [ReceiverPath]. Delays run from the last
 * bit arriving at the first router to the last bit leaving the receiver port; the links from the source
 * and to the receiver hosts are not modelled.
 *
 * **Delay per hop** is described in [HopDelay]. The queueing bound uses the traffic of the stream's
 * queue on the egress port: the other streams ([NetworkState.streamsInQueue]) and the background traffic
 * ([NetworkState.backgroundInQueue]) as given, and this stream with its burst grown on earlier hops. After
 * a hop the stream's burst grows by `bandwidth x queueingDelay`. Bursts of the competing traffic are not
 * grown. A stream's [MulticastStream.peakRate] counts only on the router where it enters
 * ([MulticastStream.entryPoints]); behind it the stream may have been queued, so it is treated as able to
 * burst at line rate.
 *
 * **Checks**, reported as [QosFinding]s:
 *
 * | Check                                                           | Severity |
 * |-----------------------------------------------------------------|----------|
 * | DSCP not classified by the egress policy (default queue used)   | WARNING  |
 * | multicast replicated in software (latency not modelled)         | WARNING  |
 * | queue uses WRED (early drops) or ECN (UDP ignores marks)        | WARNING  |
 * | packet larger than the egress MTU                               | ERROR    |
 * | egress port overloaded ([NetworkState.egressUtilization] > 1)   | ERROR    |
 * | ingress port overloaded ([NetworkState.ingressUtilization] > 1) | ERROR    |
 * | line card overloaded (its ports' demand > [sk.open.topology.model.Slot.lineCardBandwidth]) | ERROR |
 * | queue traffic above its guaranteed rate, or queue can be starved | ERROR   |
 * | queue's combined burst larger than its effective depth           | ERROR   |
 * | fabric links of the hop's engines drop multicast                 | ERROR   |
 * | fabric core drops multicast ([FabricDemand.coreMulticastLoss])   | ERROR   |
 * | replication demand above the router's replication rate/throughput | ERROR  |
 * | packet rate of streams and background above the router's forwarding rate ([NetworkState.forwardingDemand]) | ERROR |
 * | copies sent to a router without state, wrong incoming interface (RPF), loop | ERROR |
 * | receiver's delay bound above [MulticastStream.maxDelay]          | ERROR    |
 *
 * Example:
 * ```
 * val report = state.endToEndDelay(topo, "tv-ch1")
 * report.receivers.forEach { println("${it.receiver}: ${it.fixedDelay} .. ${it.delayBound}") }
 * report.findings.forEach(::println)
 * ```
 *
 * @throws NoSuchElementException if there is no stream [streamId], or the snapshot refers to routers or
 * interfaces not in [topology] (see [NetworkState.validateAgainst]).
 */
fun NetworkState.endToEndDelay(
    topology: Topology,
    streamId: String,
): StreamDelayReport {
    val stream = streams.firstOrNull { it.id == streamId } ?: throw NoSuchElementException("No stream '$streamId'")
    return StreamDelayAnalysis(this, topology, stream).run()
}

/** [endToEndDelay] of every stream, in the order of [NetworkState.streams]. */
fun NetworkState.endToEndDelays(topology: Topology): List<StreamDelayReport> = streams.map { endToEndDelay(topology, it.id) }

/** Walks one stream's tree; see [endToEndDelay]. */
private class StreamDelayAnalysis(
    private val state: NetworkState,
    private val topology: Topology,
    private val stream: MulticastStream,
) {
    private val findings = mutableListOf<QosFinding>()
    private val receivers = mutableListOf<ReceiverPath>()
    private val fabricDemand = HashMap<RouterId, FabricDemand>()
    private val checkedFabricCores = HashSet<RouterId>()
    private val checkedLineCards = HashSet<Pair<RouterId, Int>>()
    private val checkedIngressPorts = HashSet<InterfaceRef>()

    /** Routers where each stream enters its tree; the only place its peak rate holds. */
    private val entryRouters = HashMap<String, Set<RouterId>>()

    fun run(): StreamDelayReport {
        val roots = stream.entryPoints(topology)
        if (roots.isEmpty() && stream.forwarding.isNotEmpty()) {
            error(stream.forwarding.first().incomingRef, "the stream has no entry point: its forwarding entries form a loop")
        }
        roots.forEach { visit(it, stream.burst, emptyList(), emptySet()) }
        stream.maxDelay?.let { budget ->
            receivers
                .filter { it.delayBound > budget }
                .forEach { error(it.receiver, "delay bound ${it.delayBound} exceeds the budget $budget") }
        }
        return StreamDelayReport(stream.id, stream.maxDelay, receivers.toList(), findings.toList())
    }

    private fun visit(
        entry: MulticastForwardingEntry,
        burst: DataSize,
        upstream: List<HopDelay>,
        visited: Set<RouterId>,
    ) {
        val router = topology.router(entry.routerId)
        checkReplication(router, entry)
        val ingress = router.interfaceNamed(entry.incoming)
        checkIngress(entry.incomingRef)
        val onPath = visited + router.id
        for (out in entry.outgoing.sorted()) {
            val hop = hop(router, ingress, router.interfaceNamed(out), burst)
            val path = upstream + hop
            val link = hop.link
            if (link == null) {
                receivers += ReceiverPath(hop.egressRef, path)
                continue
            }
            val next = link.otherEnd(hop.egressRef)
            val nextEntry = stream.entryAt(next.routerId)
            when {
                next.routerId in onPath -> {
                    error(hop.egressRef, "forwarding loop: copies return to ${next.routerId}")
                }

                nextEntry == null -> {
                    error(hop.egressRef, "copies go to ${next.routerId}, which has no forwarding state for the stream and drops them")
                }

                nextEntry.incoming != next.interfaceName -> {
                    error(
                        hop.egressRef,
                        "copies arrive at $next, but ${next.routerId} expects the stream on ${nextEntry.incoming} (RPF) and drops them",
                    )
                }

                else -> {
                    val grown = if (hop.queueingDelay.isFinite()) burst + stream.bandwidth.volumeIn(hop.queueingDelay) else burst
                    visit(nextEntry, grown, path, onPath)
                }
            }
        }
    }

    /** Reports offered receive traffic above the physical speed, once per visited ingress port. */
    private fun checkIngress(ref: InterfaceRef) {
        if (!checkedIngressPorts.add(ref)) return
        val ingress = topology.interfaceAt(ref)
        if (state.ingressUtilization(topology, ref) > 1.0) {
            error(ref, "ingress overloaded: demand ${state.ingressDemand(ref)} exceeds receive capacity ${ingress.speed}")
        }
    }

    /** Computes one hop and records its findings. */
    private fun hop(
        router: Router,
        ingress: NetworkInterface,
        egress: NetworkInterface,
        burst: DataSize,
    ): HopDelay {
        val ref = router.ref(egress.name)
        val policy = router.qosOf(egress)
        val queue = policy.queueFor(stream.dscp)
        val others =
            state
                .streamsInQueue(topology, ref, queue.id)
                .filter { it.id != stream.id }
                .map { profileAt(it, router.id) }
                .sum() + state.backgroundInQueue(topology, ref, queue.id)
        val own = profileAt(stream, router.id).copy(burst = burst)
        val traffic = others + own
        val queueing =
            router.queueingDelayBound(egress, queue, traffic.burst, traffic.rate, traffic.effectivePeakRate, traffic.maxPacket)

        if (policy.queues.none { stream.dscp in it.dscp }) {
            warning(
                ref,
                "DSCP ${stream.dscp} is not classified by QoS policy ${policy.name}; the stream falls into the default queue ${queue.name}",
            )
        }
        when (queue.congestion) {
            CongestionManagement.WRED -> {
                warning(ref, "queue ${queue.name} uses WRED: packets of the stream can be dropped before the queue is full")
            }

            CongestionManagement.ECN -> {
                warning(ref, "queue ${queue.name} uses ECN, which UDP multicast ignores: packets are dropped as with tail drop")
            }

            CongestionManagement.TAIL_DROP -> {}
        }
        if (stream.packetSize > egress.mtu.bytes) {
            error(ref, "packets of ${stream.packetSize} exceed the MTU of ${egress.mtu} B")
        }
        if (state.egressUtilization(topology, ref) > 1.0) {
            error(ref, "port overloaded: demand ${state.egressDemand(ref)} exceeds ${egress.egressRate}")
        }
        checkLineCard(router, egress, ref)
        val service = router.minimumServiceRate(egress, queue)
        if (service == Bandwidth.ZERO) {
            error(ref, "queue ${queue.name} can be starved by an unshaped queue served before it; queueing delay is unbounded")
        } else if (traffic.rate > service) {
            error(ref, "queue ${queue.name}: traffic ${traffic.rate} exceeds its guaranteed rate $service; queueing delay is unbounded")
        }
        val depth = router.effectiveQueueDepth(egress, queue)
        if (traffic.burst > depth) {
            error(ref, "queue ${queue.name}: bursts of up to ${traffic.burst} exceed its depth $depth; packets are dropped")
        }
        if (router.crossesFabric(ingress, egress)) checkFabric(router, ingress, egress, ref)

        return HopDelay(
            routerId = router.id,
            ingress = ingress.name,
            egress = egress.name,
            queue = queue,
            arrivingBurst = burst,
            transitDelay = router.transitDelay(ingress, egress, stream.packetSize),
            queueingDelay = queueing,
            link = topology.linkAt(ref),
        )
    }

    private fun checkFabric(
        router: Router,
        ingress: NetworkInterface,
        egress: NetworkInterface,
        at: InterfaceRef,
    ) {
        val demand = fabricDemand.getOrPut(router.id) { state.fabricDemand(topology, router.id) }
        val from = router.engineOf(ingress).id
        val to = router.engineOf(egress).id
        val loss = demand.engine(from).multicastLossToFabric + demand.engine(to).multicastLossFromFabric
        if (loss > Bandwidth.ZERO) {
            error(at, "the fabric of ${router.id} drops $loss of multicast between engines $from and $to")
        }
        if (checkedFabricCores.add(router.id) && demand.coreMulticastLoss > Bandwidth.ZERO) {
            error(
                at,
                "the fabric core of ${router.id} is overloaded (${demand.coreDemand} of ${demand.coreCapacity}) " +
                    "and drops ${demand.coreMulticastLoss} of multicast",
            )
        }
    }

    /** Checks the line card of [egress] once per card: the demand of all its ports against its bandwidth. */
    private fun checkLineCard(
        router: Router,
        egress: NetworkInterface,
        at: InterfaceRef,
    ) {
        if (!checkedLineCards.add(router.id to egress.slot)) return
        val slot = router.slots.first { it.number == egress.slot }
        val capacity = slot.lineCardBandwidth ?: return
        val demand = slot.interfaces.map { state.egressDemand(router.ref(it.name)) }.sum()
        if (demand > capacity) {
            error(at, "line card in slot ${slot.number} of ${router.id} overloaded: its ports' demand $demand exceeds $capacity")
        }
    }

    /**
     * [MulticastStream.profile] of [s] on router [routerId]: with its peak rate only where it enters the
     * tree, since behind that it may have been queued and can leave at line rate.
     */
    private fun profileAt(
        s: MulticastStream,
        routerId: RouterId,
    ): TrafficProfile {
        val entries = entryRouters.getOrPut(s.id) { s.entryPoints(topology).map { it.routerId }.toSet() }
        return if (routerId in entries) s.profile else s.profile.withoutPeakRate()
    }

    private fun checkReplication(
        router: Router,
        entry: MulticastForwardingEntry,
    ) {
        val replication = router.hardware.replication
        if (!replication.hardwareAccelerated) {
            warning(entry.incomingRef, "${router.id} replicates multicast in software; its latency and jitter are not included")
        }
        val rate = state.replicationDemand(router.id)
        val throughput = state.replicationThroughputDemand(router.id)
        if (rate > replication.rate || throughput > replication.throughput) {
            error(
                entry.incomingRef,
                "replication on ${router.id} is overloaded ($rate of ${replication.rate}, $throughput of ${replication.throughput}); copies are dropped",
            )
        }
        val forwarding = state.forwardingDemand(router.id)
        if (forwarding > router.hardware.forwardingRate) {
            error(
                entry.incomingRef,
                "forwarding on ${router.id} is overloaded: $forwarding exceeds its forwarding rate ${router.hardware.forwardingRate}; packets are dropped",
            )
        }
    }

    private fun warning(
        at: InterfaceRef,
        message: String,
    ) {
        findings += QosFinding(Severity.WARNING, at, message)
    }

    private fun error(
        at: InterfaceRef,
        message: String,
    ) {
        findings += QosFinding(Severity.ERROR, at, message)
    }
}

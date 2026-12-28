package sk.open.mnetcast.jungle.simulator.env

import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.routing.Routing
import sk.open.mnetcast.jungle.simulator.runtime.FabricDemand
import sk.open.mnetcast.jungle.simulator.runtime.FindingCode
import sk.open.mnetcast.jungle.simulator.runtime.MulticastLoads
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.runtime.NetworkSummary
import sk.open.mnetcast.jungle.simulator.runtime.QosFinding
import sk.open.mnetcast.jungle.simulator.runtime.StreamDelayReport
import sk.open.mnetcast.jungle.simulator.runtime.StreamDelivery
import sk.open.mnetcast.jungle.simulator.runtime.StreamProtection
import sk.open.mnetcast.jungle.simulator.runtime.delivery
import sk.open.mnetcast.jungle.simulator.runtime.endToEndDelays
import sk.open.mnetcast.jungle.simulator.runtime.multicastLoads
import sk.open.mnetcast.jungle.simulator.runtime.networkSummary
import sk.open.mnetcast.jungle.simulator.runtime.protection

/**
 * The evaluation of one [state] over [routing]'s topology that the observation ([ObservationEncoder]) and the reward
 * ([RewardFunction]) both read, computed once and lazily: the per-stream reports, the network summary, the delivery,
 * the multicast loads, the fabric demand of every router and the protection analysis.
 *
 * The state caches its own evaluation ([endToEndDelays], [delivery]); this class adds the figures that are
 * recomputed on every call ([networkSummary], fabric demands), so that one environment step evaluates them once.
 */
class StateMetrics(
    val state: NetworkState,
    val routing: Routing,
) {
    val topology: Topology get() = routing.topology

    /** [NetworkState.endToEndDelays], in [NetworkState.streams] order. */
    val reports: List<StreamDelayReport> by lazy { state.endToEndDelays(topology) }

    /** [NetworkState.networkSummary]. */
    val summary: NetworkSummary by lazy { state.networkSummary(topology) }

    /** [NetworkState.delivery]. */
    val delivery: StreamDelivery by lazy { state.delivery(topology) }

    /** [NetworkState.protection], in [NetworkState.streams] order. */
    val protection: List<StreamProtection> by lazy { state.protection(topology) }

    internal val loads: MulticastLoads by lazy { state.multicastLoads(topology, delivery) }

    /**
     * Share of the multicast traffic sent into a link that is lost there because the link is overloaded
     * ([overloadedSender]), by the sending interface; links without such a loss are left out. It is the mean loss rate
     * of the streams sent over the link in that direction, weighted by their bandwidth.
     */
    val linkLoss: Map<InterfaceRef, Double> by lazy {
        val lost = LinkedHashMap<InterfaceRef, Double>()
        state.streams.zip(reports).forEach { (stream, report) ->
            val kept = LinkedHashMap<InterfaceRef, Double>()
            report.findings.forEach { finding ->
                finding.overloadedSender(topology)?.let { kept.merge(it, 1 - finding.magnitude, Double::times) }
            }
            kept.forEach { (sender, share) ->
                lost.merge(sender, (1 - share) * stream.bandwidth.bitsPerSecond, Double::plus)
            }
        }
        lost.mapValues { (sender, bits) -> bits / state.streamsOut(sender).sumOf { it.bandwidth.bitsPerSecond.toDouble() } }
    }

    /** [NetworkState.fabricDemand] of every router, in [Topology.routers] order. */
    val fabric: List<FabricDemand> by lazy { topology.routers.map { state.fabricDemand(topology, it.id, delivery) } }

    /**
     * Highest fabric utilization of every router, in [Topology.routers] order: the core's, or one engine's fabric
     * links in either direction; 0 on a router whose fabric carries nothing.
     */
    val fabricUtilization: DoubleArray by lazy {
        DoubleArray(topology.routers.size) { i ->
            val f = fabric[i]
            maxOf(f.coreUtilization, f.engines.maxOfOrNull { maxOf(it.toFabricUtilization, it.fromFabricUtilization) } ?: 0.0)
                .takeIf { it.isFinite() } ?: UNBOUNDED_UTILIZATION
        }
    }

    /**
     * Replication utilization of every router, in [Topology.routers] order: the larger of its replication rate and
     * throughput utilization (`1 −` [NetworkSummary.replicationHeadroom]); 0 on routers that do not replicate.
     */
    val replicationUtilization: DoubleArray by lazy {
        DoubleArray(topology.routers.size) { i ->
            val limits = topology.routers[i].hardware.replication
            maxOf(loads.replication(i) / limits.rate, loads.replicationThroughput(i) / limits.throughput)
        }
    }

    /** Forwarding utilization of every router, in [Topology.routers] order: [NetworkState.forwardingDemand] / forwarding rate. */
    val forwardingUtilization: DoubleArray by lazy {
        DoubleArray(topology.routers.size) { i ->
            val router = topology.routers[i]
            state.forwardingDemand(router.id, delivery) / router.hardware.forwardingRate
        }
    }

    /** Route-table and outgoing-interface-table utilization of every router, in [Topology.routers] order. */
    val stateTableUtilization: Array<DoubleArray> by lazy {
        val routes = DoubleArray(topology.routers.size)
        val outgoing = DoubleArray(topology.routers.size)
        topology.routers.forEachIndexed { i, router ->
            val table = state.multicastRouteTable(router.id)
            val limits = router.hardware.replication
            routes[i] = table.size.toDouble() / limits.maxRoutes
            outgoing[i] = table.sumOf { it.outgoing.size }.toDouble() / limits.maxOutgoingInterfaces
        }
        arrayOf(routes, outgoing)
    }

    /**
     * Highest utilization of any link (egress), router fabric or replication engine: what the headroom term of
     * the reward compares with its threshold.
     */
    val maxUtilization: Double by lazy {
        maxOf(summary.maxLinkUtilization, fabricUtilization.maxOrNull() ?: 0.0, replicationUtilization.maxOrNull() ?: 0.0)
    }

    private companion object {
        /** Stands in for an infinite utilization (traffic on an engine without ports), to keep features finite. */
        const val UNBOUNDED_UTILIZATION = 10.0
    }
}

/**
 * The sending interface of the overloaded link that this finding is about: its queue or buffer, or the port at the
 * link's other end, gets more than it can take. `null` for other findings, and on ports without a link.
 */
internal fun QosFinding.overloadedSender(topology: Topology): InterfaceRef? {
    val link = topology.linkAt(at) ?: return null
    return when (code) {
        FindingCode.QUEUE_OVERLOAD, FindingCode.BUFFER_OVERFLOW -> at
        FindingCode.INGRESS_OVERLOAD -> link.otherEnd(at)
        else -> null
    }
}

package sk.open.topology.env

import sk.open.topology.model.Topology
import sk.open.topology.routing.Routing
import sk.open.topology.runtime.FabricDemand
import sk.open.topology.runtime.MulticastLoads
import sk.open.topology.runtime.NetworkState
import sk.open.topology.runtime.NetworkSummary
import sk.open.topology.runtime.StreamDelayReport
import sk.open.topology.runtime.StreamDelivery
import sk.open.topology.runtime.StreamProtection
import sk.open.topology.runtime.delivery
import sk.open.topology.runtime.endToEndDelays
import sk.open.topology.runtime.multicastLoads
import sk.open.topology.runtime.networkSummary
import sk.open.topology.runtime.protection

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

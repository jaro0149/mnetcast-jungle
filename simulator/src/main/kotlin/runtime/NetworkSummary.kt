package sk.open.mnetcast.jungle.simulator.runtime

import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.sum
import kotlin.math.ceil

/**
 * Network-wide figures of a [NetworkState], for the efficiency and headroom parts of a reward. Loads are those that
 * arrive ([NetworkState.delivery]): multicast dropped upstream is not counted on the links and routers behind.
 *
 * @property maxLinkUtilization highest [NetworkState.egressUtilization] of a port with a link; 0 without links.
 * @property p95LinkUtilization 95th percentile (nearest rank) of the same; 0 without links.
 * @property multicastLinkBandwidth multicast on links: the sum over linked ports of [NetworkState.multicastEgress],
 * i.e. bandwidth x hops of all trees. Lower means more efficient trees.
 * @property activeRendezvousPoints routers that are the rendezvous point of at least one stream's intent.
 * @property replicationHeadroom for every router that replicates: `1 − max(rate, throughput utilization)` of its
 * replication; negative when overloaded.
 * @property stateTableHeadroom for every router with multicast state: `1 − max(route, outgoing-interface
 * utilization)` of its tables; negative when they overflow.
 * @property viewers viewers of all streams: the sum of [StreamDelayReport.viewers].
 * @property lostViewers viewers' worth of lost streams: the sum of [StreamDelayReport.lostViewers]. `lostViewers /
 * viewers` is the viewer-weighted loss rate.
 * @property viewersOverBudget viewers not getting their stream within its budget, unreached ones included: the sum
 * of [StreamDelayReport.viewersOverBudget].
 * @property unprotectedViewers viewers behind receiver ports that a single link or transit-router failure would cut
 * off until the network re-converges: the sum of [StreamProtection.unprotectedViewers] ([protection]). MoFRR
 * lowers it.
 */
data class NetworkSummary(
    val maxLinkUtilization: Double,
    val p95LinkUtilization: Double,
    val multicastLinkBandwidth: Bandwidth,
    val activeRendezvousPoints: Set<RouterId>,
    val replicationHeadroom: Map<RouterId, Double>,
    val stateTableHeadroom: Map<RouterId, Double>,
    val viewers: Long = 0,
    val lostViewers: Double = 0.0,
    val viewersOverBudget: Long = 0,
    val unprotectedViewers: Long = 0,
) {
    /** [lostViewers] / [viewers]; 0 without viewers. */
    val viewerLossRate: Double get() = if (viewers == 0L) 0.0 else lostViewers / viewers

    /** Smallest [replicationHeadroom]; 1 if no router replicates. */
    val minReplicationHeadroom: Double get() = replicationHeadroom.values.minOrNull() ?: 1.0

    /** Smallest [stateTableHeadroom]; 1 if no router holds state. */
    val minStateTableHeadroom: Double get() = stateTableHeadroom.values.minOrNull() ?: 1.0
}

/**
 * Computes the [NetworkSummary] of this state over [topology].
 *
 * Example:
 * ```
 * val summary = state.networkSummary(topology)
 * summary.p95LinkUtilization          // e.g. 0.62
 * summary.multicastLinkBandwidth      // e.g. 84 Gbps over all links
 * ```
 */
fun NetworkState.networkSummary(topology: Topology): NetworkSummary {
    val delivery = delivery(topology)
    val linked = topology.links.flatMap { it.endpoints }
    val loads = MulticastLoads(this, topology, delivery)
    val multicast = linked.map(loads::egress)
    // egressUtilization, with each port's multicast computed once.
    val utilizations =
        linked.indices
            .map {
                (multicast[it] + (interfaceLoads[linked[it]]?.backgroundTraffic ?: Bandwidth.ZERO)) /
                    topology.interfaceAt(linked[it]).egressRate
            }.sorted()
    val p95 = if (utilizations.isEmpty()) 0.0 else utilizations[ceil(utilizations.size * PERCENTILE).toInt() - 1]
    val replicating = topology.routers.filter { r -> streamsAt(r.id).any { it.fanOutAt(r.id) > 0 } }
    val routeTables = topology.routers.map { it.id }.let { ids -> ids.zip(ids.parallelMap(::multicastRouteTable)).toMap() }
    val holdingState = topology.routers.filter { routeTables.getValue(it.id).isNotEmpty() }
    val reports = endToEndDelays(topology)
    return NetworkSummary(
        maxLinkUtilization = utilizations.lastOrNull() ?: 0.0,
        p95LinkUtilization = p95,
        multicastLinkBandwidth = multicast.sum(),
        activeRendezvousPoints = streams.mapNotNull { it.intent?.rendezvousPoint }.toSet(),
        replicationHeadroom =
            replicating.associate { r ->
                val limits = r.hardware.replication
                r.id to
                    1 -
                    maxOf(
                        loads.replication(r.id) / limits.rate,
                        loads.replicationThroughput(r.id) / limits.throughput,
                    )
            },
        stateTableHeadroom =
            holdingState.associate { r ->
                val limits = r.hardware.replication
                r.id to
                    1 -
                    maxOf(
                        routeTables.getValue(r.id).size.toDouble() / limits.maxRoutes,
                        routeTables.getValue(r.id).sumOf { it.outgoing.size }.toDouble() / limits.maxOutgoingInterfaces,
                    )
            },
        viewers = reports.sumOf { it.viewers.toLong() },
        lostViewers = reports.sumOf { it.lostViewers },
        viewersOverBudget = reports.sumOf { it.viewersOverBudget.toLong() },
        unprotectedViewers = protection(topology).sumOf { it.unprotectedViewers.toLong() },
    )
}

private const val PERCENTILE = 0.95

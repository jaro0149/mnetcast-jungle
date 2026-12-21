package sk.open.mnetcast.jungle.simulator.runtime

import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import kotlin.math.abs

/**
 * Unicast traffic offered from router [from] to router [to]. `from == to` is traffic between edge ports of
 * one router, which never crosses a link.
 *
 * @property rate offered rate; not negative.
 */
data class TrafficDemand(
    val from: RouterId,
    val to: RouterId,
    val rate: Bandwidth,
) {
    init {
        require(rate >= Bandwidth.ZERO) { "Demand $from -> $to must not be negative" }
    }
}

/**
 * The background (unicast) traffic of a [NetworkState] as demands between routers, which is what stays the
 * same when the network changes: the per-interface [InterfaceLoad]s are only this matrix routed over one
 * particular set of working links. Keeping the matrix lets the background follow the routing after a link
 * failure or repair ([sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane.rerouteBackground]).
 *
 * Traffic of router `a` enters the network on its edge ports in proportion to [ingressShares], and traffic
 * to `a` leaves on its edge ports in proportion to [egressShares].
 *
 * Example: 3 Gbps from `edge1` to `edge2`, entering and leaving on one port each.
 * ```
 * UnicastTrafficMatrix(
 *     demands = listOf(TrafficDemand("edge1", "edge2", 3.gbps)),
 *     ingressShares = mapOf(InterfaceRef("edge1", "eth0/1") to 1.0),
 *     egressShares = mapOf(InterfaceRef("edge2", "eth0/1") to 1.0),
 * )
 * ```
 *
 * @property demands one per ordered router pair at most.
 * @property ingressShares fraction of its router's sent traffic entering on each edge port; per router, the
 * shares add up to 1. Every router that sends must have at least one.
 * @property egressShares fraction of its router's received traffic leaving on each edge port; per router, the
 * shares add up to 1. Every router that receives must have at least one.
 * @property maximumLinkUtilization most of a link's egress rate the background may use, in `(0, 1]`. Demands
 * are offered rates: where routing puts more on a link (e.g. after a failure), senders back off like TCP and
 * the demands crossing it are throttled ([sk.open.mnetcast.jungle.simulator.routing.route]).
 * @property transitRouters gateways to networks outside the topology (Internet transit, peering): their traffic
 * enters and leaves the router itself, on no modelled port, so they need no shares, and must have none.
 */
data class UnicastTrafficMatrix(
    val demands: List<TrafficDemand>,
    val ingressShares: Map<InterfaceRef, Double>,
    val egressShares: Map<InterfaceRef, Double>,
    val maximumLinkUtilization: Double = 1.0,
    val transitRouters: Set<RouterId> = emptySet(),
) {
    init {
        require(maximumLinkUtilization > 0.0 && maximumLinkUtilization <= 1.0) {
            "Maximum link utilization must be in (0, 1], was $maximumLinkUtilization"
        }
        val pairs = demands.map { it.from to it.to }
        require(pairs.size == pairs.toSet().size) { "Duplicate demands between the same routers" }
        requireShares(ingressShares, demands.filter { it.rate > Bandwidth.ZERO }.map { it.from }.toSet() - transitRouters, "ingress")
        requireShares(egressShares, demands.filter { it.rate > Bandwidth.ZERO }.map { it.to }.toSet() - transitRouters, "egress")
        val withPorts = (ingressShares.keys + egressShares.keys).map { it.routerId }.toSet()
        (transitRouters intersect withPorts).let { require(it.isEmpty()) { "Transit routers $it must not have edge-port shares" } }
    }

    /** Sum of all demands. */
    val total: Bandwidth get() = Bandwidth(demands.sumOf { it.rate.bitsPerSecond })

    private fun requireShares(
        shares: Map<InterfaceRef, Double>,
        routers: Set<RouterId>,
        name: String,
    ) {
        require(shares.values.all { it.isFinite() && it in 0.0..1.0 }) { "The $name shares must be in 0..1" }
        val byRouter = shares.entries.groupBy({ it.key.routerId }, { it.value })
        (routers - byRouter.keys).let { require(it.isEmpty()) { "Routers $it have demands but no $name ports" } }
        byRouter.forEach { (router, values) ->
            require(abs(values.sum() - 1.0) < SHARE_TOLERANCE) { "The $name shares of $router add up to ${values.sum()}, not 1" }
        }
    }
}

private const val SHARE_TOLERANCE = 1e-6

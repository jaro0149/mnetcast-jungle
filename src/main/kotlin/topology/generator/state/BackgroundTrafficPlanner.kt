package sk.open.topology.generator.state

import sk.open.topology.model.InterfaceRef
import sk.open.topology.model.Router
import sk.open.topology.model.RouterId
import sk.open.topology.model.Topology
import sk.open.topology.routing.Routing
import sk.open.topology.runtime.TrafficDemand
import sk.open.topology.runtime.UnicastTrafficMatrix
import sk.open.topology.units.Bandwidth
import kotlin.math.roundToLong

/**
 * Plans background traffic as a unicast traffic matrix routed over the topology, independently of where the
 * multicast streams are, so that moving a stream's tree does not find links that were artificially emptied or
 * filled for the initial placement.
 *
 * 1. Every edge port (interface without a link) gets an offered ingress rate (`speed x u`) and an absorbed
 *    egress rate (`egress rate x u`), each with its own sampled utilization `u` ([sampleUtilization]). On a
 *    hot spot (a router with a [hotSpotFactor] above 1, e.g. a data centre or popular servers) both are
 *    multiplied by the factor, up to the port's full rate.
 * 2. Within each connected component, `T` is the smaller of the summed ingress and egress offers (what enters
 *    must leave). With transit gateways in the component (see below), [transitShare] of `T` comes from the
 *    Internet: the gateways send it to the routers in proportion to their egress offers, and the routers send
 *    [transitUpstreamRatio] of that back to the gateways in proportion to their ingress offers. The rest of `T`
 *    is a gravity model among the routers: `a` sends `b` the rate `T_local x in(a) / sum in x out(b) / sum out`.
 *    Edge ports therefore carry at most their offers, and exactly them on the side with less offered traffic;
 *    traffic between ports of one router stays inside it.
 * 3. Each demand is spread over its equal-cost paths ([Routing.spread]), loading the links on the way.
 * 4. If a link would exceed [maximumLinkUtilization], the whole component's matrix is scaled down so that its
 *    busiest link sits at that limit. Background alone never overloads a link; multicast comes on top.
 *
 * **Transit gateways** ([UnicastTrafficMatrix.transitRouters]) are the [transitGateways] best-connected routers
 * of a component that have no edge ports (most adjacencies, then most link capacity, then id): in a galaxy,
 * core and bridge routers, where Internet transit and peering attach. A component without such routers has no
 * transit traffic.
 *
 * The result is a [UnicastTrafficMatrix], stored in the state, so the same demands can be routed again after
 * a failure ([sk.open.topology.routing.MulticastControlPlane.rerouteBackground]).
 *
 * @param routing unicast routing the demands follow.
 * @param maximumLinkUtilization highest background utilization of a linked interface, in `0..1`.
 * @param transitShare share of a component's traffic that enters from the Internet at its gateways, in `0..1`.
 * @param transitUpstreamRatio traffic sent to the gateways relative to the traffic they send, in `0..1`.
 * @param transitGateways most transit gateways per component.
 * @param hotSpotFactor multiplier of each router's edge-port offers; 1 = no hot spot.
 * @param sampleUtilization draws one edge port's target utilization in `0..1`.
 */
internal class BackgroundTrafficPlanner(
    private val routing: Routing,
    private val maximumLinkUtilization: Double,
    private val transitShare: Double = 0.0,
    private val transitUpstreamRatio: Double = 0.0,
    private val transitGateways: Int = 0,
    private val hotSpotFactor: (RouterId) -> Double = { 1.0 },
    private val sampleUtilization: () -> Double,
) {
    private val topology: Topology = routing.topology

    /** The matrix, already scaled to [maximumLinkUtilization]; route it with [route]. */
    fun plan(): UnicastTrafficMatrix {
        val edgePorts =
            topology.routers.flatMap { router -> router.interfaces.map { router.ref(it.name) } }.filter { topology.linkAt(it) == null }
        val offeredIn = linkedMapOf<InterfaceRef, Double>()
        val offeredOut = linkedMapOf<InterfaceRef, Double>()
        edgePorts.forEach { ref ->
            val iface = topology.interfaceAt(ref)
            val factor = hotSpotFactor(ref.routerId)
            offeredIn[ref] = iface.speed.bitsPerSecond * minOf(1.0, sampleUtilization() * factor)
            offeredOut[ref] = iface.egressRate.bitsPerSecond * minOf(1.0, sampleUtilization() * factor)
        }
        val componentByRouter = componentsOf(routing)
        val withPorts = edgePorts.map { it.routerId }.toSet()
        val gatewaysByComponent =
            if (transitShare <= 0.0 || transitGateways <= 0) {
                emptyMap()
            } else {
                topology.routers
                    .filter { it.id !in withPorts }
                    .sortedWith(
                        compareByDescending<Router> { routing.adjacencies[it.id].orEmpty().size }
                            .thenByDescending { r ->
                                routing.adjacencies[r.id].orEmpty().sumOf { a -> a.links.sumOf { topology.capacityOf(it).bitsPerSecond } }
                            }.thenBy { it.id },
                    ).groupBy { componentByRouter.getValue(it.id) }
                    .mapValues { (_, routers) -> routers.take(transitGateways).map { it.id } }
            }
        val demands =
            edgePorts
                .groupBy { componentByRouter.getValue(it.routerId) }
                .flatMap { (component, ports) -> componentDemands(ports, gatewaysByComponent[component].orEmpty(), offeredIn, offeredOut) }
        val gateways = demands.flatMap { listOf(it.from, it.to) }.filter { it !in withPorts }.toSet()
        return UnicastTrafficMatrix(demands, sharesOf(offeredIn), sharesOf(offeredOut), maximumLinkUtilization, gateways)
    }

    /**
     * Gravity and transit demands among one component's edge [ports] and [gateways], scaled so no link exceeds
     * the limit.
     */
    private fun componentDemands(
        ports: List<InterfaceRef>,
        gateways: List<RouterId>,
        offeredIn: Map<InterfaceRef, Double>,
        offeredOut: Map<InterfaceRef, Double>,
    ): List<TrafficDemand> {
        val totalIn = ports.sumOf { offeredIn.getValue(it) }
        val totalOut = ports.sumOf { offeredOut.getValue(it) }
        if (totalIn <= 0.0 || totalOut <= 0.0) return emptyList()
        val total = minOf(totalIn, totalOut)
        val inByRouter = ports.groupBy { it.routerId }.mapValues { (_, p) -> p.sumOf { offeredIn.getValue(it) } / totalIn }
        val outByRouter = ports.groupBy { it.routerId }.mapValues { (_, p) -> p.sumOf { offeredOut.getValue(it) } / totalOut }
        val downstream = if (gateways.isEmpty()) 0.0 else total * transitShare
        val upstream = downstream * transitUpstreamRatio
        val local = total - downstream
        val rates = LinkedHashMap<Pair<RouterId, RouterId>, Double>()
        inByRouter.forEach { (from, inShare) ->
            outByRouter.forEach { (to, outShare) -> if (inShare > 0.0 && outShare > 0.0) rates[from to to] = local * inShare * outShare }
        }
        gateways.forEach { gateway ->
            outByRouter.forEach { (to, share) -> if (share > 0.0) rates[gateway to to] = downstream / gateways.size * share }
            inByRouter.forEach { (from, share) ->
                if (share > 0.0 && upstream > 0.0) rates[from to gateway] = upstream / gateways.size * share
            }
        }

        val linkLoad = HashMap<InterfaceRef, Double>()
        rates.filter { (pair, _) -> pair.first != pair.second }.forEach { (pair, rate) ->
            routing.spread(pair.first, pair.second)?.egress?.forEach { (ref, share) -> linkLoad.merge(ref, rate * share, Double::plus) }
        }
        val busiest = linkLoad.maxOfOrNull { (ref, load) -> load / topology.interfaceAt(ref).egressRate.bitsPerSecond } ?: 0.0
        val scale = if (busiest > maximumLinkUtilization) maximumLinkUtilization / busiest else 1.0
        return rates.map { (pair, rate) -> TrafficDemand(pair.first, pair.second, Bandwidth((rate * scale).roundToLong())) }
    }

    /** Each port's fraction of its router's offered traffic; routers without any offer get no shares. */
    private fun sharesOf(offered: Map<InterfaceRef, Double>): Map<InterfaceRef, Double> =
        offered.entries
            .groupBy { it.key.routerId }
            .values
            .flatMap { entries ->
                val sum = entries.sumOf { it.value }
                if (sum <= 0.0) emptyList() else entries.map { it.key to it.value / sum }
            }.toMap()
}

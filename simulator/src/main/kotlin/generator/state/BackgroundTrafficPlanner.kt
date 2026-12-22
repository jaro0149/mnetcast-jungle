package sk.open.mnetcast.jungle.simulator.generator.state

import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.NetworkInterface
import sk.open.mnetcast.jungle.simulator.model.Router
import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.routing.Routing
import sk.open.mnetcast.jungle.simulator.runtime.TrafficDemand
import sk.open.mnetcast.jungle.simulator.runtime.UnicastTrafficMatrix
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import kotlin.math.roundToLong

/**
 * Plans background traffic as a unicast traffic matrix routed over the topology, independently of where the
 * multicast streams are, so that moving a stream's tree does not find links that were artificially emptied or
 * filled for the initial placement.
 *
 * 1. Every endpoint port ([Topology.isEndpointPort]) gets an offered ingress rate (`speed x u`) and an absorbed
 *    egress rate (`egress rate x u`), each with its own sampled utilization `u` ([sampleUtilization]). On a
 *    hot spot (a router with a [hotSpotFactor] above 1, e.g. a data centre or popular servers) both are
 *    multiplied by the factor, up to the port's full rate.
 * 2. Within each connected component, `T` is the smaller of the summed ingress and egress offers (what enters
 *    must leave). With transit in the component (see below), [transitShare] of `T` comes from the Internet:
 *    it enters at the transit points and goes to the routers in proportion to their egress offers, and the
 *    routers send [transitUpstreamRatio] of that back in proportion to their ingress offers. The rest of `T`
 *    is a gravity model among the routers: `a` sends `b` the rate `T_local x in(a) / sum in x out(b) / sum out`.
 *    Edge ports therefore carry at most their offers, and exactly them on the side with less offered traffic;
 *    traffic between ports of one router stays inside it.
 * 3. Each demand is spread over its equal-cost paths ([Routing.spread]), loading the links on the way.
 * 4. If a link would exceed [maximumLinkUtilization], the whole component's matrix is scaled down so that its
 *    busiest link sits at that limit. Background alone never overloads a link; multicast comes on top.
 *
 * **Transit points.** A component with transit ports ([Topology.transitPorts]) exchanges its transit traffic
 * through them: each provider carries the share [providerWeight] gives it among the component's providers, split
 * over the provider's ports by their speed, in both directions. The ports get ingress and egress shares like
 * endpoint ports; a gateway router that also has endpoint ports mixes both in its shares. A component without
 * transit ports falls back to **transit gateways** ([UnicastTrafficMatrix.transitRouters]): the
 * [transitGateways] best-connected routers without ports (most adjacencies, then most link capacity, then id),
 * whose traffic enters on no modelled port, shared equally. A component with neither has no transit traffic.
 *
 * The result is a [UnicastTrafficMatrix], stored in the state, so the same demands can be routed again after
 * a failure ([sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane.rerouteBackground]).
 *
 * @param routing unicast routing the demands follow.
 * @param maximumLinkUtilization highest background utilization of a linked interface, in `0..1`.
 * @param transitShare share of a component's traffic that enters from the Internet at its gateways, in `0..1`.
 * @param transitUpstreamRatio traffic sent to the gateways relative to the traffic they send, in `0..1`.
 * @param transitGateways most transit gateways per component without transit ports.
 * @param providerWeight relative traffic volume of each transit provider ([NetworkInterface.transitProvider]).
 * @param hotSpotFactor multiplier of each router's edge-port offers; 1 = no hot spot.
 * @param sampleUtilization draws one edge port's target utilization in `0..1`.
 */
internal class BackgroundTrafficPlanner(
    private val routing: Routing,
    private val maximumLinkUtilization: Double,
    private val transitShare: Double = 0.0,
    private val transitUpstreamRatio: Double = 0.0,
    private val transitGateways: Int = 0,
    private val providerWeight: (String) -> Double = { 1.0 },
    private val hotSpotFactor: (RouterId) -> Double = { 1.0 },
    private val sampleUtilization: () -> Double,
) {
    private val topology: Topology = routing.topology

    /** The matrix, already scaled to [maximumLinkUtilization]; route it with [sk.open.mnetcast.jungle.simulator.routing.route]. */
    fun plan(): UnicastTrafficMatrix {
        val edgePorts =
            topology.routers.flatMap { router -> router.interfaces.map { router.ref(it.name) } }.filter(topology::isEndpointPort)
        val offeredIn = linkedMapOf<InterfaceRef, Double>()
        val offeredOut = linkedMapOf<InterfaceRef, Double>()
        edgePorts.forEach { ref ->
            val iface = topology.interfaceAt(ref)
            val factor = hotSpotFactor(ref.routerId)
            offeredIn[ref] = iface.speed.bitsPerSecond * minOf(1.0, sampleUtilization() * factor)
            offeredOut[ref] = iface.egressRate.bitsPerSecond * minOf(1.0, sampleUtilization() * factor)
        }
        val componentByRouter = componentsOf(routing)
        val transitByComponent =
            if (transitShare <=
                0.0
            ) {
                emptyMap()
            } else {
                topology.transitPorts.groupBy { componentByRouter.getValue(it.routerId) }
            }
        val withPorts = (edgePorts + topology.transitPorts).map { it.routerId }.toSet()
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
                .flatMap { (component, ports) ->
                    val transit = transitByComponent[component].orEmpty()
                    val points =
                        if (transit.isNotEmpty()) {
                            transitPoints(transit)
                        } else {
                            gatewayPoints(
                                gatewaysByComponent[component].orEmpty(),
                            )
                        }
                    componentDemands(ports, points, offeredIn, offeredOut)
                }
        val gateways = demands.flatMap { listOf(it.from, it.to) }.filter { it !in withPorts }.toSet()
        return UnicastTrafficMatrix(demands, sharesOf(offeredIn), sharesOf(offeredOut), maximumLinkUtilization, gateways)
    }

    /**
     * Where a component's transit traffic enters and leaves, with its share of it: a transit port of a provider,
     * or a portless gateway router ([port] `null`).
     */
    private data class TransitPoint(
        val router: RouterId,
        val port: InterfaceRef?,
        val share: Double,
    )

    /** The component's transit [ports], each with its provider's weight times its share of the provider's speed. */
    private fun transitPoints(ports: List<InterfaceRef>): List<TransitPoint> {
        val byProvider = ports.groupBy { topology.interfaceAt(it).transitProvider!! }
        val weights = byProvider.keys.associateWith { providerWeight(it) }
        val totalWeight = weights.values.sum()
        return byProvider.flatMap { (provider, providerPorts) ->
            val speed = providerPorts.sumOf { topology.interfaceAt(it).speed.bitsPerSecond }.toDouble()
            providerPorts.map { ref ->
                TransitPoint(
                    ref.routerId,
                    ref,
                    weights.getValue(provider) / totalWeight * topology.interfaceAt(ref).speed.bitsPerSecond / speed,
                )
            }
        }
    }

    /** Portless [gateways], sharing the transit traffic equally. */
    private fun gatewayPoints(gateways: List<RouterId>): List<TransitPoint> = gateways.map { TransitPoint(it, null, 1.0 / gateways.size) }

    /**
     * Gravity and transit demands among one component's edge [ports] and transit [points], scaled so no link
     * exceeds the limit. Transit ports get their offers in [offeredIn] and [offeredOut].
     */
    private fun componentDemands(
        ports: List<InterfaceRef>,
        points: List<TransitPoint>,
        offeredIn: MutableMap<InterfaceRef, Double>,
        offeredOut: MutableMap<InterfaceRef, Double>,
    ): List<TrafficDemand> {
        val totalIn = ports.sumOf { offeredIn.getValue(it) }
        val totalOut = ports.sumOf { offeredOut.getValue(it) }
        if (totalIn <= 0.0 || totalOut <= 0.0) return emptyList()
        val total = minOf(totalIn, totalOut)
        val inByRouter = ports.groupBy { it.routerId }.mapValues { (_, p) -> p.sumOf { offeredIn.getValue(it) } / totalIn }
        val outByRouter = ports.groupBy { it.routerId }.mapValues { (_, p) -> p.sumOf { offeredOut.getValue(it) } / totalOut }
        val downstream = if (points.isEmpty()) 0.0 else total * transitShare
        val upstream = downstream * transitUpstreamRatio
        val local = total - downstream
        val rates = LinkedHashMap<Pair<RouterId, RouterId>, Double>()
        inByRouter.forEach { (from, inShare) ->
            outByRouter.forEach { (to, outShare) -> if (inShare > 0.0 && outShare > 0.0) rates[from to to] = local * inShare * outShare }
        }
        points.forEach { point ->
            point.port?.let { port ->
                offeredIn.merge(port, downstream * point.share, Double::plus)
                offeredOut.merge(port, upstream * point.share, Double::plus)
            }
            outByRouter.forEach { (to, share) ->
                if (share > 0.0) rates.merge(point.router to to, downstream * point.share * share, Double::plus)
            }
            inByRouter.forEach { (from, share) ->
                if (share > 0.0 && upstream > 0.0) rates.merge(from to point.router, upstream * point.share * share, Double::plus)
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

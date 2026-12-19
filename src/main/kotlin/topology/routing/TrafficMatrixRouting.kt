package sk.open.topology.routing

import sk.open.topology.model.InterfaceRef
import sk.open.topology.runtime.TrafficDemand
import sk.open.topology.runtime.UnicastTrafficMatrix
import sk.open.topology.units.Bandwidth
import kotlin.math.floor
import kotlin.math.roundToLong

/**
 * A [UnicastTrafficMatrix] routed over one [Routing]: background rates per interface.
 *
 * @property egress traffic sent out of each interface of the topology (zero where none).
 * @property ingress traffic received on each interface: on an edge port what the carried demands send from
 * there, on a linked port what its peer sends.
 * @property carried every routable demand with the rate the network carries: its offered rate, or less where it
 * was throttled at an overloaded link.
 * @property unroutable demands whose destination cannot be reached (e.g. after a failure). They are not sent:
 * they add nothing to any interface.
 * @property egressFromFabric the part of each interface's [egress] that reaches it from another forwarding engine
 * of its router, through the switch fabric (zero where none, and on single-engine routers).
 * @property ingressToFabric the part of each interface's [ingress] that its engine sends into the fabric towards
 * ports on other engines.
 */
data class RoutedTraffic(
    val egress: Map<InterfaceRef, Bandwidth>,
    val ingress: Map<InterfaceRef, Bandwidth>,
    val carried: List<TrafficDemand>,
    val unroutable: List<TrafficDemand>,
    val egressFromFabric: Map<InterfaceRef, Bandwidth> = emptyMap(),
    val ingressToFabric: Map<InterfaceRef, Bandwidth> = emptyMap(),
)

/**
 * Routes every demand of [matrix] over its unicast paths and adds up the rates per interface. A demand is many
 * flows, so it is spread over all equal-cost paths and bundle members ([Routing.spread]): every router splits it
 * evenly over its equal-cost next hops.
 *
 * Demands are offered rates and back off where the network cannot carry them, as TCP senders do:
 * - a demand whose destination cannot be reached is not sent at all ([RoutedTraffic.unroutable]);
 * - on every interface the background uses, it gets only the capacity left by multicast, which does not back
 *   off: the egress of a link up to [UnicastTrafficMatrix.maximumLinkUtilization] of its egress rate, the
 *   egress of a destination edge port up to its egress rate and the ingress of a source edge port up to its
 *   speed, each minus the multicast there ([multicastEgress], [multicastIngress]);
 * - where demands want more than that, they share it max-min fairly in proportion to their offered rates
 *   (progressive filling): all demands grow as the same fraction of their offered rate; when an interface fills
 *   up, the demands using it stop there, and the others keep growing up to their offered rate. Capacity left
 *   by a demand bottlenecked elsewhere is used by the others.
 *
 * Background therefore never overloads an interface; where multicast alone exceeds the capacity, the
 * background through it is zero and the overload is multicast's.
 *
 * **Fabric.** On every router a demand passes, its traffic arrives on some interfaces (edge ports by
 * [UnicastTrafficMatrix.ingressShares] where it starts, links on the way) and leaves on others (links, or edge
 * ports by [UnicastTrafficMatrix.egressShares] where it ends). Flows are assumed to mix independently: of what
 * leaves on port `o`, the share arriving on ports of other engines crosses the fabric
 * ([RoutedTraffic.egressFromFabric]), and of what arrives on port `i`, the share leaving on ports of other
 * engines is sent into it ([RoutedTraffic.ingressToFabric]). Traffic of a
 * [UnicastTrafficMatrix.transitRouters] gateway enters or leaves on no port; it is counted as crossing the
 * fabric (worst case).
 *
 * Example: the background after a link failure.
 * ```
 * val after = Routing(topology, failedLinks = setOf("core1-core2"))
 *     .route(state.backgroundMatrix!!, multicastEgress = refs.associateWith { state.multicastEgress(it) })
 * after.egress.getValue(InterfaceRef("core1", "eth0/3"))     // traffic moved onto the backup path
 * after.carried                                             // demands with the rates actually carried
 * after.unroutable                                           // demands cut off by the failure
 * ```
 *
 * @param multicastEgress multicast sent out of each interface; missing = none.
 * @param multicastIngress multicast received on each interface; missing = none.
 */
fun Routing.route(
    matrix: UnicastTrafficMatrix,
    multicastEgress: Map<InterfaceRef, Bandwidth> = emptyMap(),
    multicastIngress: Map<InterfaceRef, Bandwidth> = emptyMap(),
): RoutedTraffic {
    val sharesIn = matrix.ingressShares.entries.groupBy({ it.key.routerId }, { it.key to it.value })
    val sharesOut = matrix.egressShares.entries.groupBy({ it.key.routerId }, { it.key to it.value })
    val unroutable = mutableListOf<TrafficDemand>()
    val usages = mutableListOf<DemandUsage>()
    for (demand in matrix.demands) {
        if (demand.rate == Bandwidth.ZERO) continue
        val spread = spread(demand.from, demand.to)
        if (spread == null) {
            unroutable += demand
            continue
        }
        val edgeOut = sharesOut[demand.to].orEmpty()
        val edgeIn = sharesIn[demand.from].orEmpty()
        val uses =
            spread.egress.map { (ref, share) -> Resource(ref, egress = true) to share } +
                edgeOut.map { (ref, share) -> Resource(ref, egress = true) to share } +
                edgeIn.map { (ref, share) -> Resource(ref, egress = false) to share }
        usages += DemandUsage(demand, uses, spread.ingress + edgeIn, spread.egress + edgeOut)
    }

    val capacity =
        usages
            .flatMap { usage -> usage.uses.map { it.first } }
            .distinct()
            .associateWith { resource ->
                val iface = topology.interfaceAt(resource.ref)
                val (rate, multicast) =
                    when {
                        !resource.egress -> {
                            iface.speed.bitsPerSecond.toDouble() to multicastIngress[resource.ref]
                        }

                        topology.linkAt(resource.ref) != null -> {
                            iface.egressRate.bitsPerSecond * matrix.maximumLinkUtilization to multicastEgress[resource.ref]
                        }

                        else -> {
                            iface.egressRate.bitsPerSecond.toDouble() to multicastEgress[resource.ref]
                        }
                    }
                maxOf(0.0, rate - (multicast?.bitsPerSecond ?: 0L))
            }
    val fraction = fairShares(usages, capacity)

    val egress = HashMap<InterfaceRef, Double>()
    val edgeIngress = HashMap<InterfaceRef, Double>()
    val fromFabric = HashMap<InterfaceRef, Double>()
    val toFabric = HashMap<InterfaceRef, Double>()
    val carried =
        usages.map { usage ->
            val demand = usage.demand
            val rate = demand.rate.bitsPerSecond * fraction.getValue(demand)
            usage.uses.forEach { (resource, share) ->
                (if (resource.egress) egress else edgeIngress).merge(resource.ref, rate * share, Double::plus)
            }
            if (rate > 0.0) addFabricCrossings(usage, rate, fromFabric, toFabric)
            demand.copy(rate = Bandwidth(floor(rate).toLong()))
        }

    val refs = topology.routers.flatMap { router -> router.interfaces.map { router.ref(it.name) } }
    val egressRates = refs.associateWith { Bandwidth((egress[it] ?: 0.0).roundToLong()) }
    val ingressRates =
        refs.associateWith { ref ->
            val peer = topology.linkAt(ref)?.otherEnd(ref)
            if (peer != null) egressRates.getValue(peer) else Bandwidth((edgeIngress[ref] ?: 0.0).roundToLong())
        }

    fun rates(of: Map<InterfaceRef, Double>) = of.filterValues { it > 0.0 }.mapValues { Bandwidth(it.value.roundToLong()) }
    return RoutedTraffic(egressRates, ingressRates, carried, unroutable, rates(fromFabric), rates(toFabric))
}

/**
 * Adds to [fromFabric] and [toFabric] the parts of [usage]'s [rate] that cross the switch fabric of each router
 * it passes, from its in and out fractions per interface (see [route]).
 */
private fun Routing.addFabricCrossings(
    usage: DemandUsage,
    rate: Double,
    fromFabric: MutableMap<InterfaceRef, Double>,
    toFabric: MutableMap<InterfaceRef, Double>,
) {
    val routers = (usage.arriving.keys + usage.leaving.keys).map { it.routerId }.toSet()
    for (routerId in routers) {
        val router = topology.router(routerId)
        if (router.hardware.forwardingEngines.size < 2) continue

        fun engineOf(ref: InterfaceRef) = router.engineOf(router.interfaceNamed(ref.interfaceName)).id
        val arriving = usage.arriving.filterKeys { it.routerId == routerId }
        val leaving = usage.leaving.filterKeys { it.routerId == routerId }
        // Traffic entering or leaving on no port (a transit gateway, or the demand's own router without shares).
        val total = maxOf(arriving.values.sum(), leaving.values.sum())
        if (total <= 0.0) continue
        val arrivingOn = arriving.entries.groupBy({ engineOf(it.key) }, { it.value }).mapValues { it.value.sum() }
        val leavingOn = leaving.entries.groupBy({ engineOf(it.key) }, { it.value }).mapValues { it.value.sum() }
        leaving.forEach { (ref, out) ->
            val fromOtherEngines = total - (arrivingOn[engineOf(ref)] ?: 0.0)
            fromFabric.merge(ref, rate * out * fromOtherEngines / total, Double::plus)
        }
        arriving.forEach { (ref, inShare) ->
            val toOtherEngines = total - (leavingOn[engineOf(ref)] ?: 0.0)
            toFabric.merge(ref, rate * inShare * toOtherEngines / total, Double::plus)
        }
    }
}

/** One direction of an interface that background traffic uses. */
private data class Resource(
    val ref: InterfaceRef,
    val egress: Boolean,
)

/**
 * The resources a demand uses, each with the fraction of the demand's rate that passes there, and the fraction
 * [arriving] on and [leaving] each interface (links and edge ports), for the fabric crossings.
 */
private data class DemandUsage(
    val demand: TrafficDemand,
    val uses: List<Pair<Resource, Double>>,
    val arriving: Map<InterfaceRef, Double> = emptyMap(),
    val leaving: Map<InterfaceRef, Double> = emptyMap(),
)

/**
 * Weighted max-min fair fraction of its offered rate that each demand gets (progressive filling). Every step
 * raises the common fraction `t` of the unfrozen demands to the first point where a resource reaches its
 * [capacity] (`(capacity - frozen load) / unfrozen offered load`) or `t` reaches 1, and freezes the demands
 * using those resources.
 */
private fun fairShares(
    usages: List<DemandUsage>,
    capacity: Map<Resource, Double>,
): Map<TrafficDemand, Double> {
    val fraction = HashMap<TrafficDemand, Double>()
    val frozenLoad = HashMap<Resource, Double>()
    var active = usages
    while (active.isNotEmpty()) {
        val activeLoad = HashMap<Resource, Double>()
        active.forEach { (demand, uses, _, _) ->
            uses.forEach { (resource, share) -> activeLoad.merge(resource, demand.rate.bitsPerSecond * share, Double::plus) }
        }
        val saturation =
            activeLoad
                .filterValues { it > 0.0 }
                .mapValues { (resource, load) -> maxOf(0.0, capacity.getValue(resource) - (frozenLoad[resource] ?: 0.0)) / load }
        val step = minOf(1.0, saturation.values.minOrNull() ?: 1.0)
        val full = saturation.filterValues { it <= step * (1 + SATURATION_TOLERANCE) }.keys
        val (frozen, rest) = active.partition { (_, uses, _, _) -> step >= 1.0 || uses.any { it.first in full } }
        frozen.forEach { (demand, uses, _, _) ->
            fraction[demand] = step
            uses.forEach { (resource, share) -> frozenLoad.merge(resource, demand.rate.bitsPerSecond * step * share, Double::plus) }
        }
        active = rest
    }
    return fraction
}

/** Relative difference within which resources count as filling up at the same step (absorbs floating-point error). */
private const val SATURATION_TOLERANCE = 1e-9

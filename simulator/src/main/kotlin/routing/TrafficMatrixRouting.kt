package sk.open.mnetcast.jungle.simulator.routing

import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.runtime.TrafficDemand
import sk.open.mnetcast.jungle.simulator.runtime.UnicastTrafficMatrix
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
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
    val prepared = prepared(matrix)
    val usages = prepared.usages
    val unroutable = prepared.unroutable
    val capacity =
        DoubleArray(prepared.resources.size) { r ->
            val resource = prepared.resources[r]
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
    val fraction = fairShares(prepared, capacity)

    // Rates per resource and per fabric port, added up in demand order (as the per-interface sums always were).
    val load = DoubleArray(prepared.resources.size)
    val fromFabric = DoubleArray(prepared.fabricRefs.size)
    val toFabric = DoubleArray(prepared.fabricRefs.size)
    val seenFrom = BooleanArray(prepared.fabricRefs.size)
    val seenTo = BooleanArray(prepared.fabricRefs.size)
    val carried =
        usages.mapIndexed { u, usage ->
            val demand = usage.demand
            val rate = demand.rate.bitsPerSecond * fraction[u]
            val uses = prepared.usesOf[u]
            for (k in uses.indices) load[uses[k]] += rate * prepared.shares[u][k]
            if (rate > 0.0) {
                val from = prepared.fromFabricOf[u]
                for (k in from.indices) {
                    fromFabric[from[k]] += rate * usage.fromFabric[k].second
                    seenFrom[from[k]] = true
                }
                val to = prepared.toFabricOf[u]
                for (k in to.indices) {
                    toFabric[to[k]] += rate * usage.toFabric[k].second
                    seenTo[to[k]] = true
                }
            }
            demand.copy(rate = Bandwidth(floor(rate).toLong()))
        }

    fun at(
        ref: InterfaceRef,
        egress: Boolean,
    ) = prepared.number[Resource(ref, egress)]?.let { load[it] } ?: 0.0

    val refs = topology.routers.flatMap { router -> router.interfaces.map { router.ref(it.name) } }
    val egressRates = refs.associateWith { Bandwidth(at(it, egress = true).roundToLong()) }
    val ingressRates =
        refs.associateWith { ref ->
            val peer = topology.linkAt(ref)?.otherEnd(ref)
            if (peer != null) egressRates.getValue(peer) else Bandwidth(at(ref, egress = false).roundToLong())
        }

    fun rates(
        of: DoubleArray,
        seen: BooleanArray,
    ) = prepared.fabricRefs.indices
        .filter { seen[it] && of[it] > 0.0 }
        .associate { prepared.fabricRefs[it] to Bandwidth(of[it].roundToLong()) }
    return RoutedTraffic(egressRates, ingressRates, carried, unroutable, rates(fromFabric, seenFrom), rates(toFabric, seenTo))
}

/**
 * What [route] prepares of matrix, whatever the multicast load: every routable demand with the resources it uses
 * and its fabric crossings, the unroutable demands, and all resources used. Kept on the routing for the last
 * matrix (by identity), since the control plane routes the same matrix again and again.
 */
private class PreparedMatrix(
    val usages: List<DemandUsage>,
    val unroutable: List<TrafficDemand>,
) {
    /** Every resource used, numbered in order of first use. */
    val resources: List<Resource> = usages.flatMap { usage -> usage.uses.map { it.first } }.distinct()

    /** Number of each resource in [resources]. */
    val number: Map<Resource, Int> = resources.withIndex().associate { (i, r) -> r to i }

    /** Per demand, the number of each resource it uses and the share of its rate there (as [DemandUsage.uses]). */
    val usesOf: Array<IntArray> = Array(usages.size) { u -> IntArray(usages[u].uses.size) { number.getValue(usages[u].uses[it].first) } }
    val shares: Array<DoubleArray> = Array(usages.size) { u -> DoubleArray(usages[u].uses.size) { usages[u].uses[it].second } }

    /** Per resource, the demands using it (with repetition, one per use) and their offered rate there, in demand order. */
    val users: Array<IntArray>
    val offers: Array<DoubleArray>

    /** Every interface a demand crosses a fabric towards or from, numbered; and per demand the numbers it does. */
    val fabricRefs: List<InterfaceRef> = usages.flatMap { u -> u.fromFabric.map { it.first } + u.toFabric.map { it.first } }.distinct()
    private val fabricNumber = fabricRefs.withIndex().associate { (i, r) -> r to i }
    val fromFabricOf: Array<IntArray> =
        Array(usages.size) { u -> IntArray(usages[u].fromFabric.size) { fabricNumber.getValue(usages[u].fromFabric[it].first) } }
    val toFabricOf: Array<IntArray> =
        Array(usages.size) { u -> IntArray(usages[u].toFabric.size) { fabricNumber.getValue(usages[u].toFabric[it].first) } }

    init {
        val userLists = Array(resources.size) { ArrayList<Int>() }
        val offerLists = Array(resources.size) { ArrayList<Double>() }
        usages.forEachIndexed { u, usage ->
            for (k in usesOf[u].indices) {
                userLists[usesOf[u][k]] += u
                offerLists[usesOf[u][k]] += usage.demand.rate.bitsPerSecond * shares[u][k]
            }
        }
        users = Array(resources.size) { userLists[it].toIntArray() }
        offers = Array(resources.size) { offerLists[it].toDoubleArray() }
    }
}

private fun Routing.prepared(matrix: UnicastTrafficMatrix): PreparedMatrix {
    preparedMatrix?.let { (cachedFor, prepared) -> if (cachedFor === matrix) return prepared as PreparedMatrix }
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
            buildList {
                addAll(spread.egress.map { (ref, share) -> Resource(ref, egress = true) to share })
                addAll(edgeOut.map { (ref, share) -> Resource(ref, egress = true) to share })
                addAll(edgeIn.map { (ref, share) -> Resource(ref, egress = false) to share })
            }
        val fromFabric = ArrayList<Pair<InterfaceRef, Double>>()
        val toFabric = ArrayList<Pair<InterfaceRef, Double>>()
        fabricCrossings(spread.ingress + edgeIn, spread.egress + edgeOut, fromFabric, toFabric)
        usages += DemandUsage(demand, uses, fromFabric, toFabric)
    }
    return PreparedMatrix(usages, unroutable).also { preparedMatrix = matrix to it }
}

/**
 * Adds to [fromFabric] and [toFabric] the parts of a demand's rate that cross the switch fabric of each router it
 * passes, from its fractions [arrivingAt] and [leavingAt] each interface (see [route]).
 */
private fun Routing.fabricCrossings(
    arrivingAt: Map<InterfaceRef, Double>,
    leavingAt: Map<InterfaceRef, Double>,
    fromFabric: MutableList<Pair<InterfaceRef, Double>>,
    toFabric: MutableList<Pair<InterfaceRef, Double>>,
) {
    val routers = (arrivingAt.keys + leavingAt.keys).map { it.routerId }.toSet()
    for (routerId in routers) {
        val router = topology.router(routerId)
        if (router.hardware.forwardingEngines.size < 2) continue

        fun engineOf(ref: InterfaceRef) = router.engineOf(router.interfaceNamed(ref.interfaceName)).id
        val arriving = arrivingAt.filterKeys { it.routerId == routerId }
        val leaving = leavingAt.filterKeys { it.routerId == routerId }
        // Traffic entering or leaving on no port (a transit gateway, or the demand's own router without shares).
        val total = maxOf(arriving.values.sum(), leaving.values.sum())
        if (total <= 0.0) continue
        val arrivingOn = arriving.entries.groupBy({ engineOf(it.key) }, { it.value }).mapValues { it.value.sum() }
        val leavingOn = leaving.entries.groupBy({ engineOf(it.key) }, { it.value }).mapValues { it.value.sum() }
        leaving.forEach { (ref, out) ->
            val fromOtherEngines = total - (arrivingOn[engineOf(ref)] ?: 0.0)
            fromFabric += ref to out * fromOtherEngines / total
        }
        arriving.forEach { (ref, inShare) ->
            val toOtherEngines = total - (leavingOn[engineOf(ref)] ?: 0.0)
            toFabric += ref to inShare * toOtherEngines / total
        }
    }
}

/** One direction of an interface that background traffic uses. */
private data class Resource(
    val ref: InterfaceRef,
    val egress: Boolean,
)

/**
 * The resources a demand uses, each with the fraction of the demand's rate that passes there, and the fractions of
 * its rate that cross a fabric towards ([fromFabric]) or from ([toFabric]) each interface.
 */
private data class DemandUsage(
    val demand: TrafficDemand,
    val uses: List<Pair<Resource, Double>>,
    val fromFabric: List<Pair<InterfaceRef, Double>> = emptyList(),
    val toFabric: List<Pair<InterfaceRef, Double>> = emptyList(),
)

/**
 * Weighted max-min fair fraction of its offered rate that each demand gets (progressive filling), by position in
 * usages. Every step raises the common fraction `t` of the unfrozen demands to the first point where a resource
 * reaches its [capacity] (`(capacity - frozen load) / unfrozen offered load`) or `t` reaches 1, and freezes the
 * demands using those resources.
 *
 * Resources are numbered, each with its demands' contributions in usages order; after a step only the resources
 * of the demands just frozen are summed again (in that order, so the sums are the same as summing from scratch).
 */
private fun fairShares(
    prepared: PreparedMatrix,
    capacity: DoubleArray,
): DoubleArray {
    val usages = prepared.usages
    val resourceCount = prepared.resources.size
    val active = BooleanArray(usages.size) { true }
    val activeUsers = IntArray(resourceCount) { prepared.users[it].size }
    val activeLoad = DoubleArray(resourceCount)
    val frozenLoad = DoubleArray(resourceCount)

    fun sumActive(r: Int) {
        var sum = 0.0
        var first = true
        val users = prepared.users[r]
        val offers = prepared.offers[r]
        for (k in users.indices) {
            if (!active[users[k]]) continue
            sum = if (first) offers[k] else sum + offers[k]
            first = false
        }
        activeLoad[r] = sum
    }
    for (r in 0 until resourceCount) sumActive(r)

    val fraction = DoubleArray(usages.size)
    var remaining = usages.size
    val saturation = DoubleArray(resourceCount)
    while (remaining > 0) {
        var step = 1.0
        for (r in 0 until resourceCount) {
            if (activeUsers[r] == 0 || activeLoad[r] <= 0.0) continue
            saturation[r] = maxOf(0.0, capacity[r] - frozenLoad[r]) / activeLoad[r]
            step = minOf(step, saturation[r])
        }
        val frozen =
            if (step >= 1.0) {
                usages.indices.filter { active[it] }
            } else {
                val limit = step * (1 + SATURATION_TOLERANCE)
                val marked = BooleanArray(usages.size)
                for (r in 0 until resourceCount) {
                    if (activeUsers[r] == 0 || activeLoad[r] <= 0.0 || saturation[r] > limit) continue
                    for (u in prepared.users[r]) if (active[u]) marked[u] = true
                }
                usages.indices.filter { marked[it] }
            }
        val touched = BooleanArray(resourceCount)
        for (u in frozen) {
            fraction[u] = step
            val rate = usages[u].demand.rate.bitsPerSecond
            val uses = prepared.usesOf[u]
            for (k in uses.indices) {
                frozenLoad[uses[k]] += rate * step * prepared.shares[u][k]
                touched[uses[k]] = true
            }
        }
        for (u in frozen) {
            active[u] = false
            for (r in prepared.usesOf[u]) activeUsers[r]--
        }
        remaining -= frozen.size
        for (r in 0 until resourceCount) if (touched[r]) sumActive(r)
    }
    return fraction
}

/** Relative difference within which resources count as filling up at the same step (absorbs floating-point error). */
private const val SATURATION_TOLERANCE = 1e-9

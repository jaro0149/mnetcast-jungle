package sk.open.mnetcast.jungle.simulator.runtime

import sk.open.mnetcast.jungle.simulator.model.MulticastFabricPriority
import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.sum

/**
 * Load on the fabric links of one forwarding engine, in both directions, together with the
 * outcome of any contention. Produced by [NetworkState.fabricDemand].
 *
 * Every engine attaches to the fabric with full-duplex links of [uplinkCapacity] (port
 * capacity x [sk.open.mnetcast.jungle.simulator.model.RouterHardware.fabricSpeedup]). The two directions are
 * checked separately:
 *
 * - **to fabric** (engine -> fabric): the multicast copies this engine sends for streams that
 *   *enter* the router on its ports (how many depends on the replication architecture), plus the
 *   credited unicast entering on its ports towards other engines ([unicastToFabric]).
 * - **from fabric** (fabric -> engine): credited unicast destined to this engine's ports plus
 *   uncredited multicast copies delivered to it.
 *
 * Both directions have the same contention model. Credited unicast never exceeds what its ports can
 * carry, but uncredited multicast comes on top. When the sum exceeds [uplinkCapacity], the excess is
 * resolved according to [priority] (shown for the from-fabric direction; to the fabric likewise):
 *
 * | [priority]                                | [multicastLossFromFabric]        | [unicastThrottled]       |
 * |-------------------------------------------|----------------------------------|--------------------------|
 * | [MulticastFabricPriority.BELOW_UNICAST]   | `min(excess, multicast)`         | the rest of the excess   |
 * | [MulticastFabricPriority.SAME_AS_UNICAST] | `excess x multicast share`       | `excess x unicast share` |
 * | [MulticastFabricPriority.ABOVE_UNICAST]   | only what exceeds the capacity alone | the rest of the excess |
 *
 * Throttled unicast is **not lost** in the fabric: its credits are issued more slowly, so it backs
 * up in the ingress VOQs (more delay, and VOQ drops only once those fill). Multicast has no such
 * buffer in front of the fabric, so its excess is dropped.
 *
 * Example: engine 3 of a core chassis has 18 x 100G ports and speedup 1.5, so 2.7 Tbps of fabric
 * links. Its ports receive 1.7 Tbps of unicast, and 1.2 Tbps of multicast is delivered to it:
 * ```
 * fromFabric       = 1.7 + 1.2 = 2.9 Tbps  -> 107 % of 2.7 Tbps, excess 0.2 Tbps
 * BELOW_UNICAST    : multicast loses 0.2 Tbps, unicast 0
 * SAME_AS_UNICAST  : multicast loses 0.083 Tbps (1.2/2.9 of 0.2), unicast throttled 0.117 Tbps
 * ABOVE_UNICAST    : multicast loses 0, unicast throttled 0.2 Tbps
 * ```
 *
 * @property engineId [sk.open.mnetcast.jungle.simulator.model.ForwardingEngine.id] of the engine.
 * @property uplinkCapacity capacity of the engine's fabric links, per direction
 * ([sk.open.mnetcast.jungle.simulator.model.Router.fabricUplinkOf]).
 * @property multicastToFabric uncredited multicast the engine sends into the fabric.
 * @property unicastToFabric credited unicast the engine sends into the fabric: the
 * [InterfaceLoad.ingressBackgroundToFabric] of its ports, each capped at the port speed; zero where unknown.
 * @property unicastFromFabric credited unicast delivered to the engine. Computed from
 * [InterfaceLoad.backgroundFromFabric] of its ports (the part of their background coming from other
 * engines), each capped at the port speed (credits are never issued faster than a port can send).
 * Where that is unknown, all of the port's [InterfaceLoad.backgroundTraffic] is assumed to come from
 * *other* engines, which is the worst case for the fabric.
 * @property multicastFromFabric uncredited multicast copies delivered to the engine.
 * @property priority the router's [sk.open.mnetcast.jungle.simulator.model.RouterHardware.multicastFabricPriority],
 * used to resolve contention.
 */
data class EngineFabricDemand(
    val engineId: Int,
    val uplinkCapacity: Bandwidth,
    val multicastToFabric: Bandwidth,
    val unicastFromFabric: Bandwidth,
    val multicastFromFabric: Bandwidth,
    val priority: MulticastFabricPriority,
    val unicastToFabric: Bandwidth = Bandwidth.ZERO,
) {
    /** Total traffic the engine sends into the fabric: [multicastToFabric] + [unicastToFabric]. */
    val toFabric: Bandwidth get() = multicastToFabric + unicastToFabric

    /** Total traffic delivered to the engine: [unicastFromFabric] + [multicastFromFabric]. */
    val fromFabric: Bandwidth get() = unicastFromFabric + multicastFromFabric

    /**
     * [toFabric] / [uplinkCapacity]. Above `1.0` the excess is resolved according to [priority].
     * Infinite if the engine has traffic but no ports, so no fabric capacity.
     */
    val toFabricUtilization: Double get() = utilization(toFabric, uplinkCapacity)

    /** [fromFabric] / [uplinkCapacity]. Above `1.0` the excess is resolved according to [priority]. */
    val fromFabricUtilization: Double get() = utilization(fromFabric, uplinkCapacity)

    /** Multicast copies the engine cannot send into the fabric, according to [priority]. */
    val multicastLossToFabric: Bandwidth get() = resolveContention(multicastToFabric, unicastToFabric).first

    /** Unicast the engine holds back in its ingress VOQs because its fabric links are full towards the fabric. */
    val unicastThrottledToFabric: Bandwidth get() = resolveContention(multicastToFabric, unicastToFabric).second

    /** How much of [fromFabric] exceeds [uplinkCapacity]; [Bandwidth.ZERO] when it fits. */
    val fromFabricExcess: Bandwidth get() = positivePart(fromFabric - uplinkCapacity)

    /** Multicast dropped on the way out of the fabric to this engine, according to [priority]. */
    val multicastLossFromFabric: Bandwidth get() = resolveContention(multicastFromFabric, unicastFromFabric).first

    /** Unicast whose credits are slowed down; it waits in the ingress VOQs rather than being dropped. */
    val unicastThrottled: Bandwidth get() = resolveContention(multicastFromFabric, unicastFromFabric).second

    /** All multicast lost on this engine's fabric links: [multicastLossToFabric] + [multicastLossFromFabric]. */
    val multicastLoss: Bandwidth get() = multicastLossToFabric + multicastLossFromFabric

    /** `true` if either direction exceeds [uplinkCapacity]. */
    val isCongested: Boolean get() = toFabricUtilization > 1.0 || fromFabricUtilization > 1.0

    /** Splits the excess of [multicast] + [unicast] over [uplinkCapacity] into (multicast loss, unicast throttled). */
    private fun resolveContention(
        multicast: Bandwidth,
        unicast: Bandwidth,
    ): Pair<Bandwidth, Bandwidth> {
        val total = multicast + unicast
        val excess = positivePart(total - uplinkCapacity)
        if (excess == Bandwidth.ZERO) return Bandwidth.ZERO to Bandwidth.ZERO
        val multicastLoss =
            when (priority) {
                MulticastFabricPriority.BELOW_UNICAST -> {
                    minOf(excess, multicast)
                }

                MulticastFabricPriority.SAME_AS_UNICAST -> {
                    excess * (multicast / total)
                }

                MulticastFabricPriority.ABOVE_UNICAST -> {
                    positivePart(multicast - uplinkCapacity)
                }
            }
        return multicastLoss to minOf(excess - multicastLoss, unicast)
    }
}

/**
 * Fabric load of one router: per-engine fabric links ([engines]) and the fabric core.
 * Produced by [NetworkState.fabricDemand]; see there for how the demand is derived.
 *
 * Example:
 * ```
 * val fd = state.fabricDemand(topo, "core1")
 * fd.coreUtilization                    // 0.12 -> core has plenty of room
 * fd.engine(3).fromFabricUtilization    // 1.07 -> engine 3's fabric links overloaded
 * fd.multicastLoss                      // 200 Gbps with BELOW_UNICAST
 * ```
 *
 * @property routerId router the demand belongs to.
 * @property coreCapacity [sk.open.mnetcast.jungle.simulator.model.RouterHardware.switchFabricBandwidth].
 * @property engines demand per forwarding engine, ordered by engine id. On a single-engine router
 * all traffic is switched locally, so the only entry has no multicast demand.
 */
data class FabricDemand(
    val routerId: RouterId,
    val coreCapacity: Bandwidth,
    val engines: List<EngineFabricDemand>,
) {
    /**
     * Traffic the fabric core delivers to engines: the sum of [EngineFabricDemand.fromFabric].
     * With fabric replication this is more than what enters the core, so the delivered side is
     * the binding one.
     */
    val coreDemand: Bandwidth get() = engines.map { it.fromFabric }.sum()

    /**
     * [coreDemand] / [coreCapacity]. Above `1.0` the core itself is the bottleneck; on a well-designed
     * chassis the engine links saturate first. See [coreMulticastLoss].
     */
    val coreUtilization: Double get() = utilization(coreDemand, coreCapacity)

    /** Multicast the core delivers to engines: the sum of [EngineFabricDemand.multicastFromFabric]. */
    val coreMulticastDemand: Bandwidth get() = engines.map { it.multicastFromFabric }.sum()

    /**
     * Multicast lost because the core is overloaded. The excess of [coreDemand] over [coreCapacity] is
     * split like the excess on an engine's fabric links (see [EngineFabricDemand]), using the router's
     * [MulticastFabricPriority]: with [MulticastFabricPriority.BELOW_UNICAST] multicast loses first, with
     * [MulticastFabricPriority.SAME_AS_UNICAST] in proportion to its share, and with
     * [MulticastFabricPriority.ABOVE_UNICAST] only what does not fit even on its own.
     */
    val coreMulticastLoss: Bandwidth
        get() {
            val excess = positivePart(coreDemand - coreCapacity)
            if (excess == Bandwidth.ZERO) return Bandwidth.ZERO
            val multicast = coreMulticastDemand
            return when (engines.first().priority) {
                MulticastFabricPriority.BELOW_UNICAST -> minOf(excess, multicast)
                MulticastFabricPriority.SAME_AS_UNICAST -> excess * (multicast / coreDemand)
                MulticastFabricPriority.ABOVE_UNICAST -> positivePart(multicast - coreCapacity)
            }
        }

    /** Multicast lost on all engines' fabric links and in the core. */
    @Suppress("unused")
    val multicastLoss: Bandwidth get() = engines.map { it.multicastLoss }.sum() + coreMulticastLoss

    /** Unicast held back in ingress VOQs on all engines, in both directions. */
    @Suppress("unused")
    val unicastThrottled: Bandwidth get() = engines.map { it.unicastThrottled + it.unicastThrottledToFabric }.sum()

    /** `true` if the core or any engine's fabric links are overloaded. */
    @Suppress("unused")
    val isCongested: Boolean get() = coreUtilization > 1.0 || engines.any { it.isCongested }

    /**
     * Demand of engine [id].
     *
     * @throws NoSuchElementException if the router has no such engine.
     */
    fun engine(id: Int): EngineFabricDemand =
        engines.firstOrNull { it.engineId == id } ?: throw NoSuchElementException("Router $routerId has no forwarding engine $id")
}

private fun positivePart(b: Bandwidth): Bandwidth = maxOf(b, Bandwidth.ZERO)

private fun utilization(
    demand: Bandwidth,
    capacity: Bandwidth,
): Double =
    when {
        demand == Bandwidth.ZERO -> 0.0
        capacity == Bandwidth.ZERO -> Double.POSITIVE_INFINITY
        else -> demand / capacity
    }

package sk.open.topology.runtime

import sk.open.topology.model.InterfaceRef
import sk.open.topology.model.RouterId
import sk.open.topology.units.DataSize
import kotlin.math.abs

/**
 * How each stream gets to each point of its tree: the share of its packets that get through the losses
 * upstream, and the burst it has grown on the way.
 *
 * Packets dropped on one hop do not load the hops behind it: with a delivery, the demand functions of
 * [NetworkState] (e.g. [NetworkState.egressDemand], [NetworkState.replicationDemand]) count a stream at
 * `bandwidth x share` instead of its full [MulticastStream.bandwidth]. The bursts ([burstAt]) are what
 * competing streams bring into a queue in [endToEndDelay].
 *
 * [OFFERED] counts every stream at its full rate and initial burst everywhere (the offered load).
 * [NetworkState.delivery] computes the actual values.
 */
class StreamDelivery internal constructor(
    private val arriving: Map<String, Map<RouterId, Double>>,
    private val offered: Map<String, Map<InterfaceRef, Double>>,
    private val bursts: Map<String, Map<InterfaceRef, DataSize>> = emptyMap(),
) {
    /**
     * Share of [stream] that arrives at router [routerId], in `0..1`. 1 for a stream this delivery does not
     * know; 0 for a router of a known stream that its traffic does not reach (e.g. behind an RPF failure).
     */
    fun arrivingAt(
        stream: MulticastStream,
        routerId: RouterId,
    ): Double = arriving[stream.id]?.let { it[routerId] ?: 0.0 } ?: 1.0

    /**
     * Share of [stream] that reaches the egress queue of [egress], in `0..1`: what [arrivingAt] the router minus
     * the router's own losses (ingress, replication, forwarding, state tables, fabric, MTU). Defaults as for
     * [arrivingAt].
     */
    fun offeredAt(
        stream: MulticastStream,
        egress: InterfaceRef,
    ): Double = offered[stream.id]?.let { it[egress] ?: 0.0 } ?: 1.0

    /**
     * Burst [stream] brings into the egress queue of [egress]: its [MulticastStream.burst] grown by the queueing
     * on the hops before ([HopDelay.arrivingBurst]). The initial burst where it is not known.
     */
    fun burstAt(
        stream: MulticastStream,
        egress: InterfaceRef,
    ): DataSize = bursts[stream.id]?.get(egress) ?: stream.burst

    /**
     * Largest difference between this and [other] over the trees of [streams]: of a share, or of a burst
     * relative to the larger one. Bursts within one byte of each other count as equal (rounding).
     */
    internal fun distanceTo(
        other: StreamDelivery,
        streams: List<MulticastStream>,
    ): Double =
        streams.maxOfOrNull { s ->
            s.forwarding.maxOfOrNull { entry ->
                maxOf(
                    abs(arrivingAt(s, entry.routerId) - other.arrivingAt(s, entry.routerId)),
                    entry.outgoingRefs.maxOfOrNull { maxOf(abs(offeredAt(s, it) - other.offeredAt(s, it)), burstDistance(s, other, it)) }
                        ?: 0.0,
                )
            } ?: 0.0
        } ?: 0.0

    private fun burstDistance(
        stream: MulticastStream,
        other: StreamDelivery,
        egress: InterfaceRef,
    ): Double {
        val a = burstAt(stream, egress).bytes
        val b = other.burstAt(stream, egress).bytes
        return if (abs(a - b) <= 1) 0.0 else abs(a - b).toDouble() / maxOf(a, b)
    }

    /** This delivery without what it knows of the streams [ids]: they count as offered again. */
    internal fun without(ids: Set<String>): StreamDelivery =
        if (ids.isEmpty()) this else StreamDelivery(arriving - ids, offered - ids, bursts - ids)

    /** The mean of this and [other] at every point of the trees of [streams]. */
    internal fun averagedWith(
        other: StreamDelivery,
        streams: List<MulticastStream>,
    ): StreamDelivery {
        val arriving = HashMap<String, Map<RouterId, Double>>()
        val offered = HashMap<String, Map<InterfaceRef, Double>>()
        val bursts = HashMap<String, Map<InterfaceRef, DataSize>>()
        for (s in streams) {
            val egresses = s.forwarding.flatMap { it.outgoingRefs }
            arriving[s.id] = s.forwarding.associate { it.routerId to (arrivingAt(s, it.routerId) + other.arrivingAt(s, it.routerId)) / 2 }
            offered[s.id] = egresses.associateWith { (offeredAt(s, it) + other.offeredAt(s, it)) / 2 }
            bursts[s.id] = egresses.associateWith { (burstAt(s, it) + other.burstAt(s, it)) * 0.5 }
        }
        return StreamDelivery(arriving, offered, bursts)
    }

    companion object {
        /** Every stream at its full rate and initial burst everywhere. */
        val OFFERED = StreamDelivery(emptyMap(), emptyMap())
    }
}

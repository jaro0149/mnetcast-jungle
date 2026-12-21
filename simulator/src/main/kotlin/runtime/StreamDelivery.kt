package sk.open.mnetcast.jungle.simulator.runtime

import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.units.DataSize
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
    private val shares: Map<String, StreamShares>,
) {
    /**
     * Share of [stream] that arrives at router [routerId], in `0..1`. 1 for a stream this delivery does not
     * know; 0 for a router of a known stream that its traffic does not reach (e.g. behind an RPF failure).
     */
    fun arrivingAt(
        stream: MulticastStream,
        routerId: RouterId,
    ): Double {
        val known = shares[stream.id] ?: return 1.0
        return known.layout.entryIndex[routerId]?.let { known.arriving[it] } ?: 0.0
    }

    /**
     * Share of [stream] that reaches the egress queue of [egress], in `0..1`: what [arrivingAt] the router minus
     * the router's own losses (ingress, replication, forwarding, state tables, fabric, MTU). Defaults as for
     * [arrivingAt].
     */
    fun offeredAt(
        stream: MulticastStream,
        egress: InterfaceRef,
    ): Double {
        val known = shares[stream.id] ?: return 1.0
        return known.layout.slotOf[egress]?.let { known.offered[it] } ?: 0.0
    }

    /**
     * Burst [stream] brings into the egress queue of [egress]: its [MulticastStream.burst] grown by the queueing
     * on the hops before ([HopDelay.arrivingBurst]). The initial burst where it is not known.
     */
    fun burstAt(
        stream: MulticastStream,
        egress: InterfaceRef,
    ): DataSize {
        val known = shares[stream.id] ?: return stream.burst
        return known.layout.slotOf[egress]?.let { known.burstAt(it) } ?: stream.burst
    }

    /**
     * Share of [stream] that arrives at router [routerId] as its MoFRR standby copy
     * ([MulticastForwardingEntry.standby]), in `0..1`. 1 for a stream this delivery does not know; 0 where the router
     * has no standby or the standby copy does not reach it.
     */
    fun standbyAt(
        stream: MulticastStream,
        routerId: RouterId,
    ): Double {
        val known = shares[stream.id] ?: return if (stream.entryAt(routerId)?.standby != null) 1.0 else 0.0
        return known.layout.entryIndex[routerId]?.let { known.standby[it] } ?: 0.0
    }

    /** [standbyAt] the router of [stream]'s entry at position [entry] of its [StreamLayout]. */
    internal fun standbyAtEntry(
        stream: MulticastStream,
        entry: Int,
    ): Double {
        val known = shares[stream.id] ?: return if (stream.forwarding[entry].standby != null) 1.0 else 0.0
        val layout = stream.layout
        return if (known.layout === layout) known.standby[entry] else standbyAt(stream, layout.routerIds[entry])
    }

    /** [arrivingAt] the router of [stream]'s entry at position [entry] of its [StreamLayout]. */
    internal fun arrivingAtEntry(
        stream: MulticastStream,
        entry: Int,
    ): Double {
        val known = shares[stream.id] ?: return 1.0
        val layout = stream.layout
        return if (known.layout === layout) known.arriving[entry] else arrivingAt(stream, layout.routerIds[entry])
    }

    /** [offeredAt] the egress at position [slot] of [stream]'s [StreamLayout]. */
    internal fun offeredAtSlot(
        stream: MulticastStream,
        slot: Int,
    ): Double {
        val known = shares[stream.id] ?: return 1.0
        val layout = stream.layout
        return if (known.layout === layout) known.offered[slot] else offeredAt(stream, layout.slotRefs[slot])
    }

    /** [burstAt] the egress at position [slot] of [stream]'s [StreamLayout]. */
    internal fun burstAtSlot(
        stream: MulticastStream,
        slot: Int,
    ): DataSize {
        val known = shares[stream.id] ?: return stream.burst
        val layout = stream.layout
        return if (known.layout === layout) known.burstAt(slot) ?: stream.burst else burstAt(stream, layout.slotRefs[slot])
    }

    /**
     * Largest difference between this and [other] over the trees of [streams]: of a share, or of a burst
     * relative to the larger one. Bursts within one byte of each other count as equal (rounding).
     */
    internal fun distanceTo(
        other: StreamDelivery,
        streams: List<MulticastStream>,
    ): Double {
        var distance = 0.0
        for (s in streams) {
            val layout = s.layout
            for (i in 0 until layout.entries) {
                distance = maxOf(distance, abs(arrivingAtEntry(s, i) - other.arrivingAtEntry(s, i)))
                if (s.forwarding[i].standby != null) distance = maxOf(distance, abs(standbyAtEntry(s, i) - other.standbyAtEntry(s, i)))
            }
            for (slot in 0 until layout.slots) {
                distance = maxOf(distance, abs(offeredAtSlot(s, slot) - other.offeredAtSlot(s, slot)))
                val a = burstAtSlot(s, slot).bytes
                val b = other.burstAtSlot(s, slot).bytes
                if (abs(a - b) > 1) distance = maxOf(distance, abs(a - b).toDouble() / maxOf(a, b))
            }
        }
        return distance
    }

    /** This delivery without what it knows of the streams [ids]: they count as offered again. */
    internal fun without(ids: Set<String>): StreamDelivery = if (ids.isEmpty()) this else StreamDelivery(shares - ids)

    /** The mean of this and [other] at every point of the trees of [streams]. */
    internal fun averagedWith(
        other: StreamDelivery,
        streams: List<MulticastStream>,
    ): StreamDelivery =
        StreamDelivery(
            streams.associate { s ->
                val layout = s.layout
                s.id to
                    StreamShares(
                        layout,
                        DoubleArray(layout.entries) { (arrivingAtEntry(s, it) + other.arrivingAtEntry(s, it)) / 2 },
                        DoubleArray(layout.slots) { (offeredAtSlot(s, it) + other.offeredAtSlot(s, it)) / 2 },
                        LongArray(layout.slots) { ((burstAtSlot(s, it) + other.burstAtSlot(s, it)) * 0.5).bytes },
                        DoubleArray(layout.entries) { (standbyAtEntry(s, it) + other.standbyAtEntry(s, it)) / 2 },
                    )
            },
        )

    companion object {
        /** Every stream at its full rate and initial burst everywhere. */
        val OFFERED = StreamDelivery(emptyMap())
    }
}

/**
 * Positions in one stream's tree: its forwarding entries in order, and its egress slots, the outgoing interfaces
 * of each entry in name order, entry after entry. Per-stream arrays ([StreamShares]) are indexed by them.
 */
internal class StreamLayout(
    forwarding: List<MulticastForwardingEntry>,
) {
    /** Number of entries. */
    val entries: Int = forwarding.size

    /** Router of each entry. */
    val routerIds: Array<RouterId> = Array(entries) { forwarding[it].routerId }

    /** Position of the entry on each router. */
    val entryIndex: Map<RouterId, Int> = HashMap<RouterId, Int>(entries * 2).apply { routerIds.forEachIndexed { i, r -> put(r, i) } }

    /** First slot of each entry; the entry's slots end where the next entry's start (one more element at the end). */
    val firstSlot: IntArray

    /** Outgoing interface name of each slot. */
    val slotNames: Array<String>

    /** Outgoing interface of each slot. */
    val slotRefs: Array<InterfaceRef>

    /** Slot of each outgoing interface. */
    val slotOf: Map<InterfaceRef, Int>

    init {
        val sorted = forwarding.map { it.outgoing.sorted() }
        firstSlot = IntArray(entries + 1)
        for (i in 0 until entries) firstSlot[i + 1] = firstSlot[i] + sorted[i].size
        slotNames = sorted.flatten().toTypedArray()
        slotRefs = Array(slotNames.size) { slot -> InterfaceRef(routerIds[entryOf(slot)], slotNames[slot]) }
        slotOf = HashMap<InterfaceRef, Int>(slotRefs.size * 2).apply { slotRefs.forEachIndexed { slot, ref -> put(ref, slot) } }
    }

    /** Number of slots. */
    val slots: Int get() = slotNames.size

    /**
     * `false` for a slot whose interface another slot also has ([slotOf] gives the other): such a slot is not
     * counted again in the loads of the interface.
     */
    val canonical: BooleanArray = BooleanArray(slots) { slotOf[slotRefs[it]] == it }

    private fun entryOf(slot: Int): Int {
        var i = 0
        while (firstSlot[i + 1] <= slot) i++
        return i
    }
}

/**
 * What a [StreamDelivery] knows of one stream, by the positions of [layout]: the share [arriving] at each entry's
 * router, the share [offered] to each slot's queue and the burst there in bytes ([bursts]; negative where the walk
 * did not reach it), and the share of each entry's MoFRR standby copy that arrives ([standby]; 0 without one).
 */
internal class StreamShares(
    val layout: StreamLayout,
    val arriving: DoubleArray,
    val offered: DoubleArray,
    val bursts: LongArray,
    val standby: DoubleArray,
) {
    fun burstAt(slot: Int): DataSize? = bursts[slot].takeIf { it >= 0 }?.let(::DataSize)
}

/**
 * The numbers in [topology] ([Topology.routerNumber], [Topology.interfaceNumber]) of what [stream]'s layout
 * positions refer to: each entry's router, incoming and standby interface and each slot's interface (-1 if not in
 * [topology]).
 */
internal class StreamPorts(
    topology: Topology,
    stream: MulticastStream,
) {
    private val layout = stream.layout
    val routers = IntArray(layout.entries) { topology.routerNumber(layout.routerIds[it]) }
    val ingress = IntArray(layout.entries) { topology.interfaceNumber(stream.forwarding[it].incomingRef) }
    val egress = IntArray(layout.slots) { topology.interfaceNumber(layout.slotRefs[it]) }

    /** Number of each entry's standby interface ([MulticastForwardingEntry.standby]); -1 without one. */
    val standby = IntArray(layout.entries) { stream.forwarding[it].standbyRef?.let(topology::interfaceNumber) ?: -1 }
}

package sk.open.mnetcast.jungle.simulator.runtime

import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.RouterId

/**
 * What a multicast stream should do, independent of the tree that currently implements it: where it enters
 * the network, which receiver ports want it, and which kind of tree carries it. A
 * [sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane] turns it into [MulticastStream.forwarding] and rebuilds the
 * tree whenever the intent or the routing changes, the way PIM does after a join, a leave, an RP change or a
 * link failure.
 *
 * Replication points are not part of the intent: in a native multicast tree they are the routers where the
 * paths to the receivers split ([MulticastStream.replicationPoints]). They move when the [rendezvousPoint]
 * moves, when the tree type changes, or when receivers or routing change.
 *
 * Example:
 * ```
 * val intent = MulticastIntent(
 *     sourcePort = InterfaceRef("headend", "eth0/0"),
 *     receivers = setOf(InterfaceRef("edge1", "eth0/1"), InterfaceRef("edge2", "eth0/1")),
 *     rendezvousPoint = "core2",            // shared tree through core2; null = shortest-path tree
 * )
 * ```
 *
 * @property sourcePort edge port (interface without a link) on which the stream enters the network.
 * @property receivers edge ports that want the stream (the routers' IGMP/MLD state); may be empty. Must not
 * contain [sourcePort].
 * @property rendezvousPoint router acting as rendezvous point: the stream is carried on the shared tree through
 * it (PIM-SM that never switches to the shortest-path tree). `null` = shortest-path tree from the source
 * (PIM-SSM, or PIM-SM after switching).
 * @property bidirectional `true` to carry the stream on a bidirectional shared tree (Bidir-PIM) through
 * [rendezvousPoint]: the receivers' (*,G) tree plus the source's path up to the rendezvous point, along which the
 * stream flows in both directions from the source. No registers, no (S,G) state, no SPT switchover; routers that
 * only send it up hold no per-group state ([MulticastRouteKind.GROUP_RANGE]). Needs a [rendezvousPoint].
 * @property viewers how many subscribers watch the stream behind each receiver port, for weighting its quality
 * ([ReceiverQuality.viewers]); a receiver not listed has one (a site joins a channel when someone watches it). Keys
 * must be [receivers], counts at least 1.
 */
data class MulticastIntent(
    val sourcePort: InterfaceRef,
    val receivers: Set<InterfaceRef> = emptySet(),
    val rendezvousPoint: RouterId? = null,
    val viewers: Map<InterfaceRef, Int> = emptyMap(),
    val bidirectional: Boolean = false,
) {
    init {
        require(!bidirectional || rendezvousPoint != null) { "A bidirectional tree needs a rendezvous point" }
        require(sourcePort !in receivers) { "Source port $sourcePort is also a receiver" }
        require(rendezvousPoint == null || rendezvousPoint.isNotBlank()) { "Rendezvous point must not be blank" }
        require(receivers.containsAll(viewers.keys)) { "Viewers given for ports that are not receivers: ${viewers.keys - receivers}" }
        require(viewers.values.all { it >= 1 }) { "Every receiver has at least one viewer" }
    }

    /** Viewers of the stream behind [receiver] ([viewers], else 1); 0 if it is not a receiver. */
    fun viewersAt(receiver: InterfaceRef): Int = if (receiver in receivers) viewers[receiver] ?: 1 else 0

    /** Viewers behind all [receivers]. */
    val totalViewers: Int get() = receivers.sumOf { viewersAt(it) }

    /** `true` when the stream is carried on the shared tree through [rendezvousPoint]. */
    val usesSharedTree: Boolean get() = rendezvousPoint != null

    /** This intent with [receiver] added (an IGMP/MLD join), watched by [viewers] there (at least 1). */
    fun join(
        receiver: InterfaceRef,
        viewers: Int = 1,
    ): MulticastIntent =
        copy(
            receivers = receivers + receiver,
            viewers = if (viewers == 1) this.viewers - receiver else this.viewers + (receiver to viewers),
        )

    /** This intent without [receiver] (an IGMP/MLD leave). */
    fun leave(receiver: InterfaceRef): MulticastIntent = copy(receivers = receivers - receiver, viewers = viewers - receiver)
}

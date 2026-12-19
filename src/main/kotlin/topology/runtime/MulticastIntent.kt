package sk.open.topology.runtime

import sk.open.topology.model.InterfaceRef
import sk.open.topology.model.RouterId

/**
 * What a multicast stream should do, independent of the tree that currently implements it: where it enters
 * the network, which receiver ports want it, and which kind of tree carries it. A
 * [sk.open.topology.routing.MulticastControlPlane] turns it into [MulticastStream.forwarding] and rebuilds the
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
 */
data class MulticastIntent(
    val sourcePort: InterfaceRef,
    val receivers: Set<InterfaceRef> = emptySet(),
    val rendezvousPoint: RouterId? = null,
) {
    init {
        require(sourcePort !in receivers) { "Source port $sourcePort is also a receiver" }
        require(rendezvousPoint == null || rendezvousPoint.isNotBlank()) { "Rendezvous point must not be blank" }
    }

    /** `true` when the stream is carried on the shared tree through [rendezvousPoint]. */
    val usesSharedTree: Boolean get() = rendezvousPoint != null

    /** This intent with [receiver] added (an IGMP/MLD join). */
    fun join(receiver: InterfaceRef): MulticastIntent = copy(receivers = receivers + receiver)

    /** This intent without [receiver] (an IGMP/MLD leave). */
    fun leave(receiver: InterfaceRef): MulticastIntent = copy(receivers = receivers - receiver)
}

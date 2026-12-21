package sk.open.mnetcast.jungle.simulator.runtime

import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.model.Topology

/**
 * Which single failures would cut [receiver] off from its stream until PIM re-converges ([protection]).
 *
 * @property receiver receiver port the stream's tree reaches.
 * @property viewers viewers behind it ([MulticastIntent.viewersAt]; 1 for a port its intent does not list or a stream
 * without an intent).
 * @property cutByLinks links whose failure stops the stream before it reaches the receiver.
 * @property cutByRouters routers whose failure does: transit routers of the tree only, not the receiver's own router
 * nor the routers where the stream enters (no protection can help there).
 */
data class ReceiverProtection(
    val receiver: InterfaceRef,
    val viewers: Int,
    val cutByLinks: Set<String>,
    val cutByRouters: Set<RouterId>,
) {
    /** `true` if no single link or transit-router failure cuts the receiver off. */
    val isProtected: Boolean get() = cutByLinks.isEmpty() && cutByRouters.isEmpty()
}

/**
 * The [ReceiverProtection] of every receiver port a stream's tree reaches, in port order.
 *
 * @property streamId [MulticastStream.id].
 * @property receivers one per receiver port the tree reaches.
 */
data class StreamProtection(
    val streamId: String,
    val receivers: List<ReceiverProtection>,
) {
    /** Viewers behind receivers that are not [ReceiverProtection.isProtected]. */
    val unprotectedViewers: Int get() = receivers.filterNot { it.isProtected }.sumOf { it.viewers }
}

/**
 * How well every stream's forwarding survives a single failure before the network re-converges: per receiver port,
 * the links and transit routers whose failure would cut it off. A failure is followed only as the data plane reacts
 * at once: copies stop at the failed link or router, and a router with a MoFRR standby
 * ([MulticastForwardingEntry.standby]) switches to its standby copy when its primary one stops. Everything else
 * (PIM re-joining, re-convergence) takes time and is what MoFRR protects against; in a converged state the
 * receivers get their stream again ([sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane.rebuildAll]).
 *
 * Without MoFRR every link and transit router of a receiver's path cuts it off; a receiver is protected when
 * standby copies cover every one of them. Only the forwarding counts, not the loads: a standby path that would be
 * overloaded once it carries the stream still counts. Results are in [NetworkState.streams] order.
 *
 * Example:
 * ```
 * val protected = MulticastControlPlane(Routing(topology)).setMofrr(state, "edge1", true)
 * protected.protection(topology).first { it.streamId == "tv-1" }.receivers.map { it.cutByLinks }
 * ```
 */
fun NetworkState.protection(topology: Topology): List<StreamProtection> = streams.map { it.protection(topology) }

/** [StreamProtection] of [stream]'s forwarding in [topology]. */
internal fun protectionOf(
    stream: MulticastStream,
    topology: Topology,
): StreamProtection {
    val byRouter = stream.forwarding.associateBy { it.routerId }
    val roots = stream.entryPoints(topology).mapTo(HashSet()) { it.routerId }

    // The router upstream of each entry, and the link between them, for the primary and the standby copy: an entry
    // that sends the stream out of the interface at the far end of the link.
    fun feed(ref: InterfaceRef?): Pair<RouterId, String>? {
        val link = ref?.let(topology::linkAt) ?: return null
        val far = link.otherEnd(ref)
        return if (byRouter[far.routerId]?.outgoing?.contains(far.interfaceName) == true) far.routerId to link.id else null
    }
    val primary = stream.forwarding.associate { it.routerId to feed(it.incomingRef) }
    val standby = stream.forwarding.associate { it.routerId to feed(it.standbyRef) }

    /** Routers the stream reaches when [failedLink] or [failedRouter] fails (neither: none). */
    fun reached(
        failedLink: String?,
        failedRouter: RouterId?,
    ): Set<RouterId> {
        val state = HashMap<RouterId, Boolean>()

        fun fed(router: RouterId): Boolean {
            state[router]?.let { return it }
            state[router] = false // a cycle feeds nothing
            val result =
                router != failedRouter &&
                    (
                        router in roots ||
                            listOfNotNull(primary[router], standby[router]).any { (up, link) -> link != failedLink && fed(up) }
                    )
            state[router] = result
            return result
        }
        return byRouter.keys.filterTo(HashSet()) { fed(it) }
    }

    val receivers =
        stream.forwarding
            .flatMap { e -> e.outgoingRefs.filter { topology.linkAt(it) == null } }
            .distinct()
            .sortedWith(compareBy({ it.routerId }, { it.interfaceName }))

    fun viewersAt(port: InterfaceRef) = stream.intent?.viewersAt(port)?.takeIf { it > 0 } ?: 1

    // Without standby copies every router has one feed: a receiver is cut off by every link and transit router on
    // its path, the same as trying every failure below.
    if (stream.forwarding.none { it.standby != null }) {
        return StreamProtection(
            stream.id,
            receivers.mapNotNull { port ->
                val links = sortedSetOf<String>()
                val routers = sortedSetOf<RouterId>()
                val passed = HashSet<RouterId>()
                var router = port.routerId
                while (router !in roots) {
                    if (!passed.add(router)) return@mapNotNull null
                    val (up, link) = primary[router] ?: return@mapNotNull null
                    links += link
                    if (up !in roots) routers += up
                    router = up
                }
                ReceiverProtection(port, viewersAt(port), links, routers)
            },
        )
    }

    val baseline = reached(null, null)
    val links =
        stream.forwarding
            .flatMap { e -> e.outgoingRefs.mapNotNull { topology.linkAt(it)?.id } }
            .distinct()
            .sorted()
    val transit =
        stream.forwarding
            .map { it.routerId }
            .filter { it !in roots }
            .sorted()
    val withoutLink = links.associateWith { reached(it, null) }
    val withoutRouter = transit.associateWith { reached(null, it) }
    return StreamProtection(
        stream.id,
        receivers.filter { it.routerId in baseline }.map { port ->
            ReceiverProtection(
                receiver = port,
                viewers = viewersAt(port),
                cutByLinks = links.filterTo(LinkedHashSet()) { port.routerId !in withoutLink.getValue(it) },
                cutByRouters = transit.filterTo(LinkedHashSet()) { it != port.routerId && port.routerId !in withoutRouter.getValue(it) },
            )
        },
    )
}

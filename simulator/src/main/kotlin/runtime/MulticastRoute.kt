package sk.open.mnetcast.jungle.simulator.runtime

import sk.open.mnetcast.jungle.simulator.model.RouterId

/**
 * The kind of multicast routing entry a router installs for a stream, as PIM distinguishes them in the MRIB.
 */
enum class MulticastRouteKind {
    /**
     * (S,G): state for one source of a group. Every router of a shortest-path tree holds it, and so do the
     * routers that carry a shared-tree stream from its source to the rendezvous point.
     */
    SOURCE_SPECIFIC,

    /**
     * (*,G): state for a group, whatever its source. The routers of a shared tree between the rendezvous point
     * and the receivers hold it; one entry serves every source of the group sent down that tree.
     */
    SHARED,

    /**
     * (*,G/M): Bidir-PIM's state for a range of groups towards their rendezvous point. Routers on a bidirectional
     * tree that only send a stream up to the rendezvous point (no receiver joined through them) forward it by this
     * per-range entry, without per-group state: it is not a [MulticastRoute] and counts against no limit. Only
     * forwarding entries have this kind.
     */
    GROUP_RANGE,
}

/**
 * One multicast routing entry on a router, (S,G) or (*,G), and the streams it serves. Several streams share an
 * entry when they belong to the same group and, for (S,G), come from the same source; their outgoing
 * interfaces are merged into one list.
 *
 * Example: two sources of group 239.1.1.1 on one shared tree, and one SSM stream, on a router of both trees:
 * ```
 * MulticastRoute(SHARED, "239.1.1.1", source = null, outgoing = setOf("eth1", "eth2"), streams = listOf("cam1", "cam2"))
 * MulticastRoute(SOURCE_SPECIFIC, "232.1.1.1", source = "10.0.0.1", outgoing = setOf("eth3"), streams = listOf("tv"))
 * ```
 *
 * @property kind (S,G) or (*,G).
 * @property group multicast group address ([MulticastStream.group]).
 * @property source the source for (S,G) ([MulticastStream.source], else the intent's source port, else the
 * stream id); `null` for (*,G).
 * @property outgoing union of the outgoing interfaces the served streams have on the router; empty for the state a
 * rendezvous point keeps for a group no copy passes through.
 * @property streams ids of the streams the entry serves, in [NetworkState.streams] order.
 */
data class MulticastRoute(
    val kind: MulticastRouteKind,
    val group: String,
    val source: String?,
    val outgoing: Set<String>,
    val streams: List<String>,
) {
    init {
        require(kind != MulticastRouteKind.GROUP_RANGE) { "(*,G/M) range state is not a per-group route" }
        require((kind == MulticastRouteKind.SHARED) == (source == null)) { "(*,G) has no source and (S,G) needs one" }
    }

    /** The entry's identity on its router: kind, group and source. */
    internal val key: MulticastRouteKey get() = MulticastRouteKey(kind, group, source)
}

/**
 * Multicast routing state a stream needs on a router without forwarding the stream there with it: state PIM keeps
 * for a shared tree, which the stream's single [MulticastForwardingEntry] per router does not express. It
 * counts against the router's state limits ([NetworkState.multicastRouteTable]) and changes no forwarding.
 * [sk.open.mnetcast.jungle.simulator.routing.MulticastTreeBuilder.sharedTree] computes it ([sk.open.mnetcast.jungle.simulator.routing.MulticastTree.controlState]):
 *
 * - (*,G) ([MulticastRouteKind.SHARED]) with the interfaces receivers joined on, where the forwarding entry does not
 *   already say so. Examples: a router on the source branch with shared-tree receivers below it (it forwards
 *   to them from its (S,G) entry); the routers between it and the rendezvous point, which its join passes; a router
 *   whose shared-tree branch was pruned for this source.
 * - (S,G,rpt) prune state ([MulticastRouteKind.SOURCE_SPECIFIC] without outgoing interfaces): a shared-tree router
 *   told not to send this source's packets down the shared tree, because the receivers below get them on the source
 *   branch. Routers key it like an (S,G) entry, so it is one route unless the router has the (S,G) anyway.
 *
 * Example: `c` is on the (*,G) join path from `a` to the RP, but `a` gets the source's packets directly:
 * ```
 * MulticastControlState("c", MulticastRouteKind.SHARED, setOf("to-a"))
 * MulticastControlState("c", MulticastRouteKind.SOURCE_SPECIFIC)   // (S,G,rpt) prune
 * ```
 *
 * @property routerId router holding the state.
 * @property kind (*,G), or (S,G) for (S,G,rpt) prune state.
 * @property outgoing interfaces of the (*,G) entry; empty for (S,G,rpt) prune state.
 */
data class MulticastControlState(
    val routerId: RouterId,
    val kind: MulticastRouteKind,
    val outgoing: Set<String> = emptySet(),
) {
    init {
        require(kind != MulticastRouteKind.GROUP_RANGE) { "$routerId: (*,G/M) range state is not control state" }
        require(kind == MulticastRouteKind.SHARED || outgoing.isEmpty()) {
            "$routerId: (S,G,rpt) prune state has no outgoing interfaces"
        }
        require(kind == MulticastRouteKind.SOURCE_SPECIFIC || outgoing.isNotEmpty()) {
            "$routerId: (*,G) state needs outgoing interfaces"
        }
    }
}

/** Identity of a [MulticastRoute] on a router. */
internal data class MulticastRouteKey(
    val kind: MulticastRouteKind,
    val group: String,
    val source: String?,
)

/**
 * The source a stream's (S,G) entries are keyed by: [MulticastStream.source], else its intent's source port, else
 * its id (streams known by neither are never merged).
 */
internal val MulticastStream.sourceKey: String
    get() = source ?: intent?.sourcePort?.toString() ?: id

/**
 * The routing entries this stream needs on [routerId], each with the outgoing interfaces it adds there:
 * - its forwarding entry, as (S,G) or (*,G) by [MulticastForwardingEntry.kind] (none for
 *   [MulticastRouteKind.GROUP_RANGE]),
 * - its [MulticastStream.controlState] there,
 * - if [routerId] is its rendezvous point of a unidirectional shared tree, the group's (*,G) and the source's (S,G)
 *   (the RP learns every source by its registers), even when no copy passes through it. Bidir-PIM has no registers.
 */
internal fun MulticastStream.routesAt(routerId: RouterId): List<Pair<MulticastRouteKey, Set<String>>> {
    val routes = LinkedHashMap<MulticastRouteKey, Set<String>>()
    if (intent?.rendezvousPoint == routerId && intent.bidirectional == false) {
        routes[MulticastRouteKey(MulticastRouteKind.SHARED, group, null)] = emptySet()
        routes[MulticastRouteKey(MulticastRouteKind.SOURCE_SPECIFIC, group, sourceKey)] = emptySet()
    }

    fun add(
        kind: MulticastRouteKind,
        outgoing: Set<String>,
    ) {
        val key = MulticastRouteKey(kind, group, if (kind == MulticastRouteKind.SHARED) null else sourceKey)
        routes[key] = routes[key].orEmpty() + outgoing
    }
    entryAt(routerId)?.takeIf { it.kind != MulticastRouteKind.GROUP_RANGE }?.let { add(it.kind, it.outgoing) }
    controlState.forEach { if (it.routerId == routerId) add(it.kind, it.outgoing) }
    return routes.toList()
}

/** Merges the routes of [streams] on [routerId] into one entry per (kind, group, source), in order of first use. */
internal fun routeTable(
    routerId: RouterId,
    streams: List<MulticastStream>,
): List<MulticastRoute> {
    val outgoing = LinkedHashMap<MulticastRouteKey, LinkedHashSet<String>>()
    val served = HashMap<MulticastRouteKey, MutableList<String>>()
    streams.forEach { s ->
        s.routesAt(routerId).forEach { (key, out) ->
            outgoing.getOrPut(key, ::LinkedHashSet) += out
            served.getOrPut(key, ::mutableListOf) += s.id
        }
    }
    return outgoing.map { (key, out) -> MulticastRoute(key.kind, key.group, key.source, out, served.getValue(key)) }
}

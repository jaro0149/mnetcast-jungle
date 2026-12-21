package sk.open.mnetcast.jungle.simulator.routing

import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.Link
import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.runtime.MulticastStream
import sk.open.mnetcast.jungle.simulator.runtime.UnicastTrafficMatrix
import sk.open.mnetcast.jungle.simulator.units.sum
import java.util.IdentityHashMap
import java.util.PriorityQueue

/*
 * Unicast routing over a Topology: link-state shortest paths (as computed by OSPF / IS-IS) with
 * equal-cost multipath, and the RPF lookup that native multicast trees are built from.
 *
 *   Topology ──> Routing ──> MulticastTreeBuilder ──> MulticastForwardingEntry list
 *               (metrics,     (source tree,
 *                failures)     shared tree via RP)
 *
 * Routing is computed between routers; sources and receivers are edge ports on them.
 */

/**
 * Identifies a multicast flow, (S,G) or (*,G), for choosing among equal-cost paths and bundle members.
 *
 * The hash is derived from [String.hashCode], whose value is fixed by the language specification, so the
 * same flow takes the same path in every run.
 *
 * @property source source address; `null` for (*,G).
 * @property group group address.
 */
data class FlowKey(
    val source: String?,
    val group: String,
) {
    /** Stable hash of the flow; see the class description. */
    val hash: Int get() = "${source ?: "*"},$group".hashCode()

    companion object {
        /** The flow of [stream]: its [MulticastStream.source] and [MulticastStream.group]. */
        fun of(stream: MulticastStream) = FlowKey(stream.source, stream.group)
    }
}

/**
 * How a router picks one of several equal-cost next hops.
 *
 * Unicast traffic is spread over all of them; a multicast stream, however, must arrive on exactly one
 * interface (RPF), so one is chosen per stream.
 */
enum class EcmpTieBreak {
    /**
     * The neighbor with the highest address, for every flow, as classic PIM does: the highest
     * [sk.open.mnetcast.jungle.simulator.model.NetworkInterface.address] at the neighbor's end of the adjacency (of any working member
     * of a bundle). Neighbors without addresses rank below those with one, and among themselves by router id. All
     * streams towards one source share the same path.
     */
    HIGHEST_NEIGHBOR,

    /** A neighbor chosen by the [FlowKey.hash] (PIM ECMP multipath): streams spread over the equal-cost paths. */
    FLOW_HASH,
}

/**
 * A routing adjacency from router [from] to router [to]: a standalone link, or a whole bundle.
 *
 * @property from router sending over the adjacency.
 * @property to router at the other end.
 * @property links the working links: one standalone link, or the working members of a bundle, by id.
 * @property cost routing cost of sending from [from] to [to].
 * @property bundle id of the bundle; `null` for a standalone link.
 */
data class Adjacency(
    val from: RouterId,
    val to: RouterId,
    val links: List<Link>,
    val cost: Int,
    val bundle: String?,
) {
    init {
        require(links.isNotEmpty()) { "Adjacency $from -> $to has no links" }
        require(cost > 0) { "Adjacency $from -> $to: cost must be positive" }
    }

    /**
     * The link a flow uses: the only link, or a bundle member chosen by hashing [flow] (the first member
     * without a flow).
     */
    fun linkFor(flow: FlowKey?): Link =
        if (links.size == 1 || flow == null) links.first() else links[Math.floorMod(mix(flow.hash), links.size)]
}

/**
 * One step of a route: from router [from] over [link] to [neighbor].
 *
 * For an RPF lookup ([Routing.rpf]) [local] is the interface the stream must arrive on, and [remote] the
 * interface the upstream [neighbor] must send it out of.
 *
 * @property from router taking the step.
 * @property neighbor next router.
 * @property link link used (for a bundle, the member chosen for the flow).
 * @property local end of [link] on [from].
 * @property remote end of [link] on [neighbor].
 * @property cost routing cost of the step.
 */
data class NextHop(
    val from: RouterId,
    val neighbor: RouterId,
    val link: Link,
    val local: InterfaceRef,
    val remote: InterfaceRef,
    val cost: Int,
)

/**
 * Spread of unicast traffic between two routers over equal-cost paths ([Routing.spread]), as fractions of it.
 *
 * @property egress fraction sent out of each linked interface on the way.
 * @property ingress fraction received on each linked interface on the way (the far end of each [egress] link).
 */
data class UnicastSpread(
    val egress: Map<InterfaceRef, Double>,
    val ingress: Map<InterfaceRef, Double>,
)

/**
 * Link-state routing over [topology]: shortest paths by [Topology.metricOf], with equal-cost multipath.
 *
 * Adjacencies are built from working links: a standalone link gives one adjacency per direction, a bundle
 * gives one adjacency per direction for all its working members. A bundle without a configured metric costs
 * [Link.autoMetric] of its *working* capacity, so a failed member makes it more expensive, as with
 * bandwidth-based auto-cost on a LAG.
 *
 * Shortest paths are computed lazily, once per destination router, and cached. A [Routing] is immutable;
 * create a new one for another set of [failedLinks] or [failedRouters].
 *
 * A failed router takes all its links down with it and cannot be reached, not even from itself: traffic to,
 * from or through it is not routed, and trees leave it out.
 *
 * Example:
 * ```
 * val routing = Routing(topo)
 * routing.distance("edge1", "core2")                          // 200
 * routing.path("edge1", "edge2", flow).map { it.neighbor }     // [core1, core2, edge2]
 * Routing(topo, failedLinks = setOf("core1-core2")).distance("edge1", "core2")   // rerouted, or null if cut off
 * ```
 *
 * @property topology the network to route over.
 * @property failedLinks ids of links that are down; each must exist in [topology].
 * @property tieBreak how one of several equal-cost next hops is picked for a flow.
 * @property failedRouters ids of routers that are down; each must exist in [topology].
 */
class Routing(
    val topology: Topology,
    val failedLinks: Set<String> = emptySet(),
    val tieBreak: EcmpTieBreak = EcmpTieBreak.HIGHEST_NEIGHBOR,
    val failedRouters: Set<RouterId> = emptySet(),
) {
    init {
        val linkIds = topology.links.map { it.id }.toSet()
        val unknown = failedLinks - linkIds
        require(unknown.isEmpty()) { "Unknown failed links $unknown" }
        val unknownRouters = failedRouters - topology.routers.map { it.id }.toSet()
        require(unknownRouters.isEmpty()) { "Unknown failed routers $unknownRouters" }
    }

    /** `true` if [router] is in [failedRouters]. */
    fun isFailed(router: RouterId): Boolean = router in failedRouters

    /**
     * `true` if [link] is down: listed in [failedLinks], or ending on a failed router. Traffic using it is
     * lost.
     */
    fun isDown(link: Link): Boolean = link.id in failedLinks || link.endpoints.any { it.routerId in failedRouters }

    /** Working adjacencies leaving each router, sorted by neighbor and then by first link id. */
    val adjacencies: Map<RouterId, List<Adjacency>> = buildAdjacencies()

    private val incoming: Map<RouterId, List<Adjacency>> = adjacencies.values.flatten().groupBy { it.to }

    private val distancesTo = HashMap<RouterId, Map<RouterId, Long>>()

    /** The last matrix [route] prepared, with what it prepared: identical for every multicast load. */
    @Volatile
    internal var preparedMatrix: Pair<UnicastTrafficMatrix, Any>? = null

    /**
     * Cost of the shortest path from [from] to [to]: 0 for the same router, `null` if [to] cannot be reached.
     *
     * @throws NoSuchElementException if either router does not exist.
     */
    fun distance(
        from: RouterId,
        to: RouterId,
    ): Long? = distancesTowards(to)[checkRouter(from)]

    /** `true` if [to] can be reached from [from]. */
    fun isReachable(
        from: RouterId,
        to: RouterId,
    ): Boolean = distance(from, to) != null

    /**
     * Adjacencies of [from] that lie on a shortest path to [to]; more than one means equal-cost multipath.
     * Empty if [from] is [to] or [to] cannot be reached.
     */
    fun equalCostNextHops(
        from: RouterId,
        to: RouterId,
    ): List<Adjacency> {
        val distances = distancesTowards(to)
        val own = distances[checkRouter(from)] ?: return emptyList()
        if (from == to) return emptyList()
        return adjacencies[from].orEmpty().filter { adj -> distances[adj.to]?.let { it + adj.cost == own } == true }
    }

    /**
     * The next hop of [flow] from [from] towards [to], chosen among [equalCostNextHops] by [tieBreak]; `null`
     * if [from] is [to] or [to] cannot be reached. Without a [flow], [EcmpTieBreak.FLOW_HASH] behaves like
     * [EcmpTieBreak.HIGHEST_NEIGHBOR] and the first bundle member is used.
     */
    fun nextHop(
        from: RouterId,
        to: RouterId,
        flow: FlowKey? = null,
    ): NextHop? {
        val candidates = equalCostNextHops(from, to)
        if (candidates.isEmpty()) return null
        val adjacency =
            when {
                tieBreak == EcmpTieBreak.FLOW_HASH && flow != null -> candidates[Math.floorMod(flow.hash, candidates.size)]
                candidates.size == 1 -> candidates.single()
                else -> candidates.withIndex().maxWith(compareBy({ neighborAddress(it.value) }, { it.index })).value
            }
        val link = adjacency.linkFor(flow)
        val local = link.endOn(from)
        return NextHop(from, adjacency.to, link, local, link.otherEnd(local), adjacency.cost)
    }

    private val neighborAddresses = IdentityHashMap<Adjacency, Long>()

    /** Highest address at the neighbor's end of [adjacency]'s working links; -1 if none has one. */
    private fun neighborAddress(adjacency: Adjacency): Long =
        neighborAddresses.getOrPut(adjacency) {
            adjacency.links.maxOfOrNull { link -> topology.interfaceAt(link.otherEnd(link.endOn(adjacency.from))).addressValue ?: -1L }
                ?: -1L
        }

    /**
     * The hop from [from] straight to its adjacent router [neighbor] over a working link (bundle members chosen by
     * [flow], as in [nextHop]); `null` if they have no working link. Used for static RPF routes.
     */
    fun hopTo(
        from: RouterId,
        neighbor: RouterId,
        flow: FlowKey? = null,
    ): NextHop? {
        val adjacency = adjacencies[from].orEmpty().firstOrNull { it.to == neighbor } ?: return null
        val link = adjacency.linkFor(flow)
        val local = link.endOn(from)
        return NextHop(from, neighbor, link, local, link.otherEnd(local), adjacency.cost)
    }

    /**
     * Reverse-path-forwarding lookup: the next hop of [router] towards the [upstream] router (the source's
     * router, or the rendezvous point). A native multicast router accepts [flow] only on [NextHop.local] and
     * joins the tree towards [NextHop.neighbor]. `null` if [router] is [upstream] or cannot reach it.
     */
    fun rpf(
        router: RouterId,
        upstream: RouterId,
        flow: FlowKey?,
    ): NextHop? = nextHop(router, upstream, flow)

    /**
     * The route of [flow] from [from] to [to], hop by hop as each router decides it ([nextHop]). Empty if
     * [from] is [to]; `null` if [to] cannot be reached.
     */
    fun path(
        from: RouterId,
        to: RouterId,
        flow: FlowKey? = null,
    ): List<NextHop>? {
        if (!isReachable(from, to)) return null
        return buildList {
            var current = from
            while (current != to) {
                val hop = nextHop(current, to, flow)!!
                add(hop)
                current = hop.neighbor
            }
        }
    }

    /**
     * How unicast traffic from [from] to [to] spreads over the network when it is many flows: every router splits
     * it evenly over its [equalCostNextHops], and each bundle evenly over its working members (per-flow hashing).
     * `null` if [to] cannot be reached; empty [UnicastSpread.egress] if [from] is [to].
     *
     * Example: a square `a-b-d`, `a-c-d` with equal metrics: from `a` to `d`, half leaves on `a:to-b` and half
     * on `a:to-c`, and all of it on the last hops' links into `d`.
     */
    fun spread(
        from: RouterId,
        to: RouterId,
    ): UnicastSpread? {
        val distances = distancesTowards(to)
        if (distances[checkRouter(from)] == null) return null
        val atRouter = hashMapOf(from to 1.0)
        val egress = LinkedHashMap<InterfaceRef, Double>()
        val ingress = LinkedHashMap<InterfaceRef, Double>()
        val pending = PriorityQueue<RouterId>(compareByDescending<RouterId> { distances.getValue(it) }.thenBy { it })
        pending += from
        while (pending.isNotEmpty()) {
            val router = pending.poll()
            if (router == to) continue
            val share = atRouter.getValue(router)
            val hops = equalCostNextHops(router, to)
            hops.forEach { adjacency ->
                val perLink = share / hops.size / adjacency.links.size
                adjacency.links.forEach { link ->
                    val local = link.endOn(router)
                    egress.merge(local, perLink, Double::plus)
                    ingress.merge(link.otherEnd(local), perLink, Double::plus)
                }
                if (adjacency.to !in atRouter) pending += adjacency.to
                atRouter.merge(adjacency.to, share / hops.size, Double::plus)
            }
        }
        return UnicastSpread(egress, ingress)
    }

    private fun checkRouter(id: RouterId): RouterId = topology.router(id).id

    /** Distances from every router to [destination] (Dijkstra over reversed adjacencies); unreachable routers are absent. */
    private fun distancesTowards(destination: RouterId): Map<RouterId, Long> =
        distancesTo.getOrPut(checkRouter(destination)) {
            val distances = HashMap<RouterId, Long>()
            if (destination in failedRouters) return@getOrPut distances
            val queue = PriorityQueue<Pair<Long, RouterId>>(compareBy({ it.first }, { it.second }))
            distances[destination] = 0
            queue += 0L to destination
            while (queue.isNotEmpty()) {
                val (distance, router) = queue.poll()
                if (distance > distances.getValue(router)) continue
                for (adj in incoming[router].orEmpty()) {
                    val candidate = distance + adj.cost
                    if (candidate < (distances[adj.from] ?: Long.MAX_VALUE)) {
                        distances[adj.from] = candidate
                        queue += candidate to adj.from
                    }
                }
            }
            distances
        }

    private fun buildAdjacencies(): Map<RouterId, List<Adjacency>> {
        val working = topology.links.filterNot(::isDown)
        val all = mutableListOf<Adjacency>()
        working.filter { it.bundle == null }.forEach { link ->
            for (end in link.endpoints) {
                val from = end.routerId
                val to = link.otherEnd(end).routerId
                all += Adjacency(from, to, listOf(link), topology.metricOf(link, from), bundle = null)
            }
        }
        working
            .filter { it.bundle != null }
            .groupBy { it.bundle!! }
            .forEach { (bundle, members) ->
                val sorted = members.sortedBy { it.id }
                val capacity = sorted.map { topology.capacityOf(it) }.sum()
                for (from in topology.bundleOrNull(bundle)!!.routers) {
                    val to = sorted.first().otherEnd(sorted.first().endOn(from)).routerId
                    val cost = sorted.first().configuredMetricFrom(from) ?: Link.autoMetric(capacity)
                    all += Adjacency(from, to, sorted, cost, bundle)
                }
            }
        return all
            .groupBy { it.from }
            .mapValues { (_, list) -> list.sortedWith(compareBy({ it.to }, { it.links.first().id })) }
    }
}

/** Scrambles a flow hash so that bundle-member choice is not correlated with the next-hop choice. */
private fun mix(hash: Int): Int {
    var h = hash * -0x61c88647
    h = h xor (h ushr 16)
    return h
}

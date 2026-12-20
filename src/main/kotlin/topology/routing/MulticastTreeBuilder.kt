package sk.open.topology.routing

import sk.open.topology.model.InterfaceRef
import sk.open.topology.model.RouterId
import sk.open.topology.runtime.MulticastControlState
import sk.open.topology.runtime.MulticastForwardingEntry
import sk.open.topology.runtime.MulticastIntent
import sk.open.topology.runtime.MulticastPolicy
import sk.open.topology.runtime.MulticastRouteKind
import sk.open.topology.units.Bandwidth

/**
 * A native multicast distribution tree computed by [MulticastTreeBuilder].
 *
 * @property entries forwarding state, one entry per router on the tree, in the order of
 * [sk.open.topology.model.Topology.routers]. Use as [sk.open.topology.runtime.MulticastStream.forwarding].
 * @property receivers receiver ports the tree reaches.
 * @property unreachable requested receiver ports the tree cannot reach (no route to the source or the
 * rendezvous point, e.g. after a link failure).
 * @property controlState routing state the tree needs beyond [entries] without forwarding the stream with it: the
 * (*,G) and (S,G,rpt) prune state PIM keeps for a shared tree ([MulticastTreeBuilder.sharedTree]); empty for a
 * shortest-path tree. Use as [sk.open.topology.runtime.MulticastStream.controlState].
 */
data class MulticastTree(
    val entries: List<MulticastForwardingEntry>,
    val receivers: Set<InterfaceRef>,
    val unreachable: Set<InterfaceRef>,
    val controlState: List<MulticastControlState> = emptyList(),
) {
    /** Routers where the tree branches: entries with more than one outgoing interface. */
    val replicationPoints: List<RouterId> get() = entries.filter { it.fanOut > 1 }.map { it.routerId }

    /** The forwarding entry on [routerId], or `null` if the tree does not pass it. */
    fun entryAt(routerId: RouterId): MulticastForwardingEntry? = entries.firstOrNull { it.routerId == routerId }
}

/**
 * Builds native multicast trees (PIM-SSM / PIM-SM) from the unicast [routing].
 *
 * Every router on a tree holds forwarding state, at most one copy of a stream crosses a link, and copies are
 * made where the paths to the receivers split. Like PIM, the tree is built from the receivers upwards: the
 * router of each receiver port joins towards the upstream router hop by hop, each hop chosen by that router's
 * own RPF lookup ([Routing.rpf]). Because the lookup is deterministic, joins from different receivers merge
 * where they meet, and the result has no loops.
 *
 * Two kinds of tree:
 *
 * | Tree                       | Upstream of the receivers | PIM equivalent                                            |
 * |----------------------------|---------------------------|-----------------------------------------------------------|
 * | [sourceTree]               | the source's router       | SSM (S,G), or ASM after switching to the shortest-path tree |
 * | [sharedTree]               | a rendezvous point (RP)   | ASM (*,G) without switching to the shortest-path tree      |
 *
 * Sources and receivers are edge ports: interfaces without a link. The stream enters the network on the
 * source port and leaves on each receiver port.
 *
 * Example:
 * ```
 * val builder = MulticastTreeBuilder(Routing(topo))
 * val flow = FlowKey(source = "10.0.0.1", group = "232.1.1.1")
 * val spt = builder.sourceTree(InterfaceRef("edge1", "eth0/0"), receivers, flow)
 * val rpt = builder.sharedTree(InterfaceRef("edge1", "eth0/0"), rp = "core2", receivers, flow)
 * networkState(topo) { stream("tv") { group = flow.group; source = flow.source; bandwidth = 8.mbps; forward(rpt.entries) } }
 * ```
 *
 * **Policy.** [policy] changes two things, as router configuration does in PIM:
 * - every hop of a join is the router's RPF lookup towards the upstream router, unless the router has a static
 *   RPF route for it ([MulticastPolicy.rpfOverrides]); a join that comes back to a router it already passed is an
 *   RPF loop, and the receivers behind it are [MulticastTree.unreachable];
 * - on a shared tree, last-hop routers whose SPT threshold the stream exceeds ([MulticastPolicy.sptThresholds])
 *   switch to the shortest-path tree ([sharedTree]).
 *
 * @property routing unicast routing the trees follow.
 * @property policy static RPF routes and SPT switchover thresholds; none by default.
 */
class MulticastTreeBuilder(
    val routing: Routing,
    val policy: MulticastPolicy = MulticastPolicy.NONE,
) {
    private val topology get() = routing.topology

    /**
     * Shortest-path tree from [source] to [receivers]: every receiver's router joins towards the source's
     * router along its RPF path.
     *
     * @param source edge port the stream enters on.
     * @param receivers edge ports the stream must leave on; must not contain [source].
     * @param flow the stream, for choosing among equal-cost paths and bundle members.
     * @throws IllegalArgumentException if a port does not exist, is not an edge port, or a receiver is [source].
     */
    fun sourceTree(
        source: InterfaceRef,
        receivers: Collection<InterfaceRef>,
        flow: FlowKey,
    ): MulticastTree {
        validatePorts(source, receivers)
        val root = source.routerId
        val tree = Branches()
        tree.incoming[root] = source.interfaceName
        val (reachable, unreachable) = receivers.toSortedSet(PORT_ORDER).partition { tree.join(it, root, flow) }
        return MulticastTree(entries(tree.incoming, tree.oil), reachable.toSet(), unreachable.toSet())
    }

    /**
     * Shared tree rooted at the rendezvous point [rp], in the steady state of PIM-SM that never switches to
     * the shortest-path tree:
     *
     * 1. every receiver's router joins towards [rp] ((*,G) state),
     * 2. [rp] joins towards the source's router, so the stream flows from the source to [rp] ((S,G) state),
     * 3. a router on the source-to-RP branch that also has receivers below it forwards the stream to them
     *    directly and prunes it from the shared tree above it (PIM's (S,G) inheritance and (S,G,rpt) prune),
     *    so it gets every packet once,
     * 4. branches left without receivers are pruned; with no receivers below [rp] the tree shrinks to the
     *    source branch the receivers actually need.
     *
     * Every router therefore keeps a single forwarding entry: (S,G) ([MulticastRouteKind.SOURCE_SPECIFIC]) on the
     * source branch, (*,G) ([MulticastRouteKind.SHARED]) below it. The state PIM keeps besides, which forwards
     * nothing, is in [MulticastTree.controlState]:
     * - (*,G) with the interfaces receivers joined on, wherever the forwarding entry does not already hold it: every
     *   receiver's join stays in place up to [rp], also through source-branch routers (which forward from their
     *   (S,G) entry) and through routers pruned in step 3,
     * - (S,G,rpt) prune state ([MulticastRouteKind.SOURCE_SPECIFIC] without interfaces) on the routers pruned in
     *   step 3 that do not hold the (S,G) entry anyway.
     * When [rp] lies on the shortest paths the result equals
     * [sourceTree] apart from the entry kinds; elsewhere the stream detours through [rp], which is the lever for moving replication
     * points.
     *
     * **SPT switchover.** The routers of [sptRouters] that have receivers switch to the shortest-path tree, as a
     * last-hop router does once the stream exceeds its SPT threshold: they join towards the source's router
     * ((S,G) state) and, like the source branch in step 3, prune the source from the shared tree above them. Their
     * (*,G) joins stay in place up to [rp] (control state), as in PIM. When every receiver's router switches, the
     * source branch through [rp] is trimmed away and the stream flows on the shortest-path tree alone.
     *
     * Receivers are [MulticastTree.unreachable] if they cannot reach [rp] (switching needs the first packets on the
     * shared tree); all are if [rp] cannot reach the source's router.
     *
     * @param source edge port the stream enters on.
     * @param rp router acting as rendezvous point; any router of the topology.
     * @param receivers edge ports the stream must leave on; must not contain [source].
     * @param flow the stream, for choosing among equal-cost paths and bundle members.
     * @param sptRouters last-hop routers that switch to the shortest-path tree; see [MulticastPolicy.switchesToSpt].
     * @throws IllegalArgumentException if a port does not exist, is not an edge port, or a receiver is [source].
     * @throws NoSuchElementException if [rp] is not a router of the topology.
     */
    fun sharedTree(
        source: InterfaceRef,
        rp: RouterId,
        receivers: Collection<InterfaceRef>,
        flow: FlowKey,
        sptRouters: Set<RouterId> = emptySet(),
    ): MulticastTree {
        validatePorts(source, receivers)
        topology.router(rp)
        val sourceRouter = source.routerId
        val requested = receivers.toSortedSet(PORT_ORDER)

        // 2a. Source branch: the RP's (S,G) join towards the source.
        val branch = Branches()
        branch.incoming[sourceRouter] = source.interfaceName
        if (!branch.join(rp, sourceRouter, flow)) return MulticastTree(emptyList(), emptySet(), requested.toSet())

        // 1. Shared (*,G) tree towards the RP.
        val shared = Branches()
        shared.incoming[rp] = ""
        val (reachable, unreachable) = requested.partition { shared.join(it, rp, flow) }

        // Every (*,G) join stays in place in PIM, whatever is pruned for this source below.
        val joins = shared.oil.mapValues { (_, out) -> out.toSet() }

        // 2b. Last-hop routers that switch join the shortest-path tree; their receivers leave on it.
        val switched = reachable.filter { it.routerId in sptRouters }.filter { branch.join(it, sourceRouter, flow) }
        switched.forEach { shared.oil.getValue(it.routerId) -= it.interfaceName }
        val onBranch = branch.incoming.keys.toSet()

        // 3. Routers on the source branch prune themselves from the shared tree above them;
        //    shared-tree routers left without outgoing interfaces prune themselves in turn.
        val pending = ArrayDeque(onBranch.filter { it in shared.parent })
        val pruned = HashSet<RouterId>()
        while (pending.isNotEmpty()) {
            val router = pending.removeFirst()
            val (parent, parentInterface) = shared.parent.getValue(router)
            shared.oil.getValue(parent) -= parentInterface
            pruned += parent
            if (shared.oil.getValue(parent).isEmpty() && parent !in onBranch) pending += parent
        }

        // Merge: branch routers take the stream from the source side and inherit their shared-tree outgoing list.
        val incoming = LinkedHashMap<RouterId, String>()
        val oil = LinkedHashMap<RouterId, LinkedHashSet<String>>()
        shared.oil.forEach { (router, out) ->
            if (router !in onBranch && out.isNotEmpty()) {
                incoming[router] = shared.incoming.getValue(router)
                oil[router] = out
            }
        }
        onBranch.forEach { router ->
            incoming[router] = branch.incoming.getValue(router)
            oil[router] = LinkedHashSet(branch.oil[router].orEmpty() + shared.oil[router].orEmpty())
        }

        // 4. Trim the source branch while parts of it carry the stream to nobody.
        var idle = onBranch.filter { it != sourceRouter && oil.getValue(it).isEmpty() }
        while (idle.isNotEmpty()) {
            idle.forEach { router ->
                oil.remove(router)
                incoming.remove(router)
                val (parent, parentInterface) = branch.parent.getValue(router)
                oil.getValue(parent) -= parentInterface
            }
            idle =
                idle.map { branch.parent.getValue(it).first }.distinct().filter {
                    it != sourceRouter && it in oil && oil.getValue(it).isEmpty()
                }
        }
        val belowRp = incoming.keys.filterTo(HashSet()) { it !in onBranch }
        val entries = entries(incoming, oil, belowRp)
        return MulticastTree(entries, reachable.toSet(), unreachable.toSet(), controlState(entries, joins, pruned))
    }

    /**
     * The tree [intent] asks for: [sharedTree] through its rendezvous point, or [sourceTree] without one. On a shared
     * tree the receivers' routers whose [MulticastPolicy.sptThresholds] [bandwidth] exceeds switch to the
     * shortest-path tree.
     *
     * @param intent source port, receivers and tree type.
     * @param flow the stream, for choosing among equal-cost paths and bundle members.
     * @param bandwidth the stream's bandwidth, compared with the SPT thresholds.
     */
    fun tree(
        intent: MulticastIntent,
        flow: FlowKey,
        bandwidth: Bandwidth = Bandwidth.ZERO,
    ): MulticastTree =
        intent.rendezvousPoint?.let { rp ->
            val spt = intent.receivers.map { it.routerId }.filterTo(HashSet()) { policy.switchesToSpt(it, bandwidth) }
            sharedTree(intent.sourcePort, rp, intent.receivers, flow, spt)
        } ?: sourceTree(intent.sourcePort, intent.receivers, flow)

    private fun validatePorts(
        source: InterfaceRef,
        receivers: Collection<InterfaceRef>,
    ) {
        (receivers + source).forEach { port ->
            topology.interfaceAt(port)
            require(topology.linkAt(port) == null) { "$port is connected by a link; sources and receivers must be edge ports" }
        }
        require(source !in receivers) { "Source port $source is also a receiver" }
    }

    /**
     * The shared tree's state besides its forwarding [entries]: (*,G) wherever the receivers' [joins] are not
     * already a (*,G) entry with exactly these interfaces, and (S,G,rpt) prune state on [pruned] routers without an
     * (S,G) entry. In the order of [sk.open.topology.model.Topology.routers].
     */
    private fun controlState(
        entries: List<MulticastForwardingEntry>,
        joins: Map<RouterId, Set<String>>,
        pruned: Set<RouterId>,
    ): List<MulticastControlState> {
        val byRouter = entries.associateBy { it.routerId }
        return topology.routers.flatMap { router ->
            val entry = byRouter[router.id]
            listOfNotNull(
                joins[router.id]
                    ?.takeIf { it.isNotEmpty() && !(entry?.kind == MulticastRouteKind.SHARED && entry.outgoing == it) }
                    ?.let { MulticastControlState(router.id, MulticastRouteKind.SHARED, it) },
                MulticastControlState(router.id, MulticastRouteKind.SOURCE_SPECIFIC)
                    .takeIf { router.id in pruned && entry?.kind != MulticastRouteKind.SOURCE_SPECIFIC },
            )
        }
    }

    private fun entries(
        incoming: Map<RouterId, String>,
        oil: Map<RouterId, Set<String>>,
        shared: Set<RouterId> = emptySet(),
    ): List<MulticastForwardingEntry> =
        topology.routers.mapNotNull { router ->
            val out = oil[router.id]?.takeIf { it.isNotEmpty() } ?: return@mapNotNull null
            val kind = if (router.id in shared) MulticastRouteKind.SHARED else MulticastRouteKind.SOURCE_SPECIFIC
            MulticastForwardingEntry(router.id, incoming.getValue(router.id), out, kind)
        }

    /** Incoming interface, outgoing list and upstream neighbor of the routers joined so far. */
    private inner class Branches {
        val incoming = LinkedHashMap<RouterId, String>()
        val oil = LinkedHashMap<RouterId, LinkedHashSet<String>>()

        /** Upstream router of each joined router and that router's interface towards it. */
        val parent = HashMap<RouterId, Pair<RouterId, String>>()

        fun outgoing(router: RouterId): LinkedHashSet<String> = oil.getOrPut(router, ::LinkedHashSet)

        /** Adds [receiver] below its router, which joins towards [upstream]; `false` (and nothing added) if it cannot. */
        fun join(
            receiver: InterfaceRef,
            upstream: RouterId,
            flow: FlowKey,
        ): Boolean = join(receiver.routerId, upstream, flow).also { if (it) outgoing(receiver.routerId) += receiver.interfaceName }

        /**
         * Joins hop by hop from [router] towards [upstream] until reaching a router already on the tree. Returns
         * `false`, adding nothing, if a router on the way has no path ([rpf] `null`) or the join loops back.
         */
        fun join(
            router: RouterId,
            upstream: RouterId,
            flow: FlowKey,
        ): Boolean {
            val hops = mutableListOf<NextHop>()
            val passed = HashSet<RouterId>()
            var current = router
            while (current !in incoming) {
                if (!passed.add(current)) return false
                val hop = rpf(current, upstream, flow) ?: return false
                hops += hop
                current = hop.neighbor
            }
            hops.forEach { hop ->
                incoming[hop.from] = hop.local.interfaceName
                parent[hop.from] = hop.neighbor to hop.remote.interfaceName
                outgoing(hop.neighbor) += hop.remote.interfaceName
            }
            return true
        }
    }

    /**
     * [router]'s reverse-path hop towards [upstream]: its static RPF route if it has one and a working link to the
     * route's neighbor, else its unicast [Routing.rpf]; `null` if neither gives a hop.
     */
    private fun rpf(
        router: RouterId,
        upstream: RouterId,
        flow: FlowKey,
    ): NextHop? =
        policy.rpfOverride(router, upstream)?.let { routing.hopTo(router, it.neighbor, flow) }
            ?: routing.rpf(router, upstream, flow)

    private companion object {
        val PORT_ORDER = compareBy<InterfaceRef>({ it.routerId }, { it.interfaceName })
    }
}

package sk.open.mnetcast.jungle.simulator.generator.state

import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.routing.FlowKey
import sk.open.mnetcast.jungle.simulator.routing.MulticastTreeBuilder
import sk.open.mnetcast.jungle.simulator.routing.NextHop
import sk.open.mnetcast.jungle.simulator.routing.Routing
import java.util.Random
import kotlin.math.pow

/**
 * Plans multicast trees for generated streams: picks a source and receivers among the unconnected endpoint
 * ports, and builds the tree between them from [routing], so the paths follow link metrics as native
 * multicast would: the shortest-path tree ([MulticastTreeBuilder.sourceTree]), or, with
 * [sharedTreeProbability], the shared tree through a rendezvous point ([MulticastTreeBuilder.sharedTree])
 * picked uniformly among the [Topology.rendezvousPointCandidates] of the source's component.
 *
 * Sources are edge ports of the component's [sourceSites] most central routers with edge ports (the smallest sum
 * of routing distances to the component's other routers, ties by id), like headends near the core; with 0, any
 * edge port. The tree type (and the rendezvous point) is drawn first. Receivers are then chosen inside the source's
 * connected component, preferring receivers that add replication points to that very tree (routers where its paths
 * split; for a shared tree counted on the tree [MulticastTreeBuilder.sharedTree] builds, source branch included)
 * until the replication-point target is met. Among equally good receivers, and once the target is met, edge ports
 * are picked by site weight: each component's edge ports are ranked once by subscribers (largest first, ties at
 * random), with weight `1 / rank^siteAffinity`, so streams share the large sites like channel line-ups.
 *
 * @param topology topology whose routers and physical links bound all generated paths.
 * @param random seeded random source shared with stream-profile sampling.
 * @param routing unicast routing the trees follow; by default over [topology] with default settings.
 * @param sharedTreeProbability chance that a stream whose component has a rendezvous point candidate uses a
 * shared tree. No random draw is made for components without candidates.
 * @param sourceSites routers per component whose edge ports send streams; 0 = every router with edge ports.
 * @param siteAffinity exponent of the site weights; 0 = uniform choice (no random draw is made for the ranking).
 */
internal class MulticastTreePlanner(
    private val topology: Topology,
    private val random: Random,
    private val routing: Routing = Routing(topology),
    private val sharedTreeProbability: Double = 0.0,
    private val sourceSites: Int = 0,
    private val siteAffinity: Double = 0.0,
) {
    private val treeBuilder = MulticastTreeBuilder(routing)
    private val componentByRouter: Map<String, Int> = componentsOf(routing)
    private val candidatesByComponent: Map<Int, List<String>> =
        topology.rendezvousPointCandidates.groupBy { componentByRouter.getValue(it) }
    private val endpointPorts: List<InterfaceRef> =
        topology.routers.flatMap { router ->
            router.interfaces
                .filter { topology.isEndpointPort(InterfaceRef(router.id, it.name)) }
                .map { InterfaceRef(router.id, it.name) }
        }

    /**
     * Creates one tree: source-rooted, or shared through a sampled rendezvous point.
     *
     * The selected endpoint count approaches the larger of the sampled subscriber target and one
     * more than the sampled replication-point target. At least two receivers are chosen, which
     * guarantees a branching router even when both targets are small.
     *
     * @param subscriberTarget sampled number of receiver ports, at least one.
     * @param replicationTarget sampled number of replication points, at least one.
     * @param flow the stream, for choosing among equal-cost paths and bundle members.
     * @throws IllegalArgumentException if no connected component has a free source and two free receivers.
     */
    fun plan(
        subscriberTarget: Int,
        replicationTarget: Int,
        flow: FlowKey,
    ): MulticastTreePlan {
        require(subscriberTarget >= 1) { "Subscriber target must be positive" }
        require(replicationTarget >= 1) { "Replication-point target must be positive" }

        val source = selectSource()
        val root = source.routerId
        val rootComponent = componentByRouter.getValue(root)
        val upstream = RpfParents(root, flow)
        val availableReceivers = availableReceivers(source, rootComponent)
        val receiverCount = receiverCount(subscriberTarget, replicationTarget, availableReceivers.size)
        val rendezvousPoint = sampleRendezvousPoint(rootComponent)
        // A shared tree branches where it really would, source branch included: count on the tree itself.
        val branches: (List<InterfaceRef>) -> Int =
            if (rendezvousPoint == null) {
                { replicationPointCount(it, upstream) }
            } else {
                { treeBuilder.sharedTree(source, rendezvousPoint, it, flow).replicationPoints.size }
            }
        val receivers = selectReceivers(availableReceivers, receiverCount, replicationTarget, branches)
        val tree =
            rendezvousPoint?.let { treeBuilder.sharedTree(source, it, receivers, flow) }
                ?: treeBuilder.sourceTree(source, receivers, flow)
        check(tree.unreachable.isEmpty()) { "Receivers ${tree.unreachable} cannot be reached from $source" }

        return MulticastTreePlan(source, receivers, tree.entries, rendezvousPoint, tree.controlState)
    }

    private fun sampleRendezvousPoint(component: Int): String? {
        val candidates = candidatesByComponent[component].orEmpty()
        if (candidates.isEmpty() || random.nextDouble() >= sharedTreeProbability) return null
        return candidates[random.nextInt(candidates.size)]
    }

    /** Edge ports streams may be sent from: on the source sites of components that can host a stream. */
    private val sourceCandidates: List<InterfaceRef> by lazy {
        val endpointCountsByComponent = endpointPorts.groupingBy { componentByRouter.getValue(it.routerId) }.eachCount()
        val hosting =
            endpointPorts.filter {
                endpointCountsByComponent.getValue(componentByRouter.getValue(it.routerId)) >= MINIMUM_ENDPOINT_PORT_COUNT
            }
        if (sourceSites == 0) return@lazy hosting
        val sites =
            hosting
                .map { it.routerId }
                .distinct()
                .groupBy { componentByRouter.getValue(it) }
                .values
                .flatMap { routers ->
                    val component = componentByRouter.getValue(routers.first())
                    val members = componentByRouter.filterValues { it == component }.keys
                    routers
                        .sortedWith(compareBy({ router -> members.sumOf { routing.distance(router, it) ?: 0L } }, { it }))
                        .take(sourceSites)
                }.toSet()
        hosting.filter { it.routerId in sites }
    }

    private fun selectSource(): InterfaceRef {
        require(sourceCandidates.isNotEmpty()) {
            "Cannot generate multicast stream: a connected component must have at least one source port and two receiver ports " +
                "(three unconnected endpoint ports total)"
        }

        return sourceCandidates[random.nextInt(sourceCandidates.size)]
    }

    private fun availableReceivers(
        source: InterfaceRef,
        rootComponent: Int,
    ): List<InterfaceRef> = endpointPorts.filter { it != source && componentByRouter.getValue(it.routerId) == rootComponent }

    private fun receiverCount(
        subscriberTarget: Int,
        replicationTarget: Int,
        availableReceiverCount: Int,
    ): Int {
        val requestedReceiverCount =
            maxOf(
                subscriberTarget.toLong(),
                replicationTarget.toLong() + 1L,
                2L,
            )
        return minOf(requestedReceiverCount, availableReceiverCount.toLong()).toInt()
    }

    private fun selectReceivers(
        available: List<InterfaceRef>,
        receiverCount: Int,
        replicationTarget: Int,
        branches: (List<InterfaceRef>) -> Int,
    ): List<InterfaceRef> {
        val candidates = shuffled(available).toMutableList()
        val selected = mutableListOf<InterfaceRef>()
        while (selected.size < receiverCount) {
            if (branches(selected) >= replicationTarget) {
                selected += candidates.removeAt(pick(candidates.indices.toList(), candidates))
            } else {
                val scores =
                    candidates.mapIndexed { index, candidate ->
                        index to branches(selected + candidate)
                    }
                val bestScore = scores.maxOf { it.second }
                val bestIndices = scores.filter { it.second == bestScore }.map { it.first }
                selected += candidates.removeAt(pick(bestIndices, candidates))
            }
        }
        return selected
    }

    /** One of [indices] into [candidates]: uniformly, or by [siteWeight] with a [siteAffinity]. */
    private fun pick(
        indices: List<Int>,
        candidates: List<InterfaceRef>,
    ): Int {
        if (siteAffinity == 0.0) return indices[random.nextInt(indices.size)]
        val total = indices.sumOf { siteWeight.getValue(candidates[it]) }
        var draw = random.nextDouble() * total
        for (index in indices) {
            draw -= siteWeight.getValue(candidates[index])
            if (draw < 0.0) return index
        }
        return indices.last()
    }

    /**
     * Weight `1 / rank^siteAffinity` of every edge port, ranked within its component by subscribers (largest first),
     * ties at random.
     */
    private val siteWeight: Map<InterfaceRef, Double> by lazy {
        endpointPorts
            .groupBy { componentByRouter.getValue(it.routerId) }
            .values
            .flatMap { ports ->
                shuffled(ports)
                    .sortedByDescending { topology.interfaceAt(it).subscribers }
                    .mapIndexed { rank, port -> port to 1.0 / (rank + 1.0).pow(siteAffinity) }
            }.toMap()
    }

    /** Routers where the source tree to [receivers] would branch: those with at least two outgoing interfaces. */
    private fun replicationPointCount(
        receivers: List<InterfaceRef>,
        upstream: RpfParents,
    ): Int {
        val outgoingByRouter = mutableMapOf<String, MutableSet<String>>()
        receivers.forEach { receiver ->
            outgoingByRouter.getOrPut(receiver.routerId, ::mutableSetOf).add(receiver.interfaceName)
            var current = receiver.routerId
            while (current != upstream.root) {
                val hop = upstream.of(current)
                outgoingByRouter.getOrPut(hop.neighbor, ::mutableSetOf).add(hop.remote.interfaceName)
                current = hop.neighbor
            }
        }
        return outgoingByRouter.values.count { it.size >= 2 }
    }

    /** RPF next hops of the routers towards [root] for [flow], looked up once per router. */
    private inner class RpfParents(
        val root: String,
        private val flow: FlowKey,
    ) {
        private val cache = HashMap<String, NextHop>()

        fun of(router: String) = cache.getOrPut(router) { requireNotNull(routing.rpf(router, root, flow)) { "$router cannot reach $root" } }
    }

    private fun <T> shuffled(values: List<T>): List<T> {
        val result = values.toMutableList()
        for (index in result.lastIndex downTo 1) {
            val swapIndex = random.nextInt(index + 1)
            val value = result[index]
            result[index] = result[swapIndex]
            result[swapIndex] = value
        }
        return result
    }
}

/** A stream needs a source and at least two receivers. */
private const val MINIMUM_ENDPOINT_PORT_COUNT = 3

/** Connected components of [routing]'s working adjacencies: a component number for every router. */
internal fun componentsOf(routing: Routing): Map<String, Int> {
    val componentByRouter = mutableMapOf<String, Int>()
    var component = 0
    routing.topology.routers.forEach { router ->
        if (router.id !in componentByRouter) {
            val pending = ArrayDeque<String>()
            pending.addLast(router.id)
            componentByRouter[router.id] = component
            while (pending.isNotEmpty()) {
                val current = pending.removeFirst()
                routing.adjacencies[current].orEmpty().forEach { adjacency ->
                    if (componentByRouter.putIfAbsent(adjacency.to, component) == null) pending.addLast(adjacency.to)
                }
            }
            component++
        }
    }
    return componentByRouter
}

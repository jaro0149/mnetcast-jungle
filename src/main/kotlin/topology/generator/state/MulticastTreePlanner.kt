package sk.open.topology.generator.state

import sk.open.topology.model.InterfaceRef
import sk.open.topology.model.Link
import sk.open.topology.model.Topology
import sk.open.topology.runtime.MulticastForwardingEntry
import java.util.Random

/**
 * Plans valid connected multicast trees from topology links and unconnected endpoint ports.
 *
 * One randomized breadth-first spanning tree is used per stream. Selected receiver ports add leaves
 * to that tree; they never create synthetic links or forwarding state outside their component.
 *
 * @param topology topology whose routers and physical links bound all generated paths.
 * @param random seeded random source shared with stream-profile sampling.
 */
internal class MulticastTreePlanner(
    private val topology: Topology,
    private val random: Random,
) {
    private val adjacency: Map<String, List<Arc>> = buildAdjacency()
    private val componentByRouter: Map<String, Int> = findComponents()
    private val endpointPorts: List<InterfaceRef> =
        topology.routers.flatMap { router ->
            router.interfaces
                .filter { topology.linkAt(InterfaceRef(router.id, it.name)) == null }
                .map { InterfaceRef(router.id, it.name) }
        }

    /**
     * Creates one source-rooted forwarding tree.
     *
     * The selected endpoint count approaches the larger of the sampled subscriber target and one
     * more than the sampled replication-point target. At least two receivers are chosen, which
     * guarantees a branching router even when both targets are small.
     *
     * @param subscriberTarget sampled number of receiver ports, at least one.
     * @param replicationTarget sampled number of replication points, at least one.
     * @throws IllegalArgumentException if no connected component has a free source and two free receivers.
     */
    fun plan(
        subscriberTarget: Int,
        replicationTarget: Int,
    ): MulticastTreePlan {
        require(subscriberTarget >= NetworkStateGeneratorSettings.MINIMUM_TARGET_COUNT) { "Subscriber target must be positive" }
        require(replicationTarget >= NetworkStateGeneratorSettings.MINIMUM_TARGET_COUNT) { "Replication-point target must be positive" }

        val source = selectSource()
        val root = source.routerId
        val rootComponent = componentByRouter.getValue(root)
        val spanningParentLinks = spanningTree(root)
        val availableReceivers = availableReceivers(source, rootComponent)
        val receiverCount = receiverCount(subscriberTarget, replicationTarget, availableReceivers.size)
        val receivers = selectReceivers(availableReceivers, receiverCount, replicationTarget, root, spanningParentLinks)
        val forwarding = buildForwarding(source, receivers, root, spanningParentLinks)

        return MulticastTreePlan(source, receivers, forwarding)
    }

    private fun selectSource(): InterfaceRef {
        val endpointCountsByComponent = endpointPorts.groupingBy { componentByRouter.getValue(it.routerId) }.eachCount()
        val sourceCandidates =
            endpointPorts.filter {
                endpointCountsByComponent.getValue(componentByRouter.getValue(it.routerId)) >=
                    NetworkStateGeneratorSettings.MINIMUM_ENDPOINT_PORT_COUNT
            }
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
                replicationTarget.toLong() + NetworkStateGeneratorSettings.EXTRA_RECEIVER_PER_REPLICATION_POINT,
                NetworkStateGeneratorSettings.MINIMUM_RECEIVER_COUNT.toLong(),
            )
        return minOf(requestedReceiverCount, availableReceiverCount.toLong()).toInt()
    }

    private fun buildForwarding(
        source: InterfaceRef,
        receivers: List<InterfaceRef>,
        root: String,
        spanningParentLinks: Map<String, Link>,
    ): List<MulticastForwardingEntry> {
        val incomingByRouter = linkedMapOf(root to source.interfaceName)
        val outgoingByRouter = linkedMapOf<String, LinkedHashSet<String>>()
        receivers.forEach { receiver ->
            outgoingByRouter.getOrPut(receiver.routerId, ::linkedSetOf).add(receiver.interfaceName)
            var current = receiver.routerId
            while (current != root) {
                val parentLink = spanningParentLinks.getValue(current)
                val currentRef = parentLink.endpointOn(current)
                val parentRef = parentLink.otherEnd(currentRef)
                outgoingByRouter.getOrPut(parentRef.routerId, ::linkedSetOf).add(parentRef.interfaceName)
                incomingByRouter.putIfAbsent(current, currentRef.interfaceName)
                current = parentRef.routerId
            }
        }

        val forwarding =
            topology.routers.mapNotNull { router ->
                val outgoing = outgoingByRouter[router.id] ?: return@mapNotNull null
                MulticastForwardingEntry(router.id, incomingByRouter.getValue(router.id), outgoing)
            }
        return forwarding
    }

    private fun selectReceivers(
        available: List<InterfaceRef>,
        receiverCount: Int,
        replicationTarget: Int,
        root: String,
        parentLinks: Map<String, Link>,
    ): List<InterfaceRef> {
        val candidates = shuffled(available).toMutableList()
        val selected = mutableListOf<InterfaceRef>()
        while (selected.size < receiverCount) {
            if (replicationPointCount(root, selected, parentLinks) >= replicationTarget) {
                selected += candidates.removeAt(random.nextInt(candidates.size))
            } else {
                val scores =
                    candidates.mapIndexed { index, candidate ->
                        index to replicationPointCount(root, selected + candidate, parentLinks)
                    }
                val bestScore = scores.maxOf { it.second }
                val bestIndices = scores.filter { it.second == bestScore }.map { it.first }
                selected += candidates.removeAt(bestIndices[random.nextInt(bestIndices.size)])
            }
        }
        return selected
    }

    private fun replicationPointCount(
        root: String,
        receivers: List<InterfaceRef>,
        parentLinks: Map<String, Link>,
    ): Int {
        val outgoingByRouter = mutableMapOf<String, MutableSet<String>>()
        receivers.forEach { receiver ->
            outgoingByRouter.getOrPut(receiver.routerId, ::mutableSetOf).add(receiver.interfaceName)
            var current = receiver.routerId
            while (current != root) {
                val parentLink = parentLinks.getValue(current)
                val currentRef = parentLink.endpointOn(current)
                val parentRef = parentLink.otherEnd(currentRef)
                outgoingByRouter.getOrPut(parentRef.routerId, ::mutableSetOf).add(parentRef.interfaceName)
                current = parentRef.routerId
            }
        }
        return outgoingByRouter.values.count { it.size >= NetworkStateGeneratorSettings.MINIMUM_REPLICATION_BRANCH_FANOUT }
    }

    private fun buildAdjacency(): Map<String, List<Arc>> {
        val mutable = topology.routers.associate { it.id to mutableListOf<Arc>() }
        topology.links.forEach { link ->
            mutable.getValue(link.a.routerId).add(Arc(link.b.routerId, link))
            mutable.getValue(link.b.routerId).add(Arc(link.a.routerId, link))
        }
        return mutable.mapValues { (_, arcs) -> arcs.sortedBy { it.link.id } }
    }

    private fun findComponents(): Map<String, Int> {
        val componentByRouter = mutableMapOf<String, Int>()
        var component = 0
        topology.routers.forEach { router ->
            if (router.id !in componentByRouter) {
                val pending = ArrayDeque<String>()
                pending.addLast(router.id)
                componentByRouter[router.id] = component
                while (pending.isNotEmpty()) {
                    val current = pending.removeFirst()
                    adjacency.getValue(current).forEach { arc ->
                        if (componentByRouter.putIfAbsent(arc.neighbor, component) == null) pending.addLast(arc.neighbor)
                    }
                }
                component++
            }
        }
        return componentByRouter
    }

    private fun spanningTree(root: String): Map<String, Link> {
        val parentLinks = linkedMapOf<String, Link>()
        val visited = mutableSetOf(root)
        val pending = ArrayDeque<String>()
        pending.addLast(root)
        while (pending.isNotEmpty()) {
            val current = pending.removeFirst()
            shuffled(adjacency.getValue(current)).forEach { arc ->
                if (visited.add(arc.neighbor)) {
                    parentLinks[arc.neighbor] = arc.link
                    pending.addLast(arc.neighbor)
                }
            }
        }
        return parentLinks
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

    private data class Arc(
        val neighbor: String,
        val link: Link,
    )

    private fun Link.endpointOn(routerId: String): InterfaceRef =
        when (routerId) {
            a.routerId -> a
            b.routerId -> b
            else -> error("Link $id does not connect router $routerId")
        }
}

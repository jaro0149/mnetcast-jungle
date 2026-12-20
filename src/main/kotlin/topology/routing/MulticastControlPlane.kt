package sk.open.topology.routing

import sk.open.topology.model.InterfaceRef
import sk.open.topology.model.RouterId
import sk.open.topology.runtime.InterfaceLoad
import sk.open.topology.runtime.MulticastIntent
import sk.open.topology.runtime.MulticastStream
import sk.open.topology.runtime.NetworkState
import sk.open.topology.runtime.StreamDelivery
import sk.open.topology.runtime.UnicastTrafficMatrix
import sk.open.topology.runtime.delivery
import sk.open.topology.units.Bandwidth

/**
 * Keeps the forwarding trees of a [NetworkState] in line with the streams' [MulticastStream.intent]s, the
 * way PIM does in a network: every action changes a stream's intent and rebuilds its tree from [routing].
 * This is the action interface for moving replication: in a native multicast tree the replication points
 * follow from the rendezvous point, the tree type and the receivers.
 *
 * | Action                     | Network equivalent                                       |
 * |----------------------------|----------------------------------------------------------|
 * | [moveRendezvousPoint]      | new RP for the group; receivers re-join through it      |
 * | [useSourceTree]            | switch to the shortest-path tree (or SSM)                |
 * | [join] / [leave]           | IGMP/MLD join or leave on a receiver port                |
 * | [rebuild] / [rebuildAll]   | re-convergence, e.g. with a [Routing] that has failed links |
 * | [rerouteBackground]        | unicast background follows the routes and the multicast  |
 *
 * States are immutable: each action returns a new [NetworkState] in which only the affected stream changed,
 * and, if the state has a [NetworkState.backgroundMatrix], the background was re-routed ([rerouteBackground]):
 * background yields to multicast, so moving a tree moves the background it squeezes. Without a matrix the
 * background loads are kept as they are. Receivers that the new tree cannot reach stay in the intent and are
 * reported by [MulticastStream.unreachedReceivers] and [sk.open.topology.runtime.endToEndDelay].
 *
 * Rendezvous points must be [rendezvousPointCandidates]; other routers, and candidates that failed
 * ([Routing.failedRouters]), are refused. When a stream's rendezvous point has failed, rebuilding it re-maps
 * the group to another live candidate ([fallbackRendezvousPoint]), as PIM's bootstrap router does; without
 * one the stream falls back to its source tree. [validateRpf] finds forwarding state that no longer matches
 * [routing], e.g. a state built before a failure and not rebuilt. Multicast state limits
 * ([sk.open.topology.model.MulticastReplication.maxRoutes] and `maxOutgoingInterfaces`) are not enforced
 * here: an action may overfill a router's tables, which [NetworkState.multicastStateOverflows] and
 * [sk.open.topology.runtime.endToEndDelay] then report, so that an agent sees the cost of its choice.
 *
 * Example: move the RP of "tv-1" and evaluate.
 * ```
 * val control = MulticastControlPlane(Routing(topology))
 * val moved = control.moveRendezvousPoint(state, "tv-1", "core-2")
 * moved.endToEndDelay(topology, "tv-1")
 * moved.stream("tv-1").replicationPoints
 * ```
 *
 * @property routing unicast routing the trees follow; its topology must be the one of the states.
 */
class MulticastControlPlane(
    val routing: Routing,
) {
    private val treeBuilder = MulticastTreeBuilder(routing)

    /**
     * The tree [stream]'s intent asks for under [routing].
     *
     * @throws IllegalArgumentException if the stream has no [MulticastStream.intent], or its rendezvous point
     * is not one of [rendezvousPointCandidates].
     */
    fun treeOf(stream: MulticastStream): MulticastTree {
        val intent = requireNotNull(stream.intent) { "Stream ${stream.id} has no intent; its tree cannot be rebuilt" }
        intent.rendezvousPoint?.let { rp ->
            require(routing.topology.router(rp).rendezvousPointCandidate) { "Stream ${stream.id}: $rp is not a rendezvous point candidate" }
            require(!routing.isFailed(rp)) { "Stream ${stream.id}: rendezvous point $rp has failed" }
        }
        return treeBuilder.tree(intent, FlowKey.of(stream))
    }

    /**
     * Routers a stream's rendezvous point can be moved to: the topology's
     * [sk.open.topology.model.Topology.rendezvousPointCandidates] that have not failed.
     */
    val rendezvousPointCandidates: List<RouterId>
        get() = routing.topology.rendezvousPointCandidates.filterNot(routing::isFailed)

    /**
     * The rendezvous point [stream]'s group is re-mapped to when its own has failed: among the live
     * [rendezvousPointCandidates] that can reach the source's router, the one with the highest hash of group and
     * candidate (as PIM's bootstrap-router hash: groups spread over the candidates, and a group moves only when
     * its own candidate goes away). `null` if there is none; the stream then uses its source tree.
     */
    fun fallbackRendezvousPoint(stream: MulticastStream): RouterId? {
        val source = stream.intent?.sourcePort?.routerId ?: return null
        return rendezvousPointCandidates
            .filter { routing.isReachable(it, source) }
            .maxByOrNull { candidate -> rendezvousHash(stream.group, candidate) }
    }

    /**
     * [stream] with its forwarding rebuilt from its intent. If the intent's rendezvous point has failed, the intent
     * first moves to the [fallbackRendezvousPoint].
     */
    fun rebuild(stream: MulticastStream): MulticastStream {
        val intent = stream.intent
        val live =
            if (intent?.rendezvousPoint?.let(routing::isFailed) == true) {
                stream.copy(intent = intent.copy(rendezvousPoint = fallbackRendezvousPoint(stream)))
            } else {
                stream
            }
        val tree = treeOf(live)
        return live.copy(forwarding = tree.entries, controlState = tree.controlState)
    }

    /** [state] with the tree of stream [streamId] rebuilt from its intent. */
    fun rebuild(
        state: NetworkState,
        streamId: String,
    ): NetworkState = update(state, streamId) { rebuild(it) }

    /**
     * [state] after the network converged on [routing]: every stream that has an intent rebuilt (streams without
     * one are kept) and the background re-routed. Use after failing or repairing links or routers:
     * ```
     * val failed = MulticastControlPlane(Routing(topology, failedLinks = setOf("core1-core2"))).rebuildAll(state)
     * val noCore = MulticastControlPlane(Routing(topology, failedRouters = setOf("core1"))).rebuildAll(state)
     * ```
     * Streams whose rendezvous point failed are re-mapped ([rebuild]); receivers on failed routers stay in the
     * intents and are reported as not reached.
     */
    fun rebuildAll(state: NetworkState): NetworkState {
        checkTopology(state)
        return rerouteBackground(state.copy(streams = state.streams.map { if (it.intent == null) it else rebuild(it) }))
    }

    /**
     * [state] with its background re-routed: [NetworkState.backgroundMatrix] routed over [routing] next to the
     * state's multicast ([route]), each interface's [InterfaceLoad] changed with [InterfaceLoad.withBackground]
     * (keeping its queue mix and packet size). Demands whose destination became unreachable are not sent, and
     * demands get only the capacity multicast leaves, so the background never overloads an interface; multicast
     * can. The other actions call this themselves. Returns [state] unchanged if it has no matrix.
     *
     * The capacity multicast leaves is computed from the multicast that actually arrives ([NetworkState.delivery]):
     * multicast dropped upstream leaves room behind it. Since the background can change what multicast loses,
     * routing and delivery are alternated until the background stays the same (at most 10 rounds). Without
     * multicast losses that takes one extra delivery computation.
     */
    fun rerouteBackground(state: NetworkState): NetworkState {
        checkTopology(state)
        val matrix = state.backgroundMatrix ?: return state
        var current = routeBackground(state, matrix, StreamDelivery.OFFERED)
        repeat(MAX_BACKGROUND_ROUNDS) {
            val next = routeBackground(state, matrix, current.delivery(routing.topology), evaluated = current)
            if (next.interfaceLoads == current.interfaceLoads) return current
            current = next
        }
        return current
    }

    /**
     * [state] with [matrix] routed around the multicast [delivery] lets through. [evaluated], a state with the same
     * streams, is where the result's evaluation starts from ([NetworkState.withInterfaceLoads]).
     */
    private fun routeBackground(
        state: NetworkState,
        matrix: UnicastTrafficMatrix,
        delivery: StreamDelivery,
        evaluated: NetworkState = state,
    ): NetworkState {
        val refs = routing.topology.routers.flatMap { router -> router.interfaces.map { router.ref(it.name) } }
        val routed =
            routing.route(
                matrix,
                multicastEgress = refs.associateWith { state.multicastEgress(it, delivery) },
                multicastIngress = refs.associateWith { state.multicastIngress(it, delivery) },
            )
        val loads = LinkedHashMap(state.interfaceLoads)
        routed.egress.forEach { (ref, egress) ->
            val ingress = routed.ingress.getValue(ref)
            val load = loads[ref]
            if (load != null || egress > Bandwidth.ZERO || ingress > Bandwidth.ZERO) {
                loads[ref] =
                    (load ?: InterfaceLoad()).withBackground(
                        egress,
                        ingress,
                        fromFabric = routed.egressFromFabric[ref] ?: Bandwidth.ZERO,
                        toFabric = routed.ingressToFabric[ref] ?: Bandwidth.ZERO,
                    )
            }
        }
        return evaluated.withInterfaceLoads(loads)
    }

    /** [state] with stream [streamId] given [intent] and its tree rebuilt. */
    fun apply(
        state: NetworkState,
        streamId: String,
        intent: MulticastIntent,
    ): NetworkState = update(state, streamId) { rebuild(it.copy(intent = intent)) }

    /**
     * [state] with stream [streamId] moved to the shared tree through [rendezvousPoint].
     *
     * @throws IllegalArgumentException if [rendezvousPoint] is not one of the live [rendezvousPointCandidates].
     */
    fun moveRendezvousPoint(
        state: NetworkState,
        streamId: String,
        rendezvousPoint: RouterId,
    ): NetworkState {
        require(!routing.isFailed(rendezvousPoint)) { "Stream $streamId: rendezvous point $rendezvousPoint has failed" }
        return change(state, streamId) { it.copy(rendezvousPoint = rendezvousPoint) }
    }

    /** [state] with stream [streamId] on its shortest-path tree from the source (no rendezvous point). */
    fun useSourceTree(
        state: NetworkState,
        streamId: String,
    ): NetworkState = change(state, streamId) { it.copy(rendezvousPoint = null) }

    /** [state] with [receiver] joined to stream [streamId], watched by [viewers] there ([MulticastIntent.viewers]). */
    fun join(
        state: NetworkState,
        streamId: String,
        receiver: InterfaceRef,
        viewers: Int = 1,
    ): NetworkState = change(state, streamId) { it.join(receiver, viewers) }

    /** [state] with [receiver] removed from stream [streamId]. */
    fun leave(
        state: NetworkState,
        streamId: String,
        receiver: InterfaceRef,
    ): NetworkState = change(state, streamId) { it.leave(receiver) }

    private fun change(
        state: NetworkState,
        streamId: String,
        transform: (MulticastIntent) -> MulticastIntent,
    ): NetworkState =
        update(state, streamId) { stream ->
            val intent = requireNotNull(stream.intent) { "Stream ${stream.id} has no intent; its tree cannot be rebuilt" }
            rebuild(stream.copy(intent = transform(intent)))
        }

    private fun update(
        state: NetworkState,
        streamId: String,
        transform: (MulticastStream) -> MulticastStream,
    ): NetworkState {
        checkTopology(state)
        return rerouteBackground(state.withStream(transform(state.stream(streamId))))
    }

    private fun checkTopology(state: NetworkState) =
        require(state.topologyName == routing.topology.name) {
            "State of topology '${state.topologyName}' does not belong to '${routing.topology.name}'"
        }
}

/** Most rounds of [MulticastControlPlane.rerouteBackground] alternating routing and delivery. */
private const val MAX_BACKGROUND_ROUNDS = 10

/** Stable hash of [group] and [candidate], scrambled so that neighbouring names do not hash alike. */
private fun rendezvousHash(
    group: String,
    candidate: RouterId,
): Int {
    var h = "$group|$candidate".hashCode() * -0x61c88647
    h = h xor (h ushr 16)
    return h
}

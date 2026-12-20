package sk.open.topology.routing

import sk.open.topology.model.InterfaceRef
import sk.open.topology.model.RouterId
import sk.open.topology.runtime.InterfaceLoad
import sk.open.topology.runtime.MulticastIntent
import sk.open.topology.runtime.MulticastPolicy
import sk.open.topology.runtime.MulticastStream
import sk.open.topology.runtime.NetworkState
import sk.open.topology.runtime.RpfOverride
import sk.open.topology.runtime.StreamDelivery
import sk.open.topology.runtime.UnicastTrafficMatrix
import sk.open.topology.runtime.delivery
import sk.open.topology.runtime.multicastLoads
import sk.open.topology.units.Bandwidth
import kotlin.math.abs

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
 * | [setRpfOverride] / [removeRpfOverride] | static RPF route (`ip mroute`) on a router   |
 * | [setSptThreshold]          | SPT switchover threshold of a last-hop router (`ip pim spt-threshold`) |
 * | [applyPolicy]              | a whole new multicast configuration ([MulticastPolicy])  |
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
 * Trees are built with the state's [NetworkState.multicastPolicy]: its static RPF routes and SPT thresholds apply
 * to every action, and the policy actions rebuild the streams whose trees they can change.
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
 * @property exact `true` to make every resulting state a function of its content alone, for reproducible rewards:
 * states are returned [NetworkState.withoutHistory], and the background is re-routed from the offered multicast
 * until it repeats exactly. Slower; by default the evaluation and the re-routing start where the previous state
 * settled, and agree with the exact result within the fixed point's tolerance (1e-6 of each rate).
 */
class MulticastControlPlane(
    val routing: Routing,
    val exact: Boolean = false,
) {
    private val treeBuilder = MulticastTreeBuilder(routing)

    private fun builderFor(policy: MulticastPolicy) = if (policy.isEmpty) treeBuilder else MulticastTreeBuilder(routing, policy)

    /**
     * The tree [stream]'s intent asks for under [routing] and [policy].
     *
     * @throws IllegalArgumentException if the stream has no [MulticastStream.intent], or its rendezvous point
     * is not one of [rendezvousPointCandidates].
     */
    fun treeOf(
        stream: MulticastStream,
        policy: MulticastPolicy = MulticastPolicy.NONE,
    ): MulticastTree {
        val intent = requireNotNull(stream.intent) { "Stream ${stream.id} has no intent; its tree cannot be rebuilt" }
        intent.rendezvousPoint?.let { rp ->
            require(routing.topology.router(rp).rendezvousPointCandidate) { "Stream ${stream.id}: $rp is not a rendezvous point candidate" }
            require(!routing.isFailed(rp)) { "Stream ${stream.id}: rendezvous point $rp has failed" }
        }
        return builderFor(policy).tree(intent, FlowKey.of(stream), stream.bandwidth)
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
     * [stream] with its forwarding rebuilt from its intent under [policy]. If the intent's rendezvous point has
     * failed, the intent first moves to the [fallbackRendezvousPoint].
     */
    fun rebuild(
        stream: MulticastStream,
        policy: MulticastPolicy = MulticastPolicy.NONE,
    ): MulticastStream {
        val intent = stream.intent
        val live =
            if (intent?.rendezvousPoint?.let(routing::isFailed) == true) {
                stream.copy(intent = intent.copy(rendezvousPoint = fallbackRendezvousPoint(stream)))
            } else {
                stream
            }
        val tree = treeOf(live, policy)
        return live.copy(forwarding = tree.entries, controlState = tree.controlState)
    }

    /** [state] with the tree of stream [streamId] rebuilt from its intent. */
    fun rebuild(
        state: NetworkState,
        streamId: String,
    ): NetworkState = update(state, streamId) { rebuild(it, state.multicastPolicy) }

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
        return rerouteBackground(
            state.copy(streams = state.streams.map { if (it.intent == null) it else rebuild(it, state.multicastPolicy) }),
        )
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
     * routing and delivery are alternated until the background stays the same within 1e-6 of each interface's
     * speed (at most 10 rounds). The first pass routes around the delivery [state]'s predecessor settled on (the
     * offered load for a fresh state), so after one action a single extra delivery computation usually suffices.
     * With [exact], the first pass routes around the offered load and the passes go on until the background
     * repeats exactly.
     */
    fun rerouteBackground(state: NetworkState): NetworkState {
        checkTopology(state)
        val start = if (exact) state.withoutHistory() else state
        val matrix = start.backgroundMatrix ?: return start
        var current = routeBackground(start, matrix, start.startingDelivery(routing.topology))
        repeat(MAX_BACKGROUND_ROUNDS) {
            val next = routeBackground(start, matrix, current.delivery(routing.topology), evaluated = current)
            val settled =
                if (exact) {
                    next.interfaceLoads == current.interfaceLoads
                } else {
                    sameBackground(
                        next.interfaceLoads,
                        current.interfaceLoads,
                    )
                }
            if (settled) return finished(current)
            current = next
        }
        return finished(current)
    }

    /** [state] as an action returns it: [NetworkState.withoutHistory] if [exact]. */
    private fun finished(state: NetworkState) = if (exact) state.withoutHistory() else state

    /**
     * `true` if every interface's background in [a] and [b] (egress and ingress, and the parts crossing the fabric)
     * differs by at most [BACKGROUND_TOLERANCE] of the interface's speed: further passes would only move rounding.
     */
    private fun sameBackground(
        a: Map<InterfaceRef, InterfaceLoad>,
        b: Map<InterfaceRef, InterfaceLoad>,
    ): Boolean =
        (a.keys + b.keys).all { ref ->
            val x = a[ref] ?: InterfaceLoad()
            val y = b[ref] ?: InterfaceLoad()
            val limit =
                routing.topology
                    .interfaceAt(ref)
                    .speed.bitsPerSecond * BACKGROUND_TOLERANCE

            fun close(
                p: Bandwidth?,
                q: Bandwidth?,
            ) = abs((p?.bitsPerSecond ?: 0L) - (q?.bitsPerSecond ?: 0L)) <= limit
            close(x.backgroundTraffic, y.backgroundTraffic) && close(x.ingressBackgroundTraffic, y.ingressBackgroundTraffic) &&
                close(x.backgroundFromFabric, y.backgroundFromFabric) && close(x.ingressBackgroundToFabric, y.ingressBackgroundToFabric)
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
        val multicast = state.multicastLoads(routing.topology, delivery)
        val refs = routing.topology.routers.flatMap { router -> router.interfaces.map { router.ref(it.name) } }
        val routed =
            routing.route(
                matrix,
                multicastEgress = refs.associateWith(multicast::egress),
                multicastIngress = refs.associateWith(multicast::ingress),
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
    ): NetworkState = update(state, streamId) { rebuild(it.copy(intent = intent), state.multicastPolicy) }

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
            rebuild(stream.copy(intent = transform(intent)), state.multicastPolicy)
        }

    /**
     * [state] with [policy] as its [NetworkState.multicastPolicy], every stream with an intent rebuilt under it and
     * the background re-routed. Only streams whose forwarding changes are replaced, so the evaluation starts from
     * where [state]'s left off for the others.
     *
     * @throws IllegalArgumentException if an override names an unknown router or one without a link to its neighbor.
     */
    fun applyPolicy(
        state: NetworkState,
        policy: MulticastPolicy,
    ): NetworkState {
        checkTopology(state)
        policy.problemsIn(routing.topology).let { require(it.isEmpty()) { "Multicast policy does not fit the topology: $it" } }
        var next = state.withMulticastPolicy(policy)
        state.streams.filter { it.intent != null }.forEach { stream ->
            val rebuilt = rebuild(stream, policy)
            if (rebuilt != stream) next = next.withStream(rebuilt)
        }
        return rerouteBackground(next)
    }

    /**
     * [state] with the static RPF route [override] configured (replacing one of the same router and upstream), and
     * the streams it affects rebuilt ([applyPolicy]).
     */
    fun setRpfOverride(
        state: NetworkState,
        override: RpfOverride,
    ): NetworkState = applyPolicy(state, state.multicastPolicy.withRpfOverride(override))

    /** [state] without [router]'s static RPF route towards [upstream], the streams it affected rebuilt. */
    fun removeRpfOverride(
        state: NetworkState,
        router: RouterId,
        upstream: RouterId,
    ): NetworkState = applyPolicy(state, state.multicastPolicy.withoutRpfOverride(router, upstream))

    /**
     * [state] with [router]'s SPT switchover threshold set to [threshold] (`null` = never switch,
     * [Bandwidth.ZERO] = switch every stream), the streams it affects rebuilt.
     */
    fun setSptThreshold(
        state: NetworkState,
        router: RouterId,
        threshold: Bandwidth?,
    ): NetworkState = applyPolicy(state, state.multicastPolicy.withSptThreshold(router, threshold))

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

/**
 * Background moves below this share of an interface's speed end [MulticastControlPlane.rerouteBackground]'s
 * alternation: 10 kbps on a 10G port, like the delivery's tolerance.
 */
private const val BACKGROUND_TOLERANCE = 1e-6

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

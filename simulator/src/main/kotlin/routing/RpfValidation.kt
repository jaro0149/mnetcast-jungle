package sk.open.mnetcast.jungle.simulator.routing

import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.runtime.MulticastForwardingEntry
import sk.open.mnetcast.jungle.simulator.runtime.MulticastPolicy
import sk.open.mnetcast.jungle.simulator.runtime.MulticastStream
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState

/** Why a stream's forwarding entry does not match what its routing would install; see [RpfMismatch]. */
enum class RpfMismatchKind {
    /** The router holding the entry has failed: everything it should forward is lost. */
    ROUTER_FAILED,

    /** The link the entry expects the stream on is down (failed, or its far router failed): nothing arrives. */
    UPSTREAM_DOWN,

    /**
     * The link the entry expects the stream on is down, but its MoFRR standby link works: the router has switched to
     * the standby copy and the stream still flows if that copy's path does.
     */
    SWITCHED_TO_STANDBY,

    /** The router accepts the stream on another interface than its RPF lookup gives (a stale route). */
    WRONG_INTERFACE,

    /** The router forwards the stream although the converged tree does not pass it. */
    NOT_ON_TREE,

    /** The converged tree passes the router, but it has no entry for the stream. */
    MISSING_STATE,

    /** Same incoming interface, but the router sends the stream out of other interfaces than the converged tree. */
    OUTGOING_DIFFERS,

    /** Same incoming and outgoing interfaces, but another MoFRR standby interface (or none) than the converged tree. */
    STANDBY_DIFFERS,
}

/**
 * A forwarding entry of a stream that differs from the tree the network would converge to under a [Routing]
 * ([MulticastControlPlane.validateRpf]).
 *
 * [RpfMismatchKind.ROUTER_FAILED] and [RpfMismatchKind.UPSTREAM_DOWN] lose traffic now; the other kinds mean
 * the state is stale: the stream may still flow, but not as the network would route it, and PIM would rebuild
 * it ([MulticastControlPlane.rebuild]). [RpfMismatchKind.SWITCHED_TO_STANDBY] is a router MoFRR kept fed.
 *
 * @property streamId [MulticastStream.id].
 * @property routerId router of the entry.
 * @property kind what differs.
 * @property incoming the entry's incoming interface; `null` for [RpfMismatchKind.MISSING_STATE].
 * @property expectedIncoming the incoming interface of the converged tree; `null` if that tree does not pass the
 * router.
 * @property affectedReceivers receiver ports below the router: on the stream's actual tree, or for
 * [RpfMismatchKind.MISSING_STATE] on the converged tree.
 */
data class RpfMismatch(
    val streamId: String,
    val routerId: RouterId,
    val kind: RpfMismatchKind,
    val incoming: String?,
    val expectedIncoming: String?,
    val affectedReceivers: Set<InterfaceRef>,
)

/**
 * Compares every stream's forwarding entries with the tree [MulticastControlPlane.rebuild] would install under its
 * routing, i.e. the state the network converges to. For a stream with a [MulticastStream.intent] that is the
 * intent's tree (with a failed rendezvous point re-mapped), under the state's [NetworkState.multicastPolicy]; for one
 * without, the source tree from its single
 * entry point's edge port to the receiver ports it reaches now. Streams without an intent whose source cannot be
 * told (no or several entry points, or entering on a linked port) are skipped.
 *
 * Per router, the first matching kind is reported: [RpfMismatchKind.ROUTER_FAILED], [RpfMismatchKind.UPSTREAM_DOWN]
 * (or [RpfMismatchKind.SWITCHED_TO_STANDBY] if the entry's standby link works), [RpfMismatchKind.NOT_ON_TREE],
 * [RpfMismatchKind.WRONG_INTERFACE], [RpfMismatchKind.OUTGOING_DIFFERS], [RpfMismatchKind.STANDBY_DIFFERS]; and
 * [RpfMismatchKind.MISSING_STATE] for routers of the converged tree without an entry. Results are in the order of
 * [NetworkState.streams], then [sk.open.mnetcast.jungle.simulator.model.Topology.routers].
 *
 * Example: a state built before a link failure.
 * ```
 * val control = MulticastControlPlane(Routing(topology, failedLinks = setOf("core1-core2")))
 * control.validateRpf(state).filter { it.kind == RpfMismatchKind.UPSTREAM_DOWN }   // streams cut off now
 * control.validateRpf(control.rebuildAll(state))                                   // empty
 * ```
 */
fun MulticastControlPlane.validateRpf(state: NetworkState): List<RpfMismatch> =
    state.streams.flatMap { stream -> validateRpf(stream, state.multicastPolicy) }

private fun MulticastControlPlane.validateRpf(
    stream: MulticastStream,
    policy: MulticastPolicy,
): List<RpfMismatch> {
    val topology = routing.topology
    val expected = expectedForwarding(stream, policy) ?: return emptyList()
    val actualByRouter = stream.forwarding.associateBy { it.routerId }
    val expectedByRouter = expected.associateBy { it.routerId }
    return topology.routers.mapNotNull { router ->
        val actual = actualByRouter[router.id]
        val wanted = expectedByRouter[router.id]
        val kind =
            when {
                actual == null && wanted == null -> {
                    return@mapNotNull null
                }

                actual == null -> {
                    RpfMismatchKind.MISSING_STATE
                }

                routing.isFailed(router.id) -> {
                    RpfMismatchKind.ROUTER_FAILED
                }

                topology.linkAt(actual.incomingRef)?.let(routing::isDown) == true -> {
                    val standby = actual.standbyRef?.let(topology::linkAt)
                    if (standby != null && !routing.isDown(standby)) RpfMismatchKind.SWITCHED_TO_STANDBY else RpfMismatchKind.UPSTREAM_DOWN
                }

                wanted == null -> {
                    RpfMismatchKind.NOT_ON_TREE
                }

                wanted.incoming != actual.incoming -> {
                    RpfMismatchKind.WRONG_INTERFACE
                }

                wanted.outgoing != actual.outgoing -> {
                    RpfMismatchKind.OUTGOING_DIFFERS
                }

                wanted.standby != actual.standby -> {
                    RpfMismatchKind.STANDBY_DIFFERS
                }

                else -> {
                    return@mapNotNull null
                }
            }
        val receivers = receiversBelow(router.id, if (actual == null) expected else stream.forwarding)
        RpfMismatch(stream.id, router.id, kind, actual?.incoming, wanted?.incoming, receivers)
    }
}

/** The converged forwarding of [stream]; `null` if it cannot be told (see [validateRpf]). */
private fun MulticastControlPlane.expectedForwarding(
    stream: MulticastStream,
    policy: MulticastPolicy,
): List<MulticastForwardingEntry>? {
    if (stream.intent != null) return rebuild(stream, policy).forwarding
    val topology = routing.topology
    val source = stream.entryPoints(topology).singleOrNull()?.incomingRef ?: return null
    if (topology.linkAt(source) != null) return null
    val receivers = stream.receiverPorts(topology) - source
    return MulticastTreeBuilder(routing, policy).sourceTree(source, receivers, FlowKey.of(stream)).entries
}

/** Receiver ports reached from [routerId] by following [entries] downstream. */
private fun MulticastControlPlane.receiversBelow(
    routerId: RouterId,
    entries: List<MulticastForwardingEntry>,
): Set<InterfaceRef> {
    val topology = routing.topology
    val byRouter = entries.associateBy { it.routerId }
    val receivers = LinkedHashSet<InterfaceRef>()
    val visited = HashSet<RouterId>()
    val pending = ArrayDeque(listOf(routerId))
    while (pending.isNotEmpty()) {
        val router = pending.removeFirst()
        if (!visited.add(router)) continue
        byRouter[router]?.outgoingRefs?.forEach { out ->
            val link = topology.linkAt(out)
            if (link == null) receivers += out else pending += link.otherEnd(out).routerId
        }
    }
    return receivers
}

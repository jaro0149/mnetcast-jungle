package sk.open.mnetcast.jungle.simulator.env

import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.MoveRendezvousPoint
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.NoOp
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.RemoveRpfOverride
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.RouterAction
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.SetBidirectional
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.SetMofrr
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.SetRpfOverride
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.SetSptThreshold
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.StreamAction
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.UseSourceTree
import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane
import sk.open.mnetcast.jungle.simulator.routing.MulticastTree
import sk.open.mnetcast.jungle.simulator.runtime.FindingCode
import sk.open.mnetcast.jungle.simulator.runtime.MulticastIntent
import sk.open.mnetcast.jungle.simulator.runtime.MulticastPolicy
import sk.open.mnetcast.jungle.simulator.runtime.MulticastStream
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.runtime.QosFinding
import sk.open.mnetcast.jungle.simulator.runtime.endToEndDelays
import sk.open.mnetcast.jungle.simulator.runtime.routesAt
import java.util.concurrent.ConcurrentHashMap

/** Why [ActionMasker] masks an action. */
enum class MaskReason {
    /** The state has no stream of the action's id. */
    UNKNOWN_STREAM,

    /** The topology has no router of the id the action names. */
    UNKNOWN_ROUTER,

    /** The stream has no [MulticastStream.intent]: its tree cannot be rebuilt. */
    NO_INTENT,

    /** The action asks for what is already the case. */
    NO_CHANGE,

    /** A router the action names has failed. */
    ROUTER_FAILED,

    /** The rendezvous point is not a candidate ([sk.open.mnetcast.jungle.simulator.model.Router.rendezvousPointCandidate]). */
    NOT_A_CANDIDATE,

    /** The rendezvous point cannot reach the stream's source. */
    SOURCE_UNREACHABLE,

    /** A bidirectional tree needs a rendezvous point, and the stream has none. */
    NO_RENDEZVOUS_POINT,

    /** The static RPF route's router has no working link to its neighbor, so the route would be ignored. */
    NO_WORKING_LINK,

    /** With overrides behind loss only: no stream looks for the route's upstream over an overloaded link into the router. */
    NOT_BEHIND_LOSS,

    /** With lookahead, or a static RPF route with overrides behind loss only: a router action that changes no tree. */
    NO_EFFECT,

    /** With lookahead, or a static RPF route with overrides behind loss only: the new trees reach fewer receivers (an RPF loop, or no path). */
    RECEIVERS_LOST,

    /** With lookahead, or a static RPF route with overrides behind loss only: a router's multicast state tables overflow that did not before. */
    STATE_TABLE_OVERFLOW,
}

/**
 * Tells which actions make sense in a state: the action masks of section 8 of the gap analysis, which keep hard
 * violations out of the policy's choice instead of penalising them.
 *
 * Always masked: actions on unknown streams or streams without an intent, actions that change nothing, rendezvous
 * points that are not live candidates or cannot reach the source, bidirectional trees without a rendezvous point,
 * actions naming failed routers, and static RPF routes over a link that does not work.
 *
 * With [lookahead], each remaining action's trees are also built (without evaluating anything) and the action is
 * masked if it leaves receivers unreached that were reached (an RPF loop), overflows a router's state tables that
 * fitted, or, for a router action, changes no tree. Building the trees costs about one tree per affected stream: a
 * stream action builds one, a router action only the trees of the streams with state on that router that the
 * setting reaches:
 * - static RPF routes: the streams whose source router or rendezvous point is the route's upstream;
 * - MoFRR on: the unidirectional trees the router forwards with an upstream router (none if it has a single
 *   neighbor); MoFRR off: the trees the router has a standby path on. MoFRR leaves the primary trees as they are,
 *   so only the standby paths are built, on primary trees built once per state;
 * - SPT thresholds: the unidirectional shared trees with receivers on the router whose switchover decision
 *   ([MulticastPolicy.switchesToSpt]) the new threshold flips for the stream's bandwidth.
 *
 * With [overridesBehindLoss], a static RPF route may be set only where it can relieve an overloaded link: on the router
 * the link leads to, and towards the source router or rendezvous point of a stream that loses packets on that link
 * because its queue, its buffer or the port behind it is overloaded. The few static RPF routes left, and the removal of
 * existing ones, are checked as with [lookahead], because many of them make an RPF loop; other actions are not. The
 * state is evaluated for this, once, and the evaluation is shared with its observation and reward.
 *
 * @property control the control plane the actions are carried out with; its routing's failures count.
 * @property lookahead build the trees of every action to mask the harmful ones.
 * @property overridesBehindLoss allow static RPF routes only directly behind overloaded links, and check them for loops.
 */
class ActionMasker(
    val control: MulticastControlPlane,
    val lookahead: Boolean = false,
    val overridesBehindLoss: Boolean = false,
) {
    private val routing = control.routing
    private val topology = routing.topology
    private val candidates: Set<RouterId> = control.rendezvousPointCandidates.toSet()

    /** `mask[i]` is `true` if `space[i]` is allowed in [state]. */
    fun mask(
        state: NetworkState,
        space: ActionSpace,
    ): BooleanArray = BooleanArray(space.size) { reason(state, space[it]) == null }

    /** Why [action] is masked in [state]; `null` if it is allowed. */
    fun reason(
        state: NetworkState,
        action: EnvironmentAction,
    ): MaskReason? =
        when (action) {
            NoOp -> null
            is StreamAction -> streamReason(state, action)
            is RouterAction -> routerReason(state, action)
        }

    private fun streamReason(
        state: NetworkState,
        action: StreamAction,
    ): MaskReason? {
        val stream = runCatching { state.stream(action.streamId) }.getOrNull() ?: return MaskReason.UNKNOWN_STREAM
        val intent = stream.intent ?: return MaskReason.NO_INTENT
        val changed: MulticastIntent =
            when (action) {
                is UseSourceTree -> {
                    if (intent.rendezvousPoint == null) return MaskReason.NO_CHANGE
                    intent.copy(rendezvousPoint = null, bidirectional = false)
                }

                is MoveRendezvousPoint -> {
                    val rp = action.rendezvousPoint
                    if (rp == intent.rendezvousPoint) return MaskReason.NO_CHANGE
                    if (routing.isFailed(rp)) return MaskReason.ROUTER_FAILED
                    if (rp !in candidates) return MaskReason.NOT_A_CANDIDATE
                    if (!routing.isReachable(rp, intent.sourcePort.routerId)) return MaskReason.SOURCE_UNREACHABLE
                    intent.copy(rendezvousPoint = rp)
                }

                is SetBidirectional -> {
                    if (intent.bidirectional == action.enabled) return MaskReason.NO_CHANGE
                    if (action.enabled && intent.rendezvousPoint == null) return MaskReason.NO_RENDEZVOUS_POINT
                    intent.copy(bidirectional = action.enabled)
                }
            }
        if (!lookahead) return null
        return outcome(state, listOf(stream), listOf(control.rebuild(stream.copy(intent = changed), state.multicastPolicy)), false)
    }

    private fun routerReason(
        state: NetworkState,
        action: RouterAction,
    ): MaskReason? {
        if (topology.routerOrNull(action.router) == null) return MaskReason.UNKNOWN_ROUTER
        if (routing.isFailed(action.router)) return MaskReason.ROUTER_FAILED
        val policy = state.multicastPolicy
        val upstream: RouterId?
        val changed: MulticastPolicy =
            when (action) {
                is SetMofrr -> {
                    if ((action.router in policy.mofrr) == action.enabled) return MaskReason.NO_CHANGE
                    upstream = null
                    policy.withMofrr(action.router, action.enabled)
                }

                is SetSptThreshold -> {
                    if (policy.sptThresholds[action.router] == action.threshold) return MaskReason.NO_CHANGE
                    upstream = null
                    policy.withSptThreshold(action.router, action.threshold)
                }

                is SetRpfOverride -> {
                    val o = action.override
                    if (policy.rpfOverride(o.router, o.upstream) == o) return MaskReason.NO_CHANGE
                    if (topology.routerOrNull(o.neighbor) == null ||
                        topology.routerOrNull(o.upstream) == null
                    ) {
                        return MaskReason.UNKNOWN_ROUTER
                    }
                    if (routing.isFailed(o.neighbor) || routing.isFailed(o.upstream)) return MaskReason.ROUTER_FAILED
                    if (routing.adjacencies[o.router].orEmpty().none { it.to == o.neighbor }) return MaskReason.NO_WORKING_LINK
                    if (overridesBehindLoss && o.upstream !in memo(state).upstreamsBehindLoss[o.router].orEmpty()) {
                        return MaskReason.NOT_BEHIND_LOSS
                    }
                    upstream = o.upstream
                    policy.withRpfOverride(o)
                }

                is RemoveRpfOverride -> {
                    if (policy.rpfOverride(action.router, action.upstream) == null) return MaskReason.NO_CHANGE
                    upstream = action.upstream
                    policy.withoutRpfOverride(action.router, action.upstream)
                }
            }
        val changesOverride = action is SetRpfOverride || action is RemoveRpfOverride
        if (!lookahead && !(overridesBehindLoss && changesOverride)) return null
        // Only routers holding state for a stream make RPF lookups, switch to the SPT or protect it, so only those
        // streams can change; of them, only the ones the setting reaches are rebuilt.
        if (action is SetMofrr && action.enabled && routing.adjacencies[action.router]
                .orEmpty()
                .map { it.to }
                .distinct()
                .size < 2
        ) {
            return MaskReason.NO_EFFECT
        }
        val affected =
            state.streamsWithStateAt(action.router).filter { stream ->
                val intent = stream.intent ?: return@filter false
                when (action) {
                    is SetMofrr -> {
                        mofrrReaches(stream, intent, action)
                    }

                    is SetSptThreshold -> {
                        sptReaches(intent, action.router) &&
                            policy.switchesToSpt(action.router, stream.bandwidth) != changed.switchesToSpt(action.router, stream.bandwidth)
                    }

                    is SetRpfOverride, is RemoveRpfOverride -> {
                        intent.sourcePort.routerId == upstream || intent.rendezvousPoint == upstream
                    }
                }
            }
        val rebuilt =
            if (action is SetMofrr) {
                // MoFRR leaves the primary trees as they are: only their standby paths are built again.
                affected.map { stream ->
                    if (stream.intent?.rendezvousPoint?.let(routing::isFailed) == true) {
                        control.rebuild(stream, changed)
                    } else {
                        control.protect(stream, primary(state, stream), changed)
                    }
                }
            } else {
                affected.map { control.rebuild(it, changed) }
            }
        return outcome(state, affected, rebuilt, true)
    }

    /**
     * Whether MoFRR on [action]'s router can change [stream]'s tree: only unidirectional trees are protected, and
     * only on routers with an upstream router on the tree. Turning it off changes only trees the router has a
     * standby path on; a router without one leaves the other routers' standby paths as they are.
     */
    private fun mofrrReaches(
        stream: MulticastStream,
        intent: MulticastIntent,
        action: SetMofrr,
    ): Boolean {
        if (intent.bidirectional) return false
        val entry = stream.entryAt(action.router) ?: return false
        return if (action.enabled) topology.linkAt(entry.incomingRef) != null else entry.standby != null
    }

    /** Whether an SPT threshold on [router] can apply to a stream of [intent]: a unidirectional shared tree with receivers there. */
    private fun sptReaches(
        intent: MulticastIntent,
        router: RouterId,
    ): Boolean = intent.rendezvousPoint != null && !intent.bidirectional && intent.receivers.any { it.routerId == router }

    /** The lookahead verdict on replacing [before] with [after] in [state]. */
    private fun outcome(
        state: NetworkState,
        before: List<MulticastStream>,
        after: List<MulticastStream>,
        maskIfUnchanged: Boolean,
    ): MaskReason? {
        val changed =
            before.indices.filter {
                before[it].forwarding != after[it].forwarding ||
                    before[it].controlState != after[it].controlState ||
                    before[it].intent != after[it].intent
            }
        if (changed.isEmpty()) return if (maskIfUnchanged) MaskReason.NO_EFFECT else null
        val memo = memo(state)
        val lost =
            changed.sumOf {
                after[it].unreachedReceivers(topology).size -
                    memo.unreached.getOrPut(before[it].id) { before[it].unreachedReceivers(topology).size }
            }
        if (lost > 0) return MaskReason.RECEIVERS_LOST
        // Routes the new trees hold per router: on the routers of their entries and control state, and on the
        // rendezvous points (which keep state without a copy). The new streams can add at most these to a router's
        // table; only near the limit is the table rebuilt.
        val added = LinkedHashMap<RouterId, IntArray>()
        changed.forEach { i ->
            val stream = after[i]
            val routers = LinkedHashSet<RouterId>()
            stream.forwarding.mapTo(routers) { it.routerId }
            stream.controlState.mapTo(routers) { it.routerId }
            stream.intent?.rendezvousPoint?.let(routers::add)
            routers.forEach { router ->
                val routes = stream.routesAt(router)
                val sum = added.getOrPut(router) { IntArray(2) }
                sum[0] += routes.size
                sum[1] += routes.sumOf { it.second.size }
            }
        }
        val atRisk =
            added
                .filter { (router, sum) ->
                    val old = memo.tables.getOrPut(router) { tableSize(state, router) }
                    val limits = topology.router(router).hardware.replication
                    old.routes <= limits.maxRoutes &&
                        old.outgoing <= limits.maxOutgoingInterfaces &&
                        (old.routes + sum[0] > limits.maxRoutes || old.outgoing + sum[1] > limits.maxOutgoingInterfaces)
                }.keys
        if (atRisk.isEmpty()) return null
        var next = state
        changed.forEach { next = next.withStream(after[it]) }
        return MaskReason.STATE_TABLE_OVERFLOW.takeIf {
            atRisk.any { router ->
                val size = tableSize(next, router)
                val limits = topology.router(router).hardware.replication
                size.routes > limits.maxRoutes || size.outgoing > limits.maxOutgoingInterfaces
            }
        }
    }

    /** What the lookahead computed about the state last asked about: route-table sizes, unreached receivers and primary trees. */
    @Volatile
    private var memo: Memo? = null

    private fun memo(state: NetworkState): Memo = memo?.takeIf { it.state === state } ?: Memo(state).also { memo = it }

    /** [stream]'s tree in [state] without MoFRR, built once per state for all MoFRR actions. */
    private fun primary(
        state: NetworkState,
        stream: MulticastStream,
    ): MulticastTree {
        val memo = memo(state)
        return memo.primaries.getOrPut(stream.id) { control.treeOf(stream, memo.withoutMofrr) }
    }

    private inner class Memo(
        val state: NetworkState,
    ) {
        val tables = ConcurrentHashMap<RouterId, TableSize>()
        val unreached = ConcurrentHashMap<String, Int>()
        val primaries = ConcurrentHashMap<String, MulticastTree>()
        val withoutMofrr: MulticastPolicy = state.multicastPolicy.copy(mofrr = emptySet())

        /**
         * Per router that an overloaded link leads to, the source routers and rendezvous points of the streams that lose
         * packets on that link.
         */
        val upstreamsBehindLoss: Map<RouterId, Set<RouterId>> by lazy {
            val upstreams = HashMap<RouterId, MutableSet<RouterId>>()
            state.streams.zip(state.endToEndDelays(topology)).forEach { (stream, report) ->
                val intent = stream.intent ?: return@forEach
                report.findings.forEach { finding ->
                    val behind = routerBehind(finding) ?: return@forEach
                    val of = upstreams.getOrPut(behind) { HashSet() }
                    of += intent.sourcePort.routerId
                    intent.rendezvousPoint?.let(of::add)
                }
            }
            upstreams
        }
    }

    /**
     * The router immediately downstream of the overloaded link in [finding]. Queue and buffer overload findings are
     * at the sending port, so the router at the link's other end is returned; ingress overload findings are already
     * at the receiving port, so its router is returned. Returns `null` for other findings or if the port has no link.
     */
    private fun routerBehind(finding: QosFinding): RouterId? {
        val link = topology.linkAt(finding.at) ?: return null
        return when (finding.code) {
            FindingCode.QUEUE_OVERLOAD, FindingCode.BUFFER_OVERFLOW -> link.otherEnd(finding.at).routerId
            FindingCode.INGRESS_OVERLOAD -> finding.at.routerId
            else -> null
        }
    }

    private fun tableSize(
        state: NetworkState,
        router: RouterId,
    ): TableSize {
        val table = state.multicastRouteTable(router)
        return TableSize(table.size, table.sumOf { it.outgoing.size })
    }

    private data class TableSize(
        val routes: Int,
        val outgoing: Int,
    )
}

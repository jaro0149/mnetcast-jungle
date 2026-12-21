package sk.open.topology.env

import sk.open.topology.env.EnvironmentAction.MoveRendezvousPoint
import sk.open.topology.env.EnvironmentAction.NoOp
import sk.open.topology.env.EnvironmentAction.RemoveRpfOverride
import sk.open.topology.env.EnvironmentAction.RouterAction
import sk.open.topology.env.EnvironmentAction.SetBidirectional
import sk.open.topology.env.EnvironmentAction.SetMofrr
import sk.open.topology.env.EnvironmentAction.SetRpfOverride
import sk.open.topology.env.EnvironmentAction.SetSptThreshold
import sk.open.topology.env.EnvironmentAction.StreamAction
import sk.open.topology.env.EnvironmentAction.UseSourceTree
import sk.open.topology.model.RouterId
import sk.open.topology.routing.MulticastControlPlane
import sk.open.topology.runtime.MulticastIntent
import sk.open.topology.runtime.MulticastPolicy
import sk.open.topology.runtime.MulticastStream
import sk.open.topology.runtime.NetworkState
import sk.open.topology.runtime.routesAt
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

    /** The rendezvous point is not a candidate ([sk.open.topology.model.Router.rendezvousPointCandidate]). */
    NOT_A_CANDIDATE,

    /** The rendezvous point cannot reach the stream's source. */
    SOURCE_UNREACHABLE,

    /** A bidirectional tree needs a rendezvous point, and the stream has none. */
    NO_RENDEZVOUS_POINT,

    /** The static RPF route's router has no working link to its neighbor, so the route would be ignored. */
    NO_WORKING_LINK,

    /** With lookahead: a router action that changes no tree. */
    NO_EFFECT,

    /** With lookahead: the new trees reach fewer receivers (an RPF loop, or no path). */
    RECEIVERS_LOST,

    /** With lookahead: a router's multicast state tables overflow that did not before. */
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
 * stream action builds one, a router action the trees of the streams with state on that router (towards the
 * override's upstream, for static RPF routes).
 *
 * @property control the control plane the actions are carried out with; its routing's failures count.
 * @property lookahead build the trees of every action to mask the harmful ones.
 */
class ActionMasker(
    val control: MulticastControlPlane,
    val lookahead: Boolean = false,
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
                    upstream = o.upstream
                    policy.withRpfOverride(o)
                }

                is RemoveRpfOverride -> {
                    if (policy.rpfOverride(action.router, action.upstream) == null) return MaskReason.NO_CHANGE
                    upstream = action.upstream
                    policy.withoutRpfOverride(action.router, action.upstream)
                }
            }
        if (!lookahead) return null
        // Only routers holding state for a stream make RPF lookups for it, so only those streams can change.
        val affected =
            state.streamsWithStateAt(action.router).filter { stream ->
                val intent = stream.intent ?: return@filter false
                upstream == null || intent.sourcePort.routerId == upstream || intent.rendezvousPoint == upstream
            }
        return outcome(state, affected, affected.map { control.rebuild(it, changed) }, true)
    }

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
        val lost = changed.sumOf { after[it].unreachedReceivers(topology).size - before[it].unreachedReceivers(topology).size }
        if (lost > 0) return MaskReason.RECEIVERS_LOST
        // Routers whose tables can grow: on the new trees, and the rendezvous points (which keep state without a copy).
        val touched = LinkedHashSet<RouterId>()
        changed.forEach { i ->
            after[i].forwarding.mapTo(touched) { it.routerId }
            after[i].controlState.mapTo(touched) { it.routerId }
            after[i].intent?.rendezvousPoint?.let(touched::add)
        }
        val sizes = tableSizes(state)
        // The new streams can add at most their own routes to a router's table: only near the limit is it rebuilt.
        val atRisk =
            touched.filter { router ->
                val old = sizes.getOrPut(router) { tableSize(state, router) }
                val limits = topology.router(router).hardware.replication
                val added = changed.map { after[it].routesAt(router) }
                old.routes <= limits.maxRoutes &&
                    old.outgoing <= limits.maxOutgoingInterfaces &&
                    (
                        old.routes + added.sumOf { it.size } > limits.maxRoutes ||
                            old.outgoing + added.sumOf { routes -> routes.sumOf { it.second.size } } > limits.maxOutgoingInterfaces
                    )
            }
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

    /** Route-table sizes of a state's routers, computed as the lookahead needs them. */
    @Volatile
    private var tables: Pair<NetworkState, ConcurrentHashMap<RouterId, TableSize>>? = null

    private fun tableSizes(state: NetworkState): ConcurrentHashMap<RouterId, TableSize> =
        tables?.takeIf { it.first === state }?.second ?: ConcurrentHashMap<RouterId, TableSize>().also { tables = state to it }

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

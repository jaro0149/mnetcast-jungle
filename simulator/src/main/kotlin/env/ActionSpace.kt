package sk.open.mnetcast.jungle.simulator.env

import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.MoveRendezvousPoint
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.NoOp
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.RemoveRpfOverride
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.SetBidirectional
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.SetMofrr
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.SetRpfOverride
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.SetSptThreshold
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.UseSourceTree
import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.runtime.RpfOverride
import sk.open.mnetcast.jungle.simulator.units.Bandwidth

/**
 * Which levers an [ActionSpace] offers.
 *
 * @property noOp include [EnvironmentAction.NoOp] (index 0).
 * @property treeActions per stream: [UseSourceTree] and a [MoveRendezvousPoint] to every RP candidate.
 * @property bidirectional per stream: [SetBidirectional] on and off (needs [treeActions] to be useful).
 * @property mofrr per router: [SetMofrr] on and off.
 * @property sptThresholds the thresholds a last-hop router (one with endpoint ports) can be set to with
 * [SetSptThreshold]; `null` = never switch, [Bandwidth.ZERO] = switch every stream. Empty: no SPT actions.
 * @property rpfOverrides per router, upstream and adjacent neighbor: [SetRpfOverride]; per router and upstream:
 * [RemoveRpfOverride]. Upstreams are the routers of the streams' sources and the RP candidates, the only routers
 * an RPF lookup is made towards.
 */
data class ActionSpaceSettings(
    val noOp: Boolean = true,
    val treeActions: Boolean = true,
    val bidirectional: Boolean = true,
    val mofrr: Boolean = true,
    val sptThresholds: List<Bandwidth?> = listOf(null, Bandwidth.ZERO),
    val rpfOverrides: Boolean = true,
)

/**
 * A fixed, numbered set of [EnvironmentAction]s for a discrete policy: the same index means the same action in every
 * state of one topology and stream set. Which of them make sense in a given state is what [ActionMasker] tells.
 *
 * Order: [NoOp]; per stream (in [NetworkState.streams] order) [UseSourceTree], [MoveRendezvousPoint] per candidate
 * (in [Topology.rendezvousPointCandidates] order), [SetBidirectional] on, off; per router (in [Topology.routers]
 * order) [SetMofrr] on, off; per last-hop router one [SetSptThreshold] per threshold; per router and upstream
 * [RemoveRpfOverride], then [SetRpfOverride] per neighbor.
 *
 * Example:
 * ```
 * val space = ActionSpace.of(topology, state)
 * val mask = ActionMasker(control).mask(state, space)
 * val action = space[index]             // index chosen by the policy among mask[i] == true
 * ```
 */
class ActionSpace(
    val actions: List<EnvironmentAction>,
) {
    private val indexOf: Map<EnvironmentAction, Int> = actions.withIndex().associate { (i, a) -> a to i }

    init {
        require(indexOf.size == actions.size) { "Actions must be distinct" }
    }

    /** Number of actions. */
    val size: Int get() = actions.size

    /** The action numbered [index]. */
    operator fun get(index: Int): EnvironmentAction = actions[index]

    /** The number of [action]; -1 if it is not in the space. */
    fun indexOf(action: EnvironmentAction): Int = indexOf[action] ?: -1

    companion object {
        /**
         * The action space of [state]'s streams on [topology] with the levers [settings] chooses. Streams without an
         * intent get their actions too (always masked), so that the numbering follows the stream list.
         */
        fun of(
            topology: Topology,
            state: NetworkState,
            settings: ActionSpaceSettings = ActionSpaceSettings(),
        ): ActionSpace {
            val candidates = topology.rendezvousPointCandidates
            val actions = ArrayList<EnvironmentAction>()
            if (settings.noOp) actions += NoOp
            state.streams.forEach { stream ->
                if (settings.treeActions) {
                    actions += UseSourceTree(stream.id)
                    candidates.mapTo(actions) { MoveRendezvousPoint(stream.id, it) }
                }
                if (settings.bidirectional) {
                    actions += SetBidirectional(stream.id, true)
                    actions += SetBidirectional(stream.id, false)
                }
            }
            if (settings.mofrr) {
                topology.routers.forEach {
                    actions += SetMofrr(it.id, true)
                    actions += SetMofrr(it.id, false)
                }
            }
            if (settings.sptThresholds.isNotEmpty()) {
                topology.routers
                    .filter { router -> router.interfaces.any { topology.isEndpointPort(router.ref(it.name)) } }
                    .forEach { router -> settings.sptThresholds.distinct().mapTo(actions) { SetSptThreshold(router.id, it) } }
            }
            if (settings.rpfOverrides) {
                val upstreams = upstreams(topology, state)
                val neighbors = neighbors(topology)
                topology.routers.forEach { router ->
                    upstreams.filter { it != router.id }.forEach { upstream ->
                        actions += RemoveRpfOverride(router.id, upstream)
                        neighbors[router.id].orEmpty().mapTo(actions) { SetRpfOverride(RpfOverride(router.id, upstream, it)) }
                    }
                }
            }
            return ActionSpace(actions)
        }

        /** Routers an RPF lookup can be made towards: the streams' source routers, then the RP candidates. */
        private fun upstreams(
            topology: Topology,
            state: NetworkState,
        ): List<RouterId> =
            (state.streams.mapNotNull { it.intent?.sourcePort?.routerId } + topology.rendezvousPointCandidates)
                .distinct()

        /** Adjacent routers of every router, sorted. */
        private fun neighbors(topology: Topology): Map<RouterId, List<RouterId>> {
            val adjacent = HashMap<RouterId, MutableSet<RouterId>>()
            topology.links.forEach { link ->
                if (link.a.routerId != link.b.routerId) {
                    adjacent.getOrPut(link.a.routerId) { sortedSetOf() } += link.b.routerId
                    adjacent.getOrPut(link.b.routerId) { sortedSetOf() } += link.a.routerId
                }
            }
            return adjacent.mapValues { it.value.toList() }
        }
    }
}

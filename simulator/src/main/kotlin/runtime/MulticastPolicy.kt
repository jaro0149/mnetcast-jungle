package sk.open.mnetcast.jungle.simulator.runtime

import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.units.Bandwidth

/**
 * A static RPF route (`ip mroute`): router [router] looks up the reverse path towards [upstream] (a source's
 * router, or a rendezvous point) through its neighbor [neighbor] instead of its unicast routing. Joins and the
 * stream then take that hop; from [neighbor] on, its own lookup (or override) continues. This moves branch points
 * without touching unicast routing.
 *
 * Like a static route, the override applies only while [router] has a working link to [neighbor]; otherwise the
 * unicast lookup is used. An override that sends a join back to a router it already passed makes an RPF loop:
 * the receivers behind it are not reached ([sk.open.mnetcast.jungle.simulator.routing.MulticastTree.unreachable]).
 *
 * @property router router the static route is configured on.
 * @property upstream router the lookup is for: matched against the source's router of a shortest-path tree or
 * source branch, and against the rendezvous point of a shared tree.
 * @property neighbor adjacent router to send joins to and accept the stream from; not [router].
 */
data class RpfOverride(
    val router: RouterId,
    val upstream: RouterId,
    val neighbor: RouterId,
) {
    init {
        require(router.isNotBlank() && upstream.isNotBlank() && neighbor.isNotBlank()) { "RPF override routers must not be blank" }
        require(router != upstream) { "RPF override on $router towards itself" }
        require(neighbor != router) { "RPF override on $router: the neighbor must be another router" }
    }
}

/**
 * Multicast routing configuration of the routers that an agent can change, next to the streams' intents
 * ([MulticastIntent]): what PIM routers are configured with rather than what receivers ask for.
 *
 * Example:
 * ```
 * MulticastPolicy(
 *     rpfOverrides = listOf(RpfOverride(router = "edge3", upstream = "headend", neighbor = "agg2")),
 *     sptThresholds = mapOf("edge1" to Bandwidth.ZERO, "edge2" to 20.mbps),
 *     mofrr = setOf("edge1"),
 * )
 * ```
 *
 * @property rpfOverrides static RPF routes; at most one per router and upstream.
 * @property sptThresholds SPT switchover threshold of each last-hop router (`ip pim spt-threshold`): a router with
 * receivers of a stream on a shared tree joins the shortest-path tree towards the source, and prunes the source
 * from the shared tree, when the stream's bandwidth exceeds its threshold ([Bandwidth.ZERO]: every stream, as
 * PIM's default). Routers not listed never switch (`infinity`). Not negative.
 * @property mofrr routers with multicast-only fast reroute (MoFRR): on every unidirectional tree they are on, they
 * also join the stream from a second upstream neighbor and keep that copy as standby
 * ([MulticastForwardingEntry.standby]), so that a failure upstream does not cut them off until PIM re-converges.
 * Bidirectional trees are not protected.
 */
data class MulticastPolicy(
    val rpfOverrides: List<RpfOverride> = emptyList(),
    val sptThresholds: Map<RouterId, Bandwidth> = emptyMap(),
    val mofrr: Set<RouterId> = emptySet(),
) {
    init {
        val duplicates = rpfOverrides.groupBy { it.router to it.upstream }.filterValues { it.size > 1 }.keys
        require(duplicates.isEmpty()) { "Several RPF overrides for the same router and upstream: $duplicates" }
        require(sptThresholds.values.all { it >= Bandwidth.ZERO }) { "SPT thresholds must not be negative" }
    }

    private val overrideByKey: Map<Pair<RouterId, RouterId>, RpfOverride> = rpfOverrides.associateBy { it.router to it.upstream }

    /** The override [router] has towards [upstream], or `null`. */
    fun rpfOverride(
        router: RouterId,
        upstream: RouterId,
    ): RpfOverride? = overrideByKey[router to upstream]

    /** `true` if last-hop router [router] switches a stream of [bandwidth] from the shared to the shortest-path tree. */
    fun switchesToSpt(
        router: RouterId,
        bandwidth: Bandwidth,
    ): Boolean = sptThresholds[router]?.let { bandwidth > it } ?: false

    /** This policy with [override] in place of any override of the same router and upstream. */
    fun withRpfOverride(override: RpfOverride): MulticastPolicy =
        copy(rpfOverrides = rpfOverrides.filterNot { it.router == override.router && it.upstream == override.upstream } + override)

    /** This policy without the override of [router] towards [upstream]. */
    fun withoutRpfOverride(
        router: RouterId,
        upstream: RouterId,
    ): MulticastPolicy = copy(rpfOverrides = rpfOverrides.filterNot { it.router == router && it.upstream == upstream })

    /** This policy with MoFRR on [router] turned on or off ([enabled]). */
    fun withMofrr(
        router: RouterId,
        enabled: Boolean,
    ): MulticastPolicy = copy(mofrr = if (enabled) mofrr + router else mofrr - router)

    /** This policy with [router]'s SPT threshold set to [threshold]; `null` = never switch. */
    fun withSptThreshold(
        router: RouterId,
        threshold: Bandwidth?,
    ): MulticastPolicy = copy(sptThresholds = if (threshold == null) sptThresholds - router else sptThresholds + (router to threshold))

    /** What does not fit [topology]: unknown routers, and overrides whose router has no link to the neighbor. */
    internal fun problemsIn(topology: Topology): List<String> =
        buildList {
            rpfOverrides.forEach { o ->
                listOf(o.router, o.upstream, o.neighbor).filter { topology.routerOrNull(it) == null }.forEach {
                    add("RPF override $o: unknown router '$it'")
                }
                val adjacent = topology.links.any { link -> link.endpoints.map { it.routerId }.toSet() == setOf(o.router, o.neighbor) }
                if (!adjacent) add("RPF override $o: ${o.router} has no link to ${o.neighbor}")
            }
            sptThresholds.keys.filter { topology.routerOrNull(it) == null }.forEach { add("SPT threshold: unknown router '$it'") }
            mofrr.filter { topology.routerOrNull(it) == null }.forEach { add("MoFRR: unknown router '$it'") }
        }

    /** `true` if nothing is configured. */
    val isEmpty: Boolean get() = rpfOverrides.isEmpty() && sptThresholds.isEmpty() && mofrr.isEmpty()

    companion object {
        /** No overrides; shared trees never switch. */
        val NONE = MulticastPolicy()
    }
}

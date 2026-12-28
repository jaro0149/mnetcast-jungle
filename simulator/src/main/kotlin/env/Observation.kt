package sk.open.mnetcast.jungle.simulator.env

import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import kotlin.math.log10
import kotlin.time.Duration

/**
 * A table of features: one row per element (router, link direction, stream), one column per feature, row-major in
 * [values]. Features are scaled to be of order 1 (see [ObservationEncoder]); a policy network can take [values]
 * as it is.
 *
 * @property names feature names, one per column.
 * @property rows number of rows.
 * @property values `rows × names.size` values, row by row.
 */
class FeatureTable(
    val names: List<String>,
    val rows: Int,
    val values: FloatArray = FloatArray(rows * names.size),
) {
    init {
        require(values.size == rows * names.size) { "Expected ${rows * names.size} values, got ${values.size}" }
    }

    /** Number of features per row. */
    val columns: Int get() = names.size

    private val columnOf: Map<String, Int> = names.withIndex().associate { (i, n) -> n to i }

    /** Column of feature [name]. */
    fun column(name: String): Int = columnOf[name] ?: throw NoSuchElementException("No feature '$name'")

    /** The value of feature [column] in [row]. */
    operator fun get(
        row: Int,
        column: Int,
    ): Float = values[row * columns + column]

    /** The value of feature [name] in [row]. */
    operator fun get(
        row: Int,
        name: String,
    ): Float = get(row, column(name))

    /** The features of [row]. */
    fun row(row: Int): FloatArray = values.copyOfRange(row * columns, (row + 1) * columns)

    internal operator fun set(
        row: Int,
        column: Int,
        value: Double,
    ) {
        values[row * columns + column] = value.toFloat()
    }
}

/**
 * What an agent sees of a state: feature tables of the routers, the links (one row per direction) and the streams,
 * network-wide features, and the graph that connects them, for flat or graph neural policies.
 *
 * Rows follow fixed orders: routers as [Topology.routers]; link directions as [Topology.links], row `2i` from
 * `links[i].a` to `links[i].b` and row `2i + 1` back; streams as [sk.open.mnetcast.jungle.simulator.runtime.NetworkState.streams].
 *
 * @property routers [ObservationEncoder.ROUTER_FEATURES] per router.
 * @property links [ObservationEncoder.LINK_FEATURES] per link direction.
 * @property streams [ObservationEncoder.STREAM_FEATURES] per stream.
 * @property global [ObservationEncoder.GLOBAL_FEATURES], one row.
 * @property linkEnds per link direction, the router rows it goes from and to: `[from0, to0, from1, to1, …]`.
 * @property streamSources per stream, the router row of its source; -1 without an intent.
 * @property streamRendezvousPoints per stream, the router row of its rendezvous point; -1 on a source tree.
 * @property treeEntries the stream × router incidence of the forwarding trees: `[stream0, router0, stream1, …]`, one
 * pair per forwarding entry.
 * @property treeFanOut per pair of [treeEntries], the entry's number of outgoing interfaces.
 * @property rpfOverrides the static RPF routes in force: `[router0, upstream0, neighbor0, router1, …]`, the router rows
 * of where the route is set, where it leads to and the next router on the way.
 */
class Observation(
    val routers: FeatureTable,
    val links: FeatureTable,
    val streams: FeatureTable,
    val global: FeatureTable,
    val linkEnds: IntArray,
    val streamSources: IntArray,
    val streamRendezvousPoints: IntArray,
    val treeEntries: IntArray,
    val treeFanOut: IntArray,
    val rpfOverrides: IntArray,
)

/**
 * Turns a [StateMetrics] (a state and its evaluation) into an [Observation].
 *
 * Scales: shares and utilizations as they are (1 = full); bandwidths as `log10(bps) / 12` (1 = 1 Tbps); delays in
 * units of [delayScale]; counts of routers or streams as shares of all routers or streams; viewers as shares of all
 * viewers. Delays and jitter of a stream are relative to its budget when it has one, else to [delayScale]. Infinite
 * or undefined values (unreached receivers) are left out of maxima and averages: [ObservationEncoder.STREAM_FEATURES]
 * has the unreached share for them.
 *
 * @property delayScale delay that maps to 1 where no budget applies.
 */
class ObservationEncoder(
    val delayScale: Duration = Duration.parse("100ms"),
) {
    /** The observation of [metrics]' state. */
    fun encode(metrics: StateMetrics): Observation {
        val topology = metrics.topology
        val state = metrics.state
        val routerRow = topology.routers.withIndex().associate { (i, r) -> r.id to i }
        return Observation(
            routers = routers(metrics),
            links = links(metrics),
            streams = streams(metrics),
            global = global(metrics),
            linkEnds =
                IntArray(topology.links.size * 4) { i ->
                    val link = topology.links[i / 4]
                    val forward = (i / 2) % 2 == 0
                    val from = if (forward) link.a else link.b
                    val to = if (forward) link.b else link.a
                    routerRow.getValue(if (i % 2 == 0) from.routerId else to.routerId)
                },
            streamSources =
                IntArray(state.streams.size) {
                    routerRow[
                        state.streams[it]
                            .intent
                            ?.sourcePort
                            ?.routerId,
                    ] ?: -1
                },
            streamRendezvousPoints = IntArray(state.streams.size) { routerRow[state.streams[it].intent?.rendezvousPoint] ?: -1 },
            treeEntries =
                state.streams
                    .withIndex()
                    .flatMap { (s, stream) -> stream.forwarding.flatMap { listOf(s, routerRow.getValue(it.routerId)) } }
                    .toIntArray(),
            treeFanOut = state.streams.flatMap { stream -> stream.forwarding.map { it.fanOut } }.toIntArray(),
            rpfOverrides =
                state.multicastPolicy.rpfOverrides
                    .flatMap { listOf(it.router, it.upstream, it.neighbor) }
                    .map(routerRow::getValue)
                    .toIntArray(),
        )
    }

    private fun routers(metrics: StateMetrics): FeatureTable {
        val topology = metrics.topology
        val state = metrics.state
        val routing = metrics.routing
        val streams =
            state.streams.size
                .coerceAtLeast(1)
                .toDouble()
        val viewers =
            metrics.summary.viewers
                .coerceAtLeast(1)
                .toDouble()
        val rpOf =
            state.streams
                .mapNotNull { it.intent?.rendezvousPoint }
                .groupingBy { it }
                .eachCount()
        val viewersAt = HashMap<String, Double>()
        val lostAt = HashMap<String, Double>()
        metrics.reports.forEach { report ->
            report.quality.forEach { q ->
                viewersAt.merge(q.receiver.routerId, q.viewers.toDouble(), Double::plus)
                lostAt.merge(q.receiver.routerId, q.viewers * q.lossRate, Double::plus)
            }
        }
        val (routes, outgoing) = metrics.stateTableUtilization.let { it[0] to it[1] }
        val policy = state.multicastPolicy
        val table = FeatureTable(ROUTER_FEATURES, topology.routers.size)
        topology.routers.forEachIndexed { i, router ->
            val at = state.streamsAt(router.id)
            val values =
                doubleArrayOf(
                    flag(router.rendezvousPointCandidate),
                    flag(routing.isFailed(router.id)),
                    (rpOf[router.id] ?: 0) / streams,
                    flag(router.id in policy.mofrr),
                    policy.sptThresholds[router.id]?.let { 1.0 } ?: 0.0,
                    policy.sptThresholds[router.id]?.let(::bandwidthScale) ?: 0.0,
                    at.size / streams,
                    at.count { it.fanOutAt(router.id) > 1 } / streams,
                    metrics.replicationUtilization[i],
                    metrics.forwardingUtilization[i],
                    metrics.fabricUtilization[i],
                    routes[i],
                    outgoing[i],
                    flag(router.hardware.replication.isSoftware),
                    (viewersAt[router.id] ?: 0.0) / viewers,
                    (lostAt[router.id] ?: 0.0) / viewers,
                )
            values.forEachIndexed { c, v -> table[i, c] = v }
        }
        return table
    }

    private fun links(metrics: StateMetrics): FeatureTable {
        val topology = metrics.topology
        val state = metrics.state
        val streams =
            state.streams.size
                .coerceAtLeast(1)
                .toDouble()
        val maxMetric =
            topology.links
                .flatMap { listOf(topology.metricOf(it, it.a.routerId), topology.metricOf(it, it.b.routerId)) }
                .maxOrNull()
                ?.coerceAtLeast(1) ?: 1
        val table = FeatureTable(LINK_FEATURES, topology.links.size * 2)
        topology.links.forEachIndexed { i, link ->
            listOf(link.a, link.b).forEachIndexed { d, from ->
                val port = topology.interfaceAt(from)
                val multicast = metrics.loads.egress(from)
                val background = state.interfaceLoads[from]?.backgroundTraffic ?: Bandwidth.ZERO
                val values =
                    doubleArrayOf(
                        flag(metrics.routing.isDown(link)),
                        (multicast + background) / port.egressRate,
                        multicast / port.egressRate,
                        bandwidthScale(port.egressRate),
                        link.delay / delayScale,
                        topology.metricOf(link, from.routerId).toDouble() / maxMetric,
                        state.streamsOut(from).size / streams,
                        metrics.linkLoss[from] ?: 0.0,
                    )
                values.forEachIndexed { c, v -> table[2 * i + d, c] = v }
            }
        }
        return table
    }

    private fun streams(metrics: StateMetrics): FeatureTable {
        val state = metrics.state
        val routers =
            metrics.topology.routers.size
                .coerceAtLeast(1)
                .toDouble()
        val viewers =
            metrics.summary.viewers
                .coerceAtLeast(1)
                .toDouble()
        val table = FeatureTable(STREAM_FEATURES, state.streams.size)
        state.streams.forEachIndexed { i, stream ->
            val report = metrics.reports[i]
            val protection = metrics.protection[i]
            val streamViewers = report.viewers.coerceAtLeast(1).toDouble()
            val reached = report.quality.filter { it.reached }
            val budget = stream.maxDelay ?: delayScale
            val values =
                doubleArrayOf(
                    bandwidthScale(stream.bandwidth),
                    stream.maxDelay?.let { it / delayScale } ?: 0.0,
                    report.viewers / viewers,
                    (stream.intent?.receivers?.size ?: 0) / routers,
                    flag(stream.intent != null),
                    flag(stream.intent?.rendezvousPoint != null),
                    flag(stream.intent?.bidirectional == true),
                    report.quality.filterNot { it.reached }.sumOf { it.viewers } / streamViewers,
                    report.lostViewers / streamViewers,
                    report.viewersOverBudget / streamViewers,
                    reached.maxOfOrNull { it.expectedDelay / budget } ?: 0.0,
                    reached.maxOfOrNull { it.jitter / budget } ?: 0.0,
                    stream.replicationPoints.size / routers,
                    stream.forwarding.size / routers,
                    protection.unprotectedViewers / streamViewers,
                )
            values.forEachIndexed { c, v -> table[i, c] = v }
        }
        return table
    }

    private fun global(metrics: StateMetrics): FeatureTable {
        val summary = metrics.summary
        val topology = metrics.topology
        val viewers = summary.viewers.coerceAtLeast(1).toDouble()
        val capacity = topology.links.sumOf { 2.0 * topology.capacityOf(it).bitsPerSecond }.coerceAtLeast(1.0)
        val routing = metrics.routing
        val values =
            doubleArrayOf(
                summary.maxLinkUtilization,
                summary.p95LinkUtilization,
                metrics.maxUtilization,
                summary.viewerLossRate,
                summary.viewersOverBudget / viewers,
                summary.unprotectedViewers / viewers,
                summary.minReplicationHeadroom,
                summary.minStateTableHeadroom,
                summary.multicastLinkBandwidth.bitsPerSecond / capacity,
                summary.activeRendezvousPoints.size /
                    topology.routers.size
                        .coerceAtLeast(1)
                        .toDouble(),
                topology.links.count(routing::isDown) /
                    topology.links.size
                        .coerceAtLeast(1)
                        .toDouble(),
                routing.failedRouters.size /
                    topology.routers.size
                        .coerceAtLeast(1)
                        .toDouble(),
            )
        return FeatureTable(GLOBAL_FEATURES, 1, FloatArray(values.size) { values[it].toFloat() })
    }

    companion object {
        /**
         * Per router: RP candidate, failed, share of streams with it as RP, MoFRR on, SPT threshold set, the threshold
         * (bandwidth scale), share of streams with an entry there, share of streams replicated there, replication,
         * forwarding, fabric, route-table and outgoing-interface-table utilization, software replication, share of
         * viewers behind it, share of viewers' worth of loss behind it.
         */
        val ROUTER_FEATURES =
            listOf(
                "rp_candidate",
                "failed",
                "rp_streams",
                "mofrr",
                "spt_threshold_set",
                "spt_threshold",
                "streams",
                "replicating_streams",
                "replication_utilization",
                "forwarding_utilization",
                "fabric_utilization",
                "route_table_utilization",
                "outgoing_table_utilization",
                "software_replication",
                "viewers",
                "lost_viewers",
            )

        /**
         * Per link direction: down, egress utilization, multicast utilization, capacity (bandwidth scale), delay,
         * metric (share of the largest), share of streams sent over it, share of the multicast sent over it that is lost
         * because the link is overloaded ([StateMetrics.linkLoss]).
         */
        val LINK_FEATURES = listOf("down", "utilization", "multicast_utilization", "capacity", "delay", "metric", "streams", "loss")

        /**
         * Per stream: bandwidth (bandwidth scale), budget, share of all viewers, receivers per router, has intent,
         * shared tree, bidirectional, then shares of its viewers that are unreached, lost (loss-weighted), over
         * budget; worst expected delay and jitter over the budget; replication points and tree routers per router;
         * share of its viewers a single failure would cut off.
         */
        val STREAM_FEATURES =
            listOf(
                "bandwidth",
                "budget",
                "viewers",
                "receivers",
                "has_intent",
                "shared_tree",
                "bidirectional",
                "unreached",
                "loss",
                "over_budget",
                "max_delay",
                "max_jitter",
                "replication_points",
                "tree_routers",
                "unprotected",
            )

        /**
         * Network-wide: max and p95 link utilization, max utilization of links, fabrics and replication, viewer loss
         * rate, shares of viewers over budget and unprotected, min replication and state-table headroom, multicast
         * on links as a share of all link capacity (both directions), active RPs per router, shares of links and
         * routers down.
         */
        val GLOBAL_FEATURES =
            listOf(
                "max_link_utilization",
                "p95_link_utilization",
                "max_utilization",
                "viewer_loss_rate",
                "over_budget",
                "unprotected",
                "min_replication_headroom",
                "min_state_table_headroom",
                "multicast_link_bandwidth",
                "active_rendezvous_points",
                "links_down",
                "routers_failed",
            )

        private fun flag(b: Boolean) = if (b) 1.0 else 0.0

        private fun bandwidthScale(b: Bandwidth) = if (b.bitsPerSecond <= 0) 0.0 else log10(b.bitsPerSecond.toDouble()) / 12
    }
}

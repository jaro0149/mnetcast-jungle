package sk.open.mnetcast.jungle.simulator.model

import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.DataSize

/**
 * Packet selection policy across the egress queues of a port.
 *
 * Determines how much scheduling delay a multicast stream sees when it competes with
 * other traffic for the same output port.
 */
enum class SchedulerAlgorithm {
    /**
     * Always serve the highest-priority non-empty queue. Minimal delay for the top queue,
     * but lower queues can be starved completely.
     */
    STRICT_PRIORITY,

    /**
     * Weighted round robin: queues served in turn, `weight` packets per round. A queue of small packets gets
     * less bandwidth than its weight suggests (see [sk.open.mnetcast.jungle.simulator.model.Router.minimumServiceRate]).
     */
    WRR,

    /** Deficit weighted round robin: like [WRR], but weights are in bytes, so bandwidth sharing is fair regardless of packet size. */
    DWRR,

    /**
     * Hybrid: queues with [QueueConfig.strictPriority] are served first (in strict priority),
     * the remaining bandwidth is shared among the other queues by [DWRR]. The most common
     * enterprise configuration.
     */
    STRICT_PRIORITY_DWRR,
}

/** Behaviour of a queue when it fills up (congestion management). */
enum class CongestionManagement {
    /** Drop arriving packets once the queue is full. Simple; causes burst losses and global synchronisation for TCP. */
    TAIL_DROP,

    /** Weighted random early detection: drop randomly with increasing probability before the queue is full. */
    WRED,

    /** Explicit congestion notification: mark instead of drop (only for ECN-capable transports; UDP multicast is usually not). */
    ECN,
}

/**
 * One hardware egress queue of a port.
 *
 * Example:
 * ```
 * QueueConfig(
 *     id = 2,
 *     name = "multicast-video",
 *     dscp = setOf(32, 34, 36, 38),
 *     weight = 50,
 *     maxDepth = 2.megabytes,
 *     congestion = CongestionManagement.TAIL_DROP,
 * )
 * ```
 *
 * @property id queue number, unique within the policy, >= 0. Usually maps to a hardware queue index.
 * Also used as the key of runtime per-queue background traffic ([sk.open.mnetcast.jungle.simulator.runtime.InterfaceLoad.backgroundByQueue]).
 * @property name human-readable queue / traffic class name.
 * @property dscp DSCP code points (0..63) classified into this queue. A DSCP value may appear in at most one
 * queue of a policy; unmapped values go to [QosPolicy.defaultQueueId].
 * @property strictPriority `true` = served before all non-priority queues (with [SchedulerAlgorithm.STRICT_PRIORITY]
 * or [SchedulerAlgorithm.STRICT_PRIORITY_DWRR]). Lowest scheduling delay, but can starve other queues unless
 * it is shaped ([shapingRate], [shapingFraction]). Among priority queues, the one with the higher [id] is
 * served first; see [QosPolicy.isPriority].
 * @property weight relative share for WRR/DWRR scheduling (> 0). E.g. weights 20/30/50 give 20 %/30 %/50 %
 * of the bandwidth left over by strict-priority queues. Ignored for strict-priority queues.
 * @property maxDepth configured depth limit of this queue (the `queue-limit` of the egress policy); `null` =
 * no configured limit, bounded only by the packet buffer. The limit actually reached is
 * [Router.effectiveQueueDepth]: on a [VoqBuffer] multicast does not use the per-port VOQs, so the queue is
 * bounded by [VoqBuffer.multicastUsableCapacity].
 * @property congestion what happens when the queue fills up. Multicast in a [CongestionManagement.WRED]
 * queue is dropped before the queue is full, and in an [CongestionManagement.ECN] queue it is dropped like
 * tail drop (UDP multicast ignores ECN marks); [sk.open.mnetcast.jungle.simulator.runtime.endToEndDelay] warns about both.
 * @property shapingRate the most this queue may send, as an absolute rate (`shape average`); `null` = no
 * absolute limit. Positive. Traffic above it waits in the queue. On a priority queue this is what
 * protects the queues below it.
 * @property shapingFraction the most this queue may send, as a fraction of the port's
 * [NetworkInterface.egressRate] (`priority percent`, `transmit-rate percent`), in `(0, 1]`; `null` = no
 * relative limit. Useful in a router-wide policy applied to ports of different speeds. If both limits are
 * set, the lower one applies ([shapedRate]).
 */
data class QueueConfig(
    val id: Int,
    val name: String,
    val dscp: Set<Int> = emptySet(),
    val strictPriority: Boolean = false,
    val weight: Int = 1,
    val maxDepth: DataSize? = null,
    val congestion: CongestionManagement = CongestionManagement.TAIL_DROP,
    val shapingRate: Bandwidth? = null,
    val shapingFraction: Double? = null,
) {
    init {
        require(id >= 0) { "Queue id must be >= 0" }
        require(weight > 0) { "Queue $name: weight must be positive" }
        require(dscp.all { it in 0..63 }) { "Queue $name: DSCP values must be in 0..63" }
        require(shapingRate == null || shapingRate > Bandwidth.ZERO) { "Queue $name: shaping rate must be positive" }
        require(shapingFraction == null || (shapingFraction > 0.0 && shapingFraction <= 1.0)) {
            "Queue $name: shaping fraction $shapingFraction not in (0, 1]"
        }
    }

    /** `true` if [shapingRate] or [shapingFraction] limits this queue. */
    val isShaped: Boolean get() = shapingRate != null || shapingFraction != null

    /**
     * The most this queue may send on a port that sends at [portRate]: the lowest of [portRate],
     * [shapingRate] and [shapingFraction] x [portRate].
     *
     * Example: `shapingFraction = 0.2` on a 10G port gives 2 Gbps; with `shapingRate = 1.gbps` as well, 1 Gbps.
     */
    fun shapedRate(portRate: Bandwidth): Bandwidth {
        val byFraction = shapingFraction?.let { portRate * it } ?: portRate
        return minOf(portRate, byFraction, shapingRate ?: portRate)
    }
}

/**
 * QoS / scheduling configuration of egress interfaces.
 *
 * A policy classifies packets by DSCP into [queues] and schedules the queues with
 * [scheduler]. A router has one router-wide policy ([Router.qos]); individual interfaces may
 * override it ([NetworkInterface.qos]).
 *
 * Example (video-first edge policy):
 * ```
 * QosPolicy(
 *     name = "video-first",
 *     scheduler = SchedulerAlgorithm.STRICT_PRIORITY_DWRR,
 *     queues = listOf(
 *         QueueConfig(0, "best-effort", dscp = setOf(0), weight = 40, congestion = CongestionManagement.WRED),
 *         QueueConfig(1, "video", dscp = setOf(32, 34), strictPriority = true, maxDepth = 2.megabytes),
 *         QueueConfig(2, "control", dscp = setOf(48, 56), strictPriority = true),
 *     ),
 * )
 * ```
 * With this policy a stream marked DSCP 34 goes to queue 1 and a stream marked
 * DSCP 46 (not mapped) falls into the default queue 0 (best effort).
 *
 * @property name policy name; informational, used in reports and error messages.
 * @property scheduler how queues are served.
 * @property queues the egress queues; at least one, unique ids, each DSCP in at most one queue.
 * @property defaultQueueId queue for traffic whose DSCP is not mapped by any queue. Defaults to
 * the first queue; must refer to an existing queue.
 */
data class QosPolicy(
    val name: String,
    val scheduler: SchedulerAlgorithm,
    val queues: List<QueueConfig>,
    val defaultQueueId: Int = queues.first().id,
) {
    init {
        require(queues.isNotEmpty()) { "QoS policy $name: at least one queue is required" }
        requireUnique(queues.map { it.id }) { "QoS policy $name: duplicate queue ids $it" }
        requireUnique(queues.flatMap { it.dscp }) { "QoS policy $name: DSCP mapped to multiple queues $it" }
        require(queues.any { it.id == defaultQueueId }) { "QoS policy $name: default queue $defaultQueueId missing" }
    }

    /**
     * Returns the queue with the given [id].
     *
     * @throws NoSuchElementException if there is no such queue.
     */
    fun queue(id: Int): QueueConfig = queues.first { it.id == id }

    /** Returns the queue a packet marked with [dscp] is classified into (the default queue if unmapped). */
    fun queueFor(dscp: Int): QueueConfig = queues.firstOrNull { dscp in it.dscp } ?: queue(defaultQueueId)

    /**
     * `true` if [queue] is served by strict priority rather than by weight:
     * - [SchedulerAlgorithm.STRICT_PRIORITY]: every queue,
     * - [SchedulerAlgorithm.STRICT_PRIORITY_DWRR]: queues with [QueueConfig.strictPriority],
     * - [SchedulerAlgorithm.WRR], [SchedulerAlgorithm.DWRR]: none.
     *
     * Priority queues are served in descending [QueueConfig.id] order, all before the weighted queues.
     */
    fun isPriority(queue: QueueConfig): Boolean =
        when (scheduler) {
            SchedulerAlgorithm.STRICT_PRIORITY -> true
            SchedulerAlgorithm.STRICT_PRIORITY_DWRR -> queue.strictPriority
            SchedulerAlgorithm.WRR, SchedulerAlgorithm.DWRR -> false
        }

    /**
     * Queues served before [queue]: for a priority queue the priority queues with a higher id, for a
     * weighted queue all priority queues.
     */
    fun servedBefore(queue: QueueConfig): List<QueueConfig> =
        queues.filter { it != queue && isPriority(it) && (!isPriority(queue) || it.id > queue.id) }

    /** Queues that share bandwidth by weight; empty if every queue is a priority queue. Computed once. */
    val weightedQueues: List<QueueConfig> = queues.filter { !isPriority(it) }

    companion object {
        /**
         * A common 4-queue enterprise policy, used when nothing else is configured:
         *
         * | Queue | Name            | DSCP                              | Scheduling      |
         * |-------|-----------------|-----------------------------------|-----------------|
         * | 0     | best-effort     | 0 (and all unmapped values)       | DWRR 20, WRED   |
         * | 1     | business        | AF1x, AF2x, AF3x                  | DWRR 30         |
         * | 2     | multicast-video | CS4, AF41-43, CS5                 | DWRR 50         |
         * | 3     | network-control | EF, CS6, CS7                      | strict priority, at most 5 % of the port |
         */
        val DEFAULT =
            QosPolicy(
                name = "default-4q",
                scheduler = SchedulerAlgorithm.STRICT_PRIORITY_DWRR,
                queues =
                    listOf(
                        QueueConfig(0, "best-effort", dscp = setOf(0), weight = 20, congestion = CongestionManagement.WRED),
                        QueueConfig(1, "business", dscp = setOf(10, 12, 14, 18, 20, 22, 26, 28, 30), weight = 30),
                        QueueConfig(2, "multicast-video", dscp = setOf(32, 34, 36, 38, 40), weight = 50),
                        QueueConfig(3, "network-control", dscp = setOf(46, 48, 56), strictPriority = true, shapingFraction = 0.05),
                    ),
            )
    }
}

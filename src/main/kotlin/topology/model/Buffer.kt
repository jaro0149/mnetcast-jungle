package sk.open.topology.model

import sk.open.topology.units.DataSize

/*
 * Packet buffer of one forwarding engine.
 *
 * Buffers belong to a chip, not to the whole router: two engines with 16 MB each
 * are not one 32 MB pool. Each architecture is a separate class carrying only the
 * parameters that are meaningful for it.
 */

/**
 * How a VOQ system ([VoqBuffer]) queues multicast traffic.
 *
 * A virtual output queue is defined per (egress port, traffic class), but a multicast
 * packet has *many* destination ports, so it cannot sit in a single VOQ. Platforms solve
 * this in one of two ways, and the choice decides how much buffer multicast can really use
 * (see [VoqBuffer.multicastUsableCapacity]).
 */
enum class MulticastQueueing {
    /**
     * A small number of dedicated ingress "fabric multicast queues", shared by all groups.
     * Multicast benefits from the deep ingress buffer, but groups queued together suffer
     * head-of-line blocking: one congested destination can delay unrelated groups.
     */
    INGRESS_FABRIC_QUEUES,

    /**
     * Packets are replicated first and the copies are queued in the (shallow) egress buffer.
     * No head-of-line blocking between groups, but multicast gets **no deep-buffer benefit**:
     * a "16 GB VOQ router" may effectively offer multicast only a few MB.
     */
    EGRESS,
}

/**
 * Packet buffer of a single [ForwardingEngine]: memory for queued packets.
 *
 * Implementations:
 *
 * | Class             | Typical use                                   | Key trade-off                                  |
 * |-------------------|-----------------------------------------------|------------------------------------------------|
 * | [SharedBuffer]    | single-chip fixed switches, shallow buffers   | great burst absorption, ports interfere        |
 * | [DedicatedBuffer] | older / simple designs                        | fully isolated, wastes memory, small bursts    |
 * | [HybridBuffer]    | most modern "shared-buffer" ASICs             | guaranteed minimum + shared pool               |
 * | [VoqBuffer]       | modular chassis, deep-buffer routers          | GBs at ingress, no HOL blocking for unicast    |
 *
 * Larger buffers absorb bursts (microbursts, fan-in) but do not help against sustained
 * overload, and full queues increase latency.
 *
 * Because some sizes depend on how many ports/queues are attached to the engine, the
 * capacity functions take those counts as arguments; [Router] supplies them.
 */
sealed interface PacketBuffer {
    /**
     * Total buffer memory of the engine.
     *
     * @param ports number of interfaces attached to the engine (only [DedicatedBuffer] depends on it).
     */
    fun totalCapacity(ports: Int): DataSize

    /**
     * Memory that is reserved, i.e. *not* available to a dynamically shared pool:
     * per-port/per-queue guarantees, PFC headroom and multicast reservations.
     * [Router] validates that `reserved(...) <= totalCapacity(...)` for every engine.
     *
     * @param ports number of interfaces attached to the engine.
     * @param queues total number of egress queues over all those interfaces (sum of the
     * queue counts of their effective QoS policies).
     */
    fun reserved(
        ports: Int,
        queues: Int,
    ): DataSize

    /**
     * Hardware limit on the depth of one egress queue holding multicast copies when it is the
     * only congested queue of the engine: the most it can hold whatever [QueueConfig.maxDepth]
     * says. Includes the slice reserved for multicast, if the buffer has one.
     *
     * @param ports number of interfaces attached to the engine.
     * @param queues total number of egress queues over all those interfaces.
     */
    fun multicastDepthCeiling(
        ports: Int,
        queues: Int,
    ): DataSize
}

/** Share of a dynamically shared pool that a single congested queue settles at: `alpha / (1 + alpha)`. */
private fun singleQueueShare(
    pool: DataSize,
    alpha: Double,
): DataSize = DataSize(maxOf(0L, pool.bytes)) * (alpha / (1 + alpha))

/**
 * One memory pool per chip, dynamically shared by all ports and queues.
 *
 * To keep one congested port from taking everything, the chip applies a **dynamic
 * threshold**: a queue may grow to at most `alpha x (currently free buffer)`. With a single
 * congested queue it settles at `alpha / (1 + alpha)` of the pool, i.e. ~1/2 for alpha = 1,
 * ~1/3 for alpha = 0.5, ~8/9 for alpha = 8. Smaller alpha = fairer, but less burst absorption
 * per queue.
 *
 * Example:
 * ```
 * SharedBuffer(capacity = 12.megabytes, alpha = 0.5, multicastReserved = 1.megabytes)
 * ```
 *
 * @property capacity total pool size. Must be positive.
 * @property alpha dynamic threshold factor (> 0). See class description.
 * @property multicastReserved slice set aside for multicast copies ("multicast buffer
 * allocation"); zero = multicast competes freely. Must not exceed [capacity].
 */
data class SharedBuffer(
    val capacity: DataSize = Defaults.SHARED_BUFFER_CAPACITY,
    val alpha: Double = Defaults.BUFFER_ALPHA,
    val multicastReserved: DataSize = DataSize.ZERO,
) : PacketBuffer {
    init {
        require(capacity > DataSize.ZERO) { "Shared buffer: capacity must be positive" }
        require(alpha > 0.0) { "Shared buffer: alpha must be positive" }
        require(multicastReserved <= capacity) { "Shared buffer: multicast reservation exceeds capacity" }
    }

    /** Always [capacity], regardless of the number of ports. */
    override fun totalCapacity(ports: Int) = capacity

    /** Only the [multicastReserved] slice is reserved. */
    override fun reserved(
        ports: Int,
        queues: Int,
    ) = multicastReserved

    /** The [multicastReserved] slice plus `alpha / (1 + alpha)` of the pool left after it. */
    override fun multicastDepthCeiling(
        ports: Int,
        queues: Int,
    ) = multicastReserved + singleQueueShare(DataSize(capacity.bytes - multicastReserved.bytes), alpha)
}

/**
 * Fixed buffer slice per port; nothing is shared.
 *
 * Fully predictable, ports cannot affect each other, but memory of idle ports is wasted
 * while a busy port drops packets, and the per-port burst tolerance is small.
 * The total memory therefore depends on the number of ports attached to the engine.
 *
 * Example: `DedicatedBuffer(perPort = 1.megabytes)` on an engine with 48 ports = 48 MB.
 *
 * @property perPort memory available to each attached port. Must be positive.
 */
data class DedicatedBuffer(
    val perPort: DataSize = Defaults.DEDICATED_BUFFER_PER_PORT,
) : PacketBuffer {
    init {
        require(perPort > DataSize.ZERO) { "Dedicated buffer: per-port size must be positive" }
    }

    /** `perPort x ports`. */
    override fun totalCapacity(ports: Int) = perPort * ports

    /** Everything is reserved: there is no shared pool. */
    override fun reserved(
        ports: Int,
        queues: Int,
    ) = totalCapacity(ports)

    /** The whole [perPort] slice of the queue's port. */
    override fun multicastDepthCeiling(
        ports: Int,
        queues: Int,
    ) = perPort
}

/**
 * Guaranteed minimum per port and/or queue, plus a dynamically shared remainder.
 *
 * This is how most modern "shared-buffer" ASICs actually work: no port can be starved to
 * zero, yet bursts still benefit from the large shared pool. The shared pool is
 * ```
 * sharedPool = capacity - (perPortGuaranteed * ports + perQueueGuaranteed * queues + headroom + multicastReserved)
 * ```
 * and is governed by the same dynamic threshold [alpha] as in [SharedBuffer].
 *
 * Example (52 ports, 4 queues each):
 * ```
 * HybridBuffer(
 *     capacity = 12.megabytes,
 *     perPortGuaranteed = 32.kilobytes,   // 52 x 32 KB = 1.664 MB
 *     multicastReserved = 1.megabytes,    // shared pool = 12 - 1.664 - 1 = 9.336 MB
 * )
 * ```
 *
 * @property capacity total memory of the engine. Must be positive.
 * @property perPortGuaranteed minimum memory guaranteed to every attached port.
 * @property perQueueGuaranteed minimum memory guaranteed to every egress queue of every attached port.
 * @property headroom memory reserved to absorb in-flight packets after a PFC pause is sent
 * (lossless traffic classes); zero if no lossless classes are configured.
 * @property alpha dynamic threshold factor (> 0) of the shared pool. See [SharedBuffer.alpha].
 * @property multicastReserved slice set aside for multicast copies; zero = multicast uses the shared pool.
 */
data class HybridBuffer(
    val capacity: DataSize = Defaults.SHARED_BUFFER_CAPACITY,
    val perPortGuaranteed: DataSize = Defaults.HYBRID_PER_PORT_GUARANTEED,
    val perQueueGuaranteed: DataSize = DataSize.ZERO,
    val headroom: DataSize = DataSize.ZERO,
    val alpha: Double = Defaults.BUFFER_ALPHA,
    val multicastReserved: DataSize = DataSize.ZERO,
) : PacketBuffer {
    init {
        require(capacity > DataSize.ZERO) { "Hybrid buffer: capacity must be positive" }
        require(alpha > 0.0) { "Hybrid buffer: alpha must be positive" }
    }

    /** Always [capacity], regardless of the number of ports. */
    override fun totalCapacity(ports: Int) = capacity

    /** Sum of all guarantees, headroom and the multicast reservation. */
    override fun reserved(
        ports: Int,
        queues: Int,
    ) = perPortGuaranteed * ports + perQueueGuaranteed * queues + headroom + multicastReserved

    /**
     * Size of the dynamically shared pool: [capacity] minus [reserved]. Negative if the
     * guarantees do not fit (which [Router] rejects).
     */
    fun sharedPool(
        ports: Int,
        queues: Int,
    ): DataSize = DataSize(capacity.bytes - reserved(ports, queues).bytes)

    /**
     * The queue's own guarantee, its port's guarantee, the [multicastReserved] slice and
     * `alpha / (1 + alpha)` of the [sharedPool]. Assumes the port guarantee and the multicast
     * reservation are available to the single congested queue.
     */
    override fun multicastDepthCeiling(
        ports: Int,
        queues: Int,
    ) = perQueueGuaranteed + perPortGuaranteed + multicastReserved + singleQueueShare(sharedPool(ports, queues), alpha)
}

/**
 * Virtual output queues: deep **ingress** buffer organised as one queue per
 * (egress port, traffic class), plus a shallow egress buffer.
 *
 * A packet waits at ingress until the egress port grants *credit*, and only then crosses
 * the fabric. This eliminates head-of-line blocking (a congested output no longer blocks
 * traffic to other outputs) and keeps the fabric congestion-free. The ingress memory is
 * typically gigabytes of off-chip HBM/DRAM per engine.
 *
 * Multicast does not fit the per-destination VOQ idea; see [multicastQueueing] and
 * [multicastUsableCapacity].
 *
 * Example:
 * ```
 * VoqBuffer(
 *     ingressCapacity = 8.gigabytes,
 *     egressCapacity = 32.megabytes,
 *     multicastQueueing = MulticastQueueing.EGRESS,  // multicast effectively has 32 MB
 * )
 * ```
 *
 * @property ingressCapacity deep VOQ memory of this engine. Must be positive.
 * @property egressCapacity shallow on-chip egress buffer of this engine. Must be positive.
 * @property multicastQueueing how multicast is queued; decides whether multicast can use the
 * deep ingress buffer or only the egress buffer.
 */
data class VoqBuffer(
    val ingressCapacity: DataSize = Defaults.VOQ_INGRESS_CAPACITY,
    val egressCapacity: DataSize = Defaults.VOQ_EGRESS_CAPACITY,
    val multicastQueueing: MulticastQueueing = Defaults.VOQ_MULTICAST_QUEUEING,
) : PacketBuffer {
    init {
        require(ingressCapacity > DataSize.ZERO) { "VOQ buffer: ingress capacity must be positive" }
        require(egressCapacity > DataSize.ZERO) { "VOQ buffer: egress capacity must be positive" }
    }

    /** `ingressCapacity + egressCapacity`, regardless of the number of ports. */
    override fun totalCapacity(ports: Int) = ingressCapacity + egressCapacity

    /** Nothing is modelled as reserved. */
    override fun reserved(
        ports: Int,
        queues: Int,
    ) = DataSize.ZERO

    /** [multicastUsableCapacity]: multicast does not use the per-port VOQs. */
    override fun multicastDepthCeiling(
        ports: Int,
        queues: Int,
    ) = multicastUsableCapacity

    /**
     * Buffer that multicast traffic can actually use: [ingressCapacity] with
     * [MulticastQueueing.INGRESS_FABRIC_QUEUES], only [egressCapacity] with [MulticastQueueing.EGRESS].
     */
    val multicastUsableCapacity: DataSize
        get() =
            when (multicastQueueing) {
                MulticastQueueing.INGRESS_FABRIC_QUEUES -> ingressCapacity
                MulticastQueueing.EGRESS -> egressCapacity
            }
}

/**
 * An ASIC / network processor of a router.
 *
 * Single-chip fixed switches have exactly one engine (id 0). Modular chassis typically have
 * one engine per line card, sometimes several per card. Ports attach to an engine via
 * [Slot.forwardingEngine], optionally overridden by [NetworkInterface.forwardingEngine].
 * Knowing which engine serves which port is needed to:
 * - scope the packet buffer correctly (buffers are per chip),
 * - compute internal fabric demand for [ReplicationArchitecture.EGRESS] / [ReplicationArchitecture.FABRIC]
 *   (number of distinct egress engines of a stream),
 * - model cross-line-card effects (line-card locality).
 *
 * @property id identifier unique within the router; referenced by slots and interfaces. Must be >= 0.
 * @property buffer packet buffer of this engine.
 */
data class ForwardingEngine(
    val id: Int,
    val buffer: PacketBuffer = HybridBuffer(),
) {
    init {
        require(id >= 0) { "Forwarding engine id must be >= 0" }
    }
}

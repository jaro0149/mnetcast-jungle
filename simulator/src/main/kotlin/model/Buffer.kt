package sk.open.mnetcast.jungle.simulator.model

import sk.open.mnetcast.jungle.simulator.units.DataSize

/*
 * Packet buffer of one forwarding engine.
 *
 * Buffers belong to a chip, not to the whole router: two engines with 16 MB each
 * are not one 32 MB pool. Two architectures are modelled: a shallow on-chip pool shared by the
 * ports ([SharedBuffer]) and deep virtual output queues ([VoqBuffer]). For multicast only the
 * depth one congested queue can reach matters ([PacketBuffer.multicastDepthCeiling]).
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
 * | Class          | Typical use                                        | Key trade-off                                 |
 * |----------------|----------------------------------------------------|-----------------------------------------------|
 * | [SharedBuffer] | fixed switches and routers, on-chip memory (MBs)   | great burst absorption, ports interfere       |
 * | [VoqBuffer]    | modular chassis, deep-buffer routers (GBs)         | deep for unicast; multicast may not benefit   |
 *
 * Larger buffers absorb bursts (microbursts, fan-in) but do not help against sustained
 * overload, and full queues increase latency.
 *
 * Because some sizes depend on how many ports are attached to the engine, the capacity
 * functions take that count as an argument; [Router] supplies it.
 */
sealed interface PacketBuffer {
    /** Total buffer memory of the engine. */
    val totalCapacity: DataSize

    /**
     * Memory that is reserved, i.e. *not* available to the dynamically shared pool: per-port
     * guarantees and the multicast reservation. [Router] validates that `reserved(ports) <=`
     * [totalCapacity] for every engine.
     *
     * @param ports number of interfaces attached to the engine.
     */
    fun reserved(ports: Int): DataSize

    /**
     * Hardware limit on the depth of one egress queue holding multicast copies when it is the
     * only congested queue of the engine: the most it can hold whatever [QueueConfig.maxDepth]
     * says. Includes the slice reserved for multicast, if the buffer has one.
     *
     * @param ports number of interfaces attached to the engine.
     */
    fun multicastDepthCeiling(ports: Int): DataSize
}

/**
 * One on-chip memory pool per engine: a guaranteed minimum per port, an optional slice reserved
 * for multicast, and the rest dynamically shared by all ports and queues.
 *
 * To keep one congested port from taking everything, the chip applies a **dynamic
 * threshold**: a queue may grow to at most `alpha x (currently free shared memory)`. With a single
 * congested queue it settles at `alpha / (1 + alpha)` of the shared pool, i.e. ~1/2 for alpha = 1,
 * ~1/3 for alpha = 0.5, ~8/9 for alpha = 8. Smaller alpha = fairer, but less burst absorption
 * per queue. The shared pool is
 * ```
 * sharedPool = capacity - perPortGuaranteed x ports - multicastReserved
 * ```
 *
 * Example (52 ports):
 * ```
 * SharedBuffer(
 *     capacity = 12.megabytes,
 *     perPortGuaranteed = 32.kilobytes,   // 52 x 32 KB = 1.664 MB
 *     multicastReserved = 1.megabytes,    // shared pool = 12 - 1.664 - 1 = 9.336 MB
 * )
 * ```
 *
 * @property capacity total memory of the engine. Must be positive.
 * @property perPortGuaranteed minimum memory guaranteed to every attached port; zero = everything is shared.
 * @property alpha dynamic threshold factor (> 0). See class description.
 * @property multicastReserved slice set aside for multicast copies ("multicast buffer allocation");
 * zero = multicast competes freely for the shared pool.
 */
data class SharedBuffer(
    val capacity: DataSize = Defaults.SHARED_BUFFER_CAPACITY,
    val perPortGuaranteed: DataSize = Defaults.PER_PORT_GUARANTEED_BUFFER,
    val alpha: Double = Defaults.BUFFER_ALPHA,
    val multicastReserved: DataSize = DataSize.ZERO,
) : PacketBuffer {
    init {
        require(capacity > DataSize.ZERO) { "Shared buffer: capacity must be positive" }
        require(perPortGuaranteed >= DataSize.ZERO) { "Shared buffer: per-port guarantee must not be negative" }
        require(alpha > 0.0) { "Shared buffer: alpha must be positive" }
        require(multicastReserved in DataSize.ZERO..capacity) { "Shared buffer: multicast reservation not in [0, capacity]" }
    }

    override val totalCapacity get() = capacity

    /** `perPortGuaranteed x ports + multicastReserved`. */
    override fun reserved(ports: Int) = perPortGuaranteed * ports + multicastReserved

    /**
     * Size of the dynamically shared pool: [capacity] minus [reserved]. Negative if the
     * guarantees do not fit (which [Router] rejects).
     */
    fun sharedPool(ports: Int): DataSize = DataSize(capacity.bytes - reserved(ports).bytes)

    /**
     * The port's guarantee, the [multicastReserved] slice and `alpha / (1 + alpha)` of the [sharedPool].
     */
    override fun multicastDepthCeiling(ports: Int) =
        perPortGuaranteed + multicastReserved + DataSize(maxOf(0L, sharedPool(ports).bytes)) * (alpha / (1 + alpha))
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

    /** `ingressCapacity + egressCapacity`. */
    override val totalCapacity get() = ingressCapacity + egressCapacity

    /** Nothing is modelled as reserved. */
    override fun reserved(ports: Int) = DataSize.ZERO

    /** [multicastUsableCapacity]: multicast does not use the per-port VOQs. */
    override fun multicastDepthCeiling(ports: Int) = multicastUsableCapacity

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
    val buffer: PacketBuffer = SharedBuffer(),
) {
    init {
        require(id >= 0) { "Forwarding engine id must be >= 0" }
    }
}

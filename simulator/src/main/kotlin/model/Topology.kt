package sk.open.mnetcast.jungle.simulator.model

import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.DataSize
import sk.open.mnetcast.jungle.simulator.units.Length
import sk.open.mnetcast.jungle.simulator.units.bytes
import sk.open.mnetcast.jungle.simulator.units.sum
import kotlin.time.Duration
import kotlin.time.Duration.Companion.nanoseconds

/*
 * Static infrastructure / configuration part of the model. Nothing in this package
 * changes with traffic load; runtime state lives in sk.open.mnetcast.jungle.simulator.runtime and
 * refers to the static model only through ids ([RouterId], [InterfaceRef]).
 *
 * Containment hierarchy (solid lines) and id references ("~~> by id"):
 *
 *   Topology
 *    ├── Router ── RouterHardware ── MulticastReplication
 *    │     │              └───────── ForwardingEngine ── PacketBuffer
 *    │     ├── QosPolicy (router-wide)
 *    │     └── Slot ~~> ForwardingEngine by id
 *    │          └── NetworkInterface (optional QosPolicy override,
 *    │                                optional ~~> ForwardingEngine by id override)
 *    └── Link (InterfaceRef <-> InterfaceRef) ── LinkMedium (copper / fibre / wireless)
 *          ~~> LinkBundle by id (optional; parallel links aggregated into one logical link)
 *
 * A Slot is served by one ForwardingEngine (and its PacketBuffer), referenced by id;
 * an interface may override it. Engines are owned by RouterHardware rather than by
 * slots because the mapping is many-to-many in practice: several slots may share one
 * engine, and one slot may span several engines. Resolve with [Router.engineOf].
 *
 * All classes validate their invariants in `init`, so an invalid model cannot be
 * constructed - with or without the builder.
 */

/** Identifier of a router, unique within a [Topology]. A plain string, e.g. `"core1"`. */
typealias RouterId = String

/**
 * Globally unique reference to an interface, written as `router:interface`
 * (e.g. `core1:eth1/0`). Used by [Link] endpoints and by the runtime model.
 *
 * @property routerId id of the router owning the interface.
 * @property interfaceName [NetworkInterface.name] of the interface within that router.
 */
data class InterfaceRef(
    val routerId: RouterId,
    val interfaceName: String,
) {
    /** `router:interface`, the same form accepted by [parse]. */
    override fun toString() = "$routerId:$interfaceName"

    companion object {
        /**
         * Parses `"router:interface"`. The text is split at the **first** colon, so interface
         * names may contain colons but router ids may not.
         *
         * Example: `InterfaceRef.parse("core1:eth1/0") == InterfaceRef("core1", "eth1/0")`.
         *
         * @throws IllegalArgumentException if there is no colon or either part is blank.
         */
        fun parse(text: String): InterfaceRef {
            val router = text.substringBefore(':', missingDelimiterValue = "")
            val iface = text.substringAfter(':', missingDelimiterValue = "")
            require(router.isNotBlank() && iface.isNotBlank()) { "Expected 'router:interface', got '$text'" }
            return InterfaceRef(router, iface)
        }
    }
}

/**
 * A physical port of a router.
 *
 * The port's [egressRate] (its speed, or a lower port shaper) is the per-interface ceiling: the
 * multicast + background egress load of an interface must not exceed it
 * (`B_egress,j = sum of B_s <= egressRate`). The physical [speed] determines serialization delay
 * and the wire-rate packet rate.
 *
 * Example:
 * ```
 * NetworkInterface(name = "eth1/0", slot = 1, port = 0, speed = 100.gbps, mtu = 9216, description = "uplink")
 * ```
 *
 * @property name interface name, unique within the router (e.g. `eth1/0`, `et-0/0/1`). Must not be blank.
 * @property slot number of the [Slot] containing this interface; must equal the containing slot's number.
 * @property port port number within the slot (>= 0), unique within the slot.
 * @property speed physical line rate (positive), one direction.
 * @property mtu layer-3 MTU in bytes (68..65535). Affects maximum packet size and fragmentation.
 * @property qos interface-specific QoS policy; `null` = the router-wide [Router.qos] applies.
 * Use [Router.qosOf] to obtain the effective policy.
 * @property description free-form description. Informational only.
 * @property forwardingEngine id of the forwarding engine serving this port, for line cards with several
 * chips; `null` = the engine of the slot ([Slot.forwardingEngine]). Use [Router.engineOf] to resolve it.
 * @property shapingRate port shaper: the most the port sends in total, e.g. a 10G port sold as a
 * 2 Gbps service; `null` = the full [speed]. Positive and at most [speed]. Frames still leave at
 * [speed]; the shaper only spaces them out.
 * @property subscribers subscribers (households, users) behind an edge port: the size of the site it serves. Weights
 * the quality of its streams ([sk.open.mnetcast.jungle.simulator.runtime.MulticastIntent.viewers]) and how likely a site is to join a
 * channel. 0 = none or unknown (e.g. ports with a link, or a source). Not negative.
 * @property address IPv4 address of the interface in dotted form (e.g. `10.0.0.1`); `null` = unnumbered or unknown.
 * PIM picks among equal-cost upstream neighbors the one with the highest address
 * ([sk.open.mnetcast.jungle.simulator.settings.EcmpTieBreak.HIGHEST_NEIGHBOR]).
 * @property transitProvider name of the network outside the topology (an Internet transit or peering provider)
 * this port connects to; `null` for an ordinary port. A transit port has no link and no [subscribers]: it is where
 * unicast background traffic of that provider enters and leaves, not a site with endpoints.
 */
data class NetworkInterface(
    val name: String,
    val slot: Int,
    val port: Int,
    val speed: Bandwidth = Defaults.PORT_SPEED,
    val mtu: Int = Defaults.MTU,
    val qos: QosPolicy? = null,
    val description: String = "",
    val forwardingEngine: Int? = null,
    val shapingRate: Bandwidth? = null,
    val subscribers: Int = 0,
    val address: String? = null,
    val transitProvider: String? = null,
) {
    init {
        require(transitProvider == null || transitProvider.isNotBlank()) { "Interface $name: transit provider must not be blank" }
        require(transitProvider == null || subscribers == 0) { "Interface $name: a transit port has no subscribers" }
        require(name.isNotBlank()) { "Interface name must not be blank" }
        require(subscribers >= 0) { "Interface $name: subscribers must not be negative" }
        require(port >= 0) { "Interface $name: port must be >= 0" }
        require(speed > Bandwidth.ZERO) { "Interface $name: speed must be positive" }
        require(mtu in 68..65535) { "Interface $name: MTU $mtu out of range" }
        require(shapingRate == null || (shapingRate > Bandwidth.ZERO && shapingRate <= speed)) {
            "Interface $name: shaping rate $shapingRate not in (0, $speed]"
        }
    }

    /** `true` if the port connects to a [transitProvider]. */
    val isTransit: Boolean get() = transitProvider != null

    /** [address] as a 32-bit number, for comparing addresses; `null` without one. */
    val addressValue: Long? = address?.let(::ipv4Value)

    init {
        require(address == null || addressValue != null) { "Interface $name: '$address' is not an IPv4 address" }
    }

    /** Rate the port sends at in the long run: [shapingRate], or [speed] if the port is not shaped. */
    val egressRate: Bandwidth get() = shapingRate ?: speed

    /**
     * Size of the frame this port sends for a layer-3 [packet]: `packet + `[Defaults.L2_OVERHEAD] (untagged
     * Ethernet header and FCS). VLAN tags, MPLS labels or tunnel headers are not modelled: they change the
     * serialization by nanoseconds.
     *
     * Example: a 1400 B IP packet is a 1418 B frame.
     */
    fun frameSize(packet: DataSize): DataSize = packet + Defaults.L2_OVERHEAD

    /** Largest frame this port sends: [mtu] + [Defaults.L2_OVERHEAD]. */
    val maxFrameSize: DataSize get() = frameSize(mtu.bytes)

    /**
     * Time to send the frame of a layer-3 [packet] out of this port, first bit to last bit:
     * `frameSize(packet) * 8 / speed`. The preamble is not included.
     *
     * Example: a 1482 B packet (1500 B frame) on a 10G port takes 1.2 us.
     */
    fun serializationDelay(packet: DataSize): Duration = speed.serializationDelay(frameSize(packet))
}

/**
 * A line-card slot of a router, holding interfaces.
 *
 * Fixed-configuration boxes can be modelled with one or a few "virtual" slots
 * (e.g. slot 0 for access ports, slot 1 for uplinks).
 *
 * Example:
 * ```
 * Slot(
 *     number = 1,
 *     lineCard = "36x100G",
 *     interfaces = List(36) { NetworkInterface("eth1/$it", slot = 1, port = it, speed = 100.gbps) },
 *     forwardingEngine = 1,
 * )
 * ```
 *
 * @property number slot number (>= 0), unique within the router.
 * @property lineCard line-card type label. Informational only.
 * @property interfaces ports of this slot. Every interface's [NetworkInterface.slot] must equal [number];
 * port numbers must be unique.
 * @property forwardingEngine id of the forwarding engine serving this slot's ports, unless an interface
 * overrides it. Must refer to an engine in [RouterHardware.forwardingEngines] (checked by [Router]).
 */
data class Slot(
    val number: Int,
    val lineCard: String = Defaults.LINE_CARD,
    val interfaces: List<NetworkInterface> = emptyList(),
    val forwardingEngine: Int = Defaults.FORWARDING_ENGINE_ID,
) {
    init {
        require(number >= 0) { "Slot number must be >= 0" }
        interfaces.forEach { require(it.slot == number) { "Interface ${it.name} declares slot ${it.slot}, but is in slot $number" } }
        requireUnique(interfaces.map { it.port }) { "Slot $number: duplicate port numbers $it" }
    }
}

/**
 * A router: hardware capabilities, QoS configuration and its slots/interfaces.
 *
 * Validation on construction:
 * - slot numbers and interface names are unique,
 * - every interface resolves to an existing forwarding engine,
 * - every engine's reserved buffer memory fits into its capacity
 *   (see [PacketBuffer.reserved]).
 *
 * Example (normally you would use the builder instead):
 * ```
 * Router(
 *     id = "edge1",
 *     hardware = RouterHardware(switchFabricBandwidth = 1.28.tbps, forwardingRate = 960.mpps),
 *     slots = listOf(Slot(0, interfaces = List(48) { NetworkInterface("eth0/$it", 0, it) })),
 * )
 * ```
 *
 * @property id identifier unique within the topology. Must not be blank.
 * @property hardware forwarding-plane capabilities.
 * @property qos router-wide QoS policy, applied to every interface without its own policy.
 * @property slots line-card slots with their interfaces.
 * @property rendezvousPointCandidate whether the router is configured as a candidate rendezvous point
 * (C-RP / static RP), i.e. whether a stream's shared tree may be rooted here. Only candidates can be chosen
 * as [sk.open.mnetcast.jungle.simulator.runtime.MulticastIntent.rendezvousPoint]; see [Topology.rendezvousPointCandidates].
 * @property site the building (point of presence) the router stands in; routers of one site share premises,
 * power and the cable routes out of it, and links between them are short in-building links. `null` = unknown.
 */
data class Router(
    val id: RouterId,
    val hardware: RouterHardware = RouterHardware(),
    val qos: QosPolicy = QosPolicy.DEFAULT,
    val slots: List<Slot> = emptyList(),
    val rendezvousPointCandidate: Boolean = false,
    val site: String? = null,
) {
    /** All interfaces of all slots, in slot order. */
    val interfaces: List<NetworkInterface> = slots.flatMap { it.interfaces }

    // Lookup indices, built once: a router is immutable.
    private val interfaceByName: Map<String, NetworkInterface> = interfaces.associateBy { it.name }
    private val slotEngine: Map<Int, Int> = slots.associate { it.number to it.forwardingEngine }
    private val interfacesByEngine: Map<Int, List<NetworkInterface>> =
        slots
            .flatMap { slot -> slot.interfaces.map { (it.forwardingEngine ?: slot.forwardingEngine) to it } }
            .groupBy({ it.first }, { it.second })

    init {
        require(id.isNotBlank()) { "Router id must not be blank" }
        require(site == null || site.isNotBlank()) { "Router $id: site must not be blank" }
        requireUnique(slots.map { it.number }) { "Router $id: duplicate slot numbers $it" }
        requireUnique(interfaces.map { it.name }) { "Router $id: duplicate interface names $it" }
        val engineIds = hardware.forwardingEngines.map { it.id }.toSet()
        for ((_, _, slotInterfaces, slotForwardingEngine) in slots) {
            for (iface in slotInterfaces) {
                val engine = iface.forwardingEngine ?: slotForwardingEngine
                require(engine in engineIds) { "Router $id: interface ${iface.name} refers to unknown forwarding engine $engine" }
            }
        }
        for ((fwEngineId, buffer) in hardware.forwardingEngines) {
            val ports = interfacesOn(fwEngineId)
            val reserved = buffer.reserved(ports.size)
            val total = buffer.totalCapacity
            require(reserved <= total) { "Router $id, engine $fwEngineId: reserved buffer $reserved exceeds capacity $total" }
        }
    }

    /** The interface named [name], or `null` if there is none. */
    fun interfaceOrNull(name: String): NetworkInterface? = interfaceByName[name]

    /**
     * The interface named [name].
     *
     * @throws NoSuchElementException if there is none.
     */
    fun interfaceNamed(name: String): NetworkInterface =
        interfaceOrNull(name) ?: throw NoSuchElementException("Router $id has no interface '$name'")

    /** `true` if [iface] is one of this router's [interfaces] (by name lookup, not a scan). */
    private fun owns(iface: NetworkInterface): Boolean = interfaceByName[iface.name] == iface

    /** Builds an [InterfaceRef] for [interfaceName] on this router (the interface is not checked to exist). */
    fun ref(interfaceName: String) = InterfaceRef(id, interfaceName)

    /**
     * Forwarding engine serving [iface]: the interface's own [NetworkInterface.forwardingEngine]
     * if set, otherwise its slot's [Slot.forwardingEngine].
     */
    fun engineOf(iface: NetworkInterface): ForwardingEngine = hardware.engine(iface.forwardingEngine ?: slotEngine.getValue(iface.slot))

    /** All interfaces served by the forwarding engine [engineId]. */
    fun interfacesOn(engineId: Int): List<NetworkInterface> = interfacesByEngine[engineId].orEmpty()

    /**
     * Capacity of the fabric links of forwarding engine [engineId]: the speed of its ports times
     * [RouterHardware.fabricSpeedup]. Bounds what this engine can send into (or receive from) the
     * fabric, independently of the fabric core ([RouterHardware.switchFabricBandwidth]).
     *
     * Example: 18 x 100G ports with speedup 1.5 give 2.7 Tbps.
     */
    fun fabricUplinkOf(engineId: Int): Bandwidth = interfacesOn(engineId).map { it.speed }.sum() * hardware.fabricSpeedup

    /** `true` if a packet from [ingress] to [egress] crosses the switch fabric, i.e. the ports are on different forwarding engines. */
    fun crossesFabric(
        ingress: NetworkInterface,
        egress: NetworkInterface,
    ): Boolean = engineOf(ingress).id != engineOf(egress).id

    /**
     * Time a layer-3 [packet] spends passing through this router from [ingress] to [egress]
     * when nothing is queued: from the last bit received on [ingress] to the last bit sent on
     * [egress].
     *
     * ```
     * latency = baselineLatency + (fabricLatency if the ports are on different engines)
     *
     * store-and-forward:  latency + egress serialization
     * cut-through:        latency + max(0, egress serialization - ingress serialization)
     * ```
     * Cut-through needs an egress port that is not faster than the ingress port; with a faster
     * egress the packet is stored and forwarded. Serializations include the Ethernet framing
     * ([NetworkInterface.frameSize]).
     *
     * Summed along a path together with [Link.delay], this gives the delay from the last bit
     * received by the first router to the last bit sent by the last one; queueing comes on top
     * (see [queueingDelayBound]).
     *
     * Examples for a 1482 B packet (1500 B frame):
     * - store-and-forward, 10G -> 10G, same engine, 800 ns latency: 0.8 + 1.2 = 2.0 us,
     * - cut-through, 100G -> 10G, 350 ns latency: 0.35 + (1.2 - 0.12) = 1.43 us,
     * - cut-through, 10G -> 100G: falls back to store-and-forward, 0.35 + 0.12 = 0.47 us.
     *
     * @param ingress interface of this router the packet arrives on.
     * @param egress interface of this router the packet leaves on.
     * @param packet layer-3 packet size, e.g. [sk.open.mnetcast.jungle.simulator.runtime.MulticastStream.packetSize].
     */
    fun transitDelay(
        ingress: NetworkInterface,
        egress: NetworkInterface,
        packet: DataSize,
    ): Duration {
        require(owns(ingress) && owns(egress)) {
            "Router $id: ${ingress.name} and ${egress.name} are not both its interfaces"
        }
        val latency = hardware.baselineLatency + if (crossesFabric(ingress, egress)) hardware.fabricLatency else Duration.ZERO
        val egressSerialization = egress.serializationDelay(packet)
        val cutThrough = hardware.switchingMode == SwitchingMode.CUT_THROUGH && egress.speed <= ingress.speed
        return if (cutThrough) {
            latency + maxOf(Duration.ZERO, egressSerialization - ingress.serializationDelay(packet))
        } else {
            latency + egressSerialization
        }
    }

    /**
     * [transitDelay] of a multicast copy: plus the [MulticastReplication.softwareLatency] of a router that
     * replicates in software.
     */
    fun multicastTransitDelay(
        ingress: NetworkInterface,
        egress: NetworkInterface,
        packet: DataSize,
    ): Duration = transitDelay(ingress, egress, packet) + (hardware.replication.softwareLatency ?: Duration.ZERO)

    /**
     * Most the copy of a multicast [packet] for [egress] waits for the other copies made before it, when the
     * copies are made one after another. [outgoing] are all ports the packet is replicated to, [egress] among them.
     *
     * | Replication                              | Copies made one after another               | Skew                                        |
     * |------------------------------------------|---------------------------------------------|---------------------------------------------|
     * | software ([MulticastReplication.isSoftware]) | all, on the CPU at [MulticastReplication.rate] | `(fan-out − 1) / rate`                   |
     * | [ReplicationArchitecture.INGRESS]        | those to other engines than [ingress]'s, sent into the fabric | `(remote copies − 1) x frame / fabric uplink` |
     * | otherwise                                | none: copies are made in parallel           | 0                                           |
     *
     * For INGRESS the skew applies only to [egress] ports on another engine; copies to the ingress engine's own
     * ports do not wait for the fabric. The frame is serialized at the ingress engine's [fabricUplinkOf].
     *
     * Example: INGRESS replication of 1500 B frames to 8 remote ports over a 400 Gbps fabric uplink: the last
     * copy leaves 7 x 30 ns = 210 ns after the first.
     */
    fun replicationSkew(
        ingress: NetworkInterface,
        egress: NetworkInterface,
        outgoing: Collection<NetworkInterface>,
        packet: DataSize,
    ): Duration {
        require(egress in outgoing) { "Router $id: ${egress.name} is not among the outgoing ports" }
        val replication = hardware.replication
        if (replication.isSoftware) {
            return ((outgoing.size - 1) * NANOS_PER_SECOND / replication.rate.packetsPerSecond).nanoseconds
        }
        if (replication.architecture != ReplicationArchitecture.INGRESS) return Duration.ZERO
        val ingressEngine = engineOf(ingress).id
        if (engineOf(egress).id == ingressEngine) return Duration.ZERO
        val remote = outgoing.count { engineOf(it).id != ingressEngine }
        return fabricUplinkOf(ingressEngine).serializationDelay(ingress.frameSize(packet)) * (remote - 1)
    }

    /** Effective QoS policy of [iface]: its own [NetworkInterface.qos], or the router-wide [qos]. */
    fun qosOf(iface: NetworkInterface): QosPolicy = iface.qos ?: qos

    /**
     * Depth that [queue] on [iface] can actually reach with multicast copies in it: the configured
     * [QueueConfig.maxDepth], capped by [PacketBuffer.multicastDepthCeiling] of the port's forwarding
     * engine. With no configured limit, the buffer's limit alone.
     *
     * Example: `maxDepth = 2 MB` on a [VoqBuffer] with [MulticastQueueing.EGRESS] and
     * `egressCapacity = 1 MB` gives 1 MB.
     *
     * @param iface an interface of this router.
     * @param queue a queue of [iface]'s effective QoS policy ([qosOf]).
     */
    fun effectiveQueueDepth(
        iface: NetworkInterface,
        queue: QueueConfig,
    ): DataSize {
        require(queue in qosOf(iface).queues) { "Router $id: queue ${queue.name} is not in the QoS policy of ${iface.name}" }
        val engine = engineOf(iface)
        val ceiling = engine.buffer.multicastDepthCeiling(interfacesOn(engine.id).size)
        return queue.maxDepth?.let { minOf(it, ceiling) } ?: ceiling
    }

    /**
     * Rate [queue] on [iface] is guaranteed to be served at whatever the other queues do: the lower
     * bound of how fast its backlog drains.
     *
     * Starting from the port's [NetworkInterface.egressRate] `R`:
     * - the queues served before it ([QosPolicy.servedBefore]) take their shaped rates
     *   ([QueueConfig.shapedRate]); if any of them is **not shaped** it can take the whole port, and the
     *   guaranteed rate is zero,
     * - a priority queue gets what is left,
     * - a weighted queue gets its share of what is left,
     * - finally the queue's own shaper caps the result.
     *
     * The weighted share depends on the scheduler. DWRR weights are bytes, so the share is
     * `weight / sum of weights`. WRR weights are packets, so a queue of small packets gets less: in the
     * worst case every other weighted queue sends frames of [NetworkInterface.maxFrameSize], and the share is
     * ```
     * weight x frame(packetSize) / (weight x frame(packetSize) + sum of other weights x maxFrameSize)
     * ```
     *
     * Example: the default policy on a 10G port. Network control (priority, shaped to 5 %) gets
     * 0.5 Gbps; multicast video (DWRR weight 50 of 100) gets `(10 - 0.5) x 0.5` = 4.75 Gbps. Under WRR with
     * 1500 B MTU and 500 B video packets it gets `9.5 x 50 x 518 / (50 x 518 + 50 x 1518)` = 2.42 Gbps.
     *
     * @param iface an interface of this router.
     * @param queue a queue of [iface]'s effective QoS policy ([qosOf]).
     * @param packetSize smallest layer-3 packet of [queue]'s traffic; matters only for WRR. Default: the MTU,
     * which gives the same share as DWRR.
     */
    fun minimumServiceRate(
        iface: NetworkInterface,
        queue: QueueConfig,
        packetSize: DataSize = iface.mtu.bytes,
    ): Bandwidth {
        val policy = qosOf(iface)
        requireQueueOf(policy, queue, iface)
        val port = iface.egressRate
        val before = policy.servedBefore(queue)
        val left =
            if (before.all { it.isShaped }) {
                maxOf(Bandwidth.ZERO, port - before.map { it.shapedRate(port) }.sum())
            } else {
                Bandwidth.ZERO
            }
        val share =
            when {
                policy.isPriority(queue) -> {
                    left
                }

                policy.scheduler == SchedulerAlgorithm.WRR -> {
                    val own = queue.weight * iface.frameSize(packetSize).bytes.toDouble()
                    val others = policy.weightedQueues.filter { it != queue }.sumOf { it.weight } * iface.maxFrameSize.bytes.toDouble()
                    left * (own / (own + others))
                }

                else -> {
                    left * (queue.weight.toDouble() / policy.weightedQueues.sumOf { it.weight })
                }
            }
        return minOf(share, queue.shapedRate(port))
    }

    /**
     * Rate [queue] on [iface] actually gets while the queues offer [demand] (rates by queue id; missing = idle):
     * the work-conserving share, which uses capacity the other queues leave idle. [minimumServiceRate] is the
     * same with every other queue busy, so this is never lower.
     *
     * - The queues served before it ([QosPolicy.servedBefore]) take what they offer, up to their shapers.
     * - A priority queue gets what is left.
     * - The weighted queues share what is left max-min fairly by weight (water-filling): a queue offering less
     *   than its share keeps only what it offers, and the rest goes to the others in proportion to their
     *   weights. [queue] itself is treated as offering as much as it can take, so the result is the capacity
     *   available to it (compare it with its own demand to see whether it is overloaded).
     * - Finally the queue's own shaper caps the result.
     *
     * Weights are bytes for DWRR; for WRR they are packets, turned into bytes with each queue's packet size
     * from [packetSizes] (missing = the MTU).
     *
     * Example: the default policy on a 10G port with 6 Gbps of video (weight 50), 1 Gbps of best effort
     * (weight 50) and idle network control: video can get 9 Gbps, while its guaranteed rate is 4.75 Gbps.
     *
     * @param iface an interface of this router.
     * @param queue a queue of [iface]'s effective QoS policy ([qosOf]).
     * @param demand offered rate of each queue of the port, by queue id.
     * @param packetSizes typical layer-3 packet of each queue, by queue id; matters only for WRR.
     */
    fun workConservingServiceRate(
        iface: NetworkInterface,
        queue: QueueConfig,
        demand: Map<Int, Bandwidth>,
        packetSizes: Map<Int, DataSize> = emptyMap(),
    ): Bandwidth {
        val rates = ServiceRates(this, iface)
        require(queue in rates.queues) { "Router $id: queue ${queue.name} is not in the QoS policy of ${iface.name}" }
        val offered = LongArray(rates.queues.size) { (demand[rates.queues[it].id] ?: Bandwidth.ZERO).bitsPerSecond }
        val sizes = LongArray(rates.queues.size) { (packetSizes[rates.queues[it].id] ?: iface.mtu.bytes).bytes }
        return Bandwidth(rates.rate(rates.queues.indexOf(queue), offered, sizes))
    }

    /** Fails unless [queue] is one of [policy]'s queues, the policy of [iface]. */
    private fun requireQueueOf(
        policy: QosPolicy,
        queue: QueueConfig,
        iface: NetworkInterface,
    ) {
        // The identity check first: callers pass the policy's own queue, and a data-class comparison is slow.
        require(policy.queues.any { it === queue } || queue in policy.queues) {
            "Router $id: queue ${queue.name} is not in the QoS policy of ${iface.name}"
        }
    }

    /**
     * Longest a packet of [queue] can wait for a frame of another queue that is already being sent:
     * schedulers do not interrupt a frame, so this is one [NetworkInterface.maxFrameSize] at the port
     * speed. Zero if the policy has no other queue.
     *
     * Example: 9216 B MTU on a 100G port, 18 B overhead: 739 ns.
     *
     * @param iface an interface of this router.
     * @param queue a queue of [iface]'s effective QoS policy ([qosOf]).
     */
    fun nonPreemptionDelay(
        iface: NetworkInterface,
        queue: QueueConfig,
    ): Duration {
        val policy = qosOf(iface)
        requireQueueOf(policy, queue, iface)
        return if (policy.queues.size > 1) iface.speed.serializationDelay(iface.maxFrameSize) else Duration.ZERO
    }

    /**
     * Upper bound of the queueing delay in [queue] on [iface] for traffic that never has more than
     * [burst] waiting above its long-term [rate] and, if [peakRate] is given, never sends faster than
     * [peakRate] apart from one packet of [maxPacket]. That is the arrival curve
     * `min(maxPacket + peakRate x t, burst + rate x t)`, e.g. the sums over the streams classified into
     * the queue. With `R` = [minimumServiceRate] and `T` = [nonPreemptionDelay]:
     * ```
     * no peak rate:       T + burst / R
     * peakRate <= R:      T + maxPacket / R
     * peakRate >  R:      T + (burst - maxPacket) / R x (peakRate - R) / (peakRate - rate) + maxPacket / R
     * ```
     * This is the delay bound of a token-bucket flow through a rate-latency server (the IntServ
     * guaranteed-service bound). It is [Duration.INFINITE] when [rate] exceeds [minimumServiceRate] (the
     * backlog grows without limit) or the guaranteed rate is zero (an unshaped queue is served first).
     *
     * Bursts of the shaped queues served first are not modelled: they are assumed to send at most
     * one frame at a time above their shaped rate. A DWRR round can also add up to one quantum of
     * each other weighted queue, which is not included.
     *
     * Example: 64 kB of burst in the multicast-video queue of the default policy on a 10G port:
     * 1.2 us + 64 kB / 4.75 Gbps = 109 us. With a 10 Gbps peak rate, 2 Gbps rate and 1000 B packets:
     * 1.2 us + 63 kB / 4.75 Gbps x 5.25 / 8 + 1000 B / 4.75 Gbps = 72.5 us.
     *
     * @param iface an interface of this router.
     * @param queue a queue of [iface]'s effective QoS policy ([qosOf]).
     * @param burst the most data of the queue's traffic that arrives above its long-term rate.
     * @param rate long-term rate of the queue's traffic; [Bandwidth.ZERO] if only the burst is known.
     * @param peakRate the fastest the queue's traffic arrives; `null` = no limit. At least [rate].
     * @param maxPacket the data that can arrive at once on top of [peakRate]; at most [burst]. Used only
     * with [peakRate].
     * @param packetSize smallest layer-3 packet of the queue's traffic, for the WRR share of
     * [minimumServiceRate]. Default: the MTU.
     * @param serviceRate rate `R` the queue is served at. Default: [minimumServiceRate], which gives the
     * guaranteed bound; with [workConservingServiceRate] the bound holds as long as the other queues stay at
     * the demand it was computed for.
     */
    fun queueingDelayBound(
        iface: NetworkInterface,
        queue: QueueConfig,
        burst: DataSize,
        rate: Bandwidth = Bandwidth.ZERO,
        peakRate: Bandwidth? = null,
        maxPacket: DataSize = DataSize.ZERO,
        packetSize: DataSize = iface.mtu.bytes,
        serviceRate: Bandwidth = minimumServiceRate(iface, queue, packetSize),
    ): Duration {
        require(peakRate == null || peakRate >= rate) { "Peak rate $peakRate below rate $rate" }
        require(maxPacket <= burst) { "Max packet $maxPacket above burst $burst" }
        if (serviceRate == Bandwidth.ZERO || rate > serviceRate) return Duration.INFINITE
        val latency = nonPreemptionDelay(iface, queue)
        return when {
            peakRate == null -> {
                latency + serviceRate.serializationDelay(burst)
            }

            peakRate <= serviceRate -> {
                latency + serviceRate.serializationDelay(maxPacket)
            }

            else -> {
                val share = (peakRate - serviceRate) / (peakRate - rate)
                latency + serviceRate.serializationDelay(DataSize(burst.bytes - maxPacket.bytes)) * share +
                    serviceRate.serializationDelay(maxPacket)
            }
        }
    }
}

/**
 * Point-to-point, full-duplex link between two router interfaces.
 *
 * The usable capacity is the slower of the two port speeds ([Topology.capacityOf]).
 * Endpoints are unordered: `a` and `b` are just the two ends.
 *
 * The one-way [delay] is computed from [length] by the [medium]; each medium (copper, fibre,
 * wireless) has its own formula, see [LinkMedium].
 *
 * Example:
 * ```
 * Link(
 *     id = "core1-core2",
 *     a = InterfaceRef("core1", "eth1/0"),
 *     b = InterfaceRef("core2", "eth1/0"),
 *     length = 40.kilometers,
 *     medium = SingleModeFibre(),
 * ).delay   // 195.9 us
 * ```
 *
 * @property id identifier unique within the topology.
 * @property a one endpoint.
 * @property b the other endpoint; must be on a different router than [a].
 * @property length route length of the cable, or ground distance between the ends of a wireless link.
 * Not negative and at most [LinkMedium.maxLength] of the medium.
 * @property medium transmission medium; determines how [length] translates into [delay].
 * @property bundle id of the [LinkBundle] this link is a member of; `null` = standalone link. Not blank.
 * @property metric routing cost (IGP metric) of sending from [a] to [b], in `1..`[MAX_METRIC]; `null` =
 * derived from the link capacity ([autoMetric], see [Topology.metricOf]). Members of one bundle must
 * have the same metrics, because the bundle is a single routing adjacency.
 * @property reverseMetric routing cost of sending from [b] to [a]; `null` = the same as [metric].
 * Asymmetric metrics change multicast trees: a router chooses the interface it accepts a stream on
 * (RPF) by its own route *towards* the source, i.e. against the direction the stream flows.
 */
data class Link(
    val id: String,
    val a: InterfaceRef,
    val b: InterfaceRef,
    val length: Length = Defaults.LINK_LENGTH,
    val medium: LinkMedium = Defaults.LINK_MEDIUM,
    val bundle: String? = null,
    val metric: Int? = null,
    val reverseMetric: Int? = null,
) {
    init {
        require(a.routerId != b.routerId) { "Link $id: both ends on router ${a.routerId}" }
        require(bundle == null || bundle.isNotBlank()) { "Link $id: bundle id must not be blank" }
        require(metric == null || metric in 1..MAX_METRIC) { "Link $id: metric $metric not in 1..$MAX_METRIC" }
        require(reverseMetric == null || reverseMetric in 1..MAX_METRIC) {
            "Link $id: reverse metric $reverseMetric not in 1..$MAX_METRIC"
        }
        require(length >= Length.ZERO) { "Link $id: length must not be negative" }
        medium.maxLength?.let { max ->
            require(length <= max) { "Link $id: length $length exceeds $max supported by $medium" }
        }
    }

    /** One-way delay of the link: [LinkMedium.delay] over its [length]. Computed once: a link is immutable. */
    val delay: Duration = medium.delay(length)

    /** Both endpoints, `[a, b]`. */
    val endpoints: List<InterfaceRef> get() = listOf(a, b)

    /**
     * The opposite endpoint of [ref].
     *
     * @throws IllegalArgumentException if [ref] is not an endpoint of this link.
     */
    fun otherEnd(ref: InterfaceRef): InterfaceRef =
        when (ref) {
            a -> b
            b -> a
            else -> throw IllegalArgumentException("$ref is not an endpoint of link $id")
        }

    /**
     * The end of this link on router [routerId].
     *
     * @throws IllegalArgumentException if the link does not touch [routerId].
     */
    fun endOn(routerId: RouterId): InterfaceRef =
        when (routerId) {
            a.routerId -> a
            b.routerId -> b
            else -> throw IllegalArgumentException("Link $id does not touch router $routerId")
        }

    /**
     * The configured metric for sending from router [routerId] over this link: [metric] from the [a] side,
     * [reverseMetric] (or [metric]) from the [b] side; `null` if not configured.
     *
     * @throws IllegalArgumentException if the link does not touch [routerId].
     */
    fun configuredMetricFrom(routerId: RouterId): Int? =
        when (endOn(routerId)) {
            a -> metric
            else -> reverseMetric ?: metric
        }

    companion object {
        /** Largest metric: the IS-IS wide-metric maximum, 2^24 - 1. */
        const val MAX_METRIC = 16_777_215

        /**
         * Automatic metric of a link or bundle with [capacity], like OSPF / IS-IS auto-cost:
         * `reference / capacity`, rounded down, at least 1 and at most [MAX_METRIC].
         *
         * Example with the default 1 Tbps reference: 10 Gbps = 100, 2 x 10 Gbps bundle = 50, 400 Gbps = 2.
         *
         * @param capacity positive capacity.
         * @param reference capacity that costs 1.
         */
        fun autoMetric(
            capacity: Bandwidth,
            reference: Bandwidth = Defaults.REFERENCE_BANDWIDTH,
        ): Int {
            require(capacity > Bandwidth.ZERO) { "Capacity must be positive" }
            return (reference.bitsPerSecond / capacity.bitsPerSecond).coerceIn(1L, MAX_METRIC.toLong()).toInt()
        }
    }
}

/**
 * Link aggregation group (LAG; IEEE 802.1AX / LACP, e.g. `ae0`, `Bundle-Ether1`, `Port-channel1`):
 * parallel [Link]s between the same two routers, used as one logical link.
 *
 * A bundle is not declared on its own: its members carry its id in [Link.bundle] and the
 * topology groups them ([Topology.bundles]). Members may differ in port speed, length and
 * medium (e.g. two diverse fibre routes).
 *
 * Traffic is spread over the members by hashing packet headers, so one flow - e.g. one
 * multicast (S,G) stream - always stays on a single member. The bundle's aggregate capacity
 * ([Topology.capacityOf]) is the sum of its members, but a single flow is limited to the
 * capacity of the member it hashes to.
 *
 * Usually declared with the builder:
 * ```
 * bundle("core1", "core2", id = "core1-core2-ae0") {
 *     length = 200.meters
 *     members("eth1/0" to "eth1/0", "eth2/0" to "eth2/0")
 * }
 * ```
 *
 * @property id bundle id, unique within the topology.
 * @property members member links: not empty, all with [Link.bundle] = [id], all between the same two routers.
 */
data class LinkBundle(
    val id: String,
    val members: List<Link>,
) {
    init {
        require(members.isNotEmpty()) { "Bundle $id: no member links" }
        require(members.all { it.bundle == id }) { "Bundle $id: every member link must have bundle = '$id'" }
        val pairs = members.map { setOf(it.a.routerId, it.b.routerId) }.toSet()
        require(pairs.size == 1) { "Bundle $id: member links connect different router pairs $pairs" }
        for (router in pairs.single()) {
            val metrics = members.map { it.configuredMetricFrom(router) }.toSet()
            require(metrics.size == 1) { "Bundle $id: members have different metrics $metrics from $router" }
        }
    }

    /** The two routers connected by the bundle. */
    val routers: Set<RouterId> get() = members.first().let { setOf(it.a.routerId, it.b.routerId) }

    /** Worst-case one-way delay: that of the slowest member (members on diverse routes differ). */
    val delay: Duration get() = members.maxOf { it.delay }

    /** `true` if either end of the bundle is on router [routerId]. */
    fun connects(routerId: RouterId) = routerId in routers
}

/**
 * The whole static network: routers and the links between them.
 *
 * Validation on construction:
 * - router ids and link ids are unique,
 * - every link endpoint refers to an existing router and interface,
 * - every interface is used by at most one link,
 * - links of one bundle all connect the same two routers ([LinkBundle]).
 *
 * Interfaces without a link are edge ports (sources, receivers, hosts).
 *
 * Usually created with the builder:
 * ```
 * val topo = topology("lab") {
 *     router("r1") { slot(0) { ports(4, 10.gbps) } }
 *     router("r2") { slot(0) { ports(4, 10.gbps) } }
 *     link("r1:eth0/0", "r2:eth0/0")
 * }
 * topo.interfaceAt(InterfaceRef.parse("r1:eth0/0")).speed   // 10 Gbps
 * ```
 *
 * @property name topology name; runtime snapshots refer to it ([sk.open.mnetcast.jungle.simulator.runtime.NetworkState.topologyName]).
 * @property routers all routers.
 * @property links all links, including bundle members.
 */
data class Topology(
    val name: String,
    val routers: List<Router>,
    val links: List<Link>,
) {
    // Lookup indices, built once: a topology is immutable.
    private val routerById: Map<RouterId, Router> = routers.associateBy { it.id }
    private val linkByEndpoint: Map<InterfaceRef, Link> = links.flatMap { link -> link.endpoints.map { it to link } }.toMap()

    init {
        requireUnique(routers.map { it.id }) { "Duplicate router ids $it" }
        requireUnique(links.map { it.id }) { "Duplicate link ids $it" }
        for (link in links) {
            for (ref in link.endpoints) {
                val router = requireNotNull(routerById[ref.routerId]) { "Link ${link.id}: unknown router '${ref.routerId}'" }
                requireNotNull(router.interfaceOrNull(ref.interfaceName)) { "Link ${link.id}: unknown interface '$ref'" }
            }
        }
        requireUnique(links.flatMap { it.endpoints }) { "Interfaces used by more than one link: $it" }
        links.flatMap { it.endpoints }.filter { interfaceAt(it).isTransit }.let { transit ->
            require(transit.isEmpty()) { "Transit ports $transit must not have links" }
        }
    }

    /** All link bundles, grouped from [Link.bundle] of [links], in order of their first member. */
    val bundles: List<LinkBundle> =
        links
            .filter { it.bundle != null }
            .groupBy { it.bundle!! }
            .map { (id, members) -> LinkBundle(id, members) }

    private val bundleById: Map<String, LinkBundle> = bundles.associateBy { it.id }

    /** The bundle with [id], or `null` if there is none. */
    fun bundleOrNull(id: String): LinkBundle? = bundleById[id]

    /** The bundle [link] is a member of, or `null` if it is standalone. */
    fun bundleOf(link: Link): LinkBundle? = link.bundle?.let(::bundleOrNull)

    /** The router with [id], or `null` if there is none. */
    fun routerOrNull(id: RouterId): Router? = routerById[id]

    /**
     * The router with [id].
     *
     * @throws NoSuchElementException if there is none.
     */
    fun router(id: RouterId): Router = routerOrNull(id) ?: throw NoSuchElementException("Unknown router '$id'")

    /**
     * The interface referenced by [ref].
     *
     * @throws NoSuchElementException if the router or interface does not exist.
     */
    fun interfaceAt(ref: InterfaceRef): NetworkInterface = router(ref.routerId).interfaceNamed(ref.interfaceName)

    /** Routers that may be rendezvous points ([Router.rendezvousPointCandidate]): the choices of an RP-placement action. */
    val rendezvousPointCandidates: List<RouterId> = routers.filter { it.rendezvousPointCandidate }.map { it.id }

    /** The link attached to [ref], or `null` if it is an edge port. */
    fun linkAt(ref: InterfaceRef): Link? = linkByEndpoint[ref]

    /** Every interface of every router, numbered: [routers] in order, each with its interfaces in order. */
    internal val interfaceRefs: List<InterfaceRef> by lazy(LazyThreadSafetyMode.PUBLICATION) {
        routers.flatMap { router -> router.interfaces.map { router.ref(it.name) } }
    }

    /** The interface of each number of [interfaceRefs]. */
    internal val numberedInterfaces: List<NetworkInterface> by lazy(LazyThreadSafetyMode.PUBLICATION) { interfaceRefs.map(::interfaceAt) }

    private val interfaceNumbers: Map<InterfaceRef, Int> by lazy(LazyThreadSafetyMode.PUBLICATION) {
        HashMap<InterfaceRef, Int>(interfaceRefs.size * 2).apply { interfaceRefs.forEachIndexed { i, ref -> put(ref, i) } }
    }
    private val routerNumbers: Map<RouterId, Int> = routers.withIndex().associate { (i, router) -> router.id to i }

    /** Number of [ref] in [interfaceRefs]; -1 if it is not an interface of this topology. */
    internal fun interfaceNumber(ref: InterfaceRef): Int = interfaceNumbers[ref] ?: -1

    /** Position of router [id] in [routers]; -1 if there is none. */
    internal fun routerNumber(id: RouterId): Int = routerNumbers[id] ?: -1

    /**
     * `true` if [ref] is an endpoint port: no link and no [NetworkInterface.transitProvider]. Sources, receivers
     * and the sites behind them sit on such ports.
     */
    fun isEndpointPort(ref: InterfaceRef): Boolean = linkAt(ref) == null && !interfaceAt(ref).isTransit

    /** Ports that connect to a [NetworkInterface.transitProvider], in router and interface order. */
    val transitPorts: List<InterfaceRef>
        get() = routers.flatMap { r -> r.interfaces.filter { it.isTransit }.map { r.ref(it.name) } }

    /** Usable capacity of [link]: the slower of its two ports. */
    fun capacityOf(link: Link): Bandwidth = minOf(interfaceAt(link.a).speed, interfaceAt(link.b).speed)

    /**
     * Aggregate capacity of [bundle]: the sum of its members' capacities. A single flow can use
     * only one member, see [LinkBundle].
     */
    fun capacityOf(bundle: LinkBundle): Bandwidth = bundle.members.map { capacityOf(it) }.sum()

    /**
     * Routing cost of sending from router [from] over [link]. A bundle member costs what its bundle costs
     * ([metricOf] of the bundle); a standalone link costs its [Link.configuredMetricFrom], or
     * [Link.autoMetric] of [capacityOf] if none is configured.
     *
     * @throws IllegalArgumentException if [link] does not touch [from].
     */
    fun metricOf(
        link: Link,
        from: RouterId,
    ): Int =
        bundleOf(link)?.let { metricOf(it, from) }
            ?: link.configuredMetricFrom(from)
            ?: Link.autoMetric(capacityOf(link))

    /**
     * Routing cost of sending from router [from] over [bundle]: the members' configured metric, or
     * [Link.autoMetric] of the bundle's aggregate capacity. With members down the automatic metric rises;
     * see [sk.open.mnetcast.jungle.simulator.routing.Routing].
     *
     * @throws IllegalArgumentException if [bundle] does not touch [from].
     */
    fun metricOf(
        bundle: LinkBundle,
        from: RouterId,
    ): Int = bundle.members.first().configuredMetricFrom(from) ?: Link.autoMetric(capacityOf(bundle))
}

/**
 * Throws [IllegalArgumentException] with [message] (given the set of duplicates) if [items]
 * contains any element more than once.
 */
internal fun <T> requireUnique(
    items: Iterable<T>,
    message: (Set<T>) -> String,
) {
    val duplicates =
        items
            .groupingBy { it }
            .eachCount()
            .filterValues { it > 1 }
            .keys
    require(duplicates.isEmpty()) { message(duplicates) }
}

private const val NANOS_PER_SECOND = 1e9

/** The 32-bit value of a dotted IPv4 address, e.g. `10.0.0.1` = 167772161; `null` if [text] is not one. */
internal fun ipv4Value(text: String): Long? {
    val parts = text.split('.')
    if (parts.size != IPV4_OCTETS) return null
    return parts.fold(0L) { value, part ->
        val octet = part.toIntOrNull()?.takeIf { it in 0..MAX_OCTET && part == it.toString() } ?: return null
        value * (MAX_OCTET + 1) + octet
    }
}

/** The dotted form of a 32-bit IPv4 [value]. */
internal fun ipv4Text(value: Long): String =
    (IPV4_OCTETS - 1 downTo 0).joinToString(".") { shift -> ((value shr (shift * BITS_PER_OCTET)) and MAX_OCTET.toLong()).toString() }

private const val IPV4_OCTETS = 4
private const val MAX_OCTET = 255
private const val BITS_PER_OCTET = 8

/**
 * [Router.workConservingServiceRate] on port [iface] of [router], with what does not depend on the demand computed
 * once: queues are addressed by their position in the port's policy ([queues]).
 */
internal class ServiceRates(
    router: Router,
    private val iface: NetworkInterface,
) {
    private val policy = router.qosOf(iface)

    /** The queues of [iface]'s policy, in policy order. */
    val queues: List<QueueConfig> = policy.queues
    private val port = iface.egressRate.bitsPerSecond
    private val shaped = LongArray(queues.size) { queues[it].shapedRate(iface.egressRate).bitsPerSecond }
    private val priority = BooleanArray(queues.size) { policy.isPriority(queues[it]) }

    /** Per queue, the queues served before it ([QosPolicy.servedBefore]), in policy order. */
    private val before: Array<IntArray> =
        Array(queues.size) { q ->
            queues.indices
                .filter { j -> queues[j] != queues[q] && priority[j] && (!priority[q] || queues[j].id > queues[q].id) }
                .toIntArray()
        }
    private val weighted: List<Int> = queues.indices.filter { !priority[it] }
    private val packetWeights = policy.scheduler == SchedulerAlgorithm.WRR

    /**
     * Service rate in bps of the queue at [index] with [demand] (bps) and, for WRR, [packetSizes] (bytes), both by
     * queue position: the same arithmetic, in the same order, as [Router.workConservingServiceRate].
     */
    fun rate(
        index: Int,
        demand: LongArray,
        packetSizes: LongArray,
    ): Long {
        fun offered(q: Int) = minOf(demand[q], shaped[q])
        var servedBefore = 0L
        for (q in before[index]) servedBefore += offered(q)
        val left = maxOf(0L, port - servedBefore)
        if (priority[index]) return minOf(left, shaped[index])

        fun weightOf(q: Int): Double =
            if (packetWeights) {
                queues[q].weight * iface.frameSize(DataSize(packetSizes[q])).bytes.toDouble()
            } else {
                queues[q].weight.toDouble()
            }
        var remaining = left.toDouble()
        var active = weighted
        while (true) {
            val level = remaining / active.sumOf { weightOf(it) }
            val satisfied = active.filter { it != index && offered(it) < weightOf(it) * level }
            if (satisfied.isEmpty()) return minOf((weightOf(index) * level).toLong(), shaped[index])
            remaining -= satisfied.sumOf { offered(it).toDouble() }
            active = active.filter { it !in satisfied }
        }
    }
}

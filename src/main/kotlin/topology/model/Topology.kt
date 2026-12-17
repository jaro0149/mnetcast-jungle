package sk.open.topology.model

import sk.open.topology.units.Bandwidth
import sk.open.topology.units.DataSize
import sk.open.topology.units.Length
import sk.open.topology.units.bytes
import sk.open.topology.units.sum
import kotlin.time.Duration

/*
 * Static infrastructure / configuration part of the model. Nothing in this package
 * changes with traffic load; runtime state lives in sk.open.topology.runtime and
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
 * @property l2Overhead bytes this port adds to every layer-3 packet it sends: Ethernet header and FCS
 * plus any tags or labels pushed on egress. Not negative. Common values:
 *
 * | Encapsulation                         | Overhead |
 * |---------------------------------------|----------|
 * | untagged Ethernet (default)           | 18 B     |
 * | 802.1Q VLAN                           | 22 B     |
 * | QinQ (802.1ad)                        | 26 B     |
 * | MPLS, n labels                        | 18 + 4n B |
 * | VXLAN over IPv4, untagged underlay    | 68 B     |
 *
 * The 8 B preamble and the 12 B inter-frame gap are not part of it; see
 * [Bandwidth.ETHERNET_OVERHEAD_BYTES].
 * @property shapingRate port shaper: the most the port sends in total, e.g. a 10G port sold as a
 * 2 Gbps service; `null` = the full [speed]. Positive and at most [speed]. Frames still leave at
 * [speed]; the shaper only spaces them out.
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
    val l2Overhead: DataSize = Defaults.L2_OVERHEAD,
    val shapingRate: Bandwidth? = null,
) {
    init {
        require(name.isNotBlank()) { "Interface name must not be blank" }
        require(port >= 0) { "Interface $name: port must be >= 0" }
        require(speed > Bandwidth.ZERO) { "Interface $name: speed must be positive" }
        require(mtu in 68..65535) { "Interface $name: MTU $mtu out of range" }
        require(l2Overhead >= DataSize.ZERO) { "Interface $name: L2 overhead must not be negative" }
        require(shapingRate == null || (shapingRate > Bandwidth.ZERO && shapingRate <= speed)) {
            "Interface $name: shaping rate $shapingRate not in (0, $speed]"
        }
    }

    /** Rate the port sends at in the long run: [shapingRate], or [speed] if the port is not shaped. */
    val egressRate: Bandwidth get() = shapingRate ?: speed

    /**
     * Size of the frame this port sends for a layer-3 [packet]: `packet + l2Overhead`.
     *
     * Example: a 1400 B IP packet on an 802.1Q port (22 B overhead) is a 1422 B frame.
     */
    fun frameSize(packet: DataSize): DataSize = packet + l2Overhead

    /** Largest frame this port sends: [mtu] + [l2Overhead]. */
    val maxFrameSize: DataSize get() = frameSize(mtu.bytes)

    /**
     * Time to send the frame of a layer-3 [packet] out of this port, first bit to last bit:
     * `frameSize(packet) * 8 / speed`. The preamble is not included.
     *
     * Example: a 1482 B packet on a 10G port with the default 18 B overhead takes 1.2 us.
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
 *     lineCardBandwidth = 3.6.tbps,
 *     interfaces = List(36) { NetworkInterface("eth1/$it", slot = 1, port = it, speed = 100.gbps) },
 *     forwardingEngine = 1,
 * )
 * ```
 *
 * @property number slot number (>= 0), unique within the router.
 * @property lineCard line-card type label. Informational only.
 * @property lineCardBandwidth per-card traffic ceiling: the most the card can send out of all its ports
 * together; `null` = the card is non-blocking for its ports. If set lower than the sum of its port
 * speeds the card itself is oversubscribed. Positive.
 * @property interfaces ports of this slot. Every interface's [NetworkInterface.slot] must equal [number];
 * port numbers must be unique.
 * @property forwardingEngine id of the forwarding engine serving this slot's ports, unless an interface
 * overrides it. Must refer to an engine in [RouterHardware.forwardingEngines] (checked by [Router]).
 */
data class Slot(
    val number: Int,
    val lineCard: String = Defaults.LINE_CARD,
    val lineCardBandwidth: Bandwidth? = null,
    val interfaces: List<NetworkInterface> = emptyList(),
    val forwardingEngine: Int = Defaults.FORWARDING_ENGINE_ID,
) {
    init {
        require(number >= 0) { "Slot number must be >= 0" }
        interfaces.forEach { require(it.slot == number) { "Interface ${it.name} declares slot ${it.slot}, but is in slot $number" } }
        requireUnique(interfaces.map { it.port }) { "Slot $number: duplicate port numbers $it" }
        require(lineCardBandwidth == null || lineCardBandwidth > Bandwidth.ZERO) { "Slot $number: line-card bandwidth must be positive" }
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
 * @property hardware forwarding-plane capabilities .
 * @property qos router-wide QoS policy, applied to every interface without its own policy.
 * @property slots line-card slots with their interfaces.
 */
data class Router(
    val id: RouterId,
    val hardware: RouterHardware = RouterHardware(),
    val qos: QosPolicy = QosPolicy.DEFAULT,
    val slots: List<Slot> = emptyList(),
) {
    init {
        require(id.isNotBlank()) { "Router id must not be blank" }
        requireUnique(slots.map { it.number }) { "Router $id: duplicate slot numbers $it" }
        requireUnique(interfaces.map { it.name }) { "Router $id: duplicate interface names $it" }
        val engineIds = hardware.forwardingEngines.map { it.id }.toSet()
        for (slot in slots) {
            for (iface in slot.interfaces) {
                val engine = iface.forwardingEngine ?: slot.forwardingEngine
                require(engine in engineIds) { "Router $id: interface ${iface.name} refers to unknown forwarding engine $engine" }
            }
        }
        for ((fwEngineId, buffer) in hardware.forwardingEngines) {
            val ports = interfacesOn(fwEngineId)
            val reserved = buffer.reserved(ports.size, queueCountOn(fwEngineId))
            val total = buffer.totalCapacity(ports.size)
            require(reserved <= total) { "Router $id, engine $fwEngineId: reserved buffer $reserved exceeds capacity $total" }
        }
    }

    /** All interfaces of all slots, in slot order. */
    val interfaces: List<NetworkInterface> get() = slots.flatMap { it.interfaces }

    /** The interface named [name], or `null` if there is none. */
    fun interfaceOrNull(name: String): NetworkInterface? = interfaces.firstOrNull { it.name == name }

    /**
     * The interface named [name].
     *
     * @throws NoSuchElementException if there is none.
     */
    fun interfaceNamed(name: String): NetworkInterface =
        interfaceOrNull(name) ?: throw NoSuchElementException("Router $id has no interface '$name'")

    /** Builds an [InterfaceRef] for [interfaceName] on this router (the interface is not checked to exist). */
    fun ref(interfaceName: String) = InterfaceRef(id, interfaceName)

    /**
     * Forwarding engine serving [iface]: the interface's own [NetworkInterface.forwardingEngine]
     * if set, otherwise its slot's [Slot.forwardingEngine].
     */
    fun engineOf(iface: NetworkInterface): ForwardingEngine =
        hardware.engine(iface.forwardingEngine ?: slots.first { it.number == iface.slot }.forwardingEngine)

    /** All interfaces served by the forwarding engine [engineId]. */
    fun interfacesOn(engineId: Int): List<NetworkInterface> =
        slots.flatMap { slot -> slot.interfaces.filter { (it.forwardingEngine ?: slot.forwardingEngine) == engineId } }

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
     * egress the packet is stored and forwarded. Serializations use each port's own
     * [NetworkInterface.l2Overhead].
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
     * @param packet layer-3 packet size, e.g. [sk.open.topology.runtime.MulticastStream.packetSize].
     */
    fun transitDelay(
        ingress: NetworkInterface,
        egress: NetworkInterface,
        packet: DataSize,
    ): Duration {
        require(ingress in interfaces && egress in interfaces) {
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

    /** Effective QoS policy of [iface]: its own [NetworkInterface.qos], or the router-wide [qos]. */
    fun qosOf(iface: NetworkInterface): QosPolicy = iface.qos ?: qos

    /** Total number of egress queues over all interfaces of the forwarding engine [engineId]. */
    private fun queueCountOn(engineId: Int): Int = interfacesOn(engineId).sumOf { qosOf(it).queues.size }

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
        val ceiling = engine.buffer.multicastDepthCeiling(interfacesOn(engine.id).size, queueCountOn(engine.id))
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
     * - a weighted queue gets its weight's share of what is left: `left x weight / sum of weights`,
     * - finally the queue's own shaper caps the result.
     *
     * For [SchedulerAlgorithm.WRR] the weight share is exact only when all queues have the same packet size.
     *
     * Example: the default policy on a 10G port. Network control (priority, shaped to 5 %) gets
     * 0.5 Gbps; multicast video (DWRR weight 50 of 100) gets `(10 - 0.5) x 0.5` = 4.75 Gbps.
     *
     * @param iface an interface of this router.
     * @param queue a queue of [iface]'s effective QoS policy ([qosOf]).
     */
    fun minimumServiceRate(
        iface: NetworkInterface,
        queue: QueueConfig,
    ): Bandwidth {
        val policy = qosOf(iface)
        require(queue in policy.queues) { "Router $id: queue ${queue.name} is not in the QoS policy of ${iface.name}" }
        val port = iface.egressRate
        val before = policy.servedBefore(queue)
        val left =
            if (before.all { it.isShaped }) {
                maxOf(Bandwidth.ZERO, port - before.map { it.shapedRate(port) }.sum())
            } else {
                Bandwidth.ZERO
            }
        val share =
            if (policy.isPriority(queue)) {
                left
            } else {
                left * (queue.weight.toDouble() / policy.weightedQueues.sumOf { it.weight })
            }
        return minOf(share, queue.shapedRate(port))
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
        require(queue in policy.queues) { "Router $id: queue ${queue.name} is not in the QoS policy of ${iface.name}" }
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
     */
    fun queueingDelayBound(
        iface: NetworkInterface,
        queue: QueueConfig,
        burst: DataSize,
        rate: Bandwidth = Bandwidth.ZERO,
        peakRate: Bandwidth? = null,
        maxPacket: DataSize = DataSize.ZERO,
    ): Duration {
        require(peakRate == null || peakRate >= rate) { "Peak rate $peakRate below rate $rate" }
        require(maxPacket <= burst) { "Max packet $maxPacket above burst $burst" }
        val service = minimumServiceRate(iface, queue)
        if (service == Bandwidth.ZERO || rate > service) return Duration.INFINITE
        val latency = nonPreemptionDelay(iface, queue)
        return when {
            peakRate == null -> {
                latency + service.serializationDelay(burst)
            }

            peakRate <= service -> {
                latency + service.serializationDelay(maxPacket)
            }

            else -> {
                val share = (peakRate - service) / (peakRate - rate)
                latency + service.serializationDelay(DataSize(burst.bytes - maxPacket.bytes)) * share +
                    service.serializationDelay(maxPacket)
            }
        }
    }

    /**
     * Packet-rate oversubscription: the wire-rate packet rate of all ports at minimum-size
     * (64 B) frames divided by [RouterHardware.forwardingRate]. `> 1.0` means the router cannot
     * forward small packets at line rate on all ports (switching capacity is
     * not forwarding rate: ten 10G ports need 148.8 Mpps).
     */
    val packetRateOversubscription: Double
        get() =
            interfaces.sumOf { it.speed.wireRatePacketRate(64.bytes).packetsPerSecond }.toDouble() /
                hardware.forwardingRate.packetsPerSecond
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
 */
data class Link(
    val id: String,
    val a: InterfaceRef,
    val b: InterfaceRef,
    val length: Length = Defaults.LINK_LENGTH,
    val medium: LinkMedium = Defaults.LINK_MEDIUM,
    val bundle: String? = null,
) {
    init {
        require(a.routerId != b.routerId) { "Link $id: both ends on router ${a.routerId}" }
        require(bundle == null || bundle.isNotBlank()) { "Link $id: bundle id must not be blank" }
        require(length >= Length.ZERO) { "Link $id: length must not be negative" }
        medium.maxLength?.let { max ->
            require(length <= max) { "Link $id: length $length exceeds $max supported by $medium" }
        }
    }

    /** Signal time of flight over the link, one way. */
    val propagationDelay: Duration get() = medium.propagationDelay(length)

    /** Delay added by transmission equipment (PHYs, modems, FEC, regenerators, ...), one way. */
    val equipmentDelay: Duration get() = medium.equipmentDelay(length)

    /** Total one-way delay of the link: [propagationDelay] + [equipmentDelay]. */
    val delay: Duration get() = medium.delay(length)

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
 * @property name topology name; runtime snapshots refer to it ([sk.open.topology.runtime.NetworkState.topologyName]).
 * @property routers all routers.
 * @property links all links, including bundle members.
 */
data class Topology(
    val name: String,
    val routers: List<Router>,
    val links: List<Link>,
) {
    init {
        requireUnique(routers.map { it.id }) { "Duplicate router ids $it" }
        requireUnique(links.map { it.id }) { "Duplicate link ids $it" }
        val byId = routers.associateBy { it.id }
        for (link in links) {
            for (ref in link.endpoints) {
                val router = requireNotNull(byId[ref.routerId]) { "Link ${link.id}: unknown router '${ref.routerId}'" }
                requireNotNull(router.interfaceOrNull(ref.interfaceName)) { "Link ${link.id}: unknown interface '$ref'" }
            }
        }
        requireUnique(links.flatMap { it.endpoints }) { "Interfaces used by more than one link: $it" }
    }

    /** All link bundles, grouped from [Link.bundle] of [links], in order of their first member. */
    val bundles: List<LinkBundle> =
        links
            .filter { it.bundle != null }
            .groupBy { it.bundle!! }
            .map { (id, members) -> LinkBundle(id, members) }

    /** The bundle with [id], or `null` if there is none. */
    fun bundleOrNull(id: String): LinkBundle? = bundles.firstOrNull { it.id == id }

    /** The bundle [link] is a member of, or `null` if it is standalone. */
    fun bundleOf(link: Link): LinkBundle? = link.bundle?.let(::bundleOrNull)

    /** The router with [id], or `null` if there is none. */
    fun routerOrNull(id: RouterId): Router? = routers.firstOrNull { it.id == id }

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

    /** The link attached to [ref], or `null` if it is an edge port. */
    fun linkAt(ref: InterfaceRef): Link? = links.firstOrNull { ref in it.endpoints }

    /** Usable capacity of [link]: the slower of its two ports. */
    fun capacityOf(link: Link): Bandwidth = minOf(interfaceAt(link.a).speed, interfaceAt(link.b).speed)

    /**
     * Aggregate capacity of [bundle]: the sum of its members' capacities. A single flow can use
     * only one member, see [LinkBundle].
     */
    fun capacityOf(bundle: LinkBundle): Bandwidth = bundle.members.map { capacityOf(it) }.sum()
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

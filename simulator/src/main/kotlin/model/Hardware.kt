package sk.open.mnetcast.jungle.simulator.model

import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.PacketRate
import kotlin.time.Duration

/**
 * Where outgoing multicast copies are created inside the router.
 *
 * A multicast packet must be fanned out at two levels: to every forwarding engine
 * (line card / ASIC) that has a receiving port, and then to each receiving port on
 * that engine. The architectures differ in who does the engine-level fan-out, which
 * changes the **internal fabric demand** while the egress port traffic stays the same.
 *
 * Example: one 2 Gbps stream to 8 ports spread over 4 line cards (2 ports each):
 *
 * | Architecture | Ingress engine -> fabric | Fabric -> each egress card | Sum on egress ports |
 * |--------------|--------------------------|----------------------------|---------------------|
 * | [INGRESS]    | 16 Gbps (8 copies)       | 4 Gbps                     | 16 Gbps             |
 * | [EGRESS]     | 8 Gbps (4 copies)        | 2 Gbps                     | 16 Gbps             |
 * | [FABRIC]     | 2 Gbps (1 copy)          | 2 Gbps                     | 16 Gbps             |
 *
 * On single-chip boxes (no fabric) the distinction mostly collapses; such devices are
 * usually labelled [EGRESS] (replication in the chip's egress traffic manager).
 * Vendor terminology varies: classify datasheets by *behaviour*, not by name.
 */
enum class ReplicationArchitecture {
    /**
     * The ingress engine creates every copy (one per outgoing port) and sends each
     * across the fabric. Fabric load = stream bandwidth x total fan-out; the ingress
     * engine's fabric uplink is the bottleneck. Copies leave sequentially, which adds
     * latency skew between receivers.
     */
    INGRESS,

    /**
     * The ingress engine sends one copy per *egress engine* across a unicast-only
     * fabric; each egress engine replicates to its local ports. Fabric load =
     * stream bandwidth x number of distinct egress engines.
     */
    EGRESS,

    /**
     * The ingress engine sends a single copy (with a destination bitmap) into the
     * fabric, which replicates it towards each egress engine; egress engines then
     * replicate per port. Ingress fabric load = stream bandwidth, independent of fan-out.
     * Typical for large chassis with cell-based fabrics.
     */
    FABRIC,
}

/**
 * How multicast cells are treated relative to unicast inside the switch fabric when the
 * fabric is momentarily oversubscribed.
 *
 * On a credit-scheduled (VOQ) chassis, unicast enters the fabric only after the egress port
 * granted a credit, so unicast alone can never overload the fabric. Multicast usually cannot
 * use credits (one packet has many egress ports), so it enters the fabric **uncredited**. When
 * credited unicast plus uncredited multicast exceed what the fabric (or an engine's fabric
 * uplink, see [RouterHardware.fabricSpeedup]) can carry, the fabric has to choose, and this
 * setting describes that choice.
 *
 * Example: an egress engine has 3.6 Tbps of ports and a 1.5x speedup, i.e. 5.4 Tbps of fabric
 * links. Unicast credits fill 3.6 Tbps; a burst of 2.5 Tbps of multicast arrives on top, so
 * 6.1 Tbps is offered and 0.7 Tbps has to wait or be dropped:
 *
 * | Priority          | Who loses the 0.7 Tbps                                                 |
 * |-------------------|------------------------------------------------------------------------|
 * | [BELOW_UNICAST]   | multicast: its cells are dropped first, unicast is untouched            |
 * | [SAME_AS_UNICAST] | both, roughly in proportion to their share; unicast credits slow down    |
 * | [ABOVE_UNICAST]   | unicast: credits are withheld and unicast backs up in the ingress VOQs  |
 *
 * The setting is irrelevant for single-chip routers (no fabric) and has no effect as long as
 * the offered fabric load stays below the fabric capacity.
 */
enum class MulticastFabricPriority {
    /**
     * Multicast cells use low-priority fabric queues and are dropped first under fabric
     * contention. Protects unicast; multicast loss appears as soon as the speedup headroom is
     * exhausted. Typical default of cell-based VOQ chassis.
     */
    BELOW_UNICAST,

    /**
     * Multicast and unicast cells share fabric queues / arbitration equally. Under contention both
     * see delay, and multicast (which has no deep buffer behind it) sees loss first in practice.
     */
    SAME_AS_UNICAST,

    /**
     * Multicast cells are served before unicast (often configured for video or market-data
     * networks). Multicast is lossless in the fabric as long as it alone fits; unicast is not
     * dropped in the fabric but waits in the ingress VOQs, so unicast delay and, eventually,
     * VOQ drops grow with the multicast burst size.
     */
    ABOVE_UNICAST,
}

/**
 * When a router starts sending a packet out of the egress port, relative to receiving it.
 *
 * Decides whether a hop adds the serialization delay of the egress port on top of the one
 * already spent receiving the packet; see [Router.transitDelay].
 *
 * Example: a 1500 B packet through two 10G switches (serialization 1.2 us per port) with
 * 500 ns latency each, measured from the last bit leaving the sender to the last bit leaving
 * the second switch:
 *
 * | Mode                  | Per switch       | Two switches |
 * |-----------------------|------------------|--------------|
 * | [STORE_AND_FORWARD]   | 0.5 + 1.2 us     | 3.4 us       |
 * | [CUT_THROUGH]         | 0.5 us           | 1.0 us       |
 */
enum class SwitchingMode {
    /**
     * The whole packet is received (and its FCS checked) before transmission starts. Every hop
     * adds the egress serialization delay. Usual for routers and every chassis with a cell fabric.
     */
    STORE_AND_FORWARD,

    /**
     * Transmission starts once the header has been received and looked up, while the rest of the
     * packet is still arriving, so the egress serialization overlaps with reception. Typical for
     * low-latency single-chip switches.
     *
     * Cut-through works only when the egress port is not faster than the ingress port (otherwise
     * the egress would run out of data mid-packet) and the egress queue is empty; otherwise the
     * packet is stored and forwarded. A packet that has to wait in a queue is always stored.
     */
    CUT_THROUGH,
}

/**
 * Multicast replication capabilities of a router.
 *
 * Replication is limited by two independent ceilings, which must be checked separately:
 * - **bandwidth**: `sum over streams of B_s * F_s <= throughput`
 * - **packet rate**: `sum over streams of PPS_s * F_s <= rate` (relevant for small packets)
 *
 * where `F_s` is the number of outgoing copies of stream `s` on this router.
 *
 * The multicast state tables are limited too, independently of the traffic:
 * - **routes**: multicast routing entries ((S,G) / (*,G)), one per stream the router forwards or is
 *   rendezvous point for: `routes <= maxRoutes`
 * - **outgoing interfaces**: entries of all outgoing interface lists (the replication / MET table):
 *   `sum over streams of F_s <= maxOutgoingInterfaces`
 *
 * A router whose tables are full cannot install state for more streams: they are not forwarded.
 *
 * Example: one 2 Gbps stream of 1000 B packets to 8 ports needs
 * 16 Gbps of replication throughput and 2 M copies/s of replication rate.
 *
 * @property throughput aggregate output bandwidth the router can generate from replicated
 * streams. Must be positive.
 * @property rate logical output packet copies per second ("multicast replication rate").
 * Not necessarily equal to the number of physical ASIC copy operations. Must be positive.
 * @property architecture where copies are created; determines internal fabric demand.
 * @property maxRoutes most multicast routing entries the router can hold
 * ([sk.open.mnetcast.jungle.simulator.runtime.NetworkState.multicastRoutes]). Must be positive.
 * @property maxOutgoingInterfaces most outgoing-interface entries over all its multicast routes
 * ([sk.open.mnetcast.jungle.simulator.runtime.NetworkState.outgoingInterfaceEntries]). Must be positive.
 * @property softwareLatency `null` if the router replicates multicast in hardware. Otherwise multicast takes the
 * CPU path: every multicast packet is delayed by this latency ([Router.multicastTransitDelay]), the copies are
 * made one after another at [rate] ([Router.replicationSkew]), and [rate] and [throughput] are the CPU's
 * ceilings, typically far below a chip's (e.g. 100 us, 300 kpps, 2 Gbps). [architecture] does not apply then.
 * Not negative.
 * @property softwareJitter standard deviation of the CPU path's latency on an idle CPU, from interrupts and
 * scheduling (e.g. 20 us); only with [softwareLatency]. Waiting for a busy CPU comes on top
 * ([sk.open.mnetcast.jungle.simulator.runtime.HopDelay.replicationWait]). Not negative.
 */
data class MulticastReplication(
    val throughput: Bandwidth = Defaults.REPLICATION_THROUGHPUT,
    val rate: PacketRate = Defaults.REPLICATION_RATE,
    val architecture: ReplicationArchitecture = Defaults.REPLICATION_ARCHITECTURE,
    val maxRoutes: Int = Defaults.MULTICAST_ROUTE_LIMIT,
    val maxOutgoingInterfaces: Int = Defaults.MULTICAST_OUTGOING_INTERFACE_LIMIT,
    val softwareLatency: Duration? = null,
    val softwareJitter: Duration = Duration.ZERO,
) {
    init {
        require(throughput > Bandwidth.ZERO) { "Replication throughput must be positive" }
        require(rate > PacketRate.ZERO) { "Replication rate must be positive" }
        require(maxRoutes > 0) { "Multicast route limit must be positive, was $maxRoutes" }
        require(maxOutgoingInterfaces > 0) { "Outgoing interface limit must be positive, was $maxOutgoingInterfaces" }
        require(softwareLatency == null || !softwareLatency.isNegative()) { "Software replication latency must not be negative" }
        require(!softwareJitter.isNegative()) { "Software replication jitter must not be negative" }
        require(softwareJitter == Duration.ZERO || softwareLatency != null) { "Software replication jitter needs a software latency" }
    }

    /** `true` if multicast is replicated on the CPU ([softwareLatency] is set). */
    val isSoftware: Boolean get() = softwareLatency != null
}

/**
 * Static forwarding-plane characteristics of a router chassis.
 *
 * These are router-wide limits. Per-chip resources (currently the packet buffer) live in
 * [forwardingEngines]. Per-port limits live in [NetworkInterface], per-card limits in [Slot].
 * Each of these limits should be treated as a *separate*
 * constraint rather than collapsed into one throughput number.
 *
 * Example:
 * ```
 * RouterHardware(
 *     model = "edge-1ru",
 *     switchFabricBandwidth = 1.28.tbps,
 *     fabricSpeedup = 1.0,                                          // single chip: no fabric
 *     forwardingRate = 960.mpps,
 *     baselineLatency = 350.nanoseconds,
 *     switchingMode = SwitchingMode.CUT_THROUGH,
 *     replication = MulticastReplication(throughput = 640.gbps, architecture = ReplicationArchitecture.EGRESS),
 *     forwardingEngines = listOf(ForwardingEngine(0, SharedBuffer(capacity = 12.megabytes))),
 * )
 * ```
 *
 * @property model free-form hardware model / platform label. Informational only.
 * @property switchFabricBandwidth bandwidth between forwarding engines / line cards. One direction,
 * not the "full-duplex" datasheet sum. This is the capacity of the fabric *core*; how fast each
 * engine can reach the core is described separately by [fabricSpeedup]. Multicast the core cannot
 * carry is dropped according to [multicastFabricPriority].
 * @property fabricSpeedup capacity of each forwarding engine's fabric links divided by the
 * capacity of that engine's ports. Must be positive.
 *
 * `1.0` means an engine can push exactly its line rate into the fabric; a cell fabric typically
 * runs at `1.2`-`2.0` so that cell overhead, uneven cell spraying and uncredited multicast fit
 * on top of fully credited unicast. Values below `1.0` describe an oversubscribed line card.
 * The headroom above `1.0` is what absorbs multicast bursts before
 * [multicastFabricPriority] decides who loses. Ignored on single-chip routers.
 *
 * Example: an engine with 36 x 100G ports and speedup `1.5` has 5.4 Tbps of fabric links
 * ([Router.fabricUplinkOf]): 3.6 Tbps for credited unicast, plus 1.8 Tbps of headroom. With
 * [ReplicationArchitecture.INGRESS], the ingress engine sends every copy over these links, so
 * a 2 Gbps stream with fan-out 1000 (2 Tbps) would not fit even with that headroom.
 * @property multicastFabricPriority treatment of multicast cells relative to unicast when the
 * fabric or an engine's fabric links are oversubscribed. Ignored on single-chip routers.
 * @property forwardingRate maximum packets forwarded per second by the whole router.
 * Limits small-packet throughput: a 10 Gbps port needs 14.88 Mpps at 64 B frames. Compared with the
 * packet rate of the multicast streams and the background traffic the router forwards
 * ([sk.open.mnetcast.jungle.simulator.runtime.NetworkState.forwardingDemand]).
 * @property baselineLatency uncongested forwarding delay between two ports of the **same**
 * forwarding engine, without queueing and serialization. Measured as defined by RFC 1242 for
 * the [switchingMode]: from the last bit in to the first bit out for [SwitchingMode.STORE_AND_FORWARD],
 * from the first bit in to the first bit out for [SwitchingMode.CUT_THROUGH]. Datasheet figures are
 * usually given this way. Not negative.
 * @property switchingMode whether the router waits for the whole packet before sending it on.
 * @property fabricLatency added to [baselineLatency] when the ingress and egress ports are on different
 * forwarding engines and the packet crosses the switch fabric: cutting into cells, fabric
 * scheduling and reassembly. Typically 1 - 3 us on a cell-based chassis. Ignored on single-chip
 * routers. Not negative.
 * @property replication multicast replication capabilities.
 * @property forwardingEngines the ASICs / network processors of the router, each with its own
 * packet buffer. Must not be empty; ids must be unique. Slots and interfaces refer to them by id.
 */
data class RouterHardware(
    val model: String = Defaults.HARDWARE_MODEL,
    val switchFabricBandwidth: Bandwidth = Defaults.SWITCH_FABRIC_BANDWIDTH,
    val fabricSpeedup: Double = Defaults.FABRIC_SPEEDUP,
    val multicastFabricPriority: MulticastFabricPriority = Defaults.MULTICAST_FABRIC_PRIORITY,
    val forwardingRate: PacketRate = Defaults.FORWARDING_RATE,
    val baselineLatency: Duration = Defaults.BASELINE_LATENCY,
    val switchingMode: SwitchingMode = Defaults.SWITCHING_MODE,
    val fabricLatency: Duration = Defaults.FABRIC_LATENCY,
    val replication: MulticastReplication = MulticastReplication(),
    val forwardingEngines: List<ForwardingEngine> = listOf(ForwardingEngine(Defaults.FORWARDING_ENGINE_ID)),
) {
    init {
        require(switchFabricBandwidth > Bandwidth.ZERO) { "Switch fabric bandwidth must be positive" }
        require(fabricSpeedup > 0.0 && fabricSpeedup.isFinite()) { "Fabric speedup must be a positive number, was $fabricSpeedup" }
        require(forwardingRate > PacketRate.ZERO) { "Forwarding rate must be positive" }
        require(!baselineLatency.isNegative()) { "Baseline latency must not be negative" }
        require(!fabricLatency.isNegative()) { "Fabric latency must not be negative" }
        require(forwardingEngines.isNotEmpty()) { "At least one forwarding engine is required" }
        requireUnique(forwardingEngines.map { it.id }) { "Duplicate forwarding engine ids $it" }
    }

    /**
     * Returns the forwarding engine with the given [id].
     *
     * @throws NoSuchElementException if no such engine exists.
     */
    fun engine(id: Int): ForwardingEngine =
        forwardingEngines.firstOrNull { it.id == id } ?: throw NoSuchElementException("No forwarding engine $id")
}

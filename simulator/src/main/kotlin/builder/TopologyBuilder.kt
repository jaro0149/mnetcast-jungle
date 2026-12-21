package sk.open.mnetcast.jungle.simulator.builder

import sk.open.mnetcast.jungle.simulator.model.CongestionManagement
import sk.open.mnetcast.jungle.simulator.model.Defaults
import sk.open.mnetcast.jungle.simulator.model.ForwardingEngine
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.Link
import sk.open.mnetcast.jungle.simulator.model.LinkMedium
import sk.open.mnetcast.jungle.simulator.model.MulticastFabricPriority
import sk.open.mnetcast.jungle.simulator.model.MulticastReplication
import sk.open.mnetcast.jungle.simulator.model.NetworkInterface
import sk.open.mnetcast.jungle.simulator.model.PacketBuffer
import sk.open.mnetcast.jungle.simulator.model.QosPolicy
import sk.open.mnetcast.jungle.simulator.model.QueueConfig
import sk.open.mnetcast.jungle.simulator.model.ReplicationArchitecture
import sk.open.mnetcast.jungle.simulator.model.Router
import sk.open.mnetcast.jungle.simulator.model.RouterHardware
import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.model.SchedulerAlgorithm
import sk.open.mnetcast.jungle.simulator.model.SharedBuffer
import sk.open.mnetcast.jungle.simulator.model.Slot
import sk.open.mnetcast.jungle.simulator.model.SwitchingMode
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.DataSize
import sk.open.mnetcast.jungle.simulator.units.Length
import sk.open.mnetcast.jungle.simulator.units.PacketRate
import kotlin.time.Duration

/*
 * Kotlin DSL for building a static Topology.
 *
 * Structure of the DSL (each level is a builder class below):
 *
 *   topology(name) {                         TopologyBuilder
 *       router(id, template) {               RouterBuilder
 *           hardware {                       HardwareBuilder
 *               replication { ... }          ReplicationBuilder
 *               engine(id) { ... }           EngineBuilder
 *           }
 *           qos(name) {                      QosPolicyBuilder
 *               queue(id, name) { ... }      QueueBuilder
 *           }
 *           slot(number, lineCard, engine) { SlotBuilder
 *               port(...) { ... }            InterfaceBuilder
 *               ports(count, speed) { ... }  InterfaceBuilder
 *           }
 *       }
 *       link(a, b) { ... }                   LinkBuilder
 *       bundle(routerA, routerB) {           BundleBuilder
 *           member(ifA, ifB) { ... }         LinkBuilder
 *       }
 *   }
 *
 * Every property starts at its value from Defaults, so a block only needs to state
 * what differs. All validation is done by the model classes when they are built, so
 * mistakes (unknown interface in a link, duplicate names, ...) fail fast with a clear
 * IllegalArgumentException.
 */

/**
 * Marks the DSL builder classes, so that inside a nested block only the innermost
 * builder's members are implicitly available (e.g. you cannot accidentally call
 * `router(...)` inside a `slot { }` block).
 */
@DslMarker
annotation class TopologyDsl

/**
 * Reusable router configuration (hardware profile, QoS, standard slots, ...).
 *
 * A template is just a [RouterBuilder] block. It is applied *before* the router's own
 * block, so the router block can override template values or reopen template slots.
 */
typealias RouterTemplate = RouterBuilder.() -> Unit

/**
 * Declares a [RouterTemplate]. This only helps type inference; it returns [block] unchanged.
 *
 * Example:
 * ```
 * val edgeSwitch = routerTemplate {
 *     hardware { forwardingRate = 960.mpps; buffer = SharedBuffer(capacity = 12.megabytes) }
 *     slot(0, lineCard = "48x10G") { ports(48, 10.gbps) }
 *     slot(1, lineCard = "4x100G") { ports(4, 100.gbps) }
 * }
 *
 * topology("campus") {
 *     router("edge1", edgeSwitch)
 *     router("edge2", edgeSwitch) { hardware { baselineLatency = 500.nanoseconds } }
 * }
 * ```
 */
fun routerTemplate(block: RouterTemplate): RouterTemplate = block

/**
 * Entry point of the topology DSL; builds and validates a [Topology].
 *
 * Minimal example:
 * ```
 * val topo = topology("lab") {
 *     router("r1") { slot(0) { ports(4, 10.gbps) } }
 *     router("r2") { slot(0) { ports(4, 10.gbps) } }
 *     link("r1:eth0/0", "r2:eth0/0")
 * }
 * ```
 *
 * Fuller example:
 * ```
 * val topo = topology("dc") {
 *     defaultPortSpeed = 25.gbps
 *
 *     router("spine1") {
 *         hardware {
 *             switchFabricBandwidth = 12.8.tbps
 *             forwardingRate = 4.bpps
 *             replication { architecture = ReplicationArchitecture.FABRIC; throughput = 6.4.tbps }
 *             buffer = VoqBuffer(ingressCapacity = 8.gigabytes)
 *         }
 *         slot(1, lineCard = "36x100G", engine = 1) { ports(36, 100.gbps) }
 *     }
 *     router("leaf1") {
 *         slot(0) { ports(48) }                         // 48 x 25G (defaultPortSpeed)
 *         slot(1) { ports(4, 100.gbps) { mtu = 9216 } } // jumbo uplinks
 *     }
 *     link("leaf1" port "eth1/0", "spine1" port "eth1/0")
 * }
 * ```
 *
 * @param name topology name ([Topology.name]).
 * @param block DSL block declaring routers and links.
 * @throws IllegalArgumentException if the resulting model is invalid.
 */
fun topology(
    name: String,
    block: TopologyBuilder.() -> Unit,
): Topology = TopologyBuilder(name).apply(block).build()

/**
 * Top-level builder: declares routers and links. Obtain via [topology].
 *
 * Routers are built eagerly when [router] returns; links are validated when the whole
 * topology is built, so links may be declared in any order relative to routers.
 */
@TopologyDsl
class TopologyBuilder internal constructor(
    private val name: String,
) {
    /**
     * Speed of ports declared without an explicit speed. Only affects routers declared *after*
     * the assignment. Can be overridden per router ([RouterBuilder.defaultPortSpeed]) and per slot
     * ([SlotBuilder.defaultPortSpeed]). Default: [Defaults.PORT_SPEED].
     */
    var defaultPortSpeed: Bandwidth = Defaults.PORT_SPEED

    /**
     * Length of links declared after the assignment, unless set in the link block.
     * Default: [Defaults.LINK_LENGTH].
     */
    var defaultLinkLength: Length = Defaults.LINK_LENGTH

    /**
     * Medium of links declared after the assignment, unless set in the link block.
     * Default: [Defaults.LINK_MEDIUM] (single-mode fibre).
     */
    var defaultLinkMedium: LinkMedium = Defaults.LINK_MEDIUM

    private val routers = LinkedHashMap<RouterId, Router>()
    private val links = mutableListOf<Link>()

    /**
     * Declares a router. [template] is applied first, then [block].
     *
     * ```
     * router("core1")                                                          // all defaults, no ports
     * router("core2", coreChassis)                                             // from a template
     * router("core3", coreChassis) { hardware { fabricLatency = 3.microseconds } } // template + overrides
     * ```
     *
     * @param id router id, unique within the topology.
     * @param template optional reusable configuration, see [routerTemplate].
     * @param block router-specific configuration.
     * @return [id], for convenience.
     * @throws IllegalArgumentException if a router with [id] already exists or the router is invalid.
     */
    fun router(
        id: RouterId,
        template: RouterTemplate = {},
        block: RouterBuilder.() -> Unit = {},
    ): RouterId {
        require(id !in routers) { "Router '$id' is already defined" }
        routers[id] = RouterBuilder(id, defaultPortSpeed).apply(template).apply(block).build()
        return id
    }

    /**
     * Infix helper to create an [InterfaceRef]: `"r1" port "eth0/0"`.
     * Useful when interface names are computed: `link("edge$i" port "eth1/0", "core1" port "eth1/$i")`.
     */
    infix fun RouterId.port(interfaceName: String) = InterfaceRef(this, interfaceName)

    /**
     * Declares a link between two interfaces.
     *
     * ```
     * link("r1" port "eth0/0", "r2" port "eth0/0") { length = 10.kilometers }
     * link("r1" port "eth0/1", "r3" port "eth0/0") { length = 120.kilometers; medium = RadioRelay() }
     * link("r2" port "eth0/1", "r3" port "eth0/1") { metric = 50; reverseMetric = 200 }   // asymmetric routing cost
     * ```
     *
     * @param a one endpoint.
     * @param b the other endpoint (on a different router).
     * @param block optional link settings; see [LinkBuilder].
     */
    fun link(
        a: InterfaceRef,
        b: InterfaceRef,
        block: LinkBuilder.() -> Unit = {},
    ) {
        addLink(a, b, LinkBuilder(defaultLinkLength, defaultLinkMedium).apply(block), bundle = null)
    }

    private fun addLink(
        a: InterfaceRef,
        b: InterfaceRef,
        lb: LinkBuilder,
        bundle: String?,
    ) {
        links += Link(lb.id ?: "$a--$b", a, b, lb.length, lb.medium, bundle, lb.metric, lb.reverseMetric)
    }

    /**
     * Declares a link bundle (LAG): parallel member links between [routerA] and [routerB],
     * see [sk.open.mnetcast.jungle.simulator.model.LinkBundle]. Length and medium set in [block] apply to all
     * members declared after them; a member block can override them (e.g. a diverse route).
     *
     * ```
     * bundle("core1", "core2") {
     *     length = 200.meters
     *     medium = MultiModeFibre()
     *     members("eth1/0" to "eth1/0", "eth2/0" to "eth2/0")
     *     member("eth3/0", "eth3/0") { length = 3.kilometers; medium = SingleModeFibre() }
     * }
     * ```
     * The bundle is one routing adjacency: [BundleBuilder.metric] and [BundleBuilder.reverseMetric] apply to
     * every member, and a member block must not set different ones.
     *
     * @param routerA router of the first member ends.
     * @param routerB router of the second member ends.
     * @param id bundle id ([Link.bundle]); default `"routerA--routerB"`. Give one when two bundles
     * connect the same routers.
     * @param block declares the members; see [BundleBuilder].
     * @return the bundle id, for convenience.
     * @throws IllegalArgumentException if the bundle has no members.
     */
    fun bundle(
        routerA: RouterId,
        routerB: RouterId,
        id: String = "$routerA--$routerB",
        block: BundleBuilder.() -> Unit,
    ): String {
        val bb = BundleBuilder(routerA, routerB, defaultLinkLength, defaultLinkMedium).apply(block)
        require(bb.members.isNotEmpty()) { "Bundle $id: no member links" }
        bb.members.forEach { (a, b, lb) ->
            lb.metric = lb.metric ?: bb.metric
            lb.reverseMetric = lb.reverseMetric ?: bb.reverseMetric
            addLink(a, b, lb, bundle = id)
        }
        return id
    }

    /**
     * Declares a link between two interfaces given as `"router:interface"` strings
     * (see [InterfaceRef.parse]).
     *
     * ```
     * link("core1:eth1/0", "core2:eth1/0") { length = 200.meters; medium = MultiModeFibre() }
     * ```
     */
    fun link(
        a: String,
        b: String,
        block: LinkBuilder.() -> Unit = {},
    ) = link(InterfaceRef.parse(a), InterfaceRef.parse(b), block)

    /**
     * Declares a link between two interfaces given as separate router id and interface name.
     *
     * ```
     * link("core1", "eth1/0", "core2", "eth1/0")
     * ```
     */
    fun link(
        routerA: RouterId,
        interfaceA: String,
        routerB: RouterId,
        interfaceB: String,
        block: LinkBuilder.() -> Unit = {},
    ) = link(InterfaceRef(routerA, interfaceA), InterfaceRef(routerB, interfaceB), block)

    internal fun build() = Topology(name, routers.values.toList(), links.toList())
}

/**
 * Members of one link bundle; obtain via [TopologyBuilder.bundle]. [length] and [medium] start
 * at the topology-wide defaults and are the starting values of members declared after them.
 *
 * @property length length of the following members ([Link.length]).
 * @property medium medium of the following members ([Link.medium]).
 * @property metric routing cost from the first router to the second, for all members ([Link.metric]);
 * `null` = automatic from the bundle's aggregate capacity.
 * @property reverseMetric routing cost from the second router to the first ([Link.reverseMetric]);
 * `null` = the same as [metric].
 */
@TopologyDsl
class BundleBuilder internal constructor(
    private val routerA: RouterId,
    private val routerB: RouterId,
    var length: Length,
    var medium: LinkMedium,
) {
    var metric: Int? = null
    var reverseMetric: Int? = null

    internal val members = mutableListOf<Triple<InterfaceRef, InterfaceRef, LinkBuilder>>()

    /**
     * Adds a member link from [interfaceA] on the first router to [interfaceB] on the second.
     *
     * @param block per-member overrides (id, length, medium).
     */
    fun member(
        interfaceA: String,
        interfaceB: String,
        block: LinkBuilder.() -> Unit = {},
    ) {
        members += Triple(InterfaceRef(routerA, interfaceA), InterfaceRef(routerB, interfaceB), LinkBuilder(length, medium).apply(block))
    }

    /** Adds one member per `interfaceA to interfaceB` pair, e.g. `members("eth1/0" to "eth1/0", "eth2/0" to "eth2/0")`. */
    fun members(vararg pairs: Pair<String, String>) = pairs.forEach { (a, b) -> member(a, b) }
}

/**
 * Settings of one link; see [Link]. Values start at the topology-wide defaults
 * ([TopologyBuilder.defaultLinkLength], [TopologyBuilder.defaultLinkMedium]).
 *
 * @property length cable route length, or ground distance of a wireless link ([Link.length]).
 * @property medium transmission medium, which computes the delay from [length] ([Link.medium]).
 */
@TopologyDsl
class LinkBuilder internal constructor(
    var length: Length,
    var medium: LinkMedium,
) {
    /** Link id ([Link.id]); `null` = generated as `"routerA:ifA--routerB:ifB"`. */
    var id: String? = null

    /**
     * Routing cost from the first endpoint to the second ([Link.metric]); `null` = automatic from the
     * link capacity ([Link.autoMetric]).
     */
    var metric: Int? = null

    /** Routing cost from the second endpoint to the first ([Link.reverseMetric]); `null` = the same as [metric]. */
    var reverseMetric: Int? = null
}

/**
 * Builder of one [Router]. Obtain via [TopologyBuilder.router].
 *
 * ```
 * router("edge2", edgeSwitch) {
 *     hardware { baselineLatency = 500.nanoseconds }
 *     qos("video-first") {
 *         queue(0, "best-effort") { dscp(0) }
 *         queue(1, "video") { dscp(32, 34); strictPriority = true }
 *     }
 *     slot(2, lineCard = "8x10G-SFP") { ports(8) }
 * }
 * ```
 *
 * @property id the router id ([Router.id]); read-only.
 * @property defaultPortSpeed speed of ports declared without an explicit speed in slots created
 * *after* the assignment. Starts at [TopologyBuilder.defaultPortSpeed].
 */
@TopologyDsl
class RouterBuilder internal constructor(
    val id: RouterId,
    var defaultPortSpeed: Bandwidth,
) {
    /**
     * Router-wide QoS policy ([Router.qos]). Assign a ready-made [QosPolicy] directly,
     * or build one with the [qos] function. Default: [QosPolicy.DEFAULT].
     */
    var qos: QosPolicy = QosPolicy.DEFAULT

    /** Whether the router may be a rendezvous point ([Router.rendezvousPointCandidate]). Default: `false`. */
    var rendezvousPointCandidate: Boolean = false

    /** Building the router stands in ([Router.site]); `null` = unknown. */
    var site: String? = null

    private val hardware = HardwareBuilder()
    private val slots = LinkedHashMap<Int, SlotBuilder>()

    /**
     * Configures the forwarding-plane hardware. May be called several times (e.g. in a template
     * and again in the router block); each call modifies the same [HardwareBuilder].
     */
    fun hardware(block: HardwareBuilder.() -> Unit) {
        hardware.apply(block)
    }

    /**
     * Defines the router-wide QoS policy from scratch (no queues are inherited from the
     * previous policy). At least one queue must be declared.
     *
     * ```
     * qos("edge-video-first") {
     *     scheduler = SchedulerAlgorithm.STRICT_PRIORITY_DWRR
     *     queue(0, "best-effort") { dscp(0); weight = 40; congestion = CongestionManagement.WRED }
     *     queue(1, "video") { dscp(32, 34, 36, 38); strictPriority = true; maxDepth = 2.megabytes }
     * }
     * ```
     *
     * @param name policy name; defaults to `"<router id>-qos"`.
     */
    fun qos(
        name: String = "$id-qos",
        block: QosPolicyBuilder.() -> Unit,
    ) {
        qos = QosPolicyBuilder(name).apply(block).build()
    }

    /**
     * Creates a slot, or reopens an existing one (e.g. created by a template) to add more ports
     * or change its settings.
     *
     * ```
     * slot(0) { ports(48) }                                    // 48 ports at defaultPortSpeed on engine 0
     * slot(1, lineCard = "36x100G", engine = 1) { ports(36, 100.gbps) }
     * slot(1) { lineCard = "36x100G-rev2" }                   // reopen: only change one setting
     * ```
     *
     * @param number slot number ([Slot.number]).
     * @param lineCard line-card label; `null` = keep the current value (initially [Defaults.LINE_CARD]).
     * @param engine forwarding engine serving the slot's ports ([Slot.forwardingEngine]); `null` = keep
     * the current value (initially [Defaults.FORWARDING_ENGINE_ID]). Engines that are referenced but
     * not declared via [HardwareBuilder.engine] are created automatically.
     * @param block slot configuration and ports.
     */
    fun slot(
        number: Int,
        lineCard: String? = null,
        engine: Int? = null,
        block: SlotBuilder.() -> Unit = {},
    ) {
        val slot = slots.getOrPut(number) { SlotBuilder(number, defaultPortSpeed) }
        lineCard?.let { slot.lineCard = it }
        engine?.let { slot.forwardingEngine = it }
        slot.apply(block)
    }

    internal fun build(): Router {
        val builtSlots = slots.values.map { it.build() }
        val referencedEngines =
            builtSlots
                .flatMap { slot ->
                    slot.interfaces.map { it.forwardingEngine ?: slot.forwardingEngine }
                }.toSet()
        return Router(id, hardware.build(referencedEngines), qos, builtSlots, rendezvousPointCandidate, site)
    }
}

/**
 * Builder of [RouterHardware]. Obtain via [RouterBuilder.hardware].
 *
 * ```
 * hardware {
 *     model = "core-chassis"
 *     switchFabricBandwidth = 14.4.tbps
 *     fabricSpeedup = 1.5
 *     multicastFabricPriority = MulticastFabricPriority.BELOW_UNICAST
 *     forwardingRate = 6.bpps
 *     baselineLatency = 3.5.microseconds
 *     fabricLatency = 2.microseconds
 *     replication { architecture = ReplicationArchitecture.FABRIC; throughput = 7.2.tbps; rate = 3.bpps }
 *     buffer = VoqBuffer(ingressCapacity = 8.gigabytes, multicastQueueing = MulticastQueueing.EGRESS)
 *     engine(0) { buffer = SharedBuffer(capacity = 4.megabytes) }   // small management engine
 * }
 * ```
 */
@TopologyDsl
class HardwareBuilder internal constructor() {
    /** Hardware model label ([RouterHardware.model]). Default: [Defaults.HARDWARE_MODEL]. */
    var model: String = Defaults.HARDWARE_MODEL

    /** Fabric bandwidth ([RouterHardware.switchFabricBandwidth]). Default: [Defaults.SWITCH_FABRIC_BANDWIDTH]. */
    var switchFabricBandwidth: Bandwidth = Defaults.SWITCH_FABRIC_BANDWIDTH

    /** Engine fabric links / engine ports ([RouterHardware.fabricSpeedup]). Default: [Defaults.FABRIC_SPEEDUP]. */
    var fabricSpeedup: Double = Defaults.FABRIC_SPEEDUP

    /**
     * Multicast vs. unicast in a congested fabric ([RouterHardware.multicastFabricPriority]).
     * Default: [Defaults.MULTICAST_FABRIC_PRIORITY].
     */
    var multicastFabricPriority: MulticastFabricPriority = Defaults.MULTICAST_FABRIC_PRIORITY

    /** Forwarding rate ([RouterHardware.forwardingRate]). Default: [Defaults.FORWARDING_RATE]. */
    var forwardingRate: PacketRate = Defaults.FORWARDING_RATE

    /** Baseline latency ([RouterHardware.baselineLatency]). Default: [Defaults.BASELINE_LATENCY]. */
    var baselineLatency: Duration = Defaults.BASELINE_LATENCY

    /** Store-and-forward or cut-through ([RouterHardware.switchingMode]). Default: [Defaults.SWITCHING_MODE]. */
    var switchingMode: SwitchingMode = Defaults.SWITCHING_MODE

    /** Extra latency of crossing the fabric ([RouterHardware.fabricLatency]). Default: [Defaults.FABRIC_LATENCY]. */
    var fabricLatency: Duration = Defaults.FABRIC_LATENCY

    /**
     * Packet buffer of every forwarding engine that does not set its own
     * [EngineBuilder.buffer], including engines created automatically. Assign one of the
     * [PacketBuffer] implementations using named constructor arguments:
     * ```
     * buffer = SharedBuffer(capacity = 12.megabytes, alpha = 0.5)
     * buffer = SharedBuffer(capacity = 32.megabytes, perPortGuaranteed = 32.kilobytes, multicastReserved = 2.megabytes)
     * buffer = VoqBuffer(ingressCapacity = 8.gigabytes, multicastQueueing = MulticastQueueing.INGRESS_FABRIC_QUEUES)
     * ```
     * The value is read when the router is built, so the last assignment wins (a router block
     * can override a template's buffer). Default: `SharedBuffer()` with default parameters.
     */
    var buffer: PacketBuffer = SharedBuffer()

    private var replication = MulticastReplication()
    private val engines = LinkedHashMap<Int, EngineBuilder>()

    /**
     * Configures multicast replication. Starts from the current values,
     * so repeated calls only change what they mention.
     *
     * ```
     * replication { architecture = ReplicationArchitecture.EGRESS; throughput = 640.gbps; rate = 480.mpps }
     * ```
     */
    fun replication(block: ReplicationBuilder.() -> Unit) {
        replication = ReplicationBuilder(replication).apply(block).build()
    }

    /**
     * Declares (or reopens) a forwarding engine, typically to give it a buffer different from
     * the hardware-wide [buffer].
     *
     * Declaring engines is optional: every engine referenced by a slot or interface is created
     * automatically with [buffer]; a router without any slots/engines gets a single engine
     * [Defaults.FORWARDING_ENGINE_ID]. Note that a typo in an engine number therefore silently
     * creates an extra engine.
     *
     * ```
     * engine(0) { buffer = SharedBuffer(capacity = 4.megabytes) }
     * ```
     *
     * @param id engine id ([ForwardingEngine.id]).
     */
    fun engine(
        id: Int,
        block: EngineBuilder.() -> Unit = {},
    ) {
        engines.getOrPut(id) { EngineBuilder(id) }.apply(block)
    }

    internal fun build(referencedEngines: Set<Int>): RouterHardware {
        val ids = (engines.keys + referencedEngines).ifEmpty { setOf(Defaults.FORWARDING_ENGINE_ID) }
        val forwardingEngines = ids.sorted().map { ForwardingEngine(it, engines[it]?.buffer ?: buffer) }
        return RouterHardware(
            model = model,
            switchFabricBandwidth = switchFabricBandwidth,
            fabricSpeedup = fabricSpeedup,
            multicastFabricPriority = multicastFabricPriority,
            forwardingRate = forwardingRate,
            baselineLatency = baselineLatency,
            switchingMode = switchingMode,
            fabricLatency = fabricLatency,
            replication = replication,
            forwardingEngines = forwardingEngines,
        )
    }
}

/**
 * Builder of one [ForwardingEngine]. Obtain via [HardwareBuilder.engine].
 *
 * @property id the engine id; read-only.
 */
@TopologyDsl
class EngineBuilder internal constructor(
    val id: Int,
) {
    /** Packet buffer of this engine ([ForwardingEngine.buffer]); `null` = use [HardwareBuilder.buffer]. */
    var buffer: PacketBuffer? = null
}

/**
 * Builder of [MulticastReplication]. Obtain via [HardwareBuilder.replication].
 * All properties start at the current values (initially the defaults).
 */
@TopologyDsl
class ReplicationBuilder internal constructor(
    initial: MulticastReplication,
) {
    /** Aggregate replicated output bandwidth ([MulticastReplication.throughput]). */
    var throughput: Bandwidth = initial.throughput

    /** Output copies per second ([MulticastReplication.rate]). */
    var rate: PacketRate = initial.rate

    /** Where copies are made ([MulticastReplication.architecture]). */
    var architecture: ReplicationArchitecture = initial.architecture

    /** Multicast routing entries the router can hold ([MulticastReplication.maxRoutes]). */
    var maxRoutes: Int = initial.maxRoutes

    /** Outgoing-interface entries over all multicast routes ([MulticastReplication.maxOutgoingInterfaces]). */
    var maxOutgoingInterfaces: Int = initial.maxOutgoingInterfaces

    /** CPU-path latency of software replication, `null` = hardware ([MulticastReplication.softwareLatency]). */
    var softwareLatency: Duration? = initial.softwareLatency

    /** Spread of the CPU path's latency ([MulticastReplication.softwareJitter]). */
    var softwareJitter: Duration = initial.softwareJitter

    internal fun build() =
        MulticastReplication(throughput, rate, architecture, maxRoutes, maxOutgoingInterfaces, softwareLatency, softwareJitter)
}

/**
 * Builder of one [Slot] and its ports. Obtain via [RouterBuilder.slot].
 *
 * Ports are numbered automatically from 0 (continuing after the highest number used so far)
 * and named with [naming], so in most cases a single `ports(count, speed)` call is enough:
 * ```
 * slot(1, lineCard = "fixed-4x100G") {
 *     ports(2, 100.gbps)                                    // eth1/0, eth1/1
 *     port(speed = 100.gbps, name = "uplink-a")             // port 2, custom name
 *     port(5, 40.gbps) { description = "legacy"; mtu = 9000 } // port 5 (3 and 4 skipped)
 * }
 * ```
 *
 * @property number slot number ([Slot.number]); read-only.
 * @property defaultPortSpeed speed of ports added without an explicit speed. Starts at the router's
 * [RouterBuilder.defaultPortSpeed] at the time the slot was created.
 */
@TopologyDsl
class SlotBuilder internal constructor(
    val number: Int,
    var defaultPortSpeed: Bandwidth,
) {
    /** Line-card label ([Slot.lineCard]). Default: [Defaults.LINE_CARD]. */
    var lineCard: String = Defaults.LINE_CARD

    /** Forwarding engine serving this slot's ports ([Slot.forwardingEngine]). Default: [Defaults.FORWARDING_ENGINE_ID]. */
    var forwardingEngine: Int = Defaults.FORWARDING_ENGINE_ID

    /**
     * Generates names for ports added without an explicit name, from (slot number, port number).
     * Default: [Defaults.INTERFACE_NAMING] (`eth<slot>/<port>`). Example for Juniper-style names:
     * ```
     * naming = { slot, port -> "et-0/$slot/$port" }
     * ```
     * Set it *before* adding the ports it should apply to.
     */
    var naming: (slot: Int, port: Int) -> String = Defaults.INTERFACE_NAMING

    private val interfaces = mutableListOf<NetworkInterface>()
    private var nextPort = 0

    /**
     * Adds one port.
     *
     * @param number port number within the slot; defaults to the next free number
     * (one above the highest number used so far).
     * @param speed line rate; defaults to [defaultPortSpeed].
     * @param name interface name; `null` = generated by [naming].
     * @param block further interface settings, see [InterfaceBuilder].
     * @return the interface name, e.g. for use in links.
     */
    fun port(
        number: Int = nextPort,
        speed: Bandwidth = defaultPortSpeed,
        name: String? = null,
        block: InterfaceBuilder.() -> Unit = {},
    ): String {
        val ib = InterfaceBuilder().apply(block)
        val iface =
            NetworkInterface(
                name = name ?: naming(this.number, number),
                slot = this.number,
                port = number,
                speed = speed,
                mtu = ib.mtu,
                qos = ib.qos,
                description = ib.description,
                forwardingEngine = ib.forwardingEngine,
                shapingRate = ib.shapingRate,
                subscribers = ib.subscribers,
                address = ib.address,
                transitProvider = ib.transitProvider,
            )
        interfaces += iface
        nextPort = maxOf(nextPort, number + 1)
        return iface.name
    }

    /**
     * Adds [count] consecutive ports with identical settings, numbered from the next free number.
     * [block] is applied to each port separately.
     *
     * ```
     * ports(48)                                        // 48 x defaultPortSpeed
     * ports(4, 100.gbps) { mtu = 9216; description = "uplink" }
     * ports(18, 100.gbps) { forwardingEngine = 3 }     // second chip of a two-chip card
     * ```
     *
     * @return names of the added interfaces, in order.
     */
    fun ports(
        count: Int,
        speed: Bandwidth = defaultPortSpeed,
        block: InterfaceBuilder.() -> Unit = {},
    ): List<String> = List(count) { port(speed = speed, block = block) }

    internal fun build() = Slot(number, lineCard, interfaces.toList(), forwardingEngine)
}

/**
 * Optional per-interface settings. Used in the blocks of [SlotBuilder.port] and [SlotBuilder.ports].
 */
@TopologyDsl
class InterfaceBuilder internal constructor() {
    /** Layer-3 MTU in bytes ([NetworkInterface.mtu]). Default: [Defaults.MTU]. */
    var mtu: Int = Defaults.MTU

    /** Free-form description ([NetworkInterface.description]). */
    var description: String = ""

    /** Port shaper ([NetworkInterface.shapingRate]); `null` = send at the full port speed. */
    var shapingRate: Bandwidth? = null

    /** Subscribers behind an edge port ([NetworkInterface.subscribers]); 0 = none or unknown. */
    var subscribers: Int = 0

    /** IPv4 address in dotted form ([NetworkInterface.address]); `null` = unnumbered or unknown. */
    var address: String? = null

    /** Provider outside the topology this port connects to ([NetworkInterface.transitProvider]); `null` = none. */
    var transitProvider: String? = null

    /**
     * Interface-specific QoS policy ([NetworkInterface.qos]); `null` = inherit the router policy.
     * Assign a ready-made [QosPolicy] or build one with the [qos] function.
     */
    var qos: QosPolicy? = null

    /**
     * Forwarding engine override for multi-chip line cards ([NetworkInterface.forwardingEngine]);
     * `null` = the slot's engine.
     */
    var forwardingEngine: Int? = null

    /**
     * Builds an interface-specific QoS policy from scratch.
     *
     * ```
     * port(name = "video-out") {
     *     qos("video-only") { queue(0, "video") { dscp(34) } }
     * }
     * ```
     */
    fun qos(
        name: String,
        block: QosPolicyBuilder.() -> Unit,
    ) {
        qos = QosPolicyBuilder(name).apply(block).build()
    }
}

/**
 * Builder of a [QosPolicy]. Obtain via [RouterBuilder.qos] or [InterfaceBuilder.qos].
 * At least one queue must be declared.
 *
 * @property name policy name ([QosPolicy.name]).
 */
@TopologyDsl
class QosPolicyBuilder internal constructor(
    var name: String,
) {
    /** Queue scheduling algorithm ([QosPolicy.scheduler]). Default: [SchedulerAlgorithm.STRICT_PRIORITY_DWRR]. */
    var scheduler: SchedulerAlgorithm = SchedulerAlgorithm.STRICT_PRIORITY_DWRR

    /** Queue for unmapped DSCP values ([QosPolicy.defaultQueueId]); `null` = the first queue declared. */
    var defaultQueue: Int? = null

    private val queues = mutableListOf<QueueConfig>()

    /**
     * Declares an egress queue.
     *
     * ```
     * queue(1, "video") { dscp(32, 34, 36, 38); weight = 50; maxDepth = 2.megabytes }
     * queue(2, "voice") { dscp(46); strictPriority = true; shapingFraction = 0.2 }
     * ```
     *
     * @param id queue id ([QueueConfig.id]), unique within the policy.
     * @param name queue name ([QueueConfig.name]).
     */
    fun queue(
        id: Int,
        name: String,
        block: QueueBuilder.() -> Unit = {},
    ) {
        queues += QueueBuilder().apply(block).build(id, name)
    }

    internal fun build(): QosPolicy {
        require(queues.isNotEmpty()) { "QoS policy $name: declare at least one queue" }
        return QosPolicy(name, scheduler, queues.toList(), defaultQueue ?: queues.first().id)
    }
}

/** Settings of one egress queue ([QueueConfig]). Obtain via [QosPolicyBuilder.queue]. */
@TopologyDsl
class QueueBuilder internal constructor() {
    /** DSCP values classified into this queue ([QueueConfig.dscp]). Assign a set, or add values with [dscp]. */
    var dscp: Set<Int> = emptySet()

    /** Serve before all non-priority queues ([QueueConfig.strictPriority]). Default: `false`. */
    var strictPriority: Boolean = false

    /** Relative WRR/DWRR weight ([QueueConfig.weight]), > 0. Default: 1. */
    var weight: Int = 1

    /**
     * Configured depth limit of one instance of the queue ([QueueConfig.maxDepth]); for VOQ buffers it
     * applies to each ingress VOQ separately. `null` = bounded only by the engine's buffer.
     */
    var maxDepth: DataSize? = null

    /** Behaviour when the queue is full ([QueueConfig.congestion]). Default: [CongestionManagement.TAIL_DROP]. */
    var congestion: CongestionManagement = CongestionManagement.TAIL_DROP

    /** Absolute shaping rate of the queue ([QueueConfig.shapingRate]); `null` = none. */
    var shapingRate: Bandwidth? = null

    /** Shaping rate as a fraction of the port rate, in `(0, 1]` ([QueueConfig.shapingFraction]); `null` = none. */
    var shapingFraction: Double? = null

    /** Adds DSCP values to [dscp], e.g. `dscp(32, 34, 36, 38)`. Can be called repeatedly. */
    fun dscp(vararg values: Int) {
        dscp = dscp + values.toSet()
    }

    internal fun build(
        id: Int,
        name: String,
    ) = QueueConfig(id, name, dscp, strictPriority, weight, maxDepth, congestion, shapingRate, shapingFraction)
}

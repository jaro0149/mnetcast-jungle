package sk.open.mnetcast.jungle.simulator.model

import sk.open.mnetcast.jungle.simulator.units.bytes
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.gigabytes
import sk.open.mnetcast.jungle.simulator.units.kilobytes
import sk.open.mnetcast.jungle.simulator.units.kilometers
import sk.open.mnetcast.jungle.simulator.units.megabytes
import sk.open.mnetcast.jungle.simulator.units.mpps
import sk.open.mnetcast.jungle.simulator.units.tbps
import kotlin.time.Duration
import kotlin.time.Duration.Companion.microseconds
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.nanoseconds

/**
 * Default values for every model parameter, in one place.
 *
 * The defaults are referenced both by the data-class constructors (so `Router("r1")`
 * is a valid, fully specified router) and by the builders (so a DSL block only needs
 * to mention what differs from the defaults).
 *
 * The hardware defaults describe a **mid-range, single-chip, fixed-configuration
 * enterprise L3 switch/router**:
 * 6.4 Tbps fabric, 2 Bpps, sub-microsecond latency, 32 MB on-chip buffer. They are
 * meant as plausible placeholders, not as a description of any specific product.
 * Override them for real devices.
 *
 * Note: buffer *instances* are deliberately not stored here (only their parameters),
 * to avoid an initialization cycle between this object and the buffer data classes.
 */
object Defaults {
    // ----------------------------------------------------------------- Interfaces / slots

    /** Speed of a port when none is given. */
    val PORT_SPEED = 10.gbps

    /** Layer-3 MTU in bytes; 1500 is the standard Ethernet payload size. */
    const val MTU = 1500

    /**
     * Bytes added to every layer-3 packet on a port: untagged Ethernet, 14 B header + 4 B FCS. Used for
     * serialization delay only; port demand is compared at layer 3.
     */
    val L2_OVERHEAD = 18.bytes

    /** Line-card type label of a slot when none is given. Informational only. */
    const val LINE_CARD = "generic"

    /**
     * Names generated for ports added without an explicit name: `eth<slot>/<port>`,
     * e.g. slot 1, port 3 becomes `eth1/3`.
     */
    val INTERFACE_NAMING: (slot: Int, port: Int) -> String = { slot, port -> "eth$slot/$port" }

    // ----------------------------------------------------------------- Router hardware

    /** Hardware model label. Informational only. */
    const val HARDWARE_MODEL = "generic"

    /** Bandwidth between forwarding engines / line cards. */
    val SWITCH_FABRIC_BANDWIDTH = 6.4.tbps

    /**
     * Engine fabric links / engine port capacity. `1.0` = no speedup, which is neutral for
     * single-chip routers and conservative for chassis.
     */
    const val FABRIC_SPEEDUP = 1.0

    /** Multicast cells lose to unicast under fabric contention, the usual VOQ-chassis behaviour. */
    val MULTICAST_FABRIC_PRIORITY = MulticastFabricPriority.BELOW_UNICAST

    /** Aggregate packet forwarding rate of the router. */
    val FORWARDING_RATE = 2000.mpps

    /** Uncongested ingress-to-egress forwarding latency. */
    val BASELINE_LATENCY = 800.nanoseconds

    /** Routers store and forward; cut-through is a property of specific low-latency switches. */
    val SWITCHING_MODE = SwitchingMode.STORE_AND_FORWARD

    /** Extra latency of crossing the fabric between forwarding engines. Zero: the default router is single-chip. */
    val FABRIC_LATENCY: Duration = Duration.ZERO

    // ----------------------------------------------------------------- Multicast replication

    /** Aggregate replicated output bandwidth. Half of the fabric by default. */
    val REPLICATION_THROUGHPUT = 3.2.tbps

    /** Logical output copies per second the replication engine can produce. Half of the forwarding rate. */
    val REPLICATION_RATE = 1000.mpps

    /** Where copies are made. Egress replication is the most common design. */
    val REPLICATION_ARCHITECTURE = ReplicationArchitecture.EGRESS

    /** Multicast routing entries a router can hold; a mid-range router supports some tens of thousands. */
    const val MULTICAST_ROUTE_LIMIT = 32_000

    /** Outgoing-interface entries over all multicast routes (replication table size). */
    const val MULTICAST_OUTGOING_INTERFACE_LIMIT = 128_000

    // ----------------------------------------------------------------- Forwarding engines / buffers

    /** Id of the forwarding engine that slots use when none is given. Single-chip boxes have only this one. */
    const val FORWARDING_ENGINE_ID = 0

    /** Total memory of a [SharedBuffer]. Typical on-chip buffer of a mid-range ASIC. */
    val SHARED_BUFFER_CAPACITY = 32.megabytes

    /** Dynamic-threshold factor of a [SharedBuffer]. See [SharedBuffer.alpha]. */
    const val BUFFER_ALPHA = 1.0

    /** Guaranteed (non-shared) memory per port of a [SharedBuffer]. */
    val PER_PORT_GUARANTEED_BUFFER = 64.kilobytes

    /** Deep ingress (VOQ) memory per forwarding engine of a [VoqBuffer], typically off-chip HBM/DRAM. */
    val VOQ_INGRESS_CAPACITY = 4.gigabytes

    /** Shallow egress memory per forwarding engine of a [VoqBuffer]. */
    val VOQ_EGRESS_CAPACITY = 16.megabytes

    /** How a VOQ system queues multicast. Egress queueing is the common (and pessimistic) case. */
    val VOQ_MULTICAST_QUEUEING = MulticastQueueing.EGRESS

    // ----------------------------------------------------------------- Links

    /**
     * Reference bandwidth of the automatic link metric ([Link.autoMetric]): a link of this capacity
     * costs 1. 1 Tbps keeps the usual speeds apart: 1G = 1000, 10G = 100, 100G = 10, 400G = 2.
     */
    val REFERENCE_BANDWIDTH = 1.tbps

    /** Length of a link when none is given. */
    val LINK_LENGTH = 1.kilometers

    /**
     * Medium of a link when none is given: standard single-mode fibre (1 km = ~4.9 us).
     * A getter rather than a stored instance, to avoid an initialization cycle with the medium classes.
     */
    val LINK_MEDIUM: LinkMedium get() = SingleModeFibre()

    /** Twisted-pair cable category. */
    val TWISTED_PAIR_CATEGORY = TwistedPairCategory.CAT6A

    /** Transmit + receive PHY latency of a 10GBASE-T link, one direction. */
    val TWISTED_PAIR_PHY_LATENCY = 2.5.microseconds

    /** Group index of G.652 single-mode fibre at 1550 nm. */
    const val SMF_GROUP_INDEX = 1.4682

    /** Multi-mode fibre grade. */
    val MMF_GRADE = MultiModeGrade.OM4

    /** Group index of graded-index multi-mode fibre at 850 nm. */
    const val MMF_GROUP_INDEX = 1.49

    /** Frequency band of a radio relay. */
    val RADIO_BAND = RadioBand.MICROWAVE

    /** Longest free-space optics link. */
    val FSO_MAX_LENGTH = 5.kilometers

    // ----------------------------------------------------------------- Runtime: multicast streams

    /**
     * Packet size of a multicast stream when none is given. 1400 B approximates typical
     * IPTV packets (7 x 188 B MPEG-TS cells + RTP/UDP/IP headers).
     */
    val STREAM_PACKET_SIZE = 1400.bytes

    /** DSCP of a multicast stream when none is given: 34 = AF41, the usual marking for video. */
    const val STREAM_DSCP = 34
}

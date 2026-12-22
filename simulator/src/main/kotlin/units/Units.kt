/*
 * Lightweight, type-safe physical units used throughout the topology model.
 *
 * Every quantity is an inline value class wrapping a single `Long`, so there is no
 * runtime overhead compared to raw numbers, but the compiler prevents mixing up
 * e.g. a bandwidth in bit/s with a buffer size in bytes.
 *
 * All prefixes are **decimal (SI)**, as is customary in networking datasheets:
 *
 * | Expression        | Value                    |
 * |-------------------|--------------------------|
 * | `1.gbps`          | 1 000 000 000 bit/s      |
 * | `1.megabytes`     | 1 000 000 bytes (not MiB)|
 * | `1.mpps`          | 1 000 000 packets/s      |
 *
 * Example:
 * ```
 * val port = 10.gbps
 * val pps  = port.wireRatePacketRate(64.bytes)   // 14.881 Mpps
 * val ser  = port.serializationDelay(1500.bytes) // 1.2us
 * val load = (3.gbps + 500.mbps) / port          // 0.35
 * ```
 */
package sk.open.mnetcast.jungle.simulator.units

import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToLong
import kotlin.time.Duration
import kotlin.time.Duration.Companion.nanoseconds
import kotlin.time.DurationUnit

/**
 * Data rate in bits per second.
 *
 * Used for port speeds, fabric/line-card capacities, replication throughput and
 * stream/traffic rates. Construct with the [bps], [kbps], [mbps], [gbps] and [tbps]
 * extension properties, e.g. `100.gbps` or `1.28.tbps`.
 *
 * Arithmetic is intentionally minimal: adding/subtracting rates, scaling by a
 * factor (e.g. stream bandwidth x fan-out) and dividing two rates to obtain a
 * dimensionless ratio (e.g. utilization).
 *
 * @property bitsPerSecond raw value in bit/s. May become negative through [minus];
 * model classes validate their own inputs.
 */
@JvmInline
value class Bandwidth(
    val bitsPerSecond: Long,
) : Comparable<Bandwidth> {
    /** The value expressed in Gbit/s, convenient for printing or ad-hoc calculations. */
    val inGbps: Double get() = bitsPerSecond / 1e9

    /** Sum of two rates, e.g. multicast load + background load. */
    operator fun plus(other: Bandwidth) = Bandwidth(bitsPerSecond + other.bitsPerSecond)

    /** Difference of two rates, e.g. remaining headroom on a port. Can be negative. */
    operator fun minus(other: Bandwidth) = Bandwidth(bitsPerSecond - other.bitsPerSecond)

    /** Scales the rate, e.g. `streamBandwidth * fanOut`. The result is rounded to whole bit/s. */
    operator fun times(factor: Number) = Bandwidth((bitsPerSecond * factor.toDouble()).roundToLong())

    /** [times] without boxing [factor]. */
    operator fun times(factor: Double) = Bandwidth((bitsPerSecond * factor).roundToLong())

    /** Dimensionless ratio of two rates, e.g. `demand / portSpeed` gives utilization (1.0 = 100 %). */
    operator fun div(other: Bandwidth): Double = bitsPerSecond.toDouble() / other.bitsPerSecond

    override fun compareTo(other: Bandwidth) = bitsPerSecond.compareTo(other.bitsPerSecond)

    /**
     * Wire-rate packet rate on a link of this speed for back-to-back Ethernet frames of size [frame].
     *
     * Each frame additionally occupies 8 B preamble/SFD and 12 B inter-frame gap on the wire
     * ([ETHERNET_OVERHEAD_BYTES]), hence:
     * ```
     * PPS = bandwidth / ((frame + 20) * 8)
     * ```
     * Example: `10.gbps.wireRatePacketRate(64.bytes)` = 14.881 Mpps,
     * `100.gbps.wireRatePacketRate(1518.bytes)` = 8.127 Mpps.
     *
     * @param frame Ethernet frame size including header and FCS, excluding preamble/IFG.
     */
    fun wireRatePacketRate(frame: DataSize): PacketRate =
        PacketRate((bitsPerSecond / ((frame.bytes + ETHERNET_OVERHEAD_BYTES) * 8.0)).roundToLong())

    /**
     * Packet rate of traffic at this rate made of packets of size [packet], without any overhead:
     * `bandwidth / (packet * 8)`.
     *
     * Example: `2.gbps.packetRate(1000.bytes)` = 250 kpps.
     *
     * @param packet packet size, counted the same way as this bandwidth (e.g. both at layer 3). Positive.
     */
    fun packetRate(packet: DataSize): PacketRate {
        require(packet > DataSize.ZERO) { "Packet size must be positive" }
        return PacketRate((bitsPerSecond / (packet.bytes * 8.0)).roundToLong())
    }

    /**
     * Serialization delay: the time needed to clock [frame] onto a link of this rate
     * (first bit to last bit). One of the components of router residence time
     * Preamble/IFG are not included.
     *
     * Example: `10.gbps.serializationDelay(1500.bytes)` = 1.2 us.
     */
    fun serializationDelay(frame: DataSize): Duration = (frame.bytes * 8.0 / bitsPerSecond * 1e9).nanoseconds

    /**
     * Data sent at this rate during [interval]: `rate x interval / 8`. [interval] must be finite.
     *
     * Example: `1.gbps.volumeIn(1.milliseconds)` = 125 kB.
     */
    fun volumeIn(interval: Duration): DataSize {
        require(interval.isFinite()) { "Interval must be finite" }
        // Equal to interval.toDouble(SECONDS) while the duration is held in nanoseconds (under ~146 years), without
        // its unit conversion.
        val nanos = interval.inWholeNanoseconds
        val seconds = if (abs(nanos) < NANOS_HELD) nanos / NANOS_PER_SECOND else interval.toDouble(DurationUnit.SECONDS)
        return DataSize((bitsPerSecond * seconds / 8).roundToLong())
    }

    /** Human-readable form with the largest fitting unit, e.g. `"1.28 Tbps"`, `"500 Mbps"`. */
    override fun toString() = humanize(bitsPerSecond.toDouble(), BANDWIDTH_UNITS)

    companion object {
        /** Zero bandwidth; the identity for summation. */
        val ZERO = Bandwidth(0)

        /** Per-frame Ethernet overhead on the wire: 7 B preamble + 1 B SFD + 12 B inter-frame gap. */
        const val ETHERNET_OVERHEAD_BYTES = 20
    }
}

/**
 * Packet (or packet-copy) rate in packets per second.
 *
 * Used for forwarding rate (Mpps/Bpps), replication rate (copies/s) and stream
 * packet rates. Construct with [pps], [kpps], [mpps] and [bpps], e.g. `960.mpps`.
 *
 * @property packetsPerSecond raw value in packets/s.
 */
@JvmInline
value class PacketRate(
    val packetsPerSecond: Long,
) : Comparable<PacketRate> {
    /** Sum of two rates. */
    operator fun plus(other: PacketRate) = PacketRate(packetsPerSecond + other.packetsPerSecond)

    /** Scales the rate, e.g. `streamPps * fanOut` = logical copies/s. Rounded to whole packets/s. */
    operator fun times(factor: Number) = PacketRate((packetsPerSecond * factor.toDouble()).roundToLong())

    /** [times] without boxing [factor]. */
    operator fun times(factor: Double) = PacketRate((packetsPerSecond * factor).roundToLong())

    /** Dimensionless ratio of two rates, e.g. `demand / forwardingRate`. */
    operator fun div(other: PacketRate): Double = packetsPerSecond.toDouble() / other.packetsPerSecond

    override fun compareTo(other: PacketRate) = packetsPerSecond.compareTo(other.packetsPerSecond)

    /** Human-readable form with the largest fitting unit, e.g. `"14.881 Mpps"`. */
    override fun toString() = humanize(packetsPerSecond.toDouble(), PACKET_RATE_UNITS)

    companion object {
        /** Zero packet rate; the identity for summation. */
        val ZERO = PacketRate(0)
    }
}

/**
 * Amount of data in bytes.
 *
 * Used for packet/frame sizes, buffer capacities, queue depths and queue occupancy.
 * Construct with [bytes], [kilobytes], [megabytes] and [gigabytes], e.g. `12.megabytes`.
 * The long names are deliberate: `12.mb` would be ambiguous between megabytes and megabits.
 *
 * @property bytes raw value in bytes.
 */
@JvmInline
value class DataSize(
    val bytes: Long,
) : Comparable<DataSize> {
    /** Sum of two sizes. */
    operator fun plus(other: DataSize) = DataSize(bytes + other.bytes)

    /** Scales the size, e.g. `perPortGuaranteed * ports`. Rounded to whole bytes. */
    operator fun times(factor: Number) = DataSize((bytes * factor.toDouble()).roundToLong())

    /** [times] without boxing [factor]. */
    operator fun times(factor: Double) = DataSize((bytes * factor).roundToLong())

    /** Dimensionless ratio of two sizes, e.g. queue fill level. */
    operator fun div(other: DataSize): Double = bytes.toDouble() / other.bytes

    override fun compareTo(other: DataSize) = bytes.compareTo(other.bytes)

    /** Human-readable form with the largest fitting unit, e.g. `"16 GB"`, `"64 KB"`. */
    override fun toString() = humanize(bytes.toDouble(), DATA_SIZE_UNITS)

    companion object {
        /** Zero bytes; the identity for summation. */
        val ZERO = DataSize(0)
    }
}

/**
 * Physical distance, stored in millimetres.
 *
 * Used for link lengths (cable route length, or ground distance of radio links). Construct
 * with [millimeters], [meters] and [kilometers], e.g. `40.kilometers` or `2.5.meters`.
 *
 * @property millimeters raw value in mm.
 */
@JvmInline
value class Length(
    val millimeters: Long,
) : Comparable<Length> {
    /** The value in metres. */
    val inMeters: Double get() = millimeters / 1e3

    /** The value in kilometres. */
    val inKilometers: Double get() = millimeters / 1e6

    /** Sum of two lengths. */
    operator fun plus(other: Length) = Length(millimeters + other.millimeters)

    /** Scales the length, e.g. `fibreRoute * 1.2`. Rounded to whole mm. */
    operator fun times(factor: Number) = Length((millimeters * factor.toDouble()).roundToLong())

    /** Dimensionless ratio of two lengths, e.g. `route / hopLength`. */
    operator fun div(other: Length): Double = millimeters.toDouble() / other.millimeters

    override fun compareTo(other: Length) = millimeters.compareTo(other.millimeters)

    /**
     * Time a signal needs to travel this distance through a medium of group refractive index
     * [groupIndex] (`1.0` = vacuum):
     * ```
     * t = length * groupIndex / c
     * ```
     * Example: `1.kilometers.lightTravelTime(1.4682)` = 4.897 us (standard single-mode fibre),
     * `1.kilometers.lightTravelTime()` = 3.336 us (vacuum).
     */
    fun lightTravelTime(groupIndex: Double = 1.0): Duration = (inMeters * groupIndex / SPEED_OF_LIGHT * 1e9).nanoseconds

    /** Human-readable form with the largest fitting unit, e.g. `"40 km"`, `"2.5 m"`. */
    override fun toString() = humanize(millimeters.toDouble(), LENGTH_UNITS)

    companion object {
        /** Zero length. */
        val ZERO = Length(0)

        /** Speed of light in vacuum, m/s. */
        const val SPEED_OF_LIGHT = 299_792_458.0
    }
}

// ---- Constructors: 10.gbps, 1.28.tbps, 960.mpps, 12.megabytes, ...

/** This number as bit/s. */
val Number.bps get() = Bandwidth(toDouble().roundToLong())

/** This number as kbit/s (10^3 bit/s). */
val Number.kbps get() = Bandwidth((toDouble() * 1e3).roundToLong())

/** This number as Mbit/s (10^6 bit/s). */
val Number.mbps get() = Bandwidth((toDouble() * 1e6).roundToLong())

/** This number as Gbit/s (10^9 bit/s), e.g. `10.gbps`, `2.5.gbps`. */
val Number.gbps get() = Bandwidth((toDouble() * 1e9).roundToLong())

/** This number as Tbit/s (10^12 bit/s), e.g. `1.28.tbps`. */
val Number.tbps get() = Bandwidth((toDouble() * 1e12).roundToLong())

/** This number as packets/s. */
val Number.pps get() = PacketRate(toDouble().roundToLong())

/** This number as thousands of packets/s. */
val Number.kpps get() = PacketRate((toDouble() * 1e3).roundToLong())

/** This number as millions of packets/s, e.g. `960.mpps`. */
val Number.mpps get() = PacketRate((toDouble() * 1e6).roundToLong())

/** This number as billions of packets/s, e.g. `2.bpps`. */
val Number.bpps get() = PacketRate((toDouble() * 1e9).roundToLong())

/** This number as bytes, e.g. `64.bytes`. */
val Number.bytes get() = DataSize(toDouble().roundToLong())

/** This number as kilobytes (10^3 bytes). */
val Number.kilobytes get() = DataSize((toDouble() * 1e3).roundToLong())

/** This number as megabytes (10^6 bytes). */
val Number.megabytes get() = DataSize((toDouble() * 1e6).roundToLong())

/** This number as gigabytes (10^9 bytes). */
val Number.gigabytes get() = DataSize((toDouble() * 1e9).roundToLong())

/** This number as millimetres. */
@Suppress("unused")
val Number.millimeters get() = Length(toDouble().roundToLong())

/** This number as metres, e.g. `2.5.meters`. */
val Number.meters get() = Length((toDouble() * 1e3).roundToLong())

/** This number as kilometres, e.g. `40.kilometers`. */
val Number.kilometers get() = Length((toDouble() * 1e6).roundToLong())

/** Sum of all bandwidths; [Bandwidth.ZERO] for an empty collection. */
@JvmName("sumBandwidth")
fun Iterable<Bandwidth>.sum(): Bandwidth = fold(Bandwidth.ZERO, Bandwidth::plus)

/** Sum of all packet rates; [PacketRate.ZERO] for an empty collection. */
@JvmName("sumPacketRate")
fun Iterable<PacketRate>.sum(): PacketRate = fold(PacketRate.ZERO, PacketRate::plus)

/** Sum of all sizes; [DataSize.ZERO] for an empty collection. */
@JvmName("sumDataSize")
fun Iterable<DataSize>.sum(): DataSize = fold(DataSize.ZERO, DataSize::plus)

// ---- Formatting

private val BANDWIDTH_UNITS = listOf(1e12 to "Tbps", 1e9 to "Gbps", 1e6 to "Mbps", 1e3 to "kbps", 1.0 to "bps")
private val PACKET_RATE_UNITS = listOf(1e9 to "Bpps", 1e6 to "Mpps", 1e3 to "kpps", 1.0 to "pps")
private val DATA_SIZE_UNITS = listOf(1e9 to "GB", 1e6 to "MB", 1e3 to "KB", 1.0 to "B")
private val LENGTH_UNITS = listOf(1e6 to "km", 1e3 to "m", 1.0 to "mm")

/**
 * Formats [value] using the first (largest) unit from [units] that is not greater than the value,
 * with up to three decimals and trailing zeros removed. Uses [Locale.ROOT] so the decimal
 * separator is always a dot.
 */
private fun humanize(
    value: Double,
    units: List<Pair<Double, String>>,
): String {
    val (factor, unit) = units.firstOrNull { abs(value) >= it.first } ?: units.last()
    val scaled = String.format(Locale.ROOT, "%.3f", value / factor).trimEnd('0').trimEnd('.')
    return "$scaled $unit"
}

private const val NANOS_PER_SECOND = 1e9

/** Durations below this many nanoseconds (in magnitude) are held in nanoseconds by [Duration]. */
private const val NANOS_HELD = 4_611_686_018_427_000_000L

package sk.open.topology.model

import sk.open.topology.units.Length
import sk.open.topology.units.kilometers
import sk.open.topology.units.meters
import kotlin.math.acos
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sqrt
import kotlin.time.Duration
import kotlin.time.Duration.Companion.microseconds
import kotlin.time.Duration.Companion.milliseconds

/*
 * Transmission media of a [Link] and how each turns the link length into a one-way delay.
 *
 *   LinkMedium
 *    ├── CopperMedium    TwistedPair, Coax, Dsl
 *    ├── FibreMedium     SingleModeFibre, MultiModeFibre, HollowCoreFibre
 *    └── WirelessMedium  RadioRelay, FreeSpaceOptics, Satellite
 *
 * Every medium splits its delay into two parts:
 * - propagation delay: the signal's time of flight, from the length and the medium's
 *   velocity factor / group index (and, for satellites, the orbital geometry);
 * - equipment delay: line coding, FEC, interleaving, radio modems, regenerators, MAC
 *   scheduling. It may also depend on the length (e.g. the number of radio hops).
 *
 * Delays are one-way and the same in both directions.
 */

/**
 * Physical transmission medium of a [Link]: decides the link's delay from its length.
 *
 * Group by family with `when`:
 * ```
 * when (link.medium) {
 *     is CopperMedium -> ...
 *     is FibreMedium -> ...
 *     is WirelessMedium -> ...
 * }
 * ```
 */
sealed interface LinkMedium {
    /** Longest supported [Link.length]; `null` = no limit. Checked when a [Link] is created. */
    val maxLength: Length?

    /** Time of flight of the signal over a link of [length]. */
    fun propagationDelay(length: Length): Duration

    /** Delay added by transmission equipment (PHYs, modems, FEC, regenerators, ...) over a link of [length]. */
    fun equipmentDelay(length: Length): Duration

    /** Total one-way delay over a link of [length]: [propagationDelay] + [equipmentDelay]. */
    fun delay(length: Length): Duration = propagationDelay(length) + equipmentDelay(length)
}

/** Electrical (copper) media. Signals travel at the cable's velocity factor (0.6 - 0.9 c). */
sealed interface CopperMedium : LinkMedium {
    /** Signal speed as a fraction of the speed of light in vacuum, in (0, 1]. */
    val velocityFactor: Double

    override fun propagationDelay(length: Length): Duration = length.lightTravelTime(1.0 / velocityFactor)
}

/** Optical fibre media. Signals travel at c / group index of the fibre. */
sealed interface FibreMedium : LinkMedium {
    /** Group refractive index of the fibre at the operating wavelength, >= 1. */
    val groupIndex: Double

    override fun propagationDelay(length: Length): Duration = length.lightTravelTime(groupIndex)
}

/** Radio and free-space optical media. Signals travel through air or vacuum at nearly c. */
sealed interface WirelessMedium : LinkMedium

// ===================================================================== Copper

/**
 * Category of a balanced twisted-pair cable (ANSI/TIA-568, ISO/IEC 11801).
 *
 * @property velocityFactor typical nominal velocity of propagation (NVP) as a fraction of c.
 * @property maxLength maximum channel length for Ethernet over this category.
 */
enum class TwistedPairCategory(
    val velocityFactor: Double,
    val maxLength: Length,
) {
    CAT5E(0.64, 100.meters),
    CAT6(0.66, 100.meters),
    CAT6A(0.68, 100.meters),
    CAT8(0.70, 30.meters),
}

/**
 * Ethernet over twisted-pair copper (BASE-T), e.g. in-building cross-connects.
 *
 * Delay = length / (NVP x c) + [phyLatency]. The PHY latency dominates: 10GBASE-T uses
 * LDPC block coding, which adds microseconds regardless of length.
 *
 * Example: 50 m of Cat6A = 245 ns propagation + 2.5 us PHY = 2.745 us.
 *
 * @property category cable category; gives the velocity factor and maximum length.
 * @property phyLatency transmit + receive PHY latency of one direction. Not negative.
 */
data class TwistedPair(
    val category: TwistedPairCategory = Defaults.TWISTED_PAIR_CATEGORY,
    val phyLatency: Duration = Defaults.TWISTED_PAIR_PHY_LATENCY,
) : CopperMedium {
    init {
        require(!phyLatency.isNegative()) { "Twisted pair: PHY latency must not be negative" }
    }

    override val velocityFactor get() = category.velocityFactor
    override val maxLength get() = category.maxLength

    override fun equipmentDelay(length: Length) = phyLatency
}

/**
 * Coaxial cable of a hybrid fibre-coax (HFC / DOCSIS) access network.
 *
 * Delay = length / (VF x c) + [accessLatency]. The DOCSIS MAC (upstream request-grant
 * cycle, downstream interleaving) adds far more than the cable itself.
 *
 * Example: 2 km = 7.7 us propagation + 1 ms access latency.
 *
 * @property velocityFactor velocity factor of the cable; ~0.87 for foam-dielectric hardline and drop cable.
 * @property accessLatency DOCSIS scheduling and interleaving delay, averaged over both directions. Not negative.
 */
data class Coax(
    override val velocityFactor: Double = Defaults.COAX_VELOCITY_FACTOR,
    val accessLatency: Duration = Defaults.COAX_ACCESS_LATENCY,
) : CopperMedium {
    init {
        require(velocityFactor > 0.0 && velocityFactor <= 1.0) { "Coax: velocity factor $velocityFactor not in (0, 1]" }
        require(!accessLatency.isNegative()) { "Coax: access latency must not be negative" }
    }

    override val maxLength get() = MAX_LENGTH

    override fun equipmentDelay(length: Length) = accessLatency

    companion object {
        /** Maximum CMTS-to-modem distance of the DOCSIS specification (100 miles). */
        val MAX_LENGTH = 160.kilometers
    }
}

/**
 * Digital subscriber line technology over a telephone pair.
 *
 * @property maxLength practical loop length at which the technology still gives useful rates.
 * @property interleavingDelay typical DMT framing + interleaving delay with interleaving enabled.
 */
enum class DslTechnology(
    val maxLength: Length,
    val interleavingDelay: Duration,
) {
    ADSL2_PLUS(5.5.kilometers, 8.milliseconds),
    VDSL2(1.5.kilometers, 4.milliseconds),

    /** G.fast: TDD framing instead of deep interleaving. */
    G_FAST(500.meters, 1.milliseconds),
}

/**
 * DSL over a twisted telephone pair (local loop).
 *
 * Delay = length / (VF x c) + [interleavingDelay]. Interleaving protects against impulse
 * noise at the cost of milliseconds; a "fast path" profile has ~1 ms or less.
 *
 * Example: 1 km of VDSL2 = 5 us propagation + 4 ms interleaving.
 *
 * @property technology DSL flavour; gives the maximum loop length and the default interleaving delay.
 * @property interleavingDelay framing, interleaving and retransmission delay of one direction. Not negative.
 * @property velocityFactor velocity factor of the telephone pair; ~0.67 for PE-insulated 0.4 - 0.5 mm copper.
 */
data class Dsl(
    val technology: DslTechnology = Defaults.DSL_TECHNOLOGY,
    val interleavingDelay: Duration = technology.interleavingDelay,
    override val velocityFactor: Double = Defaults.DSL_VELOCITY_FACTOR,
) : CopperMedium {
    init {
        require(velocityFactor > 0.0 && velocityFactor <= 1.0) { "DSL: velocity factor $velocityFactor not in (0, 1]" }
        require(!interleavingDelay.isNegative()) { "DSL: interleaving delay must not be negative" }
    }

    override val maxLength get() = technology.maxLength

    override fun equipmentDelay(length: Length) = interleavingDelay
}

// ===================================================================== Fibre

/**
 * Single-mode fibre (ITU-T G.652 / G.655), the backbone medium for metro and long-haul.
 *
 * ```
 * delay = length x (1 + dispersionCompensationRatio) x groupIndex / c
 *       + terminalLatency
 *       + regenerators x regeneratorLatency,   regenerators = ceil(length / regeneratorSpacing) - 1
 * ```
 * Inline amplifiers (EDFA) add only metres of fibre and are ignored.
 *
 * Examples:
 * - 1 km dark fibre with grey optics: 4.9 us.
 * - 1000 km DWDM route with legacy dispersion-compensating fibre (ratio 0.2), 50 us of
 *   transponders and a regenerator every 600 km: 4.897 ms x 1.2 + 50 us + 20 us = 5.946 ms.
 *
 * @property groupIndex group index at the operating wavelength; 1.4682 for G.652 at 1550 nm (~4.9 us/km).
 * @property terminalLatency latency of the end equipment (transponders, OTN mapping, FEC); zero for plain
 * grey optics. Not negative.
 * @property dispersionCompensationRatio extra fibre of dispersion-compensating modules per unit of route
 * length (typically 0.1 - 0.2 on legacy 10G routes, 0 for coherent systems). Not negative.
 * @property regeneratorSpacing distance between optical-electrical-optical regenerators; `null` = none.
 * Positive.
 * @property regeneratorLatency latency of one regenerator (FEC decode + re-encode). Not negative.
 */
data class SingleModeFibre(
    override val groupIndex: Double = Defaults.SMF_GROUP_INDEX,
    val terminalLatency: Duration = Duration.ZERO,
    val dispersionCompensationRatio: Double = 0.0,
    val regeneratorSpacing: Length? = null,
    val regeneratorLatency: Duration = Defaults.REGENERATOR_LATENCY,
) : FibreMedium {
    init {
        require(groupIndex >= 1.0) { "Single-mode fibre: group index $groupIndex < 1" }
        require(!terminalLatency.isNegative()) { "Single-mode fibre: terminal latency must not be negative" }
        require(dispersionCompensationRatio >= 0.0) { "Single-mode fibre: dispersion compensation ratio must not be negative" }
        require(regeneratorSpacing == null || regeneratorSpacing > Length.ZERO) {
            "Single-mode fibre: regenerator spacing must be positive"
        }
        require(!regeneratorLatency.isNegative()) { "Single-mode fibre: regenerator latency must not be negative" }
    }

    override val maxLength: Length? get() = null

    override fun propagationDelay(length: Length) = (length * (1.0 + dispersionCompensationRatio)).lightTravelTime(groupIndex)

    override fun equipmentDelay(length: Length) = terminalLatency + regeneratorLatency * regeneratorsOver(length)

    /** Number of regenerators on a route of [length]. */
    fun regeneratorsOver(length: Length): Int = regeneratorSpacing?.let { max(0, ceil(length / it).toInt() - 1) } ?: 0
}

/**
 * Grade of multi-mode fibre (ISO/IEC 11801).
 *
 * @property maxLength reach of 10GBASE-SR over this grade.
 */
enum class MultiModeGrade(
    val maxLength: Length,
) {
    OM1(33.meters),
    OM2(82.meters),
    OM3(300.meters),
    OM4(400.meters),
    OM5(400.meters),
}

/**
 * Graded-index multi-mode fibre with short-reach (SR) optics, used inside buildings and PoPs.
 *
 * Delay = length x groupIndex / c; the short-reach optics add no measurable latency.
 *
 * Example: 100 m of OM4 = 497 ns.
 *
 * @property grade fibre grade; gives the maximum length.
 * @property groupIndex group index at 850 nm.
 */
data class MultiModeFibre(
    val grade: MultiModeGrade = Defaults.MMF_GRADE,
    override val groupIndex: Double = Defaults.MMF_GROUP_INDEX,
) : FibreMedium {
    init {
        require(groupIndex >= 1.0) { "Multi-mode fibre: group index $groupIndex < 1" }
    }

    override val maxLength get() = grade.maxLength

    override fun equipmentDelay(length: Length) = Duration.ZERO
}

/**
 * Hollow-core fibre: light is guided through air, so it travels ~47 % faster than in
 * solid glass (~3.35 us/km). Used for latency-critical metro and data-centre interconnects.
 *
 * Delay = length x groupIndex / c + [terminalLatency].
 *
 * Example: 10 km = 33.5 us (single-mode fibre: 49 us).
 *
 * @property groupIndex group index of the air-guided mode, slightly above 1.
 * @property terminalLatency latency of the end equipment. Not negative.
 */
data class HollowCoreFibre(
    override val groupIndex: Double = Defaults.HCF_GROUP_INDEX,
    val terminalLatency: Duration = Duration.ZERO,
) : FibreMedium {
    init {
        require(groupIndex >= 1.0) { "Hollow-core fibre: group index $groupIndex < 1" }
        require(!terminalLatency.isNegative()) { "Hollow-core fibre: terminal latency must not be negative" }
    }

    override val maxLength: Length? get() = null

    override fun equipmentDelay(length: Length) = terminalLatency
}

// ===================================================================== Wireless

/** Group refractive index of air near the ground. */
private const val AIR_REFRACTIVE_INDEX = 1.0003

/**
 * Frequency band of a point-to-point radio relay.
 *
 * @property maxHopLength typical longest line-of-sight hop.
 * @property perHopLatency typical modem latency of one hop (modulation, FEC, buffering).
 */
enum class RadioBand(
    val maxHopLength: Length,
    val perHopLatency: Duration,
) {
    /** Licensed microwave, 6 - 42 GHz. */
    MICROWAVE(50.kilometers, 100.microseconds),

    /** E-band millimetre wave, 71 - 86 GHz. */
    E_BAND(5.kilometers, 10.microseconds),

    /** V-band millimetre wave, 57 - 66 GHz. */
    V_BAND(1.kilometers, 10.microseconds),
}

/**
 * Point-to-point microwave / millimetre-wave radio relay, common for mobile backhaul and
 * for low-latency long-distance routes (radio waves in air are ~1.47x faster than light in fibre).
 *
 * A route longer than [maxHopLength] is split into equal hops; each hop adds [perHopLatency]:
 * ```
 * hops  = max(1, ceil(length / maxHopLength))
 * delay = length x 1.0003 / c + hops x perHopLatency
 * ```
 *
 * Example: 120 km over licensed microwave = 3 hops: 400 us + 300 us = 700 us
 * (single-mode fibre over the same distance: 588 us, real fibre routes are usually longer).
 *
 * @property band frequency band; gives the default hop length and modem latency.
 * @property maxHopLength longest hop between repeaters. Positive.
 * @property perHopLatency modem latency of one hop. Not negative.
 */
data class RadioRelay(
    val band: RadioBand = Defaults.RADIO_BAND,
    val maxHopLength: Length = band.maxHopLength,
    val perHopLatency: Duration = band.perHopLatency,
) : WirelessMedium {
    init {
        require(maxHopLength > Length.ZERO) { "Radio relay: max hop length must be positive" }
        require(!perHopLatency.isNegative()) { "Radio relay: per-hop latency must not be negative" }
    }

    override val maxLength: Length? get() = null

    override fun propagationDelay(length: Length) = length.lightTravelTime(AIR_REFRACTIVE_INDEX)

    override fun equipmentDelay(length: Length) = perHopLatency * hopsOver(length)

    /** Number of radio hops on a route of [length]. */
    fun hopsOver(length: Length): Int = max(1, ceil(length / maxHopLength).toInt())
}

/**
 * Free-space optics: a laser link through air, single hop, line of sight.
 *
 * Delay = length x 1.0003 / c + [transceiverLatency].
 *
 * @property maxLength longest usable link; fog and rain limit FSO to a few km.
 * @property transceiverLatency latency of the transceivers. Not negative.
 */
data class FreeSpaceOptics(
    override val maxLength: Length = Defaults.FSO_MAX_LENGTH,
    val transceiverLatency: Duration = Duration.ZERO,
) : WirelessMedium {
    init {
        require(maxLength > Length.ZERO) { "Free-space optics: max length must be positive" }
        require(!transceiverLatency.isNegative()) { "Free-space optics: transceiver latency must not be negative" }
    }

    override fun propagationDelay(length: Length) = length.lightTravelTime(AIR_REFRACTIVE_INDEX)

    override fun equipmentDelay(length: Length) = transceiverLatency
}

/**
 * Satellite orbit class.
 *
 * @property altitude typical orbital altitude above the Earth's surface.
 */
enum class Orbit(
    val altitude: Length,
) {
    /** Geostationary. */
    GEO(35_786.kilometers),

    /** Medium Earth orbit (e.g. O3b). */
    MEO(8_062.kilometers),

    /** Low Earth orbit (e.g. Starlink shells). */
    LEO(550.kilometers),
}

/**
 * Bent-pipe satellite link between two earth stations: up to one satellite and straight back down.
 *
 * For a satellite link [Link.length] is the **ground (great-circle) distance** between the
 * two earth stations, not the signal path. The satellite is assumed above the midpoint, so
 * with Earth radius R, orbit radius r = R + altitude and half central angle
 * theta = length / (2R):
 * ```
 * slant = sqrt(R^2 + r^2 - 2 R r cos(theta))      (earth station -> satellite)
 * delay = 2 x slant / c + processingLatency
 * ```
 * Both stations must see the satellite at least [minElevationDegrees] above the horizon,
 * which limits the ground distance to [maxLength] = 2R x (acos(R cos(e) / r) - e).
 * Inter-satellite links are not modelled.
 *
 * Examples: GEO, stations 1000 km apart = 239 ms + 10 ms; LEO (550 km), same distance = 5.1 ms + 10 ms.
 *
 * @property orbit orbit class; gives the default altitude.
 * @property altitude altitude of the satellite. Positive.
 * @property processingLatency modem, MAC scheduling and gateway processing. Not negative.
 * @property minElevationDegrees lowest usable elevation angle at the earth stations, in [0, 90).
 */
data class Satellite(
    val orbit: Orbit = Defaults.SATELLITE_ORBIT,
    val altitude: Length = orbit.altitude,
    val processingLatency: Duration = Defaults.SATELLITE_PROCESSING_LATENCY,
    val minElevationDegrees: Double = Defaults.SATELLITE_MIN_ELEVATION_DEGREES,
) : WirelessMedium {
    init {
        require(altitude > Length.ZERO) { "Satellite: altitude must be positive" }
        require(!processingLatency.isNegative()) { "Satellite: processing latency must not be negative" }
        require(minElevationDegrees in 0.0..<90.0) {
            "Satellite: min elevation $minElevationDegrees not in [0, 90)"
        }
    }

    private val orbitRadius get() = EARTH_RADIUS + altitude

    override val maxLength: Length
        get() {
            val e = Math.toRadians(minElevationDegrees)
            val halfAngle = acos(EARTH_RADIUS / orbitRadius * cos(e)) - e
            return EARTH_RADIUS * (2 * halfAngle)
        }

    /** Distance from one earth station to the satellite, for stations [length] apart. */
    fun slantRange(length: Length): Length {
        val earth = EARTH_RADIUS.inMeters
        val orbit = orbitRadius.inMeters
        val theta = length / (EARTH_RADIUS * 2)
        return (sqrt(earth * earth + orbit * orbit - 2 * earth * orbit * cos(theta))).meters
    }

    override fun propagationDelay(length: Length) = (slantRange(length) * 2).lightTravelTime()

    override fun equipmentDelay(length: Length) = processingLatency

    companion object {
        /** Mean Earth radius. */
        val EARTH_RADIUS = 6_371.kilometers
    }
}

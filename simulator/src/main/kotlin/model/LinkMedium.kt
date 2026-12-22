package sk.open.mnetcast.jungle.simulator.model

import sk.open.mnetcast.jungle.simulator.units.Length
import sk.open.mnetcast.jungle.simulator.units.kilometers
import sk.open.mnetcast.jungle.simulator.units.meters
import kotlin.math.ceil
import kotlin.math.max
import kotlin.time.Duration
import kotlin.time.Duration.Companion.microseconds

/*
 * Transmission media of a [Link] and how each turns the link length into a one-way delay.
 *
 *   LinkMedium
 *    ├── CopperMedium    TwistedPair
 *    ├── FibreMedium     SingleModeFibre, MultiModeFibre
 *    └── WirelessMedium  RadioRelay, FreeSpaceOptics
 *
 * A medium's delay is the signal's time of flight (from the length and the medium's velocity
 * factor / group index) plus the latency of its transmission equipment (PHY coding, FEC, radio
 * modems), which may also depend on the length (e.g. the number of radio hops).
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

    /** One-way delay over a link of [length]: time of flight plus equipment latency. */
    fun delay(length: Length): Duration
}

/** Electrical (copper) media. Signals travel at the cable's velocity factor (0.6 - 0.9 c). */
sealed interface CopperMedium : LinkMedium {
    /** Signal speed as a fraction of the speed of light in vacuum, in (0, 1]. */
    val velocityFactor: Double
}

/** Optical fibre media. Signals travel at c / group index of the fibre. */
sealed interface FibreMedium : LinkMedium {
    /** Group refractive index of the fibre at the operating wavelength, >= 1. */
    val groupIndex: Double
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
@Suppress("unused")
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

    override fun delay(length: Length) = length.lightTravelTime(1.0 / velocityFactor) + phyLatency
}

// ===================================================================== Fibre

/**
 * Single-mode fibre (ITU-T G.652 / G.655), the backbone medium for metro networks.
 *
 * Delay = length x groupIndex / c + [terminalLatency].
 *
 * Example: 1 km of dark fibre with grey optics = 4.9 us.
 *
 * @property groupIndex group index at the operating wavelength; 1.4682 for G.652 at 1550 nm (~4.9 us/km).
 * @property terminalLatency latency of the end equipment (transponders, OTN mapping, FEC); zero for plain
 * grey optics. Not negative.
 */
data class SingleModeFibre(
    override val groupIndex: Double = Defaults.SMF_GROUP_INDEX,
    val terminalLatency: Duration = Duration.ZERO,
) : FibreMedium {
    init {
        require(groupIndex >= 1.0) { "Single-mode fibre: group index $groupIndex < 1" }
        require(!terminalLatency.isNegative()) { "Single-mode fibre: terminal latency must not be negative" }
    }

    override val maxLength: Length? get() = null

    override fun delay(length: Length) = length.lightTravelTime(groupIndex) + terminalLatency
}

/**
 * Grade of multi-mode fibre (ISO/IEC 11801).
 *
 * @property maxLength reach of 10GBASE-SR over this grade.
 */
@Suppress("unused")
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

    override fun delay(length: Length) = length.lightTravelTime(groupIndex)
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
@Suppress("unused")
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

    override fun delay(length: Length) = length.lightTravelTime(AIR_REFRACTIVE_INDEX) + perHopLatency * hopsOver(length)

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

    override fun delay(length: Length) = length.lightTravelTime(AIR_REFRACTIVE_INDEX) + transceiverLatency
}

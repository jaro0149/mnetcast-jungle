package sk.open.mnetcast.jungle.simulator.settings

import kotlinx.serialization.Serializable
import sk.open.mnetcast.jungle.simulator.generator.state.NetworkStateGenerator
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds

/**
 * A service class of generated streams: what the stream carries decides its bitrate, marking, delay budget and
 * burst. [NetworkStateGenerator] draws each stream's class by [share] among
 * [NetworkStateSettings.streamClasses].
 *
 * Video is sent frame by frame: an encoder emits a frame every `1 / frameRate`, and intra-coded (I) frames are
 * several times larger than the average frame. A video stream's burst is one I-frame,
 * `bandwidth / frameRate x iFrameFactor` (capped by [NetworkStateSettings.maximumStreamBurst]). Classes without
 * a [frameRate] (e.g. market data) send small bursts of packets ([NetworkStateSettings.burstPackets]).
 *
 * @property name label of the class.
 * @property share relative frequency among the classes; positive.
 * @property bandwidth typical bitrate (the tier); the generator scales all tiers by one factor so that the mix
 * averages to its mean stream bandwidth.
 * @property dscp marking, in `0..63`.
 * @property maxDelay mean delay budget through the network.
 * @property frameRate frames per second of a video class; `null` for traffic that is not sent in frames.
 * @property iFrameFactor size of an I-frame relative to the average frame; at least 1.
 * @property audience relative audience of a stream of this class: its subscriber target is multiplied by it (on top of
 * the Zipf popularity), with all classes scaled so that the mean subscriber count is kept. Positive; mainstream TV is
 * 1, a niche class less (e.g. a contribution feed goes to a few studios).
 */
@Serializable
data class StreamClass(
    val name: String,
    val share: Double,
    @Serializable(with = BandwidthSerializer::class)
    val bandwidth: Bandwidth,
    val dscp: Int,
    @Serializable(with = DurationSerializer::class)
    val maxDelay: Duration,
    val frameRate: Double? = null,
    val iFrameFactor: Double = 1.0,
    val audience: Double = 1.0,
) {
    init {
        require(share.isFinite() && share > 0.0) { "Stream class $name: share must be positive" }
        require(bandwidth > Bandwidth.ZERO) { "Stream class $name: bandwidth must be positive" }
        require(dscp in 0..63) { "Stream class $name: DSCP $dscp not in 0..63" }
        require(maxDelay.isPositive()) { "Stream class $name: delay budget must be positive" }
        require(frameRate == null || (frameRate.isFinite() && frameRate > 0.0)) { "Stream class $name: frame rate must be positive" }
        require(iFrameFactor.isFinite() && iFrameFactor >= 1.0) { "Stream class $name: I-frame factor must be at least 1" }
        require(audience.isFinite() && audience > 0.0) { "Stream class $name: audience must be positive" }
    }

    companion object {
        /** Standard-definition TV channel: AF41, 25 frames/s. */
        val SD = StreamClass("sd-tv", 0.35, 3.5.mbps, dscp = 34, maxDelay = 100.milliseconds, frameRate = 25.0, iFrameFactor = 4.0)

        /** High-definition TV channel: AF41, 50 frames/s. */
        val HD = StreamClass("hd-tv", 0.40, 10.mbps, dscp = 34, maxDelay = 100.milliseconds, frameRate = 50.0, iFrameFactor = 4.0)

        /** Ultra-HD TV channel: AF42, 50 frames/s; a premium tier with less than half the audience of HD. */
        val UHD =
            StreamClass(
                "uhd-tv",
                0.15,
                30.mbps,
                dscp = 36,
                maxDelay = 150.milliseconds,
                frameRate = 50.0,
                iFrameFactor = 4.0,
                audience = 0.4,
            )

        /**
         * Contribution feed between studios: lightly compressed, intra-only (every frame alike), CS5, tight budget; sent to
         * a few production sites.
         */
        val CONTRIBUTION =
            StreamClass("contribution", 0.05, 300.mbps, dscp = 40, maxDelay = 10.milliseconds, frameRate = 50.0, audience = 0.1)

        /** Market data: small packets in short bursts, CS4, a budget of a millisecond; sent to trading sites. */
        val MARKET_DATA = StreamClass("market-data", 0.05, 5.mbps, dscp = 32, maxDelay = 1.milliseconds, audience = 0.3)

        /** An IPTV-heavy mix with some contribution feeds and market data; averages about 25 Mbps. */
        val DEFAULT_MIX: List<StreamClass> = listOf(SD, HD, UHD, CONTRIBUTION, MARKET_DATA)
    }
}

/**
 * A class of background (non-modelled) traffic and its share of a port's background. The class is marked with
 * [dscp], so each port's QoS policy puts it in the queue that marking maps to
 * ([sk.open.mnetcast.jungle.simulator.model.QosPolicy.queueFor]), the default queue if none; classes in the same queue add up.
 *
 * Example: 3 % of the background is voice, marked EF:
 * ```
 * BackgroundClass("voice", dscp = 46, share = 0.03)
 * ```
 *
 * @property name label, for reports and tests.
 * @property dscp DSCP the traffic is marked with; 0..63.
 * @property share relative share of a port's background; positive. Shares need not add up to 1, they are
 * normalised over the mix.
 */
@Serializable
data class BackgroundClass(
    val name: String,
    val dscp: Int,
    val share: Double,
) {
    init {
        require(name.isNotBlank()) { "Background class name must not be blank" }
        require(dscp in 0..63) { "Background class $name: DSCP must be in 0..63" }
        require(share.isFinite() && share > 0.0) { "Background class $name: share must be positive" }
    }

    companion object {
        /** Internet and other unmarked traffic. */
        val BEST_EFFORT = BackgroundClass("best-effort", dscp = 0, share = 0.72)

        /** Enterprise and transactional data (AF21). */
        val BUSINESS = BackgroundClass("business", dscp = 18, share = 0.18)

        /** Video conferencing and multicast not modelled as streams (AF41); competes with the modelled streams. */
        val VIDEO = BackgroundClass("video", dscp = 34, share = 0.06)

        /** Voice (EF). */
        val VOICE = BackgroundClass("voice", dscp = 46, share = 0.025)

        /** Routing protocols and network management (CS6). */
        val NETWORK_CONTROL = BackgroundClass("network-control", dscp = 48, share = 0.015)

        /**
         * A typical service-provider mix: mostly best effort, a fifth business data, a little video, and 4 % voice and
         * control, which together stay well within a priority queue's shaper (5 % of the port by default).
         */
        val DEFAULT_MIX = listOf(BEST_EFFORT, BUSINESS, VIDEO, VOICE, NETWORK_CONTROL)
    }
}

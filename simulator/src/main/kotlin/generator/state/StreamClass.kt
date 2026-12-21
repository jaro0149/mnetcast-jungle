package sk.open.mnetcast.jungle.simulator.generator.state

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
data class StreamClass(
    val name: String,
    val share: Double,
    val bandwidth: Bandwidth,
    val dscp: Int,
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

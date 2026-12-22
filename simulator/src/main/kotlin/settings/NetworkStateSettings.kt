package sk.open.mnetcast.jungle.simulator.settings

import kotlinx.serialization.Serializable
import sk.open.mnetcast.jungle.simulator.generator.state.NetworkStateGenerator
import sk.open.mnetcast.jungle.simulator.model.Defaults
import sk.open.mnetcast.jungle.simulator.units.DataSize
import sk.open.mnetcast.jungle.simulator.units.bytes
import sk.open.mnetcast.jungle.simulator.units.kilobytes
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds

/**
 * Tunable distributions of [NetworkStateGenerator]: stream profiles, tree sizes and background load.
 *
 * Each stream belongs to a [StreamClass] drawn from [streamClasses], which gives its bitrate tier, DSCP, delay
 * budget and burst. Values are drawn from a Gaussian around their mean and clamped to a valid range. Spreads named
 * `...Deviation` without a unit are fractions of the mean. The means of stream bandwidth, subscriber count,
 * replication points and interface load are the generator's own parameters.
 *
 * Example: only HD channels with a fixed 2 ms budget, every stream equally popular, sources anywhere:
 * ```
 * val hd = StreamClass.HD.copy(maxDelay = 2.milliseconds)
 * NetworkStateGenerator(topology, 0.5, 20, 8.mbps, 6.0, 2.0, seed = 1L,
 *     settings = NetworkStateSettings(streamClasses = listOf(hd), maxDelayDeviation = 0.0, popularityExponent = 0.0, sourceSites = 0))
 * ```
 *
 * @property streamClasses the service classes streams are drawn from, by their [StreamClass.share]; not empty.
 * @property popularityExponent `s` of the Zipf law of stream popularity: streams are ranked at random, and the
 * subscriber target of rank `r` is proportional to `1 / r^s`, scaled so that the targets average to the mean
 * subscriber count. 0 = every stream equally popular. The class's [StreamClass.audience] scales it further.
 * @property siteAffinity how strongly receivers concentrate on the same sites, `a` >= 0. The edge ports of each
 * component are ranked at random once, and a stream picks its receivers with weights `1 / rank^a`. Receiver sets
 * then nest like channel line-ups: popular streams reach nearly every site, niche streams mostly the
 * high-ranked sites, which therefore carry most channels. Sites are ranked by their subscribers
 * ([sk.open.mnetcast.jungle.simulator.model.NetworkInterface.subscribers]), largest first, ties (and sites of unknown size) at random.
 * 0 = every stream picks its sites independently and uniformly.
 * @property meanViewingShare share of a site's subscribers watching an average stream, in `0..1`. A receiver's viewers
 * ([sk.open.mnetcast.jungle.simulator.runtime.MulticastIntent.viewers]) are Poisson with mean `subscribers x share x appeal`, at
 * least 1, where appeal is the stream's Zipf popularity times its class [StreamClass.audience] (averaging 1). Sites
 * of unknown size get one viewer.
 * @property sourceSites number of source sites (headends) per connected component: the routers with edge ports
 * that are closest to all others (by routing distance). Streams are sent from their edge ports. 0 = from any
 * edge port.
 * @property maximumStreamBurst largest burst of a video stream (one I-frame, see [StreamClass]).
 * @property bandwidthDeviation spread of a stream's bandwidth.
 * @property countDeviation spread of a stream's subscriber and replication-point targets (at least 1).
 * @property packetSize mean layer-3 packet size of a stream; clamped to 64 B..the smallest MTU on its tree.
 * @property packetSizeDeviation spread of the stream packet size.
 * @property burstPackets mean burst of a stream not sent in frames ([StreamClass.frameRate] `null`), in packets;
 * clamped to 1..[maximumBurstPackets].
 * @property burstPacketsDeviation spread of the burst, in packets.
 * @property maximumBurstPackets largest stream burst, in packets.
 * @property peakRateFactor mean peak rate as a multiple of the stream bandwidth (never below the bandwidth).
 * @property peakRateDeviation spread of the peak rate.
 * @property maxDelayDeviation spread of the delay budget around its class's [StreamClass.maxDelay].
 * @property interfaceLoadDeviation spread of a port's target utilization; clamped to 0..1.
 * @property backgroundPacketSize mean packet size of background traffic; clamped to 64 B..the port's MTU.
 * @property backgroundPacketSizeDeviation spread of the background packet size.
 * @property backgroundClasses classes the background of every port is made of, each landing in the queue its DSCP
 * maps to on that port ([BackgroundClass]).
 * @property backgroundClassDeviation spread of each class's share per port (a factor with mean 1 on
 * [BackgroundClass.share]).
 * @property shapedQueueBackgroundShare the most of a shaped queue's rate (e.g. the network-control queue's 5 % of the
 * port) its background classes may take, in 0..1; the excess goes to the default queue, as a policer remarking
 * out-of-contract traffic would send it.
 * @property backgroundBurstTime mean burst of a queue's background as time at its rate (1 ms of 1 Gbps = 125 kB),
 * at least one packet.
 * @property backgroundBurstDeviation spread of that burst.
 * @property sharedTreeProbability chance that a stream is carried on a shared tree through a rendezvous point
 * sampled among the topology's candidates in the source's component (otherwise, or without candidates, the
 * shortest-path tree).
 * @property maximumLinkUtilization highest utilization the routed background may put on a linked interface;
 * when a component's traffic matrix would exceed it, the matrix is scaled down, so edge ports get less than
 * their target.
 * @property transitShare share of each component's background that comes from the Internet, in `0..1`: through
 * its transit ports ([sk.open.mnetcast.jungle.simulator.model.Topology.transitPorts]) if it has any, otherwise through transit
 * gateways (its best-connected routers without ports, e.g. core and bridge routers).
 * @property transitUpstreamRatio traffic the routers send to the Internet relative to what they receive from it,
 * in `0..1` (Internet traffic is mostly downstream).
 * @property transitGateways most transit gateways per component without transit ports; 0 = none.
 * @property transitProviderSkew how unequal the providers' volumes are: the providers are ranked at random and
 * get weights `1 / rank^skew` (0 = equal, 1 = the largest carries about half with three providers). Not negative.
 * @property hotSpotProbability chance that a router is a hot spot (a data centre, popular servers), in `0..1`.
 * @property hotSpotFactor how much more a hot spot's edge ports offer and absorb (up to their full rate); at least 1.
 */
@Serializable
data class NetworkStateSettings(
    val streamClasses: List<StreamClass> = StreamClass.DEFAULT_MIX,
    val popularityExponent: Double = 0.8,
    val sourceSites: Int = 2,
    val siteAffinity: Double = 1.0,
    val meanViewingShare: Double = 0.01,
    @Serializable(with = DataSizeSerializer::class)
    val maximumStreamBurst: DataSize = 256.kilobytes,
    val bandwidthDeviation: Double = 0.20,
    val countDeviation: Double = 0.25,
    @Serializable(with = DataSizeSerializer::class)
    val packetSize: DataSize = Defaults.STREAM_PACKET_SIZE,
    val packetSizeDeviation: Double = 0.10,
    val burstPackets: Double = 4.0,
    val burstPacketsDeviation: Double = 1.0,
    val maximumBurstPackets: Double = 16.0,
    val peakRateFactor: Double = 1.50,
    val peakRateDeviation: Double = 0.15,
    val maxDelayDeviation: Double = 0.20,
    val interfaceLoadDeviation: Double = 0.15,
    @Serializable(with = DataSizeSerializer::class)
    val backgroundPacketSize: DataSize = 500.bytes,
    val backgroundPacketSizeDeviation: Double = 0.20,
    val backgroundClasses: List<BackgroundClass> = BackgroundClass.DEFAULT_MIX,
    val backgroundClassDeviation: Double = 0.25,
    val shapedQueueBackgroundShare: Double = 0.5,
    @Serializable(with = DurationSerializer::class)
    val backgroundBurstTime: Duration = 1.milliseconds,
    val backgroundBurstDeviation: Double = 0.25,
    val sharedTreeProbability: Double = 0.3,
    val maximumLinkUtilization: Double = 0.8,
    val transitShare: Double = 0.3,
    val transitUpstreamRatio: Double = 0.25,
    val transitGateways: Int = 2,
    val transitProviderSkew: Double = 1.0,
    val hotSpotProbability: Double = 0.1,
    val hotSpotFactor: Double = 3.0,
) {
    init {
        listOf(
            "bandwidth" to bandwidthDeviation,
            "count" to countDeviation,
            "packet size" to packetSizeDeviation,
            "burst" to burstPacketsDeviation,
            "peak rate" to peakRateDeviation,
            "max delay" to maxDelayDeviation,
            "interface load" to interfaceLoadDeviation,
            "background packet size" to backgroundPacketSizeDeviation,
            "background class" to backgroundClassDeviation,
            "background burst" to backgroundBurstDeviation,
        ).forEach { (name, value) -> require(value.isFinite() && value >= 0.0) { "The $name deviation must be finite and >= 0" } }
        require(packetSize >= MINIMUM_PACKET_SIZE) { "Stream packet size must be at least $MINIMUM_PACKET_SIZE" }
        require(streamClasses.isNotEmpty()) { "At least one stream class is needed" }
        require(backgroundClasses.isNotEmpty()) { "At least one background class is needed" }
        require(shapedQueueBackgroundShare in 0.0..1.0) { "Shaped queue background share must be in 0..1" }
        require(popularityExponent.isFinite() && popularityExponent >= 0.0) { "Popularity exponent must be >= 0" }
        require(sourceSites >= 0) { "Source site count must not be negative" }
        require(siteAffinity.isFinite() && siteAffinity >= 0.0) { "Site affinity must be >= 0" }
        require(meanViewingShare in 0.0..1.0) { "Mean viewing share must be in 0..1" }
        require(maximumStreamBurst >= packetSize) { "Maximum stream burst must hold at least one packet" }
        require(burstPackets in 1.0..maximumBurstPackets) { "Burst must be in 1..maximumBurstPackets packets" }
        require(peakRateFactor >= 1.0) { "Peak rate factor must be at least 1" }
        require(backgroundPacketSize >= MINIMUM_PACKET_SIZE) { "Background packet size must be at least $MINIMUM_PACKET_SIZE" }
        require(!backgroundBurstTime.isNegative()) { "Background burst time must not be negative" }
        require(sharedTreeProbability in 0.0..1.0) { "Shared tree probability must be in 0..1" }
        require(maximumLinkUtilization > 0.0 && maximumLinkUtilization <= 1.0) { "Maximum link utilization must be in (0, 1]" }
        require(transitShare in 0.0..1.0 && transitUpstreamRatio in 0.0..1.0) { "Transit share and upstream ratio must be in 0..1" }
        require(transitGateways >= 0) { "Transit gateway count must not be negative" }
        require(transitProviderSkew.isFinite() && transitProviderSkew >= 0.0) { "Transit provider skew must be >= 0" }
        require(hotSpotProbability in 0.0..1.0) { "Hot spot probability must be in 0..1" }
        require(hotSpotFactor.isFinite() && hotSpotFactor >= 1.0) { "Hot spot factor must be at least 1" }
    }
}

/** Smallest generated packet: a minimum Ethernet frame's payload rounded up. */
internal val MINIMUM_PACKET_SIZE = 64.bytes

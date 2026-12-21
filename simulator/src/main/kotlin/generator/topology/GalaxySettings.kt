package sk.open.mnetcast.jungle.simulator.generator.topology

import sk.open.mnetcast.jungle.simulator.model.Defaults
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.Length
import sk.open.mnetcast.jungle.simulator.units.PacketRate
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.kilometers
import sk.open.mnetcast.jungle.simulator.units.kpps
import java.util.Random
import kotlin.math.roundToInt
import kotlin.time.Duration
import kotlin.time.Duration.Companion.microseconds
import kotlin.time.Duration.Companion.nanoseconds

/**
 * Tunable distributions of [GalaxyTopologyGenerator]: how the graph is shaped ([structure]), how links
 * look ([links]) and how far router settings stray from the model defaults ([routers]).
 *
 * The defaults describe a mostly homogeneous provider network in which the model defaults
 * ([sk.open.mnetcast.jungle.simulator.model.Defaults]) are the most common values. Change single values with `copy`:
 * ```
 * val settings = GalaxySettings(
 *     links = GalaxyLinkSettings.UNBIASED_METRICS.copy(metricStandardDeviation = 0.0), // all links at their automatic metric
 *     routers = GalaxyRouterSettings(coreVoqBufferProbability = 1.0),     // deep-buffer core everywhere
 * )
 * GalaxyTopologyGenerator(clusterCount = 2, meanGalaxySize = 10.0, meanClusterSize = 2.0, seed = 1L, settings = settings)
 * ```
 *
 * @property structure galaxy tiers, redundancy, bridges and islands.
 * @property links bundles, media, lengths, routing metrics and interface options.
 * @property routers variation of router hardware, buffers and QoS.
 */
data class GalaxySettings(
    val structure: GalaxyStructureSettings = GalaxyStructureSettings(),
    val links: GalaxyLinkSettings = GalaxyLinkSettings(),
    val routers: GalaxyRouterSettings = GalaxyRouterSettings(),
)

/**
 * A whole number drawn from a Gaussian and clamped: `round(mean + N(0, 1) x standardDeviation)` within
 * [minimum]..[maximum].
 *
 * @property mean centre of the distribution.
 * @property standardDeviation spread (>= 0); 0 always gives `round(mean)` (clamped).
 * @property minimum smallest result.
 * @property maximum largest result; at least [minimum].
 */
data class GaussianCount(
    val mean: Double,
    val standardDeviation: Double,
    val minimum: Int,
    val maximum: Int,
) {
    init {
        require(mean.isFinite()) { "Mean must be finite" }
        require(standardDeviation.isFinite() && standardDeviation >= 0.0) { "Standard deviation must be finite and >= 0" }
        require(minimum <= maximum) { "Minimum $minimum exceeds maximum $maximum" }
    }

    /** Draws one value from [random]. */
    fun sample(random: Random): Int = (mean + random.nextGaussian() * standardDeviation).roundToInt().coerceIn(minimum, maximum)
}

/**
 * Shape of the generated graph.
 *
 * Galaxies have a core tier, transport tiers (one, or two from 6 routers) and access tiers (one, or two
 * when enough routers are left). Each lower tier connects to two parents when the upper tier has at
 * least two routers.
 *
 * @property sizeStandardDeviation standard deviation of galaxy and cluster sizes as a fraction of their means.
 * @property coreRouterProportion share of a galaxy's routers in the core tier (at least 2 from 4 routers).
 * @property transportRouterProportion share of a galaxy's routers in each transport tier.
 * @property edgePorts endpoint-facing ports of each access router (and of the core of a one-router galaxy).
 * @property meanSiteSubscribers mean subscribers behind an edge port ([sk.open.mnetcast.jungle.simulator.model.NetworkInterface.subscribers]);
 * 0 = leave them unknown.
 * @property siteSubscriberSpread spread of site sizes: the standard deviation of their logarithm (log-normal, so a
 * few large sites and many small ones; 1.0 puts the middle 50 % within about half to twice the median). Not
 * negative.
 * @property transitProviders Internet transit and peering providers attached to the topology
 * ([sk.open.mnetcast.jungle.simulator.model.NetworkInterface.transitProvider]); 0 = none. Each attaches with one port on each of
 * [transitAttachments] core or bridge routers, chosen at random; their traffic volumes are part of the state.
 * @property transitAttachments routers each provider attaches to (fewer if there are fewer core and bridge routers).
 * @property transitPortSpeed speed of a transit port.
 * @property clusterClosingLinkProbability chance that the galaxy chain of a cluster (3+ galaxies) closes into a ring.
 * @property galaxyShortcutProbability chance, per galaxy of a cluster with 4+ galaxies, of a link to a random
 * non-neighbouring galaxy.
 * @property lateralLinkProbability chance, per router below the core, of a link to the next router of its tier.
 * @property extraCoreAccessLinkProbability chance, per access router of a galaxy with two transport tiers, of a
 * direct link to the core.
 * @property oneBridgeProbability chance that a connection between galaxies goes through one bridge router.
 * @property twoBridgeProbability chance that it goes through a chain of two bridge routers.
 * @property islandProbability chance that the topology gets an island: a chain of 2-3 routers hanging off one
 * or two galaxy cores.
 * @property threeRouterIslandProbability chance that an island has three routers instead of two.
 */
data class GalaxyStructureSettings(
    val sizeStandardDeviation: Double = 0.18,
    val coreRouterProportion: Double = 0.05,
    val transportRouterProportion: Double = 0.15,
    val edgePorts: GaussianCount = GaussianCount(mean = 2.0, standardDeviation = 0.8, minimum = 1, maximum = 4),
    val meanSiteSubscribers: Int = 500,
    val siteSubscriberSpread: Double = 1.0,
    val transitProviders: Int = 3,
    val transitAttachments: Int = 2,
    val transitPortSpeed: Bandwidth = 100.gbps,
    val clusterClosingLinkProbability: Double = 0.35,
    val galaxyShortcutProbability: Double = 0.25,
    val lateralLinkProbability: Double = 0.12,
    val extraCoreAccessLinkProbability: Double = 0.08,
    val oneBridgeProbability: Double = 0.22,
    val twoBridgeProbability: Double = 0.08,
    val islandProbability: Double = 0.14,
    val threeRouterIslandProbability: Double = 0.25,
) {
    init {
        require(sizeStandardDeviation.isFinite() && sizeStandardDeviation >= 0.0) { "Size standard deviation must be >= 0" }
        requireFraction(coreRouterProportion, "core router proportion")
        requireFraction(transportRouterProportion, "transport router proportion")
        require(edgePorts.minimum >= 0) { "Edge port count must not be negative" }
        require(meanSiteSubscribers >= 0) { "Mean site subscribers must not be negative" }
        require(siteSubscriberSpread.isFinite() && siteSubscriberSpread >= 0.0) { "Site subscriber spread must be >= 0" }
        require(transitProviders >= 0 && transitAttachments >= 1) { "Transit providers must be >= 0 and attachments >= 1" }
        require(transitPortSpeed > Bandwidth.ZERO) { "Transit port speed must be positive" }
        requireFraction(clusterClosingLinkProbability, "cluster closing link probability")
        requireFraction(galaxyShortcutProbability, "galaxy shortcut probability")
        requireFraction(lateralLinkProbability, "lateral link probability")
        requireFraction(extraCoreAccessLinkProbability, "extra core-access link probability")
        requireFraction(oneBridgeProbability, "one-bridge probability")
        requireFraction(twoBridgeProbability, "two-bridge probability")
        require(oneBridgeProbability + twoBridgeProbability <= 1.0) { "Bridge probabilities must not exceed 1 together" }
        requireFraction(islandProbability, "island probability")
        requireFraction(threeRouterIslandProbability, "three-router island probability")
    }
}

/**
 * Generated links: bundling, media, lengths, routing metrics and interface options.
 *
 * Media and their speeds: single-mode fibre (the default medium; 10G, or 1/25/40/100G; always 10G above
 * 10 km), OM4 multi-mode fibre and Cat6A twisted pair (10G, lengths within their reach), radio relay and
 * free-space optics (1G).
 *
 * @property intraGalaxyBundleProbability chance that a link inside a galaxy is a bundle.
 * @property intraGalaxyBundleMembers members of an intra-galaxy bundle.
 * @property interGalaxyBundleMembers members of a link between galaxies of a cluster (always a bundle by default).
 * @property interClusterBundleMembers members of a link between clusters.
 * @property multiModeFibreShare share of links on multi-mode fibre.
 * @property twistedPairShare share of links on twisted pair.
 * @property radioRelayShare share of links on radio relay.
 * @property freeSpaceOpticsShare share of links on free-space optics. The rest is single-mode fibre.
 * @property geographicLengths whether link lengths follow from where routers stand: routers are placed in sites
 * ([sk.open.mnetcast.jungle.simulator.model.Router.site]) on a plane (galaxies [interGalaxyLength] apart, a galaxy's core routers
 * in one site at its centre, its other routers in sites of about [routersPerSite] around it by
 * [intraGalaxyLength]) and a link's length is their distance times a [routeFactor]. Between sites a medium is
 * used only where its reach covers the length; inside a site links are short in-building patches. Otherwise
 * every link's length is drawn on its own, as below, and routers have no site.
 * @property routersPerSite mean routers in a galaxy's sites other than the core site; at least 1.
 * @property inSiteShortReachProbability chance that a link inside a site is multi-mode fibre or twisted pair
 * rather than single-mode fibre, in `0..1`.
 * @property routeFactor range of the factor between straight-line distance and cable length.
 * @property defaultLengthProbability without [geographicLengths]: chance that a single-mode link has the default
 * length ([sk.open.mnetcast.jungle.simulator.model.Defaults.LINK_LENGTH]); otherwise its length is drawn around [intraGalaxyLength]
 * or [interGalaxyLength].
 * @property intraGalaxyLength spread of routers around their galaxy's centre; without [geographicLengths], the mean
 * length of a non-default single-mode link inside a galaxy.
 * @property interGalaxyLength distance between neighbouring galaxies; without [geographicLengths], the mean length
 * of a non-default single-mode link between galaxies, clusters or islands.
 * @property lengthStandardDeviation standard deviation of those distances or lengths (lengths clamped to 50 m..40 km).
 * @property defaultSpeedProbability chance that a short single-mode link runs at the default port speed.
 * @property metricStandardDeviation standard deviation of a link's routing metric as a fraction of its mean; 0 =
 * every link exactly at its mean. The mean is the automatic metric ([sk.open.mnetcast.jungle.simulator.model.Link.autoMetric] of
 * the link's or bundle's capacity) times the factor of its place in the network (1 for other links inside a
 * galaxy) and, for radio relay and free-space optics, [wirelessMetricFactor]. A metric equal to the automatic
 * one is no override. With all factors 1 and deviation 0 no link gets an override.
 * @property coreMetricFactor factor of links between two core routers: below 1 makes the core cheap, so
 * traffic prefers it.
 * @property interGalaxyMetricFactor factor of links between galaxies of a cluster.
 * @property interClusterMetricFactor factor of links between clusters, including bridge chains.
 * @property islandMetricFactor factor of the links of island chains.
 * @property wirelessMetricFactor further factor of radio relay and free-space optics links, which are penalised
 * for their lower availability.
 * @property asymmetricMetricProbability chance that the reverse direction of a link gets its own metric.
 * @property jumboMtuProbability chance that a link or an edge port uses a 9000 B MTU instead of 1500 B.
 * @property shaperProbability chance that an edge port or an access router's port has a port shaper (half as
 * likely on other routers); the shaper is 25-75 % of the port speed.
 * @property edgeQosOverrideProbability chance that an edge port gets its own QoS policy with a shaped last queue.
 * @property edgePortSpeedAlternativeProbability chance that an edge port runs at 1, 25 or 40G instead of the
 * default port speed.
 */
data class GalaxyLinkSettings(
    val intraGalaxyBundleProbability: Double = 0.08,
    val intraGalaxyBundleMembers: GaussianCount = GaussianCount(mean = 2.5, standardDeviation = 0.6, minimum = 2, maximum = 3),
    val interGalaxyBundleMembers: GaussianCount = GaussianCount(mean = 3.0, standardDeviation = 0.8, minimum = 2, maximum = 4),
    val interClusterBundleMembers: GaussianCount = GaussianCount(mean = 6.0, standardDeviation = 1.25, minimum = 4, maximum = 8),
    val multiModeFibreShare: Double = 0.11,
    val twistedPairShare: Double = 0.08,
    val radioRelayShare: Double = 0.035,
    val freeSpaceOpticsShare: Double = 0.015,
    val geographicLengths: Boolean = true,
    val routeFactor: ClosedFloatingPointRange<Double> = 1.2..1.5,
    val routersPerSite: Double = 2.0,
    val inSiteShortReachProbability: Double = 0.7,
    val defaultLengthProbability: Double = 0.72,
    val intraGalaxyLength: Length = 1.5.kilometers,
    val interGalaxyLength: Length = 8.kilometers,
    val lengthStandardDeviation: Length = 2.kilometers,
    val defaultSpeedProbability: Double = 0.72,
    val metricStandardDeviation: Double = 0.25,
    val asymmetricMetricProbability: Double = 0.05,
    val coreMetricFactor: Double = 0.5,
    val interGalaxyMetricFactor: Double = 1.5,
    val interClusterMetricFactor: Double = 2.0,
    val islandMetricFactor: Double = 3.0,
    val wirelessMetricFactor: Double = 2.0,
    val jumboMtuProbability: Double = 0.28,
    val shaperProbability: Double = 0.18,
    val edgeQosOverrideProbability: Double = 0.22,
    val edgePortSpeedAlternativeProbability: Double = 0.20,
) {
    init {
        requireFraction(intraGalaxyBundleProbability, "intra-galaxy bundle probability")
        listOf(intraGalaxyBundleMembers, interGalaxyBundleMembers, interClusterBundleMembers).forEach {
            require(it.minimum >= 1) { "A link needs at least one member" }
        }
        listOf(multiModeFibreShare, twistedPairShare, radioRelayShare, freeSpaceOpticsShare).forEach { requireFraction(it, "medium share") }
        require(multiModeFibreShare + twistedPairShare + radioRelayShare + freeSpaceOpticsShare <= 1.0) {
            "Medium shares must not exceed 1 together"
        }
        requireFraction(defaultLengthProbability, "default length probability")
        require(routeFactor.start >= 1.0 && routeFactor.endInclusive.isFinite()) { "Route factor must be at least 1" }
        require(routersPerSite.isFinite() && routersPerSite >= 1.0) { "Routers per site must be at least 1" }
        requireFraction(inSiteShortReachProbability, "in-site short-reach probability")
        require(intraGalaxyLength.millimeters > 0 && interGalaxyLength.millimeters > 0) { "Mean link lengths must be positive" }
        require(lengthStandardDeviation.millimeters >= 0) { "Length standard deviation must not be negative" }
        requireFraction(defaultSpeedProbability, "default speed probability")
        require(metricStandardDeviation.isFinite() && metricStandardDeviation >= 0.0) { "Metric standard deviation must be >= 0" }
        requireFraction(asymmetricMetricProbability, "asymmetric metric probability")
        listOf(coreMetricFactor, interGalaxyMetricFactor, interClusterMetricFactor, islandMetricFactor, wirelessMetricFactor).forEach {
            require(it.isFinite() && it > 0.0) { "Metric factors must be positive" }
        }
        requireFraction(jumboMtuProbability, "jumbo MTU probability")
        requireFraction(shaperProbability, "shaper probability")
        requireFraction(edgeQosOverrideProbability, "edge QoS override probability")
        requireFraction(edgePortSpeedAlternativeProbability, "edge port speed alternative probability")
    }

    companion object {
        /** Defaults without role, region and medium biases: metrics vary only by noise around the automatic metric. */
        val UNBIASED_METRICS =
            GalaxyLinkSettings(
                coreMetricFactor = 1.0,
                interGalaxyMetricFactor = 1.0,
                interClusterMetricFactor = 1.0,
                islandMetricFactor = 1.0,
                wirelessMetricFactor = 1.0,
            )
    }
}

/**
 * Variation of router settings around the model defaults.
 *
 * Numeric settings move in whole steps: `default x (1 + offset x step)`, where the offset is a Gaussian with
 * [offsetStandardDeviation], rounded and clamped to -2..2, so the default is the most common value. Enumerated
 * settings move to a neighbouring value the same way, with [enumStandardDeviation]. Capacities never fall below
 * what the router's ports need.
 *
 * @property offsetStandardDeviation spread of the step offsets of numeric settings.
 * @property enumStandardDeviation spread of the index offsets of enumerated settings (scheduler, congestion
 * management, fabric priority, replication architecture, VOQ multicast queueing).
 * @property capacityStep step of fabric bandwidth, forwarding and replication rates and buffer sizes.
 * @property parameterStep step of per-port buffer guarantees, the buffer alpha, fabric speedup, QoS weights and
 * queue shaping fractions.
 * @property baselineLatencyStep step of the router's baseline latency.
 * @property fabricLatencyStep step of the fabric latency of multi-engine routers (default 2 us).
 * @property coreVoqBufferProbability chance that an engine of a core or bridge router has a deep VOQ buffer
 * instead of an on-chip shared buffer.
 * @property voqBufferProbability the same for the other routers.
 * @property roleHardwareModelProbability chance that a non-core router is labelled with a role-specific hardware
 * model. A label only.
 * @property roleQosProbability chance that a router's QoS policy uses its role profile: extra DSCP values and, on
 * access and transport routers, a shaped strict-priority video queue.
 * @property coreRendezvousPointProbability chance that a core router is a rendezvous point candidate. The first
 * core router always is, so every generated topology has at least one.
 * @property rendezvousPointProbability the same for transport and bridge routers; access and island routers
 * never are.
 * @property multicastRouteLimit typical number of multicast routes a core, transport or bridge router can hold;
 * varied with [capacityStep]. Lower it to make state limits bind for the generated number of streams.
 * @property multicastOutgoingInterfaceLimit the same for outgoing-interface entries.
 * @property accessMulticastStateShare share of both limits that access and island routers get (smaller boxes).
 * @property softwareReplicationProbability chance that an access or island router replicates multicast in software
 * ([sk.open.mnetcast.jungle.simulator.model.MulticastReplication.softwareLatency]); 0 = never (the default; then no random draw
 * is made, so seeds give the same topologies as without this setting).
 * @property softwareReplicationLatency CPU-path latency of such a router.
 * @property softwareReplicationJitter standard deviation of that latency on an idle CPU.
 * @property softwareReplicationThroughput replication throughput ceiling of such a router.
 * @property softwareReplicationRate replication rate ceiling of such a router.
 */
data class GalaxyRouterSettings(
    val offsetStandardDeviation: Double = 1.0,
    val enumStandardDeviation: Double = 0.7,
    val capacityStep: Double = 0.2,
    val parameterStep: Double = 0.25,
    val baselineLatencyStep: Duration = 100.nanoseconds,
    val fabricLatencyStep: Duration = 250.nanoseconds,
    val coreVoqBufferProbability: Double = 0.3,
    val voqBufferProbability: Double = 0.05,
    val roleHardwareModelProbability: Double = 0.18,
    val roleQosProbability: Double = 0.24,
    val coreRendezvousPointProbability: Double = 0.5,
    val rendezvousPointProbability: Double = 0.1,
    val multicastRouteLimit: Int = Defaults.MULTICAST_ROUTE_LIMIT,
    val multicastOutgoingInterfaceLimit: Int = Defaults.MULTICAST_OUTGOING_INTERFACE_LIMIT,
    val accessMulticastStateShare: Double = 0.25,
    val softwareReplicationProbability: Double = 0.0,
    val softwareReplicationLatency: Duration = 100.microseconds,
    val softwareReplicationJitter: Duration = 20.microseconds,
    val softwareReplicationThroughput: Bandwidth = 2.gbps,
    val softwareReplicationRate: PacketRate = 300.kpps,
) {
    init {
        require(offsetStandardDeviation.isFinite() && offsetStandardDeviation >= 0.0) { "Offset standard deviation must be >= 0" }
        require(enumStandardDeviation.isFinite() && enumStandardDeviation >= 0.0) { "Enum standard deviation must be >= 0" }
        require(capacityStep in 0.0..0.45) { "Capacity step must be in [0, 0.45] so two steps down stay positive" }
        require(parameterStep in 0.0..0.45) { "Parameter step must be in [0, 0.45] so two steps down stay positive" }
        require(!baselineLatencyStep.isNegative() && !fabricLatencyStep.isNegative()) { "Latency steps must not be negative" }
        requireFraction(coreVoqBufferProbability, "core VOQ buffer probability")
        requireFraction(voqBufferProbability, "VOQ buffer probability")
        requireFraction(roleHardwareModelProbability, "role hardware model probability")
        requireFraction(roleQosProbability, "role QoS probability")
        requireFraction(coreRendezvousPointProbability, "core rendezvous point probability")
        requireFraction(rendezvousPointProbability, "rendezvous point probability")
        require(multicastRouteLimit > 0 && multicastOutgoingInterfaceLimit > 0) { "Multicast state limits must be positive" }
        require(accessMulticastStateShare > 0.0 && accessMulticastStateShare <= 1.0) { "Access multicast state share must be in (0, 1]" }
        requireFraction(softwareReplicationProbability, "software replication probability")
        require(!softwareReplicationLatency.isNegative()) { "Software replication latency must not be negative" }
        require(!softwareReplicationJitter.isNegative()) { "Software replication jitter must not be negative" }
        require(softwareReplicationThroughput > Bandwidth.ZERO && softwareReplicationRate > PacketRate.ZERO) {
            "Software replication ceilings must be positive"
        }
    }
}

private fun requireFraction(
    value: Double,
    name: String,
) = require(value in 0.0..1.0) { "The $name must be in [0, 1], was $value" }

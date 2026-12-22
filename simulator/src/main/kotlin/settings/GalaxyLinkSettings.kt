package sk.open.mnetcast.jungle.simulator.settings

import kotlinx.serialization.Serializable
import sk.open.mnetcast.jungle.simulator.units.Length
import sk.open.mnetcast.jungle.simulator.units.kilometers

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
@Serializable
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
    @Serializable(with = FloatingRangeSerializer::class)
    val routeFactor: ClosedFloatingPointRange<Double> = 1.2..1.5,
    val routersPerSite: Double = 2.0,
    val inSiteShortReachProbability: Double = 0.7,
    val defaultLengthProbability: Double = 0.72,
    @Serializable(with = LengthSerializer::class)
    val intraGalaxyLength: Length = 1.5.kilometers,
    @Serializable(with = LengthSerializer::class)
    val interGalaxyLength: Length = 8.kilometers,
    @Serializable(with = LengthSerializer::class)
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

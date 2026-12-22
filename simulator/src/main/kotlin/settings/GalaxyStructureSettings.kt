package sk.open.mnetcast.jungle.simulator.settings

import kotlinx.serialization.Serializable
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.gbps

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
@Serializable
data class GalaxyStructureSettings(
    val sizeStandardDeviation: Double = 0.18,
    val coreRouterProportion: Double = 0.05,
    val transportRouterProportion: Double = 0.15,
    val edgePorts: GaussianCount = GaussianCount(mean = 2.0, standardDeviation = 0.8, minimum = 1, maximum = 4),
    val meanSiteSubscribers: Int = 500,
    val siteSubscriberSpread: Double = 1.0,
    val transitProviders: Int = 3,
    val transitAttachments: Int = 2,
    @Serializable(with = BandwidthSerializer::class)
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

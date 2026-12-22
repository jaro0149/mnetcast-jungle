package sk.open.mnetcast.jungle.simulator.settings

import kotlinx.serialization.Serializable
import sk.open.mnetcast.jungle.simulator.generator.topology.GalaxyTopologyGenerator
import java.util.Random
import kotlin.math.roundToInt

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
@Serializable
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
@Serializable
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

/** Requires [value] to be a probability or share, in `0..1`. */
internal fun requireFraction(
    value: Double,
    name: String,
) = require(value in 0.0..1.0) { "The $name must be in [0, 1], was $value" }

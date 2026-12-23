package sk.open.mnetcast.jungle.simulator.generator.topology

import org.tinylog.kotlin.Logger
import sk.open.mnetcast.jungle.simulator.logging.onOneLine
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.settings.GalaxyLinkSettings
import sk.open.mnetcast.jungle.simulator.settings.GalaxySettings
import java.util.Random

/**
 * Creates a static, galaxy-shaped network topology with realistic hierarchy and sparse inter-galaxy links.
 *
 * Each galaxy gets core, transport and access tiers when its sampled size permits. Galaxies are
 * grouped into clusters and connected sparsely; inter-galaxy and inter-cluster paths use link
 * bundles with larger cardinalities at the cluster level, while a minority of intra-galaxy links
 * have small bundles. Bridges and occasional island chains between galaxies add less regular
 * structures. Routers are placed on a plane, and link lengths follow from their distances (see
 * [GalaxyLinkSettings.geographicLengths]). Router and size variation is Gaussian, while the model defaults remain
 * the most common configuration. Link speeds use compatible discrete profiles: 10GBASE-SR over
 * OM4, 10GBASE-T over Cat6A, 1 Gbps wireless, and short-/long-reach single-mode fibre speeds.
 * Routers place at most 48 interfaces on each slot/forwarding engine; router fabric, forwarding,
 * replication and per-engine buffers support the generated physical interfaces, including every
 * physical member of a bundle. Hardware, buffer, forwarding, fabric and QoS settings are sampled
 * around the model defaults with bounded Gaussian variation; the defaults remain the most common
 * values, and buffer reservations are kept within each engine's sampled capacity. Engines get an on-chip
 * shared buffer, or (mostly on core and bridge routers) a deep VOQ buffer. Access routers
 * (and core-only singleton galaxies) receive unconnected endpoint-facing ports suitable for source
 * and receiver interfaces. Link endpoints share the MTU; edge ports and
 * router roles receive varied, bounded interface shaping and QoS profiles. Routing metrics of links and
 * bundles are sampled from a Gaussian whose mean is the automatic, capacity-derived metric
 * ([sk.open.mnetcast.jungle.simulator.model.Link.autoMetric]) biased by the link's place and medium (cheap core-to-core links;
 * dearer links between galaxies, between clusters and along island chains; radio relay and free-space optics
 * penalised), with a standard deviation of a quarter of the mean; samples that round to the automatic metric
 * leave the link without an override, and a few links get a different metric per direction. Routers always store and forward. All probabilities and spreads are in [GalaxySettings].
 *
 * Example:
 * ```
 * val topology = GalaxyTopologyGenerator(
 *     clusterCount = 4,
 *     meanGalaxySize = 12.0,
 *     meanClusterSize = 2.0,
 *     seed = 41L,
 * ).generate("research-universe")
 * println("${topology.routers.size} routers, ${topology.links.size} links")
 * ```
 *
 * Only the static [Topology] is generated; no runtime [sk.open.mnetcast.jungle.simulator.runtime.NetworkState] is created.
 * Reusing a generator with a seed returns the same topology each time. Without a seed, each generation
 * uses a fresh random sequence.
 *
 * @param clusterCount exact number of clusters to create; must be positive.
 * @param meanGalaxySize mean number of routers in a galaxy; must be finite and positive. Sampling is
 * rounded to a positive whole number, so tiny galaxies may contain only a core and an access router;
 * a one-router galaxy puts endpoint-facing ports on its core.
 * @param meanClusterSize mean number of galaxies in each cluster; must be finite and positive. Each
 * cluster's sampled size is rounded to a positive whole number.
 * @param seed optional seed for repeatable output.
 * @param settings distributions of the generated structure, links and router settings; the defaults are
 * described above.
 */
class GalaxyTopologyGenerator(
    val clusterCount: Int,
    val meanGalaxySize: Double,
    val meanClusterSize: Double,
    val seed: Long? = null,
    val settings: GalaxySettings = GalaxySettings(),
) {
    init {
        require(clusterCount > 0) { "Cluster count must be positive" }
        require(meanGalaxySize.isFinite() && meanGalaxySize > 0.0) { "Mean galaxy size must be finite and positive" }
        require(meanClusterSize.isFinite() && meanClusterSize > 0.0) { "Mean cluster size must be finite and positive" }
    }

    /**
     * Generates a validated static topology with [name].
     *
     * @param name non-blank topology name.
     * @return the topology containing routers and physical links, but no runtime state.
     * @throws IllegalArgumentException if [name] is blank or a generated model violates a model invariant.
     */
    fun generate(name: String = "galaxy-universe"): Topology {
        require(name.isNotBlank()) { "Topology name must not be blank" }
        Logger.debug {
            "Generating topology '${name.onOneLine()}': $clusterCount clusters of $meanClusterSize galaxies of $meanGalaxySize routers, seed $seed"
        }
        val random = seed?.let { Random(it) } ?: Random()
        val plan = GalaxyPlanner(clusterCount, meanGalaxySize, meanClusterSize, random, settings.structure).create()
        // Site sizes have their own sequence, so they do not shift the rest of the topology.
        val siteRandom = seed?.let { Random(it xor SITE_SEED_SALT) } ?: Random()
        val topology = TopologyEmitter(random, settings, siteRandom).emit(name, plan)
        Logger.debug { "Generated ${topology.routers.size} routers and ${topology.links.size} links" }
        Logger.trace { "Generated topology: ${topology.toString().onOneLine()}" }
        return topology
    }
}

/** Mixed into the seed for the random sequence of site sizes. */
private const val SITE_SEED_SALT = 0x5175_B5C1_BE55L

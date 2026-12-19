package sk.open.topology.generator.topology

import sk.open.topology.model.RouterId
import java.util.Random
import kotlin.math.max
import kotlin.math.roundToInt

/** Plans galaxy hierarchy, cluster connections, bridges, and occasional island chains. */
internal class GalaxyPlanner(
    private val clusterCount: Int,
    private val meanGalaxySize: Double,
    private val meanClusterSize: Double,
    private val random: Random,
) {
    private val routers = mutableListOf<PlannedRouter>()
    private val links = mutableListOf<PlannedLink>()
    private val connectedPairs = mutableSetOf<Pair<String, String>>()
    private var bridgeNumber = 0

    /** Creates the planned graph using the supplied random sequence. */
    fun create(): TopologyPlan {
        val clusters = sampleClusters()
        val galaxies =
            (GalaxyGeneratorSettings.FIRST_GALAXY_NUMBER..clusters.sumOf { it.size })
                .map(::createGalaxy)
        clusters.forEach { cluster ->
            connectClusterGalaxies(cluster, galaxies)
        }
        clusters.zipWithNext().forEach { (first, second) ->
            connectGalaxies(galaxies[first.last()], galaxies[second.first()], LinkRegion.INTER_CLUSTER)
        }
        addIslandIfSelected(galaxies)
        return TopologyPlan(routers.toList(), links.toList())
    }

    /** Connects a cluster backbone and adds a bounded number of sparse, non-neighbor shortcuts. */
    private fun connectClusterGalaxies(
        cluster: List<Int>,
        galaxies: List<Galaxy>,
    ) {
        val connectedGalaxyPairs = mutableSetOf<Pair<Int, Int>>()

        fun connect(
            first: Int,
            second: Int,
        ) {
            val pair = if (first < second) first to second else second to first
            if (connectedGalaxyPairs.add(pair)) {
                connectGalaxies(galaxies[first], galaxies[second], LinkRegion.INTER_GALAXY)
            }
        }

        cluster.zipWithNext().forEach { (first, second) -> connect(first, second) }
        if (cluster.size > GalaxyGeneratorSettings.MINIMUM_CLUSTER_SIZE_FOR_CLOSING_LINK &&
            random.nextDouble() < GalaxyGeneratorSettings.CLUSTER_CLOSING_LINK_PROBABILITY
        ) {
            connect(cluster.first(), cluster.last())
        }
        if (cluster.size < GalaxyGeneratorSettings.MINIMUM_CLUSTER_SIZE_FOR_SHORTCUTS) return

        cluster.forEach { first ->
            if (random.nextDouble() >= GalaxyGeneratorSettings.SPARSE_GALAXY_LINK_PROBABILITY) return@forEach
            val second = cluster[random.nextInt(cluster.size)]
            val pair = if (first < second) first to second else second to first
            val isClosingPair = pair.first == cluster.first() && pair.second == cluster.last()
            if (kotlin.math.abs(first - second) > GalaxyGeneratorSettings.NEIGHBOR_GALAXY_INDEX_DISTANCE && !isClosingPair) {
                connect(first, second)
            }
        }
    }

    private fun sampleClusters(): List<List<Int>> {
        val clusters = mutableListOf<List<Int>>()
        var firstGalaxy = GalaxyGeneratorSettings.ZERO_BASED_FIRST_GALAXY_INDEX
        repeat(clusterCount) {
            val size =
                sampleSize(
                    meanClusterSize,
                    max(
                        GalaxyGeneratorSettings.MINIMUM_CLUSTER_SIZE_DEVIATION,
                        meanClusterSize * GalaxyGeneratorSettings.CLUSTER_SIZE_DEVIATION_PROPORTION,
                    ),
                )
            clusters += (firstGalaxy until firstGalaxy + size).toList()
            firstGalaxy += size
        }
        return clusters
    }

    private fun createGalaxy(number: Int): Galaxy {
        val size =
            sampleSize(
                meanGalaxySize,
                max(
                    GalaxyGeneratorSettings.MINIMUM_GALAXY_SIZE_DEVIATION,
                    meanGalaxySize * GalaxyGeneratorSettings.GALAXY_SIZE_DEVIATION_PROPORTION,
                ),
            )
        val id = number.toString().padStart(GalaxyGeneratorSettings.GALAXY_ID_WIDTH, '0')
        val tiers = mutableListOf<List<PlannedRouter>>()

        fun addTier(
            role: RouterTierRole,
            tier: Int,
            count: Int,
        ): List<PlannedRouter> {
            val nodes =
                List(count) { offset ->
                    val roleName =
                        if (tier == GalaxyGeneratorSettings.ROOT_TIER) {
                            role.label
                        } else {
                            "${role.label}-$tier"
                        }
                    val routerNumber =
                        (offset + GalaxyGeneratorSettings.FIRST_ROUTER_NUMBER)
                            .toString()
                            .padStart(GalaxyGeneratorSettings.ROUTER_ID_WIDTH, '0')
                    PlannedRouter(
                        "g$id-$roleName-$routerNumber",
                        role,
                        edgePortCount =
                            if (role == RouterTierRole.ACCESS ||
                                (role == RouterTierRole.CORE && size == GalaxyGeneratorSettings.CORE_ONLY_GALAXY_SIZE)
                            ) {
                                sampleSize(
                                    GalaxyGeneratorSettings.EDGE_PORT_COUNT_MEAN,
                                    GalaxyGeneratorSettings.EDGE_PORT_COUNT_STANDARD_DEVIATION,
                                ).coerceIn(
                                    GalaxyGeneratorSettings.MINIMUM_EDGE_PORT_COUNT,
                                    GalaxyGeneratorSettings.MAXIMUM_EDGE_PORT_COUNT,
                                )
                            } else {
                                GalaxyGeneratorSettings.NO_EDGE_PORTS
                            },
                    )
                }
            routers += nodes
            tiers += nodes
            return nodes
        }

        val coreCount =
            if (size >= GalaxyGeneratorSettings.MINIMUM_GALAXY_SIZE_FOR_REDUNDANT_CORE) {
                max(
                    GalaxyGeneratorSettings.MINIMUM_REDUNDANT_CORE_ROUTER_COUNT,
                    (size * GalaxyGeneratorSettings.CORE_ROUTER_PROPORTION).roundToInt(),
                )
            } else {
                GalaxyGeneratorSettings.MINIMUM_CORE_ROUTER_COUNT
            }
        val core = addTier(RouterTierRole.CORE, GalaxyGeneratorSettings.ROOT_TIER, coreCount)
        when (size) {
            GalaxyGeneratorSettings.CORE_ONLY_GALAXY_SIZE -> {
            }

            GalaxyGeneratorSettings.CORE_AND_ACCESS_GALAXY_SIZE -> {
                addTier(
                    RouterTierRole.ACCESS,
                    GalaxyGeneratorSettings.FIRST_TIER,
                    GalaxyGeneratorSettings.MINIMUM_ACCESS_ROUTER_COUNT,
                )
            }

            GalaxyGeneratorSettings.CORE_TRANSPORT_AND_ACCESS_GALAXY_SIZE -> {
                addTier(
                    RouterTierRole.TRANSPORT,
                    GalaxyGeneratorSettings.FIRST_TIER,
                    GalaxyGeneratorSettings.MINIMUM_TRANSPORT_ROUTER_COUNT,
                )
                addTier(
                    RouterTierRole.ACCESS,
                    GalaxyGeneratorSettings.FIRST_TIER,
                    GalaxyGeneratorSettings.MINIMUM_ACCESS_ROUTER_COUNT,
                )
            }

            else -> {
                val transportLayerCount =
                    if (size >= GalaxyGeneratorSettings.MINIMUM_GALAXY_SIZE_FOR_TWO_TRANSPORT_LAYERS) {
                        GalaxyGeneratorSettings.TWO_TRANSPORT_LAYERS
                    } else {
                        GalaxyGeneratorSettings.ONE_TRANSPORT_LAYER
                    }
                val accessLayerCount =
                    if (size - coreCount - transportLayerCount >= GalaxyGeneratorSettings.MINIMUM_ACCESS_NODES_FOR_TWO_LAYERS) {
                        GalaxyGeneratorSettings.TWO_ACCESS_LAYERS
                    } else {
                        GalaxyGeneratorSettings.ONE_ACCESS_LAYER
                    }
                val targetTransportCount =
                    max(
                        GalaxyGeneratorSettings.MINIMUM_TRANSPORT_ROUTER_COUNT,
                        (size * GalaxyGeneratorSettings.TRANSPORT_ROUTER_PROPORTION).roundToInt(),
                    )
                val availableForTransport = size - coreCount - accessLayerCount
                val transportCount =
                    minOf(targetTransportCount, availableForTransport / transportLayerCount)
                        .coerceAtLeast(GalaxyGeneratorSettings.MINIMUM_TRANSPORT_ROUTER_COUNT)
                repeat(transportLayerCount) { tier ->
                    addTier(RouterTierRole.TRANSPORT, tier + GalaxyGeneratorSettings.FIRST_TIER, transportCount)
                }

                val accessCount = size - coreCount - transportLayerCount * transportCount
                val firstAccessCount =
                    (accessCount + GalaxyGeneratorSettings.ONE_EXTRA_ROUTER_FOR_ODD_SPLIT) /
                        GalaxyGeneratorSettings.TWO_ACCESS_LAYERS
                addTier(RouterTierRole.ACCESS, GalaxyGeneratorSettings.FIRST_TIER, firstAccessCount)
                if (accessCount > GalaxyGeneratorSettings.MINIMUM_ACCESS_ROUTER_COUNT) {
                    addTier(
                        RouterTierRole.ACCESS,
                        GalaxyGeneratorSettings.SECOND_TIER,
                        accessCount / GalaxyGeneratorSettings.TWO_ACCESS_LAYERS,
                    )
                }
            }
        }

        connectCoreRouters(core)
        tiers.zipWithNext().forEach { (upper, lower) -> connectTiers(upper, lower) }
        val transportTiers = tiers.filter { it.firstOrNull()?.role == RouterTierRole.TRANSPORT }
        transportTiers.drop(1).forEach { connectTiers(core, it) }
        tiers.drop(1).forEach(::addLateralLinks)
        if (transportTiers.size >= GalaxyGeneratorSettings.MINIMUM_TRANSPORT_TIER_COUNT_FOR_EXTRA_CORE_LINKS) {
            tiers.last().forEach { access ->
                if (random.nextDouble() < GalaxyGeneratorSettings.EXTRA_CORE_ACCESS_LINK_PROBABILITY) {
                    addLink(core.first().id, access.id, LinkRegion.INTRA_GALAXY)
                }
            }
        }
        return Galaxy(core.first().id)
    }

    /** Connects the core routers in a ring so each one participates in the galaxy backbone. */
    private fun connectCoreRouters(core: List<PlannedRouter>) {
        if (core.size < GalaxyGeneratorSettings.MINIMUM_REDUNDANT_CORE_ROUTER_COUNT) return
        core.forEachIndexed { index, router ->
            addLink(router.id, core[(index + 1) % core.size].id, LinkRegion.INTRA_GALAXY)
        }
    }

    /** Connects adjacent tiers with redundant round-robin uplinks and ensures every parent is used. */
    private fun connectTiers(
        upper: List<PlannedRouter>,
        lower: List<PlannedRouter>,
    ) {
        lower.forEachIndexed { index, child ->
            val primaryParent = index % upper.size
            addLink(upper[primaryParent].id, child.id, LinkRegion.INTRA_GALAXY)
            if (upper.size >= GalaxyGeneratorSettings.MINIMUM_UPPER_TIER_SIZE_FOR_REDUNDANCY) {
                addLink(upper[(primaryParent + 1) % upper.size].id, child.id, LinkRegion.INTRA_GALAXY)
            }
        }
        upper.forEachIndexed { index, parent ->
            addLink(parent.id, lower[index % lower.size].id, LinkRegion.INTRA_GALAXY)
        }
    }

    /** Adds at most one optional lateral link per router, keeping tier link growth linear. */
    private fun addLateralLinks(tier: List<PlannedRouter>) {
        if (tier.size < GalaxyGeneratorSettings.MINIMUM_TIER_SIZE_FOR_LATERAL_LINKS) return
        tier.forEachIndexed { index, router ->
            if (random.nextDouble() < GalaxyGeneratorSettings.LATERAL_LINK_PROBABILITY) {
                addLink(router.id, tier[(index + 1) % tier.size].id, LinkRegion.INTRA_GALAXY)
            }
        }
    }

    private fun connectGalaxies(
        first: Galaxy,
        second: Galaxy,
        region: LinkRegion,
    ) {
        val bridgeRoll = random.nextDouble()
        val bridgeCount =
            when {
                bridgeRoll < GalaxyGeneratorSettings.ONE_BRIDGE_PROBABILITY_LIMIT -> GalaxyGeneratorSettings.ONE_BRIDGE_COUNT
                bridgeRoll < GalaxyGeneratorSettings.TWO_BRIDGE_PROBABILITY_LIMIT -> GalaxyGeneratorSettings.TWO_BRIDGE_COUNT
                else -> GalaxyGeneratorSettings.NO_BRIDGES
            }
        var previous = first.coreId
        repeat(bridgeCount) {
            val bridgeId =
                "${RouterTierRole.BRIDGE.label}-${(++bridgeNumber).toString().padStart(GalaxyGeneratorSettings.BRIDGE_ID_WIDTH, '0')}"
            routers += PlannedRouter(bridgeId, RouterTierRole.BRIDGE)
            addLink(previous, bridgeId, region)
            previous = bridgeId
        }
        addLink(previous, second.coreId, region)
    }

    private fun addIslandIfSelected(galaxies: List<Galaxy>) {
        if (random.nextDouble() >= GalaxyGeneratorSettings.ISLAND_PROBABILITY) return
        val starCount =
            if (random.nextDouble() < GalaxyGeneratorSettings.THREE_ROUTER_ISLAND_PROBABILITY) {
                GalaxyGeneratorSettings.THREE_ROUTER_ISLAND_SIZE
            } else {
                GalaxyGeneratorSettings.TWO_ROUTER_ISLAND_SIZE
            }
        val stars =
            List(starCount) { offset ->
                val starNumber =
                    (offset + GalaxyGeneratorSettings.FIRST_ROUTER_NUMBER)
                        .toString()
                        .padStart(GalaxyGeneratorSettings.ROUTER_ID_WIDTH, '0')
                PlannedRouter(
                    "${RouterTierRole.ISLAND.label}-$starNumber",
                    RouterTierRole.ISLAND,
                )
            }
        routers += stars
        stars.zipWithNext().forEach { (first, second) -> addLink(first.id, second.id, LinkRegion.ISLAND) }

        val firstGalaxy = random.nextInt(galaxies.size)
        addLink(galaxies[firstGalaxy].coreId, stars.first().id, LinkRegion.ISLAND)
        if (galaxies.size >= GalaxyGeneratorSettings.MINIMUM_GALAXIES_FOR_ISLAND_BRIDGE) {
            val secondOffset = random.nextInt(galaxies.size - 1)
            val secondGalaxy = if (secondOffset >= firstGalaxy) secondOffset + 1 else secondOffset
            addLink(stars.last().id, galaxies[secondGalaxy].coreId, LinkRegion.ISLAND)
        }
    }

    private fun addLink(
        first: RouterId,
        second: RouterId,
        region: LinkRegion,
    ) {
        val pair = if (first < second) first to second else second to first
        if (connectedPairs.add(pair)) links += PlannedLink(first, second, region)
    }

    private fun sampleSize(
        mean: Double,
        deviation: Double,
    ): Int =
        (mean + random.nextGaussian() * deviation)
            .roundToInt()
            .coerceAtLeast(GalaxyGeneratorSettings.MINIMUM_GENERATED_SIZE)
}

/** The core identifier used as the attachment point for inter-galaxy paths. */
private data class Galaxy(
    val coreId: RouterId,
)

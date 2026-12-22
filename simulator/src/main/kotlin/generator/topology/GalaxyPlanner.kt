package sk.open.mnetcast.jungle.simulator.generator.topology

import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.settings.GalaxyStructureSettings
import java.util.Random
import kotlin.math.max
import kotlin.math.roundToInt

/** Plans galaxy hierarchy, cluster connections, bridges, and occasional island chains. */
internal class GalaxyPlanner(
    private val clusterCount: Int,
    private val meanGalaxySize: Double,
    private val meanClusterSize: Double,
    private val random: Random,
    private val settings: GalaxyStructureSettings = GalaxyStructureSettings(),
) {
    private val routers = mutableListOf<PlannedRouter>()
    private val links = mutableListOf<PlannedLink>()
    private val connectedPairs = mutableSetOf<Pair<String, String>>()
    private var bridgeNumber = 0

    /** Creates the planned graph using the supplied random sequence. */
    fun create(): TopologyPlan {
        val clusters = sampleClusters()
        val galaxies =
            (1..clusters.sumOf { it.size })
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
        if (cluster.size > 2 &&
            random.nextDouble() < settings.clusterClosingLinkProbability
        ) {
            connect(cluster.first(), cluster.last())
        }
        if (cluster.size < 4) return

        cluster.forEach { first ->
            if (random.nextDouble() >= settings.galaxyShortcutProbability) return@forEach
            val second = cluster[random.nextInt(cluster.size)]
            val pair = if (first < second) first to second else second to first
            val isClosingPair = pair.first == cluster.first() && pair.second == cluster.last()
            if (kotlin.math.abs(first - second) > 1 && !isClosingPair) {
                connect(first, second)
            }
        }
    }

    private fun sampleClusters(): List<List<Int>> {
        val clusters = mutableListOf<List<Int>>()
        var firstGalaxy = 0
        repeat(clusterCount) {
            val size =
                sampleSize(
                    meanClusterSize,
                    max(MINIMUM_CLUSTER_SIZE_DEVIATION, meanClusterSize * settings.sizeStandardDeviation),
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
                max(MINIMUM_GALAXY_SIZE_DEVIATION, meanGalaxySize * settings.sizeStandardDeviation),
            )
        val id = number.toString().padStart(GALAXY_ID_WIDTH, '0')
        val tiers = mutableListOf<List<PlannedRouter>>()

        fun addTier(
            role: RouterTierRole,
            tier: Int,
            count: Int,
        ): List<PlannedRouter> {
            val nodes =
                List(count) { offset ->
                    val roleName =
                        if (tier == 0) {
                            role.label
                        } else {
                            "${role.label}-$tier"
                        }
                    val routerNumber =
                        (offset + 1)
                            .toString()
                            .padStart(ROUTER_ID_WIDTH, '0')
                    PlannedRouter(
                        "g$id-$roleName-$routerNumber",
                        role,
                        edgePortCount =
                            if (role == RouterTierRole.ACCESS ||
                                (role == RouterTierRole.CORE && size == 1)
                            ) {
                                settings.edgePorts.sample(random)
                            } else {
                                0
                            },
                    )
                }
            routers += nodes
            tiers += nodes
            return nodes
        }

        val coreCount =
            if (size >= 4) {
                max(2, (size * settings.coreRouterProportion).roundToInt())
            } else {
                1
            }
        val core = addTier(RouterTierRole.CORE, 0, coreCount)
        when (size) {
            1 -> {
            }

            2 -> {
                addTier(RouterTierRole.ACCESS, 1, 1)
            }

            3 -> {
                addTier(RouterTierRole.TRANSPORT, 1, 1)
                addTier(RouterTierRole.ACCESS, 1, 1)
            }

            else -> {
                val transportLayerCount =
                    if (size >= MINIMUM_GALAXY_SIZE_FOR_TWO_TRANSPORT_TIERS) 2 else 1
                val accessLayerCount =
                    if (size - coreCount - transportLayerCount >= 2) 2 else 1
                val targetTransportCount =
                    max(1, (size * settings.transportRouterProportion).roundToInt())
                val availableForTransport = size - coreCount - accessLayerCount
                val transportCount =
                    minOf(targetTransportCount, availableForTransport / transportLayerCount)
                        .coerceAtLeast(1)
                repeat(transportLayerCount) { tier ->
                    addTier(RouterTierRole.TRANSPORT, tier + 1, transportCount)
                }

                val accessCount = size - coreCount - transportLayerCount * transportCount
                addTier(RouterTierRole.ACCESS, 1, (accessCount + 1) / 2)
                if (accessCount > 1) addTier(RouterTierRole.ACCESS, 2, accessCount / 2)
            }
        }

        connectCoreRouters(core)
        tiers.zipWithNext().forEach { (upper, lower) -> connectTiers(upper, lower) }
        val transportTiers = tiers.filter { it.firstOrNull()?.role == RouterTierRole.TRANSPORT }
        transportTiers.drop(1).forEach { connectTiers(core, it) }
        tiers.drop(1).forEach(::addLateralLinks)
        if (transportTiers.size >= 2) {
            tiers.last().forEach { access ->
                if (random.nextDouble() < settings.extraCoreAccessLinkProbability) {
                    addLink(core.first().id, access.id, LinkRegion.INTRA_GALAXY)
                }
            }
        }
        return Galaxy(core.first().id)
    }

    /** Connects the core routers in a ring so each one participates in the galaxy backbone. */
    private fun connectCoreRouters(core: List<PlannedRouter>) {
        if (core.size < 2) return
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
            if (upper.size >= 2) {
                addLink(upper[(primaryParent + 1) % upper.size].id, child.id, LinkRegion.INTRA_GALAXY)
            }
        }
        upper.forEachIndexed { index, parent ->
            addLink(parent.id, lower[index % lower.size].id, LinkRegion.INTRA_GALAXY)
        }
    }

    /** Adds at most one optional lateral link per router, keeping tier link growth linear. */
    private fun addLateralLinks(tier: List<PlannedRouter>) {
        if (tier.size < 2) return
        tier.forEachIndexed { index, router ->
            if (random.nextDouble() < settings.lateralLinkProbability) {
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
                bridgeRoll < settings.oneBridgeProbability -> 1
                bridgeRoll < settings.oneBridgeProbability + settings.twoBridgeProbability -> 2
                else -> 0
            }
        var previous = first.coreId
        repeat(bridgeCount) {
            val bridgeId =
                "${RouterTierRole.BRIDGE.label}-${(++bridgeNumber).toString().padStart(BRIDGE_ID_WIDTH, '0')}"
            routers += PlannedRouter(bridgeId, RouterTierRole.BRIDGE)
            addLink(previous, bridgeId, region)
            previous = bridgeId
        }
        addLink(previous, second.coreId, region)
    }

    private fun addIslandIfSelected(galaxies: List<Galaxy>) {
        if (random.nextDouble() >= settings.islandProbability) return
        val starCount =
            if (random.nextDouble() < settings.threeRouterIslandProbability) 3 else 2
        val stars =
            List(starCount) { offset ->
                val starNumber =
                    (offset + 1)
                        .toString()
                        .padStart(ROUTER_ID_WIDTH, '0')
                PlannedRouter(
                    "${RouterTierRole.ISLAND.label}-$starNumber",
                    RouterTierRole.ISLAND,
                )
            }
        routers += stars
        stars.zipWithNext().forEach { (first, second) -> addLink(first.id, second.id, LinkRegion.ISLAND) }

        val firstGalaxy = random.nextInt(galaxies.size)
        addLink(galaxies[firstGalaxy].coreId, stars.first().id, LinkRegion.ISLAND)
        if (galaxies.size >= 2) {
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
            .coerceAtLeast(1)
}

private const val GALAXY_ID_WIDTH = 3
private const val ROUTER_ID_WIDTH = 2
private const val BRIDGE_ID_WIDTH = 3
private const val MINIMUM_CLUSTER_SIZE_DEVIATION = 0.5
private const val MINIMUM_GALAXY_SIZE_DEVIATION = 0.75
private const val MINIMUM_GALAXY_SIZE_FOR_TWO_TRANSPORT_TIERS = 6

/** The core identifier used as the attachment point for inter-galaxy paths. */
private data class Galaxy(
    val coreId: RouterId,
)

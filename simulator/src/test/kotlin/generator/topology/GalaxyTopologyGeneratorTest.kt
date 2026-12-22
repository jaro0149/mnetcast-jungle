package sk.open.mnetcast.jungle.simulator.generator.topology

import sk.open.mnetcast.jungle.simulator.model.Defaults
import sk.open.mnetcast.jungle.simulator.model.FreeSpaceOptics
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.Link
import sk.open.mnetcast.jungle.simulator.model.MultiModeFibre
import sk.open.mnetcast.jungle.simulator.model.RadioRelay
import sk.open.mnetcast.jungle.simulator.model.TwistedPair
import sk.open.mnetcast.jungle.simulator.model.VoqBuffer
import sk.open.mnetcast.jungle.simulator.model.WirelessMedium
import sk.open.mnetcast.jungle.simulator.settings.GalaxyLinkSettings
import sk.open.mnetcast.jungle.simulator.settings.GalaxyRouterSettings
import sk.open.mnetcast.jungle.simulator.settings.GalaxySettings
import sk.open.mnetcast.jungle.simulator.settings.GalaxyStructureSettings
import sk.open.mnetcast.jungle.simulator.settings.GaussianCount
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.kilometers
import sk.open.mnetcast.jungle.simulator.units.sum
import java.util.Random
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.microseconds

/** Tests for the deterministic topology planning and model emission of [GalaxyTopologyGenerator]. */
class GalaxyTopologyGeneratorTest {
    @Test
    fun `edge ports serve log-normal subscriber sites drawn after everything else`() {
        val topology = GalaxyTopologyGenerator(clusterCount = 3, meanGalaxySize = 10.0, meanClusterSize = 2.0, seed = 31L).generate()
        val edges = topology.routers.flatMap { r -> r.interfaces.filter { topology.isEndpointPort(r.ref(it.name)) } }
        val linked = topology.routers.flatMap { r -> r.interfaces.filterNot { topology.isEndpointPort(r.ref(it.name)) } }
        assertTrue(edges.all { it.subscribers >= 1 } && linked.all { it.subscribers == 0 })
        val mean = edges.map { it.subscribers }.average()
        assertTrue(mean in 300.0..750.0, "mean site $mean")
        assertTrue(edges.maxOf { it.subscribers } > 4 * edges.map { it.subscribers }.sorted()[edges.size / 2], "a few large sites")

        // Without subscribers the rest of the topology is the same.
        val unknown =
            GalaxyTopologyGenerator(
                clusterCount = 3,
                meanGalaxySize = 10.0,
                meanClusterSize = 2.0,
                seed = 31L,
                settings = GalaxySettings(structure = GalaxyStructureSettings(meanSiteSubscribers = 0)),
            ).generate()
        assertTrue(unknown.routers.flatMap { it.interfaces }.all { it.subscribers == 0 })
        assertEquals(
            unknown,
            topology.copy(
                routers =
                    topology.routers.map { r ->
                        r.copy(slots = r.slots.map { slot -> slot.copy(interfaces = slot.interfaces.map { it.copy(subscribers = 0) }) })
                    },
            ),
        )
        assertFailsWith<IllegalArgumentException> { GalaxyStructureSettings(meanSiteSubscribers = -1) }
        assertFailsWith<IllegalArgumentException> { GalaxyStructureSettings(siteSubscriberSpread = -0.1) }
    }

    @Test
    fun `rejects invalid dimensions and topology names`() {
        assertFailsWith<IllegalArgumentException> { GalaxyTopologyGenerator(0, 5.0, 2.0) }
        assertFailsWith<IllegalArgumentException> { GalaxyTopologyGenerator(1, 0.0, 2.0) }
        assertFailsWith<IllegalArgumentException> { GalaxyTopologyGenerator(1, Double.NaN, 2.0) }
        assertFailsWith<IllegalArgumentException> { GalaxyTopologyGenerator(1, 5.0, Double.POSITIVE_INFINITY) }
        assertFailsWith<IllegalArgumentException> { GalaxyTopologyGenerator(1, 5.0, 2.0).generate(" ") }
    }

    @Test
    fun `supports a singleton cluster and creates one galaxy per unit-sized cluster`() {
        val singleton = GalaxyTopologyGenerator(1, 1.0, 1.0, seed = 12L).generate()
        val singletonCore = singleton.routers.single { it.id == "g001-core-01" }
        val singletonEdgePorts = singletonCore.interfaces.filter { it.description.startsWith("Endpoint-facing edge port") }
        assertTrue(singletonEdgePorts.isNotEmpty())
        assertTrue(singletonEdgePorts.all { singleton.linkAt(InterfaceRef(singletonCore.id, it.name)) == null })

        val universe = GalaxyTopologyGenerator(7, 3.0, 1.0, seed = 45L).generate()
        assertEquals(8, galaxyCount(universe))
        val accessRouters = universe.routers.filter { "-access-" in it.id }
        assertTrue(accessRouters.isNotEmpty())
        assertTrue(
            accessRouters.all { router ->
                router.interfaces
                    .filter { it.description.startsWith("Endpoint-facing edge port") }
                    .also { ports -> assertTrue(ports.isNotEmpty(), router.id) }
                    .all { universe.linkAt(InterfaceRef(router.id, it.name)) == null }
            },
        )
        assertValidEndpoints(universe)
    }

    @Test
    fun `samples independent positive cluster sizes and preserves their exact total`() {
        val oneCluster = GalaxyTopologyGenerator(1, 4.0, 8.0, seed = 3L).generate()
        assertTrue(galaxyCount(oneCluster) in 1..20)

        val multiCluster = GalaxyTopologyGenerator(7, 4.0, 3.0, seed = 45L).generate()
        assertEquals(21, galaxyCount(multiCluster))
        assertTrue(backboneIsConnected(multiCluster))

        val unitClusters = GalaxyTopologyGenerator(7, 4.0, 1.0, seed = 45L).generate()
        val moreClusters = GalaxyTopologyGenerator(14, 4.0, 1.0, seed = 45L).generate()
        assertTrue(galaxyCount(moreClusters) > galaxyCount(unitClusters))
        assertTrue(galaxyCount(multiCluster) > galaxyCount(unitClusters))
    }

    @Test
    fun `creates hierarchical dense galaxies with sparse connected cluster links`() {
        val topology = GalaxyTopologyGenerator(9, 20.0, 3.0, seed = 41L).generate()
        val firstGalaxy = topology.routers.filter { it.id.startsWith("g001-") }
        val coreIds = firstGalaxy.filter { it.id.startsWith("g001-core-") }.map { it.id }
        val transport1Ids = firstGalaxy.filter { it.id.startsWith("g001-transport-1-") }.map { it.id }
        val transport2Ids = firstGalaxy.filter { it.id.startsWith("g001-transport-2-") }.map { it.id }
        assertTrue(coreIds.size >= 2)
        assertTrue(transport1Ids.isNotEmpty())
        assertTrue(transport2Ids.isNotEmpty())
        assertTrue(firstGalaxy.any { it.id.startsWith("g001-access-2-") })

        coreIds.forEach { coreId ->
            assertTrue(
                topology.links.any { link ->
                    link.endpoints.any { it.routerId == coreId } &&
                        link.endpoints.any { it.routerId in transport1Ids }
                },
            )
            assertTrue(
                topology.links.any { link ->
                    link.endpoints.any { it.routerId == coreId } &&
                        link.endpoints.any { it.routerId in transport2Ids }
                },
            )
        }
        assertTrue(galaxyIsConnected(topology))

        val internalLinks =
            logicalLinks(topology).filter { link ->
                galaxyId(link.a.routerId) == "g001" && galaxyId(link.b.routerId) == "g001"
            }
        val directInterGalaxyLinks =
            logicalLinks(topology).count { link ->
                val first = galaxyId(link.a.routerId)
                val second = galaxyId(link.b.routerId)
                first != null && second != null && first != second
            }
        assertTrue(internalLinks.size > directInterGalaxyLinks)
        assertTrue(backboneIsConnected(topology))
        assertValidEndpoints(topology)
    }

    @Test
    fun `bundles scale with network hierarchy and preserve shared member settings`() {
        var observedIntraGalaxyBundle = false
        var observedIntraGalaxyStandaloneLink = false
        var observedInterGalaxyBundle = false
        var observedInterClusterBundle = false

        (0L..30L).forEach { seed ->
            val topology = GalaxyTopologyGenerator(4, 16.0, 4.0, seed).generate()
            topology.bundles.forEach { bundle ->
                when {
                    bundle.id.startsWith("bundle-intra-galaxy-") -> {
                        assertTrue(bundle.members.size in 2..3)
                        assertEquals(
                            1,
                            bundle.routers
                                .map { it.substringBefore('-') }
                                .toSet()
                                .size,
                        )
                        observedIntraGalaxyBundle = true
                    }

                    bundle.id.startsWith("bundle-inter-galaxy-") -> {
                        assertTrue(bundle.members.size in 2..4)
                        observedInterGalaxyBundle = true
                    }

                    bundle.id.startsWith("bundle-inter-cluster-") -> {
                        assertTrue(bundle.members.size in 4..8)
                        observedInterClusterBundle = true
                    }

                    else -> {
                        error("Unexpected generated bundle id ${bundle.id}")
                    }
                }

                val memberSpeeds =
                    bundle.members.flatMap { member ->
                        listOf(topology.interfaceAt(member.a).speed, topology.interfaceAt(member.b).speed)
                    }
                assertEquals(1, memberSpeeds.toSet().size)
                assertEquals(
                    1,
                    bundle.members
                        .map { it.length }
                        .toSet()
                        .size,
                )
                assertEquals(
                    1,
                    bundle.members
                        .map { it.medium }
                        .toSet()
                        .size,
                )
                val memberCapacity =
                    bundle.members
                        .map { topology.capacityOf(it) }
                        .drop(1)
                        .fold(topology.capacityOf(bundle.members.first())) { total, capacity -> total + capacity }
                assertEquals(memberCapacity, topology.capacityOf(bundle))
            }

            observedIntraGalaxyStandaloneLink =
                observedIntraGalaxyStandaloneLink ||
                logicalLinks(topology)
                    .any { link ->
                        link.bundle == null &&
                            galaxyId(link.a.routerId) != null &&
                            galaxyId(link.a.routerId) == galaxyId(link.b.routerId)
                    }
            assertEquals(
                topology.links.size,
                topology.links
                    .map { it.id }
                    .toSet()
                    .size,
            )
            assertEquals(
                topology.bundles.size,
                topology.bundles
                    .map { it.id }
                    .toSet()
                    .size,
            )
            assertValidEndpoints(topology)
        }

        assertTrue(observedIntraGalaxyBundle, "Expected occasional small bundles inside galaxies")
        assertTrue(observedIntraGalaxyStandaloneLink, "Most intra-galaxy links should remain standalone")
        assertTrue(observedInterGalaxyBundle, "Expected bundles between galaxies")
        assertTrue(observedInterClusterBundle, "Expected higher-cardinality bundles between clusters")
    }

    @Test
    fun `bundles cover direct and bridged galaxy paths without bundling islands`() {
        var observedDirectGalaxyBundle = false
        var observedBridgedGalaxyBundle = false
        var observedDirectClusterBundle = false
        var observedBridgedClusterBundle = false

        (0L..150L).forEach { seed ->
            val topology = GalaxyTopologyGenerator(3, 5.0, 3.0, seed).generate()
            topology.bundles.forEach { bundle ->
                val routers = bundle.routers
                val hasBridge = routers.any { it.startsWith("bridge-") }
                when {
                    bundle.id.startsWith("bundle-inter-galaxy-") -> {
                        assertTrue(bundle.members.size in 2..4)
                        if (hasBridge) observedBridgedGalaxyBundle = true else observedDirectGalaxyBundle = true
                    }

                    bundle.id.startsWith("bundle-inter-cluster-") -> {
                        assertTrue(bundle.members.size in 4..8)
                        if (hasBridge) observedBridgedClusterBundle = true else observedDirectClusterBundle = true
                    }
                }
            }

            val islandIds =
                topology.routers
                    .map { it.id }
                    .filter { it.startsWith("island-") }
                    .toSet()
            topology.links
                .filter { link -> link.a.routerId in islandIds || link.b.routerId in islandIds }
                .forEach { link -> assertEquals(null, link.bundle) }
            assertValidEndpoints(topology)
        }

        assertTrue(observedDirectGalaxyBundle, "Expected a direct bundled connection between galaxies")
        assertTrue(observedBridgedGalaxyBundle, "Expected bundled segments on a bridged galaxy path")
        assertTrue(observedDirectClusterBundle, "Expected a direct bundled connection between clusters")
        assertTrue(observedBridgedClusterBundle, "Expected bundled segments on a bridged cluster path")
    }

    @Test
    fun `keeps a singleton galaxy and its optional island links standalone`() {
        var observedSingletonGalaxy = false
        (0L..50L).forEach { seed ->
            val topology = GalaxyTopologyGenerator(1, 1.0, 1.0, seed).generate()
            if (galaxyCount(topology) != 1 || topology.routers.count { it.id.startsWith("g001-") } != 1) return@forEach
            observedSingletonGalaxy = true

            assertTrue(topology.bundles.isEmpty())
            assertTrue(topology.links.all { it.bundle == null })
            assertEquals(
                topology.links.size,
                topology.links
                    .map { it.id }
                    .toSet()
                    .size,
            )
            assertValidEndpoints(topology)
        }
        assertTrue(observedSingletonGalaxy)
    }

    @Test
    fun `keeps small galaxies connected and adds redundant cores from size four`() {
        val sampledGalaxies =
            (1..8).map { meanSize ->
                GalaxyTopologyGenerator(1, meanSize.toDouble(), 1.0, seed = meanSize.toLong()).generate()
            }

        sampledGalaxies.forEach { topology ->
            val galaxyRouters = topology.routers.filter { it.id.startsWith("g001-") }
            val coreCount = galaxyRouters.count { it.id.startsWith("g001-core-") }
            assertEquals(galaxyRouters.size, galaxyRouters.distinctBy { it.id }.size)
            assertEquals(galaxyRouters.size >= 4, coreCount >= 2)
            assertTrue(galaxyIsConnected(topology))
            assertValidEndpoints(topology)
        }
    }

    @Test
    fun `scales core and transport tiers with galaxy size while keeping links bounded`() {
        val topology = GalaxyTopologyGenerator(1, 100.0, 1.0, seed = 82L).generate()
        val galaxyRouters = topology.routers.filter { it.id.startsWith("g001-") }
        val core = galaxyRouters.filter { it.id.startsWith("g001-core-") }
        val firstTransport = galaxyRouters.filter { it.id.startsWith("g001-transport-1-") }
        val secondTransport = galaxyRouters.filter { it.id.startsWith("g001-transport-2-") }
        val access = galaxyRouters.filter { it.id.startsWith("g001-access-") }
        val internalLinks = topology.links.filter { galaxyId(it.a.routerId) == "g001" && galaxyId(it.b.routerId) == "g001" }

        assertTrue(galaxyRouters.size in 80..120)
        assertTrue(core.size >= 2)
        assertTrue(core.size.toDouble() / galaxyRouters.size in 0.03..0.08)
        assertTrue(firstTransport.size.toDouble() / galaxyRouters.size in 0.10..0.20)
        assertTrue(secondTransport.size.toDouble() / galaxyRouters.size in 0.10..0.20)
        assertTrue(access.size > firstTransport.size + secondTransport.size)
        assertTrue(internalLinks.size < galaxyRouters.size * 5)
        assertEquals(galaxyRouters.size, core.size + firstTransport.size + secondTransport.size + access.size)

        val coreIds = core.map { it.id }.toSet()
        val firstTransportIds = firstTransport.map { it.id }.toSet()
        val secondTransportIds = secondTransport.map { it.id }.toSet()
        coreIds.forEach { coreId ->
            assertTrue(internalLinks.any { it.connects(coreId, firstTransportIds) })
            assertTrue(internalLinks.any { it.connects(coreId, secondTransportIds) })
        }
        assertTrue(galaxyIsConnected(topology))
        assertValidEndpoints(topology)
    }

    @Test
    fun `seeded generation is repeatable and bridges and islands occur across seeds`() {
        val generator = GalaxyTopologyGenerator(5, 9.0, 2.0, seed = 777L)
        assertEquals(generator.generate("repeatable"), generator.generate("repeatable"))

        val observedIds =
            (0L..50L).flatMap { seed ->
                GalaxyTopologyGenerator(2, 4.0, 1.0, seed).generate().routers.map { it.id }
            }
        assertTrue(observedIds.any { it.startsWith("bridge-") })
        assertTrue(observedIds.any { it.startsWith("island-") })
    }

    @Test
    fun `keeps router role ids and hardware model labels stable`() {
        val observedRoles = mutableSetOf<String>()
        val observedHardwareModels = mutableSetOf<String>()
        (0L..100L).forEach { seed ->
            val topology = GalaxyTopologyGenerator(2, 8.0, 3.0, seed).generate()
            topology.routers.forEach { router ->
                val role =
                    when {
                        router.id.startsWith("bridge-") -> "bridge"
                        router.id.startsWith("island-") -> "island"
                        else -> router.id.substringAfter('-').substringBefore('-')
                    }
                observedRoles += role
                if (router.hardware.model != Defaults.HARDWARE_MODEL) {
                    assertTrue(role != "core", "Core routers should keep the default hardware model")
                    assertEquals("$role-router", router.hardware.model)
                    observedHardwareModels += router.hardware.model
                }
            }
        }

        assertEquals(setOf("core", "transport", "access", "bridge", "island"), observedRoles)
        assertTrue(
            observedHardwareModels.containsAll(setOf("transport-router", "access-router", "bridge-router", "island-router")),
        )
    }

    @Test
    fun `adds sparse non-neighbor links without duplicating galaxy pairs`() {
        var observedShortcut = false
        (0L..50L).forEach { seed ->
            val topology = GalaxyTopologyGenerator(1, 1.0, 8.0, seed).generate()
            val count = galaxyCount(topology)
            val connections = galaxyConnections(topology)
            val closingPair = 0 to count - 1
            val shortcuts = connections.filter { abs(it.first - it.second) > 1 && it != closingPair }

            assertEquals(connections.size, connections.toSet().size)
            assertTrue(shortcuts.size <= count)
            assertTrue(shortcuts.all { abs(it.first - it.second) > 1 && it != closingPair })
            assertTrue(backboneIsConnected(topology))
            observedShortcut = observedShortcut || shortcuts.isNotEmpty()
        }
        assertTrue(observedShortcut, "Expected seeded clusters to include a non-neighbor link")
    }

    @Test
    fun `keeps random galaxy shortcuts inside their sampled cluster`() {
        val clusterCount = 4
        val meanClusterSize = 5.0
        val seed = 126L
        val topology =
            GalaxyTopologyGenerator(clusterCount, 1.0, meanClusterSize, seed).generate()
        val clusters = sampledClusters(clusterCount, seed)
        val connections = galaxyConnections(topology)
        val clusterByGalaxy = clusters.flatMapIndexed { index, galaxies -> galaxies.map { it to index } }.toMap()
        val shortcuts = connections.filter { abs(it.first - it.second) > 1 }

        assertEquals(clusters.sumOf { it.count() }, galaxyCount(topology))
        assertEquals(connections.size, connections.toSet().size)
        assertTrue(
            shortcuts.all { (first, second) -> clusterByGalaxy[first] == clusterByGalaxy[second] },
            "Non-neighbor links must not cross cluster boundaries",
        )
    }

    @Test
    fun `connects islands between distinct galaxies within and across clusters`() {
        val clusterCount = 2
        val meanClusterSize = 5.0
        var observedWithinClusterPlacement = false
        var observedAcrossClusterPlacement = false

        (0L..500L).forEach { seed ->
            val topology = GalaxyTopologyGenerator(clusterCount, 1.0, meanClusterSize, seed).generate()
            val islandIds = topology.routers.map { it.id }.filter { it.startsWith("island-") }
            if (islandIds.isEmpty()) return@forEach

            val islandIdSet = islandIds.toSet()
            val islandLinks = topology.links.filter { it.a.routerId in islandIdSet || it.b.routerId in islandIdSet }
            val attachments =
                islandLinks.mapNotNull { link ->
                    when {
                        link.a.routerId in islandIdSet && link.b.routerId.startsWith("g") -> link.a.routerId to link.b.routerId
                        link.b.routerId in islandIdSet && link.a.routerId.startsWith("g") -> link.b.routerId to link.a.routerId
                        else -> null
                    }
                }

            assertEquals(islandIds.size - 1 + 2, islandLinks.size)
            assertEquals(2, attachments.size)
            assertEquals(setOf(islandIds.first(), islandIds.last()), attachments.map { it.first }.toSet())
            assertTrue(attachments.all { it.second.contains("-core-") })

            val endpointGalaxies =
                attachments.map { (_, coreId) -> coreId.substringAfter('g').substringBefore('-').toInt() - 1 }
            assertEquals(2, endpointGalaxies.distinct().size)
            val clusters = sampledClusters(clusterCount, seed)
            val endpointClusters = endpointGalaxies.map { galaxy -> clusters.indexOfFirst { galaxy in it } }
            assertTrue(endpointClusters.all { it >= 0 })
            observedWithinClusterPlacement = observedWithinClusterPlacement || endpointClusters[0] == endpointClusters[1]
            observedAcrossClusterPlacement = observedAcrossClusterPlacement || endpointClusters[0] != endpointClusters[1]
            assertValidEndpoints(topology)
        }

        assertTrue(observedWithinClusterPlacement, "Expected an island placed between galaxies in one cluster")
        assertTrue(observedAcrossClusterPlacement, "Expected an island placed between galaxies in different clusters")
    }

    @Test
    fun `attaches islands as a spur when there is only one galaxy`() {
        var observedIsland = false
        (0L..100L).forEach { seed ->
            val topology = GalaxyTopologyGenerator(1, 1.0, 1.0, seed).generate()
            if (galaxyCount(topology) != 1) return@forEach
            val islandIds = topology.routers.map { it.id }.filter { it.startsWith("island-") }
            if (islandIds.isEmpty()) return@forEach
            observedIsland = true

            val islandIdSet = islandIds.toSet()
            val islandLinks = topology.links.filter { it.a.routerId in islandIdSet || it.b.routerId in islandIdSet }
            val attachments =
                islandLinks.filter { link ->
                    (link.a.routerId in islandIdSet && link.b.routerId.startsWith("g")) ||
                        (link.b.routerId in islandIdSet && link.a.routerId.startsWith("g"))
                }

            assertEquals(islandIds.size, islandLinks.size)
            assertEquals(1, attachments.size)
            assertTrue(attachments.single().endpoints.any { it.routerId == "g001-core-01" })
            assertValidEndpoints(topology)
        }
        assertTrue(observedIsland, "Expected at least one sampled island")
    }

    @Test
    fun `samples link metrics around the automatic capacity-derived metric`() {
        val unbiased = GalaxySettings(links = GalaxyLinkSettings.UNBIASED_METRICS)
        val topology = GalaxyTopologyGenerator(30, 14.0, 1.0, seed = 2030L, settings = unbiased).generate()
        val groups = topology.links.filter { it.bundle == null }.map { listOf(it) } + topology.bundles.map { it.members }
        val ratios = mutableListOf<Double>()
        var withoutOverride = 0
        var asymmetric = 0
        groups.forEach { members ->
            val link = members.first()
            val automatic = Link.autoMetric(members.map { topology.capacityOf(it) }.sum())
            val forward = topology.metricOf(link, link.a.routerId)
            val reverse = topology.metricOf(link, link.b.routerId)
            assertTrue(forward >= 1 && reverse >= 1)
            assertEquals(link.metric ?: automatic, forward)
            assertTrue(members.all { it.metric == link.metric && it.reverseMetric == link.reverseMetric })
            if (link.metric == null) withoutOverride++
            if (forward != reverse) asymmetric++
            ratios += forward.toDouble() / automatic
        }
        val mean = ratios.average()
        val deviation = kotlin.math.sqrt(ratios.map { (it - mean) * (it - mean) }.average())
        assertEquals(1.0, mean, 0.03, "metrics are centred on the automatic metric")
        assertEquals(0.25, deviation, 0.05, "standard deviation is a quarter of the automatic metric")
        assertTrue(withoutOverride > 0, "some samples round to the automatic metric")
        assertTrue(withoutOverride < groups.size / 2, "most links get an override")
        assertTrue(asymmetric in 1..groups.size / 10, "a few links are asymmetric, got $asymmetric of ${groups.size}")
    }

    @Test
    fun `samples plausible sizes and mostly default settings with multiple media`() {
        // Lengths drawn per link (not from router positions), so that the default length is the most common one.
        val independent = GalaxySettings(links = GalaxyLinkSettings(geographicLengths = false))
        val topology = GalaxyTopologyGenerator(30, 14.0, 1.0, seed = 2025L, settings = independent).generate()
        val galaxies = topology.routers.filter { it.id.startsWith("g") }.groupBy { it.id.substringBefore('-') }
        val meanSize = galaxies.values.map { it.size }.average()
        assertTrue(meanSize in 12.5..15.5, "Sampled mean galaxy size was $meanSize")
        assertEquals(36, galaxies.size)

        val allPorts = topology.routers.flatMap { it.interfaces }
        assertTrue(allPorts.count { it.speed == Defaults.PORT_SPEED }.toDouble() / allPorts.size > 0.60)
        assertTrue(topology.routers.count { it.hardware.model == Defaults.HARDWARE_MODEL }.toDouble() / topology.routers.size > 0.65)
        assertTrue(topology.links.count { it.medium == Defaults.LINK_MEDIUM }.toDouble() / topology.links.size > 0.60)
        assertTrue(topology.links.count { it.length == Defaults.LINK_LENGTH }.toDouble() / topology.links.size > 0.40)

        assertTrue(topology.links.any { it.medium is MultiModeFibre })
        assertTrue(topology.links.any { it.medium is TwistedPair })
        assertTrue(topology.links.any { it.medium is RadioRelay })
        assertTrue(topology.links.any { it.medium is FreeSpaceOptics })
        assertTrue(topology.links.any { it.length == 1.kilometers })
        assertValidEndpoints(topology)
    }

    private fun galaxyId(routerId: String): String? = routerId.takeIf { it.startsWith("g") }?.substringBefore('-')

    private fun logicalLinks(topology: sk.open.mnetcast.jungle.simulator.model.Topology) =
        topology.links
            .groupBy { it.bundle ?: it.id }
            .values
            .map { it.first() }

    private fun galaxyIsConnected(topology: sk.open.mnetcast.jungle.simulator.model.Topology): Boolean {
        val routerIds =
            topology.routers
                .map { it.id }
                .filter { this.galaxyId(it) == "g001" }
                .toSet()
        val adjacency = routerIds.associateWith { mutableSetOf<String>() }
        logicalLinks(topology).forEach { link ->
            if (link.a.routerId in routerIds && link.b.routerId in routerIds) {
                adjacency.getValue(link.a.routerId) += link.b.routerId
                adjacency.getValue(link.b.routerId) += link.a.routerId
            }
        }
        val reached = mutableSetOf(routerIds.first())
        val queue = ArrayDeque(listOf(routerIds.first()))
        while (queue.isNotEmpty()) {
            adjacency.getValue(queue.removeFirst()).forEach { neighbor ->
                if (reached.add(neighbor)) queue.addLast(neighbor)
            }
        }
        return reached == routerIds
    }

    private fun Link.connects(
        routerId: String,
        otherRouterIds: Set<String>,
    ): Boolean =
        (a.routerId == routerId && b.routerId in otherRouterIds) ||
            (b.routerId == routerId && a.routerId in otherRouterIds)

    private fun galaxyCount(topology: sk.open.mnetcast.jungle.simulator.model.Topology): Int =
        topology.routers
            .map { it.id }
            .filter { it.startsWith("g") }
            .map { it.substringBefore('-') }
            .distinct()
            .size

    private fun galaxyConnections(topology: sk.open.mnetcast.jungle.simulator.model.Topology): List<Pair<Int, Int>> {
        val coreIds =
            topology.routers
                .map { it.id }
                .filter { it.startsWith("g") && "-core-" in it }
        val galaxyIndexByCore = coreIds.associateWith { it.substringAfter('g').substringBefore('-').toInt() - 1 }
        val bridgeIds =
            topology.routers
                .map { it.id }
                .filter { it.startsWith("bridge-") }
                .toSet()
        val bridgeAdjacency = bridgeIds.associateWith { mutableSetOf<String>() }
        val bridgeCores = bridgeIds.associateWith { mutableSetOf<String>() }
        val directConnections = mutableListOf<Pair<Int, Int>>()

        logicalLinks(topology).forEach { link ->
            val first = link.a.routerId
            val second = link.b.routerId
            when {
                first in bridgeIds && second in bridgeIds -> {
                    bridgeAdjacency.getValue(first) += second
                    bridgeAdjacency.getValue(second) += first
                }

                first in bridgeIds && second in galaxyIndexByCore -> {
                    bridgeCores.getValue(first) += second
                }

                second in bridgeIds && first in galaxyIndexByCore -> {
                    bridgeCores.getValue(second) += first
                }

                first in galaxyIndexByCore && second in galaxyIndexByCore -> {
                    val firstGalaxy = galaxyIndexByCore.getValue(first)
                    val secondGalaxy = galaxyIndexByCore.getValue(second)
                    if (firstGalaxy != secondGalaxy) directConnections += orderedPair(firstGalaxy, secondGalaxy)
                }
            }
        }

        val connections = directConnections.toMutableList()
        val visitedBridges = mutableSetOf<String>()
        bridgeIds.forEach { bridge ->
            if (!visitedBridges.add(bridge)) return@forEach
            val queue = ArrayDeque(listOf(bridge))
            val endpoints = mutableSetOf<String>()
            while (queue.isNotEmpty()) {
                val current = queue.removeFirst()
                endpoints += bridgeCores.getValue(current)
                bridgeAdjacency.getValue(current).forEach { neighbor ->
                    if (visitedBridges.add(neighbor)) {
                        queue.addLast(neighbor)
                    }
                }
            }
            if (endpoints.size == 2) {
                val endpointGalaxies = endpoints.map(galaxyIndexByCore::getValue)
                if (endpointGalaxies[0] != endpointGalaxies[1]) {
                    connections += orderedPair(endpointGalaxies[0], endpointGalaxies[1])
                }
            }
        }
        return connections.distinct()
    }

    private fun sampledClusters(
        clusterCount: Int,
        seed: Long,
    ): List<IntRange> {
        val random = Random(seed)
        var firstGalaxy = 0
        return List(clusterCount) {
            val meanClusterSize = 5.0
            val deviation = max(0.5, meanClusterSize * 0.18)
            val size = (meanClusterSize + random.nextGaussian() * deviation).roundToInt().coerceAtLeast(1)
            (firstGalaxy until firstGalaxy + size).also { firstGalaxy += size }
        }
    }

    private fun orderedPair(
        first: Int,
        second: Int,
    ): Pair<Int, Int> = if (first < second) first to second else second to first

    private fun backboneIsConnected(topology: sk.open.mnetcast.jungle.simulator.model.Topology): Boolean {
        val backboneIds =
            topology.routers
                .map { it.id }
                .filter { it.startsWith("g") || it.startsWith("bridge-") }
                .toSet()
        val adjacency = backboneIds.associateWith { mutableSetOf<String>() }
        topology.links.forEach { link ->
            if (link.a.routerId in backboneIds && link.b.routerId in backboneIds) {
                adjacency.getValue(link.a.routerId) += link.b.routerId
                adjacency.getValue(link.b.routerId) += link.a.routerId
            }
        }
        val firstGalaxy = backboneIds.first { it.startsWith("g001-") }
        val reached = mutableSetOf(firstGalaxy)
        val queue = ArrayDeque(listOf(firstGalaxy))
        while (queue.isNotEmpty()) {
            adjacency.getValue(queue.removeFirst()).forEach { neighbor ->
                if (reached.add(neighbor)) queue.addLast(neighbor)
            }
        }
        return backboneIds.all { it in reached }
    }

    private fun assertValidEndpoints(topology: sk.open.mnetcast.jungle.simulator.model.Topology) {
        val endpoints = topology.links.flatMap { it.endpoints }
        assertEquals(endpoints.size, endpoints.toSet().size)
        endpoints.forEach { endpoint: InterfaceRef -> topology.interfaceAt(endpoint) }
        assertEquals(
            topology.links.size,
            topology.links
                .map { it.id }
                .distinct()
                .size,
        )
    }

    @Test
    fun `link lengths follow router positions`() {
        val topology = GalaxyTopologyGenerator(12, 10.0, 2.0, seed = 77L).generate()
        val lengths = HashMap<Pair<String, String>, Double>()
        topology.links.forEach { link ->
            val (a, b) = listOf(link.a.routerId, link.b.routerId).sorted()
            lengths[a to b] = link.length.inKilometers
        }

        fun length(
            a: String,
            b: String,
        ) = lengths[if (a < b) a to b else b to a]

        // Lengths are distances times 1.2..1.5, so a direct link is at most 1.5 / 1.2 times a two-hop detour.
        var triangles = 0
        val neighbours = lengths.keys.flatMap { (a, b) -> listOf(a to b, b to a) }.groupBy({ it.first }, { it.second })
        neighbours.forEach { (b, around) ->
            around.forEach { a ->
                around.filter { it > a }.forEach { c ->
                    length(a, c)?.let { direct ->
                        triangles++
                        val detour = length(a, b)!! + length(b, c)!!
                        assertTrue(direct <= detour * 1.25 + 0.011, "$a-$c is $direct km, but $a-$b-$c only $detour km")
                    }
                }
            }
        }
        assertTrue(triangles > 10, "the topology has triangles to check, got $triangles")

        val coreLinks =
            topology.links.filter { link ->
                listOf(link.a, link.b).all {
                    it.routerId.contains("-core-") && it.routerId.substringBefore('-') == link.a.routerId.substringBefore('-')
                }
            }
        assertTrue(coreLinks.isNotEmpty() && coreLinks.all { it.length.inKilometers < 0.5 }, "core routers of a galaxy share a site")
        val regions = topology.links.groupBy { topology.interfaceAt(it.a).description.removeSuffix(" link") }
        val mean = { region: String -> regions.getValue(region).map { it.length.inKilometers }.average() }
        assertTrue(mean("inter-galaxy") > 2 * mean("intra-galaxy"), "galaxies are farther apart than their routers")
        topology.links.forEach { link ->
            val km = link.length.inKilometers
            when (link.medium) {
                is MultiModeFibre -> assertTrue(km <= 0.39, "${link.id}: multi-mode over $km km")
                is TwistedPair -> assertTrue(km <= 0.099, "${link.id}: twisted pair over $km km")
                is FreeSpaceOptics -> assertTrue(km <= 4.9, "${link.id}: free-space optics over $km km")
                is RadioRelay -> assertTrue(km <= 45.0, "${link.id}: radio relay over $km km")
                else -> assertTrue(km >= 0.01)
            }
        }
        assertTrue(topology.links.any { it.medium is MultiModeFibre || it.medium is TwistedPair }, "short in-site links use cheap media")
        assertFailsWith<IllegalArgumentException> { GalaxyLinkSettings(routeFactor = 0.9..1.2) }
    }

    @Test
    fun `biases link metrics by role, region and medium`() {
        val links = GalaxyLinkSettings(metricStandardDeviation = 0.0, asymmetricMetricProbability = 0.0, radioRelayShare = 0.1)
        val factors =
            mapOf(
                "inter-galaxy" to links.interGalaxyMetricFactor,
                "inter-cluster" to links.interClusterMetricFactor,
                "island" to links.islandMetricFactor,
            )
        val seen = mutableSetOf<String>()
        listOf(1L, 2L, 3L).forEach { seed ->
            val settings = GalaxySettings(structure = GalaxyStructureSettings(islandProbability = 1.0), links = links)
            val topology = GalaxyTopologyGenerator(4, 10.0, 2.0, seed = seed, settings = settings).generate()
            val groups = topology.links.filter { it.bundle == null }.map { listOf(it) } + topology.bundles.map { it.members }
            groups.forEach { members ->
                val link = members.first()
                val region = topology.interfaceAt(link.a).description.removeSuffix(" link")
                val core = listOf(link.a, link.b).all { it.routerId.contains("-${RouterTierRole.CORE.label}-") }
                val place = factors[region] ?: if (core) links.coreMetricFactor else 1.0
                val wireless = link.medium is WirelessMedium
                val automatic = Link.autoMetric(members.map { topology.capacityOf(it) }.sum())
                val factor = place * if (wireless) links.wirelessMetricFactor else 1.0
                val expected = (automatic * factor).roundToInt().coerceIn(1, Link.MAX_METRIC)
                assertEquals(expected, topology.metricOf(link, link.a.routerId), "${link.id} ($region, core=$core, wireless=$wireless)")
                assertEquals(link.metric, link.reverseMetric ?: link.metric, "symmetric")
                seen +=
                    if (region in factors) {
                        region
                    } else if (core) {
                        "core"
                    } else {
                        "intra-galaxy"
                    }
                if (wireless) seen += "wireless"
            }
        }
        assertEquals(setOf("core", "intra-galaxy", "inter-galaxy", "inter-cluster", "island", "wireless"), seen)
    }

    @Test
    fun `applies and validates public generator settings`() {
        val settings =
            GalaxySettings(
                structure = GalaxyStructureSettings(islandProbability = 1.0, oneBridgeProbability = 0.0, twoBridgeProbability = 0.0),
                links =
                    GalaxyLinkSettings.UNBIASED_METRICS.copy(
                        metricStandardDeviation = 0.0,
                        multiModeFibreShare = 0.0,
                        twistedPairShare = 0.0,
                        radioRelayShare = 0.0,
                        freeSpaceOpticsShare = 0.0,
                        jumboMtuProbability = 1.0,
                    ),
                routers =
                    GalaxyRouterSettings(
                        coreVoqBufferProbability = 1.0,
                        voqBufferProbability = 0.0,
                        capacityStep = 0.0,
                        coreRendezvousPointProbability = 0.0,
                        rendezvousPointProbability = 1.0,
                        multicastRouteLimit = 400,
                        multicastOutgoingInterfaceLimit = 2000,
                        accessMulticastStateShare = 0.5,
                        softwareReplicationProbability = 1.0,
                        softwareReplicationThroughput = 1.gbps,
                    ),
            )
        val topology = GalaxyTopologyGenerator(3, 8.0, 2.0, seed = 5L, settings = settings).generate()

        assertTrue(topology.routers.any { it.id.startsWith(RouterTierRole.ISLAND.label) })
        assertTrue(topology.routers.none { it.id.startsWith(RouterTierRole.BRIDGE.label) })
        assertTrue(topology.links.all { it.metric == null && it.reverseMetric == null })
        assertTrue(topology.links.all { it.medium == Defaults.LINK_MEDIUM })
        assertTrue(
            topology.routers
                .flatMap { it.interfaces }
                .filterNot { it.isTransit }
                .all { it.mtu == JUMBO_MTU },
        )
        topology.routers.forEach { router ->
            val deep = router.id.contains("-core-") || router.id.startsWith(RouterTierRole.BRIDGE.label)
            assertTrue(router.hardware.forwardingEngines.all { (it.buffer is VoqBuffer) == deep }, router.id)
            val small = router.id.contains("-access-") || router.id.startsWith(RouterTierRole.ISLAND.label)
            assertEquals(if (small) 200 else 400, router.hardware.replication.maxRoutes, router.id)
            assertEquals(if (small) 1000 else 2000, router.hardware.replication.maxOutgoingInterfaces, router.id)
            assertEquals(if (small) 100.microseconds else null, router.hardware.replication.softwareLatency, router.id)
            assertEquals(small, router.hardware.replication.throughput <= 1.gbps, router.id)
        }
        val firstCore = topology.routers.first { it.id.contains("-core-") }.id
        val transport = topology.routers.filter { it.id.contains("-transport-") }.map { it.id }
        assertEquals((listOf(firstCore) + transport).sorted(), topology.rendezvousPointCandidates.sorted())

        assertFailsWith<IllegalArgumentException> { GalaxyStructureSettings(oneBridgeProbability = 0.7, twoBridgeProbability = 0.4) }
        assertFailsWith<IllegalArgumentException> { GalaxyLinkSettings(multiModeFibreShare = 0.6, twistedPairShare = 0.6) }
        assertFailsWith<IllegalArgumentException> { GalaxyLinkSettings(metricStandardDeviation = -0.1) }
        assertFailsWith<IllegalArgumentException> { GalaxyLinkSettings(coreMetricFactor = 0.0) }
        assertFailsWith<IllegalArgumentException> { GalaxyRouterSettings(capacityStep = 0.5) }
        assertFailsWith<IllegalArgumentException> { GalaxyRouterSettings(rendezvousPointProbability = 1.5) }
        assertFailsWith<IllegalArgumentException> { GalaxyRouterSettings(multicastRouteLimit = 0) }
        assertFailsWith<IllegalArgumentException> { GalaxyRouterSettings(accessMulticastStateShare = 0.0) }
        assertFailsWith<IllegalArgumentException> { GalaxyRouterSettings(softwareReplicationProbability = -0.1) }
        assertFailsWith<IllegalArgumentException> { GalaxyRouterSettings(softwareReplicationLatency = (-1).microseconds) }
        assertFailsWith<IllegalArgumentException> { GalaxyRouterSettings(softwareReplicationThroughput = Bandwidth.ZERO) }
        assertFailsWith<IllegalArgumentException> { GaussianCount(mean = 2.0, standardDeviation = 1.0, minimum = 3, maximum = 2) }
    }
}

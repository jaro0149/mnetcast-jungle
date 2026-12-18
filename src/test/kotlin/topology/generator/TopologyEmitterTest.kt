package sk.open.topology.generator

import sk.open.topology.model.Defaults
import sk.open.topology.model.FreeSpaceOptics
import sk.open.topology.model.HybridBuffer
import sk.open.topology.model.MultiModeFibre
import sk.open.topology.model.MultiModeGrade
import sk.open.topology.model.RadioRelay
import sk.open.topology.model.SingleModeFibre
import sk.open.topology.model.Topology
import sk.open.topology.model.TwistedPair
import sk.open.topology.model.TwistedPairCategory
import sk.open.topology.units.Bandwidth
import sk.open.topology.units.DataSize
import sk.open.topology.units.PacketRate
import sk.open.topology.units.bytes
import sk.open.topology.units.gbps
import sk.open.topology.units.kilometers
import sk.open.topology.units.meters
import java.util.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** Tests emitted link compatibility and router hardware capacity. */
class TopologyEmitterTest {
    @Test
    fun `retains default hardware capacities for isolated and small routers`() {
        val isolated =
            TopologyEmitter(Random(1L)).emit(
                "isolated",
                TopologyPlan(
                    routers = listOf(PlannedRouter("isolated-router", RouterTierRole.CORE)),
                    links = emptyList(),
                ),
            )
        val small =
            TopologyEmitter(Random(2L)).emit(
                "small",
                TopologyPlan(
                    routers =
                        listOf(
                            PlannedRouter("small-a", RouterTierRole.CORE),
                            PlannedRouter("small-b", RouterTierRole.CORE),
                        ),
                    links = listOf(PlannedLink("small-a", "small-b", LinkRegion.ISLAND)),
                ),
            )

        listOf(isolated, small).forEach { topology ->
            assertHardwareMatchesInterfaces(topology)
            topology.routers.forEach { router ->
                assertEquals(Defaults.SWITCH_FABRIC_BANDWIDTH, router.hardware.switchFabricBandwidth)
                assertEquals(Defaults.FORWARDING_RATE, router.hardware.forwardingRate)
                assertEquals(Defaults.REPLICATION_THROUGHPUT, router.hardware.replication.throughput)
                assertEquals(Defaults.REPLICATION_RATE, router.hardware.replication.rate)
                assertEquals(
                    HybridBuffer(),
                    router.hardware.forwardingEngines
                        .single()
                        .buffer,
                )
            }
        }
    }

    @Test
    fun `uses compatible speeds and reach for every generated medium`() {
        val topology = createTopology("link-profiles", 500, LinkRegion.ISLAND, 29L)

        assertCompatibleLinks(topology)
        assertTrue(topology.links.any { it.medium is SingleModeFibre })
        assertTrue(topology.links.any { it.medium is MultiModeFibre })
        assertTrue(topology.links.any { it.medium is TwistedPair })
        assertTrue(topology.links.any { it.medium is RadioRelay })
        assertTrue(topology.links.any { it.medium is FreeSpaceOptics })
    }

    @Test
    fun `sizes hardware and buffers across bounded multi-engine slots`() {
        val connectionCount = 500
        val topology = createTopology("multi-engine", connectionCount, LinkRegion.ISLAND, 31L)

        topology.routers.forEach { router ->
            val expectedEngineCount =
                (connectionCount + GalaxyGeneratorSettings.MAXIMUM_PORTS_PER_SLOT - 1) /
                    GalaxyGeneratorSettings.MAXIMUM_PORTS_PER_SLOT
            assertEquals(connectionCount, router.interfaces.size)
            assertEquals(expectedEngineCount, router.slots.size)
            assertEquals(expectedEngineCount, router.hardware.forwardingEngines.size)
            assertTrue(router.slots.all { it.interfaces.size <= GalaxyGeneratorSettings.MAXIMUM_PORTS_PER_SLOT })
            assertEquals(
                expectedEngineCount,
                router.interfaces
                    .groupBy { it.slot }
                    .keys.size,
            )
            assertTrue(router.hardware.fabricLatency > Defaults.FABRIC_LATENCY)
            assertTrue(router.crossesFabric(router.interfaces.first(), router.interfaces.last()))
        }

        assertHardwareMatchesInterfaces(topology)
    }

    @Test
    fun `counts every bundle member and keeps a common compatible link profile`() {
        val topology = createTopology("bundled-ports", 100, LinkRegion.INTER_CLUSTER, 33L)
        val physicalMemberCount = topology.bundles.sumOf { it.members.size }

        assertEquals(100, topology.bundles.size)
        assertTrue(physicalMemberCount > 256)
        topology.routers.forEach { router -> assertEquals(physicalMemberCount, router.interfaces.size) }
        topology.bundles.forEach { bundle ->
            val first = bundle.members.first()
            val medium = first.medium
            val length = first.length
            val speed = topology.interfaceAt(first.a).speed
            bundle.members.forEach { member ->
                assertEquals(speed, topology.interfaceAt(member.a).speed)
                assertEquals(speed, topology.interfaceAt(member.b).speed)
                assertEquals(medium, member.medium)
                assertEquals(length, member.length)
            }
        }

        assertCompatibleLinks(topology)
        assertHardwareMatchesInterfaces(topology)
    }

    @Test
    fun `generated topology sizes hardware from all physical interface demands`() {
        val topology = GalaxyTopologyGenerator(3, 80.0, 2.0, seed = 12L).generate()

        assertCompatibleLinks(topology)
        assertHardwareMatchesInterfaces(topology)
    }

    private fun createTopology(
        name: String,
        linkCount: Int,
        region: LinkRegion,
        seed: Long,
    ): Topology =
        TopologyEmitter(Random(seed)).emit(
            name,
            TopologyPlan(
                routers = listOf(PlannedRouter("first", RouterTierRole.CORE), PlannedRouter("second", RouterTierRole.CORE)),
                links = List(linkCount) { PlannedLink("first", "second", region) },
            ),
        )

    private fun assertCompatibleLinks(topology: Topology) {
        topology.links.forEach { link ->
            val firstSpeed = topology.interfaceAt(link.a).speed
            val secondSpeed = topology.interfaceAt(link.b).speed
            assertEquals(firstSpeed, secondSpeed, link.id)
            link.medium.maxLength?.let { maxLength -> assertTrue(link.length <= maxLength, link.id) }

            when (val medium = link.medium) {
                is SingleModeFibre -> {
                    if (link.length > GalaxyGeneratorSettings.SINGLE_MODE_LONG_REACH_LIMIT_KILOMETERS.kilometers) {
                        assertEquals(GalaxyGeneratorSettings.SINGLE_MODE_LONG_REACH_SPEED_GBPS.gbps, firstSpeed, link.id)
                    } else {
                        assertTrue(firstSpeed in listOf(1.gbps, 10.gbps, 25.gbps, 40.gbps, 100.gbps), link.id)
                    }
                }

                is MultiModeFibre -> {
                    assertEquals(MultiModeGrade.OM4, medium.grade, link.id)
                    assertEquals(GalaxyGeneratorSettings.SHORT_REACH_COPPER_AND_MULTIMODE_SPEED_GBPS.gbps, firstSpeed, link.id)
                    assertTrue(link.length <= 400.meters, link.id)
                }

                is TwistedPair -> {
                    assertEquals(TwistedPairCategory.CAT6A, medium.category, link.id)
                    assertEquals(GalaxyGeneratorSettings.SHORT_REACH_COPPER_AND_MULTIMODE_SPEED_GBPS.gbps, firstSpeed, link.id)
                    assertTrue(link.length <= 100.meters, link.id)
                }

                is RadioRelay, is FreeSpaceOptics -> {
                    assertEquals(GalaxyGeneratorSettings.WIRELESS_SPEED_GBPS.gbps, firstSpeed, link.id)
                }

                else -> {
                    error("Unexpected generated medium ${link.medium}")
                }
            }
        }
    }

    private fun assertHardwareMatchesInterfaces(topology: Topology) {
        topology.routers.forEach { router ->
            val bandwidth = aggregateBandwidth(router.interfaces.map { it.speed })
            val minimumFramePacketRate = totalMinimumFramePacketRate(router.interfaces.map { it.speed })
            val expectedFabric = maxOf(Defaults.SWITCH_FABRIC_BANDWIDTH, bandwidth)
            val expectedForwardingRate = maxOf(Defaults.FORWARDING_RATE, minimumFramePacketRate)
            val expectedReplicationThroughput = maxOf(Defaults.REPLICATION_THROUGHPUT, bandwidth)
            val expectedReplicationRate = maxOf(Defaults.REPLICATION_RATE, minimumFramePacketRate)

            assertEquals(expectedFabric, router.hardware.switchFabricBandwidth, router.id)
            assertEquals(expectedForwardingRate, router.hardware.forwardingRate, router.id)
            assertEquals(expectedReplicationThroughput, router.hardware.replication.throughput, router.id)
            assertEquals(expectedReplicationRate, router.hardware.replication.rate, router.id)
            assertTrue(router.packetRateOversubscription <= 1.0, router.id)

            router.hardware.forwardingEngines.forEach { engine ->
                val portCount = router.interfacesOn(engine.id).size
                val minimumBufferCapacity =
                    Defaults.HYBRID_PER_PORT_GUARANTEED.bytes * portCount *
                        GalaxyGeneratorSettings.HYBRID_BUFFER_CAPACITY_PER_GUARANTEE_MULTIPLIER
                val buffer = engine.buffer as HybridBuffer
                val expectedBuffer = DataSize(maxOf(Defaults.SHARED_BUFFER_CAPACITY.bytes, minimumBufferCapacity))

                assertEquals(expectedBuffer, buffer.capacity, "${router.id} engine ${engine.id}")
                assertTrue(buffer.sharedPool(portCount, 0).bytes * 2 >= buffer.capacity.bytes, router.id)
                assertTrue(router.fabricUplinkOf(engine.id) >= aggregateBandwidth(router.interfacesOn(engine.id).map { it.speed }))
            }
        }
    }

    private fun aggregateBandwidth(speeds: List<Bandwidth>): Bandwidth =
        Bandwidth(
            speeds.fold(0L) { total, speed -> Math.addExact(total, speed.bitsPerSecond) },
        )

    private fun totalMinimumFramePacketRate(speeds: List<Bandwidth>): PacketRate =
        PacketRate(
            speeds.fold(0L) { total, speed ->
                Math.addExact(
                    total,
                    speed.wireRatePacketRate(GalaxyGeneratorSettings.MINIMUM_ETHERNET_FRAME_SIZE_BYTES.bytes).packetsPerSecond,
                )
            },
        )
}

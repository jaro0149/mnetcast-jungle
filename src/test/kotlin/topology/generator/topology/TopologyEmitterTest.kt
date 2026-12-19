package sk.open.topology.generator.topology

import sk.open.topology.model.DedicatedBuffer
import sk.open.topology.model.Defaults
import sk.open.topology.model.FreeSpaceOptics
import sk.open.topology.model.HybridBuffer
import sk.open.topology.model.InterfaceRef
import sk.open.topology.model.MultiModeFibre
import sk.open.topology.model.MultiModeGrade
import sk.open.topology.model.MulticastQueueing
import sk.open.topology.model.QosPolicy
import sk.open.topology.model.RadioRelay
import sk.open.topology.model.SchedulerAlgorithm
import sk.open.topology.model.SharedBuffer
import sk.open.topology.model.SingleModeFibre
import sk.open.topology.model.Topology
import sk.open.topology.model.TwistedPair
import sk.open.topology.model.TwistedPairCategory
import sk.open.topology.model.VoqBuffer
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
    fun `emits valid hardware for isolated and small routers`() {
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

        listOf(isolated, small).forEach(::assertHardwareMatchesInterfaces)
        assertTrue(
            isolated.routers
                .single()
                .hardware.forwardingEngines.size == 1,
        )
        assertTrue(small.routers.all { it.hardware.forwardingEngines.size == 1 })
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
    fun `emits unconnected endpoint ports and includes them in hardware sizing`() {
        val topology =
            TopologyEmitter(Random(67L)).emit(
                "endpoint-ports",
                TopologyPlan(
                    routers = listOf(PlannedRouter("access", RouterTierRole.ACCESS, edgePortCount = 60)),
                    links = emptyList(),
                ),
            )
        val router = topology.routers.single()
        val edgePorts = router.interfaces.filter { it.description.startsWith("Endpoint-facing edge port") }

        assertEquals(60, edgePorts.size)
        assertEquals(60, router.interfaces.size)
        assertEquals(2, router.slots.size)
        assertEquals(2, router.hardware.forwardingEngines.size)
        assertTrue(edgePorts.all { topology.linkAt(InterfaceRef(router.id, it.name)) == null })
        assertTrue(edgePorts.all { it.shapingRate == null || it.shapingRate <= it.speed })
        assertTrue(edgePorts.any { it.qos != null })
        assertTrue(
            edgePorts
                .filter { it.qos != null }
                .flatMap { iface -> iface.qos!!.queues.mapNotNull { it.shapingRate?.let { rate -> rate to iface.speed } } }
                .all { (rate, speed) -> rate <= speed },
        )
        assertHardwareMatchesInterfaces(topology)
    }

    @Test
    fun `matches link mtu and encapsulation while varying interface profiles`() {
        val topology = createTopology("interface-profiles", 150, LinkRegion.INTER_CLUSTER, 71L)

        topology.links.forEach { link ->
            val first = topology.interfaceAt(link.a)
            val second = topology.interfaceAt(link.b)
            assertEquals(first.mtu, second.mtu, link.id)
            assertEquals(first.l2Overhead, second.l2Overhead, link.id)
        }
        assertTrue(topology.routers.flatMap { it.interfaces }.any { it.mtu != Defaults.MTU })
        assertTrue(topology.routers.flatMap { it.interfaces }.any { it.l2Overhead != Defaults.L2_OVERHEAD })
        assertTrue(topology.routers.flatMap { it.interfaces }.any { it.shapingRate != null })
        assertHardwareMatchesInterfaces(topology)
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
    fun `samples default modal hardware buffer and qos settings with gaussian alternatives`() {
        val routers = List(500) { PlannedRouter("router-$it", RouterTierRole.CORE) }
        val plan = TopologyPlan(routers, links = emptyList())
        val topology = TopologyEmitter(Random(53L)).emit("setting-variance", plan)
        val hardware = topology.routers.map { it.hardware }
        val buffers = hardware.flatMap { it.forwardingEngines }.map { it.buffer }
        val hybridBuffers = buffers.filterIsInstance<HybridBuffer>()
        val qosPolicies = topology.routers.map { it.qos }

        assertEquals(Defaults.SWITCH_FABRIC_BANDWIDTH, mostCommon(hardware.map { it.switchFabricBandwidth }))
        assertEquals(Defaults.FORWARDING_RATE, mostCommon(hardware.map { it.forwardingRate }))
        assertEquals(Defaults.REPLICATION_THROUGHPUT, mostCommon(hardware.map { it.replication.throughput }))
        assertEquals(Defaults.REPLICATION_RATE, mostCommon(hardware.map { it.replication.rate }))
        assertEquals(Defaults.SWITCHING_MODE, mostCommon(hardware.map { it.switchingMode }))
        assertEquals(Defaults.HARDWARE_MODEL, mostCommon(hardware.map { it.model }))
        assertEquals(HybridBuffer::class, mostCommon(buffers.map { it::class }))
        assertEquals(Defaults.SHARED_BUFFER_CAPACITY, mostCommon(hybridBuffers.map { it.capacity }))
        assertEquals(Defaults.HYBRID_PER_PORT_GUARANTEED, mostCommon(hybridBuffers.map { it.perPortGuaranteed }))
        assertEquals(DataSize.ZERO, mostCommon(hybridBuffers.map { it.perQueueGuaranteed }))
        assertEquals(DataSize.ZERO, mostCommon(hybridBuffers.map { it.headroom }))
        assertEquals(Defaults.BUFFER_ALPHA, mostCommon(hybridBuffers.map { it.alpha }))
        assertEquals(DataSize.ZERO, mostCommon(hybridBuffers.map { it.multicastReserved }))
        assertEquals(QosPolicy.DEFAULT.scheduler, mostCommon(qosPolicies.map { it.scheduler }))
        assertEquals(
            QosPolicy.DEFAULT.queues
                .first()
                .congestion,
            mostCommon(qosPolicies.map { it.queues.first().congestion }),
        )
        assertEquals(
            QosPolicy.DEFAULT.queues
                .first()
                .weight,
            mostCommon(qosPolicies.map { it.queues.first().weight }),
        )

        assertTrue(hardware.map { it.switchFabricBandwidth }.toSet().size > 3)
        assertTrue(hardware.map { it.forwardingRate }.toSet().size > 3)
        assertTrue(hardware.map { it.baselineLatency }.toSet().size > 3)
        assertTrue(hardware.map { it.switchingMode }.toSet().size > 1)
        assertTrue(buffers.map { it::class }.toSet().size >= 3)
        assertTrue(buffers.any { it is SharedBuffer })
        assertTrue(buffers.any { it is DedicatedBuffer })
        assertTrue(buffers.any { it is VoqBuffer })
        assertTrue(
            buffers
                .filterIsInstance<HybridBuffer>()
                .map { it.alpha }
                .toSet()
                .size > 1,
        )
        assertTrue(
            buffers
                .filterIsInstance<VoqBuffer>()
                .map { it.multicastQueueing }
                .toSet()
                .size > 1,
        )
        assertTrue(qosPolicies.map { it.scheduler }.toSet().size > 1)
        assertTrue(qosPolicies.map { it.queues.first().weight }.toSet().size > 2)
        val defaultClassification =
            QosPolicy.DEFAULT.queues
                .flatMap { it.dscp }
                .toSet()
        assertEquals(
            defaultClassification,
            mostCommon(qosPolicies.map { policy -> policy.queues.flatMap { it.dscp }.toSet() }),
        )
        assertTrue(qosPolicies.any { it.scheduler == SchedulerAlgorithm.STRICT_PRIORITY })

        val repeated = TopologyEmitter(Random(53L)).emit("setting-variance", plan)
        assertEquals(topology, repeated)
    }

    @Test
    fun `samples role-aware qos classification and priority variants`() {
        val roles = listOf(RouterTierRole.ACCESS, RouterTierRole.TRANSPORT, RouterTierRole.CORE)
        val routers = roles.flatMap { role -> List(500) { PlannedRouter("${role.label}-$it", role) } }
        val topology = TopologyEmitter(Random(73L)).emit("role-qos", TopologyPlan(routers, links = emptyList()))

        roles.forEach { role ->
            val policies = topology.routers.filter { it.id.startsWith("${role.label}-") }.map { it.qos }
            val defaultClassification =
                QosPolicy.DEFAULT.queues
                    .flatMap { it.dscp }
                    .toSet()
            assertEquals(
                defaultClassification,
                mostCommon(policies.map { policy -> policy.queues.flatMap { it.dscp }.toSet() }),
            )
            assertTrue(policies.any { it.name.startsWith("${role.label}-") })
            assertTrue(
                policies.all { policy ->
                    policy.queues
                        .map { it.id }
                        .toSet()
                        .size == policy.queues.size
                },
            )
            assertTrue(
                policies.all { policy ->
                    policy.queues
                        .flatMap { it.dscp }
                        .toSet()
                        .size == policy.queues.sumOf { it.dscp.size }
                },
            )
        }
        assertTrue(
            topology.routers
                .filter { it.id.startsWith("access-") }
                .any { it.qos.queue(GalaxyGeneratorSettings.ACCESS_VIDEO_QUEUE_ID).strictPriority },
        )
        assertTrue(
            topology.routers
                .filter { it.id.startsWith("transport-") }
                .any { it.qos.queue(GalaxyGeneratorSettings.ACCESS_VIDEO_QUEUE_ID).strictPriority },
        )
    }

    @Test
    fun `varies multi-engine fabric and replication settings without oversubscribing ports`() {
        val routers = List(64) { PlannedRouter("router-$it", RouterTierRole.CORE) }
        val links =
            routers.chunked(2).flatMap { pair ->
                List(50) { PlannedLink(pair[0].id, pair[1].id, LinkRegion.ISLAND) }
            }
        val topology = TopologyEmitter(Random(59L)).emit("fabric-variance", TopologyPlan(routers, links))

        topology.routers.forEach { router ->
            assertEquals(2, router.hardware.forwardingEngines.size)
            assertTrue(router.hardware.fabricSpeedup >= Defaults.FABRIC_SPEEDUP)
            assertTrue(router.hardware.fabricLatency > Defaults.FABRIC_LATENCY)
        }
        assertEquals(Defaults.FABRIC_SPEEDUP, mostCommon(topology.routers.map { it.hardware.fabricSpeedup }))
        assertEquals(
            Defaults.REPLICATION_ARCHITECTURE,
            mostCommon(topology.routers.map { it.hardware.replication.architecture }),
        )
        assertEquals(
            Defaults.MULTICAST_FABRIC_PRIORITY,
            mostCommon(topology.routers.map { it.hardware.multicastFabricPriority }),
        )
        assertTrue(
            topology.routers
                .map { it.hardware.fabricSpeedup }
                .toSet()
                .size > 1,
        )
        assertTrue(
            topology.routers
                .map { it.hardware.replication.architecture }
                .toSet()
                .size > 1,
        )
        assertTrue(
            topology.routers
                .map { it.hardware.multicastFabricPriority }
                .toSet()
                .size > 1,
        )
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
            assertTrue(router.hardware.switchFabricBandwidth >= bandwidth, router.id)
            assertTrue(router.hardware.forwardingRate >= minimumFramePacketRate, router.id)
            assertTrue(router.hardware.replication.throughput >= bandwidth, router.id)
            assertTrue(router.hardware.replication.rate >= minimumFramePacketRate, router.id)
            assertTrue(router.packetRateOversubscription <= 1.0, router.id)

            router.hardware.forwardingEngines.forEach { engine ->
                val portCount = router.interfacesOn(engine.id).size
                val queueCount = portCount * router.qos.queues.size
                assertTrue(engine.buffer.totalCapacity(portCount) > DataSize.ZERO, router.id)
                assertTrue(engine.buffer.reserved(portCount, queueCount) <= engine.buffer.totalCapacity(portCount), router.id)
                if (engine.buffer is HybridBuffer) {
                    val buffer = engine.buffer
                    assertTrue(buffer.sharedPool(portCount, queueCount).bytes * 2 >= buffer.capacity.bytes, router.id)
                }
                assertTrue(router.fabricUplinkOf(engine.id) >= aggregateBandwidth(router.interfacesOn(engine.id).map { it.speed }))
            }
        }
    }

    private fun <T> mostCommon(values: List<T>): T =
        values
            .groupingBy { it }
            .eachCount()
            .maxBy { it.value }
            .key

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

package sk.open.mnetcast.jungle.simulator.routing

import sk.open.mnetcast.jungle.simulator.builder.networkState
import sk.open.mnetcast.jungle.simulator.builder.topology
import sk.open.mnetcast.jungle.simulator.generator.state.BackgroundTrafficPlanner
import sk.open.mnetcast.jungle.simulator.generator.topology.GalaxyLinkSettings
import sk.open.mnetcast.jungle.simulator.generator.topology.GalaxySettings
import sk.open.mnetcast.jungle.simulator.generator.topology.GalaxyStructureSettings
import sk.open.mnetcast.jungle.simulator.generator.topology.GalaxyTopologyGenerator
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.MultiModeFibre
import sk.open.mnetcast.jungle.simulator.model.MulticastReplication
import sk.open.mnetcast.jungle.simulator.model.NetworkInterface
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.model.TwistedPair
import sk.open.mnetcast.jungle.simulator.model.WirelessMedium
import sk.open.mnetcast.jungle.simulator.model.ipv4Value
import sk.open.mnetcast.jungle.simulator.runtime.HopDelay
import sk.open.mnetcast.jungle.simulator.runtime.ReceiverPath
import sk.open.mnetcast.jungle.simulator.runtime.endToEndDelay
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.kilometers
import sk.open.mnetcast.jungle.simulator.units.mpps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration
import kotlin.time.Duration.Companion.microseconds

/** Neighbor addresses, CPU-path jitter, transit providers and sites. */
class RealismDetailsTest {
    // r reaches s over a or b at equal cost; the neighbors' addresses towards r decide, not their ids.
    private fun diamond(
        addressA: String?,
        addressB: String?,
    ) = topology("diamond") {
        router("s") {
            slot(0) {
                port(name = "src")
                port(name = "to-a")
                port(name = "to-b")
            }
        }
        router("a") {
            slot(0) {
                port(name = "to-s")
                port(name = "to-r") { address = addressA }
            }
        }
        router("b") {
            slot(0) {
                port(name = "to-s")
                port(name = "to-r") { address = addressB }
            }
        }
        router("r") {
            slot(0) {
                port(name = "to-a")
                port(name = "to-b")
                port(name = "out")
            }
        }
        link("s:to-a", "a:to-s")
        link("s:to-b", "b:to-s")
        link("a:to-r", "r:to-a")
        link("b:to-r", "r:to-b")
    }

    private fun upstreamOf(topology: Topology) = Routing(topology).rpf("r", "s", flow = null)!!.neighbor

    @Test
    fun `PIM picks the equal-cost neighbor with the highest address, by router id without addresses`() {
        assertEquals("b", upstreamOf(diamond(null, null)), "highest router id")
        assertEquals("a", upstreamOf(diamond("10.0.0.9", "10.0.0.3")))
        assertEquals("b", upstreamOf(diamond("10.0.0.9", "10.0.1.0")), "compared as numbers, not text")
        assertEquals("a", upstreamOf(diamond("192.168.0.1", null)), "an address ranks above none")

        assertEquals(167772161L, ipv4Value("10.0.0.1"))
        listOf("10.0.0", "10.0.0.256", "10.0.0.01", "a.b.c.d").forEach { text ->
            assertFailsWith<IllegalArgumentException>(text) { NetworkInterface("x", 0, 0, address = text) }
        }
    }

    @Test
    fun `generated links get a slash-31 per physical link`() {
        val topology = GalaxyTopologyGenerator(clusterCount = 2, meanGalaxySize = 8.0, meanClusterSize = 2.0, seed = 3L).generate()
        val values = topology.links.map { link -> link.endpoints.map { topology.interfaceAt(it).addressValue!! } }
        values.forEach { (a, b) ->
            assertEquals(a + 1, b)
            assertEquals(0L, a % 2)
        }
        assertEquals(values.size * 2, values.flatten().toSet().size)
        assertTrue(
            topology.routers.flatMap { r -> r.interfaces.filter { topology.isEndpointPort(r.ref(it.name)) } }.all { it.address == null },
        )
    }

    /** Router r replicating [rate] of video in software to two ports. */
    private fun softwareHop(
        rate: Bandwidth,
        jitter: Duration = 20.microseconds,
    ): Pair<HopDelay, ReceiverPath> {
        val topo =
            topology("software") {
                router("r") {
                    hardware {
                        replication {
                            softwareLatency = 100.microseconds
                            softwareJitter = jitter
                            this.rate = 1.mpps
                            throughput = 100.gbps
                        }
                    }
                    slot(0) {
                        port(name = "source", speed = 100.gbps)
                        port(name = "out1", speed = 10.gbps)
                        port(name = "out2", speed = 10.gbps)
                    }
                }
            }
        val state =
            networkState(topo) {
                stream("tv") {
                    group = "232.1.1.1"
                    bandwidth = rate
                    dscp = 34
                    forward("r", "source", "out1", "out2")
                }
            }
        val path =
            state
                .endToEndDelay(topo, "tv")
                .receivers
                .first()
        return path.hops.single() to path
    }

    @Test
    fun `software replication adds the CPU path's spread and a wait that grows with the CPU's load`() {
        val (light, lightPath) = softwareHop(1.gbps)
        val (heavy, heavyPath) = softwareHop(4.gbps)
        // Two copies at 1 Mpps: the CPU works 2 us per packet.
        assertTrue(light.replicationWait > Duration.ZERO)
        assertTrue(heavy.replicationWait > light.replicationWait * 5, "${heavy.replicationWait} vs ${light.replicationWait}")
        assertTrue(heavy.replicationWait < 10.microseconds)
        assertEquals(
            heavyPath.fixedDelay + heavy.replicationSkew / 2 + heavy.expectedQueueingDelay + heavy.replicationWait,
            heavyPath.expectedDelay,
        )
        assertEquals(
            heavyPath.fixedDelay + heavy.replicationSkew + heavyPath.queueingDelay,
            heavyPath.delayBound,
            "bounds leave the CPU out",
        )
        assertTrue(light.replicationDeviation >= 20.microseconds)
        assertTrue(lightPath.jitter >= 20.microseconds * 2.3)

        val (steady, steadyPath) = softwareHop(1.gbps, jitter = Duration.ZERO)
        assertTrue(steady.replicationDeviation < 2.microseconds, "only the place among copies and the CPU wait")
        assertTrue(steadyPath.jitter < lightPath.jitter)
        assertFailsWith<IllegalArgumentException> { MulticastReplication(softwareJitter = 1.microseconds) }
        assertFailsWith<IllegalArgumentException> {
            MulticastReplication(softwareLatency = 1.microseconds, softwareJitter = (-1).microseconds)
        }
    }

    // a - b - c with an endpoint port each; gateway g behind b with two providers' transit ports.
    private val transit =
        topology("transit") {
            listOf("a", "b", "c").forEach { id ->
                router(id) {
                    slot(0) {
                        port(name = "edge0")
                        if (id == "b") {
                            port(name = "to-a")
                            port(name = "to-c")
                            port(name = "to-g")
                        } else {
                            port(name = "to-b")
                        }
                    }
                }
            }
            router("g") {
                slot(0) {
                    port(name = "to-b", speed = 100.gbps)
                    port(name = "t1", speed = 100.gbps) { transitProvider = "big" }
                    port(name = "t2", speed = 100.gbps) { transitProvider = "small" }
                }
            }
            link("a:to-b", "b:to-a")
            link("c:to-b", "b:to-c")
            link("g:to-b", "b:to-g")
        }

    @Test
    fun `transit enters and leaves on the providers' ports by their volume`() {
        val routing = Routing(transit)
        val weights = mapOf("big" to 3.0, "small" to 1.0)
        val matrix =
            BackgroundTrafficPlanner(
                routing,
                1.0,
                transitShare = 0.4,
                transitUpstreamRatio = 0.25,
                providerWeight = { weights.getValue(it) },
            ) {
                0.5
            }.plan()
        assertTrue(matrix.transitRouters.isEmpty())
        val traffic = routing.route(matrix)
        val t1 = InterfaceRef("g", "t1")
        val t2 = InterfaceRef("g", "t2")
        assertEquals(3.0, traffic.ingress.getValue(t1) / traffic.ingress.getValue(t2), 1e-6)
        assertEquals(3.0, traffic.egress.getValue(t1) / traffic.egress.getValue(t2), 1e-6)
        // 15 Gbps between the sites, 40 % of it from the Internet; a quarter of that goes back up.
        assertEquals(6.0, (traffic.ingress.getValue(t1) + traffic.ingress.getValue(t2)).bitsPerSecond / 1e9, 1e-6)
        assertEquals(1.5, (traffic.egress.getValue(t1) + traffic.egress.getValue(t2)).bitsPerSecond / 1e9, 1e-6)

        assertTrue(transit.isEndpointPort(InterfaceRef("a", "edge0")))
        assertTrue(!transit.isEndpointPort(t1))
        assertEquals(listOf(t1, t2), transit.transitPorts)
        assertFailsWith<IllegalArgumentException> { NetworkInterface("t", 0, 0, transitProvider = "x", subscribers = 5) }
        assertFailsWith<IllegalArgumentException> {
            topology("linked-transit") {
                router("x") { slot(0) { port(name = "p") { transitProvider = "x" } } }
                router("y") { slot(0) { port(name = "p") } }
                link("x:p", "y:p")
            }
        }
    }

    @Test
    fun `generated providers attach to core and bridge routers and routers stand in sites`() {
        val topology = GalaxyTopologyGenerator(clusterCount = 3, meanGalaxySize = 10.0, meanClusterSize = 2.0, seed = 31L).generate()
        val byProvider = topology.transitPorts.groupBy { topology.interfaceAt(it).transitProvider }
        assertEquals(setOf("transit-1", "transit-2", "transit-3"), byProvider.keys)
        byProvider.values.forEach { ports ->
            assertEquals(2, ports.map { it.routerId }.toSet().size)
            assertTrue(ports.all { "-core-" in it.routerId || it.routerId.startsWith("bridge") }, "$ports")
        }

        assertTrue(topology.routers.all { it.site != null })
        topology.routers
            .filter { "-core-" in it.id }
            .groupBy { it.id.substringBefore('-') }
            .values
            .forEach { core -> assertEquals(1, core.map { it.site }.toSet().size) }
        val sites = topology.routers.associate { it.id to it.site }
        val (inSite, between) = topology.links.partition { link -> sites[link.a.routerId] == sites[link.b.routerId] }
        assertTrue(inSite.isNotEmpty() && between.isNotEmpty())
        assertTrue(inSite.all { it.length <= 0.095.kilometers && it.medium !is WirelessMedium })
        val shortReach = inSite.count { it.medium is MultiModeFibre || it.medium is TwistedPair }.toDouble() / inSite.size
        assertTrue(shortReach in 0.45..0.9, "short-reach share inside sites $shortReach")
        assertTrue(between.filter { it.medium is TwistedPair }.all { it.length <= 0.099.kilometers }, "neighbouring buildings only")
        assertTrue(topology.routers.groupBy { it.site }.size < topology.routers.size, "some sites hold several routers")

        val planar =
            GalaxyTopologyGenerator(
                clusterCount = 2,
                meanGalaxySize = 6.0,
                meanClusterSize = 2.0,
                seed = 31L,
                settings =
                    GalaxySettings(
                        structure = GalaxyStructureSettings(transitProviders = 0),
                        links = GalaxyLinkSettings(geographicLengths = false),
                    ),
            ).generate()
        assertNull(planar.routers.firstNotNullOfOrNull { it.site })
        assertTrue(planar.transitPorts.isEmpty())
        assertFailsWith<IllegalArgumentException> { GalaxyLinkSettings(routersPerSite = 0.5) }
        assertFailsWith<IllegalArgumentException> { GalaxyStructureSettings(transitAttachments = 0) }
    }
}

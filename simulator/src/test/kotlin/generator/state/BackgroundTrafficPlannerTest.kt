package sk.open.mnetcast.jungle.simulator.generator.state

import sk.open.mnetcast.jungle.simulator.builder.topology
import sk.open.mnetcast.jungle.simulator.generator.topology.GalaxyTopologyGenerator
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane
import sk.open.mnetcast.jungle.simulator.routing.RoutedTraffic
import sk.open.mnetcast.jungle.simulator.routing.Routing
import sk.open.mnetcast.jungle.simulator.routing.TestLink
import sk.open.mnetcast.jungle.simulator.routing.edge
import sk.open.mnetcast.jungle.simulator.routing.network
import sk.open.mnetcast.jungle.simulator.routing.route
import sk.open.mnetcast.jungle.simulator.runtime.delivery
import sk.open.mnetcast.jungle.simulator.settings.NetworkStateSettings
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.kbps
import sk.open.mnetcast.jungle.simulator.units.mbps
import java.util.Random
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class BackgroundTrafficPlannerTest {
    // a - b - c, two 10G edge ports per router.
    private val chain = network(TestLink("a", "b"), TestLink("b", "c"))

    private fun plan(
        topology: Topology,
        utilization: Double,
        maximumLinkUtilization: Double = 0.8,
    ) = Routing(topology).let { it.route(BackgroundTrafficPlanner(it, maximumLinkUtilization) { utilization }.plan()) }

    private fun gbpsOf(rate: Bandwidth) = rate.bitsPerSecond / 1e9

    @Test
    fun `gravity demands are routed over the links and edge ports carry their target`() {
        val traffic = plan(chain, 0.5)
        // 30 Gbps enter and leave; every router sends a third of its 10 Gbps to each other router.
        chain.routers.forEach { router ->
            (0..1).forEach { assertEquals(5.0, gbpsOf(traffic.ingress.getValue(edge(router.id, it))), 1e-6) }
            (0..1).forEach { assertEquals(5.0, gbpsOf(traffic.egress.getValue(edge(router.id, it))), 1e-6) }
        }
        assertEquals(20.0 / 3, gbpsOf(traffic.egress.getValue(InterfaceRef("a", "to-b"))), 1e-6) // a->b, a->c
        assertEquals(20.0 / 3, gbpsOf(traffic.egress.getValue(InterfaceRef("b", "to-c"))), 1e-6) // a->c, b->c
        assertEquals(traffic.egress.getValue(InterfaceRef("b", "to-a")), traffic.ingress.getValue(InterfaceRef("a", "to-b")))
        assertFlowIsConserved(chain, traffic)
    }

    @Test
    fun `a component whose busiest link would exceed the limit is scaled down`() {
        val traffic = plan(chain, 0.9)
        // Unscaled, a->b would carry 12 Gbps (1.2); scaled to 0.8 everything shrinks by 2/3.
        assertEquals(8.0, gbpsOf(traffic.egress.getValue(InterfaceRef("a", "to-b"))), 1e-6)
        assertEquals(6.0, gbpsOf(traffic.ingress.getValue(edge("a"))), 1e-6)
        assertFlowIsConserved(chain, traffic)

        val idle = plan(chain, 0.0)
        assertTrue((idle.egress.values + idle.ingress.values).all { it == Bandwidth.ZERO })
    }

    @Test
    fun `routed background on galaxies conserves flow, respects the link limit and keeps its demands when trees move`() {
        val topology = GalaxyTopologyGenerator(clusterCount = 3, meanGalaxySize = 9.0, meanClusterSize = 2.0, seed = 61L).generate()
        val random = Random(62L)
        val routing = Routing(topology)
        val traffic = routing.route(BackgroundTrafficPlanner(routing, 0.7) { random.nextDouble() * 0.6 }.plan())
        assertFlowIsConserved(topology, traffic)
        traffic.egress.filterKeys { topology.linkAt(it) != null }.forEach { (ref, rate) ->
            assertTrue(rate.bitsPerSecond <= topology.interfaceAt(ref).egressRate.bitsPerSecond * 0.7 + 1, "$ref: $rate")
        }
        assertTrue(
            traffic.egress
                .filterKeys { topology.linkAt(it) != null }
                .values
                .any { it > Bandwidth.ZERO },
        )

        // Moving every stream's rendezvous point keeps the demands; the carried background stays within the links.
        val state =
            NetworkStateGenerator(
                topology,
                0.4,
                10,
                50.mbps,
                4.0,
                2.0,
                seed = 63L,
                settings = NetworkStateSettings(sharedTreeProbability = 0.0),
            ).generate()
        val control = MulticastControlPlane(Routing(topology))
        val rp = topology.rendezvousPointCandidates.first()
        val moved = state.streams.fold(state) { s, stream -> control.moveRendezvousPoint(s, stream.id, rp) }
        assertEquals(state.backgroundMatrix, moved.backgroundMatrix)
        moved.interfaceLoads.filterKeys { topology.linkAt(it) != null }.forEach { (ref, load) ->
            val room = topology.interfaceAt(ref).egressRate.bitsPerSecond * 0.8 - moved.multicastEgress(ref).bitsPerSecond
            assertTrue(load.backgroundTraffic.bitsPerSecond <= maxOf(0.0, room) + 1, "$ref")
        }
        assertTrue(moved.streams.all { it.intent!!.rendezvousPoint == rp })
        assertTrue(state.streams.all { it.intent!!.rendezvousPoint == null })
    }

    @Test
    fun `background demands are sampled without looking at multicast, and the carried background yields to it`() {
        // Same seed, same stream draws: a stream that overloads its ports does not change the demands.
        val topology = network(TestLink("a", "b"), edgePorts = 3)
        val settings = NetworkStateSettings(bandwidthDeviation = 0.0)
        val light = NetworkStateGenerator(topology, 0.5, 1, 1.mbps, 2.0, 1.0, seed = 64L, settings = settings).generate()
        val heavy = NetworkStateGenerator(topology, 0.5, 1, 30.gbps, 2.0, 1.0, seed = 64L, settings = settings).generate()
        assertEquals(light.backgroundMatrix, heavy.backgroundMatrix)
        val overloaded = heavy.interfaceLoads.keys.filter { heavy.egressUtilization(topology, it) > 1.0 }
        assertTrue(overloaded.isNotEmpty())
        // The background gets only what the multicast that arrives (after the source port's drops) leaves.
        val delivery = heavy.delivery(topology)
        overloaded.forEach { ref ->
            val room = topology.interfaceAt(ref).egressRate - heavy.multicastEgress(ref, delivery)
            val background = heavy.interfaceLoads.getValue(ref).backgroundTraffic
            assertTrue(background <= maxOf(room, Bandwidth.ZERO) + 100.kbps, "$ref: $background with room $room")
            assertTrue(background < light.interfaceLoads.getValue(ref).backgroundTraffic)
        }
    }

    @Test
    fun `transit gateways send Internet traffic down and receive a smaller share back`() {
        // Core c has no edge ports; access a1 and a2 have two 10G edge ports each, all at 50 %.
        val star =
            topology("star") {
                router("c") {
                    slot(0) {
                        port(name = "to-a1", speed = 10.gbps)
                        port(name = "to-a2", speed = 10.gbps)
                    }
                }
                listOf("a1", "a2").forEach { id ->
                    router(id) {
                        slot(0) {
                            port(name = "edge0", speed = 10.gbps)
                            port(name = "edge1", speed = 10.gbps)
                            port(name = "to-c", speed = 10.gbps)
                        }
                    }
                }
                link("c:to-a1", "a1:to-c")
                link("c:to-a2", "a2:to-c")
            }
        val routing = Routing(star)
        val matrix =
            BackgroundTrafficPlanner(routing, 0.8, transitShare = 0.5, transitUpstreamRatio = 0.25, transitGateways = 1) { 0.5 }.plan()

        fun demand(
            from: String,
            to: String,
        ) = matrix.demands.single { it.from == from && it.to == to }.rate
        // T = 20 Gbps; 10 Gbps of it from the Internet, half to each access router; 2.5 Gbps back.
        assertEquals(setOf("c"), matrix.transitRouters)
        assertEquals(5.gbps, demand("c", "a1"))
        assertEquals(1.25.gbps, demand("a1", "c"))
        assertEquals(2.5.gbps, demand("a1", "a2"))
        val routed = routing.route(matrix)
        assertEquals(5.gbps, routed.egress.getValue(InterfaceRef("a1", "edge0")), "edge ports carry exactly their offers")
        assertEquals(7.5.gbps, routed.egress.getValue(InterfaceRef("c", "to-a1")))

        // A hot spot's ports offer three times as much (up to their full rate) and attract more traffic.
        val hot =
            BackgroundTrafficPlanner(routing, 1.0, hotSpotFactor = { if (it == "a1") 3.0 else 1.0 }) { 0.5 }.plan()
        val hotRouted = routing.route(hot)
        assertEquals(10.gbps, hotRouted.ingress.getValue(InterfaceRef("a1", "edge0")))
        assertTrue(hotRouted.egress.getValue(InterfaceRef("a1", "edge0")) > hotRouted.egress.getValue(InterfaceRef("a2", "edge0")))
        assertTrue(hot.transitRouters.isEmpty(), "no transit without a transit share")
    }

    /** Every router sends out what it receives (up to rounding). */
    private fun assertFlowIsConserved(
        topology: Topology,
        traffic: RoutedTraffic,
    ) {
        topology.routers.forEach { router ->
            val refs = router.interfaces.map { router.ref(it.name) }
            val received = refs.sumOf { traffic.ingress.getValue(it).bitsPerSecond }
            val sent = refs.sumOf { traffic.egress.getValue(it).bitsPerSecond }
            assertTrue(
                abs(received - sent) <= refs.size + 1 || abs(received - sent) <= received / 1_000_000,
                "${router.id}: $received in, $sent out",
            )
        }
    }
}

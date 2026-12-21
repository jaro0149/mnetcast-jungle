package sk.open.mnetcast.jungle.simulator.routing

import sk.open.mnetcast.jungle.simulator.builder.networkState
import sk.open.mnetcast.jungle.simulator.generator.state.NetworkStateGenerator
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.runtime.InterfaceLoad
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.runtime.TrafficDemand
import sk.open.mnetcast.jungle.simulator.runtime.TrafficProfile
import sk.open.mnetcast.jungle.simulator.runtime.UnicastTrafficMatrix
import sk.open.mnetcast.jungle.simulator.runtime.delivery
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.bytes
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.kilobytes
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertSame
import kotlin.test.assertTrue

class TrafficMatrixRoutingTest {
    // Ring a - b - c - a; a -> b is direct (metric 1), the detour via c costs 2.
    private val ring =
        network(
            TestLink("a", "b", metric = 1),
            TestLink("b", "c", metric = 1),
            TestLink("c", "a", metric = 1),
            edgePorts = 1,
            rendezvousPoints = setOf("c"),
        )

    private val matrix =
        UnicastTrafficMatrix(
            demands = listOf(TrafficDemand("a", "b", 3.gbps), TrafficDemand("a", "a", 1.gbps)),
            ingressShares = mapOf(edge("a") to 1.0),
            egressShares = mapOf(edge("a") to 1.0, edge("b") to 1.0),
        )

    @Test
    fun `demands follow the routes and move to the detour when a link fails`() {
        val direct = Routing(ring).route(matrix)
        assertEquals(3.gbps, direct.egress.getValue(InterfaceRef("a", "to-b")))
        assertEquals(3.gbps, direct.ingress.getValue(InterfaceRef("b", "to-a")))
        assertEquals(4.gbps, direct.ingress.getValue(edge("a")))
        assertEquals(1.gbps, direct.egress.getValue(edge("a")))
        assertEquals(3.gbps, direct.egress.getValue(edge("b")))
        assertTrue(direct.unroutable.isEmpty())

        val detour = Routing(ring, failedLinks = setOf("a-b")).route(matrix)
        assertEquals(Bandwidth.ZERO, detour.egress.getValue(InterfaceRef("a", "to-b")))
        assertEquals(3.gbps, detour.egress.getValue(InterfaceRef("a", "to-c")))
        assertEquals(3.gbps, detour.egress.getValue(InterfaceRef("c", "to-b")))
        assertEquals(3.gbps, detour.egress.getValue(edge("b")))
    }

    @Test
    fun `traffic to unreachable routers is not sent`() {
        val cut = Routing(ring, failedLinks = setOf("a-b", "c-a")).route(matrix)
        assertEquals(listOf(TrafficDemand("a", "b", 3.gbps)), cut.unroutable)
        assertEquals(1.gbps, cut.ingress.getValue(edge("a")), "only the local demand still enters")
        assertEquals(1.gbps, cut.egress.getValue(edge("a")))
        assertEquals(Bandwidth.ZERO, cut.egress.getValue(edge("b")))
        assertEquals(Bandwidth.ZERO, cut.egress.getValue(InterfaceRef("a", "to-c")))
    }

    @Test
    fun `demands are throttled where a failure overloads the backup path`() {
        // 7 Gbps a -> b and 7 Gbps a -> c (entering on two edge ports of a) fit their own links; with a - b down
        // both share the 10G link a -> c.
        val ring = network(TestLink("a", "b"), TestLink("b", "c"), TestLink("c", "a"))
        val heavy =
            UnicastTrafficMatrix(
                demands = listOf(TrafficDemand("a", "b", 7.gbps), TrafficDemand("a", "c", 7.gbps)),
                ingressShares = mapOf(edge("a") to 0.5, edge("a", 1) to 0.5),
                egressShares = mapOf(edge("b") to 1.0, edge("c") to 1.0),
            )
        val normal = Routing(ring).route(heavy)
        assertEquals(7.gbps, normal.egress.getValue(InterfaceRef("a", "to-b")))
        assertEquals(7.gbps, normal.ingress.getValue(edge("a")))

        val failed = Routing(ring, failedLinks = setOf("a-b")).route(heavy)
        assertEquals(10.gbps, failed.egress.getValue(InterfaceRef("a", "to-c")))
        assertEquals(5.gbps, failed.egress.getValue(InterfaceRef("c", "to-b")))
        assertEquals(5.gbps, failed.egress.getValue(edge("b")))
        assertEquals(5.gbps, failed.egress.getValue(edge("c")))
        assertEquals(5.gbps, failed.ingress.getValue(edge("a", 1)), "senders back off to what the network carries")
    }

    @Test
    fun `background gets only the capacity multicast leaves`() {
        val routing = Routing(ring)
        val onLink = routing.route(matrix, multicastEgress = mapOf(InterfaceRef("a", "to-b") to 8.gbps))
        assertEquals(2.gbps, onLink.egress.getValue(InterfaceRef("a", "to-b")))
        assertEquals(2.gbps, onLink.egress.getValue(edge("b")))
        assertEquals(3.gbps, onLink.ingress.getValue(edge("a")))
        assertEquals(TrafficDemand("a", "b", 2.gbps), onLink.carried.first())

        val crowdedOut = routing.route(matrix, multicastEgress = mapOf(InterfaceRef("a", "to-b") to 12.gbps))
        assertEquals(Bandwidth.ZERO, crowdedOut.egress.getValue(InterfaceRef("a", "to-b")))
        assertEquals(1.gbps, crowdedOut.egress.getValue(edge("a")), "the local demand is not affected")

        val atReceiver = routing.route(matrix, multicastEgress = mapOf(edge("b") to 9.gbps))
        assertEquals(1.gbps, atReceiver.egress.getValue(edge("b")))

        // 0.5G left on a's edge ingress for 4G offered: both demands of a get an eighth.
        val atSource = routing.route(matrix, multicastIngress = mapOf(edge("a") to 9500.mbps))
        assertEquals(listOf(TrafficDemand("a", "b", 375.mbps), TrafficDemand("a", "a", 125.mbps)), atSource.carried)
        assertEquals(500.mbps, atSource.ingress.getValue(edge("a")))
    }

    @Test
    fun `background squeezed to zero by a stream gets its queue mix back when the stream moves`() {
        val ring = network(TestLink("a", "b"), TestLink("b", "c"), TestLink("c", "a"), rendezvousPoints = setOf("c"))
        val control = MulticastControlPlane(Routing(ring))
        val direct = InterfaceRef("a", "to-b")
        val state =
            control.rerouteBackground(
                networkState(ring) {
                    backgroundMatrix =
                        UnicastTrafficMatrix(
                            demands = listOf(TrafficDemand("a", "b", 3.gbps)),
                            ingressShares = mapOf(edge("a") to 1.0),
                            egressShares = mapOf(edge("b") to 1.0),
                        )
                    interfaceLoad("a", "to-b") {
                        backgroundTraffic = 3.gbps
                        background(1, 1.gbps, 50.kilobytes)
                    }
                    stream("tv") {
                        group = "232.1.1.1"
                        bandwidth = 10.gbps
                        sourcePort = edge("a", 1)
                        receivers(edge("b", 1))
                    }
                },
            )
        assertEquals(Bandwidth.ZERO, state.interfaceLoads.getValue(direct).backgroundTraffic)
        assertTrue(
            state.interfaceLoads
                .getValue(direct)
                .backgroundByQueue
                .isEmpty(),
        )

        val moved = control.moveRendezvousPoint(state, "tv", "c").interfaceLoads.getValue(direct)
        assertEquals(3.gbps, moved.backgroundTraffic)
        assertEquals(mapOf(1 to TrafficProfile(1.gbps, burst = 50.kilobytes)), moved.backgroundByQueue)
    }

    @Test
    fun `background takes the room left by multicast that is dropped upstream`() {
        // Router a has room for one multicast route: "dropped" is not installed there and never reaches a:to-b.
        val line = network(TestLink("a", "b"))
        val topo =
            line.copy(
                routers =
                    line.routers.map {
                        if (it.id !=
                            "a"
                        ) {
                            it
                        } else {
                            it.copy(hardware = it.hardware.copy(replication = it.hardware.replication.copy(maxRoutes = 1)))
                        }
                    },
            )
        val state =
            MulticastControlPlane(Routing(topo)).rerouteBackground(
                networkState(topo) {
                    backgroundMatrix =
                        UnicastTrafficMatrix(
                            demands = listOf(TrafficDemand("a", "b", 5.gbps)),
                            ingressShares = mapOf(edge("a") to 1.0),
                            egressShares = mapOf(edge("b") to 1.0),
                        )
                    listOf("first" to 1.gbps, "dropped" to 8.gbps).forEachIndexed { i, (id, rate) ->
                        stream(id) {
                            group = "232.1.1.${i + 1}"
                            bandwidth = rate
                            sourcePort = edge("a", 1)
                            receivers(edge("b", 1))
                        }
                    }
                },
            )
        // Around the offered 9 Gbps only 1 Gbps would fit; around the delivered 1 Gbps all 5 Gbps do.
        assertEquals(5.gbps, state.interfaceLoads.getValue(InterfaceRef("a", "to-b")).backgroundTraffic)
        assertEquals(6.gbps, state.egressDemand(InterfaceRef("a", "to-b"), state.delivery(topo)))
    }

    @Test
    fun `actions re-route the background around the moved tree`() {
        // An 8G stream a -> b on the direct link leaves 2G there for the 3G background a -> b; through the
        // rendezvous point c the stream frees the link.
        val ring = network(TestLink("a", "b"), TestLink("b", "c"), TestLink("c", "a"), rendezvousPoints = setOf("c"))
        val control = MulticastControlPlane(Routing(ring))
        val built =
            networkState(ring) {
                backgroundMatrix =
                    UnicastTrafficMatrix(
                        demands = listOf(TrafficDemand("a", "b", 3.gbps)),
                        ingressShares = mapOf(edge("a") to 1.0),
                        egressShares = mapOf(edge("b") to 1.0),
                    )
                stream("tv") {
                    group = "232.1.1.1"
                    bandwidth = 8.gbps
                    sourcePort = edge("a", 1)
                    receivers(edge("b", 1))
                }
            }
        val state = control.rerouteBackground(built)

        fun NetworkState.background(ref: InterfaceRef) = interfaceLoads.getValue(ref).backgroundTraffic
        val direct = InterfaceRef("a", "to-b")
        assertEquals(2.gbps, state.background(direct))
        assertTrue(state.egressUtilization(ring, direct) <= 1.0)

        val moved = control.moveRendezvousPoint(state, "tv", "c")
        assertEquals(3.gbps, moved.background(direct))
        assertEquals(Bandwidth.ZERO, moved.multicastEgress(direct))
        assertEquals(state.background(direct), control.useSourceTree(moved, "tv").background(direct))
        assertEquals(control.rebuildAll(state).interfaceLoads, state.interfaceLoads, "already converged")
    }

    @Test
    fun `capacity left by a demand bottlenecked elsewhere goes to the others`() {
        // a -> b is 40G offered on a 10G link: a->b and a->c get a quarter each. a->c then needs only 2.5G of the
        // 10G link b -> c, so b->c is carried in full instead of being cut to its proportional 10/16.
        val chain = network(TestLink("a", "b"), TestLink("b", "c"))
        val routed =
            Routing(chain).route(
                UnicastTrafficMatrix(
                    demands = listOf(TrafficDemand("a", "b", 30.gbps), TrafficDemand("a", "c", 10.gbps), TrafficDemand("b", "c", 6.gbps)),
                    ingressShares = mapOf(edge("a") to 1.0, edge("b") to 1.0),
                    egressShares = mapOf(edge("b") to 1.0, edge("c") to 1.0),
                ),
            )
        assertEquals(
            listOf(TrafficDemand("a", "b", 7500.mbps), TrafficDemand("a", "c", 2500.mbps), TrafficDemand("b", "c", 6.gbps)),
            routed.carried,
        )
        assertEquals(10.gbps, routed.egress.getValue(InterfaceRef("a", "to-b")))
        assertEquals(8500.mbps, routed.egress.getValue(InterfaceRef("b", "to-c")))
        assertEquals(10.gbps, routed.ingress.getValue(edge("a")))
        assertFailsWith<IllegalArgumentException> { matrix.copy(maximumLinkUtilization = 0.0) }
    }

    @Test
    fun `generated background stays within its link limit after a failure`() {
        // Four 10G edge ports per router offer far more than the 10G links carry: the generator scales the matrix
        // so each link is at 80 %, and after the failure the detour a -> c carries two demands.
        val ring = network(TestLink("a", "b"), TestLink("b", "c"), TestLink("c", "a"), edgePorts = 4)
        val state =
            NetworkStateGenerator(ring, meanInterfaceLoad = 0.95, streamCount = 0, meanStreamBandwidth = 100.mbps, 2.0, 1.0, seed = 72L)
                .generate()
        val failed = MulticastControlPlane(Routing(ring, failedLinks = setOf("a-b"))).rebuildAll(state)
        failed.interfaceLoads.filterKeys { ring.linkAt(it) != null }.forEach { (ref, load) ->
            val limit = ring.interfaceAt(ref).egressRate.bitsPerSecond * 0.8
            assertTrue(load.backgroundTraffic.bitsPerSecond <= limit + 1, "$ref: ${load.backgroundTraffic}")
        }
        assertTrue(
            failed.interfaceLoads
                .getValue(InterfaceRef("a", "to-c"))
                .backgroundTraffic.bitsPerSecond >= 0.8 * 10e9 - 1,
        )
    }

    @Test
    fun `rebuildAll re-routes the background and rebuilds the trees, and repair restores them`() {
        val state =
            NetworkStateGenerator(ring, meanInterfaceLoad = 0.4, streamCount = 3, meanStreamBandwidth = 100.mbps, 2.0, 1.0, seed = 71L)
                .generate()
        val matrix = state.backgroundMatrix!!
        state.validateAgainst(ring)
        assertEquals(
            Routing(ring).route(matrix).egress.filterValues { it > Bandwidth.ZERO },
            state.interfaceLoads.mapValues { it.value.backgroundTraffic }.filterValues { it > Bandwidth.ZERO },
        )

        val failed = MulticastControlPlane(Routing(ring, failedLinks = setOf("a-b"))).rebuildAll(state)
        failed.validateAgainst(ring)
        listOf(InterfaceRef("a", "to-b"), InterfaceRef("b", "to-a")).forEach { ref ->
            assertEquals(Bandwidth.ZERO, failed.interfaceLoads.getValue(ref).backgroundTraffic)
            assertEquals(Bandwidth.ZERO, failed.interfaceLoads.getValue(ref).ingressBackgroundTraffic)
            assertTrue(failed.streams.none { s -> s.forwarding.any { ref.interfaceName in it.outgoing && it.routerId == ref.routerId } })
        }
        val detour = InterfaceRef("a", "to-c")
        assertTrue(failed.interfaceLoads.getValue(detour).backgroundTraffic > state.interfaceLoads.getValue(detour).backgroundTraffic)
        ring.routers.flatMap { r -> r.interfaces.map { r.ref(it.name) } }.filter { ring.linkAt(it) == null }.forEach {
            assertEquals(
                state.interfaceLoads.getValue(it).ingressBackgroundTraffic,
                failed.interfaceLoads.getValue(it).ingressBackgroundTraffic,
            )
        }
        assertEquals(matrix, failed.backgroundMatrix)

        val repaired = MulticastControlPlane(Routing(ring)).rebuildAll(failed)
        assertEquals(state.streams, repaired.streams)
        assertEquals(
            state.interfaceLoads.mapValues { it.value.backgroundTraffic },
            repaired.interfaceLoads.mapValues { it.value.backgroundTraffic },
        )
        assertEquals(
            state.interfaceLoads.mapValues { it.value.ingressBackgroundTraffic },
            repaired.interfaceLoads.mapValues { it.value.ingressBackgroundTraffic },
        )
    }

    @Test
    fun `states without a matrix keep their background`() {
        val state = networkState(ring) { interfaceLoad("a", "to-b") { backgroundTraffic = 1.gbps } }
        assertSame(state, MulticastControlPlane(Routing(ring, failedLinks = setOf("a-b"))).rerouteBackground(state))

        val derived =
            MulticastControlPlane(Routing(ring)).rerouteBackground(
                networkState(ring) { backgroundMatrix = matrix },
            )
        assertEquals(3.gbps, derived.interfaceLoads.getValue(InterfaceRef("a", "to-b")).backgroundTraffic)
        assertTrue(InterfaceRef("b", "to-c") !in derived.interfaceLoads)
    }

    @Test
    fun `background keeps its queue mix when scaled`() {
        val load =
            InterfaceLoad(
                backgroundTraffic = 4.gbps,
                backgroundByQueue = mapOf(1 to TrafficProfile(1.gbps, burst = 100.kilobytes, peakRate = 2.gbps, maxPacket = 1500.bytes)),
                backgroundPacketSize = 500.bytes,
                ingressBackgroundTraffic = 1.gbps,
            )
        val doubled = load.withBackground(8.gbps, 3.gbps)
        assertEquals(TrafficProfile(2.gbps, burst = 200.kilobytes, peakRate = 4.gbps, maxPacket = 1500.bytes), doubled.backgroundByQueue[1])
        assertEquals(3.gbps, doubled.ingressBackgroundTraffic)
        assertEquals(500.bytes, doubled.backgroundPacketSize)
        assertEquals(
            1500.bytes,
            load
                .withBackground(4.mbps, Bandwidth.ZERO)
                .backgroundByQueue
                .getValue(1)
                .burst,
            "never below a packet",
        )
        assertTrue(load.withBackground(Bandwidth.ZERO, Bandwidth.ZERO).backgroundByQueue.isEmpty())
        assertEquals(6.gbps, InterfaceLoad().withBackground(6.gbps, 1.gbps).unassignedBackground)
    }

    @Test
    fun `matrices are validated`() {
        assertFailsWith<IllegalArgumentException> { TrafficDemand("a", "b", Bandwidth(-1)) }
        assertFailsWith<IllegalArgumentException> { matrix.copy(demands = matrix.demands + TrafficDemand("a", "b", 1.gbps)) }
        assertFailsWith<IllegalArgumentException> { matrix.copy(ingressShares = emptyMap()) }
        assertFailsWith<IllegalArgumentException> { matrix.copy(egressShares = mapOf(edge("a") to 0.5, edge("b") to 1.0)) }
        assertFailsWith<IllegalArgumentException> { matrix.copy(egressShares = mapOf(edge("a") to 1.5, edge("b") to 1.0)) }
        assertEquals(4.gbps, matrix.total)

        val bad =
            matrix.copy(
                demands = matrix.demands + TrafficDemand("a", "nope", Bandwidth.ZERO),
                ingressShares = mapOf(InterfaceRef("a", "to-b") to 1.0),
            )
        val problems =
            assertFailsWith<IllegalArgumentException> { NetworkState(ring.name, backgroundMatrix = bad).validateAgainst(ring) }
                .message!!
        assertTrue(problems.contains("unknown router 'nope'") && problems.contains("not an edge port"), problems)
    }
}

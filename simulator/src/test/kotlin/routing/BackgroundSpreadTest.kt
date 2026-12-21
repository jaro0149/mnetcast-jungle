package sk.open.mnetcast.jungle.simulator.routing

import sk.open.mnetcast.jungle.simulator.builder.networkState
import sk.open.mnetcast.jungle.simulator.builder.topology
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.MulticastFabricPriority
import sk.open.mnetcast.jungle.simulator.runtime.EngineFabricDemand
import sk.open.mnetcast.jungle.simulator.runtime.TrafficDemand
import sk.open.mnetcast.jungle.simulator.runtime.UnicastTrafficMatrix
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.gbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

class BackgroundSpreadTest {
    /** a-b-d and a-c-d with equal metrics: two equal-cost paths from a to d. */
    private val square = network(TestLink("a", "b"), TestLink("b", "d"), TestLink("a", "c"), TestLink("c", "d"), extraRouters = listOf("x"))

    @Test
    fun `unicast spreads evenly over equal-cost paths`() {
        val spread = Routing(square).spread("a", "d")!!
        assertEquals(
            mapOf(
                InterfaceRef("a", "to-b") to 0.5,
                InterfaceRef("a", "to-c") to 0.5,
                InterfaceRef("b", "to-d") to 0.5,
                InterfaceRef("c", "to-d") to 0.5,
            ),
            spread.egress,
        )
        assertEquals(0.5, spread.ingress.getValue(InterfaceRef("d", "to-b")))
        assertTrue(Routing(square).spread("a", "a")!!.egress.isEmpty())
        assertNull(Routing(square).spread("a", "x"))
    }

    @Test
    fun `background demands use all equal-cost paths`() {
        val matrix =
            UnicastTrafficMatrix(
                demands = listOf(TrafficDemand("a", "d", 4.gbps)),
                ingressShares = mapOf(edge("a") to 1.0),
                egressShares = mapOf(edge("d") to 1.0),
            )
        val routed = Routing(square).route(matrix)
        listOf("a" to "to-b", "a" to "to-c", "b" to "to-d", "c" to "to-d").forEach { (router, port) ->
            assertEquals(2.gbps, routed.egress.getValue(InterfaceRef(router, port)))
        }
        assertEquals(4.gbps, routed.egress.getValue(edge("d")))

        // One path full of multicast: a demand gets one rate for all its flows, so it stops on both paths.
        val squeezed = Routing(square).route(matrix, multicastEgress = mapOf(InterfaceRef("a", "to-b") to 10.gbps))
        assertEquals(Bandwidth.ZERO, squeezed.egress.getValue(InterfaceRef("a", "to-b")))
        assertEquals(Bandwidth.ZERO, squeezed.egress.getValue(InterfaceRef("a", "to-c")), "the demand is throttled as a whole")
    }

    /** Router x: edge0 and local0 on engine 1, to-y on engine 2. Router y: one engine. */
    private val twoEngines =
        topology("two-engines") {
            router("x") {
                slot(0, engine = 1) {
                    port(name = "edge0", speed = 10.gbps)
                    port(name = "local0", speed = 10.gbps)
                    port(name = "to-y", speed = 10.gbps) { forwardingEngine = 2 }
                }
            }
            router("y") {
                slot(0) {
                    port(name = "edge0", speed = 10.gbps)
                    port(name = "to-x", speed = 10.gbps)
                }
            }
            link("x:to-y", "y:to-x")
        }

    private val twoEngineMatrix =
        UnicastTrafficMatrix(
            demands = listOf(TrafficDemand("x", "y", 2.gbps), TrafficDemand("x", "x", 1.gbps), TrafficDemand("y", "x", 3.gbps)),
            ingressShares = mapOf(InterfaceRef("x", "edge0") to 1.0, InterfaceRef("y", "edge0") to 1.0),
            egressShares = mapOf(InterfaceRef("x", "local0") to 1.0, InterfaceRef("y", "edge0") to 1.0),
        )

    @Test
    fun `background crosses the fabric only between ports of different engines`() {
        val routed = Routing(twoEngines).route(twoEngineMatrix)
        // x -> y enters on edge0 (engine 1) and leaves on to-y (engine 2); x -> x stays on engine 1.
        assertEquals(2.gbps, routed.egressFromFabric.getValue(InterfaceRef("x", "to-y")))
        assertEquals(2.gbps, routed.ingressToFabric.getValue(InterfaceRef("x", "edge0")))
        // y -> x arrives on to-y (engine 2) and leaves on local0 (engine 1).
        assertEquals(3.gbps, routed.egressFromFabric.getValue(InterfaceRef("x", "local0")))
        assertEquals(3.gbps, routed.ingressToFabric.getValue(InterfaceRef("x", "to-y")))
        assertTrue(routed.egressFromFabric.keys.none { it.routerId == "y" }, "y has a single engine")

        val state =
            MulticastControlPlane(Routing(twoEngines)).rerouteBackground(networkState(twoEngines) { backgroundMatrix = twoEngineMatrix })
        val local = state.interfaceLoads.getValue(InterfaceRef("x", "local0"))
        assertEquals(4.gbps, local.backgroundTraffic)
        assertEquals(3.gbps, local.backgroundFromFabric)
        val fabric = state.fabricDemand(twoEngines, "x")
        assertEquals(3.gbps, fabric.engine(1).unicastFromFabric, "the local 1 Gbps does not cross")
        assertEquals(2.gbps, fabric.engine(1).unicastToFabric)
        assertEquals(2.gbps, fabric.engine(2).unicastFromFabric)
        assertEquals(3.gbps, fabric.engine(2).unicastToFabric)

        // Without the routed shares, all background is assumed to come from another engine.
        val unknown = state.copy(interfaceLoads = mapOf(InterfaceRef("x", "local0") to local.copy(backgroundFromFabric = null)))
        assertEquals(4.gbps, unknown.fabricDemand(twoEngines, "x").engine(1).unicastFromFabric)
    }

    @Test
    fun `unicast and multicast contend for an engine's links into the fabric`() {
        fun engine(priority: MulticastFabricPriority) =
            EngineFabricDemand(1, 10.gbps, 8.gbps, Bandwidth.ZERO, Bandwidth.ZERO, priority, unicastToFabric = 4.gbps)
        val below = engine(MulticastFabricPriority.BELOW_UNICAST)
        assertEquals(12.gbps, below.toFabric)
        assertEquals(2.gbps, below.multicastLossToFabric)
        assertEquals(Bandwidth.ZERO, below.unicastThrottledToFabric)
        val same = engine(MulticastFabricPriority.SAME_AS_UNICAST)
        assertEquals(2.0 * 8 / 12, same.multicastLossToFabric.bitsPerSecond / 1e9, 1e-6)
        val above = engine(MulticastFabricPriority.ABOVE_UNICAST)
        assertEquals(Bandwidth.ZERO, above.multicastLossToFabric)
        assertEquals(2.gbps, above.unicastThrottledToFabric)
        assertTrue(above.isCongested)
    }

    @Test
    fun `transit routers send and receive without edge ports`() {
        val matrix =
            UnicastTrafficMatrix(
                demands = listOf(TrafficDemand("b", "a", 3.gbps)),
                ingressShares = emptyMap(),
                egressShares = mapOf(edge("a") to 1.0),
                transitRouters = setOf("b"),
            )
        val routed = Routing(network(TestLink("a", "b"))).route(matrix)
        assertEquals(3.gbps, routed.egress.getValue(InterfaceRef("b", "to-a")))
        assertEquals(3.gbps, routed.egress.getValue(edge("a")))
        assertFailsWith<IllegalArgumentException> { matrix.copy(ingressShares = mapOf(edge("b") to 1.0)) }
        assertFailsWith<IllegalArgumentException> { matrix.copy(transitRouters = emptySet()) }
    }
}

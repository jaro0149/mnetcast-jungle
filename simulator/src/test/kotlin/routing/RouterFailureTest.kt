package sk.open.mnetcast.jungle.simulator.routing

import sk.open.mnetcast.jungle.simulator.builder.networkState
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.runtime.TrafficDemand
import sk.open.mnetcast.jungle.simulator.runtime.UnicastTrafficMatrix
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class RouterFailureTest {
    // Shortest paths s -> x -> {a, b}; through rp the stream goes s -> rp -> {a, b}. Both x and rp can be RPs.
    private val topo =
        network(
            TestLink("s", "x", metric = 1),
            TestLink("x", "a", metric = 1),
            TestLink("x", "b", metric = 1),
            TestLink("s", "rp", metric = 5),
            TestLink("rp", "a", metric = 5),
            TestLink("rp", "b", metric = 5),
            rendezvousPoints = setOf("rp", "x"),
        )

    private fun state(): NetworkState =
        networkState(topo) {
            stream("tv") {
                group = "232.1.1.1"
                bandwidth = 10.mbps
                sourcePort = edge("s")
                receivers(edge("a"), edge("b"))
            }
            stream("radio") {
                group = "232.1.1.2"
                bandwidth = 1.mbps
                forward("s", "edge1", "to-x")
                forward("x", "to-s", "to-a")
                forward("a", "to-x", "edge1")
            }
        }

    @Test
    fun `a failed router is routed around and cannot be reached`() {
        val routing = Routing(topo, failedRouters = setOf("x"))
        assertEquals(10L, routing.distance("s", "a"))
        assertNull(routing.distance("x", "x"))
        assertFalse(routing.isReachable("s", "x"))
        assertTrue(routing.isDown(topo.links.single { it.id == "s-x" }))
        assertFalse(routing.isDown(topo.links.single { it.id == "s-rp" }))
        assertEquals(setOf(InterfaceRef("s", "to-rp"), InterfaceRef("rp", "to-a")), routing.spread("s", "a")!!.egress.keys)
        assertTrue(routing.adjacencies["x"].isNullOrEmpty())
        assertFailsWith<IllegalArgumentException> { Routing(topo, failedRouters = setOf("nope")) }

        // Background to or from the failed router is not sent.
        val matrix =
            UnicastTrafficMatrix(
                demands = listOf(TrafficDemand("x", "a", 1.gbps), TrafficDemand("s", "a", 2.gbps)),
                ingressShares = mapOf(edge("x") to 1.0, edge("s") to 1.0),
                egressShares = mapOf(edge("a") to 1.0),
            )
        val routed = routing.route(matrix)
        assertEquals(listOf("x"), routed.unroutable.map { it.from })
        assertEquals(2.gbps, routed.egress.getValue(InterfaceRef("rp", "to-a")))
    }

    @Test
    fun `streams are rebuilt around a failed router`() {
        val failed = MulticastControlPlane(Routing(topo, failedRouters = setOf("x"))).rebuildAll(state())
        val tv = failed.stream("tv")
        assertEquals(listOf("rp"), tv.replicationPoints)
        assertTrue(tv.forwarding.none { it.routerId == "x" })
        assertTrue(tv.unreachedReceivers(topo).isEmpty())

        // A receiver on the failed router stays in the intent and is reported as not reached.
        val onX =
            MulticastControlPlane(Routing(topo))
                .join(state(), "tv", edge("x"))
                .let { MulticastControlPlane(Routing(topo, failedRouters = setOf("x"))).rebuildAll(it) }
        assertEquals(setOf(edge("x")), onX.stream("tv").unreachedReceivers(topo))
    }

    @Test
    fun `a stream whose rendezvous point failed is re-mapped to a live candidate`() {
        val onX = MulticastControlPlane(Routing(topo)).moveRendezvousPoint(state(), "tv", "x")
        val withoutX = MulticastControlPlane(Routing(topo, failedRouters = setOf("x")))
        assertEquals(listOf("rp"), withoutX.rendezvousPointCandidates)
        assertEquals("rp", withoutX.fallbackRendezvousPoint(onX.stream("tv")))
        val remapped = withoutX.rebuildAll(onX).stream("tv")
        assertEquals("rp", remapped.intent!!.rendezvousPoint)
        assertEquals(listOf("rp"), remapped.replicationPoints)
        assertFailsWith<IllegalArgumentException> { withoutX.moveRendezvousPoint(onX, "tv", "x") }

        // With no live candidate left, the group falls back to its source tree.
        val none = MulticastControlPlane(Routing(topo, failedLinks = setOf("s-x"), failedRouters = setOf("x", "rp")))
        val sourceTree = none.rebuildAll(onX).stream("tv")
        assertNull(sourceTree.intent!!.rendezvousPoint)
        assertEquals(setOf(edge("a"), edge("b")), sourceTree.unreachedReceivers(topo), "a and b hang off x and rp only")
    }

    @Test
    fun `RPF validation finds forwarding the network would no longer use`() {
        val state = state()
        val healthy = MulticastControlPlane(Routing(topo))
        assertTrue(healthy.validateRpf(state).isEmpty())

        val withoutX = MulticastControlPlane(Routing(topo, failedRouters = setOf("x")))
        val stale = withoutX.validateRpf(state)
        val radio = stale.filter { it.streamId == "radio" }.associate { it.routerId to it.kind }
        assertEquals(
            mapOf(
                "s" to RpfMismatchKind.OUTGOING_DIFFERS,
                "x" to RpfMismatchKind.ROUTER_FAILED,
                "a" to RpfMismatchKind.UPSTREAM_DOWN,
                "rp" to RpfMismatchKind.MISSING_STATE,
            ),
            radio,
        )
        val missing = stale.single { it.streamId == "radio" && it.routerId == "rp" }
        assertEquals(setOf(InterfaceRef("a", "edge1")), missing.affectedReceivers)
        assertNull(missing.incoming)
        assertEquals("to-s", missing.expectedIncoming)
        val tv = stale.filter { it.streamId == "tv" }
        val tvAtX = tv.single { it.routerId == "x" }
        assertEquals(RpfMismatchKind.ROUTER_FAILED, tvAtX.kind)
        assertEquals(setOf(edge("a"), edge("b")), tvAtX.affectedReceivers)
        assertTrue(withoutX.validateRpf(withoutX.rebuildAll(state)).none { it.streamId == "tv" }, "rebuilding converges the intent streams")
    }

    @Test
    fun `RPF validation finds a stream accepted on the wrong interface`() {
        // Hand-built: the stream detours through rp although x is the shorter way.
        val state =
            networkState(topo) {
                stream("detour") {
                    group = "232.1.1.3"
                    bandwidth = 1.mbps
                    forward("s", "edge1", "to-rp")
                    forward("rp", "to-s", "to-a")
                    forward("a", "to-rp", "edge1")
                }
            }
        val kinds = MulticastControlPlane(Routing(topo)).validateRpf(state).associate { it.routerId to it.kind }
        assertEquals(
            mapOf(
                "s" to RpfMismatchKind.OUTGOING_DIFFERS,
                "x" to RpfMismatchKind.MISSING_STATE,
                "rp" to RpfMismatchKind.NOT_ON_TREE,
                "a" to RpfMismatchKind.WRONG_INTERFACE,
            ),
            kinds,
        )

        // A stream whose source cannot be told is skipped.
        val loop =
            networkState(topo, validate = false) {
                stream("loop") {
                    group = "232.1.1.4"
                    bandwidth = 1.mbps
                    forward("x", "to-a", "to-s")
                    forward("s", "to-x", "to-rp")
                }
            }
        assertTrue(MulticastControlPlane(Routing(topo)).validateRpf(loop).isEmpty())
    }
}

package sk.open.mnetcast.jungle.simulator.routing

import sk.open.mnetcast.jungle.simulator.builder.networkState
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.runtime.MulticastControlState
import sk.open.mnetcast.jungle.simulator.runtime.MulticastPolicy
import sk.open.mnetcast.jungle.simulator.runtime.MulticastRouteKind
import sk.open.mnetcast.jungle.simulator.runtime.RpfOverride
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotEquals
import kotlin.test.assertSame
import kotlin.test.assertTrue

/** Static RPF routes and SPT switchover thresholds. */
class ControlLeversTest {
    private val flow = FlowKey(source = "10.0.0.1", group = "232.1.1.1")

    // s - x - {a, b}, and a costly s - y - b: b reaches s through x.
    private val detour =
        network(TestLink("s", "x"), TestLink("s", "y"), TestLink("x", "a"), TestLink("x", "b"), TestLink("y", "b", metric = 1000))
    private val receivers = listOf(edge("a"), edge("b"))

    private fun tree(policy: MulticastPolicy) = MulticastTreeBuilder(Routing(detour), policy).sourceTree(edge("s"), receivers, flow)

    @Test
    fun `a static RPF route moves the branch point without touching unicast`() {
        val plain = tree(MulticastPolicy.NONE)
        assertEquals(listOf("x"), plain.replicationPoints)

        val overridden = tree(MulticastPolicy(listOf(RpfOverride("b", upstream = "s", neighbor = "y"))))
        assertEquals(listOf("s"), overridden.replicationPoints)
        assertEquals("to-y", overridden.entryAt("b")!!.incoming)
        assertEquals(setOf("to-a"), overridden.entryAt("x")!!.outgoing)
        assertEquals("x", Routing(detour).nextHop("b", "s")!!.neighbor, "unicast still goes through x")

        // An override for another upstream does nothing here.
        assertEquals(plain, tree(MulticastPolicy(listOf(RpfOverride("b", upstream = "x", neighbor = "y")))))
        // Without a working link to its neighbor the static route is ignored.
        val broken = MulticastTreeBuilder(Routing(detour, failedLinks = setOf("y-b")), MulticastPolicy(listOf(RpfOverride("b", "s", "y"))))
        assertEquals(plain.entries, broken.sourceTree(edge("s"), receivers, flow).entries)
    }

    @Test
    fun `an RPF loop leaves the receivers behind it unreached`() {
        // x looks for s through b, and b through x.
        val looped = tree(MulticastPolicy(listOf(RpfOverride("x", upstream = "s", neighbor = "b"))))
        assertEquals(receivers.toSet(), looped.unreachable)
        assertTrue(looped.entries.isEmpty())

        // With b's detour through y the loop opens: the stream runs s - y - b - x - a, a chain without a branch point.
        val chained = tree(MulticastPolicy(listOf(RpfOverride("x", "s", "b"), RpfOverride("b", "s", "y"))))
        assertEquals(receivers.toSet(), chained.receivers)
        assertEquals("to-b", chained.entryAt("x")!!.incoming)
        assertEquals(setOf("edge0", "to-x"), chained.entryAt("b")!!.outgoing)
        assertEquals(listOf("b"), chained.replicationPoints)
    }

    @Test
    fun `the control plane keeps the policy in the state and rebuilds only the streams it changes`() {
        val state =
            networkState(detour) {
                listOf("tv-1" to "232.1.1.1", "tv-2" to "232.1.1.2").forEach { (id, g) ->
                    stream(id) {
                        group = g
                        bandwidth = 8.mbps
                        sourcePort = if (id == "tv-1") edge("s") else edge("a")
                        receivers(if (id == "tv-1") receivers else listOf(edge("s", 1)))
                    }
                }
            }
        val control = MulticastControlPlane(Routing(detour))
        val moved = control.setRpfOverride(state, RpfOverride("b", "s", "y"))
        assertEquals(listOf("s"), moved.stream("tv-1").replicationPoints)
        assertSame(state.stream("tv-2"), moved.stream("tv-2"), "tv-2 comes from a, not s")
        assertEquals(listOf(RpfOverride("b", "s", "y")), moved.multicastPolicy.rpfOverrides)
        assertTrue(control.validateRpf(moved).isEmpty(), "validation uses the state's policy")
        // Later actions keep using it.
        assertEquals(
            "to-y",
            control
                .leave(moved, "tv-1", edge("a"))
                .stream("tv-1")
                .forwarding
                .single { it.routerId == "b" }
                .incoming,
        )

        val back = control.removeRpfOverride(moved, "b", "s")
        assertEquals(state.streams, back.streams)
        assertFailsWith<IllegalArgumentException> { control.setRpfOverride(state, RpfOverride("a", "s", "y")) }
        assertFailsWith<IllegalArgumentException> { MulticastPolicy(listOf(RpfOverride("b", "s", "y"), RpfOverride("b", "s", "x"))) }
        assertFailsWith<IllegalArgumentException> { RpfOverride("b", "b", "x") }
    }

    // Source s and last-hop routers l1, l2 are fully meshed with the rendezvous point p: the shared tree detours
    // through p, the shortest-path tree goes straight from s.
    private val mesh =
        network(
            TestLink("s", "l1"),
            TestLink("s", "l2"),
            TestLink("s", "p"),
            TestLink("p", "l1"),
            TestLink("p", "l2"),
            rendezvousPoints = setOf("p"),
        )
    private val lastHops = listOf(edge("l1"), edge("l2"))

    @Test
    fun `last-hop routers above their SPT threshold switch to the shortest-path tree`() {
        val builder = MulticastTreeBuilder(Routing(mesh))
        val shared = builder.sharedTree(edge("s"), "p", lastHops, flow)
        assertEquals(listOf("p"), shared.replicationPoints)

        val hybrid = builder.sharedTree(edge("s"), "p", lastHops, flow, sptRouters = setOf("l1"))
        assertEquals(setOf("to-p", "to-l1"), hybrid.entryAt("s")!!.outgoing)
        assertEquals("to-s", hybrid.entryAt("l1")!!.incoming)
        assertEquals(MulticastRouteKind.SOURCE_SPECIFIC, hybrid.entryAt("l1")!!.kind)
        assertEquals(setOf("to-l2"), hybrid.entryAt("p")!!.outgoing)
        assertEquals(MulticastRouteKind.SHARED, hybrid.entryAt("l2")!!.kind)
        // l1 keeps its (*,G) join, and p its join state for both last hops: PIM keeps the shared tree for new sources.
        assertTrue(MulticastControlState("l1", MulticastRouteKind.SHARED, setOf("edge0")) in hybrid.controlState)
        assertTrue(MulticastControlState("p", MulticastRouteKind.SHARED, setOf("to-l1", "to-l2")) in hybrid.controlState)

        // When every last hop switches, the branch through the RP is pruned: the shortest-path tree remains.
        val switched = builder.sharedTree(edge("s"), "p", lastHops, flow, sptRouters = setOf("l1", "l2"))
        assertEquals(builder.sourceTree(edge("s"), lastHops, flow).entries, switched.entries)
    }

    @Test
    fun `SPT thresholds compare with the stream's bandwidth`() {
        val state =
            networkState(mesh) {
                stream("tv") {
                    group = "232.1.1.1"
                    bandwidth = 8.mbps
                    sourcePort = edge("s")
                    receivers(lastHops)
                    rendezvousPoint = "p"
                }
            }
        val control = MulticastControlPlane(Routing(mesh))
        assertEquals(state.streams, control.setSptThreshold(state, "l1", 10.mbps).streams, "8 Mbps stays below 10 Mbps")
        val switched = control.setSptThreshold(state, "l1", Bandwidth.ZERO)
        assertEquals(
            "to-s",
            switched
                .stream("tv")
                .forwarding
                .single { it.routerId == "l1" }
                .incoming,
        )
        assertNotEquals(state.stream("tv").replicationPoints, switched.stream("tv").replicationPoints)
        assertEquals(state.streams, control.setSptThreshold(switched, "l1", null).streams)
        assertTrue(control.validateRpf(switched).isEmpty())
        assertFailsWith<IllegalArgumentException> { MulticastPolicy(sptThresholds = mapOf("l1" to Bandwidth(-1))) }

        // A policy given to the builder applies to trees computed from intents.
        val built =
            networkState(mesh) {
                multicastPolicy = MulticastPolicy(sptThresholds = mapOf("l1" to Bandwidth.ZERO))
                stream("tv") {
                    group = "232.1.1.1"
                    bandwidth = 8.mbps
                    sourcePort = edge("s")
                    receivers(lastHops)
                    rendezvousPoint = "p"
                }
            }
        assertEquals(switched.streams, built.streams)
        assertEquals(
            InterfaceRef("l1", "to-s"),
            built
                .stream("tv")
                .forwarding
                .single { it.routerId == "l1" }
                .incomingRef,
        )
    }
}

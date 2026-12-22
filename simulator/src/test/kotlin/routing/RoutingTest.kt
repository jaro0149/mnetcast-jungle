package sk.open.mnetcast.jungle.simulator.routing

import sk.open.mnetcast.jungle.simulator.builder.topology
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.Link
import sk.open.mnetcast.jungle.simulator.settings.EcmpTieBreak
import sk.open.mnetcast.jungle.simulator.units.bps
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.tbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

class RoutingTest {
    @Test
    fun `automatic metric divides the reference bandwidth by the capacity`() {
        assertEquals(100, Link.autoMetric(10.gbps))
        assertEquals(1000, Link.autoMetric(1.gbps))
        assertEquals(50, Link.autoMetric(20.gbps))
        assertEquals(1, Link.autoMetric(2.tbps))
        assertEquals(Link.MAX_METRIC, Link.autoMetric(1.bps))
        assertEquals(10, Link.autoMetric(10.gbps, reference = 100.gbps))
        assertFailsWith<IllegalArgumentException> { Link.autoMetric(0.gbps) }
    }

    @Test
    fun `link metrics are validated and resolved per direction`() {
        val a = InterfaceRef("a", "x")
        val b = InterfaceRef("b", "x")
        assertFailsWith<IllegalArgumentException> { Link("l", a, b, metric = 0) }
        assertFailsWith<IllegalArgumentException> { Link("l", a, b, reverseMetric = Link.MAX_METRIC + 1) }
        val link = Link("l", a, b, metric = 7, reverseMetric = 9)
        assertEquals(7, link.configuredMetricFrom("a"))
        assertEquals(9, link.configuredMetricFrom("b"))
        assertEquals(7, Link("l", a, b, metric = 7).configuredMetricFrom("b"))
        assertEquals(b, link.endOn("b"))
        assertFailsWith<IllegalArgumentException> { link.endOn("c") }

        val topo = network(TestLink("a", "b", metric = 7, reverseMetric = 9), TestLink("b", "c"))
        assertEquals(7, topo.metricOf(topo.links[0], "a"))
        assertEquals(9, topo.metricOf(topo.links[0], "b"))
        assertEquals(100, topo.metricOf(topo.links[1], "c"))
    }

    @Test
    fun `bundle is one adjacency whose automatic cost follows its working capacity`() {
        val topo = bundledPair()
        val bundle = topo.bundles.single()
        assertEquals(50, topo.metricOf(bundle, "a"))
        assertEquals(50, topo.metricOf(bundle.members[1], "b"))

        val routing = Routing(topo)
        val adjacency = routing.adjacencies.getValue("a").single()
        assertEquals(50, adjacency.cost)
        assertEquals(2, adjacency.links.size)
        assertEquals("ab", adjacency.bundle)

        val members = (1..40).map { adjacency.linkFor(FlowKey("10.0.0.1", "232.0.0.$it")).id }.toSet()
        assertEquals(setOf("m1", "m2"), members, "flows spread over both members")
        assertEquals("m1", adjacency.linkFor(null).id)

        val degraded = Routing(topo, failedLinks = setOf("m1")).adjacencies.getValue("a").single()
        assertEquals(100, degraded.cost)
        assertEquals(listOf("m2"), degraded.links.map { it.id })
        assertNull(Routing(topo, failedLinks = setOf("m1", "m2")).distance("a", "b"))
    }

    @Test
    fun `bundle members must agree on metrics`() {
        assertFailsWith<IllegalArgumentException> {
            topology("t") {
                router("a") { slot(0) { ports(2) } }
                router("b") { slot(0) { ports(2) } }
                bundle("a", "b") {
                    metric = 5
                    member("eth0/0", "eth0/0")
                    member("eth0/1", "eth0/1") { metric = 6 }
                }
            }
        }
        val topo =
            topology("t") {
                router("a") { slot(0) { ports(2) } }
                router("b") { slot(0) { ports(2) } }
                bundle("a", "b") {
                    metric = 5
                    reverseMetric = 8
                    members("eth0/0" to "eth0/0", "eth0/1" to "eth0/1")
                }
            }
        val routing = Routing(topo)
        assertEquals(5L, routing.distance("a", "b"))
        assertEquals(8L, routing.distance("b", "a"))
    }

    @Test
    fun `shortest path prefers cheaper links over fewer hops`() {
        val topo =
            network(
                TestLink("a", "b", metric = 1),
                TestLink("b", "c", metric = 1),
                TestLink("a", "d", metric = 10),
                TestLink("d", "c", metric = 10),
                TestLink("a", "c", metric = 5),
            )
        val routing = Routing(topo)
        assertEquals(2L, routing.distance("a", "c"))
        assertEquals(0L, routing.distance("a", "a"))
        assertEquals(listOf("b", "c"), routing.path("a", "c")!!.map { it.neighbor })
        assertEquals(listOf("b", "a"), routing.path("c", "a")!!.map { it.neighbor })
        assertEquals(emptyList(), routing.path("a", "a"))
        assertNull(routing.nextHop("a", "a"))

        val hop = routing.nextHop("a", "c")!!
        assertEquals(InterfaceRef("a", "to-b"), hop.local)
        assertEquals(InterfaceRef("b", "to-a"), hop.remote)
        assertEquals(1, hop.cost)
        assertEquals(hop, routing.rpf("a", "c", FlowKey(null, "239.1.1.1")))
        assertFailsWith<NoSuchElementException> { routing.distance("a", "nope") }
    }

    @Test
    fun `asymmetric metrics give different paths per direction`() {
        val topo =
            network(
                TestLink("x", "y", metric = 1, reverseMetric = 50),
                TestLink("x", "z", metric = 5),
                TestLink("z", "y", metric = 5),
            )
        val routing = Routing(topo)
        assertEquals(1L, routing.distance("x", "y"))
        assertEquals(10L, routing.distance("y", "x"))
        assertEquals(listOf("z", "x"), routing.path("y", "x")!!.map { it.neighbor })
    }

    @Test
    fun `equal cost next hops are chosen by highest neighbor id or by flow hash`() {
        // "l" sorts after "h", so it is the highest neighbor.
        val topo = diamond()
        val highest = Routing(topo)
        assertEquals(listOf("h", "l"), highest.equalCostNextHops("s", "t").map { it.to }.sorted())
        val flows = (1..40).map { FlowKey("10.0.0.1", "232.0.0.$it") }
        assertEquals(setOf("l"), flows.map { highest.nextHop("s", "t", it)!!.neighbor }.toSet())

        val hashed = Routing(topo, tieBreak = EcmpTieBreak.FLOW_HASH)
        assertEquals(setOf("h", "l"), flows.map { hashed.nextHop("s", "t", it)!!.neighbor }.toSet())
        flows.forEach { assertEquals(hashed.nextHop("s", "t", it), hashed.nextHop("s", "t", it)) }
        assertEquals("l", hashed.nextHop("s", "t")!!.neighbor)
        assertEquals(FlowKey("10.0.0.1", "232.0.0.1").hash, FlowKey("10.0.0.1", "232.0.0.1").hash)
    }

    @Test
    fun `failed links reroute or disconnect`() {
        val topo = diamond()
        assertFailsWith<IllegalArgumentException> { Routing(topo, failedLinks = setOf("nope")) }
        val rerouted = Routing(topo, failedLinks = setOf("s-l"))
        assertEquals(listOf("h", "t"), rerouted.path("s", "t")!!.map { it.neighbor })
        val cut = Routing(topo, failedLinks = setOf("s-h", "s-l"))
        assertNull(cut.distance("s", "t"))
        assertNull(cut.path("s", "t"))
        assertTrue(cut.equalCostNextHops("s", "t").isEmpty())
        assertTrue(cut.isReachable("t", "h"))
    }

    private fun diamond() =
        network(
            TestLink("s", "l"),
            TestLink("s", "h"),
            TestLink("l", "t"),
            TestLink("h", "t"),
        )

    private fun bundledPair() =
        topology("t") {
            router("a") { slot(0) { ports(2) } }
            router("b") { slot(0) { ports(2) } }
            bundle("a", "b", id = "ab") {
                member("eth0/0", "eth0/0") { id = "m1" }
                member("eth0/1", "eth0/1") { id = "m2" }
            }
        }
}

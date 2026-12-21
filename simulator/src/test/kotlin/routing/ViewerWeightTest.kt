package sk.open.mnetcast.jungle.simulator.routing

import sk.open.mnetcast.jungle.simulator.builder.networkState
import sk.open.mnetcast.jungle.simulator.builder.topology
import sk.open.mnetcast.jungle.simulator.model.NetworkInterface
import sk.open.mnetcast.jungle.simulator.runtime.MulticastIntent
import sk.open.mnetcast.jungle.simulator.runtime.endToEndDelay
import sk.open.mnetcast.jungle.simulator.runtime.networkSummary
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class ViewerWeightTest {
    private val topo = network(TestLink("s", "x"), TestLink("x", "a"), TestLink("x", "b"))

    private val state =
        networkState(topo) {
            stream("tv") {
                group = "232.1.1.1"
                bandwidth = 5.mbps
                sourcePort = edge("s")
                receiver(edge("a"), 40)
                receivers(edge("b"))
            }
        }

    @Test
    fun `receivers carry their viewers into the quality and the summary`() {
        val intent = state.stream("tv").intent!!
        assertEquals(mapOf(edge("a") to 40), intent.viewers)
        assertEquals(40, intent.viewersAt(edge("a")))
        assertEquals(1, intent.viewersAt(edge("b")))
        assertEquals(0, intent.viewersAt(edge("x")))
        assertEquals(41, intent.totalViewers)

        val healthy = state.endToEndDelay(topo, "tv")
        assertEquals(mapOf(edge("a") to 40, edge("b") to 1), healthy.quality.associate { it.receiver to it.viewers })
        assertEquals(41, healthy.viewers)
        assertEquals(0.0, healthy.lostViewers)

        // b is cut off: one viewer of 41 is lost.
        val failed = MulticastControlPlane(Routing(topo, failedLinks = setOf("x-b"))).rebuildAll(state)
        val report = failed.endToEndDelay(topo, "tv")
        assertEquals(1.0, report.lostViewers)
        assertEquals(1, report.viewersOverBudget)
        val summary = failed.networkSummary(topo)
        assertEquals(41L, summary.viewers)
        assertEquals(1.0 / 41, summary.viewerLossRate, 1e-12)
        assertEquals(1L, summary.viewersOverBudget)
    }

    @Test
    fun `joins and leaves keep the viewers consistent`() {
        val control = MulticastControlPlane(Routing(topo))
        val joined = control.join(state, "tv", edge("x"), viewers = 7)
        assertEquals(7, joined.stream("tv").intent!!.viewersAt(edge("x")))
        val left = control.leave(joined, "tv", edge("a"))
        assertEquals(mapOf(edge("x") to 7), left.stream("tv").intent!!.viewers)
        assertEquals(
            emptyMap(),
            left
                .stream("tv")
                .intent!!
                .join(edge("x"))
                .viewers,
            "one viewer is the default",
        )

        assertFailsWith<IllegalArgumentException> { MulticastIntent(edge("s"), setOf(edge("a")), viewers = mapOf(edge("b") to 2)) }
        assertFailsWith<IllegalArgumentException> { MulticastIntent(edge("s"), setOf(edge("a")), viewers = mapOf(edge("a") to 0)) }
        assertFailsWith<IllegalArgumentException> { NetworkInterface("eth0", 0, 0, subscribers = -1) }
        val site = topology("t") { router("r") { slot(0) { port(name = "edge0") { subscribers = 250 } } } }
        assertEquals(250, site.router("r").interfaceOrNull("edge0")!!.subscribers)
    }
}

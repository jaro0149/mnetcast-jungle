package sk.open.mnetcast.jungle.simulator.env

import sk.open.mnetcast.jungle.simulator.builder.networkState
import sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane
import sk.open.mnetcast.jungle.simulator.routing.Routing
import sk.open.mnetcast.jungle.simulator.routing.TestLink
import sk.open.mnetcast.jungle.simulator.routing.edge
import sk.open.mnetcast.jungle.simulator.routing.network
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.runtime.RpfOverride
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class ReconfigurationTest {
    // Shortest paths s -> x -> {a, b}; through rp the stream goes s -> rp -> {a, b}.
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
    private val control = MulticastControlPlane(Routing(topo))

    private val state: NetworkState =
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
                sourcePort = edge("a")
                receivers(edge("b"))
            }
        }

    @Test
    fun `no change costs nothing`() {
        assertEquals(Reconfiguration.NONE, Reconfiguration.between(state, state))
        assertEquals(Reconfiguration.NONE, Reconfiguration.between(state, state.copy()))
        assertTrue(Reconfiguration.NONE.isEmpty)
    }

    @Test
    fun `moving the rendezvous point counts the routers that re-joined or pruned`() {
        val moved = control.moveRendezvousPoint(state, "tv", "rp")
        val r = Reconfiguration.between(state, moved)
        assertEquals(setOf("tv"), r.changedStreams)
        // x leaves the tree, rp joins it, s sends elsewhere, a and b receive on another interface.
        assertEquals(setOf("s", "x", "rp", "a", "b"), r.routers)
        assertEquals(1, r.addedEntries)
        assertEquals(1, r.removedEntries)
        assertEquals(3, r.modifiedEntries)
        assertEquals(5, r.changedEntries)
        assertTrue(r.configuredRouters.isEmpty())

        // The way back costs the same.
        val back = Reconfiguration.between(moved, control.useSourceTree(moved, "tv"))
        assertEquals(r.routers, back.routers)
        assertEquals(r.changedEntries, back.changedEntries)
    }

    @Test
    fun `configuration changes count the configured routers`() {
        val mofrr = control.setMofrr(state, "a", true)
        val r = Reconfiguration.between(state, mofrr)
        assertEquals(setOf("a"), r.configuredRouters)
        assertTrue("a" in r.routers)

        val overridden = control.setRpfOverride(state, RpfOverride("b", upstream = "s", neighbor = "rp"))
        val o = Reconfiguration.between(state, overridden)
        assertEquals(setOf("b"), o.configuredRouters)
        assertEquals(setOf("tv"), o.changedStreams, "b now takes tv from rp")
        assertTrue(o.routers.containsAll(setOf("b", "rp")))
    }

    @Test
    fun `streams that appear or go away count all their entries`() {
        val without = state.copy(streams = state.streams.filter { it.id == "tv" })
        val r = Reconfiguration.between(state, without)
        assertEquals(setOf("radio"), r.changedStreams)
        assertEquals(state.stream("radio").forwarding.size, r.removedEntries)
        assertEquals(state.stream("radio").forwarding.size, Reconfiguration.between(without, state).addedEntries)
    }
}

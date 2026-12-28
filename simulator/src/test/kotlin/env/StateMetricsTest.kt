package sk.open.mnetcast.jungle.simulator.env

import sk.open.mnetcast.jungle.simulator.builder.networkState
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.routing.Routing
import sk.open.mnetcast.jungle.simulator.routing.TestLink
import sk.open.mnetcast.jungle.simulator.routing.edge
import sk.open.mnetcast.jungle.simulator.routing.network
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.test.Test
import kotlin.test.assertEquals

class StateMetricsTest {
    private val topology = network(TestLink("s", "x"), TestLink("x", "b"))
    private val routing = Routing(topology)

    private fun linkLoss(ingressBackground: Boolean): Map<InterfaceRef, Double> {
        val state =
            networkState(topology) {
                stream("tv") {
                    group = "232.1.1.1"
                    bandwidth = 100.mbps
                    sourcePort = edge("s")
                    receivers(edge("b", 0), edge("b", 1))
                }
                if (ingressBackground) interfaceLoad("x", "to-s") { ingressBackgroundTraffic = 12.gbps }
            }
        return StateMetrics(state, routing).linkLoss
    }

    @Test
    fun `a link without overload loses nothing`() {
        assertEquals(emptyMap(), linkLoss(ingressBackground = false))
    }

    @Test
    fun `loss at the receiving port counts for the direction that sends into it`() {
        val loss = linkLoss(ingressBackground = true)
        assertEquals(setOf(InterfaceRef("s", "to-x")), loss.keys)
        assertEquals(1 - 10.0 / 12.1, loss.values.single(), 1e-6)
    }
}

package sk.open.mnetcast.jungle.simulator.routing

import sk.open.mnetcast.jungle.simulator.builder.networkState
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.runtime.FindingCode
import sk.open.mnetcast.jungle.simulator.runtime.MulticastRoute
import sk.open.mnetcast.jungle.simulator.runtime.MulticastRouteKind.SHARED
import sk.open.mnetcast.jungle.simulator.runtime.MulticastRouteKind.SOURCE_SPECIFIC
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.runtime.endToEndDelay
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class MulticastRouteTableTest {
    // Two sources s1, s2 send to rp; the shared tree runs rp -> x -> {a, b}.
    private val topo =
        network(
            TestLink("s1", "rp"),
            TestLink("s2", "rp"),
            TestLink("rp", "x"),
            TestLink("x", "a"),
            TestLink("x", "b"),
            rendezvousPoints = setOf("rp"),
        )

    private fun state(topology: Topology = topo): NetworkState =
        networkState(topology) {
            stream("cam1") {
                group = "239.1.1.1"
                source = "10.0.0.1"
                bandwidth = 5.mbps
                sourcePort = edge("s1")
                rendezvousPoint = "rp"
                receivers(edge("a"), edge("b"))
            }
            stream("cam2") {
                group = "239.1.1.1"
                source = "10.0.0.2"
                bandwidth = 5.mbps
                sourcePort = edge("s2")
                rendezvousPoint = "rp"
                receivers(edge("a"), edge("b", 1))
            }
            stream("tv") {
                group = "232.1.1.1"
                source = "10.0.0.1"
                bandwidth = 5.mbps
                sourcePort = edge("s1")
                receivers(edge("a"))
            }
        }

    @Test
    fun `shared tree routers hold one shared entry per group, source branches one (S,G) per source`() {
        val state = state()
        assertEquals(
            listOf(
                MulticastRoute(SHARED, "239.1.1.1", null, setOf("to-a", "to-b"), listOf("cam1", "cam2")),
                MulticastRoute(SOURCE_SPECIFIC, "232.1.1.1", "10.0.0.1", setOf("to-a"), listOf("tv")),
            ),
            state.multicastRouteTable("x"),
        )
        assertEquals(2, state.multicastRoutes("x"))
        assertEquals(3, state.outgoingInterfaceEntries("x"))
        // Outgoing lists of one (*,G) are merged.
        assertEquals(
            listOf(MulticastRoute(SHARED, "239.1.1.1", null, setOf("edge0", "edge1"), listOf("cam1", "cam2"))),
            state.multicastRouteTable("b"),
        )

        // The RP holds the group's (*,G) and one (S,G) per registered source; the sources' routers only their (S,G).
        assertEquals(
            listOf(
                MulticastRoute(SHARED, "239.1.1.1", null, setOf("to-x"), listOf("cam1", "cam2")),
                MulticastRoute(SOURCE_SPECIFIC, "239.1.1.1", "10.0.0.1", setOf("to-x"), listOf("cam1")),
                MulticastRoute(SOURCE_SPECIFIC, "239.1.1.1", "10.0.0.2", setOf("to-x"), listOf("cam2")),
                MulticastRoute(SOURCE_SPECIFIC, "232.1.1.1", "10.0.0.1", setOf("to-x"), listOf("tv")),
            ),
            state.multicastRouteTable("rp"),
        )
        assertEquals(
            listOf(SOURCE_SPECIFIC to "239.1.1.1", SOURCE_SPECIFIC to "232.1.1.1"),
            state.multicastRouteTable("s1").map { it.kind to it.group },
        )
        assertEquals(
            state
                .stream("cam1")
                .forwarding
                .filter { it.kind == SHARED }
                .map { it.routerId },
            listOf("x", "a", "b"),
        )
    }

    @Test
    fun `streams sharing a shared-tree entry fit where another group does not`() {
        val small =
            topo.copy(
                routers =
                    topo.routers.map {
                        if (it.id != "x") {
                            it
                        } else {
                            it.copy(hardware = it.hardware.copy(replication = it.hardware.replication.copy(maxRoutes = 1)))
                        }
                    },
            )
        val state = state(small)
        assertEquals(listOf("x"), state.multicastStateOverflows(small))
        assertTrue(listOf("cam1", "cam2").all { id -> state.endToEndDelay(small, id).quality.all { it.lossRate == 0.0 } })
        val tv = state.endToEndDelay(small, "tv")
        assertTrue(tv.quality.all { it.lossRate == 1.0 })
        assertTrue(tv.findings.any { it.code == FindingCode.STATE_TABLE_FULL && it.message.contains("2 of 1 routes") })
    }

    @Test
    fun `routers keep the shared-tree joins and (S,G,rpt) prunes of PIM, also off the tree`() {
        // b's join reaches rp along the source branch through a; a forwards to b from its (S,G) entry.
        val symmetric = network(TestLink("s", "a"), TestLink("a", "rp"), TestLink("a", "b"), rendezvousPoints = setOf("rp"))
        val onBranch =
            networkState(symmetric) {
                stream("tv") {
                    group = "239.1.1.1"
                    source = "10.0.0.1"
                    bandwidth = 5.mbps
                    sourcePort = edge("s")
                    rendezvousPoint = "rp"
                    receivers(edge("b"), edge("rp"))
                }
            }
        assertEquals(
            listOf(
                MulticastRoute(SOURCE_SPECIFIC, "239.1.1.1", "10.0.0.1", setOf("to-rp", "to-b"), listOf("tv")),
                MulticastRoute(SHARED, "239.1.1.1", null, setOf("to-b"), listOf("tv")),
            ),
            onBranch.multicastRouteTable("a"),
        )
        assertEquals(setOf("edge0", "to-a"), onBranch.multicastRouteTable("rp").single { it.kind == SHARED }.outgoing)

        // a reaches rp via c, but rp reaches s via a: c keeps a's (*,G) join and an (S,G,rpt) prune without forwarding.
        val asymmetric =
            network(
                TestLink("s", "a", metric = 1),
                TestLink("a", "rp", metric = 10, reverseMetric = 1),
                TestLink("a", "c", metric = 1),
                TestLink("c", "rp", metric = 1),
                rendezvousPoints = setOf("rp"),
            )
        val offTree =
            networkState(asymmetric) {
                stream("tv") {
                    group = "239.1.1.1"
                    source = "10.0.0.1"
                    bandwidth = 5.mbps
                    sourcePort = edge("s")
                    rendezvousPoint = "rp"
                    receivers(edge("a"), edge("rp"))
                }
            }
        assertEquals(null, offTree.stream("tv").entryAt("c"))
        assertEquals(
            listOf(
                MulticastRoute(SHARED, "239.1.1.1", null, setOf("to-a"), listOf("tv")),
                MulticastRoute(SOURCE_SPECIFIC, "239.1.1.1", "10.0.0.1", emptySet(), listOf("tv")),
            ),
            offTree.multicastRouteTable("c"),
        )
        assertEquals(setOf("edge0", "to-c"), offTree.multicastRouteTable("rp").single { it.kind == SHARED }.outgoing)
        assertEquals(listOf("tv"), offTree.streamsWithStateAt("c").map { it.id })
    }
}

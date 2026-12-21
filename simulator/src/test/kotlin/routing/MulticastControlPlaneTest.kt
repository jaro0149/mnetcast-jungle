package sk.open.mnetcast.jungle.simulator.routing

import sk.open.mnetcast.jungle.simulator.builder.networkState
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.runtime.FindingCode
import sk.open.mnetcast.jungle.simulator.runtime.MulticastIntent
import sk.open.mnetcast.jungle.simulator.runtime.MulticastStream
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.runtime.endToEndDelay
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

class MulticastControlPlaneTest {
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

    private fun state(): NetworkState =
        networkState(topo) {
            stream("tv") {
                group = "232.1.1.1"
                source = "10.0.0.1"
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
            interfaceLoad("x", "to-a") { backgroundTraffic = 1.gbps }
        }

    @Test
    fun `streams with an intent are routed on the shortest-path tree`() {
        val state = state()
        val tv = state.stream("tv")
        assertEquals(MulticastIntent(edge("s"), setOf(edge("a"), edge("b"))), tv.intent)
        assertEquals(control.treeOf(tv).entries, tv.forwarding)
        assertEquals(listOf("x"), tv.replicationPoints)
        assertEquals(setOf(edge("a"), edge("b")), tv.receiverPorts(topo))
        assertTrue(tv.unreachedReceivers(topo).isEmpty())
        assertNull(state.stream("radio").intent)
        assertTrue(state.stream("radio").unreachedReceivers(topo).isEmpty())
        assertTrue(state.endToEndDelay(topo, "tv").findings.none { it.message.contains("not reached") })
    }

    @Test
    fun `moving the rendezvous point moves the replication point and can be undone`() {
        val state = state()
        val moved = control.moveRendezvousPoint(state, "tv", "rp")
        val tv = moved.stream("tv")
        assertEquals("rp", tv.intent!!.rendezvousPoint)
        assertTrue(tv.intent.usesSharedTree)
        assertEquals(listOf("rp"), tv.replicationPoints)
        assertEquals(setOf(edge("a"), edge("b")), tv.receiverPorts(topo))
        moved.validateAgainst(topo)
        assertEquals(state.stream("radio"), moved.stream("radio"))
        assertEquals(state.interfaceLoads, moved.interfaceLoads)
        assertEquals(state.stream("tv"), state.stream("tv"), "the original state is unchanged")

        val back = control.useSourceTree(moved, "tv")
        assertEquals(state, back)
    }

    @Test
    fun `joins and leaves change the receivers and the tree`() {
        val state = state()
        val left = control.leave(state, "tv", edge("b"))
        assertEquals(setOf(edge("a")), left.stream("tv").receiverPorts(topo))
        assertTrue(left.stream("tv").replicationPoints.isEmpty())

        val joined = control.join(left, "tv", edge("x", 1))
        assertEquals(setOf(edge("a"), edge("x", 1)), joined.stream("tv").receiverPorts(topo))
        assertEquals(listOf("x"), joined.stream("tv").replicationPoints)

        val applied = control.apply(state, "tv", MulticastIntent(edge("a"), setOf(edge("b")), rendezvousPoint = "x"))
        assertEquals(
            edge("a"),
            applied
                .stream("tv")
                .forwarding
                .single { it.routerId == "a" }
                .incomingRef,
        )
        applied.validateAgainst(topo)
    }

    @Test
    fun `rebuilding after failures keeps unreachable receivers in the intent and reports them`() {
        val state = control.moveRendezvousPoint(state(), "tv", "rp")
        val failed = MulticastControlPlane(Routing(topo, failedLinks = setOf("x-b", "rp-b"))).rebuildAll(state)
        val tv = failed.stream("tv")
        assertEquals(setOf(edge("a"), edge("b")), tv.intent!!.receivers)
        assertEquals(setOf(edge("b")), tv.unreachedReceivers(topo))
        assertEquals(state.stream("radio"), failed.stream("radio"), "streams without an intent are kept")
        failed.validateAgainst(topo)
        val findings = failed.endToEndDelay(topo, "tv").findings
        assertTrue(findings.any { it.at == edge("b") && it.message.contains("not reached") })
        val unreached = failed.endToEndDelay(topo, "tv").quality.single { it.receiver == edge("b") }
        assertTrue(!unreached.reached && unreached.lossRate == 1.0)
        assertEquals(FindingCode.RECEIVER_UNREACHED, findings.single { it.at == edge("b") }.code)

        assertEquals(state, control.rebuildAll(failed), "repair restores the tree")
        assertEquals(state, control.rebuild(failed, "tv"))
    }

    @Test
    fun `actions need a stream with an intent of this topology`() {
        val state = state()
        assertFailsWith<IllegalArgumentException> { control.moveRendezvousPoint(state, "radio", "rp") }
        assertEquals(listOf("x", "rp"), control.rendezvousPointCandidates)
        val refused = assertFailsWith<IllegalArgumentException> { control.moveRendezvousPoint(state, "tv", "a") }
        assertTrue(refused.message!!.contains("not a rendezvous point candidate"))
        assertFailsWith<IllegalArgumentException> { control.treeOf(state.stream("radio")) }
        assertFailsWith<NoSuchElementException> { control.join(state, "missing", edge("a")) }
        assertFailsWith<NoSuchElementException> { state.stream("missing") }
        assertFailsWith<IllegalArgumentException> { control.rebuildAll(state.copy(topologyName = "other")) }
        assertFailsWith<IllegalArgumentException> { MulticastIntent(edge("s"), setOf(edge("s"))) }
        assertFailsWith<IllegalArgumentException> { MulticastIntent(edge("s"), rendezvousPoint = " ") }
        assertEquals(setOf(edge("a")), MulticastIntent(edge("s")).join(edge("a")).leave(edge("b")).receivers)
    }

    @Test
    fun `validation checks that a stream's tree matches its intent`() {
        fun problemsOf(stream: MulticastStream): String {
            val state = NetworkState(topo.name, listOf(stream))
            return assertFailsWith<IllegalArgumentException> { state.validateAgainst(topo) }.message!!
        }
        val tv = state().stream("tv")
        val intent = tv.intent!!
        assertTrue(problemsOf(tv.copy(intent = intent.copy(sourcePort = edge("s", 1)))).contains("does not enter"))
        assertTrue(problemsOf(tv.copy(intent = intent.leave(edge("b")))).contains("not a receiver"))
        assertTrue(problemsOf(tv.copy(intent = intent.copy(rendezvousPoint = "nope"))).contains("unknown rendezvous point"))
        assertTrue(problemsOf(tv.copy(intent = intent.copy(rendezvousPoint = "a"))).contains("not a rendezvous point candidate"))
        assertTrue(problemsOf(tv.copy(intent = intent.join(InterfaceRef("x", "to-a")))).contains("not an edge port"))
        assertTrue(problemsOf(tv.copy(intent = intent.join(InterfaceRef("x", "nope")))).contains("unknown interface"))

        assertFailsWith<IllegalArgumentException> {
            networkState(topo) {
                stream("no-source") {
                    group = "232.1.1.9"
                    bandwidth = 1.mbps
                    receivers(edge("a"))
                }
            }
        }
    }

    @Test
    fun `the builder routes intents with its routing`() {
        val state =
            networkState(topo) {
                routing = Routing(topo, failedLinks = setOf("x-b", "rp-b"))
                stream("tv") {
                    group = "232.1.1.1"
                    bandwidth = 10.mbps
                    sourcePort = edge("s")
                    rendezvousPoint = "rp"
                    receivers(listOf(edge("a"), edge("b")))
                }
            }
        assertEquals(setOf(edge("b")), state.stream("tv").unreachedReceivers(topo))
        assertEquals(listOf("s", "a", "rp"), state.stream("tv").forwarding.map { it.routerId })
    }

    @Test
    fun `multicast state limits are counted per router and reported when full`() {
        val small =
            network(
                TestLink("s", "x"),
                TestLink("x", "a"),
                TestLink("x", "b"),
                rendezvousPoints = setOf("a"),
            ).let { t ->
                t.copy(
                    routers =
                        t.routers.map {
                            if (it.id != "x") {
                                it
                            } else {
                                it
                                    .copy(
                                        hardware =
                                            it.hardware
                                                .copy(replication = it.hardware.replication.copy(maxRoutes = 1, maxOutgoingInterfaces = 3)),
                                    )
                            }
                        },
                )
            }
        val control = MulticastControlPlane(Routing(small))
        val one =
            networkState(small) {
                stream("tv1") {
                    group = "232.1.1.1"
                    bandwidth = 1.mbps
                    sourcePort = edge("s")
                    receivers(edge("a"), edge("b"))
                }
            }
        assertEquals(1, one.multicastRoutes("x"))
        assertEquals(2, one.outgoingInterfaceEntries("x"))
        assertTrue(one.multicastStateOverflows(small).isEmpty())
        assertTrue(one.endToEndDelay(small, "tv1").findings.none { it.message.contains("multicast state") })

        // The RP keeps the group's (*,G) and the source's (S,G) state.
        val viaRp = control.moveRendezvousPoint(one, "tv1", "a")
        assertEquals(2, viaRp.multicastRoutes("a"))
        assertEquals(0, viaRp.multicastRoutes("missing"))

        val two = one.copy(streams = one.streams + one.stream("tv1").copy(id = "tv2", group = "232.1.1.2"))
        assertEquals(2, two.multicastRoutes("x"))
        assertEquals(4, two.outgoingInterfaceEntries("x"))
        assertEquals(listOf("x"), two.multicastStateOverflows(small))
        val report = two.endToEndDelay(small, "tv2")
        val finding = report.findings.single { it.message.contains("multicast state") }
        assertEquals(FindingCode.STATE_TABLE_FULL, finding.code)
        assertEquals(setOf(edge("a"), edge("b")), finding.affectedReceivers)
        assertTrue(report.quality.all { it.lossRate == 1.0 }, "tv2 does not fit and is not forwarded")
        assertTrue(two.endToEndDelay(small, "tv1").quality.all { it.lossRate == 0.0 }, "tv1 was installed first")
        assertTrue(finding.message.contains("2 of 1 routes") && finding.message.contains("4 of 3"), finding.message)
    }
}

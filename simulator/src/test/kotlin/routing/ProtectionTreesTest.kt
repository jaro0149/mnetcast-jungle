package sk.open.mnetcast.jungle.simulator.routing

import sk.open.mnetcast.jungle.simulator.builder.networkState
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.runtime.MulticastControlState
import sk.open.mnetcast.jungle.simulator.runtime.MulticastForwardingEntry
import sk.open.mnetcast.jungle.simulator.runtime.MulticastPolicy
import sk.open.mnetcast.jungle.simulator.runtime.MulticastRouteKind
import sk.open.mnetcast.jungle.simulator.runtime.endToEndDelay
import sk.open.mnetcast.jungle.simulator.runtime.networkSummary
import sk.open.mnetcast.jungle.simulator.runtime.protection
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue

/** Bidirectional trees (Bidir-PIM), MoFRR standby paths and single-failure protection. */
class ProtectionTreesTest {
    private val flow = FlowKey(source = "10.0.0.1", group = "239.1.1.1")

    // s - x - rp, receiver below x on a: the source's path passes x on its way to the RP.
    private val line = network(TestLink("s", "x"), TestLink("x", "rp"), TestLink("x", "a"), rendezvousPoints = setOf("rp"))

    @Test
    fun `a bidirectional tree always carries the stream up to the RP but never detours through it`() {
        val builder = MulticastTreeBuilder(Routing(line))
        val shared = builder.sharedTree(edge("s"), "rp", listOf(edge("a")), flow)
        val bidir = builder.bidirectionalTree(edge("s"), "rp", listOf(edge("a")), flow)

        // PIM-SM trims the source branch past x: no receiver beyond it.
        assertNull(shared.entryAt("rp"))
        // Bidir-PIM sends the stream on to the RP, which ends it.
        assertEquals(setOf("to-rp", "to-a"), bidir.entryAt("x")!!.outgoing)
        assertEquals(MulticastForwardingEntry("rp", "to-x", emptySet(), MulticastRouteKind.SHARED), bidir.entryAt("rp"))
        assertEquals(setOf(edge("a")), bidir.receivers)

        // a's join passes x and reaches the RP: both hold (*,G) with the interface joined on. s only sends the stream
        // up and keeps no per-group state.
        assertEquals(MulticastRouteKind.SHARED, bidir.entryAt("x")!!.kind)
        assertEquals(MulticastRouteKind.GROUP_RANGE, bidir.entryAt("s")!!.kind)
        assertEquals(
            listOf(
                MulticastControlState("x", MulticastRouteKind.SHARED, setOf("to-a")),
                MulticastControlState("rp", MulticastRouteKind.SHARED, setOf("to-x")),
            ),
            bidir.controlState,
        )

        // Without receivers the RP holds no per-group state either.
        assertEquals(MulticastRouteKind.GROUP_RANGE, builder.bidirectionalTree(edge("s"), "rp", emptyList(), flow).entryAt("rp")!!.kind)
    }

    @Test
    fun `receivers on the RP side get the stream from the source's path in the other direction`() {
        // Receivers at the RP and below x: the stream flows up from s and down from x and from the RP.
        val bidir = MulticastTreeBuilder(Routing(line)).bidirectionalTree(edge("s"), "rp", listOf(edge("a"), edge("rp")), flow)
        assertEquals(setOf("edge0"), bidir.entryAt("rp")!!.outgoing)
        assertEquals(MulticastRouteKind.SHARED, bidir.entryAt("rp")!!.kind)
        assertEquals("edge0", bidir.entryAt("s")!!.incoming)
        assertEquals(setOf("to-x"), bidir.entryAt("s")!!.outgoing)

        // A source behind a receiver: the receiver's router forwards towards both the receiver and the RP.
        val reverse = MulticastTreeBuilder(Routing(line)).bidirectionalTree(edge("a"), "rp", listOf(edge("s", 1)), flow)
        assertEquals(setOf("to-s", "to-rp"), reverse.entryAt("x")!!.outgoing)
        assertEquals("to-a", reverse.entryAt("x")!!.incoming)
    }

    @Test
    fun `bidirectional streams are evaluated end to end and keep no source state`() {
        val state =
            networkState(line) {
                stream("cam") {
                    group = flow.group
                    source = flow.source
                    bandwidth = 10.mbps
                    sourcePort = edge("s")
                    receivers(edge("a"))
                    rendezvousPoint = "rp"
                    bidirectional = true
                }
            }
        val report = state.endToEndDelay(line, "cam")
        assertTrue(report.isCompliant, report.findings.joinToString())
        assertEquals(listOf(edge("a")), report.receivers.map { it.receiver })
        assertEquals(10.mbps, state.multicastEgress(InterfaceRef("x", "to-rp")), "the stream reaches the RP")
        assertEquals(10.mbps, state.multicastIngress(InterfaceRef("rp", "to-x")))
        assertEquals(listOf(MulticastRouteKind.SHARED), state.multicastRouteTable("rp").map { it.kind }, "no registers, no (S,G)")
        assertEquals(setOf("to-x"), state.multicastRouteTable("rp").single().outgoing)
        assertTrue(state.multicastRouteTable("s").isEmpty())
        assertEquals(listOf(MulticastRouteKind.SHARED), state.multicastRouteTable("x").map { it.kind })
        assertEquals(setOf("s", "x", "a"), state.networkSummary(line).replicationHeadroom.keys, "the RP's entry copies nothing")
    }

    @Test
    fun `the control plane switches streams between bidirectional and unidirectional trees`() {
        val state =
            networkState(line) {
                stream("cam") {
                    group = flow.group
                    bandwidth = 10.mbps
                    sourcePort = edge("s")
                    receivers(edge("a"))
                    rendezvousPoint = "rp"
                }
            }
        val control = MulticastControlPlane(Routing(line))
        val bidir = control.setBidirectional(state, "cam", true)
        assertTrue(bidir.stream("cam").intent!!.bidirectional)
        assertEquals(MulticastRouteKind.GROUP_RANGE, bidir.stream("cam").entryAt("s")!!.kind)
        assertTrue(control.validateRpf(bidir).isEmpty())

        assertTrue(
            control
                .moveRendezvousPoint(bidir, "cam", "rp")
                .stream("cam")
                .intent!!
                .bidirectional,
            "a move keeps the choice",
        )
        val spt = control.useSourceTree(bidir, "cam")
        assertFalse(spt.stream("cam").intent!!.bidirectional)
        assertFailsWith<IllegalArgumentException> { control.setBidirectional(spt, "cam", true) }
        assertEquals(state.stream("cam").forwarding, control.setBidirectional(bidir, "cam", false).stream("cam").forwarding)

        // Without another candidate, a failed RP leaves the stream on its source tree, no longer bidirectional.
        val failed = MulticastControlPlane(Routing(line, failedRouters = setOf("rp"))).rebuildAll(bidir)
        assertNull(failed.stream("cam").intent!!.rendezvousPoint)
        assertFalse(failed.stream("cam").intent!!.bidirectional)
    }

    // s - y - m and s - x - m, equal costs; m's receivers on its edge port. m reaches s through y (highest neighbor).
    private val diamond = network(TestLink("s", "x"), TestLink("s", "y"), TestLink("x", "m"), TestLink("y", "m"))

    private fun mofrrState(policy: MulticastPolicy) =
        networkState(diamond) {
            multicastPolicy = policy
            routing = Routing(diamond)
            stream("tv") {
                group = "232.1.1.1"
                source = "10.0.0.1"
                bandwidth = 20.mbps
                sourcePort = edge("s")
                receiver(edge("m"), 50)
            }
        }

    @Test
    fun `MoFRR joins a disjoint standby path that carries a second copy`() {
        val plain = MulticastTreeBuilder(Routing(diamond)).sourceTree(edge("s"), listOf(edge("m")), FlowKey("10.0.0.1", "232.1.1.1"))
        assertEquals("to-y", plain.entryAt("m")!!.incoming)
        assertNull(plain.entryAt("x"))

        val tree =
            MulticastTreeBuilder(Routing(diamond), MulticastPolicy(mofrr = setOf("m")))
                .sourceTree(edge("s"), listOf(edge("m")), FlowKey("10.0.0.1", "232.1.1.1"))
        assertEquals("to-x", tree.entryAt("m")!!.standby)
        assertEquals(MulticastForwardingEntry("x", "to-s", setOf("to-m")), tree.entryAt("x"))
        assertEquals(setOf("to-x", "to-y"), tree.entryAt("s")!!.outgoing)
        assertEquals(setOf(edge("m")), tree.receivers)

        // The standby copy loads x and m's receive port, and is dropped at m: no findings, one receiver.
        val state = mofrrState(MulticastPolicy(mofrr = setOf("m")))
        val report = state.endToEndDelay(diamond, "tv")
        assertTrue(report.isCompliant, report.findings.joinToString())
        assertEquals(1, report.receivers.size)
        assertEquals(20.mbps, state.multicastEgress(InterfaceRef("x", "to-m")))
        assertEquals(20.mbps, state.multicastIngress(InterfaceRef("m", "to-x")))
        assertEquals(20.mbps, state.multicastIngress(InterfaceRef("m", "to-y")))
    }

    @Test
    fun `MoFRR protects the receivers behind it against single failures`() {
        val plain = mofrrState(MulticastPolicy.NONE)
        val unprotected =
            plain
                .protection(diamond)
                .single()
                .receivers
                .single()
        assertEquals(setOf("s-y", "y-m"), unprotected.cutByLinks)
        assertEquals(setOf("y"), unprotected.cutByRouters)
        assertEquals(50L, plain.networkSummary(diamond).unprotectedViewers)

        val control = MulticastControlPlane(Routing(diamond))
        val protected = control.setMofrr(plain, "m", true)
        assertEquals(setOf("m"), protected.multicastPolicy.mofrr)
        assertTrue(
            protected
                .protection(diamond)
                .single()
                .receivers
                .single()
                .isProtected,
        )
        assertEquals(0L, protected.networkSummary(diamond).unprotectedViewers)
        assertEquals(plain.stream("tv").forwarding, control.setMofrr(protected, "m", false).stream("tv").forwarding)

        // After the primary link fails, m runs on its standby copy until PIM re-converges.
        val failed = MulticastControlPlane(Routing(diamond, failedLinks = setOf("y-m")))
        val mismatches = failed.validateRpf(protected).filter { it.routerId == "m" }
        assertEquals(listOf(RpfMismatchKind.SWITCHED_TO_STANDBY), mismatches.map { it.kind })
        assertEquals(RpfMismatchKind.UPSTREAM_DOWN, failed.validateRpf(plain).single { it.routerId == "m" }.kind)
    }

    @Test
    fun `a standby path never depends on the router it protects`() {
        // s - m - r with a receiver on r, and w behind r only: w's path to s runs through r, so r has no standby.
        // z, linked to m and r, gives r a standby that meets the tree at m: it protects the link m - r only.
        val net = network(TestLink("s", "m"), TestLink("m", "r"), TestLink("r", "w"), TestLink("z", "m"), TestLink("z", "r", metric = 100))
        val receivers = listOf(edge("r"))
        val withoutZ = network(TestLink("s", "m"), TestLink("m", "r"), TestLink("r", "w"))
        val lone =
            MulticastTreeBuilder(Routing(withoutZ), MulticastPolicy(mofrr = setOf("r"))).sourceTree(edge("s"), receivers, flow)
        assertNull(lone.entryAt("r")!!.standby)
        assertNull(lone.entryAt("w"))

        val tree = MulticastTreeBuilder(Routing(net), MulticastPolicy(mofrr = setOf("r"))).sourceTree(edge("s"), receivers, flow)
        assertEquals("to-z", tree.entryAt("r")!!.standby)
        assertEquals(setOf("to-r", "to-z"), tree.entryAt("m")!!.outgoing)

        val state =
            networkState(net) {
                stream("tv") {
                    group = flow.group
                    bandwidth = 10.mbps
                    forward(tree.entries)
                }
            }
        val protection =
            state
                .protection(net)
                .single()
                .receivers
                .single()
        assertEquals(setOf("s-m"), protection.cutByLinks)
        assertEquals(setOf("m"), protection.cutByRouters)
        assertFalse(protection.isProtected)
    }

    @Test
    fun `two neighbors with MoFRR do not protect each other over the link between them`() {
        // a and b both hang off s and are linked: the first to be protected takes its standby from the other, which
        // then sends on that link and cannot also receive its own standby on it.
        val net = network(TestLink("s", "a"), TestLink("s", "b"), TestLink("a", "b"))
        val tree =
            MulticastTreeBuilder(Routing(net), MulticastPolicy(mofrr = setOf("a", "b")))
                .sourceTree(edge("s"), listOf(edge("a"), edge("b")), flow)
        val (protected, feeding) = listOf("a", "b").map { tree.entryAt(it)!! }.sortedBy { it.standby == null }
        assertEquals("to-${feeding.routerId}", protected.standby)
        assertNull(feeding.standby)
        assertTrue("to-${protected.routerId}" in feeding.outgoing)
    }

    @Test
    fun `MoFRR is configured per router and protects shared-tree routers towards the RP`() {
        val net =
            network(
                TestLink("s", "rp"),
                TestLink("rp", "x"),
                TestLink("rp", "y"),
                TestLink("x", "m"),
                TestLink("y", "m"),
                rendezvousPoints = setOf("rp"),
            )
        val tree =
            MulticastTreeBuilder(Routing(net), MulticastPolicy(mofrr = setOf("m")))
                .sharedTree(edge("s"), "rp", listOf(edge("m")), flow)
        val m = tree.entryAt("m")!!
        assertEquals(MulticastRouteKind.SHARED, m.kind)
        assertEquals("to-x", m.standby)
        assertEquals(MulticastRouteKind.SHARED, tree.entryAt("x")!!.kind, "the standby path joins towards the RP")
        assertEquals(setOf("to-x", "to-y"), tree.entryAt("rp")!!.outgoing)

        assertFailsWith<IllegalArgumentException>("unknown routers are refused") {
            MulticastControlPlane(Routing(diamond)).setMofrr(mofrrState(MulticastPolicy.NONE), "nowhere", true)
        }
    }

    @Test
    fun `in the switchover window unprotected receivers lose the stream and MoFRR routers run on their standby`() {
        val plain = mofrrState(MulticastPolicy.NONE)
        val protected = MulticastControlPlane(Routing(diamond)).setMofrr(plain, "m", true)
        val failed = MulticastControlPlane(Routing(diamond, failedLinks = setOf("y-m")))

        // Without MoFRR, m is cut off until PIM re-converges.
        val cut = failed.switchoverWindow(plain)
        assertNull(cut.stream("tv").entryAt("m"))
        assertEquals(emptySet(), cut.stream("tv").entryAt("y")!!.outgoing, "y still gets the stream but has nowhere to send it")
        assertEquals(50.0, cut.networkSummary(diamond).lostViewers)
        assertEquals(0.0, failed.rebuildAll(plain).networkSummary(diamond).lostViewers, "re-converged")

        // With MoFRR, m takes its standby copy from x: nothing is lost, and no standby is left.
        val switched = failed.switchoverWindow(protected)
        val m = switched.stream("tv").entryAt("m")!!
        assertEquals("to-x", m.incoming)
        assertNull(m.standby)
        assertEquals(0.0, switched.networkSummary(diamond).lostViewers)
        assertTrue(switched.endToEndDelay(diamond, "tv").receivers.isNotEmpty())

        // A failed router cuts what it forwarded; failures off the tree change nothing.
        assertNull(MulticastControlPlane(Routing(diamond, failedRouters = setOf("y"))).switchoverWindow(plain).stream("tv").entryAt("y"))
        val untouched = MulticastControlPlane(Routing(diamond, failedLinks = setOf("s-x"))).switchoverWindow(plain)
        assertSame(plain.stream("tv"), untouched.stream("tv"))
    }

    @Test
    fun `the switchover window shows the quality of the standby path`() {
        // The diamond with a 1G link from x to m: m's standby path is too thin for the stream.
        val thin = network(TestLink("s", "x"), TestLink("s", "y"), TestLink("x", "m", speed = 1.gbps), TestLink("y", "m"))
        val protected =
            networkState(thin) {
                multicastPolicy = MulticastPolicy(mofrr = setOf("m"))
                routing = Routing(thin)
                stream("tv") {
                    group = "232.1.1.1"
                    source = "10.0.0.1"
                    bandwidth = 4.gbps
                    sourcePort = edge("s")
                    receivers(edge("m"))
                }
            }
        assertEquals("to-x", protected.stream("tv").entryAt("m")!!.standby)
        assertTrue(
            protected
                .protection(thin)
                .first { it.streamId == "tv" }
                .receivers
                .single()
                .isProtected,
            "protection only looks at the forwarding",
        )
        assertEquals(
            0.0,
            protected
                .endToEndDelay(thin, "tv")
                .quality
                .single()
                .lossRate,
            "the primary copy is fine",
        )

        val switched = MulticastControlPlane(Routing(thin, failedLinks = setOf("y-m"))).switchoverWindow(protected)
        assertTrue(
            switched
                .endToEndDelay(thin, "tv")
                .quality
                .single()
                .lossRate > 0.0,
            "the standby copy is squeezed",
        )
    }
}

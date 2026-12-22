package sk.open.mnetcast.jungle.simulator.routing

import sk.open.mnetcast.jungle.simulator.builder.networkState
import sk.open.mnetcast.jungle.simulator.generator.topology.GalaxyTopologyGenerator
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.runtime.MulticastControlState
import sk.open.mnetcast.jungle.simulator.runtime.MulticastForwardingEntry
import sk.open.mnetcast.jungle.simulator.runtime.MulticastRouteKind
import sk.open.mnetcast.jungle.simulator.runtime.endToEndDelay
import sk.open.mnetcast.jungle.simulator.settings.EcmpTieBreak
import sk.open.mnetcast.jungle.simulator.units.mbps
import java.util.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class MulticastTreeBuilderTest {
    private val flow = FlowKey("10.0.0.1", "232.1.1.1")

    @Test
    fun `source tree joins every receiver along its RPF path and branches where paths split`() {
        val topo = network(TestLink("s", "x"), TestLink("x", "r1"), TestLink("x", "r2"))
        val tree = MulticastTreeBuilder(Routing(topo)).sourceTree(edge("s"), listOf(edge("r1"), edge("r2"), edge("r2", 1)), flow)
        assertEquals(
            listOf(
                MulticastForwardingEntry("s", "edge0", setOf("to-x")),
                MulticastForwardingEntry("x", "to-s", setOf("to-r1", "to-r2")),
                MulticastForwardingEntry("r1", "to-x", setOf("edge0")),
                MulticastForwardingEntry("r2", "to-x", setOf("edge0", "edge1")),
            ),
            tree.entries,
        )
        assertEquals(listOf("x", "r2"), tree.replicationPoints)
        assertEquals(setOf(edge("r1"), edge("r2"), edge("r2", 1)), tree.receivers)
        assertTrue(tree.unreachable.isEmpty())
        assertEquals(null, tree.entryAt("nope"))
        assertTreeIsConsistent(topo, edge("s"), tree)
    }

    @Test
    fun `source tree follows metrics, and receivers on the source router need no join`() {
        val topo = detourNetwork()
        val tree = MulticastTreeBuilder(Routing(topo)).sourceTree(edge("s"), listOf(edge("r"), edge("s", 1)), flow)
        assertEquals(
            listOf(
                MulticastForwardingEntry("s", "edge0", setOf("edge1", "to-x")),
                MulticastForwardingEntry("x", "to-s", setOf("to-r")),
                MulticastForwardingEntry("r", "to-x", setOf("edge0")),
            ),
            tree.entries,
        )
    }

    @Test
    fun `shared tree detours through the rendezvous point`() {
        val topo = detourNetwork()
        val builder = MulticastTreeBuilder(Routing(topo))
        val tree = builder.sharedTree(edge("s"), "rp", listOf(edge("r")), flow)
        assertEquals(
            listOf(
                MulticastForwardingEntry("s", "edge0", setOf("to-rp")),
                MulticastForwardingEntry("r", "to-rp", setOf("edge0"), MulticastRouteKind.SHARED),
                MulticastForwardingEntry("rp", "to-s", setOf("to-r")),
            ),
            tree.entries,
        )
        assertTreeIsConsistent(topo, edge("s"), tree)
        // An RP on the source's router gives the shortest-path tree, held as (*,G) below the RP.
        val atSource = builder.sharedTree(edge("s"), "s", listOf(edge("r")), flow)
        assertEquals(
            builder.sourceTree(edge("s"), listOf(edge("r")), flow).entries.map { it.copy(kind = atSource.entryAt(it.routerId)!!.kind) },
            atSource.entries,
        )
        assertEquals(listOf(MulticastRouteKind.SOURCE_SPECIFIC), atSource.entries.filter { it.routerId == "s" }.map { it.kind })
        assertTrue(atSource.entries.filter { it.routerId != "s" }.all { it.kind == MulticastRouteKind.SHARED })
    }

    @Test
    fun `routers on the source branch forward to their receivers directly and prune the shared tree`() {
        val topo = network(TestLink("s", "a"), TestLink("a", "rp"), TestLink("a", "b"))
        val builder = MulticastTreeBuilder(Routing(topo))
        val tree = builder.sharedTree(edge("s"), "rp", listOf(edge("b"), edge("rp")), flow)
        assertEquals(
            listOf(
                MulticastForwardingEntry("s", "edge0", setOf("to-a")),
                MulticastForwardingEntry("a", "to-s", setOf("to-rp", "to-b")),
                MulticastForwardingEntry("rp", "to-a", setOf("edge0")),
                MulticastForwardingEntry("b", "to-a", setOf("edge0"), MulticastRouteKind.SHARED),
            ),
            tree.entries,
        )
        // a and rp forward from (S,G) entries; PIM keeps their (*,G) joins besides.
        assertEquals(
            listOf(
                MulticastControlState("a", MulticastRouteKind.SHARED, setOf("to-b")),
                MulticastControlState("rp", MulticastRouteKind.SHARED, setOf("edge0", "to-a")),
            ),
            tree.controlState,
        )
        assertTreeIsConsistent(topo, edge("s"), tree)

        val withoutRpReceivers = builder.sharedTree(edge("s"), "rp", listOf(edge("b")), flow)
        // The trimmed shared tree follows the source tree; b still holds (*,G) state.
        assertEquals(
            builder.sourceTree(edge("s"), listOf(edge("b")), flow).entries.map {
                if (it.routerId == "b") it.copy(kind = MulticastRouteKind.SHARED) else it
            },
            withoutRpReceivers.entries,
        )
    }

    @Test
    fun `pruning cascades through shared-tree routers left without receivers`() {
        // a reaches rp cheaper via c, but rp reaches s via a: a is on the source branch and prunes c.
        val topo =
            network(
                TestLink("s", "a", metric = 1),
                TestLink("a", "rp", metric = 10, reverseMetric = 1),
                TestLink("a", "c", metric = 1),
                TestLink("c", "rp", metric = 1),
            )
        val tree = MulticastTreeBuilder(Routing(topo)).sharedTree(edge("s"), "rp", listOf(edge("a"), edge("rp")), flow)
        assertEquals(
            listOf(
                MulticastForwardingEntry("s", "edge0", setOf("to-a")),
                MulticastForwardingEntry("a", "to-s", setOf("to-rp", "edge0")),
                MulticastForwardingEntry("rp", "to-a", setOf("edge0")),
            ),
            tree.entries,
        )
        // c forwards nothing, but keeps a's (*,G) join and an (S,G,rpt) prune for s.
        assertEquals(
            listOf(
                MulticastControlState("a", MulticastRouteKind.SHARED, setOf("edge0")),
                MulticastControlState("rp", MulticastRouteKind.SHARED, setOf("to-c", "edge0")),
                MulticastControlState("c", MulticastRouteKind.SHARED, setOf("to-a")),
                MulticastControlState("c", MulticastRouteKind.SOURCE_SPECIFIC),
            ),
            tree.controlState,
        )
        assertTreeIsConsistent(topo, edge("s"), tree)
    }

    @Test
    fun `unreachable receivers are reported instead of joined`() {
        val topo = network(TestLink("s", "x"), TestLink("x", "r1"), TestLink("x", "r2"))
        val builder = MulticastTreeBuilder(Routing(topo, failedLinks = setOf("x-r2")))
        val tree = builder.sourceTree(edge("s"), listOf(edge("r1"), edge("r2")), flow)
        assertEquals(setOf(edge("r1")), tree.receivers)
        assertEquals(setOf(edge("r2")), tree.unreachable)
        assertEquals(listOf("s", "x", "r1"), tree.entries.map { it.routerId })

        val shared = builder.sharedTree(edge("s"), "x", listOf(edge("r1"), edge("r2")), flow)
        assertEquals(setOf(edge("r2")), shared.unreachable)

        val rpCutOff = builder.sharedTree(edge("s"), "r2", listOf(edge("r1")), flow)
        assertTrue(rpCutOff.entries.isEmpty())
        assertEquals(setOf(edge("r1")), rpCutOff.unreachable)
    }

    @Test
    fun `sources and receivers must be distinct edge ports`() {
        val topo = network(TestLink("s", "x"))
        val builder = MulticastTreeBuilder(Routing(topo))
        assertFailsWith<IllegalArgumentException> { builder.sourceTree(edge("s"), listOf(InterfaceRef("x", "to-s")), flow) }
        assertFailsWith<IllegalArgumentException> { builder.sourceTree(edge("s"), listOf(edge("s")), flow) }
        assertFailsWith<NoSuchElementException> { builder.sourceTree(edge("s"), listOf(InterfaceRef("x", "nope")), flow) }
        assertFailsWith<NoSuchElementException> { builder.sharedTree(edge("s"), "nope", listOf(edge("x")), flow) }
    }

    @Test
    fun `trees on generated galaxy topologies are loop-free and RPF-consistent`() {
        listOf(EcmpTieBreak.HIGHEST_NEIGHBOR, EcmpTieBreak.FLOW_HASH).forEach { tieBreak ->
            (1L..4L).forEach { seed ->
                val topo = GalaxyTopologyGenerator(clusterCount = 3, meanGalaxySize = 9.0, meanClusterSize = 2.0, seed = seed).generate()
                val builder = MulticastTreeBuilder(Routing(topo, tieBreak = tieBreak))
                val endpoints = topo.routers.flatMap { r -> r.interfaces.map { r.ref(it.name) } }.filter { topo.linkAt(it) == null }
                val random = Random(seed)
                repeat(10) { index ->
                    val shuffled = endpoints.shuffled(random)
                    val source = shuffled.first()
                    val receivers = shuffled.drop(1).take(2 + random.nextInt(8))
                    val streamFlow = FlowKey("10.0.0.$index", "232.0.0.$index")
                    val rp = topo.routers[random.nextInt(topo.routers.size)].id
                    listOf(
                        builder.sourceTree(source, receivers, streamFlow),
                        builder.sharedTree(source, rp, receivers, streamFlow),
                    ).forEach { tree ->
                        assertEquals(receivers.toSet(), tree.receivers, "generated galaxies are connected")
                        assertTreeIsConsistent(topo, source, tree, streamFlow)
                    }
                }
            }
        }
    }

    /** The tree has one entry point, reaches exactly its receivers, and StreamDelay finds no forwarding errors. */
    private fun assertTreeIsConsistent(
        topo: Topology,
        source: InterfaceRef,
        tree: MulticastTree,
        streamFlow: FlowKey = flow,
    ) {
        val state =
            networkState(topo) {
                stream("s") {
                    group = streamFlow.group
                    this.source = streamFlow.source
                    bandwidth = 1.mbps
                    forward(tree.entries)
                }
            }
        val stream = state.streams.single()
        assertEquals(listOf(source), stream.entryPoints(topo).map { it.incomingRef })
        val report = state.endToEndDelay(topo, "s")
        assertEquals(tree.receivers, report.receivers.map { it.receiver }.toSet())
        assertEquals(tree.receivers.size, report.receivers.size, "each receiver gets exactly one copy")
        val forwardingErrors = report.findings.filter { f -> listOf("RPF", "loop", "no forwarding state").any { it in f.message } }
        assertTrue(forwardingErrors.isEmpty(), "forwarding errors: $forwardingErrors")
    }

    /** s reaches r cheaply via x; the RP sits on an expensive alternative path. */
    private fun detourNetwork() =
        network(
            TestLink("s", "x", metric = 1),
            TestLink("x", "r", metric = 1),
            TestLink("s", "rp", metric = 5),
            TestLink("rp", "r", metric = 5),
        )
}

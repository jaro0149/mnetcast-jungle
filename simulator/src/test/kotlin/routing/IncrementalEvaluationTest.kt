package sk.open.mnetcast.jungle.simulator.routing

import sk.open.mnetcast.jungle.simulator.generator.state.NetworkStateGenerator
import sk.open.mnetcast.jungle.simulator.generator.topology.GalaxyTopologyGenerator
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.runtime.PARALLEL_PROPERTY
import sk.open.mnetcast.jungle.simulator.runtime.endToEndDelays
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class IncrementalEvaluationTest {
    private val topology = GalaxyTopologyGenerator(clusterCount = 2, meanGalaxySize = 8.0, meanClusterSize = 2.0, seed = 21L).generate()

    // Heavy streams on a loaded network, so that some are lost and the delivery takes several rounds.
    private val state =
        NetworkStateGenerator(
            topology,
            meanInterfaceLoad = 0.6,
            streamCount = 40,
            meanStreamBandwidth = 1500.mbps,
            meanSubscribersPerStream = 5.0,
            meanReplicationPointsPerStream = 2.0,
            seed = 22L,
        ).generate()

    private val control = MulticastControlPlane(Routing(topology))

    /** A copy with no index and no evaluation to start from. */
    private fun fresh(state: NetworkState) = NetworkState(state.topologyName, state.streams, state.interfaceLoads, state.backgroundMatrix)

    private fun moves(count: Int): List<NetworkState> {
        val random = Random(23)
        val ids = state.streams.filter { it.intent != null }.map { it.id }
        val candidates = control.rendezvousPointCandidates
        return generateSequence(state) {
            control.moveRendezvousPoint(it, ids.random(random), candidates.random(random))
        }.drop(1).take(count).toList()
    }

    private fun assertSameLookups(
        expected: NetworkState,
        actual: NetworkState,
        topology: Topology,
    ) {
        val refs = topology.routers.flatMap { r -> r.interfaces.map { r.ref(it.name) } }
        refs.forEach { ref ->
            assertEquals(expected.streamsOut(ref), actual.streamsOut(ref), "out $ref")
            assertEquals(expected.streamsIn(ref), actual.streamsIn(ref), "in $ref")
        }
        topology.routers.forEach { router ->
            assertEquals(expected.streamsAt(router.id), actual.streamsAt(router.id), "at ${router.id}")
            assertEquals(expected.streamsWithStateAt(router.id), actual.streamsWithStateAt(router.id), "state at ${router.id}")
            assertEquals(expected.forwardingDemand(router.id), actual.forwardingDemand(router.id), "forwarding ${router.id}")
        }
        expected.streams.forEach { assertEquals(it, actual.stream(it.id)) }
    }

    @Test
    fun `an incrementally updated index answers like a rebuilt one`() {
        state.streamsOut(topology.routers.first().let { it.ref(it.interfaces.first().name) }) // builds the index
        moves(8).forEach { moved ->
            assertSameLookups(fresh(moved), moved, topology)
        }
    }

    @Test
    fun `withStream and withInterfaceLoads equal plain copies`() {
        val stream = state.streams[3]
        val changed = stream.copy(intent = stream.intent!!.copy(rendezvousPoint = control.rendezvousPointCandidates.first()))
        val replaced = state.withStream(changed)
        assertEquals(state.copy(streams = state.streams.map { if (it.id == changed.id) changed else it }), replaced)
        assertEquals(changed, replaced.stream(changed.id))
        assertEquals(state.copy(interfaceLoads = emptyMap()), state.withInterfaceLoads(emptyMap()))
        assertFailsWith<NoSuchElementException> { state.withStream(changed.copy(id = "nope")) }
    }

    @Test
    fun `an evaluation started from the predecessor's delivery agrees with a cold one`() {
        val reports = state.endToEndDelays(topology)
        assertTrue(reports.flatMap { it.quality }.any { it.lossRate > 0.0 }, "the scenario has losses")
        moves(4).forEach { moved ->
            val warm = moved.endToEndDelays(topology).associateBy { it.streamId }
            val cold = fresh(moved).endToEndDelays(topology)
            cold.forEach { report ->
                val other = warm.getValue(report.streamId)

                // Findings at a threshold (e.g. a port at 100 % + 1e-8) may differ within the fixed point's tolerance.
                fun significant(r: sk.open.mnetcast.jungle.simulator.runtime.StreamDelayReport) =
                    r.findings
                        .filter { it.magnitude == 0.0 || it.magnitude > 1e-3 }
                        .map { it.code to it.at }
                        .toSet()
                assertEquals(significant(report), significant(other), report.streamId)
                report.quality.zip(other.quality).forEach { (c, w) ->
                    assertEquals(c.receiver, w.receiver)
                    assertEquals(c.lossRate, w.lossRate, 1e-4, "${report.streamId} ${c.receiver}")
                    val tolerance = c.expectedDelay.inWholeNanoseconds * 0.01 + 1
                    assertEquals(c.expectedDelay.inWholeNanoseconds.toDouble(), w.expectedDelay.inWholeNanoseconds.toDouble(), tolerance)
                }
            }
        }
    }

    @Test
    fun `a state without history evaluates exactly like a cold one`() {
        val moved = moves(3).last()
        val stripped = moved.withoutHistory()
        assertEquals(moved, stripped)
        assertEquals(fresh(moved).endToEndDelays(topology), stripped.endToEndDelays(topology))
    }

    @Test
    fun `an exact control plane gives the same state and evaluation whatever the path`() {
        val exact = MulticastControlPlane(Routing(topology), exact = true)
        val id = state.streams.first { it.intent != null }.id
        val (first, second) = exact.rendezvousPointCandidates.filter { it != state.stream(id).intent?.rendezvousPoint }.take(2)
        val detour = exact.moveRendezvousPoint(exact.moveRendezvousPoint(state, id, first), id, second)
        val direct = exact.moveRendezvousPoint(state, id, second)
        assertEquals(direct, detour)
        assertEquals(direct.endToEndDelays(topology), detour.endToEndDelays(topology))
        assertEquals(fresh(direct).endToEndDelays(topology), detour.endToEndDelays(topology))
    }

    @Test
    fun `parallel analyses give the same results as sequential ones`() {
        assertTrue(state.streams.size >= 32, "enough streams to run in parallel")
        val parallel = fresh(state).endToEndDelays(topology)
        val previous = System.setProperty(PARALLEL_PROPERTY, "false")
        try {
            assertEquals(parallel, fresh(state).endToEndDelays(topology))
        } finally {
            if (previous == null) System.clearProperty(PARALLEL_PROPERTY) else System.setProperty(PARALLEL_PROPERTY, previous)
        }
    }
}

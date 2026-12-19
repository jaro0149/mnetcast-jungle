package sk.open.topology.benchmark

import org.junit.jupiter.api.Tag
import sk.open.topology.generator.state.NetworkStateGenerator
import sk.open.topology.generator.topology.GalaxyTopologyGenerator
import sk.open.topology.model.Topology
import sk.open.topology.routing.MulticastControlPlane
import sk.open.topology.routing.Routing
import sk.open.topology.runtime.NetworkState
import sk.open.topology.runtime.endToEndDelays
import sk.open.topology.runtime.networkSummary
import sk.open.topology.units.mbps
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * Times the evaluation an RL agent runs per step on a generated network: a full evaluation of a fresh state, and a
 * control-plane action (moving one stream's rendezvous point) followed by its evaluation.
 *
 * Not part of `test`; run with `./gradlew benchmark` (`-Pstreams=…` and `-Prounds=…` change the size). Results are
 * printed, nothing is asserted about speed.
 */
@Tag("benchmark")
class EvaluationBenchmark {
    @Test
    fun `evaluate a generated network and RP moves on it`() {
        val topology = GalaxyTopologyGenerator(clusterCount = 4, meanGalaxySize = 12.0, meanClusterSize = 2.0, seed = 11L).generate()
        val state =
            NetworkStateGenerator(
                topology,
                meanInterfaceLoad = 0.4,
                streamCount = STREAMS,
                meanStreamBandwidth = 20.mbps,
                meanSubscribersPerStream = 6.0,
                meanReplicationPointsPerStream = 2.0,
                seed = 12L,
            ).generate()
        println(
            "network: ${topology.routers.size} routers, ${topology.links.size} links, ${state.streams.size} streams, " +
                "${state.streams.sumOf { it.forwarding.size }} forwarding entries",
        )

        // Copies: a state caches its evaluation, so each round evaluates a new instance.
        time("full evaluation", ROUNDS) { evaluate(topology, state.copy()) }

        val control = MulticastControlPlane(Routing(topology))
        val candidates = control.rendezvousPointCandidates
        val withIntent = state.streams.filter { it.intent != null }.map { it.id }
        assertTrue(candidates.isNotEmpty() && withIntent.isNotEmpty())
        val random = Random(13)
        var current = state
        evaluate(topology, current)
        time("RP move + evaluation", ROUNDS) {
            current = control.moveRendezvousPoint(current, withIntent.random(random), candidates.random(random))
            evaluate(topology, current)
        }
    }

    private fun evaluate(
        topology: Topology,
        state: NetworkState,
    ): Int = state.endToEndDelays(topology).size + state.networkSummary(topology).hashCode()

    private fun time(
        label: String,
        rounds: Int,
        block: () -> Unit,
    ) {
        repeat(WARM_UP) { block() }
        val nanos = LongArray(rounds)
        repeat(rounds) { i ->
            val start = System.nanoTime()
            block()
            nanos[i] = System.nanoTime() - start
        }
        nanos.sort()
        val ms = { n: Long -> "%.1f ms".format(n / 1e6) }
        println("$label: median ${ms(nanos[rounds / 2])}, min ${ms(nanos.first())}, max ${ms(nanos.last())} over $rounds rounds")
    }

    private companion object {
        val STREAMS = System.getProperty("benchmark.streams")?.toInt() ?: 500
        val ROUNDS = System.getProperty("benchmark.rounds")?.toInt() ?: 10
        const val WARM_UP = 1
    }
}

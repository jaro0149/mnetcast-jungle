package sk.open.mnetcast.jungle.simulator.benchmark

import org.junit.jupiter.api.Tag
import org.tinylog.kotlin.Logger
import sk.open.mnetcast.jungle.simulator.env.ActionMasker
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.MoveRendezvousPoint
import sk.open.mnetcast.jungle.simulator.env.MulticastEnvironment
import sk.open.mnetcast.jungle.simulator.env.RewardCalibration
import sk.open.mnetcast.jungle.simulator.env.RewardTerm
import sk.open.mnetcast.jungle.simulator.env.get
import sk.open.mnetcast.jungle.simulator.generator.state.NetworkStateGenerator
import sk.open.mnetcast.jungle.simulator.generator.topology.GalaxyTopologyGenerator
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane
import sk.open.mnetcast.jungle.simulator.routing.Routing
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.runtime.endToEndDelays
import sk.open.mnetcast.jungle.simulator.runtime.networkSummary
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * Times the evaluation an RL agent runs per step on a generated network: a full evaluation of a fresh state, and a
 * control-plane action (moving one stream's rendezvous point) followed by its evaluation, and one step of the
 * environment layer ([MulticastEnvironment]), the cost of the masks' lookahead per kind of action and over the
 * whole action space, and a reward calibration ([RewardCalibration]).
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
        Logger.info(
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

        // One environment step as a training loop runs it: observe, mask, then a random allowed RP move and its reward.
        val env = MulticastEnvironment(topology, state, control)
        val moves =
            env.actionSpace.actions.indices
                .filter { env.actionSpace[it] is MoveRendezvousPoint }
        Logger.info("action space: ${env.actionSpace.size} actions, ${moves.size} RP moves")
        current = state
        time("environment step (observe + mask + RP move + reward)", ROUNDS) {
            env.observe(current)
            val mask = env.mask(current)
            current = env.apply(current, moves.filter { mask[it] }.random(random)).after
        }
        // Lookahead per kind of action, over the actions the plain mask allows.
        val lookahead = ActionMasker(control, lookahead = true)
        val allowed =
            env
                .mask(current)
                .withIndex()
                .filter { it.value }
                .map { env.actionSpace[it.index] }
        allowed.groupBy { it::class.simpleName }.forEach { (kind, actions) ->
            val start = System.nanoTime()
            val masked = actions.count { lookahead.reason(current, it) != null }
            val perAction = (System.nanoTime() - start) / 1e3 / actions.size
            Logger.info("lookahead $kind: ${actions.size} actions, $masked masked, %.0f µs per action".format(perAction))
        }
        val maskStart = System.nanoTime()
        val masked = ActionMasker(control, lookahead = true).mask(current, env.actionSpace).count { !it }
        Logger.info("lookahead mask of the whole space: $masked masked in %.0f ms".format((System.nanoTime() - maskStart) / 1e6))

        // Reward calibration with its default sampling.
        val calibrationStart = System.nanoTime()
        val calibration = RewardCalibration().calibrate(env, state)
        Logger.info(
            "reward calibration: ${calibration.transitions} actions in %.1f s, weights %s, uncalibrated %s".format(
                (System.nanoTime() - calibrationStart) / 1e9,
                RewardTerm.entries.joinToString { "${it.name.lowercase()} %.3g".format(calibration.weights[it]) },
                calibration.uncalibrated,
            ),
        )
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
        Logger.info("$label: median ${ms(nanos[rounds / 2])}, min ${ms(nanos.first())}, max ${ms(nanos.last())} over $rounds rounds")
    }

    private companion object {
        val STREAMS = System.getProperty("benchmark.streams")?.toInt() ?: 500
        val ROUNDS = System.getProperty("benchmark.rounds")?.toInt() ?: 10
        const val WARM_UP = 1
    }
}

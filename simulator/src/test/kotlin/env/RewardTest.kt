package sk.open.mnetcast.jungle.simulator.env

import sk.open.mnetcast.jungle.simulator.builder.networkState
import sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane
import sk.open.mnetcast.jungle.simulator.routing.Routing
import sk.open.mnetcast.jungle.simulator.routing.TestLink
import sk.open.mnetcast.jungle.simulator.routing.edge
import sk.open.mnetcast.jungle.simulator.routing.network
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.settings.FailureScenario
import sk.open.mnetcast.jungle.simulator.settings.RewardWeights
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlin.time.Duration
import kotlin.time.Duration.Companion.microseconds

class RewardTest {
    // s - x - {a, b}: no redundancy, so every link and x cut receivers off.
    private val topo = network(TestLink("s", "x"), TestLink("x", "a"), TestLink("x", "b"))
    private val routing = Routing(topo)

    private fun state(budget: Duration? = null): NetworkState =
        networkState(topo) {
            stream("tv") {
                group = "232.1.1.1"
                bandwidth = 5.mbps
                maxDelay = budget
                sourcePort = edge("s")
                receiver(edge("a"), 40)
                receivers(edge("b"))
            }
            interfaceLoad("x", "to-a") { backgroundTraffic = 2.gbps }
        }

    private fun reward(
        state: NetworkState,
        function: RewardFunction = RewardFunction(),
        r: Routing = routing,
    ) = function.of(StateMetrics(state, r))

    @Test
    fun `a healthy network pays only for being unprotected`() {
        val reward = reward(state())
        assertEquals(0.0, reward.loss)
        assertEquals(0.0, reward.delay)
        assertEquals(0.0, reward.jitter)
        assertEquals(0.0, reward.headroom)
        assertEquals(0.0, reward.reconfiguration)
        assertEquals(0.0, reward.switchover)
        // Without MoFRR and without redundancy every viewer is unprotected.
        assertEquals(RewardWeights().protection, reward.protection, 1e-12)
        assertEquals(-reward.protection, reward.total, 1e-12)
    }

    @Test
    fun `loss is weighted by viewers`() {
        val failed = MulticastControlPlane(Routing(topo, failedLinks = setOf("x-b"))).rebuildAll(state())
        assertEquals(1.0 / 41, reward(failed).loss, 1e-12)
        assertEquals(1.0, reward(failed, RewardFunction(RewardWeights(perViewer = false))).loss, 1e-12)
        assertEquals(3.0 / 41, reward(failed, RewardFunction(RewardWeights(loss = 3.0))).loss, 1e-12)
    }

    @Test
    fun `delay above the budget is capped, jitter counts per budget`() {
        val tight = reward(state(budget = 1.microseconds))
        val weights = RewardWeights()
        assertEquals(weights.delay * weights.maxDelayExcess, tight.delay, 1e-9)
        assertTrue(tight.jitter >= 0.0)
        val loose = reward(state(budget = Duration.parse("1s")))
        assertEquals(0.0, loose.delay)
        assertTrue(loose.jitter < tight.jitter)
    }

    @Test
    fun `headroom counts the highest utilization above the threshold`() {
        val metrics = StateMetrics(state(), routing)
        assertTrue(metrics.maxUtilization >= 0.2, "2 Gbps of background on a 10G port")
        val reward = RewardFunction(RewardWeights(headroom = 2.0, headroomThreshold = 0.1)).of(metrics)
        assertEquals(2.0 * (metrics.maxUtilization - 0.1), reward.headroom, 1e-12)
        assertEquals(0.0, RewardFunction(RewardWeights(efficiency = 0.0)).of(metrics).efficiency)
        val efficiency = RewardFunction(RewardWeights(efficiency = 1.0)).of(metrics).efficiency
        assertEquals(3 * 0.005, efficiency, 1e-9, "5 Mbps over three links")
    }

    @Test
    fun `the reconfiguration term counts the routers an action changed`() {
        val r = Reconfiguration.between(state(), MulticastControlPlane(routing).setMofrr(state(), "a", true))
        val reward = RewardFunction(RewardWeights(reconfiguration = 0.5)).of(StateMetrics(state(), routing), r)
        assertEquals(0.5 * r.routers.size, reward.reconfiguration)
    }

    @Test
    fun `the switchover term weighs the windows of likely failures`() {
        val scenarios =
            listOf(FailureScenario(failedLinks = setOf("x-a"), weight = 0.5), FailureScenario(failedLinks = setOf("x-b"), weight = 0.1))
        val function = RewardFunction(scenarios = scenarios)
        val reward = reward(state(), function)
        assertEquals((0.5 * 40 + 0.1 * 1) / 41, reward.switchover, 1e-9)
        assertEquals(reward.switchover, reward(state(), function).switchover, "the scenarios' control planes are reused")
        assertEquals(0.0, reward(state(), RewardFunction(RewardWeights(switchover = 0.0), scenarios)).switchover)
    }
}

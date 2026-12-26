package sk.open.mnetcast.jungle.simulator.env

import sk.open.mnetcast.jungle.simulator.generator.state.NetworkStateGenerator
import sk.open.mnetcast.jungle.simulator.generator.topology.GalaxyTopologyGenerator
import sk.open.mnetcast.jungle.simulator.settings.FailureScenario
import sk.open.mnetcast.jungle.simulator.settings.RewardShares
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class RewardCalibrationTest {
    private val topology = GalaxyTopologyGenerator(clusterCount = 2, meanGalaxySize = 8.0, meanClusterSize = 2.0, seed = 21L).generate()
    private val initial =
        NetworkStateGenerator(
            topology,
            meanInterfaceLoad = 0.4,
            streamCount = 30,
            meanStreamBandwidth = 20.mbps,
            meanSubscribersPerStream = 5.0,
            meanReplicationPointsPerStream = 2.0,
            seed = 22L,
        ).generate()

    @Test
    fun `each calibrated term changes by its share of the target`() {
        val env = MulticastEnvironment(topology, initial)
        val calibration = RewardCalibration(target = 2.0, walks = 1, walkLength = 3, actionsPerState = 4, seed = 5)
        val result = calibration.calibrate(env, initial)

        assertTrue(result.transitions in 3..12)
        assertTrue(RewardTerm.EFFICIENCY !in result.uncalibrated, "actions move multicast bandwidth: δ is set for the topology")
        assertTrue(RewardTerm.RECONFIGURATION !in result.uncalibrated)
        assertTrue(RewardTerm.SWITCHOVER in result.uncalibrated, "no failure scenarios")
        RewardTerm.entries.forEach { term ->
            if (term in result.uncalibrated) {
                assertEquals(env.reward.weights[term], result.weights[term], "$term keeps its weight")
            } else {
                assertEquals(calibration.shares[term] * 2.0, result.weights[term] * result.change.getValue(term), 1e-9, "$term")
            }
        }
        assertEquals(result.weights, result.reward.weights)

        val again = calibration.calibrate(env, initial)
        assertEquals(result.weights, again.weights, "the same seed samples the same actions")
    }

    @Test
    fun `switchover is measured with the calibrated quality weights, and a zero share turns a term off`() {
        val link = topology.links.first().id
        val env =
            MulticastEnvironment(topology, initial, reward = RewardFunction(scenarios = listOf(FailureScenario(failedLinks = setOf(link)))))
        val result =
            RewardCalibration(shares = RewardShares(delay = 0.0), walks = 1, walkLength = 2, actionsPerState = 3, seed = 3)
                .calibrate(env, initial)
        assertEquals(0.0, result.weights.delay)
        assertEquals(env.reward.scenarios, result.reward.scenarios)
        if (RewardTerm.SWITCHOVER !in result.uncalibrated) {
            assertEquals(0.05, result.weights.switchover * result.change.getValue(RewardTerm.SWITCHOVER), 1e-9)
        }
    }

    @Test
    fun `a term that changes by less than the smallest change keeps its weight`() {
        val env = MulticastEnvironment(topology, initial)

        fun calibrate(minChange: Double) =
            RewardCalibration(walks = 1, walkLength = 3, actionsPerState = 4, seed = 5, minChange = minChange).calibrate(env, initial)
        val all = calibrate(0.0)
        val efficiency = all.change.getValue(RewardTerm.EFFICIENCY)
        assertTrue(RewardTerm.EFFICIENCY !in all.uncalibrated)

        val above = calibrate(efficiency * 1.01)
        assertTrue(RewardTerm.EFFICIENCY in above.uncalibrated)
        assertEquals(env.reward.weights.efficiency, above.weights.efficiency)
        assertEquals(all.change, above.change, "the measured changes are reported all the same")
        assertTrue(RewardTerm.RECONFIGURATION !in above.uncalibrated, "larger changes are calibrated")

        assertEquals(all.weights.efficiency, calibrate(efficiency).weights.efficiency, "the smallest change itself counts")
        assertTrue(RewardTerm.HEADROOM in all.uncalibrated || all.change.getValue(RewardTerm.HEADROOM) > 0, "no change is never scaled")
    }

    @Test
    fun `shares and sampling must be valid`() {
        assertFailsWith<IllegalArgumentException> { RewardShares(loss = -1.0) }
        assertFailsWith<IllegalArgumentException> { RewardCalibration(target = 0.0) }
        assertFailsWith<IllegalArgumentException> { RewardCalibration(walks = 0) }
        assertFailsWith<IllegalArgumentException> { RewardCalibration(minChange = -1.0) }
    }
}

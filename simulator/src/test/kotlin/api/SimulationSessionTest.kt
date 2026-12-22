package sk.open.mnetcast.jungle.simulator.api

import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.MoveRendezvousPoint
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.NoOp
import sk.open.mnetcast.jungle.simulator.env.RewardCalibration
import sk.open.mnetcast.jungle.simulator.settings.ApplicationSettings
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertSame
import kotlin.test.assertTrue

class SimulationSessionTest {
    private val settings = ApplicationSettings()
    private val store = SessionStore()
    private val request =
        CreateSessionRequest(
            topology = TopologyRequest(clusterCount = 2, meanGalaxySize = 8.0, meanClusterSize = 2.0, seed = 21),
            state =
                StateRequest(
                    streamCount = 20,
                    meanStreamBandwidth = 20.mbps,
                    meanSubscribersPerStream = 5.0,
                    meanReplicationPointsPerStream = 2.0,
                    seed = 22,
                ),
        )

    @Test
    fun `a committed step advances the session, a what-if leaves it`() {
        val session = store.create(request, settings)
        assertEquals(0, session.version)
        val start = session.state
        val mask = session.mask()
        val move =
            session.actionSpace.actions.indices
                .first { mask[it] && session.actionSpace[it] is MoveRendezvousPoint }
        val action = session.actionSpace[move] as MoveRendezvousPoint

        val whatIf = session.step(action, commit = false)
        assertEquals(0, session.version, "a what-if does not advance the session")
        assertSame(start, session.state)
        assertEquals(
            action.rendezvousPoint,
            whatIf.after
                .stream(action.streamId)
                .intent!!
                .rendezvousPoint,
        )

        val committed = session.step(action, commit = true)
        assertEquals(1, session.version)
        assertSame(committed.after, session.state)
        assertEquals(
            action.rendezvousPoint,
            session.state
                .stream(action.streamId)
                .intent!!
                .rendezvousPoint,
        )

        val noOp = session.step(NoOp, commit = true)
        assertEquals(2, session.version)
        assertSame(session.state, noOp.after, "a no-op keeps the state")
        assertTrue(noOp.reconfiguration.isEmpty)
    }

    @Test
    fun `the mask with reasons explains every masked action`() {
        val session = store.create(request, settings)
        val withReasons = session.maskWithReasons()
        assertEquals(session.mask().toList(), withReasons.mask.toList())
        session.actionSpace.actions.forEachIndexed { i, action ->
            if (withReasons.mask[i]) {
                assertFalse(i in withReasons.reasons, "allowed action $action has a reason")
            } else {
                assertTrue(i in withReasons.reasons, "masked action $action has no reason")
            }
        }
    }

    @Test
    fun `calibration replaces the reward and keeps the session usable`() {
        val session = store.create(request, settings)
        assertFalse(session.isCalibrated)
        val result = session.calibrate(RewardCalibration(walks = 1, walkLength = 2, actionsPerState = 2, seed = 3))
        assertTrue(session.isCalibrated)
        assertTrue(result.transitions > 0)
        assertTrue(result.weights.loss > 0.0)
        // The session still works after the reward was replaced.
        assertTrue(session.observe().global.rows == 1)
        assertTrue(session.reward().total.isFinite())
    }

    @Test
    fun `the store keeps, lists and drops sessions`() {
        val session = store.create(request, settings)
        assertSame(session, store.get(session.id))
        assertEquals(listOf(session.id), store.list().map { it.id })
        assertTrue(store.remove(session.id))
        assertFalse(store.remove(session.id))
        assertFailsWith<NoSuchElementException> { store.get(session.id) }
    }

    @Test
    fun `calibration overrides fall back to the settings`() {
        val overrides = calibrationOf(CalibrateRequest(walks = 3, seed = 9), settings)
        assertEquals(3, overrides.walks)
        assertEquals(9, overrides.seed)
        assertEquals(settings.environment.calibration.walkLength, overrides.walkLength)
        assertEquals(settings.environment.calibration.target, overrides.target)
        assertEquals(settings.environment.calibration.shares, overrides.shares)
    }
}

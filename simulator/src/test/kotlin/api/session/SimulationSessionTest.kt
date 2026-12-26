package sk.open.mnetcast.jungle.simulator.api.session

import sk.open.mnetcast.jungle.simulator.api.dto.CalibrateRequest
import sk.open.mnetcast.jungle.simulator.api.dto.CreateSessionRequest
import sk.open.mnetcast.jungle.simulator.api.dto.StateRequest
import sk.open.mnetcast.jungle.simulator.api.dto.TopologyRequest
import sk.open.mnetcast.jungle.simulator.api.dto.apiJson
import sk.open.mnetcast.jungle.simulator.api.route.actionsInfo
import sk.open.mnetcast.jungle.simulator.api.route.info
import sk.open.mnetcast.jungle.simulator.api.route.stateInfo
import sk.open.mnetcast.jungle.simulator.api.route.streamsInfo
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.MoveRendezvousPoint
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.NoOp
import sk.open.mnetcast.jungle.simulator.env.RewardCalibration
import sk.open.mnetcast.jungle.simulator.settings.ApplicationSettings
import sk.open.mnetcast.jungle.simulator.settings.FailureScenario
import sk.open.mnetcast.jungle.simulator.units.mbps
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotEquals
import kotlin.test.assertNotNull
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
    fun `a reset session behaves like a new one and keeps its calibration`() {
        val session = store.create(request, settings)
        session.calibrate(RewardCalibration(walks = 1, walkLength = 2, actionsPerState = 2, seed = 3))
        val state = session.stateInfo()
        val observation = apiJson.encodeToString(session.observe().info())
        val mask = session.mask().toList()
        val reward = session.reward()
        val moves =
            session.actionSpace.actions
                .filterIndexed { i, action -> mask[i] && action is MoveRendezvousPoint }
                .take(2)

        fun walk() = moves.map { session.step(it, commit = true) }.map { it.after to it.reward }
        val first = walk()
        assertEquals(2, session.version)
        assertNotEquals(session.initialState, session.state)

        session.reset()
        assertEquals(0, session.version)
        assertSame(session.initialState, session.state)
        assertTrue(session.isCalibrated)
        assertEquals(state, session.stateInfo())
        assertEquals(observation, apiJson.encodeToString(session.observe().info()))
        assertEquals(mask, session.mask().toList())
        assertEquals(reward, session.reward())
        assertEquals(first, walk(), "the same steps give the same states and rewards again")
    }

    @Test
    fun `the background matrix is prepared once, when the session is created`() {
        val session = store.create(request, settings)
        val prepared = assertNotNull(session.control.routing.preparedMatrix)
        assertSame(session.initialState.backgroundMatrix, prepared.first)

        val mask = session.mask()
        val move =
            session.actionSpace.actions
                .filterIndexed { i, action -> mask[i] && action is MoveRendezvousPoint }
                .first()
        session.step(move, commit = true)
        assertSame(prepared, session.control.routing.preparedMatrix, "a step does not prepare the matrix again")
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
        assertEquals(1, session.observe().global.rows)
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
        val overrides = calibrationOf(CalibrateRequest(walks = 3, seed = 9), settings.environment.calibration)
        assertEquals(3, overrides.walks)
        assertEquals(9, overrides.seed)
        assertEquals(settings.environment.calibration.walkLength, overrides.walkLength)
        assertEquals(settings.environment.calibration.target, overrides.target)
        assertEquals(settings.environment.calibration.shares, overrides.shares)
    }

    @Test
    fun `the same seeds create the same session`() {
        val first = store.create(request, settings)
        val second = store.create(request, settings)
        assertNotEquals(first.id, second.id)
        assertEquals(first.topology.info(), second.topology.info())
        assertEquals(first.stateInfo(), second.stateInfo())
        assertEquals(first.streamsInfo(), second.streamsInfo())
        assertEquals(first.actionsInfo(), second.actionsInfo())
    }

    @Test
    fun `sessions do not share their state`() {
        val stepped = store.create(request, settings)
        val other = store.create(request, settings)
        stepped.step(NoOp, commit = true)
        stepped.calibrate(RewardCalibration(walks = 1, walkLength = 2, actionsPerState = 2, seed = 3))
        assertEquals(1, stepped.version)
        assertEquals(0, other.version)
        assertFalse(other.isCalibrated)
        assertEquals(2, store.count)
    }

    @Test
    fun `calibration keeps the state and version, whatever was stepped before`() {
        val calibration = RewardCalibration(walks = 1, walkLength = 2, actionsPerState = 2, seed = 3)
        val fresh = store.create(request, settings).calibrate(calibration)
        val session = store.create(request, settings)
        val mask = session.mask()
        val move =
            session.actionSpace.actions
                .filterIndexed { i, action -> mask[i] && action is MoveRendezvousPoint }
                .first()
        session.step(move, commit = true)
        val state = session.state
        val result = session.calibrate(calibration)
        assertSame(state, session.state)
        assertEquals(1, session.version)
        assertEquals(fresh.weights, result.weights, "the walks start from the initial state")
    }

    @Test
    fun `concurrent committed steps are all counted`() {
        val session = store.create(request, settings)
        val executor = Executors.newFixedThreadPool(4)
        try {
            val steps = List(40) { Callable { session.step(NoOp, commit = true) } }
            executor.invokeAll(steps).forEach { it.get() }
        } finally {
            executor.shutdownNow()
        }
        assertEquals(40, session.version)
    }

    @Test
    fun `a session can be created calibrated`() {
        val calibrate = CalibrateRequest(walks = 1, walkLength = 2, actionsPerState = 2, seed = 3)
        assertTrue(store.create(request.copy(calibrate = calibrate), settings).isCalibrated)
    }

    @Test
    fun `a refused create request leaves no session behind`() {
        val refused =
            listOf(
                request.copy(calibrate = CalibrateRequest(walks = 0)),
                request.copy(topology = request.topology.copy(clusterCount = 0)),
                request.copy(state = request.state.copy(streamCount = -1)),
                request.copy(failureScenarios = listOf(FailureScenario(failedLinks = setOf("no-such-link")))),
                request.copy(failureScenarios = listOf(FailureScenario(failedRouters = setOf("no-such-router")))),
            )
        refused.forEach {
            assertFailsWith<IllegalArgumentException>("$it") { store.create(it, settings) }
            assertEquals(0, store.count, "$it")
        }
    }

    @Test
    fun `every calibration override replaces its setting`() {
        val overrides =
            calibrationOf(
                CalibrateRequest(target = 2.5, walks = 3, walkLength = 4, actionsPerState = 7, seed = 9),
                settings.environment.calibration.copy(minChange = 0.25),
            )
        assertEquals(0.25, overrides.minChange, "kept from the settings")
        assertEquals(2.5, overrides.target)
        assertEquals(3, overrides.walks)
        assertEquals(4, overrides.walkLength)
        assertEquals(7, overrides.actionsPerState)
        assertEquals(9, overrides.seed)
    }

    @Test
    fun `the session is built from its overridden settings`() {
        val overrides =
            apiJson.parseToJsonElement(
                """
                {
                  "generators": {"networkState": {"sharedTreeProbability": 0.0}},
                  "environment": {
                    "rewardWeights": {"protection": 0.0},
                    "calibration": {"walks": 1, "walkLength": 1, "actionsPerState": 1},
                    "actionSpace": {"mofrr": false, "rpfOverrides": false, "sptThresholds": []}
                  }
                }
                """,
            )
        val plain = store.create(request, settings)
        val session = store.create(request.copy(settings = overrides), settings)
        assertEquals(0, session.state.streams.count { it.intent!!.usesSharedTree })
        assertTrue(plain.state.streams.any { it.intent!!.usesSharedTree }, "the default mix has shared trees")
        assertEquals(0.0, session.reward().protection)
        assertTrue(plain.reward().protection > 0.0)
        assertEquals(
            setOf("NoOp", "UseSourceTree", "MoveRendezvousPoint", "SetBidirectional"),
            session
                .actionsInfo()
                .actions
                .map { it.type }
                .toSet(),
        )
        assertEquals(SessionSettings.of(settings), plain.settings, "other sessions keep the server's settings")
    }

    @Test
    fun `refused settings leave no session behind`() {
        val overrides = apiJson.parseToJsonElement("""{"environment": {"rewardWeights": {"loss": -1.0}}}""")
        assertFailsWith<IllegalArgumentException> { store.create(request.copy(settings = overrides), settings) }
        assertEquals(0, store.count)
    }
}

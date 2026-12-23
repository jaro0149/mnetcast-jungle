package sk.open.mnetcast.jungle.simulator.api

import org.junit.jupiter.api.AfterAll
import org.junit.jupiter.api.BeforeAll
import sk.open.mnetcast.jungle.simulator.settings.ApplicationSettings
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpRequest.BodyPublishers
import java.net.http.HttpResponse
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * The whole workflow over HTTP: generate, create the session, observe, mask, step, calibrate — plus the error
 * paths. Runs against a real server on a free port, with a small seeded network.
 */
class ApiServerTest {
    companion object {
        private lateinit var server: ApiServer
        private lateinit var client: HttpClient
        private lateinit var base: String

        @BeforeAll
        @JvmStatic
        fun startServer() {
            server = ApiServer(port = 0, settings = ApplicationSettings())
            base = "http://127.0.0.1:${server.port}/api/v1"
            client = HttpClient.newHttpClient()
        }

        @AfterAll
        @JvmStatic
        fun stopServer() {
            server.close()
        }
    }

    private fun call(
        method: String,
        path: String,
        body: String? = null,
        session: String? = null,
    ): HttpResponse<String> =
        client.send(
            HttpRequest
                .newBuilder(URI("$base$path"))
                .header("Content-Type", "application/json")
                .apply { if (session != null) header(SESSION_ID_HEADER, session) }
                .method(method, if (body != null) BodyPublishers.ofString(body) else BodyPublishers.noBody())
                .build(),
            HttpResponse.BodyHandlers.ofString(),
        )

    private val HttpResponse<*>.sessionId: String? get() = headers().firstValue(SESSION_ID_HEADER).orElse(null)

    private inline fun <reified T> get(
        path: String,
        session: String? = null,
    ): T = apiJson.decodeFromString<T>(call("GET", path, session = session).body())

    private inline fun <reified T> post(
        path: String,
        body: String? = null,
        session: String? = null,
    ): T = apiJson.decodeFromString<T>(call("POST", path, body ?: "{}", session).body())

    private fun createSession(body: String = """{"topology": {"seed": 21}, "state": {"seed": 22}}"""): String =
        assertNotNull(call("POST", "/sessions", body).sessionId)

    @Test
    fun `health and settings answer`() {
        assertEquals("ok", get<HealthInfo>("/health").status)
        assertTrue(call("GET", "/settings").body().contains("\"environment\""))
    }

    @Test
    fun `the whole RL workflow runs over HTTP`() {
        val id =
            createSession(
                """{"topology": {"clusterCount": 2, "meanGalaxySize": 8.0, "meanClusterSize": 2.0, "seed": 21}, "state": {"streamCount": 20, "meanStreamBandwidth": 20000000, "meanSubscribersPerStream": 5.0, "meanReplicationPointsPerStream": 2.0, "seed": 22}}""",
            )

        // The session and its network.
        val info = get<SessionInfo>("/session", session = id)
        assertEquals(20, info.streams)
        assertEquals(0, info.version)
        assertFalse(info.calibrated)
        val topology = get<TopologyInfo>("/session/topology", session = id)
        assertTrue(topology.routers.isNotEmpty())
        assertTrue(topology.links.isNotEmpty())
        assertTrue(topology.rendezvousPointCandidates.isNotEmpty())
        assertTrue(topology.routers.all { it.interfaces.isNotEmpty() })

        // The state and its evaluation.
        val state = get<StateInfo>("/session/state", session = id)
        assertEquals(20, state.streams)
        assertTrue(state.viewers > 0)
        assertTrue(state.summary.maxUtilization.isFinite())

        // The streams.
        val streams = get<List<StreamInfo>>("/session/streams", session = id)
        assertEquals(20, streams.size)
        val detail = get<StreamDetailInfo>("/session/streams/${streams.first().id}", session = id)
        assertNotNull(detail.intent)
        assertTrue(detail.quality.isNotEmpty())
        assertTrue(detail.errors >= 0)

        // The action space and its mask.
        val actions = get<ActionsInfo>("/session/actions", session = id)
        assertEquals(actions.size, actions.actions.size)
        val mask = post<MaskInfo>("/session/mask", session = id)
        assertEquals(actions.size, mask.size)
        assertTrue(mask.mask[0], "the no-op is always allowed")
        assertNotNull(post<MaskInfo>("/session/mask?reasons=true", session = id).reasons)

        // The observation.
        val observation = post<ObservationInfo>("/session/observe", session = id)
        assertEquals(topology.routers.size, observation.routers.rows)
        assertEquals(2 * topology.links.size, observation.links.rows)
        assertEquals(20, observation.streams.rows)
        assertEquals(observation.routers.rows * observation.routers.columns, observation.routers.values.size)

        // A committed step by index.
        val move = actions.actions.first { it.type == "MoveRendezvousPoint" && mask.mask[it.index] }
        val step = post<TransitionInfo>("/session/step", """{"actionIndex": ${move.index}}""", session = id)
        assertEquals(1, step.version)
        assertTrue(step.committed)
        assertEquals(move.index, step.action.index)
        assertTrue(step.reward.total <= 0.0)
        assertTrue(step.reconfiguration.changedStreams.isNotEmpty())
        val moved = get<StreamDetailInfo>("/session/streams/${step.action.streamId}", session = id)
        assertEquals(move.rendezvousPoint, moved.intent!!.rendezvousPoint)

        // A what-if step leaves the session where it was.
        val whatIf = post<TransitionInfo>("/session/step", """{"actionIndex": 0, "commit": false}""", session = id)
        assertEquals(1, whatIf.version)
        assertFalse(whatIf.committed)
        assertEquals("NoOp", whatIf.action.type)

        // An explicit action outside the numbered request form.
        val explicit =
            post<TransitionInfo>(
                "/session/step",
                """{"action": {"type": "UseSourceTree", "streamId": "${step.action.streamId}"}}""",
                id,
            )
        assertEquals(2, explicit.version)
        assertEquals("UseSourceTree", explicit.action.type)
        assertNull(get<StreamDetailInfo>("/session/streams/${step.action.streamId}", session = id).intent!!.rendezvousPoint)

        // The reward of the current state, then the calibration.
        assertTrue(post<RewardInfo>("/session/reward", session = id).total <= 0.0)
        val calibration =
            post<CalibrationInfo>(
                "/session/calibrate",
                """{"walks": 1, "walkLength": 2, "actionsPerState": 2, "seed": 5}""",
                id,
            )
        assertTrue(calibration.transitions > 0)
        assertTrue(calibration.weights.loss > 0.0)
        assertTrue(get<SessionInfo>("/session", session = id).calibrated)

        // The session is listed, then dropped.
        assertTrue(get<List<SessionEntry>>("/sessions").any { it.id == id })
        assertEquals(204, call("DELETE", "/session", session = id).statusCode())
        assertEquals(404, call("GET", "/session", session = id).statusCode())
    }

    @Test
    fun `a session can weigh a failure scenario`() {
        // The same seeded parameters generate the same topology, so the link id carries over.
        val topology = """{"clusterCount": 2, "meanGalaxySize": 8.0, "meanClusterSize": 2.0, "seed": 21}"""
        val state = """{"streamCount": 20, "seed": 22}"""
        val id = createSession("""{"topology": $topology, "state": $state}""")
        val link = get<TopologyInfo>("/session/topology", session = id).links.first().id
        val withScenario =
            createSession(
                """{"topology": $topology, "state": $state, "failureScenarios": [{"failedLinks": ["$link"], "weight": 0.5}]}""",
            )
        val reward = post<RewardInfo>("/session/reward", session = withScenario)
        assertTrue(reward.switchover.isFinite() && reward.switchover >= 0.0)
        // An unknown link is refused.
        assertEquals(
            400,
            call(
                "POST",
                "/sessions",
                """{"failureScenarios": [{"failedLinks": ["no-such-link"]}]}""",
            ).statusCode(),
        )
    }

    @Test
    fun `bad requests and unknown resources are answered with their status`() {
        val id = createSession()
        assertEquals(404, call("GET", "/session", session = "unknown").statusCode())
        assertEquals(404, call("GET", "/nope").statusCode())
        assertEquals(404, call("GET", "/session/nonsense", session = id).statusCode())
        assertEquals(405, call("GET", "/session/observe", session = id).statusCode())
        assertEquals(400, call("POST", "/session/step", "not json", session = id).statusCode())
        assertEquals(400, call("POST", "/session/step", """{"action": {"type": "Explode"}}""", session = id).statusCode())
        assertEquals(400, call("POST", "/session/step", """{"actionIndex": 999999}""", session = id).statusCode())
        assertEquals(400, call("POST", "/session/step", """{"actionIndex": 0, "action": {"type": "NoOp"}}""", session = id).statusCode())
        assertEquals(400, call("POST", "/session/step", "{}", session = id).statusCode())
        assertEquals(404, call("GET", "/session/streams/no-such-stream", session = id).statusCode())
        assertEquals(400, call("POST", "/session/calibrate", """{"walks": 0}""", session = id).statusCode())
        assertEquals(400, call("POST", "/sessions", """{"topology": {"clusterCount": 0}}""").statusCode())
        val error = apiJson.decodeFromString<ApiError>(call("GET", "/session", session = "unknown").body())
        assertEquals(404, error.status)
        assertEquals("No session 'unknown'", error.message)
    }

    @Test
    fun `the session id travels in the header of requests and responses`() {
        val created = call("POST", "/sessions", """{"topology": {"seed": 21}, "state": {"seed": 22}}""")
        val id = assertNotNull(created.sessionId)
        assertFalse(created.body().contains(id), "the id is not in the body")

        // Every response about the session names it, errors included.
        assertEquals(id, call("GET", "/session", session = id).sessionId)
        assertEquals(id, call("GET", "/session/state", session = id).sessionId)
        val failed = call("POST", "/session/step", "{}", id)
        assertEquals(400, failed.statusCode())
        assertEquals(id, failed.sessionId)

        // A missing or blank header is a bad request.
        val missing = call("GET", "/session/state")
        assertEquals(400, missing.statusCode())
        assertEquals("Missing the Session-Id header", apiJson.decodeFromString<ApiError>(missing.body()).message)
        assertEquals(400, call("GET", "/session", session = " ").statusCode())

        // An unknown session is not echoed, and ids in the URL are no longer routed.
        assertNull(call("GET", "/session", session = "unknown").sessionId)
        assertEquals(404, call("GET", "/sessions/$id").statusCode())
        assertEquals(404, call("GET", "/sessions/$id/state", session = id).statusCode())

        val dropped = call("DELETE", "/session", session = id)
        assertEquals(204, dropped.statusCode())
        assertEquals(id, dropped.sessionId)
    }
}

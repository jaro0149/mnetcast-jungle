package sk.open.mnetcast.jungle.simulator.api

import org.junit.jupiter.api.AfterAll
import org.junit.jupiter.api.BeforeAll
import sk.open.mnetcast.jungle.simulator.api.dto.ActionsInfo
import sk.open.mnetcast.jungle.simulator.api.dto.ApiError
import sk.open.mnetcast.jungle.simulator.api.dto.CalibrationInfo
import sk.open.mnetcast.jungle.simulator.api.dto.HealthInfo
import sk.open.mnetcast.jungle.simulator.api.dto.MaskInfo
import sk.open.mnetcast.jungle.simulator.api.dto.ObservationInfo
import sk.open.mnetcast.jungle.simulator.api.dto.RewardInfo
import sk.open.mnetcast.jungle.simulator.api.dto.SessionEntry
import sk.open.mnetcast.jungle.simulator.api.dto.SessionInfo
import sk.open.mnetcast.jungle.simulator.api.dto.StateInfo
import sk.open.mnetcast.jungle.simulator.api.dto.StreamDetailInfo
import sk.open.mnetcast.jungle.simulator.api.dto.StreamInfo
import sk.open.mnetcast.jungle.simulator.api.dto.TopologyInfo
import sk.open.mnetcast.jungle.simulator.api.dto.TransitionInfo
import sk.open.mnetcast.jungle.simulator.api.dto.apiJson
import sk.open.mnetcast.jungle.simulator.api.http.SESSION_ID_HEADER
import sk.open.mnetcast.jungle.simulator.api.session.SessionSettings
import sk.open.mnetcast.jungle.simulator.settings.ApplicationSettings
import sk.open.mnetcast.jungle.simulator.settings.EnvironmentSettings
import sk.open.mnetcast.jungle.simulator.settings.RewardWeights
import java.io.IOException
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpRequest.BodyPublishers
import java.net.http.HttpResponse
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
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
    fun `a reset takes the session back to its start`() {
        val id = createSession()
        val created = get<SessionInfo>("/session", session = id)
        val observation = call("POST", "/session/observe", session = id).body()
        val mask = post<MaskInfo>("/session/mask", session = id)
        val move =
            get<ActionsInfo>("/session/actions", session = id)
                .actions
                .first { it.type == "MoveRendezvousPoint" && mask.mask[it.index] }
        assertEquals(1, post<TransitionInfo>("/session/step", """{"actionIndex": ${move.index}}""", id).version)
        assertTrue(call("POST", "/session/observe", session = id).body() != observation)

        val response = call("POST", "/session/reset", session = id)
        assertEquals(200, response.statusCode())
        assertEquals(id, response.sessionId)
        assertEquals(created, apiJson.decodeFromString<SessionInfo>(response.body()))
        assertEquals(observation, call("POST", "/session/observe", session = id).body())
        assertEquals(created, post<SessionInfo>("/session/reset", session = id), "resetting again changes nothing")

        assertEquals(405, call("GET", "/session/reset", session = id).statusCode())
        assertEquals(404, call("POST", "/session/reset", session = "none").statusCode())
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

    @Test
    fun `a wrong method is answered with the allowed ones`() {
        val id = createSession()
        val cases =
            listOf(
                Triple("POST", "/health", "GET"),
                Triple("DELETE", "/settings", "GET"),
                Triple("DELETE", "/sessions", "GET, POST"),
                Triple("POST", "/session", "GET, DELETE"),
                Triple("POST", "/session/state", "GET"),
                Triple("POST", "/session/streams/any", "GET"),
                Triple("GET", "/session/step", "POST"),
            )
        cases.forEach { (method, path, allowed) ->
            val response = call(method, path, session = id)
            assertEquals(405, response.statusCode(), "$method $path")
            assertEquals(allowed, response.headers().firstValue("Allow").orElse(null), "$method $path")
            assertEquals(405, apiJson.decodeFromString<ApiError>(response.body()).status)
        }
    }

    @Test
    fun `paths outside the routes are not found`() {
        val id = createSession()
        listOf("", "/sessions/$id/state", "/session/state/more", "/session/streams/a/b").forEach { path ->
            assertEquals(404, call("GET", path, session = id).statusCode(), path)
        }
        listOf("/", "/health", "/api/v2/health").forEach { path ->
            val request = HttpRequest.newBuilder(URI("http://127.0.0.1:${server.port}$path")).build()
            assertEquals(404, client.send(request, HttpResponse.BodyHandlers.ofString()).statusCode(), path)
        }
    }

    @Test
    fun `bodies are JSON, errors included`() {
        listOf("/health", "/nope", "/session").forEach { path ->
            assertEquals("application/json", call("GET", path).headers().firstValue("Content-Type").orElse(null), path)
        }
    }

    @Test
    fun `a step without a usable action leaves the session where it was`() {
        val id = createSession()
        val blank = call("POST", "/session/step", session = id)
        assertEquals(400, blank.statusCode())
        assertEquals("Give 'actionIndex' or 'action'", apiJson.decodeFromString<ApiError>(blank.body()).message)
        assertEquals(400, call("POST", "/session/step", """{"actionIndex": -1}""", id).statusCode())
        assertEquals(0, get<SessionInfo>("/session", id).version)
    }

    @Test
    fun `reasons and findings are sent only when asked for`() {
        val id = createSession()
        assertNull(post<MaskInfo>("/session/mask", session = id).reasons)
        assertNull(post<MaskInfo>("/session/mask?reasons=false", session = id).reasons)
        assertNotNull(post<MaskInfo>("/session/mask?other=1&reasons=true", session = id).reasons)
        val stream = get<List<StreamInfo>>("/session/streams", id).first().id
        assertNull(get<StreamDetailInfo>("/session/streams/$stream", id).findings)
        assertNotNull(get<StreamDetailInfo>("/session/streams/$stream?findings=true", id).findings)
    }

    @Test
    fun `a session without streams answers everywhere`() {
        val id = createSession("""{"topology": {"clusterCount": 1, "seed": 21}, "state": {"streamCount": 0, "seed": 22}}""")
        listOf("topology", "state", "streams", "actions").forEach {
            assertEquals(200, call("GET", "/session/$it", session = id).statusCode(), it)
        }
        listOf("observe", "mask", "reward").forEach {
            assertEquals(200, call("POST", "/session/$it", session = id).statusCode(), it)
        }
    }

    @Test
    fun `the header picks the session to work on`() {
        val stepped = createSession()
        val other = createSession()
        post<TransitionInfo>("/session/step", """{"actionIndex": 0}""", stepped)
        assertEquals(1, get<SessionInfo>("/session", stepped).version)
        assertEquals(0, get<SessionInfo>("/session", other).version)
        val listed = get<List<SessionEntry>>("/sessions").associate { it.id to it.info.version }
        assertEquals(1, listed[stepped])
        assertEquals(0, listed[other])
        assertEquals(204, call("DELETE", "/session", session = stepped).statusCode())
        assertEquals(200, call("GET", "/session", session = other).statusCode())
        assertEquals(404, call("DELETE", "/session", session = stepped).statusCode())
    }

    @Test
    fun `a response that cannot be written as JSON is the server's error`() {
        val weights = RewardWeights(headroomThreshold = Double.POSITIVE_INFINITY)
        val unwritable = ApplicationSettings(environment = EnvironmentSettings(rewardWeights = weights))
        ApiServer(port = 0, settings = unwritable).use { broken ->
            val request = HttpRequest.newBuilder(URI("http://127.0.0.1:${broken.port}/api/v1/settings")).build()
            val response = client.send(request, HttpResponse.BodyHandlers.ofString())
            assertEquals(500, response.statusCode())
            val error = apiJson.decodeFromString<ApiError>(response.body())
            assertEquals(500, error.status)
            assertFalse("Malformed JSON" in error.message, error.message)
        }
        // The client's malformed JSON stays the client's error.
        val malformed = call("POST", "/sessions", "not json")
        assertEquals(400, malformed.statusCode())
        assertTrue("Malformed JSON" in malformed.body(), malformed.body())
    }

    @Test
    fun `a closed server refuses connections`() {
        val closed = ApiServer(port = 0, settings = ApplicationSettings())
        val uri = URI("http://127.0.0.1:${closed.port}/api/v1/health")
        closed.close()
        assertFailsWith<IOException> { client.send(HttpRequest.newBuilder(uri).build(), HttpResponse.BodyHandlers.ofString()) }
    }

    @Test
    fun `settings are overridden at creation and fixed afterwards`() {
        val small = """"topology": {"clusterCount": 1, "seed": 21}, "state": {"streamCount": 5, "seed": 22}"""
        val overrides =
            """{"environment": {"rewardWeights": {"loss": 2.0}, "calibration": {"walks": 1, "walkLength": 1, "actionsPerState": 3}}}"""
        val id = createSession("""{$small, "settings": $overrides}""")
        val other = createSession("""{$small}""")

        val created = get<SessionSettings>("/session/settings", id)
        assertEquals(2.0, created.environment.rewardWeights.loss)
        assertEquals(SessionSettings(), get<SessionSettings>("/session/settings", other))
        assertEquals(ApplicationSettings(), get<ApplicationSettings>("/settings"), "the server's settings stay")

        // Calibrating without a body follows the session's settings: one walk of one state with three actions.
        assertTrue(post<CalibrationInfo>("/session/calibrate", session = id).transitions <= 3)
        assertEquals(created, get<SessionSettings>("/session/settings", id))
        listOf("PUT", "POST", "DELETE").forEach { method ->
            assertEquals(405, call(method, "/session/settings", "{}", id).statusCode(), method)
        }
    }

    @Test
    fun `settings that cannot be overridden are refused`() {
        listOf(
            """{"api": {"port": 1}}""",
            """{"parallel": {"enabled": false}}""",
            """{"environment": {"rewardWeights": {"los": 2.0}}}""",
            """{"environment": {"rewardWeights": {"loss": -1.0}}}""",
            "[]",
        ).forEach { settings ->
            val response = call("POST", "/sessions", """{"settings": $settings}""")
            assertEquals(400, response.statusCode(), settings)
            assertTrue("settings" in apiJson.decodeFromString<ApiError>(response.body()).message, response.body())
        }
    }
}

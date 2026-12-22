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
    ): HttpResponse<String> =
        client.send(
            HttpRequest
                .newBuilder(URI("$base$path"))
                .header("Content-Type", "application/json")
                .method(method, if (body != null) BodyPublishers.ofString(body) else BodyPublishers.noBody())
                .build(),
            HttpResponse.BodyHandlers.ofString(),
        )

    private inline fun <reified T> get(path: String): T = apiJson.decodeFromString<T>(call("GET", path).body())

    private inline fun <reified T> post(
        path: String,
        body: String? = null,
    ): T = apiJson.decodeFromString<T>(call("POST", path, body ?: "{}").body())

    private fun createSession(body: String = """{"topology": {"seed": 21}, "state": {"seed": 22}}"""): String =
        apiJson.decodeFromString<SessionInfo>(call("POST", "/sessions", body).body()).id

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
        val info = get<SessionInfo>("/sessions/$id")
        assertEquals(20, info.streams)
        assertEquals(0, info.version)
        assertFalse(info.calibrated)
        val topology = get<TopologyInfo>("/sessions/$id/topology")
        assertTrue(topology.routers.isNotEmpty())
        assertTrue(topology.links.isNotEmpty())
        assertTrue(topology.rendezvousPointCandidates.isNotEmpty())
        assertTrue(topology.routers.all { it.interfaces.isNotEmpty() })

        // The state and its evaluation.
        val state = get<StateInfo>("/sessions/$id/state")
        assertEquals(20, state.streams)
        assertTrue(state.viewers > 0)
        assertTrue(state.summary.maxUtilization.isFinite())

        // The streams.
        val streams = get<List<StreamInfo>>("/sessions/$id/streams")
        assertEquals(20, streams.size)
        val detail = get<StreamDetailInfo>("/sessions/$id/streams/${streams.first().id}")
        assertNotNull(detail.intent)
        assertTrue(detail.quality.isNotEmpty())
        assertTrue(detail.errors >= 0)

        // The action space and its mask.
        val actions = get<ActionsInfo>("/sessions/$id/actions")
        assertEquals(actions.size, actions.actions.size)
        val mask = post<MaskInfo>("/sessions/$id/mask")
        assertEquals(actions.size, mask.size)
        assertTrue(mask.mask[0], "the no-op is always allowed")
        assertNotNull(post<MaskInfo>("/sessions/$id/mask?reasons=true").reasons)

        // The observation.
        val observation = post<ObservationInfo>("/sessions/$id/observe")
        assertEquals(topology.routers.size, observation.routers.rows)
        assertEquals(2 * topology.links.size, observation.links.rows)
        assertEquals(20, observation.streams.rows)
        assertEquals(observation.routers.rows * observation.routers.columns, observation.routers.values.size)

        // A committed step by index.
        val move = actions.actions.first { it.type == "MoveRendezvousPoint" && mask.mask[it.index] }
        val step = post<TransitionInfo>("/sessions/$id/step", """{"actionIndex": ${move.index}}""")
        assertEquals(1, step.version)
        assertTrue(step.committed)
        assertEquals(move.index, step.action.index)
        assertTrue(step.reward.total <= 0.0)
        assertTrue(step.reconfiguration.changedStreams.isNotEmpty())
        val moved = get<StreamDetailInfo>("/sessions/$id/streams/${step.action.streamId}")
        assertEquals(move.rendezvousPoint, moved.intent!!.rendezvousPoint)

        // A what-if step leaves the session where it was.
        val whatIf = post<TransitionInfo>("/sessions/$id/step", """{"actionIndex": 0, "commit": false}""")
        assertEquals(1, whatIf.version)
        assertFalse(whatIf.committed)
        assertEquals("NoOp", whatIf.action.type)

        // An explicit action outside the numbered request form.
        val explicit =
            post<TransitionInfo>(
                "/sessions/$id/step",
                """{"action": {"type": "UseSourceTree", "streamId": "${step.action.streamId}"}}""",
            )
        assertEquals(2, explicit.version)
        assertEquals("UseSourceTree", explicit.action.type)
        kotlin.test.assertNull(get<StreamDetailInfo>("/sessions/$id/streams/${step.action.streamId}").intent!!.rendezvousPoint)

        // The reward of the current state, then the calibration.
        assertTrue(post<RewardInfo>("/sessions/$id/reward").total <= 0.0)
        val calibration =
            post<CalibrationInfo>(
                "/sessions/$id/calibrate",
                """{"walks": 1, "walkLength": 2, "actionsPerState": 2, "seed": 5}""",
            )
        assertTrue(calibration.transitions > 0)
        assertTrue(calibration.weights.loss > 0.0)
        assertTrue(get<SessionInfo>("/sessions/$id").calibrated)

        // The session is listed, then dropped.
        assertTrue(get<List<SessionInfo>>("/sessions").any { it.id == id })
        assertEquals(204, call("DELETE", "/sessions/$id").statusCode())
        assertEquals(404, call("GET", "/sessions/$id").statusCode())
    }

    @Test
    fun `a session can weigh a failure scenario`() {
        // The same seeded parameters generate the same topology, so the link id carries over.
        val topology = """{"clusterCount": 2, "meanGalaxySize": 8.0, "meanClusterSize": 2.0, "seed": 21}"""
        val state = """{"streamCount": 20, "seed": 22}"""
        val id = createSession("""{"topology": $topology, "state": $state}""")
        val link = get<TopologyInfo>("/sessions/$id/topology").links.first().id
        val withScenario =
            apiJson
                .decodeFromString<SessionInfo>(
                    call(
                        "POST",
                        "/sessions",
                        """{"topology": $topology, "state": $state, "failureScenarios": [{"failedLinks": ["$link"], "weight": 0.5}]}""",
                    ).body(),
                ).id
        val reward = post<RewardInfo>("/sessions/$withScenario/reward")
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
        assertEquals(404, call("GET", "/sessions/unknown").statusCode())
        assertEquals(404, call("GET", "/nope").statusCode())
        assertEquals(404, call("GET", "/api/v1/sessions/$id/nonsense").statusCode())
        assertEquals(405, call("GET", "/sessions/$id/observe").statusCode())
        assertEquals(400, call("POST", "/sessions/$id/step", "not json").statusCode())
        assertEquals(400, call("POST", "/sessions/$id/step", """{"action": {"type": "Explode"}}""").statusCode())
        assertEquals(400, call("POST", "/sessions/$id/step", """{"actionIndex": 999999}""").statusCode())
        assertEquals(400, call("POST", "/sessions/$id/step", """{"actionIndex": 0, "action": {"type": "NoOp"}}""").statusCode())
        assertEquals(400, call("POST", "/sessions/$id/step", "{}").statusCode())
        assertEquals(404, call("GET", "/sessions/$id/streams/no-such-stream").statusCode())
        assertEquals(400, call("POST", "/sessions/$id/calibrate", """{"walks": 0}""").statusCode())
        assertEquals(400, call("POST", "/sessions", """{"topology": {"clusterCount": 0}}""").statusCode())
        val error = apiJson.decodeFromString<ApiError>(call("GET", "/sessions/unknown").body())
        assertEquals(404, error.status)
        assertEquals("No session 'unknown'", error.message)
    }
}

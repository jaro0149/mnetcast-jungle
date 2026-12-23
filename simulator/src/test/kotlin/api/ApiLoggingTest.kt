package sk.open.mnetcast.jungle.simulator.api

import org.junit.jupiter.api.Timeout
import sk.open.mnetcast.jungle.simulator.api.http.SESSION_ID_HEADER
import java.io.BufferedReader
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpRequest.BodyPublishers
import java.net.http.HttpResponse
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

/** The log of the REST API as an operator sees it: the server runs in its own JVM, configured by the environment. */
@Timeout(60)
class ApiLoggingTest {
    /** A running server and its console output. */
    private class Server(
        level: String?,
    ) : AutoCloseable {
        private val process: Process =
            ProcessBuilder(
                Path.of(System.getProperty("java.home"), "bin", "java").toString(),
                "-cp",
                System.getProperty("java.class.path"),
                "sk.open.mnetcast.jungle.simulator.api.ApiServerKt",
                "--port",
                "0",
            ).redirectErrorStream(true)
                .apply {
                    environment().keys.removeIf { it.startsWith("MNETCAST_") }
                    if (level != null) environment()["MNETCAST_LOG_LEVEL"] = level
                }.start()
        private val output: BufferedReader = process.inputReader()
        private val client = HttpClient.newHttpClient()
        val startup: String = linesUntil("REST API on").last()
        private val base = startup.substringAfter("REST API on ")

        /** The output up to the first line with [text]. */
        fun linesUntil(text: String): List<String> {
            val lines = ArrayList<String>()
            while (lines.lastOrNull()?.contains(text) != true) {
                lines += output.readLine() ?: error("No '$text' in the output: $lines")
            }
            return lines
        }

        /** Sends a request; returns the response's session id and what was logged for it. */
        fun call(
            method: String,
            path: String,
            body: String = "",
            session: String? = null,
        ): Pair<String?, List<String>> {
            val request = HttpRequest.newBuilder(URI("$base$path")).method(method, BodyPublishers.ofString(body))
            if (session != null) request.header(SESSION_ID_HEADER, session)
            // The output is read while the server answers: it stops at a full pipe.
            val response = client.sendAsync(request.build(), HttpResponse.BodyHandlers.ofString())
            val lines = linesUntil("Completed $method")
            return response
                .join()
                .headers()
                .firstValue(SESSION_ID_HEADER)
                .orElse(null) to lines
        }

        override fun close() {
            client.close()
            process.destroy()
            process.waitFor()
        }
    }

    private val small = """{"topology": {"clusterCount": 1, "seed": 21},
        "state": {"streamCount": 5, "seed": 22}}"""

    private fun assertLogged(
        line: String,
        session: String,
        level: String,
        message: String,
    ) {
        assertTrue(line.startsWith("[$session] "), line)
        assertTrue(" $level " in line, line)
        assertTrue(message in line, line)
    }

    @Test
    fun `info logs the start and completion of every request under its session`() {
        Server(level = null).use { server ->
            assertLogged(server.startup, "no-session", "INFO", "REST API on http://127.0.0.1:")

            val (_, health) = server.call("GET", "/health")
            assertEquals(2, health.size, "$health")
            assertLogged(health[0], "no-session", "INFO", "Started GET /api/v1/health")
            assertLogged(health[1], "no-session", "INFO", "Completed GET /api/v1/health: 200 in ")

            // The id exists once the creation is routed: from there on, it is logged.
            val (created, creation) = server.call("POST", "/sessions", small)
            val id = assertNotNull(created)
            assertEquals(3, creation.size, "$creation")
            assertLogged(creation[0], "no-session", "INFO", "Started POST /api/v1/sessions")
            assertLogged(creation[1], id, "INFO", "Created the session: ")
            assertLogged(creation[2], id, "INFO", "Completed POST /api/v1/sessions: 200 in ")

            val (_, step) = server.call("POST", "/session/step", """{"actionIndex": 0}""", id)
            assertEquals(2, step.size, "$step")
            step.forEach { assertLogged(it, id, "INFO", "POST /api/v1/session/step") }

            // A refused request says why, on one line whatever the client put in it.
            val (_, refused) = server.call("GET", "/session/a%0Ab", session = id)
            assertEquals(3, refused.size, "$refused")
            assertLogged(refused[1], id, "WARN", "Refused with 404: A session has no resource 'a b'")
            assertLogged(refused[2], id, "INFO", "Completed GET /api/v1/session/a%0Ab: 404 in ")

            // The pooled threads do not keep the session.
            repeat(3) { server.call("GET", "/health").second.forEach { assertLogged(it, "no-session", "INFO", "/health") } }
        }
    }

    @Test
    fun `trace adds bodies and what the simulator did, under the session`() {
        Server(level = "trace").use { server ->
            val (created, creation) = server.call("POST", "/sessions", small)
            val id = assertNotNull(created)
            mapOf(
                "Generating topology" to "DEBUG",
                "Generated topology: Topology(" to "TRACE",
                "Generated streams: " to "TRACE",
                "Response body: {" to "TRACE",
            ).forEach { (message, level) ->
                assertLogged(assertNotNull(creation.find { message in it }, message), id, level, message)
            }
            val (_, step) = server.call("POST", "/session/step", """{"actionIndex": 0}""", id)
            step.forEach { assertTrue(it.startsWith("[$id] "), it) }
            assertLogged(step[1], id, "DEBUG", """Request body: {"actionIndex": 0}""")
            assertTrue(step.any { " TRACE " in it && "Transition: RewardBreakdown(" in it }, "$step")
        }
    }
}

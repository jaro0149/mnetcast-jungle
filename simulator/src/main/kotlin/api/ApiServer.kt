package sk.open.mnetcast.jungle.simulator.api

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import kotlinx.serialization.SerializationException
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction
import sk.open.mnetcast.jungle.simulator.settings.API_HOST_ENV
import sk.open.mnetcast.jungle.simulator.settings.API_PORT_ENV
import sk.open.mnetcast.jungle.simulator.settings.ApiSettings
import sk.open.mnetcast.jungle.simulator.settings.ApplicationSettings
import java.net.InetSocketAddress
import java.time.format.DateTimeParseException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors

/**
 * The REST API of the simulator: generates topologies and states, builds [sk.open.mnetcast.jungle.simulator.env.MulticastEnvironment]s
 * over them as sessions, and runs the RL workflow (observe, mask, apply) over HTTP. See `docs/rest-api-plan.md`
 * for the endpoint reference.
 *
 * Built on the JDK's own HTTP server and the project's `kotlinx-serialization-json`; every body is `application/json`.
 *
 * Example:
 * ```
 * val server = ApiServer()                      // 127.0.0.1:8080, settings from MNETCAST_* variables
 * // POST /api/v1/sessions {"topology": {"seed": 11}, "state": {"seed": 12}}
 * // POST /api/v1/sessions/{id}/step {"actionIndex": 42}
 * server.close()
 * ```
 *
 * @param host the address to bind to; `127.0.0.1` keeps the API local.
 * @param port the port to bind to; 0 picks a free one (read it back from [port]).
 * @property store the sessions; one per RL use case.
 * @property settings the configuration: the size of the server's request thread pool
 * ([sk.open.mnetcast.jungle.simulator.settings.ApiSettings.threads]) and what every session's environment is built from.
 */
class ApiServer(
    host: String = "127.0.0.1",
    port: Int = 8080,
    private val store: SessionStore = SessionStore(),
    private val settings: ApplicationSettings = ApplicationSettings.loadFromEnvironment(),
) : AutoCloseable {
    private val executor = Executors.newFixedThreadPool(settings.api.threads)
    private val http = HttpServer.create(InetSocketAddress(host, port), 0)

    /** The port the server is bound to; differs from the [port] argument when it was 0. */
    val port: Int get() = http.address.port

    init {
        http.executor = executor
        http.createContext("/", ::handle)
        http.start()
    }

    /** Stops the server; in-flight requests are dropped. */
    override fun close() {
        http.stop(0)
        executor.shutdown()
    }

    // ---------------------------------------------------------------- routing

    private fun handle(exchange: HttpExchange) {
        try {
            route(exchange)
        } catch (e: Exception) {
            respondError(exchange, e)
        } finally {
            exchange.close()
        }
    }

    private fun route(exchange: HttpExchange) {
        val segments =
            exchange.requestURI.path
                .split('/')
                .filter { it.isNotEmpty() }
        when {
            segments == API_ROOT + "health" -> {
                requireMethod(exchange, "GET")
                send(exchange, HealthInfo())
            }

            segments == API_ROOT + "settings" -> {
                requireMethod(exchange, "GET")
                send(exchange, settings)
            }

            segments.subList(0, minOf(3, segments.size)) == API_ROOT + "sessions" -> {
                sessions(exchange, segments.drop(3))
            }

            else -> {
                throw ApiException(404, "No route for ${exchange.requestMethod} ${exchange.requestURI.path}")
            }
        }
    }

    private fun sessions(
        exchange: HttpExchange,
        rest: List<String>,
    ) {
        if (rest.isEmpty()) {
            when (exchange.requestMethod) {
                "POST" -> {
                    val session = store.create(body(exchange), settings)
                    send(exchange, session.info())
                }

                "GET" -> {
                    send(exchange, store.list().map { it.info() })
                }

                else -> {
                    requireMethod(exchange, "GET", "POST")
                }
            }
            return
        }
        val session = store.get(rest[0])
        when (rest.size) {
            1 -> {
                when (exchange.requestMethod) {
                    "GET" -> {
                        send(exchange, session.info())
                    }

                    "DELETE" -> {
                        store.remove(session.id)
                        exchange.sendResponseHeaders(204, -1)
                    }

                    else -> {
                        requireMethod(exchange, "GET", "DELETE")
                    }
                }
            }

            2 -> {
                resource(exchange, session, rest[1])
            }

            3 -> {
                if (rest[1] == "streams") {
                    streamDetail(exchange, session, rest[2])
                } else {
                    throw ApiException(404, "No route for ${exchange.requestMethod} ${exchange.requestURI.path}")
                }
            }

            else -> {
                throw ApiException(404, "No route for ${exchange.requestMethod} ${exchange.requestURI.path}")
            }
        }
    }

    private fun resource(
        exchange: HttpExchange,
        session: SimulationSession,
        resource: String,
    ) {
        when (resource) {
            "topology" -> {
                requireMethod(exchange, "GET")
                send(exchange, session.topology.info())
            }

            "state" -> {
                requireMethod(exchange, "GET")
                send(exchange, session.stateInfo())
            }

            "streams" -> {
                requireMethod(exchange, "GET")
                send(exchange, session.streamsInfo())
            }

            "actions" -> {
                requireMethod(exchange, "GET")
                send(exchange, session.actionsInfo())
            }

            "observe" -> {
                requireMethod(exchange, "POST")
                send(exchange, session.observe().info())
            }

            "mask" -> {
                requireMethod(exchange, "POST")
                mask(exchange, session)
            }

            "step" -> {
                requireMethod(exchange, "POST")
                step(exchange, session)
            }

            "reward" -> {
                requireMethod(exchange, "POST")
                send(exchange, session.reward().info())
            }

            "calibrate" -> {
                requireMethod(exchange, "POST")
                calibrate(exchange, session)
            }

            else -> {
                throw ApiException(404, "No resource '$resource' of session ${session.id}")
            }
        }
    }

    // ---------------------------------------------------------------- handlers

    private fun mask(
        exchange: HttpExchange,
        session: SimulationSession,
    ) {
        val withReasons = query(exchange)["reasons"] == "true"
        send(
            exchange,
            if (withReasons) session.maskWithReasons().info() else MaskInfo(session.actionSpace.size, session.mask()),
        )
    }

    private fun step(
        exchange: HttpExchange,
        session: SimulationSession,
    ) {
        val request = body<StepRequest>(exchange)
        val action =
            when {
                request.actionIndex != null && request.action != null -> {
                    throw ApiException(400, "Give either 'actionIndex' or 'action', not both")
                }

                request.actionIndex != null -> {
                    actionAt(session, request.actionIndex)
                }

                request.action != null -> {
                    ActionCodec.parse(request.action)
                }

                else -> {
                    throw ApiException(400, "Give 'actionIndex' or 'action'")
                }
            }
        val transition = session.step(action, request.commit)
        send(exchange, session.transitionInfo(transition, request.commit))
    }

    private fun actionAt(
        session: SimulationSession,
        index: Int,
    ): EnvironmentAction {
        if (index !in 0 until session.actionSpace.size) {
            throw ApiException(400, "Action index $index is out of range 0..${session.actionSpace.size - 1}")
        }
        return session.actionSpace[index]
    }

    private fun calibrate(
        exchange: HttpExchange,
        session: SimulationSession,
    ) {
        val overrides = body<CalibrateRequest>(exchange)
        send(exchange, session.calibrate(calibrationOf(overrides, settings)).info())
    }

    private fun streamDetail(
        exchange: HttpExchange,
        session: SimulationSession,
        streamId: String,
    ) {
        requireMethod(exchange, "GET")
        val findings = query(exchange)["findings"] == "true"
        send(exchange, session.streamDetail(streamId, findings))
    }

    // ---------------------------------------------------------------- plumbing

    private inline fun <reified T> send(
        exchange: HttpExchange,
        value: T,
        status: Int = 200,
    ) {
        val bytes = apiJson.encodeToString(value).toByteArray(Charsets.UTF_8)
        exchange.responseHeaders["Content-Type"] = "application/json"
        exchange.sendResponseHeaders(status, bytes.size.toLong())
        exchange.responseBody.use { it.write(bytes) }
    }

    private inline fun <reified T> body(exchange: HttpExchange): T {
        val text = String(exchange.requestBody.readBytes(), Charsets.UTF_8)
        return if (text.isBlank()) apiJson.decodeFromString<T>("{}") else apiJson.decodeFromString<T>(text)
    }

    private fun query(exchange: HttpExchange): Map<String, String> =
        exchange.requestURI.query
            .orEmpty()
            .split('&')
            .filter { it.isNotBlank() }
            .associate { it.substringBefore('=') to it.substringAfter('=', "") }

    private fun requireMethod(
        exchange: HttpExchange,
        vararg allowed: String,
    ) {
        if (exchange.requestMethod !in allowed) {
            exchange.responseHeaders["Allow"] = allowed.joinToString(", ")
            throw ApiException(405, "Method ${exchange.requestMethod} is not allowed here; use ${allowed.joinToString(" or ")}")
        }
    }

    private fun respondError(
        exchange: HttpExchange,
        e: Exception,
    ) {
        val status: Int
        val message: String
        when (e) {
            is ApiException -> {
                status = e.status
                message = e.message ?: "Error"
            }

            is SerializationException -> {
                status = 400
                message = "Malformed JSON: ${e.message}"
            }

            is IllegalArgumentException -> {
                status = 400
                message = e.message ?: "Bad request"
            }

            is NoSuchElementException -> {
                status = 404
                message = e.message ?: "Not found"
            }

            is IndexOutOfBoundsException -> {
                status = 400
                message = e.message ?: "Index out of range"
            }

            is DateTimeParseException -> {
                status = 400
                message = "Bad duration: ${e.message}"
            }

            else -> {
                e.printStackTrace()
                status = 500
                message = "Internal error: ${e.javaClass.simpleName}: ${e.message}"
            }
        }
        runCatching { send(exchange, ApiError(status, message), status) }
    }

    private companion object {
        val API_ROOT = listOf("api", "v1")
    }
}

/** An error the API answers with its [status]. */
internal class ApiException(
    val status: Int,
    message: String,
) : RuntimeException(message)

/**
 * Starts the API from the command line:
 *
 * ```
 * ./gradlew run --args="--port 8080"
 * ```
 *
 * The host and port default to the [ApiSettings] of the process's `MNETCAST_*` variables (`MNETCAST_API_HOST`,
 * `MNETCAST_API_PORT`, default `127.0.0.1:8080`); the command line overrides them. The environment's components come
 * from the same variables (see the README).
 */
fun main(args: Array<String>) {
    val settings = ApplicationSettings.loadFromEnvironment()
    var host = settings.api.host
    var port = settings.api.port
    var i = 0
    while (i < args.size) {
        when (args[i]) {
            "--host" -> {
                host = args.getOrNull(i + 1) ?: usage()
                i++
            }

            "--port" -> {
                port = args.getOrNull(i + 1)?.toIntOrNull() ?: usage()
                i++
            }

            else -> {
                usage()
            }
        }
        i++
    }
    val server = ApiServer(host = host, port = port, settings = settings)
    println("mnetcast simulator REST API on http://$host:${server.port}/api/v1")
    val stopped = CountDownLatch(1)
    Runtime.getRuntime().addShutdownHook(
        Thread {
            server.close()
            stopped.countDown()
        },
    )
    stopped.await()
}

private fun usage(): Nothing {
    System.err.println("Usage: run [--host HOST] [--port PORT]; the defaults come from the $API_HOST_ENV and $API_PORT_ENV settings")
    kotlin.system.exitProcess(2)
}

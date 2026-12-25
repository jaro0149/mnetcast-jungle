package sk.open.mnetcast.jungle.simulator.api

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import kotlinx.serialization.SerializationException
import org.tinylog.kotlin.Logger
import sk.open.mnetcast.jungle.simulator.api.dto.ApiError
import sk.open.mnetcast.jungle.simulator.api.dto.apiJson
import sk.open.mnetcast.jungle.simulator.api.http.ApiException
import sk.open.mnetcast.jungle.simulator.api.http.namedSession
import sk.open.mnetcast.jungle.simulator.api.http.sendText
import sk.open.mnetcast.jungle.simulator.api.route.ApiRoutes
import sk.open.mnetcast.jungle.simulator.api.session.SessionStore
import sk.open.mnetcast.jungle.simulator.logging.onOneLine
import sk.open.mnetcast.jungle.simulator.logging.withLogSession
import sk.open.mnetcast.jungle.simulator.settings.API_HOST_ENV
import sk.open.mnetcast.jungle.simulator.settings.API_PORT_ENV
import sk.open.mnetcast.jungle.simulator.settings.ApiSettings
import sk.open.mnetcast.jungle.simulator.settings.ApplicationSettings
import java.net.InetSocketAddress
import java.time.format.DateTimeParseException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import kotlin.reflect.KClass

/**
 * The REST API of the simulator: generates topologies and states, builds [sk.open.mnetcast.jungle.simulator.env.MulticastEnvironment]s
 * over them as sessions, and runs the RL workflow (observe, mask, apply) over HTTP. See the
 * REST API section of `simulator/README.md` for the endpoints; the routes start at [ApiRoutes].
 *
 * Built on the JDK's own HTTP server and the project's `kotlinx-serialization-json`; every body is `application/json`.
 *
 * Example:
 * ```
 * val server = ApiServer()                      // 127.0.0.1:8080, settings from MNETCAST_* variables
 * // POST /api/v1/sessions {"topology": {"seed": 11}, "state": {"seed": 12}}
 * //   -> Session-Id response header, sent back as a request header from then on
 * // POST /api/v1/session/step {"actionIndex": 42}
 * server.close()
 * ```
 *
 * @param host the address to bind to; `127.0.0.1` keeps the API local.
 * @param port the port to bind to; 0 picks a free one (read it back from [port]).
 * @param store the sessions; one per RL use case.
 * @param settings the configuration: the size of the server's request thread pool
 * ([sk.open.mnetcast.jungle.simulator.settings.ApiSettings.threads]) and what every session's environment is built from.
 */
class ApiServer(
    host: String = "127.0.0.1",
    port: Int = 8080,
    store: SessionStore = SessionStore(),
    settings: ApplicationSettings = ApplicationSettings.loadFromEnvironment(),
) : AutoCloseable {
    private val routes = ApiRoutes(store, settings)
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

    /**
     * Answers one request and logs its start and completion. The log lines carry the session the request names, or the
     * one it creates from there on.
     */
    private fun handle(exchange: HttpExchange) {
        val start = System.nanoTime()
        // The raw URI is percent-encoded, so it stays on one line.
        val request = "${exchange.requestMethod} ${exchange.requestURI}"
        withLogSession(exchange.namedSession()) {
            Logger.info { "Started $request" }
            try {
                routes.handle(exchange)
            } catch (e: Exception) {
                respondError(exchange, e)
            } finally {
                val status = exchange.responseCode.takeIf { it > 0 } ?: "no response"
                Logger.info { "Completed $request: $status in ${(System.nanoTime() - start) / 1_000_000} ms" }
                exchange.close()
            }
        }
    }

    /** Answers [e] with the error its type maps to in [ERROR_RESPONSES]; anything unknown is a 500. */
    private fun respondError(
        exchange: HttpExchange,
        e: Exception,
    ) {
        val responder = ERROR_RESPONSES.entries.firstOrNull { it.key.isInstance(e) }?.value
        val error =
            if (responder != null) {
                responder(e).also { Logger.warn { "Refused with ${it.status}: ${it.message.onOneLine()}" } }
            } else {
                Logger.error(e, "Internal error")
                ApiError(500, "Internal error: ${e.javaClass.simpleName}: ${e.message}")
            }
        runCatching { sendText(exchange, apiJson.encodeToString(error), error.status) }
            .onFailure { Logger.debug { "The error could not be sent: $it" } }
    }

    private companion object {
        /**
         * The known exceptions and how each becomes an [ApiError], scanned in order: a subclass matches its most
         * specific entry first (`SerializationException` before `IllegalArgumentException`, which it extends).
         */
        private val ERROR_RESPONSES: Map<KClass<out Exception>, (Exception) -> ApiError> =
            linkedMapOf(
                ApiException::class to { ApiError((it as ApiException).status, it.message ?: "Error") },
                SerializationException::class to { ApiError(400, "Malformed JSON: ${it.message}") },
                IllegalArgumentException::class to { ApiError(400, it.message ?: "Bad request") },
                NoSuchElementException::class to { ApiError(404, it.message ?: "Not found") },
                IndexOutOfBoundsException::class to { ApiError(400, it.message ?: "Index out of range") },
                DateTimeParseException::class to { ApiError(400, "Bad duration: ${it.message}") },
            )
    }
}

/**
 * Starts the API from the command line:
 *
 * ```
 * ./gradlew run --args="--port 8080"
 * ```
 *
 * The host and port default to the [ApiSettings] of the process's `MNETCAST_*` variables (`MNETCAST_API_HOST`,
 * `MNETCAST_API_PORT`, default `127.0.0.1:8080`); the command line overrides them. The environment's components come
 * from the same variables (see `simulator/README.md`). The startup message logs the API as an `http://` link for the operator;
 * the local API speaks plain HTTP by design.
 */
@Suppress("HttpUrlsUsage")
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
    Logger.info { "mnetcast simulator REST API on http://$host:${server.port}/api/v1" }
    Logger.debug { "Settings: $settings" }
    val stopped = CountDownLatch(1)
    Runtime.getRuntime().addShutdownHook(
        Thread {
            server.close()
            Logger.info("REST API stopped")
            stopped.countDown()
        },
    )
    stopped.await()
}

private fun usage(): Nothing {
    Logger.error { "Usage: run [--host HOST] [--port PORT]; the defaults come from the $API_HOST_ENV and $API_PORT_ENV settings" }
    kotlin.system.exitProcess(2)
}

package sk.open.mnetcast.jungle.simulator.settings

import kotlinx.serialization.Serializable

/**
 * Where the REST API listens and how many requests it serves at once. `./gradlew run` binds to the host and port
 * here; the command line's `--host` and `--port` override them.
 *
 * @property host the address to bind to; `127.0.0.1` keeps the API local.
 * @property port the port to bind to.
 * @property threads the size of the server's request-handling thread pool; at least 1.
 */
@Serializable
data class ApiSettings(
    val host: String = "127.0.0.1",
    val port: Int = 8080,
    val threads: Int = 16,
) {
    init {
        require(threads >= 1) { "The API thread pool must have at least one thread" }
    }
}

/** Environment variable controlling the API port, for example `MNETCAST_API_PORT=9090`. */
const val API_PORT_ENV = "MNETCAST_API_PORT"

/** Environment variable controlling the API host, for example `MNETCAST_API_HOST=0.0.0.0`. */
const val API_HOST_ENV = "MNETCAST_API_HOST"

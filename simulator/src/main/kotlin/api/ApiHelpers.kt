package sk.open.mnetcast.jungle.simulator.api

import com.sun.net.httpserver.HttpExchange
import kotlinx.serialization.json.Json

/** An error the API answers with its [status]. */
internal class ApiException(
    val status: Int,
    message: String,
) : RuntimeException(message)

/** The path prefix every API route lives under. */
internal val API_ROOT = listOf("api", "v1")

/** The header naming the session: in requests the one to work on, in responses the one that answered. */
internal const val SESSION_ID_HEADER = "Session-Id"

/** The 404 for a path no route matched. */
internal fun noRoute(exchange: HttpExchange): ApiException =
    ApiException(404, "No route for ${exchange.requestMethod} ${exchange.requestURI.path}")

/**
 * The JSON format of the REST API: unknown fields are ignored, defaults are written out, so a client sees every
 * field of a response.
 */
val apiJson: Json =
    Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
    }

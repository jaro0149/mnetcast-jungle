package sk.open.mnetcast.jungle.simulator.api.http

import com.sun.net.httpserver.HttpExchange
import kotlinx.serialization.SerializationException
import org.tinylog.kotlin.Logger
import sk.open.mnetcast.jungle.simulator.api.dto.apiJson
import sk.open.mnetcast.jungle.simulator.logging.onOneLine

/**
 * One request on its way to a handler: the [exchange] it arrived on and the path segments below the route level that
 * picked it, e.g. `["streams", "abc"]` for stream `abc` of a session.
 *
 * @property exchange the JDK's exchange, for reading the request and writing the response.
 * @property path the path segments below the route level that picked this request.
 */
internal class ApiRequest(
    val exchange: HttpExchange,
    val path: List<String>,
) {
    /** The request's method. */
    val method: String = exchange.requestMethod

    /** The URL's query parameters. */
    val query: Map<String, String> =
        exchange.requestURI.query
            .orEmpty()
            .split('&')
            .filter(String::isNotBlank)
            .associate { it.substringBefore('=') to it.substringAfter('=', "") }

    /** Throws a 405 unless the method is one of [allowed], listing them in the `Allow` header. */
    fun requireMethod(vararg allowed: String) {
        if (method !in allowed) {
            exchange.responseHeaders["Allow"] = allowed.joinToString(", ")
            throw ApiException(405, "Method $method is not allowed here; use ${allowed.joinToString(" or ")}")
        }
    }

    /** The session id in the [SESSION_ID_HEADER]; throws a 400 when it is missing or blank. */
    fun sessionId(): String = exchange.namedSession() ?: throw ApiException(400, "Missing the $SESSION_ID_HEADER header")

    /** Names the session [id] in the [SESSION_ID_HEADER] of the response, whatever is sent afterwards. */
    fun respondWithSession(id: String) {
        exchange.responseHeaders[SESSION_ID_HEADER] = id
    }

    /** Answers 204 with no body. */
    fun noContent() {
        exchange.sendResponseHeaders(204, -1)
    }
}

/** The session id in the request's [SESSION_ID_HEADER]; `null` when it is missing or blank. */
internal fun HttpExchange.namedSession(): String? = requestHeaders.getFirst(SESSION_ID_HEADER)?.trim()?.ifEmpty { null }

/** Writes [text] as the `application/json` response body with [status]. */
internal fun sendText(
    exchange: HttpExchange,
    text: String,
    status: Int,
) {
    val bytes = text.toByteArray(Charsets.UTF_8)
    Logger.debug { "Responding with $status, ${bytes.size} bytes" }
    Logger.trace { "Response body: ${text.onOneLine()}" }
    exchange.responseHeaders["Content-Type"] = "application/json"
    exchange.sendResponseHeaders(status, bytes.size.toLong())
    exchange.responseBody.use { it.write(bytes) }
}

/**
 * Sends [value] as the JSON response body with [status]. A value that JSON cannot hold (e.g. an infinite number) is the
 * server's fault, not the client's: it throws an [IllegalStateException], which the server answers with a 500.
 */
internal inline fun <reified T> ApiRequest.send(
    value: T,
    status: Int = 200,
) {
    val text =
        try {
            apiJson.encodeToString(value)
        } catch (e: SerializationException) {
            throw IllegalStateException("The response cannot be written as JSON", e)
        }
    sendText(exchange, text, status)
}

/** Decodes the request body as JSON into [T]; a blank body decodes `{}`. */
internal inline fun <reified T> ApiRequest.body(): T {
    val text = String(exchange.requestBody.readBytes(), Charsets.UTF_8)
    Logger.debug { "Request body: ${text.onOneLine()}" }
    return if (text.isBlank()) apiJson.decodeFromString<T>("{}") else apiJson.decodeFromString<T>(text)
}

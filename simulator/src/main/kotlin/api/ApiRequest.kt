package sk.open.mnetcast.jungle.simulator.api

import com.sun.net.httpserver.HttpExchange

/**
 * One request on its way to a handler: the [exchange] it arrived on and the path segments below the route level that
 * picked it, e.g. `["abc", "state"]` for the resources of session `abc`.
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

    /** Answers 204 with no body. */
    fun noContent() {
        exchange.sendResponseHeaders(204, -1)
    }
}

/** Writes [text] as the `application/json` response body with [status]. */
internal fun sendText(
    exchange: HttpExchange,
    text: String,
    status: Int,
) {
    val bytes = text.toByteArray(Charsets.UTF_8)
    exchange.responseHeaders["Content-Type"] = "application/json"
    exchange.sendResponseHeaders(status, bytes.size.toLong())
    exchange.responseBody.use { it.write(bytes) }
}

/** Sends [value] as the JSON response body with [status]. */
internal inline fun <reified T> ApiRequest.send(
    value: T,
    status: Int = 200,
) {
    sendText(exchange, apiJson.encodeToString(value), status)
}

/** Decodes the request body as JSON into [T]; a blank body decodes `{}`. */
internal inline fun <reified T> ApiRequest.body(): T {
    val text = String(exchange.requestBody.readBytes(), Charsets.UTF_8)
    return if (text.isBlank()) apiJson.decodeFromString<T>("{}") else apiJson.decodeFromString<T>(text)
}

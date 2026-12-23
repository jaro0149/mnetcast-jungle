package sk.open.mnetcast.jungle.simulator.api.route

import com.sun.net.httpserver.HttpExchange
import sk.open.mnetcast.jungle.simulator.api.dto.HealthInfo
import sk.open.mnetcast.jungle.simulator.api.http.API_ROOT
import sk.open.mnetcast.jungle.simulator.api.http.ApiException
import sk.open.mnetcast.jungle.simulator.api.http.ApiRequest
import sk.open.mnetcast.jungle.simulator.api.http.noRoute
import sk.open.mnetcast.jungle.simulator.api.http.send
import sk.open.mnetcast.jungle.simulator.api.session.SessionStore
import sk.open.mnetcast.jungle.simulator.settings.ApplicationSettings

/**
 * The top-level routes of the API: the first path segment below the [API_ROOT] picks the handler — `health` and
 * `settings` answer here, `sessions` and everything under `session` go to [SessionRoutes].
 *
 * @param store the sessions every request works on.
 * @param settings the configuration new sessions are built from.
 */
internal class ApiRoutes(
    store: SessionStore,
    settings: ApplicationSettings,
) {
    private val sessions = SessionRoutes(store, settings)

    /** The first path segment and the handler for it. */
    private val routes: Map<String, (ApiRequest) -> Unit> =
        mapOf(
            "health" to {
                it.requireMethod("GET")
                it.send(HealthInfo())
            },
            "settings" to {
                it.requireMethod("GET")
                it.send(settings)
            },
            "sessions" to sessions::handleCollection,
            "session" to sessions::handleSession,
        )

    /** Routes one request; a path nothing matches throws [ApiException], which the server answers with its status. */
    fun handle(exchange: HttpExchange) {
        val segments =
            exchange.requestURI.path
                .split('/')
                .filter(String::isNotEmpty)
        if (segments.take(API_ROOT.size) != API_ROOT) throw noRoute(exchange)
        val path = segments.drop(API_ROOT.size)
        val handler = routes[path.firstOrNull()] ?: throw noRoute(exchange)
        handler(ApiRequest(exchange, path.drop(1)))
    }
}

package sk.open.mnetcast.jungle.simulator.api.route

import sk.open.mnetcast.jungle.simulator.api.dto.SessionEntry
import sk.open.mnetcast.jungle.simulator.api.http.ApiRequest
import sk.open.mnetcast.jungle.simulator.api.http.SESSION_ID_HEADER
import sk.open.mnetcast.jungle.simulator.api.http.body
import sk.open.mnetcast.jungle.simulator.api.http.noRoute
import sk.open.mnetcast.jungle.simulator.api.http.send
import sk.open.mnetcast.jungle.simulator.api.session.SessionStore
import sk.open.mnetcast.jungle.simulator.api.session.SimulationSession
import sk.open.mnetcast.jungle.simulator.logging.logSession
import sk.open.mnetcast.jungle.simulator.settings.ApplicationSettings
import java.util.UUID

/**
 * The session routes: the collection under `/sessions` ([handleCollection]) and, under `/session`, the one session the
 * request's [SESSION_ID_HEADER] names ([handleSession]) with its [SessionResources].
 *
 * Every response about one session carries its id in the same header, error responses included.
 *
 * @property store the sessions.
 * @property settings the configuration new sessions are built from, unless their create request overrides it.
 */
internal class SessionRoutes(
    private val store: SessionStore,
    private val settings: ApplicationSettings,
) {
    private val resources = SessionResources()

    /** The methods of `/sessions`: listing and creating. */
    private val collection: Map<String, (ApiRequest) -> Unit> =
        mapOf(
            "GET" to { it.send(store.list().map { session -> SessionEntry(session.id, session.info()) }) },
            "POST" to {
                // Chosen here, so that the log of the creation carries it already.
                val id = UUID.randomUUID().toString()
                logSession = id
                val session = store.create(it.body(), settings, id)
                it.respondWithSession(session.id)
                it.send(session.info())
            },
        )

    /** The methods of `/session` itself: reading and dropping it. */
    private val single: Map<String, (ApiRequest, SimulationSession) -> Unit> =
        mapOf(
            "GET" to { request, session -> request.send(session.info()) },
            "DELETE" to { request, session ->
                store.remove(session.id)
                request.noContent()
            },
        )

    /** Routes one request to `/sessions`; there is nothing below it. */
    fun handleCollection(request: ApiRequest) {
        if (request.path.isNotEmpty()) throw noRoute(request.exchange)
        request.requireMethod("GET", "POST")
        collection.getValue(request.method)(request)
    }

    /** Routes one request at or below `/session`; [ApiRequest.path] holds what follows that segment. */
    fun handleSession(request: ApiRequest) {
        val session = store.get(request.sessionId())
        request.respondWithSession(session.id)
        val path = request.path
        when (path.size) {
            0 -> {
                request.requireMethod("GET", "DELETE")
                single.getValue(request.method)(request, session)
            }

            1 -> {
                resources.handle(request, session, path[0])
            }

            2 -> {
                if (path[0] == "streams") resources.streamDetail(request, session, path[1]) else throw noRoute(request.exchange)
            }

            else -> {
                throw noRoute(request.exchange)
            }
        }
    }
}

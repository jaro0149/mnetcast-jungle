package sk.open.mnetcast.jungle.simulator.api

import sk.open.mnetcast.jungle.simulator.settings.ApplicationSettings

/**
 * The routes under `/sessions`: the collection itself ([collection]), one session ([single]) and, below it, the
 * session's [SessionResources].
 *
 * @property store the sessions.
 * @property settings the configuration new sessions are built from.
 */
internal class SessionRoutes(
    private val store: SessionStore,
    private val settings: ApplicationSettings,
) {
    private val resources = SessionResources(settings)

    /** The methods of `/sessions` itself: listing and creating. */
    private val collection: Map<String, (ApiRequest) -> Unit> =
        mapOf(
            "GET" to { it.send(store.list().map { session -> session.info() }) },
            "POST" to { it.send(store.create(it.body(), settings).info()) },
        )

    /** The methods of one `/sessions/{id}`: reading and dropping it. */
    private val single: Map<String, (ApiRequest, SimulationSession) -> Unit> =
        mapOf(
            "GET" to { request, session -> request.send(session.info()) },
            "DELETE" to { request, session ->
                store.remove(session.id)
                request.noContent()
            },
        )

    /** Routes one request below `/sessions`; [ApiRequest.path] holds what follows that segment. */
    fun handle(request: ApiRequest) {
        val path = request.path
        if (path.isEmpty()) {
            request.requireMethod("GET", "POST")
            collection.getValue(request.method)(request)
            return
        }
        val session = store.get(path[0])
        if (path.size == 1) {
            request.requireMethod("GET", "DELETE")
            single.getValue(request.method)(request, session)
            return
        }
        when (path.size) {
            2 -> resources.handle(request, session, path[1])
            3 -> if (path[1] == "streams") resources.streamDetail(request, session, path[2]) else throw noRoute(request.exchange)
            else -> throw noRoute(request.exchange)
        }
    }
}

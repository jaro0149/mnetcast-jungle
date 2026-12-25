package sk.open.mnetcast.jungle.simulator.api.route

import sk.open.mnetcast.jungle.simulator.api.dto.ActionCodec
import sk.open.mnetcast.jungle.simulator.api.dto.MaskInfo
import sk.open.mnetcast.jungle.simulator.api.dto.StepRequest
import sk.open.mnetcast.jungle.simulator.api.http.ApiException
import sk.open.mnetcast.jungle.simulator.api.http.ApiRequest
import sk.open.mnetcast.jungle.simulator.api.http.body
import sk.open.mnetcast.jungle.simulator.api.http.send
import sk.open.mnetcast.jungle.simulator.api.session.SimulationSession
import sk.open.mnetcast.jungle.simulator.api.session.calibrationOf
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction

/**
 * The resources of one session, keyed by the name they carry in the path: what inspects the session
 * (`GET settings|topology|state|streams|actions`), what the RL loop runs on it
 * (`POST observe|mask|step|reset|reward|calibrate`), and one stream's detail below `streams`.
 */
internal class SessionResources {
    /** One resource route: the methods it answers and the procedure running them. */
    private class Route(
        val methods: List<String>,
        val handler: (ApiRequest, SimulationSession) -> Unit,
    )

    private val routes: Map<String, Route> =
        mapOf(
            "settings" to Route(listOf("GET"), ::settings),
            "topology" to Route(listOf("GET"), ::topology),
            "state" to Route(listOf("GET"), ::state),
            "streams" to Route(listOf("GET"), ::streams),
            "actions" to Route(listOf("GET"), ::actions),
            "observe" to Route(listOf("POST"), ::observe),
            "mask" to Route(listOf("POST"), ::mask),
            "step" to Route(listOf("POST"), ::step),
            "reset" to Route(listOf("POST"), ::reset),
            "reward" to Route(listOf("POST"), ::reward),
            "calibrate" to Route(listOf("POST"), ::calibrate),
        )

    /** Runs the [resource] of [session]; 404 when the session has no such resource. */
    fun handle(
        request: ApiRequest,
        session: SimulationSession,
        resource: String,
    ) {
        val route = routes[resource] ?: throw ApiException(404, "A session has no resource '$resource'")
        request.requireMethod(*route.methods.toTypedArray())
        route.handler(request, session)
    }

    /** One stream's detail: `GET /session/streams/{streamId}`, `?findings=true` for the full findings. */
    fun streamDetail(
        request: ApiRequest,
        session: SimulationSession,
        streamId: String,
    ) {
        request.requireMethod("GET")
        request.send(session.streamDetail(streamId, request.query["findings"] == "true"))
    }

    private fun settings(
        request: ApiRequest,
        session: SimulationSession,
    ) {
        request.send(session.settings)
    }

    private fun topology(
        request: ApiRequest,
        session: SimulationSession,
    ) {
        request.send(session.topology.info())
    }

    private fun state(
        request: ApiRequest,
        session: SimulationSession,
    ) {
        request.send(session.stateInfo())
    }

    private fun streams(
        request: ApiRequest,
        session: SimulationSession,
    ) {
        request.send(session.streamsInfo())
    }

    private fun actions(
        request: ApiRequest,
        session: SimulationSession,
    ) {
        request.send(session.actionsInfo())
    }

    private fun observe(
        request: ApiRequest,
        session: SimulationSession,
    ) {
        request.send(session.observe().info())
    }

    private fun mask(
        request: ApiRequest,
        session: SimulationSession,
    ) {
        val withReasons = request.query["reasons"] == "true"
        request.send(
            if (withReasons) session.maskWithReasons().info() else MaskInfo(session.actionSpace.size, session.mask().toList()),
        )
    }

    private fun step(
        request: ApiRequest,
        session: SimulationSession,
    ) {
        val step = request.body<StepRequest>()
        val action =
            when {
                step.actionIndex != null && step.action != null -> {
                    throw ApiException(400, "Give either 'actionIndex' or 'action', not both")
                }

                step.actionIndex != null -> {
                    actionAt(session, step.actionIndex)
                }

                step.action != null -> {
                    ActionCodec.parse(step.action)
                }

                else -> {
                    throw ApiException(400, "Give 'actionIndex' or 'action'")
                }
            }
        val transition = session.step(action, step.commit)
        request.send(session.transitionInfo(transition, step.commit))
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

    private fun reset(
        request: ApiRequest,
        session: SimulationSession,
    ) {
        session.reset()
        request.send(session.info())
    }

    private fun reward(
        request: ApiRequest,
        session: SimulationSession,
    ) {
        request.send(session.reward().info())
    }

    private fun calibrate(
        request: ApiRequest,
        session: SimulationSession,
    ) {
        request.send(session.calibrate(calibrationOf(request.body(), session.settings.environment.calibration)).info())
    }
}

package sk.open.mnetcast.jungle.simulator.api.dto

import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonPrimitive
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.MoveRendezvousPoint
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.NoOp
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.RemoveRpfOverride
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.SetBidirectional
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.SetMofrr
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.SetRpfOverride
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.SetSptThreshold
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.UseSourceTree
import sk.open.mnetcast.jungle.simulator.runtime.RpfOverride
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import kotlin.reflect.KClass

/** Maps [EnvironmentAction]s to and from the JSON of the REST API (see [ActionInfo]). */
object ActionCodec {
    /**
     * How one action class is read from and written to JSON; its `type` is the class's simple name.
     *
     * @property parse reads the action's arguments from its JSON object.
     * @property arguments fills the action's arguments into an [ActionInfo] that carries only its index and type.
     */
    private class ActionType<A : EnvironmentAction>(
        val actionClass: KClass<A>,
        val parse: (JsonObject) -> A,
        val arguments: ActionInfo.(A) -> ActionInfo,
    ) {
        val name: String = requireNotNull(actionClass.simpleName) { "An action class must have a name" }

        fun info(
            index: Int,
            action: EnvironmentAction,
        ): ActionInfo = ActionInfo(index, name).arguments(actionClass.java.cast(action))
    }

    private inline fun <reified A : EnvironmentAction> actionType(
        noinline parse: (JsonObject) -> A,
        noinline arguments: ActionInfo.(A) -> ActionInfo = { this },
    ) = ActionType(A::class, parse, arguments)

    private val actionTypes =
        listOf(
            actionType({ NoOp }),
            actionType({ UseSourceTree(string(it, "streamId")) }) { copy(streamId = it.streamId) },
            actionType({ MoveRendezvousPoint(string(it, "streamId"), string(it, "rendezvousPoint")) }) {
                copy(streamId = it.streamId, rendezvousPoint = it.rendezvousPoint)
            },
            actionType({ SetBidirectional(string(it, "streamId"), enabled(it)) }) {
                copy(streamId = it.streamId, enabled = it.enabled)
            },
            actionType({ SetMofrr(string(it, "router"), enabled(it)) }) { copy(router = it.router, enabled = it.enabled) },
            actionType({ SetSptThreshold(string(it, "router"), threshold(it)) }) {
                copy(router = it.router, threshold = it.threshold)
            },
            actionType({ SetRpfOverride(RpfOverride(string(it, "router"), string(it, "upstream"), string(it, "neighbor"))) }) {
                copy(router = it.override.router, upstream = it.override.upstream, neighbor = it.override.neighbor)
            },
            actionType({ RemoveRpfOverride(string(it, "router"), string(it, "upstream")) }) {
                copy(router = it.router, upstream = it.upstream)
            },
        )

    private val byName: Map<String, ActionType<*>> = actionTypes.associateBy { it.name }

    private val byClass: Map<KClass<out EnvironmentAction>, ActionType<*>> = actionTypes.associateBy { it.actionClass }

    /** [parse] of an action's JSON. @throws IllegalArgumentException when the type or an argument is missing or wrong. */
    fun parse(element: JsonElement): EnvironmentAction {
        val json = element as? JsonObject ?: throw IllegalArgumentException("An action must be a JSON object")
        val type = string(json, "type")
        val actionType = byName[type] ?: throw IllegalArgumentException("Unknown action type '$type'")
        return actionType.parse(json)
    }

    /** [action] as an [ActionInfo] numbered [index]. */
    fun info(
        index: Int,
        action: EnvironmentAction,
    ): ActionInfo {
        val actionType = checkNotNull(byClass[action::class]) { "No JSON form for action ${action::class.simpleName}" }
        return actionType.info(index, action)
    }

    /** The `threshold` argument: a bandwidth in bit/s or with a unit, `null` for "never switch"; the field must be present. */
    private fun threshold(json: JsonObject): Bandwidth? {
        val element = json["threshold"] ?: throw IllegalArgumentException("SetSptThreshold needs a 'threshold' (null = never switch)")
        if (element is JsonNull) return null
        return QuantityStrings.bandwidth(element)
    }

    private fun string(
        json: JsonObject,
        field: String,
    ): String {
        val value = json[field]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() }
        return requireNotNull(value) { "Action ${json["type"] ?: "?"}: '$field' must be a non-blank string" }
    }

    /** The `enabled` argument of the actions that toggle something. */
    private fun enabled(json: JsonObject): Boolean =
        when (json["enabled"]?.jsonPrimitive?.contentOrNull) {
            "true" -> true
            "false" -> false
            else -> throw IllegalArgumentException("Action ${json["type"] ?: "?"}: 'enabled' must be true or false")
        }
}

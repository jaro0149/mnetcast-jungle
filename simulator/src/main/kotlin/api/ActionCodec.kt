package sk.open.mnetcast.jungle.simulator.api

import kotlinx.serialization.Serializable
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

/**
 * One action as the API writes and reads it: `type` names the action (the [EnvironmentAction] class name), the other
 * fields are its arguments, only those the action has:
 *
 * | `type`                | arguments                                       |
 * |-----------------------|-------------------------------------------------|
 * | `NoOp`                | none                                            |
 * | `UseSourceTree`       | `streamId`                                      |
 * | `MoveRendezvousPoint` | `streamId`, `rendezvousPoint`                   |
 * | `SetBidirectional`    | `streamId`, `enabled`                           |
 * | `SetMofrr`            | `router`, `enabled`                             |
 * | `SetSptThreshold`     | `router`, `threshold` (`null` = never switch)   |
 * | `SetRpfOverride`      | `router`, `upstream`, `neighbor`                |
 * | `RemoveRpfOverride`   | `router`, `upstream`                            |
 *
 * @property index the action's number in the [sk.open.mnetcast.jungle.simulator.env.ActionSpace]; -1 when it is
 * reported outside the space (an explicit action that the space does not number).
 * @property type the action's class name.
 */
@Serializable
data class ActionInfo(
    val index: Int,
    val type: String,
    val streamId: String? = null,
    val rendezvousPoint: String? = null,
    val router: String? = null,
    val enabled: Boolean? = null,
    @Serializable(with = BandwidthCodec::class)
    val threshold: Bandwidth? = null,
    val upstream: String? = null,
    val neighbor: String? = null,
)

/** Maps [EnvironmentAction]s to and from the JSON of the REST API (see [ActionInfo]). */
object ActionCodec {
    /** [parse] of an action's JSON. @throws IllegalArgumentException when the type or an argument is missing or wrong. */
    fun parse(element: JsonElement): EnvironmentAction {
        val json = element as? JsonObject ?: throw IllegalArgumentException("An action must be a JSON object")
        return when (val type = string(json, "type")) {
            "NoOp" -> NoOp
            "UseSourceTree" -> UseSourceTree(string(json, "streamId"))
            "MoveRendezvousPoint" -> MoveRendezvousPoint(string(json, "streamId"), string(json, "rendezvousPoint"))
            "SetBidirectional" -> SetBidirectional(string(json, "streamId"), enabled(json))
            "SetMofrr" -> SetMofrr(string(json, "router"), enabled(json))
            "SetSptThreshold" -> SetSptThreshold(string(json, "router"), threshold(json))
            "SetRpfOverride" -> SetRpfOverride(RpfOverride(string(json, "router"), string(json, "upstream"), string(json, "neighbor")))
            "RemoveRpfOverride" -> RemoveRpfOverride(string(json, "router"), string(json, "upstream"))
            else -> throw IllegalArgumentException("Unknown action type '$type'")
        }
    }

    /** [action] as an [ActionInfo] numbered [index]. */
    fun info(
        index: Int,
        action: EnvironmentAction,
    ): ActionInfo =
        when (action) {
            NoOp -> {
                ActionInfo(index, "NoOp")
            }

            is UseSourceTree -> {
                ActionInfo(index, "UseSourceTree", streamId = action.streamId)
            }

            is MoveRendezvousPoint -> {
                ActionInfo(index, "MoveRendezvousPoint", streamId = action.streamId, rendezvousPoint = action.rendezvousPoint)
            }

            is SetBidirectional -> {
                ActionInfo(index, "SetBidirectional", streamId = action.streamId, enabled = action.enabled)
            }

            is SetMofrr -> {
                ActionInfo(index, "SetMofrr", router = action.router, enabled = action.enabled)
            }

            is SetSptThreshold -> {
                ActionInfo(index, "SetSptThreshold", router = action.router, threshold = action.threshold)
            }

            is SetRpfOverride -> {
                ActionInfo(
                    index,
                    "SetRpfOverride",
                    router = action.override.router,
                    upstream = action.override.upstream,
                    neighbor = action.override.neighbor,
                )
            }

            is RemoveRpfOverride -> {
                ActionInfo(index, "RemoveRpfOverride", router = action.router, upstream = action.upstream)
            }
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

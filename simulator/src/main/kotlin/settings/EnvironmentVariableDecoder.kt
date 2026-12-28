package sk.open.mnetcast.jungle.simulator.settings

import kotlinx.serialization.SerializationException
import kotlinx.serialization.descriptors.PrimitiveKind
import kotlinx.serialization.descriptors.SerialDescriptor
import kotlinx.serialization.descriptors.SerialKind
import kotlinx.serialization.descriptors.StructureKind
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject
import kotlin.math.roundToLong
import kotlin.time.Duration

/** Overlays `MNETCAST_*` environment variables on a serialized settings snapshot using generated serializers. */
internal class EnvironmentVariableDecoder(
    private val values: Map<String, String>,
) {
    fun decode(defaults: ApplicationSettings): ApplicationSettings {
        val json = Json { encodeDefaults = true }
        var root = json.encodeToJsonElement(ApplicationSettings.serializer(), defaults).jsonObject
        values.forEach { (name, value) ->
            val setting = EnvironmentSetting.match(name) ?: return@forEach
            try {
                val target = descriptorAtPath(ApplicationSettings.serializer().descriptor, setting.path)
                val resolved = resolvePath(target, setting.suffix)
                root = putAtPath(root, setting.path + resolved.path, parseElement(value.trim(), resolved.descriptor))
            } catch (exception: Exception) {
                throw IllegalArgumentException("Invalid $name='$value': ${exception.message ?: "invalid value"}", exception)
            }
        }
        return try {
            json.decodeFromJsonElement(ApplicationSettings.serializer(), root)
        } catch (exception: SerializationException) {
            throw IllegalArgumentException("Invalid startup settings: ${exception.message ?: "invalid value"}", exception)
        }
    }

    private fun parseElement(
        raw: String,
        descriptor: SerialDescriptor,
    ): JsonElement {
        if (descriptor.isNullable && (raw.equals("null", ignoreCase = true) || raw.equals("none", ignoreCase = true))) return JsonNull
        val serialName = descriptor.serialName
        return when {
            serialName.contains(BandwidthSerializer.descriptor.serialName) -> {
                JsonPrimitive(quantity(raw, BANDWIDTH_UNITS, "bps"))
            }

            serialName.contains(DataSizeSerializer.descriptor.serialName) -> {
                JsonPrimitive(quantity(raw, DATA_SIZE_UNITS, "b"))
            }

            serialName.contains(LengthSerializer.descriptor.serialName) -> {
                JsonPrimitive(quantity(raw, LENGTH_UNITS, "mm"))
            }

            serialName.contains(PacketRateSerializer.descriptor.serialName) -> {
                JsonPrimitive(quantity(raw, PACKET_RATE_UNITS, "pps"))
            }

            serialName.contains(DurationSerializer.descriptor.serialName) -> {
                JsonPrimitive(Duration.parse(raw).toString())
            }

            serialName.contains(FloatingRangeSerializer.descriptor.serialName) -> {
                val endpoints = raw.split("..")
                require(endpoints.size == 2) { "expected two numbers separated by '..'" }
                val start = endpoints[0].trim().toDouble()
                val end = endpoints[1].trim().toDouble()
                require(start.isFinite() && end.isFinite() && start <= end) { "range endpoints must be finite and ordered" }
                JsonPrimitive("$start..$end")
            }

            else -> {
                when (descriptor.kind) {
                    SerialKind.ENUM -> JsonPrimitive(raw.uppercase())
                    StructureKind.LIST -> parseList(raw, descriptor)
                    PrimitiveKind.STRING -> JsonPrimitive(raw)
                    PrimitiveKind.BOOLEAN -> JsonPrimitive(parseBoolean(raw))
                    PrimitiveKind.BYTE -> JsonPrimitive(raw.toByte())
                    PrimitiveKind.SHORT -> JsonPrimitive(raw.toShort())
                    PrimitiveKind.INT -> JsonPrimitive(raw.toInt())
                    PrimitiveKind.LONG -> JsonPrimitive(raw.toLong())
                    PrimitiveKind.FLOAT -> raw.toFloat().also { require(it.isFinite()) }.let(::JsonPrimitive)
                    PrimitiveKind.DOUBLE -> raw.toDouble().also { require(it.isFinite()) }.let(::JsonPrimitive)
                    else -> throw IllegalArgumentException("unsupported setting type ${descriptor.serialName}")
                }
            }
        }
    }

    private fun parseList(
        raw: String,
        descriptor: SerialDescriptor,
    ): JsonArray {
        val element = descriptor.getElementDescriptor(0)
        if (element.kind == StructureKind.CLASS) {
            if (raw.isBlank()) return JsonArray(emptyList())
            return JsonArray(
                raw.split(';').map { record ->
                    val fields = record.split('|').map(String::trim)
                    require(fields.size == element.elementsCount) {
                        "profile record requires ${element.elementsCount} fields separated by '|'"
                    }
                    JsonObject(
                        (0 until element.elementsCount).associate { index ->
                            element.getElementName(index) to parseElement(fields[index], element.getElementDescriptor(index))
                        },
                    )
                },
            )
        }
        if (raw.isBlank()) return JsonArray(emptyList())
        return JsonArray(raw.split(',').map { parseElement(it.trim(), element) })
    }

    private fun resolvePath(
        descriptor: SerialDescriptor,
        suffix: List<String>,
    ): ResolvedSetting {
        val field =
            (0 until descriptor.elementsCount)
                .mapNotNull { index ->
                    val words = propertyWords(descriptor.getElementName(index))
                    if (suffix.size >= words.size && suffix.take(words.size) == words) index to words else null
                }.maxByOrNull { it.second.size }
                ?: throw IllegalArgumentException("unknown setting field ${suffix.joinToString("_")}")
        val index = field.first
        val property = descriptor.getElementName(index)
        val remaining = suffix.drop(field.second.size)
        val child = descriptor.getElementDescriptor(index)
        if (remaining.isEmpty()) return ResolvedSetting(listOf(property), child)
        require(child.kind == StructureKind.CLASS) { "$property has no nested setting fields" }
        val nested = resolvePath(child, remaining)
        return ResolvedSetting(listOf(property) + nested.path, nested.descriptor)
    }

    private fun descriptorAtPath(
        descriptor: SerialDescriptor,
        path: List<String>,
    ): SerialDescriptor =
        path.fold(descriptor) { current, property ->
            val index = current.getElementIndex(property)
            require(index >= 0) { "unknown settings path $property" }
            current.getElementDescriptor(index)
        }

    private fun putAtPath(
        root: JsonObject,
        path: List<String>,
        value: JsonElement,
    ): JsonObject {
        require(path.isNotEmpty()) { "settings path is empty" }
        val property = path.first()
        if (path.size == 1) return JsonObject(root + (property to value))
        val child = root[property]?.jsonObject ?: throw IllegalArgumentException("missing settings object $property")
        return JsonObject(root + (property to putAtPath(child, path.drop(1), value)))
    }

    private fun propertyWords(property: String): List<String> = property.replace(Regex("([a-z0-9])([A-Z])"), "$1_$2").uppercase().split('_')

    private fun parseBoolean(raw: String): Boolean =
        when (raw.lowercase()) {
            "true" -> true
            "false" -> false
            else -> throw IllegalArgumentException("expected true or false")
        }

    private fun quantity(
        raw: String,
        units: Map<String, Double>,
        defaultUnit: String,
    ): Long {
        val match = QUANTITY.matchEntire(raw.trim()) ?: throw IllegalArgumentException("expected a number and optional unit")
        val value = match.groupValues[1].toDouble()
        require(value.isFinite()) { "number must be finite" }
        val unit = match.groupValues[2].lowercase().ifBlank { defaultUnit }
        val factor = units[unit] ?: throw IllegalArgumentException("unknown unit '$unit'")
        val scaled = value * factor
        require(scaled.isFinite() && scaled >= Long.MIN_VALUE.toDouble() && scaled <= Long.MAX_VALUE.toDouble()) {
            "quantity is out of range"
        }
        return scaled.roundToLong()
    }

    private data class ResolvedSetting(
        val path: List<String>,
        val descriptor: SerialDescriptor,
    )

    private data class EnvironmentSetting(
        val path: List<String>,
        val suffix: List<String>,
    ) {
        companion object {
            private val groups =
                listOf(
                    "MNETCAST_GALAXY_STRUCTURE_" to listOf("generators", "galaxy", "structure"),
                    "MNETCAST_GALAXY_LINKS_" to listOf("generators", "galaxy", "links"),
                    "MNETCAST_GALAXY_ROUTERS_" to listOf("generators", "galaxy", "routers"),
                    "MNETCAST_NETWORK_STATE_" to listOf("generators", "networkState"),
                    "MNETCAST_ENV_ACTION_SPACE_" to listOf("environment", "actionSpace"),
                    "MNETCAST_ENV_REWARD_WEIGHTS_" to listOf("environment", "rewardWeights"),
                    "MNETCAST_ENV_REWARD_SHARES_" to listOf("environment", "calibration", "shares"),
                    "MNETCAST_ENV_REWARD_CALIBRATION_" to listOf("environment", "calibration"),
                    "MNETCAST_ENV_ROUTING_" to listOf("environment"),
                    "MNETCAST_ENV_ACTION_MASK_" to listOf("environment"),
                    "MNETCAST_ENV_OBSERVATION_" to listOf("environment"),
                    "MNETCAST_PARALLEL_" to listOf("parallel"),
                    "MNETCAST_API_" to listOf("api"),
                    "MNETCAST_LOG_" to listOf("logging"),
                )

            fun match(name: String): EnvironmentSetting? =
                when (name) {
                    "MNETCAST_ENV_CONTROL_PLANE_EXACT" -> {
                        EnvironmentSetting(listOf("environment"), listOf("EXACT", "CONTROL", "PLANE"))
                    }

                    "MNETCAST_ENV_ACTION_MASK_LOOKAHEAD" -> {
                        EnvironmentSetting(listOf("environment"), listOf("ACTION", "MASK", "LOOKAHEAD"))
                    }

                    "MNETCAST_ENV_ACTION_MASK_OVERRIDES_BEHIND_LOSS" -> {
                        EnvironmentSetting(listOf("environment"), listOf("ACTION", "MASK", "OVERRIDES", "BEHIND", "LOSS"))
                    }

                    "MNETCAST_ENV_OBSERVATION_DELAY_SCALE" -> {
                        EnvironmentSetting(listOf("environment"), listOf("OBSERVATION", "DELAY", "SCALE"))
                    }

                    "MNETCAST_ENV_ROUTING_TIE_BREAK" -> {
                        EnvironmentSetting(listOf("environment"), listOf("ROUTING", "TIE", "BREAK"))
                    }

                    else -> {
                        val (prefix, path) = groups.firstOrNull { name.startsWith(it.first) } ?: return null
                        val suffix = name.removePrefix(prefix).split('_').filter(String::isNotBlank)
                        require(suffix.isNotEmpty()) { "environment variable has no setting name" }
                        EnvironmentSetting(path, suffix)
                    }
                }
        }
    }

    private companion object {
        val BANDWIDTH_UNITS = mapOf("bps" to 1.0, "kbps" to 1e3, "mbps" to 1e6, "gbps" to 1e9, "tbps" to 1e12)
        val DATA_SIZE_UNITS = mapOf("b" to 1.0, "kb" to 1e3, "mb" to 1e6, "gb" to 1e9)
        val LENGTH_UNITS = mapOf("mm" to 1.0, "m" to 1e3, "km" to 1e6)
        val PACKET_RATE_UNITS = mapOf("pps" to 1.0, "kpps" to 1e3, "mpps" to 1e6, "bpps" to 1e9)
        val QUANTITY = Regex("([+-]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][+-]?\\d+)?)\\s*([A-Za-z]*)")
    }
}

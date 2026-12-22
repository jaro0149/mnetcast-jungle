package sk.open.mnetcast.jungle.simulator.api

import kotlinx.serialization.KSerializer
import kotlinx.serialization.descriptors.PrimitiveKind
import kotlinx.serialization.descriptors.PrimitiveSerialDescriptor
import kotlinx.serialization.descriptors.SerialDescriptor
import kotlinx.serialization.encoding.Decoder
import kotlinx.serialization.encoding.Encoder
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonDecoder
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonPrimitive
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.DataSize
import kotlin.math.roundToLong
import kotlin.time.Duration
import kotlin.time.Duration.Companion.nanoseconds

/**
 * The JSON format of the REST API: unknown fields are ignored, defaults are written out, so a client sees every
 * field of a response.
 */
val apiJson: Json =
    Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
    }

/**
 * Parses the quantity strings of the API: a number with an optional SI unit, the same forms as the `MNETCAST_*`
 * environment variables (`"20Mbps"`, `"1.5gbps"`, `"100kB"`). A bare number is in the base unit (bit/s, bytes).
 */
internal object QuantityStrings {
    private val QUANTITY = Regex("""([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-z]*)""")
    private val BANDWIDTH_UNITS = mapOf("bps" to 1.0, "kbps" to 1e3, "mbps" to 1e6, "gbps" to 1e9, "tbps" to 1e12)
    private val DATA_SIZE_UNITS = mapOf("b" to 1.0, "kb" to 1e3, "mb" to 1e6, "gb" to 1e9)

    /** [element] as a [Bandwidth]: a number in bit/s, or a string like `"20Mbps"`. */
    fun bandwidth(element: JsonElement): Bandwidth = Bandwidth(scaled(element, BANDWIDTH_UNITS, "bandwidth").roundToLong())

    /** [element] as a [DataSize]: a number in bytes, or a string like `"100kB"`. */
    fun dataSize(element: JsonElement): DataSize = DataSize(scaled(element, DATA_SIZE_UNITS, "data size").roundToLong())

    private fun scaled(
        element: JsonElement,
        units: Map<String, Double>,
        what: String,
    ): Double {
        val text = (element as? JsonPrimitive)?.content?.trim() ?: throw IllegalArgumentException("$what must be a number or a string")
        val match = QUANTITY.matchEntire(text) ?: throw IllegalArgumentException("'$text' is not a $what")
        val value = match.groupValues[1].toDouble()
        val unit = match.groupValues[2].lowercase()
        // A bare number is in the base unit; an unknown unit is refused.
        val factor = if (unit.isEmpty()) 1.0 else units[unit] ?: throw IllegalArgumentException("Unknown $what unit '$unit' in '$text'")
        return value * factor
    }
}

/** A [Bandwidth] as a number of bit/s, or as a string with an SI unit (`"20Mbps"`); written as a number. */
object BandwidthCodec : KSerializer<Bandwidth> {
    override val descriptor: SerialDescriptor = PrimitiveSerialDescriptor("api.bandwidth", PrimitiveKind.LONG)

    override fun deserialize(decoder: Decoder): Bandwidth {
        val json = decoder as? JsonDecoder ?: throw IllegalArgumentException("A bandwidth must come from JSON")
        return QuantityStrings.bandwidth(json.decodeJsonElement())
    }

    override fun serialize(
        encoder: Encoder,
        value: Bandwidth,
    ) = encoder.encodeLong(value.bitsPerSecond)
}

/** A [DataSize] as a number of bytes, or as a string with an SI unit (`"100kB"`); written as a number. */
object DataSizeCodec : KSerializer<DataSize> {
    override val descriptor: SerialDescriptor = PrimitiveSerialDescriptor("api.dataSize", PrimitiveKind.LONG)

    override fun deserialize(decoder: Decoder): DataSize {
        val json = decoder as? JsonDecoder ?: throw IllegalArgumentException("A data size must come from JSON")
        return QuantityStrings.dataSize(json.decodeJsonElement())
    }

    override fun serialize(
        encoder: Encoder,
        value: DataSize,
    ) = encoder.encodeLong(value.bytes)
}

/** A [Duration] as a string (`"100ms"`, `"2s"`, as in the `MNETCAST_*` variables) or in nanoseconds; written as a string. */
object DurationCodec : KSerializer<Duration> {
    override val descriptor: SerialDescriptor = PrimitiveSerialDescriptor("api.duration", PrimitiveKind.STRING)

    override fun deserialize(decoder: Decoder): Duration {
        val json = decoder as? JsonDecoder ?: throw IllegalArgumentException("A duration must come from JSON")
        val element = json.decodeJsonElement()
        val primitive =
            element as? JsonPrimitive ?: throw IllegalArgumentException("A duration must be a string or a number of nanoseconds")
        return if (primitive.isString) {
            Duration.parse(primitive.content)
        } else {
            val nanos =
                primitive.content.toLongOrNull() ?: throw IllegalArgumentException("A duration must be a string or a number of nanoseconds")
            nanos.nanoseconds
        }
    }

    override fun serialize(
        encoder: Encoder,
        value: Duration,
    ) = encoder.encodeString(value.toString())
}

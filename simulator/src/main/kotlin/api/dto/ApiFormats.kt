package sk.open.mnetcast.jungle.simulator.api.dto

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
import kotlin.math.roundToLong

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

    /** [element] as a [Bandwidth]: a number in bit/s, or a string like `"20Mbps"`. */
    fun bandwidth(element: JsonElement): Bandwidth {
        val text = (element as? JsonPrimitive)?.content?.trim() ?: throw IllegalArgumentException("bandwidth must be a number or a string")
        val match = QUANTITY.matchEntire(text) ?: throw IllegalArgumentException("'$text' is not a bandwidth")
        val value = match.groupValues[1].toDouble()
        val unit = match.groupValues[2].lowercase()
        // A bare number is in the base unit; an unknown unit is refused.
        val factor =
            if (unit.isEmpty()) {
                1.0
            } else {
                BANDWIDTH_UNITS[unit] ?: throw IllegalArgumentException("Unknown bandwidth unit '$unit' in '$text'")
            }
        return Bandwidth((value * factor).roundToLong())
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

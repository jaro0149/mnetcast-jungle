package sk.open.mnetcast.jungle.simulator.api.dto

import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.long
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class ApiFormatsTest {
    private fun bandwidth(json: String): Bandwidth = QuantityStrings.bandwidth(apiJson.parseToJsonElement(json))

    @Test
    fun `a bandwidth is a number of bits per second or a string with a unit`() {
        val cases =
            mapOf(
                "20000000" to 20.mbps,
                "2e7" to 20.mbps,
                "\"20000000\"" to 20.mbps,
                "\"800bps\"" to Bandwidth(800),
                "\"64kbps\"" to Bandwidth(64_000),
                "\"20Mbps\"" to 20.mbps,
                "\"20 MBPS\"" to 20.mbps,
                "\" 1.5gbps \"" to 1.5.gbps,
                "\".5gbps\"" to 500.mbps,
                "\"1tbps\"" to 1000.gbps,
                "0" to Bandwidth.ZERO,
            )
        cases.forEach { (json, expected) -> assertEquals(expected, bandwidth(json), json) }
    }

    @Test
    fun `a fraction of a bit per second is rounded`() {
        assertEquals(Bandwidth(2), bandwidth("1.6"))
        assertEquals(Bandwidth(1235), bandwidth("\"1.2346kbps\""))
    }

    @Test
    fun `what is not a bandwidth is refused`() {
        listOf("\"\"", "\"fast\"", "\"Mbps\"", "\"20Mbps extra\"", "\"1.2.3\"", "\"20MB\"", "true", "null", "{}", "[1]").forEach { json ->
            assertFailsWith<IllegalArgumentException>(json) { bandwidth(json) }
        }
        val error = assertFailsWith<IllegalArgumentException> { bandwidth("\"20parsecs\"") }
        assertTrue("parsecs" in error.message!!, error.message)
    }

    @Test
    fun `the bandwidth codec reads both forms and writes a number`() {
        val request = apiJson.decodeFromString<StateRequest>("""{"meanStreamBandwidth": "20Mbps"}""")
        assertEquals(20.mbps, request.meanStreamBandwidth)
        assertEquals(request, apiJson.decodeFromString<StateRequest>("""{"meanStreamBandwidth": 20000000}"""))
        val written = apiJson.encodeToJsonElement(StateRequest.serializer(), request).jsonObject.getValue("meanStreamBandwidth")
        assertEquals(20_000_000, written.jsonPrimitive.long)
    }

    @Test
    fun `an empty create request takes every default and unknown fields are ignored`() {
        assertEquals(CreateSessionRequest(), apiJson.decodeFromString<CreateSessionRequest>("{}"))
        val request = apiJson.decodeFromString<CreateSessionRequest>("""{"topology": {"seed": 3, "color": "red"}, "later": []}""")
        assertEquals(CreateSessionRequest(topology = TopologyRequest(seed = 3)), request)
    }

    @Test
    fun `a field of the wrong type is refused`() {
        assertFailsWith<SerializationException> { apiJson.decodeFromString<StepRequest>("""{"actionIndex": "first"}""") }
        assertFailsWith<SerializationException> { apiJson.decodeFromString<StepRequest>("""{"commit": 3}""") }
    }

    @Test
    fun `responses write their defaults and nulls`() {
        val mask = apiJson.encodeToJsonElement(MaskInfo.serializer(), MaskInfo(1, listOf(true))).jsonObject
        assertEquals(JsonNull, mask["reasons"])
        val action = apiJson.encodeToJsonElement(ActionInfo.serializer(), ActionInfo(0, "NoOp")).jsonObject
        assertEquals(
            setOf("index", "type", "streamId", "rendezvousPoint", "router", "enabled", "threshold", "upstream", "neighbor"),
            action.keys,
        )
    }
}

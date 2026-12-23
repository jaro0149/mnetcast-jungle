package sk.open.mnetcast.jungle.simulator.api.dto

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
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

class ActionCodecTest {
    private val json = apiJson

    @Test
    fun `every action type parses from its JSON form`() {
        val cases =
            listOf(
                """{"type": "NoOp"}""" to NoOp,
                """{"type": "UseSourceTree", "streamId": "tv-1"}""" to UseSourceTree("tv-1"),
                """{"type": "MoveRendezvousPoint", "streamId": "tv-1", "rendezvousPoint": "core-2"}""" to
                    MoveRendezvousPoint("tv-1", "core-2"),
                """{"type": "SetBidirectional", "streamId": "tv-1", "enabled": true}""" to SetBidirectional("tv-1", true),
                """{"type": "SetMofrr", "router": "edge-1", "enabled": false}""" to SetMofrr("edge-1", false),
                """{"type": "SetSptThreshold", "router": "edge-1", "threshold": 0}""" to SetSptThreshold("edge-1", Bandwidth.ZERO),
                """{"type": "SetSptThreshold", "router": "edge-1", "threshold": "1.5gbps"}""" to SetSptThreshold("edge-1", 1.5.gbps),
                """{"type": "SetSptThreshold", "router": "edge-1", "threshold": null}""" to SetSptThreshold("edge-1", null),
                """{"type": "SetRpfOverride", "router": "edge-3", "upstream": "headend", "neighbor": "agg-2"}""" to
                    SetRpfOverride(RpfOverride("edge-3", "headend", "agg-2")),
                """{"type": "RemoveRpfOverride", "router": "edge-3", "upstream": "headend"}""" to RemoveRpfOverride("edge-3", "headend"),
            )
        cases.forEach { (text, action) -> assertEquals(action, ActionCodec.parse(json.parseToJsonElement(text)), text) }
    }

    @Test
    fun `an action survives the round trip through its JSON form`() {
        val actions =
            listOf(
                NoOp,
                UseSourceTree("tv-1"),
                MoveRendezvousPoint("tv-1", "core-2"),
                SetBidirectional("tv-1", true),
                SetMofrr("edge-1", false),
                SetSptThreshold("edge-1", 20.mbps),
                SetSptThreshold("edge-1", null),
                SetRpfOverride(RpfOverride("edge-3", "headend", "agg-2")),
                RemoveRpfOverride("edge-3", "headend"),
            )
        actions.forEach { action ->
            val info = ActionCodec.info(7, action)
            assertEquals(7, info.index)
            val back = ActionCodec.parse(json.encodeToJsonElement(ActionInfo.serializer(), info))
            assertEquals(action, back, "$action")
        }
    }

    @Test
    fun `a malformed action is rejected`() {
        val cases =
            listOf(
                """{"type": "Explode"}""",
                """{"type": "UseSourceTree"}""",
                """{"type": "UseSourceTree", "streamId": " "}""",
                """{"type": "SetBidirectional", "streamId": "tv-1", "enabled": "yes"}""",
                """{"type": "SetSptThreshold", "router": "edge-1"}""",
                """{"type": "SetSptThreshold", "router": "edge-1", "threshold": "fast"}""",
                """{"type": "MoveRendezvousPoint", "streamId": "tv-1"}""",
                "[]",
            )
        cases.forEach { text ->
            val error = assertFailsWith<IllegalArgumentException>(text) { ActionCodec.parse(json.parseToJsonElement(text)) }
            assertEquals(true, error.message!!.isNotBlank(), text)
        }
    }

    @Test
    fun `the info of an action carries its type and arguments`() {
        val moved = ActionCodec.info(3, MoveRendezvousPoint("tv-1", "core-2"))
        assertEquals("MoveRendezvousPoint", moved.type)
        assertEquals("tv-1", moved.streamId)
        assertEquals("core-2", moved.rendezvousPoint)
        assertNull(moved.router)
        val neverSwitches = ActionCodec.info(0, SetSptThreshold("edge-1", null))
        assertNull(neverSwitches.threshold)
    }

    @Test
    fun `a rejected action says what is wrong with it`() {
        val cases =
            mapOf(
                "{}" to "'type'",
                """{"type": "Explode"}""" to "Explode",
                """{"type": "MoveRendezvousPoint", "streamId": "tv-1"}""" to "'rendezvousPoint'",
                """{"type": "SetMofrr", "router": "edge-1"}""" to "'enabled'",
                """{"type": "SetSptThreshold", "router": "edge-1"}""" to "'threshold'",
                """{"type": "SetRpfOverride", "router": "edge-1", "upstream": "headend"}""" to "'neighbor'",
                """{"type": "UseSourceTree", "streamId": null}""" to "'streamId'",
            )
        cases.forEach { (text, expected) ->
            val error = assertFailsWith<IllegalArgumentException>(text) { ActionCodec.parse(json.parseToJsonElement(text)) }
            assertTrue(expected in error.message!!, "$text: ${error.message}")
        }
    }

    @Test
    fun `an argument that is an object or a list is rejected`() {
        val cases =
            listOf(
                """{"type": "UseSourceTree", "streamId": {}}""",
                """{"type": "SetMofrr", "router": "edge-1", "enabled": []}""",
            )
        cases.forEach { text ->
            assertFailsWith<IllegalArgumentException>(text) { ActionCodec.parse(json.parseToJsonElement(text)) }
        }
    }
}

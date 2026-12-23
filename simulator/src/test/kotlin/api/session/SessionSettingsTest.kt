package sk.open.mnetcast.jungle.simulator.api.session

import sk.open.mnetcast.jungle.simulator.api.dto.apiJson
import sk.open.mnetcast.jungle.simulator.settings.ApplicationSettings
import sk.open.mnetcast.jungle.simulator.settings.EcmpTieBreak
import sk.open.mnetcast.jungle.simulator.settings.EnvironmentSettings
import sk.open.mnetcast.jungle.simulator.settings.RewardWeights
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds

class SessionSettingsTest {
    // Not the library's defaults, so that a lost server setting shows.
    private val server =
        ApplicationSettings(
            environment = EnvironmentSettings(rewardWeights = RewardWeights(loss = 3.0, delay = 0.7), exactControlPlane = true),
        )

    private fun of(overrides: String): SessionSettings = SessionSettings.of(server, apiJson.parseToJsonElement(overrides))

    @Test
    fun `without overrides the server's settings apply`() {
        val expected = SessionSettings(server.generators, server.environment)
        assertEquals(expected, SessionSettings.of(server))
        listOf("null", "{}", """{"environment": {}}""").forEach { assertEquals(expected, of(it), it) }
    }

    @Test
    fun `an override changes its own field only`() {
        val settings =
            of(
                """
                {
                  "environment": {
                    "rewardWeights": {"loss": 5.0},
                    "routingTieBreak": "FLOW_HASH",
                    "observationDelayScale": "50ms"
                  },
                  "generators": {"galaxy": {"structure": {"edgePorts": {"maximum": 6}}}}
                }
                """,
            )
        assertEquals(
            server.environment.copy(
                rewardWeights = RewardWeights(loss = 5.0, delay = 0.7),
                routingTieBreak = EcmpTieBreak.FLOW_HASH,
                observationDelayScale = 50.milliseconds,
            ),
            settings.environment,
        )
        val structure = server.generators.galaxy.structure
        val expected = structure.copy(edgePorts = structure.edgePorts.copy(maximum = 6))
        assertEquals(expected, settings.generators.galaxy.structure)
        assertEquals(server.generators.networkState, settings.generators.networkState)
    }

    @Test
    fun `a list is replaced whole`() {
        val settings = of("""{"environment": {"actionSpace": {"sptThresholds": [null, 0, 500000000]}}}""")
        assertEquals(listOf(null, Bandwidth.ZERO, 500.mbps), settings.environment.actionSpace.sptThresholds)
        assertEquals(emptyList(), of("""{"environment": {"actionSpace": {"sptThresholds": []}}}""").environment.actionSpace.sptThresholds)
    }

    @Test
    fun `a bad override is refused in one line`() {
        val cases =
            mapOf(
                """{"api": {"threads": 1}}""" to "api",
                """{"parallel": {"enabled": false}}""" to "parallel",
                """{"environment": {"exactControlPlan": true}}""" to "exactControlPlan",
                """{"environment": {"rewardWeights": {"loss": -1.0}}}""" to "not negative",
                """{"environment": {"rewardWeights": {"loss": "much"}}}""" to "much",
                """{"environment": {"rewardWeights": 3}}""" to "rewardWeights",
                """{"environment": {"observationDelayScale": "soon"}}""" to "soon",
                """{"environment": {"routingTieBreak": "COIN"}}""" to "COIN",
                """{"environment": null}""" to "",
                "[]" to "object",
            )
        cases.forEach { (overrides, expected) ->
            val message = assertFailsWith<IllegalArgumentException>(overrides) { of(overrides) }.message!!
            assertTrue("'settings'" in message && expected in message, "$overrides: $message")
            assertFalse('\n' in message, message)
        }
    }
}

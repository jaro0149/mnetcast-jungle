package sk.open.mnetcast.jungle.simulator.settings

import kotlinx.serialization.json.Json
import sk.open.mnetcast.jungle.simulator.env.MulticastEnvironment
import sk.open.mnetcast.jungle.simulator.generator.state.NetworkStateGenerator
import sk.open.mnetcast.jungle.simulator.generator.topology.GalaxyTopologyGenerator
import sk.open.mnetcast.jungle.simulator.runtime.PARALLEL_PROPERTY
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.bytes
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds

class ApplicationSettingsTest {
    @Test
    fun `unset environment variables preserve library defaults`() {
        val settings = ApplicationSettings.fromEnvironment(emptyMap())

        assertEquals(GalaxyTopologyGenerator(1, 1.0, 1.0).settings, settings.generators.galaxy)
        assertEquals(NetworkStateSettings(), settings.generators.networkState)
        assertEquals(RewardWeights(), settings.environment.rewardWeights)
        assertEquals(ActionSpaceSettings(), settings.environment.actionSpace)
        assertEquals(1.0, settings.environment.calibration.target)
        assertEquals(EcmpTieBreak.HIGHEST_NEIGHBOR, settings.environment.routingTieBreak)
        assertFalse(settings.environment.exactControlPlane)
        assertEquals(ApiSettings(), settings.api)
    }

    @Test
    fun `an unknown log level is refused`() {
        assertEquals(LogLevel.INFO, ApplicationSettings.fromEnvironment(emptyMap()).logging.level)
        val failure =
            assertFailsWith<IllegalArgumentException> { ApplicationSettings.fromEnvironment(mapOf("MNETCAST_LOG_LEVEL" to "loud")) }
        assertTrue("LOUD" in failure.message.orEmpty(), failure.message)
    }

    @Test
    fun `environment variables override generator and environment defaults with typed values`() {
        val settings =
            ApplicationSettings.fromEnvironment(
                mapOf(
                    "MNETCAST_GALAXY_STRUCTURE_EDGE_PORTS_MEAN" to "3.0",
                    "MNETCAST_GALAXY_STRUCTURE_TRANSIT_PORT_SPEED" to "2Gbps",
                    "MNETCAST_GALAXY_LINKS_ROUTE_FACTOR" to "1.5..2.0",
                    "MNETCAST_GALAXY_ROUTERS_SOFTWARE_REPLICATION_RATE" to "400kpps",
                    "MNETCAST_NETWORK_STATE_STREAM_CLASSES" to "custom|1|8Mbps|34|3ms|25|4|0.75",
                    "MNETCAST_NETWORK_STATE_BACKGROUND_CLASSES" to "bulk|0|1.0",
                    "MNETCAST_NETWORK_STATE_PACKET_SIZE" to "1200B",
                    "MNETCAST_ENV_ACTION_SPACE_SPT_THRESHOLDS" to "none,0bps,500Mbps",
                    "MNETCAST_ENV_REWARD_WEIGHTS_LOSS" to "2.5",
                    "MNETCAST_ENV_REWARD_SHARES_DELAY" to "0.2",
                    "MNETCAST_ENV_REWARD_CALIBRATION_WALKS" to "4",
                    "MNETCAST_ENV_REWARD_CALIBRATION_SEED" to "42",
                    "MNETCAST_ENV_REWARD_CALIBRATION_MIN_CHANGE" to "0.001",
                    "MNETCAST_ENV_ROUTING_TIE_BREAK" to "flow_hash",
                    "MNETCAST_ENV_CONTROL_PLANE_EXACT" to "true",
                    "MNETCAST_ENV_ACTION_MASK_LOOKAHEAD" to "true",
                    "MNETCAST_ENV_ACTION_MASK_OVERRIDES_BEHIND_LOSS" to "true",
                    "MNETCAST_ENV_OBSERVATION_DELAY_SCALE" to "250ms",
                    "MNETCAST_PARALLEL_ENABLED" to "false",
                    "MNETCAST_API_HOST" to "0.0.0.0",
                    "MNETCAST_API_PORT" to "9090",
                    "MNETCAST_API_THREADS" to "4",
                    "MNETCAST_LOG_LEVEL" to "debug",
                ),
            )

        assertEquals(LogLevel.DEBUG, settings.logging.level)
        assertEquals(3.0, settings.generators.galaxy.structure.edgePorts.mean)
        assertEquals(2.gbps, settings.generators.galaxy.structure.transitPortSpeed)
        assertEquals(1.5..2.0, settings.generators.galaxy.links.routeFactor)
        assertEquals(400_000, settings.generators.galaxy.routers.softwareReplicationRate.packetsPerSecond)
        assertEquals(
            "custom",
            settings.generators.networkState.streamClasses
                .single()
                .name,
        )
        assertEquals(
            8.mbps,
            settings.generators.networkState.streamClasses
                .single()
                .bandwidth,
        )
        assertEquals(
            "bulk",
            settings.generators.networkState.backgroundClasses
                .single()
                .name,
        )
        assertEquals(1200, settings.generators.networkState.packetSize.bytes)
        assertEquals(listOf(null, Bandwidth.ZERO, 500.mbps), settings.environment.actionSpace.sptThresholds)
        assertEquals(2.5, settings.environment.rewardWeights.loss)
        assertEquals(0.2, settings.environment.calibration.shares.delay)
        assertEquals(4, settings.environment.calibration.walks)
        assertEquals(42, settings.environment.calibration.seed)
        assertEquals(0.001, settings.environment.calibration.minChange)
        assertEquals(EcmpTieBreak.FLOW_HASH, settings.environment.routingTieBreak)
        assertTrue(settings.environment.exactControlPlane)
        assertTrue(settings.environment.actionMaskLookahead)
        assertTrue(settings.environment.actionMaskOverridesBehindLoss)
        assertEquals(250.milliseconds, settings.environment.observationDelayScale)
        assertFalse(settings.parallel.enabled)
        assertEquals("0.0.0.0", settings.api.host)
        assertEquals(9090, settings.api.port)
        assertEquals(4, settings.api.threads)
    }

    @Test
    fun `invalid values name the variable and invalid combinations are rejected`() {
        val parseFailure =
            assertFailsWith<IllegalArgumentException> {
                ApplicationSettings.fromEnvironment(mapOf("MNETCAST_ENV_CONTROL_PLANE_EXACT" to "yes"))
            }
        assertTrue(parseFailure.message.orEmpty().contains("MNETCAST_ENV_CONTROL_PLANE_EXACT"))

        assertFailsWith<IllegalArgumentException> {
            ApplicationSettings.fromEnvironment(mapOf("MNETCAST_GALAXY_STRUCTURE_ONE_BRIDGE_PROBABILITY" to "1.8"))
        }
        assertFailsWith<IllegalArgumentException> {
            ApplicationSettings.fromEnvironment(mapOf("MNETCAST_NETWORK_STATE_STREAM_CLASSES" to ""))
        }
        assertFailsWith<IllegalArgumentException> {
            ApplicationSettings.fromEnvironment(mapOf("MNETCAST_API_PORT" to "abc"))
        }
        assertFailsWith<IllegalArgumentException> {
            ApplicationSettings.fromEnvironment(mapOf("MNETCAST_API_THREADS" to "0"))
        }
    }

    @Test
    fun `stream and background packet sizes enforce the minimum`() {
        val minimumPacketSize = 64.bytes

        assertEquals(
            minimumPacketSize,
            NetworkStateSettings(packetSize = minimumPacketSize, backgroundPacketSize = minimumPacketSize).packetSize,
        )
        assertFailsWith<IllegalArgumentException> { NetworkStateSettings(packetSize = 63.bytes) }
        assertFailsWith<IllegalArgumentException> { NetworkStateSettings(backgroundPacketSize = 63.bytes) }
    }

    @Test
    fun `settings constructor wires the same control into masker and applies environment policy`() {
        val topology = GalaxyTopologyGenerator(2, 8.0, 2.0, seed = 41L).generate()
        val initial =
            NetworkStateGenerator(
                topology,
                meanInterfaceLoad = 0.3,
                streamCount = 2,
                meanStreamBandwidth = 20.mbps,
                meanSubscribersPerStream = 5.0,
                meanReplicationPointsPerStream = 1.0,
                seed = 42L,
            ).generate()
        val settings =
            ApplicationSettings.fromEnvironment(
                mapOf(
                    "MNETCAST_ENV_ROUTING_TIE_BREAK" to "FLOW_HASH",
                    "MNETCAST_ENV_CONTROL_PLANE_EXACT" to "true",
                    "MNETCAST_ENV_ACTION_MASK_LOOKAHEAD" to "true",
                    "MNETCAST_ENV_ACTION_MASK_OVERRIDES_BEHIND_LOSS" to "true",
                    "MNETCAST_ENV_OBSERVATION_DELAY_SCALE" to "400ms",
                    "MNETCAST_ENV_REWARD_WEIGHTS_LOSS" to "3.0",
                ),
            )
        val environment = MulticastEnvironment(topology, initial, settings)

        assertSame(environment.control, environment.masker.control)
        assertEquals(EcmpTieBreak.FLOW_HASH, environment.control.routing.tieBreak)
        assertTrue(environment.control.exact)
        assertTrue(environment.masker.lookahead)
        assertTrue(environment.masker.overridesBehindLoss)
        assertEquals(400.milliseconds, environment.encoder.delayScale)
        assertEquals(3.0, environment.reward.weights.loss)
        assertEquals(settings.environment.calibration.seed, settings.newRewardCalibration().seed)
    }

    @Test
    fun `startup loader applies an explicit parallel environment override`() {
        val previous = System.getProperty(PARALLEL_PROPERTY)
        try {
            System.setProperty(PARALLEL_PROPERTY, "false")
            val settings = ApplicationSettings.loadFromEnvironment(mapOf("MNETCAST_PARALLEL_ENABLED" to "true"))
            assertTrue(settings.parallel.enabled)
            assertEquals("true", System.getProperty(PARALLEL_PROPERTY))
        } finally {
            if (previous == null) System.clearProperty(PARALLEL_PROPERTY) else System.setProperty(PARALLEL_PROPERTY, previous)
        }
    }

    @Test
    fun `settings models round trip`() {
        val actionSpace = ActionSpaceSettings(noOp = false)
        val networkState = NetworkStateSettings()
        val settings =
            ApplicationSettings(
                generators =
                    GeneratorSettings(
                        galaxy = GalaxySettings(),
                        networkState = networkState,
                    ),
                environment = EnvironmentSettings(actionSpace = actionSpace),
            )

        assertEquals(settings, Json.decodeFromString<ApplicationSettings>(Json.encodeToString(settings)))
    }
}

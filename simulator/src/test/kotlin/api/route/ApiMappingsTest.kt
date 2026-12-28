package sk.open.mnetcast.jungle.simulator.api.route

import sk.open.mnetcast.jungle.simulator.api.dto.ControlStateInfo
import sk.open.mnetcast.jungle.simulator.api.dto.FeatureTableInfo
import sk.open.mnetcast.jungle.simulator.api.dto.FindingInfo
import sk.open.mnetcast.jungle.simulator.api.dto.ForwardingEntryInfo
import sk.open.mnetcast.jungle.simulator.api.dto.IntentInfo
import sk.open.mnetcast.jungle.simulator.api.dto.InterfaceInfo
import sk.open.mnetcast.jungle.simulator.api.dto.LinkInfo
import sk.open.mnetcast.jungle.simulator.api.dto.MaskInfo
import sk.open.mnetcast.jungle.simulator.api.dto.ReconfigurationInfo
import sk.open.mnetcast.jungle.simulator.api.dto.RewardInfo
import sk.open.mnetcast.jungle.simulator.api.dto.RpfOverrideInfo
import sk.open.mnetcast.jungle.simulator.api.dto.SessionInfo
import sk.open.mnetcast.jungle.simulator.api.session.MaskWithReasons
import sk.open.mnetcast.jungle.simulator.api.session.SessionSettings
import sk.open.mnetcast.jungle.simulator.api.session.SimulationSession
import sk.open.mnetcast.jungle.simulator.builder.networkState
import sk.open.mnetcast.jungle.simulator.builder.topology
import sk.open.mnetcast.jungle.simulator.env.ActionMasker
import sk.open.mnetcast.jungle.simulator.env.ActionSpace
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.MoveRendezvousPoint
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.NoOp
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.SetMofrr
import sk.open.mnetcast.jungle.simulator.env.FeatureTable
import sk.open.mnetcast.jungle.simulator.env.MaskReason
import sk.open.mnetcast.jungle.simulator.env.ObservationEncoder
import sk.open.mnetcast.jungle.simulator.env.Reconfiguration
import sk.open.mnetcast.jungle.simulator.env.RewardBreakdown
import sk.open.mnetcast.jungle.simulator.env.RewardCalibrationResult
import sk.open.mnetcast.jungle.simulator.env.RewardFunction
import sk.open.mnetcast.jungle.simulator.env.RewardTerm
import sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane
import sk.open.mnetcast.jungle.simulator.routing.Routing
import sk.open.mnetcast.jungle.simulator.routing.TestLink
import sk.open.mnetcast.jungle.simulator.routing.edge
import sk.open.mnetcast.jungle.simulator.routing.network
import sk.open.mnetcast.jungle.simulator.runtime.FindingCode
import sk.open.mnetcast.jungle.simulator.runtime.MulticastControlState
import sk.open.mnetcast.jungle.simulator.runtime.MulticastForwardingEntry
import sk.open.mnetcast.jungle.simulator.runtime.MulticastPolicy
import sk.open.mnetcast.jungle.simulator.runtime.MulticastRouteKind
import sk.open.mnetcast.jungle.simulator.runtime.MulticastStream
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.runtime.QosFinding
import sk.open.mnetcast.jungle.simulator.runtime.RpfOverride
import sk.open.mnetcast.jungle.simulator.runtime.Severity
import sk.open.mnetcast.jungle.simulator.settings.RewardWeights
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds

/** What the DTOs carry, on a hand-built network whose figures are known: s - x - {a, b}, x a candidate rendezvous point. */
class ApiMappingsTest {
    private val topo = network(TestLink("s", "x"), TestLink("x", "a"), TestLink("x", "b"), rendezvousPoints = setOf("x"))
    private val control = MulticastControlPlane(Routing(topo))
    private val state =
        networkState(topo) {
            stream("tv") {
                group = "232.1.1.1"
                source = "10.0.0.1"
                bandwidth = 5.mbps
                peakRate = 8.mbps
                maxDelay = 100.milliseconds
                sourcePort = edge("s")
                receivers(edge("b"))
                receiver(edge("a"), 40)
            }
            stream("radio") {
                group = "232.1.1.2"
                bandwidth = 1.mbps
                sourcePort = edge("s")
                receivers(edge("a"))
            }
        }

    private fun session(
        state: NetworkState = this.state,
        actionSpace: ActionSpace = ActionSpace.of(topo, state),
    ) = SimulationSession(
        "id-1",
        topo,
        state,
        control,
        actionSpace,
        RewardFunction(),
        ActionMasker(control),
        ObservationEncoder(),
        SessionSettings(),
    )

    @Test
    fun `the session info counts the network`() {
        val info = session().info()
        assertEquals(SessionInfo("test", 4, 3, 1, 2, version = 0, calibrated = false), info)
    }

    @Test
    fun `the topology info carries interfaces, links and bundles`() {
        val network =
            topology("lab") {
                router("core") {
                    rendezvousPointCandidate = true
                    site = "vienna"
                    slot(0) {
                        port(name = "up0", speed = 10.gbps)
                        port(name = "up1", speed = 10.gbps)
                        port(name = "to-edge", speed = 1.gbps)
                    }
                }
                router("agg") {
                    slot(0) {
                        port(name = "up0", speed = 10.gbps)
                        port(name = "up1", speed = 10.gbps)
                    }
                }
                router("edge") {
                    slot(0) {
                        port(name = "to-core", speed = 1.gbps)
                        port(name = "homes", speed = 1.gbps) {
                            subscribers = 300
                            shapingRate = 500.mbps
                        }
                        port(name = "isp", speed = 1.gbps) { transitProvider = "acme" }
                    }
                }
                bundle("core", "agg", id = "lag") { members("up0" to "up0", "up1" to "up1") }
                link("core:to-edge", "edge:to-core") {
                    id = "access"
                    metric = 5
                    reverseMetric = 7
                }
            }
        val info = network.info()
        assertEquals("lab", info.name)
        assertEquals(listOf("core"), info.rendezvousPointCandidates)
        assertEquals(listOf("core", "agg", "edge"), info.routers.map { it.id })
        assertEquals("vienna", info.routers[0].site)
        assertTrue(info.routers[0].rendezvousPointCandidate)
        assertNull(info.routers[1].site)
        assertFalse(info.routers[1].rendezvousPointCandidate)
        assertEquals(
            listOf(
                InterfaceInfo("to-core", 1_000_000_000, null, 0, null, linked = true),
                InterfaceInfo("homes", 1_000_000_000, 500_000_000, 300, null, linked = false),
                InterfaceInfo("isp", 1_000_000_000, null, 0, "acme", linked = false),
            ),
            info.routers[2].interfaces,
        )
        assertEquals(2, info.links.count { it.bundle == "lag" })
        val access = info.links.single { it.id == "access" }
        val delay =
            network.links
                .single { it.id == "access" }
                .delay
                .toString()
        assertEquals(LinkInfo("access", "core:to-edge", "edge:to-core", 1_000_000_000, delay, 5, 7, bundle = null), access)
    }

    @Test
    fun `the state info sums the viewers and carries the policy`() {
        val policy =
            MulticastPolicy(
                rpfOverrides = listOf(RpfOverride("a", "s", "x")),
                sptThresholds = linkedMapOf("x" to 2.mbps, "a" to 1.mbps),
                mofrr = linkedSetOf("x", "a"),
            )
        val info = session(state.copy(multicastPolicy = policy)).stateInfo()
        assertEquals(0, info.version)
        assertEquals(2, info.streams)
        assertEquals(42, info.viewers)
        assertEquals(info.viewers, info.summary.viewers)
        assertEquals(0.0, info.summary.viewerLossRate)
        // tv crosses three links, radio two.
        assertEquals(17_000_000, info.summary.multicastLinkBandwidthBps)
        assertEquals(listOf("a", "x"), info.policy.mofrr)
        assertEquals(listOf("a" to 1_000_000L, "x" to 2_000_000L), info.policy.sptThresholds.toList(), "sorted by router")
        assertEquals(listOf(RpfOverrideInfo("a", "s", "x")), info.policy.rpfOverrides)
    }

    @Test
    fun `the streams are listed in state order`() {
        val (tv, radio) = session().streamsInfo()
        assertEquals(0, tv.index)
        assertEquals("tv", tv.id)
        assertEquals("10.0.0.1", tv.source)
        assertEquals(5_000_000, tv.bandwidthBps)
        assertEquals("100ms", tv.maxDelay)
        assertEquals(41, tv.viewers)
        assertEquals(2, tv.receivers)
        assertEquals("s:edge0", tv.sourcePort)
        assertEquals(4, tv.treeRouters)
        assertEquals(listOf("x"), tv.replicationPoints)
        assertEquals(1, radio.index)
        assertNull(radio.maxDelay)
        assertEquals(emptyList(), radio.replicationPoints)
    }

    @Test
    fun `a stream without an intent has no receivers`() {
        val info = MulticastStream(id = "raw", group = "232.1.1.3", bandwidth = 1.mbps).info(4)
        assertEquals(4, info.index)
        assertEquals(0, info.viewers)
        assertEquals(0, info.receivers)
        assertEquals(0, info.treeRouters)
        assertNull(info.sourcePort)
        assertNull(info.rendezvousPoint)
        assertFalse(info.bidirectional)
    }

    @Test
    fun `the detail of a healthy stream`() {
        val detail = session().streamDetail("tv", findings = false)
        assertEquals(8_000_000, detail.peakRateBps)
        assertEquals("100ms", detail.maxDelay)
        assertEquals(IntentInfo("s:edge0", listOf("a:edge0", "b:edge0"), mapOf("a:edge0" to 40), null, false), detail.intent)
        assertEquals(setOf("s", "x", "a", "b"), detail.forwarding.map { it.router }.toSet())
        val replication = detail.forwarding.single { it.router == "x" }
        assertEquals("to-s", replication.incoming)
        assertEquals(listOf("to-a", "to-b"), replication.outgoing)
        assertEquals(mapOf("a:edge0" to 40, "b:edge0" to 1), detail.quality.associate { it.receiver to it.viewers })
        detail.quality.forEach {
            assertTrue(it.reached && it.withinBudget, it.receiver)
            assertTrue(assertNotNull(it.expectedDelayNanos) > 0.0)
        }
        assertEquals(0, detail.errors)
        assertNull(detail.findings, "the findings are only sent when asked for")
        assertNull(session().streamDetail("radio", findings = false).peakRateBps)
    }

    @Test
    fun `an unreached receiver has no delay and is a finding`() {
        val cut = MulticastControlPlane(Routing(topo, failedLinks = setOf("x-b"))).rebuildAll(state)
        val detail = session(cut).streamDetail("tv", findings = true)
        val lost = detail.quality.single { it.receiver == "b:edge0" }
        assertFalse(lost.reached)
        assertFalse(lost.withinBudget)
        assertNull(lost.expectedDelayNanos)
        assertEquals(1.0, lost.lossRate)
        assertTrue(detail.quality.single { it.receiver == "a:edge0" }.reached)
        val findings = assertNotNull(detail.findings)
        assertTrue(detail.errors > 0)
        assertEquals(detail.errors, findings.count { it.severity == "ERROR" })
        assertEquals(detail.warnings, findings.count { it.severity == "WARNING" })
        assertTrue(findings.all { it.code.isNotBlank() && it.message.isNotBlank() })
    }

    @Test
    fun `an infinite magnitude of a finding is null, as JSON has no infinity`() {
        val finding = QosFinding(FindingCode.entries.first(), Severity.ERROR, edge("a"), 0.25, emptySet(), "too much")
        assertEquals(FindingInfo(FindingCode.entries.first().name, "ERROR", "a:edge0", 0.25, "too much"), finding.info())
        assertNull(finding.copy(magnitude = Double.POSITIVE_INFINITY).info().magnitude)
    }

    @Test
    fun `the detail of an unknown stream is refused`() {
        val error = assertFailsWith<NoSuchElementException> { session().streamDetail("nope", findings = false) }
        assertEquals("No stream 'nope'", error.message)
    }

    @Test
    fun `forwarding and control state sort their interfaces`() {
        val entry = MulticastForwardingEntry("x", "up", linkedSetOf("c", "a", "b"), MulticastRouteKind.SHARED, standby = "backup")
        assertEquals(ForwardingEntryInfo("x", "up", listOf("a", "b", "c"), "SHARED", "backup"), entry.info())
        val control = MulticastControlState("x", MulticastRouteKind.SHARED, linkedSetOf("b", "a"))
        assertEquals(ControlStateInfo("x", "SHARED", listOf("a", "b")), control.info())
    }

    @Test
    fun `a transition is numbered by the action space, -1 outside it`() {
        val session = session(actionSpace = ActionSpace(listOf(NoOp, MoveRendezvousPoint("tv", "x"))))
        val move = MoveRendezvousPoint("tv", "x")
        val moved = session.transitionInfo(session.step(move, commit = true), committed = true)
        assertEquals(1, moved.action.index)
        assertEquals(1, moved.version)
        assertTrue(moved.committed)
        assertEquals(listOf("tv"), moved.reconfiguration.changedStreams)
        assertEquals(listOf("x"), moved.metrics.activeRendezvousPoints)

        val whatIf = session.transitionInfo(session.step(SetMofrr("a", true), commit = false), committed = false)
        assertEquals(-1, whatIf.action.index)
        assertEquals("SetMofrr", whatIf.action.type)
        assertEquals(1, whatIf.version)
        assertFalse(whatIf.committed)
        assertEquals(listOf("a"), whatIf.reconfiguration.configuredRouters)
    }

    @Test
    fun `the actions are listed at their index`() {
        val session = session()
        val info = session.actionsInfo()
        assertEquals(session.actionSpace.size, info.size)
        assertEquals(info.actions.indices.toList(), info.actions.map { it.index })
        assertEquals("NoOp", info.actions.first().type)
    }

    @Test
    fun `the mask names the reason of each masked action`() {
        val info = MaskWithReasons(booleanArrayOf(true, false), mapOf(1 to MaskReason.NO_CHANGE)).info()
        assertEquals(MaskInfo(2, listOf(true, false), mapOf("1" to "NO_CHANGE")), info)
    }

    @Test
    fun `the observation keeps the tables and the graph`() {
        val observation = session().observe()
        val info = observation.info()
        assertEquals(4, info.routers.rows)
        assertEquals(6, info.links.rows)
        assertEquals(2, info.streams.rows)
        assertEquals(1, info.global.rows)
        assertEquals(observation.linkEnds.toList(), info.linkEnds)
        assertEquals(observation.streamSources.toList(), info.streamSources)
        assertEquals(observation.streamRendezvousPoints.toList(), info.streamRendezvousPoints)
        assertEquals(observation.treeEntries.toList(), info.treeEntries)
        assertEquals(observation.treeFanOut.toList(), info.treeFanOut)
        assertEquals(observation.rpfOverrides.toList(), info.rpfOverrides)
        val table = FeatureTable(listOf("p", "q"), 2, floatArrayOf(1f, 2f, 3f, 4f)).info()
        assertEquals(FeatureTableInfo(listOf("p", "q"), 2, 2, listOf(1f, 2f, 3f, 4f)), table)
    }

    @Test
    fun `the reward keeps every term apart`() {
        val info = RewardBreakdown(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0).info()
        assertEquals(RewardInfo(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, total = -36.0), info)
    }

    @Test
    fun `the reconfiguration sorts its sets`() {
        val info = Reconfiguration(linkedSetOf("tv", "radio"), linkedSetOf("x", "a"), 1, 2, 3, 4, linkedSetOf("s", "b")).info()
        assertEquals(ReconfigurationInfo(listOf("radio", "tv"), listOf("a", "x"), 1, 2, 3, 4, listOf("b", "s")), info)
    }

    @Test
    fun `the calibration lists its terms in order`() {
        val weights = RewardWeights(loss = 9.0)
        val result =
            RewardCalibrationResult(
                weights,
                RewardFunction(weights),
                linkedMapOf(RewardTerm.HEADROOM to 0.5, RewardTerm.LOSS to 0.25),
                setOf(RewardTerm.SWITCHOVER),
                transitions = 12,
            )
        val info = result.info()
        assertEquals(weights, info.weights)
        assertEquals(listOf("LOSS" to 0.25, "HEADROOM" to 0.5), info.change.toList())
        assertEquals(listOf("SWITCHOVER"), info.uncalibrated)
        assertEquals(12, info.transitions)
    }
}

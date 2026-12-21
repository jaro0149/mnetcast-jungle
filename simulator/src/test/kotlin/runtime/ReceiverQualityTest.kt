package sk.open.mnetcast.jungle.simulator.runtime

import sk.open.mnetcast.jungle.simulator.builder.networkState
import sk.open.mnetcast.jungle.simulator.builder.topology
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.QosPolicy
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.bytes
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.kilobytes
import sk.open.mnetcast.jungle.simulator.units.mbps
import sk.open.mnetcast.jungle.simulator.units.mpps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotSame
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlin.time.Duration
import kotlin.time.Duration.Companion.microseconds
import kotlin.time.Duration.Companion.nanoseconds

class ReceiverQualityTest {
    /** One router: a 100G source port and two 10G receiver ports with the default QoS policy. */
    private val fanOut =
        topology("fan-out") {
            router("r") {
                slot(0) {
                    port(name = "source", speed = 100.gbps)
                    port(name = "out1", speed = 10.gbps)
                    port(name = "out2", speed = 10.gbps)
                }
            }
        }

    /** r1 (10G source) - r2 (receiver port of [receiverSpeed]). */
    private fun chain(receiverSpeed: Bandwidth = 10.gbps) =
        topology("chain") {
            router("r1") {
                slot(0) {
                    port(name = "source", speed = 10.gbps)
                    port(name = "uplink", speed = 10.gbps)
                }
            }
            router("r2") {
                slot(0) {
                    port(name = "downlink", speed = 10.gbps)
                    port(name = "out", speed = receiverSpeed)
                }
            }
            link("r1:uplink", "r2:downlink")
        }

    private fun video(
        topology: Topology,
        rate: Bandwidth,
        block: sk.open.mnetcast.jungle.simulator.builder.NetworkStateBuilder.() -> Unit = {},
    ) = networkState(topology) {
        stream("tv") {
            group = "232.1.1.1"
            bandwidth = rate
            dscp = 34
            forward("r", "source", "out1", "out2")
        }
        block()
    }

    @Test
    fun `work-conserving service rate uses capacity the other queues leave idle`() {
        val router = fanOut.router("r")
        val port = router.interfaceNamed("out1")
        val q = QosPolicy.DEFAULT
        val video = q.queue(2)

        fun rate(vararg demand: Pair<Int, Bandwidth>) = router.workConservingServiceRate(port, video, demand.toMap())

        assertEquals(9.gbps, rate(2 to 6.gbps, 0 to 1.gbps))
        assertEquals(8.7.gbps, rate(2 to 6.gbps, 0 to 1.gbps, 3 to 300.mbps))
        // Busy best effort keeps its weight share: video gets 50 / 70 of the port.
        assertEquals(50.0 / 70 * 10, rate(2 to 6.gbps, 0 to 8.gbps).bitsPerSecond / 1e9, 1e-6)
        assertEquals(
            500.mbps,
            router.workConservingServiceRate(port, q.queue(3), mapOf(3 to 2.gbps)),
            "priority queue capped by its shaper",
        )
        assertTrue(rate(2 to 6.gbps, 0 to 10.gbps, 1 to 10.gbps, 3 to 10.gbps) >= router.minimumServiceRate(port, video))
    }

    @Test
    fun `a queue above its guarantee but within its actual share is served and only warned about`() {
        // The case of the old false error: 6 Gbps video + 1 Gbps best effort on 10G.
        val state = video(fanOut, 6.gbps) { interfaceLoad("r", "out1") { backgroundTraffic = 1.gbps } }
        val report = state.endToEndDelay(fanOut, "tv")
        assertTrue(report.isCompliant, report.findings.toString())
        val hop =
            report.receivers
                .first { it.receiver.interfaceName == "out1" }
                .hops
                .single()
        assertEquals(9.gbps, hop.serviceRate)
        assertEquals(4.75.gbps, hop.guaranteedServiceRate)
        assertTrue(hop.queueingDelay.isFinite())
        assertEquals(Duration.INFINITE, hop.guaranteedQueueingDelay)
        val warning = report.findings.first { it.code == FindingCode.GUARANTEE_EXCEEDED && it.at == InterfaceRef("r", "out1") }
        assertEquals(Severity.WARNING, warning.severity)
        assertEquals(1 - 4.75 / 6, warning.magnitude, 1e-9)
        assertEquals(setOf(InterfaceRef("r", "out1")), warning.affectedReceivers)
        assertTrue(report.quality.all { it.lossRate == 0.0 && it.reached })
    }

    @Test
    fun `expected delay and jitter grow with load and stay within the bounds`() {
        val light = video(fanOut, 1.gbps).endToEndDelay(fanOut, "tv").quality.first()
        val heavy = video(fanOut, 8.gbps).endToEndDelay(fanOut, "tv").quality.first()
        listOf(light, heavy).forEach {
            assertTrue(it.fixedDelay < it.expectedDelay && it.expectedDelay <= it.delayBound, it.toString())
            assertTrue(it.jitter > Duration.ZERO && it.jitter <= it.delayBound - it.fixedDelay, it.toString())
            assertNull(it.budgetMargin)
        }
        assertTrue(heavy.expectedDelay > light.expectedDelay)
        assertTrue(heavy.jitter > light.jitter)
    }

    @Test
    fun `an overloaded queue loses its excess, stays finite, and only its receivers are affected`() {
        // 4 Gbps of best effort on out1 keeps its weight share, so 8 Gbps of video gets 50/70 of the port there.
        val state = video(fanOut, 8.gbps) { interfaceLoad("r", "out1") { backgroundTraffic = 4.gbps } }
        val report = state.endToEndDelay(fanOut, "tv")
        val expectedLoss = 1 - (50.0 / 70 * 10) / 8
        val out1 = report.quality.single { it.receiver.interfaceName == "out1" }
        val out2 = report.quality.single { it.receiver.interfaceName == "out2" }
        assertEquals(expectedLoss, out1.lossRate, 1e-6)
        assertEquals(0.0, out2.lossRate)
        assertEquals(Duration.INFINITE, out1.delayBound)
        assertTrue(out1.expectedDelay.isFinite() && out1.jitter.isFinite())
        val overload = report.errors.single { it.code == FindingCode.QUEUE_OVERLOAD }
        assertEquals(expectedLoss, overload.magnitude, 1e-6)
        assertEquals(setOf(InterfaceRef("r", "out1")), overload.affectedReceivers)
        assertEquals(expectedLoss, report.meanLossRate * 2, 1e-6)
    }

    @Test
    fun `losses of different causes combine along the path`() {
        // Ingress: 2 + 9 Gbps on a 10G port loses 1/11 of everything. Of the 20/11 Gbps left, the 1G receiver
        // port keeps 11/20, so exactly 1 Gbps of the 2 arrives.
        val topo = chain(receiverSpeed = 1.gbps)
        val report =
            networkState(topo) {
                stream("tv") {
                    group = "232.1.1.1"
                    bandwidth = 2.gbps
                    dscp = 34
                    forward("r1", "source", "uplink")
                    forward("r2", "downlink", "out")
                }
                interfaceLoad("r1", "source") { ingressBackgroundTraffic = 9.gbps }
            }.endToEndDelay(topo, "tv")
        val path = report.receivers.single()
        assertEquals(1.0 / 11, path.hops[0].losses.getValue(FindingCode.INGRESS_OVERLOAD), 1e-9)
        assertEquals(0.45, path.hops[1].losses.getValue(FindingCode.QUEUE_OVERLOAD), 1e-6)
        assertEquals(0.5, path.lossRate, 1e-6)
        val ingress = report.errors.single { it.code == FindingCode.INGRESS_OVERLOAD }
        assertEquals(setOf(InterfaceRef("r2", "out")), ingress.affectedReceivers)
        assertTrue(report.findings.any { it.code == FindingCode.EGRESS_OVERLOAD && it.severity == Severity.WARNING })
    }

    @Test
    fun `packets dropped upstream do not load later hops`() {
        // r1 has room for one multicast route: "first" is installed, "dropped" is not and never reaches r2.
        // Counted at its offered 2 Gbps it would overload the 1G receiver port and take "first" down with it.
        val topo =
            topology("chain") {
                router("r1") {
                    hardware { replication { maxRoutes = 1 } }
                    slot(0) {
                        port(name = "source", speed = 10.gbps)
                        port(name = "uplink", speed = 10.gbps)
                    }
                }
                router("r2") {
                    slot(0) {
                        port(name = "downlink", speed = 10.gbps)
                        port(name = "out", speed = 1.gbps)
                    }
                }
                link("r1:uplink", "r2:downlink")
            }
        val state =
            networkState(topo) {
                listOf("first" to 800.mbps, "dropped" to 2.gbps).forEachIndexed { i, (id, rate) ->
                    stream(id) {
                        group = "232.1.1.${i + 1}"
                        bandwidth = rate
                        dscp = 34
                        forward("r1", "source", "uplink")
                        forward("r2", "downlink", "out")
                    }
                }
            }
        val (first, dropped) = state.endToEndDelays(topo)
        assertEquals(0.0, first.quality.single().lossRate, 1e-9)
        assertTrue(first.isCompliant, first.findings.toString())
        assertEquals(1.0, dropped.quality.single().lossRate)

        val delivery = state.delivery(topo)
        val out = InterfaceRef("r2", "out")
        val droppedStream = state.stream("dropped")
        assertEquals(0.0, delivery.offeredAt(droppedStream, InterfaceRef("r1", "uplink")))
        assertEquals(0.0, delivery.arrivingAt(droppedStream, "r2"))
        assertEquals(1.0, delivery.arrivingAt(droppedStream, "r1"))
        assertEquals(800.mbps, state.egressDemand(out, delivery))
        assertEquals(2.8.gbps, state.egressDemand(out), "without a delivery the offered load is counted")
        assertEquals(800.mbps, state.networkSummary(topo).multicastLinkBandwidth)
        assertEquals(1.0, StreamDelivery.OFFERED.arrivingAt(droppedStream, "r2"))
    }

    @Test
    fun `one stream's upstream loss relieves another stream downstream`() {
        // Two streams in opposite directions over a 1G link meet in each other's receiver queues.
        val topo =
            topology("cross") {
                listOf("a", "b").forEach { id ->
                    router(id) {
                        slot(0) {
                            port(name = "source", speed = 10.gbps)
                            port(name = "link", speed = 1.gbps)
                            port(name = "out", speed = 1.gbps)
                        }
                    }
                }
                link("a:link", "b:link")
            }
        val state =
            networkState(topo) {
                stream("ab") {
                    group = "232.1.1.1"
                    bandwidth = 1.5.gbps
                    dscp = 34
                    forward("a", "source", "link", "out")
                    forward("b", "link", "out")
                }
                stream("ba") {
                    group = "232.1.1.2"
                    bandwidth = 1.5.gbps
                    dscp = 34
                    forward("b", "source", "link", "out")
                    forward("a", "link", "out")
                }
            }
        val delivery = state.delivery(topo)
        val ab = state.stream("ab")
        // a:link carries only "ab" (1.5G on 1G): 1/3 lost, so 1G reaches b.
        assertEquals(1.0 / 1.5, delivery.arrivingAt(ab, "b"), 1e-6)
        // b:out gets 1G of "ab" and 1.5G of "ba" on 1G: "ab" keeps 1 / 2.5 there.
        val report = state.endToEndDelay(topo, "ab")
        val viaB = report.quality.single { it.receiver == InterfaceRef("b", "out") }
        assertEquals(1 - (1.0 / 1.5) * (1.0 / 2.5), viaB.lossRate, 1e-6)
    }

    @Test
    fun `the delivery is computed once per state and topology`() {
        val state = video(fanOut, 1.gbps)
        val reports = state.endToEndDelays(fanOut)
        assertSame(reports, state.endToEndDelays(fanOut))
        assertSame(reports.first(), state.endToEndDelay(fanOut, "tv"), "a single stream reuses the same evaluation")
        assertNotSame(reports, state.copy().endToEndDelays(fanOut), "a copy is evaluated anew")
        assertEquals(reports, state.copy().endToEndDelays(fanOut))
        assertEquals(state, state.copy(), "the cache is not part of the state")
        // Without losses nothing is thinned.
        assertSame(StreamDelivery.OFFERED, state.delivery(fanOut))
    }

    @Test
    fun `a stream leaves an overflowing queue with at most the queue's depth as burst`() {
        val topo =
            topology("shallow-chain") {
                router("r1") {
                    qos("shallow") {
                        queue(0, "video") {
                            dscp(34)
                            maxDepth = 10.kilobytes
                        }
                    }
                    slot(0) {
                        port(name = "source", speed = 10.gbps)
                        port(name = "uplink", speed = 10.gbps)
                    }
                }
                router("r2") {
                    slot(0) {
                        port(name = "downlink", speed = 10.gbps)
                        port(name = "out", speed = 10.gbps)
                    }
                }
                link("r1:uplink", "r2:downlink")
            }
        val state =
            networkState(topo) {
                stream("tv") {
                    group = "232.1.1.1"
                    bandwidth = 1.gbps
                    burst = 40.kilobytes
                    dscp = 34
                    forward("r1", "source", "uplink")
                    forward("r2", "downlink", "out")
                }
            }
        val (first, second) =
            state
                .endToEndDelay(topo, "tv")
                .receivers
                .single()
                .hops
        assertTrue(first.losses.getValue(FindingCode.BUFFER_OVERFLOW) > 0.0)
        val r1 = topo.router("r1")
        assertEquals(r1.effectiveQueueDepth(r1.interfaceNamed("uplink"), first.queue), second.arrivingBurst)
        assertTrue(second.arrivingBurst < 40.kilobytes)
    }

    @Test
    fun `competing streams bring the burst they grew upstream into a shared queue`() {
        // "far" is queued on r1's 1G uplink and grows its burst; "near" enters at r2 and meets it on r2:out.
        val topo =
            topology("merge") {
                router("r1") {
                    slot(0) {
                        port(name = "source", speed = 10.gbps)
                        port(name = "uplink", speed = 1.gbps)
                    }
                }
                router("r2") {
                    slot(0) {
                        port(name = "downlink", speed = 1.gbps)
                        port(name = "source", speed = 10.gbps)
                        port(name = "out", speed = 1.gbps)
                    }
                }
                link("r1:uplink", "r2:downlink")
            }
        val state =
            networkState(topo) {
                stream("far") {
                    group = "232.1.1.1"
                    bandwidth = 300.mbps
                    burst = 30.kilobytes
                    dscp = 34
                    forward("r1", "source", "uplink")
                    forward("r2", "downlink", "out")
                }
                stream("near") {
                    group = "232.1.1.2"
                    bandwidth = 300.mbps
                    burst = 30.kilobytes
                    dscp = 34
                    forward("r2", "source", "out")
                }
            }
        val (far, near) = state.endToEndDelays(topo)
        val out = InterfaceRef("r2", "out")
        val farAtOut =
            far.receivers
                .single()
                .hops
                .single { it.egressRef == out }
        val nearAtOut =
            near.receivers
                .single()
                .hops
                .single()
        assertTrue(farAtOut.arrivingBurst > 30.kilobytes)
        assertEquals(farAtOut.arrivingBurst, state.delivery(topo).burstAt(state.stream("far"), out))
        assertEquals(farAtOut.queueingDelay, nearAtOut.queueingDelay, "one queue, one bound, whichever stream is analysed")
    }

    @Test
    fun `software replication adds its CPU latency and the wait for earlier copies`() {
        val topo =
            topology("software") {
                router("r") {
                    hardware {
                        replication {
                            softwareLatency = 100.microseconds
                            rate = 1.mpps
                        }
                    }
                    slot(0) {
                        port(name = "source", speed = 100.gbps)
                        port(name = "out1", speed = 10.gbps)
                        port(name = "out2", speed = 10.gbps)
                    }
                }
            }
        val path = video(topo, 1.gbps).endToEndDelay(topo, "tv").receivers.first()
        val hop = path.hops.single()
        assertTrue(hop.transitDelay > 100.microseconds)
        assertEquals(1.microseconds, hop.replicationSkew, "two copies at 1 Mpps")
        assertEquals(path.fixedDelay + 1.microseconds + path.queueingDelay, path.delayBound)
        assertTrue(hop.replicationWait > Duration.ZERO, "the CPU is busy with the stream")
        assertEquals(path.fixedDelay + 500.nanoseconds + hop.expectedQueueingDelay + hop.replicationWait, path.expectedDelay)
        assertEquals(path.fixedDelay + 1.microseconds + hop.guaranteedQueueingDelay, path.guaranteedDelayBound)
    }

    @Test
    fun `behind the first router a stream is no faster than its upstream port`() {
        // "tv" leaves r1 on a 1G uplink, so on r2 it cannot arrive faster than 1 Gbps.
        val topo =
            chain(receiverSpeed = 10.gbps).let { t ->
                t.copy(
                    routers =
                        t.routers.map { r ->
                            if (r.id != "r1") {
                                r
                            } else {
                                r
                                    .copy(
                                        slots =
                                            r.slots.map { slot ->
                                                slot
                                                    .copy(
                                                        interfaces =
                                                            slot.interfaces.map {
                                                                if (it.name == "uplink") it.copy(shapingRate = 1.gbps) else it
                                                            },
                                                    )
                                            },
                                    )
                            }
                        },
                )
            }
        val state =
            networkState(topo) {
                stream("tv") {
                    group = "232.1.1.1"
                    bandwidth = 500.mbps
                    burst = 30.kilobytes
                    dscp = 34
                    forward("r1", "source", "uplink")
                    forward("r2", "downlink", "out")
                }
            }
        val hop =
            state
                .endToEndDelay(topo, "tv")
                .receivers
                .single()
                .hops[1]
        val r2 = topo.router("r2")
        val out = r2.interfaceNamed("out")

        fun bound(peak: sk.open.mnetcast.jungle.simulator.units.Bandwidth?) =
            r2
                .queueingDelayBound(
                    out,
                    hop.queue,
                    hop.arrivingBurst,
                    500.mbps,
                    peak,
                    if (peak == null) 0.bytes else 1400.bytes,
                    1400.bytes,
                    hop.serviceRate,
                )
        assertEquals(bound(1.gbps), hop.queueingDelay)
        assertTrue(hop.queueingDelay < bound(null), "the upstream port's rate tightens the bound")
    }

    @Test
    fun `buffer overflow and budget findings are quantified`() {
        val topo =
            topology("shallow") {
                router("r") {
                    qos("shallow") {
                        queue(0, "video") {
                            dscp(34)
                            maxDepth = 10.kilobytes
                        }
                    }
                    slot(0) {
                        port(name = "source", speed = 100.gbps)
                        port(name = "out1", speed = 10.gbps)
                        port(name = "out2", speed = 10.gbps)
                    }
                }
            }
        val report =
            video(topo, 1.gbps)
                .let { state ->
                    state
                        .copy(
                            streams =
                                state.streams.map {
                                    it.copy(burst = 40.kilobytes, packetSize = 1000.bytes, maxDelay = 1.microseconds)
                                },
                        )
                }.endToEndDelay(topo, "tv")
        val overflow = report.errors.first { it.code == FindingCode.BUFFER_OVERFLOW }
        assertEquals(0.75, overflow.magnitude, 1e-9)
        assertEquals(0.75, report.quality.first().lossRate, 1e-9)
        val budget = report.errors.first { it.code == FindingCode.BUDGET_EXCEEDED }
        val quality = report.quality.first { it.receiver == budget.at }
        assertEquals(quality.delayBound / 1.microseconds - 1, budget.magnitude, 1e-9)
        assertTrue(quality.budgetMargin!! < Duration.ZERO)
        assertFalse(report.isCompliant)
    }

    @Test
    fun `network summary reports utilization, tree cost and headroom`() {
        val topo = chain()
        val state =
            networkState(topo) {
                stream("tv") {
                    group = "232.1.1.1"
                    bandwidth = 2.gbps
                    forward("r1", "source", "uplink")
                    forward("r2", "downlink", "out")
                }
                interfaceLoad("r2", "downlink") { backgroundTraffic = 1.gbps }
            }
        val summary = state.networkSummary(topo)
        assertEquals(0.2, summary.maxLinkUtilization, 1e-9)
        assertEquals(0.2, summary.p95LinkUtilization, 1e-9)
        assertEquals(2.gbps, summary.multicastLinkBandwidth)
        assertTrue(summary.activeRendezvousPoints.isEmpty())
        assertEquals(setOf("r1", "r2"), summary.replicationHeadroom.keys)
        assertTrue(summary.minReplicationHeadroom in 0.0..1.0)
        assertTrue(summary.minStateTableHeadroom in 0.0..1.0)
        assertEquals(
            NetworkSummary(0.0, 0.0, Bandwidth.ZERO, emptySet(), emptyMap(), emptyMap()),
            NetworkState(fanOut.name).networkSummary(fanOut),
        )
        assertEquals(1.0, NetworkState(fanOut.name).networkSummary(fanOut).minReplicationHeadroom)
    }

    @Test
    fun `background keeps its queue mix when squeezed to zero and back`() {
        val mixed =
            InterfaceLoad(
                backgroundTraffic = 4.gbps,
                backgroundByQueue = mapOf(1 to TrafficProfile(1.gbps, burst = 100.kilobytes)),
                ingressBackgroundTraffic = 1.gbps,
            )
        val squeezed = mixed.withBackground(Bandwidth.ZERO, Bandwidth.ZERO)
        assertTrue(squeezed.backgroundByQueue.isEmpty())
        assertEquals(BackgroundMix(4.gbps, mixed.backgroundByQueue), squeezed.backgroundMix)
        val restored = squeezed.withBackground(4.gbps, 1.gbps)
        assertEquals(mixed.backgroundByQueue, restored.backgroundByQueue)
        assertEquals(restored, restored.withBackground(4.gbps, 1.gbps), "applying the same change again changes nothing")
        assertEquals(
            mapOf(1 to TrafficProfile(2.gbps, burst = 200.kilobytes)),
            squeezed.withBackground(8.gbps, Bandwidth.ZERO).backgroundByQueue,
        )
        assertEquals(BackgroundMix(3.gbps, emptyMap()), InterfaceLoad().withBackground(3.gbps, Bandwidth.ZERO).backgroundMix)
        assertNull(InterfaceLoad().withBackground(Bandwidth.ZERO, Bandwidth.ZERO).backgroundMix)
    }
}

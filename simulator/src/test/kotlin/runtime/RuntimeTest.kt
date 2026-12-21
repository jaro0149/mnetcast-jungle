package sk.open.mnetcast.jungle.simulator.runtime

import sk.open.mnetcast.jungle.simulator.builder.networkState
import sk.open.mnetcast.jungle.simulator.builder.topology
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.MulticastFabricPriority
import sk.open.mnetcast.jungle.simulator.model.MulticastReplication
import sk.open.mnetcast.jungle.simulator.model.ReplicationArchitecture
import sk.open.mnetcast.jungle.simulator.model.SharedBuffer
import sk.open.mnetcast.jungle.simulator.model.SwitchingMode
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.bytes
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.mbps
import sk.open.mnetcast.jungle.simulator.units.megabytes
import sk.open.mnetcast.jungle.simulator.units.mpps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.microseconds

class RuntimeTest {
    @Test
    fun `traffic profile aggregation preserves peaks only when both sides are bounded`() {
        val one = TrafficProfile(1.gbps, burst = 10.bytes, peakRate = 4.gbps, maxPacket = 2.bytes)
        val two = TrafficProfile(2.gbps, burst = 20.bytes, peakRate = 5.gbps, maxPacket = 3.bytes)
        val aggregate = one + two
        assertEquals(3.gbps, aggregate.rate)
        assertEquals(30.bytes, aggregate.burst)
        assertEquals(9.gbps, aggregate.peakRate)
        assertEquals(5.bytes, aggregate.maxPacket)
        assertEquals(3.gbps, listOf(one, two).sum().rate)
        assertEquals(TrafficProfile.NONE, emptyList<TrafficProfile>().sum())
        assertEquals(null, (one + TrafficProfile(1.gbps, burst = 1.bytes)).effectivePeakRate)
        assertEquals(null, one.withoutPeakRate().peakRate)
        assertEquals(2.gbps, TrafficProfile(2.gbps).effectivePeakRate)
        assertFailsWith<IllegalArgumentException> { TrafficProfile(Bandwidth(-1)) }
        assertFailsWith<IllegalArgumentException> { TrafficProfile(1.gbps, burst = 1.bytes, maxPacket = 2.bytes) }
    }

    @Test
    fun `network state calculates traffic and forwarding demand per interface and router`() {
        val topo = simpleTopology()
        val state =
            networkState(topo) {
                stream("video") {
                    group = "239.1.1.1"
                    bandwidth = 2.gbps
                    packetSize = 1000.bytes
                    forward("r1", "source", "uplink")
                    forward("r2", "downlink", "receiver")
                }
                interfaceLoad("r2", "receiver") {
                    backgroundTraffic = 1.gbps
                    backgroundPacketSize = 500.bytes
                    background(1, 250.mbps, burst = 10.bytes)
                }
            }
        val out = InterfaceRef("r2", "receiver")
        assertEquals(2.gbps, state.multicastEgress(out))
        assertEquals(3.gbps, state.egressDemand(out))
        assertEquals(0.3, state.egressUtilization(topo, out))
        assertEquals(1, state.streamsInQueue(topo, out, 2).size)
        assertEquals(750.mbps, state.backgroundInQueue(topo, out, 0).rate)
        assertEquals(250.mbps, state.backgroundInQueue(topo, out, 1).rate)
        assertEquals(2.gbps, state.replicationThroughputDemand("r1"))
        assertEquals(250_000L, state.replicationDemand("r1").packetsPerSecond)
        assertEquals(500_000.0, state.forwardingDemand("r2").packetsPerSecond.toDouble())
        assertEquals(0, state.streamsOut(InterfaceRef("r1", "unused")).size)
    }

    @Test
    fun `ingress demand sums arriving streams and background against physical speed`() {
        val topo = simpleTopology()
        val state =
            networkState(topo) {
                stream("video-a") {
                    group = "239.1.1.1"
                    bandwidth = 2.gbps
                    forward("r1", "source", "uplink")
                    forward("r2", "downlink", "receiver")
                }
                stream("video-b") {
                    group = "239.1.1.2"
                    bandwidth = 1.gbps
                    forward("r1", "source", "uplink")
                    forward("r2", "downlink", "receiver")
                }
                interfaceLoad("r2", "downlink") { ingressBackgroundTraffic = 7.gbps }
            }
        val transitIngress = InterfaceRef("r2", "downlink")
        val sourceIngress = InterfaceRef("r1", "source")
        val receiverEgress = InterfaceRef("r2", "receiver")

        assertEquals(2, state.streamsIn(transitIngress).size)
        assertEquals(3.gbps, state.multicastIngress(transitIngress))
        assertEquals(10.gbps, state.ingressDemand(transitIngress))
        assertEquals(1.0, state.ingressUtilization(topo, transitIngress))
        assertEquals(3.gbps, state.multicastIngress(sourceIngress))
        assertEquals(Bandwidth.ZERO, state.ingressDemand(receiverEgress))
        assertEquals(Bandwidth.ZERO, state.ingressDemand(InterfaceRef("r1", "uplink")))
    }

    @Test
    fun `ingress utilization uses physical speed rather than egress shaping`() {
        val topo =
            topology("shaped-ingress") {
                router("r") {
                    slot(0) {
                        port(name = "source", speed = 10.gbps) { shapingRate = 1.gbps }
                        port(name = "receiver", speed = 10.gbps)
                    }
                }
            }
        val state =
            networkState(topo) {
                stream("video") {
                    group = "239.1.1.1"
                    bandwidth = 2.gbps
                    forward("r", "source", "receiver")
                }
            }
        val source = InterfaceRef("r", "source")

        assertEquals(1.gbps, topo.interfaceAt(source).egressRate)
        assertEquals(10.gbps, topo.interfaceAt(source).speed)
        assertEquals(0.2, state.ingressUtilization(topo, source))
    }

    @Test
    fun `delay analysis reports receive-side overload at source and transit ingress`() {
        val topo = simpleTopology()
        val report =
            networkState(topo) {
                stream("video") {
                    group = "239.1.1.1"
                    bandwidth = 2.gbps
                    forward("r1", "source", "uplink")
                    forward("r2", "downlink", "receiver")
                }
                interfaceLoad("r1", "source") { ingressBackgroundTraffic = 9.gbps }
                interfaceLoad("r2", "downlink") { ingressBackgroundTraffic = 9.gbps }
            }.endToEndDelay(topo, "video")

        assertEquals(
            1,
            report.errors.count { it.at == InterfaceRef("r1", "source") && it.message.contains("ingress overloaded") },
        )
        assertEquals(
            1,
            report.errors.count { it.at == InterfaceRef("r2", "downlink") && it.message.contains("ingress overloaded") },
        )
    }

    @Test
    fun `fabric demand accounts for remote engines and replication architecture`() {
        val demands =
            ReplicationArchitecture.values().associateWith { architecture ->
                val topo = chassis(architecture)
                val state =
                    networkState(topo) {
                        stream("fanout") {
                            group = "239.2.2.2"
                            bandwidth = 2.gbps
                            forward("chassis", "in", "local", "eth1/0", "eth1/1")
                        }
                    }
                state.fabricDemand(topo, "chassis")
            }
        assertEquals(4.gbps, demands.getValue(ReplicationArchitecture.INGRESS).engine(1).multicastToFabric)
        assertEquals(2.gbps, demands.getValue(ReplicationArchitecture.EGRESS).engine(1).multicastToFabric)
        assertEquals(2.gbps, demands.getValue(ReplicationArchitecture.FABRIC).engine(1).multicastToFabric)
        assertEquals(2.gbps, demands.getValue(ReplicationArchitecture.FABRIC).engine(2).multicastFromFabric)
        assertEquals(2.gbps, demands.getValue(ReplicationArchitecture.FABRIC).coreDemand)
        assertFailsWith<NoSuchElementException> { demands.getValue(ReplicationArchitecture.FABRIC).engine(99) }
    }

    @Test
    fun `fabric contention applies each multicast priority and congestion boundary`() {
        val below = EngineFabricDemand(1, 10.gbps, 0.gbps, 8.gbps, 4.gbps, MulticastFabricPriority.BELOW_UNICAST)
        val same = below.copy(priority = MulticastFabricPriority.SAME_AS_UNICAST)
        val above = below.copy(priority = MulticastFabricPriority.ABOVE_UNICAST)
        assertEquals(2.gbps, below.fromFabricExcess)
        assertEquals(2.gbps, below.multicastLossFromFabric)
        assertEquals(0.gbps, below.unicastThrottled)
        assertEquals(2.0 / 3.0, same.multicastLossFromFabric.inGbps, 0.000001)
        assertEquals(4.0 / 3.0, same.unicastThrottled.inGbps, 0.000001)
        assertEquals(0.gbps, above.multicastLossFromFabric)
        assertEquals(2.gbps, above.unicastThrottled)
        assertTrue(above.isCongested)
        assertFalse(
            above
                .copy(
                    multicastToFabric = 10.gbps,
                    unicastFromFabric = 4.gbps,
                    multicastFromFabric = 0.gbps,
                ).copy(uplinkCapacity = 20.gbps)
                .isCongested,
        )
    }

    @Test
    fun `validate against aggregates topology queue and duplicate stream errors`() {
        val topo = simpleTopology()
        val stream =
            MulticastStream(
                id = "duplicate",
                group = "239.1.1.1",
                bandwidth = 1.gbps,
                forwarding = listOf(MulticastForwardingEntry("unknown", "in", setOf("out"))),
            )
        val broken =
            NetworkState(
                topologyName = "wrong-topology",
                streams = listOf(stream, stream),
                interfaceLoads = mapOf(InterfaceRef("r1", "missing") to InterfaceLoad()),
            )
        val error = assertFailsWith<IllegalArgumentException> { broken.validateAgainst(topo) }
        assertTrue(error.message!!.contains("wrong-topology"))
        assertTrue(error.message!!.contains("unknown router"))
        assertTrue(error.message!!.contains("duplicate stream id"))
        assertTrue(error.message!!.contains("unknown interface"))
        val unknownQueue =
            NetworkState(
                topologyName = topo.name,
                interfaceLoads =
                    mapOf(
                        InterfaceRef("r2", "receiver") to
                            InterfaceLoad(backgroundTraffic = 1.gbps, backgroundByQueue = mapOf(99 to TrafficProfile(1.gbps))),
                    ),
            )
        assertFailsWith<IllegalArgumentException> { unknownQueue.validateAgainst(topo) }
        assertFailsWith<IllegalArgumentException> {
            InterfaceLoad(backgroundTraffic = 1.gbps, backgroundByQueue = mapOf(2 to TrafficProfile(2.gbps)))
        }
        assertFailsWith<IllegalArgumentException> {
            InterfaceLoad(ingressBackgroundTraffic = Bandwidth(-1))
        }
        // An entry may end the stream (the rendezvous point of a bidirectional tree), but not take a standby copy
        // on its incoming or outgoing interfaces.
        assertEquals(0, MulticastForwardingEntry("r1", "in", emptySet()).fanOut)
        assertFailsWith<IllegalArgumentException> {
            MulticastForwardingEntry("r1", "in", setOf("out"), standby = "in")
        }
        assertFailsWith<IllegalArgumentException> {
            MulticastForwardingEntry("r1", "in", setOf("out"), standby = "out")
        }
        assertFailsWith<IllegalArgumentException> {
            MulticastForwardingEntry("r1", "in", setOf("in"))
        }
        assertFailsWith<IllegalArgumentException> {
            MulticastStream(
                "bad",
                "239.0.0.1",
                bandwidth = 1.gbps,
                forwarding =
                    listOf(
                        MulticastForwardingEntry("r1", "source", setOf("uplink")),
                        MulticastForwardingEntry("r1", "source", setOf("unused")),
                    ),
            )
        }
    }

    @Test
    fun `end to end analysis reports bounded receiver paths and qos errors`() {
        val topo = simpleTopology()
        val state =
            networkState(topo) {
                stream("healthy") {
                    group = "239.3.3.3"
                    bandwidth = 1.gbps
                    packetSize = 1000.bytes
                    forward("r1", "source", "uplink")
                    forward("r2", "downlink", "receiver")
                }
            }
        val report = state.endToEndDelay(topo, "healthy")
        assertEquals(1, report.receivers.size)
        assertEquals(
            2,
            report.receivers
                .single()
                .hops.size,
        )
        assertTrue(report.receivers.single().delayBound > report.receivers.single().fixedDelay)
        assertTrue(report.isCompliant)
        assertEquals(report, state.endToEndDelays(topo).single())
        assertFailsWith<NoSuchElementException> { state.endToEndDelay(topo, "missing") }

        val limited =
            topology("limited") {
                router("r") {
                    hardware {
                        replication {
                            throughput = 1.gbps
                            rate = 1.mpps
                        }
                        forwardingRate = 1.mpps
                        switchingMode = SwitchingMode.STORE_AND_FORWARD
                        buffer = SharedBuffer(capacity = 1.megabytes)
                    }
                    slot(0) {
                        port(name = "source", speed = 1.gbps)
                        port(name = "receiver", speed = 1.gbps) { mtu = 68 }
                    }
                }
            }
        val overloaded =
            networkState(limited) {
                stream("oversize") {
                    group = "239.4.4.4"
                    bandwidth = 2.gbps
                    packetSize = 1500.bytes
                    maxDelay = 1.microseconds
                    forward("r", "source", "receiver")
                }
            }.endToEndDelay(limited, "oversize")
        assertFalse(overloaded.isCompliant)
        assertTrue(overloaded.errors.any { it.message.contains("MTU") })
        assertTrue(overloaded.errors.any { it.message.contains("overloaded") })
        assertTrue(overloaded.errors.any { it.message.contains("budget") })
    }

    private fun simpleTopology() =
        topology("simple") {
            router("r1") {
                slot(0) {
                    port(name = "source")
                    port(name = "uplink")
                }
            }
            router("r2") {
                slot(0) {
                    port(name = "downlink")
                    port(name = "receiver")
                }
            }
            link("r1:uplink", "r2:downlink")
        }

    private fun chassis(architecture: ReplicationArchitecture) =
        topology("chassis-$architecture") {
            router("chassis") {
                hardware {
                    switchFabricBandwidth = 100.gbps
                    fabricSpeedup = 1.0
                    multicastFabricPriority = MulticastFabricPriority.BELOW_UNICAST
                    replication { this.architecture = architecture }
                    buffer = SharedBuffer(capacity = 10.megabytes)
                    engine(2) { buffer = SharedBuffer(capacity = 10.megabytes) }
                }
                slot(0, engine = 1) {
                    port(name = "in", speed = 10.gbps)
                    port(name = "local", speed = 10.gbps)
                }
                slot(1, engine = 2) { ports(2, 10.gbps) }
            }
        }
}

package sk.open.mnetcast.jungle.simulator.builder

import sk.open.mnetcast.jungle.simulator.model.CongestionManagement
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.ReplicationArchitecture
import sk.open.mnetcast.jungle.simulator.model.SchedulerAlgorithm
import sk.open.mnetcast.jungle.simulator.model.SharedBuffer
import sk.open.mnetcast.jungle.simulator.model.SingleModeFibre
import sk.open.mnetcast.jungle.simulator.model.VoqBuffer
import sk.open.mnetcast.jungle.simulator.runtime.TrafficProfile
import sk.open.mnetcast.jungle.simulator.units.bytes
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.kilometers
import sk.open.mnetcast.jungle.simulator.units.mbps
import sk.open.mnetcast.jungle.simulator.units.megabytes
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.nanoseconds

class TopologyBuilderTest {
    @Test
    fun `router template defaults can be overridden and slots reopened`() {
        val template =
            routerTemplate {
                hardware {
                    model = "template-router"
                    baselineLatency = 2.nanoseconds
                    buffer = SharedBuffer(capacity = 10.megabytes)
                    replication { architecture = ReplicationArchitecture.FABRIC }
                }
                slot(1, lineCard = "two-port", engine = 4) {
                    naming = { slot, port -> "xe$slot/$port" }
                    ports(2, 40.gbps)
                }
            }

        val result =
            topology("template-lab") {
                defaultPortSpeed = 25.gbps
                defaultLinkLength = 12.kilometers
                router("r1", template) {
                    hardware {
                        model = "overridden-router"
                        baselineLatency = 5.nanoseconds
                        engine(4) { buffer = VoqBuffer(ingressCapacity = 1.megabytes, egressCapacity = 2.megabytes) }
                    }
                    slot(1) { port(name = "uplink", speed = 100.gbps) { mtu = 9000 } }
                    slot(2) { ports(1) }
                }
                router("r2") { slot(0) { ports(1) } }
                link("r1:uplink", "r2:eth0/0")
            }

        val r1 = result.router("r1")
        assertEquals("overridden-router", r1.hardware.model)
        assertEquals(5.nanoseconds, r1.hardware.baselineLatency)
        assertEquals(ReplicationArchitecture.FABRIC, r1.hardware.replication.architecture)
        assertEquals(
            setOf(0, 4),
            r1.hardware.forwardingEngines
                .map { it.id }
                .toSet(),
        )
        assertTrue(r1.hardware.engine(4).buffer is VoqBuffer)
        assertEquals(listOf("xe1/0", "xe1/1", "uplink", "eth2/0"), r1.interfaces.map { it.name })
        assertEquals(9000, r1.interfaceNamed("uplink").mtu)
        assertEquals(25.gbps, r1.interfaceNamed("eth2/0").speed)
        assertEquals(12.kilometers, result.links.single().length)
        assertEquals(40.gbps, result.interfaceAt(InterfaceRef("r1", "xe1/0")).speed)
    }

    @Test
    fun `qos builders and link bundle helpers preserve their settings`() {
        val result =
            topology("bundle-lab") {
                router("a") {
                    qos("video") {
                        scheduler = SchedulerAlgorithm.WRR
                        defaultQueue = 4
                        queue(3, "video") {
                            dscp(32, 34)
                            weight = 7
                            shapingRate = 3.gbps
                            congestion = CongestionManagement.ECN
                        }
                        queue(4, "other")
                    }
                    slot(0) { ports(2, 10.gbps) }
                }
                router("b") { slot(0) { ports(2, 10.gbps) } }
                bundle("a", "b", id = "lag") {
                    length = 200.kilometers
                    member("eth0/0", "eth0/0") { id = "member-a" }
                    members("eth0/1" to "eth0/1")
                }
            }

        val policy = result.router("a").qos
        assertEquals("video", policy.name)
        assertEquals(SchedulerAlgorithm.WRR, policy.scheduler)
        assertEquals(4, policy.defaultQueueId)
        assertEquals(7, policy.queueFor(34).weight)
        assertEquals(CongestionManagement.ECN, policy.queue(3).congestion)
        assertEquals("member-a", result.links.first().id)
        assertEquals(listOf("lag", "lag"), result.links.map { it.bundle })
        assertEquals(2, result.bundleOrNull("lag")?.members?.size)
        assertEquals(20.gbps, result.bundleOrNull("lag")?.let(result::capacityOf))
        assertTrue(result.bundleOrNull("lag")!!.connects("a"))
        assertNull(result.bundleOrNull("absent"))
        assertSame(policy.queue(4), policy.queueFor(46))
    }

    @Test
    fun `link defaults can be overridden and invalid topology declarations fail`() {
        val result =
            topology("link-defaults") {
                defaultLinkLength = 4.kilometers
                defaultLinkMedium = SingleModeFibre()
                router("a") { slot(0) { ports(2) } }
                router("b") { slot(0) { ports(2) } }
                link("a:eth0/0", "b:eth0/0")
                link("a", "eth0/1", "b", "eth0/1") { length = 5.kilometers }
            }

        assertEquals(4.kilometers, result.links[0].length)
        assertEquals(5.kilometers, result.links[1].length)
        assertFailsWith<IllegalArgumentException> {
            topology("duplicate-router") {
                router("r")
                router("r")
            }
        }
        assertFailsWith<IllegalArgumentException> {
            topology("unknown-interface") {
                router("a")
                router("b")
                link("a:missing", "b:missing")
            }
        }
        assertFailsWith<IllegalArgumentException> {
            topology("empty-bundle") {
                bundle("a", "b") {}
            }
        }
        assertFailsWith<IllegalArgumentException> {
            topology("bad-qos") {
                router("r") {
                    qos { }
                }
            }
        }
    }

    @Test
    fun `network state builder applies stream and interface load defaults`() {
        val topo =
            topology("runtime-builder") {
                router("r") { slot(0) { ports(2) } }
            }
        val state =
            networkState(topo) {
                stream("broadcast") {
                    group = "239.1.1.1"
                    bandwidth = 1.gbps
                    forward("r", "eth0/0", "eth0/1")
                }
                interfaceLoad("r", "eth0/1") {
                    background(0, 100.mbps, burst = 10.bytes)
                    background(1, 200.mbps)
                    backgroundPacketSize = 100.bytes
                }
            }

        val stream = state.streams.single()
        assertNull(stream.source)
        assertEquals(1400.bytes, stream.packetSize)
        assertEquals(34, stream.dscp)
        assertEquals(stream.packetSize, stream.burst)
        assertEquals(
            300.mbps,
            state.interfaceLoads.values
                .single()
                .backgroundTraffic,
        )
        assertEquals(1, stream.fanOutAt("r"))
        assertEquals(1, stream.forwarding.single().fanOut)
        assertEquals(
            2,
            state.interfaceLoads.values
                .single()
                .backgroundByQueue.size,
        )
        assertEquals(InterfaceRef("r", "eth0/1"), state.interfaceLoads.keys.single())
    }

    @Test
    fun `runtime builder rejects incomplete streams and unknown references`() {
        val topo = topology("runtime-validation") { router("r") { slot(0) { ports(1) } } }
        assertFailsWith<IllegalArgumentException> {
            networkState(topo) { stream("missing-group") { bandwidth = 1.gbps } }
        }
        assertFailsWith<IllegalArgumentException> {
            networkState(topo) {
                stream("missing-rate") { group = "239.1.1.1" }
            }
        }
        assertFailsWith<IllegalArgumentException> {
            networkState(topo) {
                stream("unknown-router") {
                    group = "239.1.1.1"
                    bandwidth = 1.gbps
                    forward("absent", "in", "out")
                }
            }
        }
        assertFailsWith<IllegalArgumentException> {
            networkState(topo) {
                stream("bad-entry") {
                    group = "239.1.1.1"
                    bandwidth = 1.gbps
                    forward("r", "eth0/0", "eth0/0")
                }
            }
        }

        val unchecked =
            networkState(topo, validate = false) {
                stream("unknown-router") {
                    group = "239.1.1.1"
                    bandwidth = 1.gbps
                    forward("absent", "in", "out")
                }
            }
        assertEquals(1, unchecked.streams.size)
        assertFailsWith<IllegalArgumentException> { unchecked.validateAgainst(topo) }
    }

    @Test
    fun `network state builder allows assigning aggregate queue background explicitly`() {
        val topo = topology("explicit-load") { router("r") { slot(0) { ports(1) } } }
        val state =
            networkState(topo) {
                interfaceLoad("r", "eth0/0") {
                    backgroundTraffic = 2.gbps
                    background(2, 500.mbps)
                }
            }
        val load = state.interfaceLoads.values.single()
        assertEquals(2.gbps, load.backgroundTraffic)
        assertEquals(1.5.gbps, load.unassignedBackground)
        assertEquals(TrafficProfile(500.mbps), load.backgroundByQueue.getValue(2))
    }
}

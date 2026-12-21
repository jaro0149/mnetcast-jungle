package sk.open.mnetcast.jungle.simulator.model

import sk.open.mnetcast.jungle.simulator.builder.topology
import sk.open.mnetcast.jungle.simulator.units.DataSize
import sk.open.mnetcast.jungle.simulator.units.bytes
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.gigabytes
import sk.open.mnetcast.jungle.simulator.units.kilometers
import sk.open.mnetcast.jungle.simulator.units.mbps
import sk.open.mnetcast.jungle.simulator.units.megabytes
import sk.open.mnetcast.jungle.simulator.units.meters
import sk.open.mnetcast.jungle.simulator.units.mpps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration
import kotlin.time.Duration.Companion.microseconds
import kotlin.time.Duration.Companion.nanoseconds

class ModelTest {
    @Test
    fun `buffer architectures calculate capacities reservations and multicast limits`() {
        val fullyShared = SharedBuffer(capacity = 10.megabytes, perPortGuaranteed = 0.bytes, alpha = 1.0, multicastReserved = 2.megabytes)
        assertEquals(10.megabytes, fullyShared.totalCapacity)
        assertEquals(2.megabytes, fullyShared.reserved(12))
        assertEquals(6.megabytes, fullyShared.multicastDepthCeiling(12))

        val guaranteed =
            SharedBuffer(
                capacity = 20.megabytes,
                perPortGuaranteed = 1.megabytes,
                alpha = 1.0,
                multicastReserved = 2.megabytes,
            )
        assertEquals(4.megabytes, guaranteed.reserved(2))
        assertEquals(16.megabytes, guaranteed.sharedPool(2))
        assertEquals(11.megabytes, guaranteed.multicastDepthCeiling(2))

        val ingressVoq =
            VoqBuffer(
                ingressCapacity = 4.gigabytes,
                egressCapacity = 8.megabytes,
                multicastQueueing = MulticastQueueing.INGRESS_FABRIC_QUEUES,
            )
        val egressVoq = ingressVoq.copy(multicastQueueing = MulticastQueueing.EGRESS)
        assertEquals(4.gigabytes + 8.megabytes, ingressVoq.totalCapacity)
        assertEquals(0.bytes, ingressVoq.reserved(5))
        assertEquals(4.gigabytes, ingressVoq.multicastDepthCeiling(5))
        assertEquals(8.megabytes, egressVoq.multicastUsableCapacity)
    }

    @Test
    fun `buffer and hardware constructors reject invalid resource limits`() {
        assertFailsWith<IllegalArgumentException> { SharedBuffer(capacity = 0.bytes) }
        assertFailsWith<IllegalArgumentException> { SharedBuffer(alpha = 0.0) }
        assertFailsWith<IllegalArgumentException> { SharedBuffer(multicastReserved = 33.megabytes) }
        assertFailsWith<IllegalArgumentException> { SharedBuffer(perPortGuaranteed = (-1).bytes) }
        assertFailsWith<IllegalArgumentException> { VoqBuffer(egressCapacity = 0.bytes) }
        assertFailsWith<IllegalArgumentException> { ForwardingEngine(-1) }
        assertFailsWith<IllegalArgumentException> { MulticastReplication(throughput = 0.gbps) }
        assertFailsWith<IllegalArgumentException> { MulticastReplication(maxRoutes = 0) }
        assertFailsWith<IllegalArgumentException> { MulticastReplication(maxOutgoingInterfaces = 0) }
        assertFailsWith<IllegalArgumentException> { RouterHardware(fabricSpeedup = Double.POSITIVE_INFINITY) }
        assertFailsWith<IllegalArgumentException> { RouterHardware(forwardingEngines = emptyList()) }
        assertFailsWith<IllegalArgumentException> {
            RouterHardware(forwardingEngines = listOf(ForwardingEngine(1), ForwardingEngine(1)))
        }
    }

    @Test
    fun `qos policy classifies queues and computes service ordering and shaping`() {
        val priority = QueueConfig(4, "priority", strictPriority = true, shapingFraction = 0.2)
        val business = QueueConfig(2, "business", weight = 3, dscp = setOf(10, 12))
        val default = QueueConfig(0, "default", weight = 1)
        val policy = QosPolicy("test", SchedulerAlgorithm.STRICT_PRIORITY_DWRR, listOf(default, business, priority))

        assertEquals(business, policy.queueFor(12))
        assertEquals(default, policy.queueFor(46))
        assertEquals(listOf(priority), policy.servedBefore(business))
        assertTrue(policy.isPriority(priority))
        assertFalse(policy.isPriority(default))
        assertEquals(listOf(default, business), policy.weightedQueues)
        assertEquals(2.gbps, priority.shapedRate(10.gbps))
        assertEquals(3.gbps, QueueConfig(0, "shaped", shapingRate = 3.gbps).shapedRate(10.gbps))
        assertTrue(priority.isShaped)
        assertFailsWith<IllegalArgumentException> {
            QosPolicy("invalid", SchedulerAlgorithm.WRR, emptyList(), defaultQueueId = 0)
        }
        assertFailsWith<IllegalArgumentException> {
            QosPolicy(
                "duplicate-dscp",
                SchedulerAlgorithm.WRR,
                listOf(QueueConfig(0, "a", dscp = setOf(34)), QueueConfig(1, "b", dscp = setOf(34))),
            )
        }
        assertFailsWith<IllegalArgumentException> { QueueConfig(-1, "bad") }
        assertFailsWith<IllegalArgumentException> { QueueConfig(0, "bad", dscp = setOf(64)) }
    }

    @Test
    fun `wrr shares bandwidth by packets and dwrr by bytes`() {
        fun video(scheduler: SchedulerAlgorithm): Pair<Router, NetworkInterface> {
            val topo =
                topology("schedulers") {
                    router("r") {
                        qos("two-queues") {
                            this.scheduler = scheduler
                            queue(0, "data") {
                                dscp(0)
                                weight = 50
                            }
                            queue(1, "video") {
                                dscp(34)
                                weight = 50
                            }
                        }
                        slot(0) { ports(1, 10.gbps) }
                    }
                }
            val router = topo.router("r")
            return router to router.interfaces.single()
        }

        val (dwrr, dwrrPort) = video(SchedulerAlgorithm.DWRR)
        assertEquals(5.gbps, dwrr.minimumServiceRate(dwrrPort, dwrr.qos.queue(1), 500.bytes))

        val (wrr, wrrPort) = video(SchedulerAlgorithm.WRR)
        val queue = wrr.qos.queue(1)
        assertEquals(5.gbps, wrr.minimumServiceRate(wrrPort, queue))
        val smallPackets = wrr.minimumServiceRate(wrrPort, queue, 500.bytes)
        assertEquals(10.0 * 518 / (518 + 1518), smallPackets.inGbps, 1e-9)
        assertTrue(
            wrr.queueingDelayBound(wrrPort, queue, 64_000.bytes, packetSize = 500.bytes) >
                dwrr.queueingDelayBound(dwrrPort, dwrr.qos.queue(1), 64_000.bytes, packetSize = 500.bytes),
        )
    }

    @Test
    fun `interface link and bundle formulas validate endpoints`() {
        val iface =
            NetworkInterface(
                "uplink",
                slot = 1,
                port = 2,
                speed = 10.gbps,
                mtu = 9000,
                shapingRate = 3.gbps,
            )
        assertEquals(3.gbps, iface.egressRate)
        assertEquals(1018.bytes, iface.frameSize(1000.bytes))
        assertEquals(9018.bytes, iface.maxFrameSize)
        assertTrue(iface.serializationDelay(1000.bytes).isPositive())
        assertFailsWith<IllegalArgumentException> { iface.copy(shapingRate = 11.gbps) }
        assertFailsWith<IllegalArgumentException> { iface.copy(mtu = 67) }
        assertFailsWith<IllegalArgumentException> { Slot(1, interfaces = listOf(iface, iface.copy(name = "other"))) }

        val a = InterfaceRef("a", "p0")
        val b = InterfaceRef("b", "p0")
        val link = Link("l", a, b)
        assertEquals(b, link.otherEnd(a))
        assertFailsWith<IllegalArgumentException> { link.otherEnd(InterfaceRef("c", "p0")) }
        assertFailsWith<IllegalArgumentException> { Link("same-router", a, InterfaceRef("a", "p1")) }
        val bundle = LinkBundle("lag", listOf(link.copy(bundle = "lag")))
        assertEquals(setOf("a", "b"), bundle.routers)
        assertTrue(bundle.connects("a"))
        assertFailsWith<IllegalArgumentException> { LinkBundle("empty", emptyList()) }
    }

    @Test
    fun `sequential replication delays later copies`() {
        fun router(
            architecture: ReplicationArchitecture,
            software: Boolean = false,
        ) = topology("replication") {
            router("r") {
                hardware {
                    fabricSpeedup = 1.0
                    replication {
                        this.architecture = architecture
                        rate = 1.mpps
                        if (software) softwareLatency = 100.microseconds
                    }
                }
                slot(0, engine = 1) {
                    port(name = "in", speed = 100.gbps)
                    port(name = "local", speed = 20.gbps)
                    repeat(3) { port(name = "remote$it", speed = 10.gbps) { forwardingEngine = 2 } }
                }
            }
        }.router("r")
        val packet = 1482.bytes // 1500 B frame: 100 ns on engine 1's 120 Gbps fabric uplink

        val ingress = router(ReplicationArchitecture.INGRESS)

        fun ifaces(r: Router) = listOf("local", "remote0", "remote1", "remote2").map(r::interfaceNamed)
        val inPort = ingress.interfaceNamed("in")
        val all = ifaces(ingress)
        assertEquals(200.nanoseconds, ingress.replicationSkew(inPort, ingress.interfaceNamed("remote1"), all, packet))
        assertEquals(
            Duration.ZERO,
            ingress.replicationSkew(inPort, ingress.interfaceNamed("local"), all, packet),
            "local copies skip the fabric",
        )
        assertEquals(Duration.ZERO, ingress.replicationSkew(inPort, all[1], all.take(2), packet), "one remote copy waits for nothing")
        assertEquals(ingress.transitDelay(inPort, all[1], packet), ingress.multicastTransitDelay(inPort, all[1], packet))

        val egress = router(ReplicationArchitecture.EGRESS)
        assertEquals(
            Duration.ZERO,
            egress.replicationSkew(egress.interfaceNamed("in"), egress.interfaceNamed("remote0"), ifaces(egress), packet),
        )

        val software = router(ReplicationArchitecture.EGRESS, software = true)
        val swIn = software.interfaceNamed("in")
        val swLocal = software.interfaceNamed("local")
        assertTrue(software.hardware.replication.isSoftware)
        assertEquals(3.microseconds, software.replicationSkew(swIn, swLocal, ifaces(software), packet), "4 copies at 1 Mpps")
        assertEquals(software.transitDelay(swIn, swLocal, packet) + 100.microseconds, software.multicastTransitDelay(swIn, swLocal, packet))
        assertFailsWith<IllegalArgumentException> { software.replicationSkew(swIn, swIn, ifaces(software), packet) }
        assertFailsWith<IllegalArgumentException> { MulticastReplication(softwareLatency = (-1).microseconds) }
    }

    @Test
    fun `router calculates engine locality transit queue service and packet rate`() {
        val topo =
            topology("router-calculations") {
                router("r") {
                    hardware {
                        baselineLatency = 1.microseconds
                        fabricLatency = 2.microseconds
                        switchingMode = SwitchingMode.CUT_THROUGH
                        fabricSpeedup = 1.5
                        buffer = SharedBuffer(capacity = 10.megabytes)
                        engine(2) { buffer = SharedBuffer(capacity = 4.megabytes) }
                    }
                    qos("two-queues") {
                        queue(0, "bulk") { weight = 3 }
                        queue(1, "realtime") { weight = 1 }
                    }
                    slot(0, engine = 1) {
                        port(name = "in", speed = 100.gbps)
                        port(name = "local", speed = 10.gbps)
                        port(name = "remote", speed = 10.gbps) { forwardingEngine = 2 }
                    }
                }
            }
        val router = topo.router("r")
        val ingress = router.interfaceNamed("in")
        val local = router.interfaceNamed("local")
        val remote = router.interfaceNamed("remote")
        assertTrue(router.crossesFabric(ingress, remote))
        assertFalse(router.crossesFabric(ingress, local))
        assertEquals(165.gbps, router.fabricUplinkOf(1))
        assertEquals(15.gbps, router.fabricUplinkOf(2))
        assertEquals(2, router.engineOf(remote).id)
        assertTrue(router.transitDelay(ingress, remote, 1000.bytes) > router.transitDelay(ingress, local, 1000.bytes))
        assertEquals(7.5.gbps, router.minimumServiceRate(local, router.qos.queue(0)))
        assertTrue(router.nonPreemptionDelay(local, router.qos.queue(0)).isPositive())
        assertTrue(router.effectiveQueueDepth(local, router.qos.queue(0)) > 0.bytes)
        assertTrue(router.queueingDelayBound(local, router.qos.queue(0), 10_000.bytes).isFinite())
        assertEquals(
            kotlin.time.Duration.INFINITE,
            router.queueingDelayBound(local, router.qos.queue(0), 1000.bytes, rate = 9.gbps),
        )
        assertTrue(router.queueingDelayBound(local, router.qos.queue(0), 1000.bytes, rate = 100.mbps, peakRate = 500.mbps).isFinite())
        assertTrue(router.queueingDelayBound(local, router.qos.queue(0), 1000.bytes, rate = 1.gbps, peakRate = 20.gbps).isFinite())
        assertFailsWith<IllegalArgumentException> {
            router.queueingDelayBound(local, router.qos.queue(0), 1000.bytes, rate = 1.gbps, peakRate = 500.mbps)
        }
        assertFailsWith<IllegalArgumentException> { router.queueingDelayBound(local, router.qos.queue(0), 10.bytes, maxPacket = 11.bytes) }
    }

    @Test
    fun `topology resolves links and reports duplicate or missing objects`() {
        val topo =
            topology("topology-model") {
                router("a") { slot(0) { ports(2, 10.gbps) } }
                router("b") { slot(0) { ports(2, 5.gbps) } }
                bundle("a", "b", id = "lag") { members("eth0/0" to "eth0/0", "eth0/1" to "eth0/1") }
            }
        val bundle = assertNotNull(topo.bundleOrNull("lag"))
        assertEquals(10.gbps, topo.capacityOf(bundle))
        assertEquals(5.gbps, topo.capacityOf(bundle.members.first()))
        assertEquals(bundle, topo.bundleOf(bundle.members.first()))
        assertNull(topo.linkAt(InterfaceRef("a", "edge")))
        assertEquals("a", topo.routerOrNull("a")?.id)
        assertFailsWith<NoSuchElementException> { topo.router("missing") }
        assertFailsWith<NoSuchElementException> { topo.interfaceAt(InterfaceRef("a", "missing")) }
        assertFailsWith<IllegalArgumentException> {
            topology("duplicate-link") {
                router("a") { slot(0) { ports(2) } }
                router("b") { slot(0) { ports(2) } }
                link("a:eth0/0", "b:eth0/0") { id = "same" }
                link("a:eth0/1", "b:eth0/1") { id = "same" }
            }
        }
    }

    @Test
    fun `physical media compute equipment and propagation delays`() {
        val twistedPair = TwistedPair(phyLatency = 10.microseconds)
        assertEquals(100.meters, twistedPair.maxLength)
        assertTrue(twistedPair.delay(50.meters) > 10.microseconds)

        val smf = SingleModeFibre(terminalLatency = 50.microseconds)
        assertEquals(SingleModeFibre().delay(10.kilometers) + 50.microseconds, smf.delay(10.kilometers))
        val mmf = MultiModeFibre(MultiModeGrade.OM4)
        assertEquals(400.meters, mmf.maxLength)
        assertEquals(100.meters.lightTravelTime(mmf.groupIndex), mmf.delay(100.meters))

        val relay = RadioRelay(maxHopLength = 50.kilometers, perHopLatency = 100.microseconds)
        assertEquals(1, relay.hopsOver(1.kilometers))
        assertEquals(2, relay.hopsOver(51.kilometers))
        assertEquals(51.kilometers.lightTravelTime(1.0003) + 200.microseconds, relay.delay(51.kilometers))
        assertFailsWith<IllegalArgumentException> {
            TwistedPair(category = TwistedPairCategory.CAT8).let {
                Link("too-long", InterfaceRef("a", "p"), InterfaceRef("b", "p"), 31.meters, it)
            }
        }
        assertIs<WirelessMedium>(FreeSpaceOptics())
    }
}

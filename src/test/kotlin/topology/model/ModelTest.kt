package sk.open.topology.model

import sk.open.topology.builder.topology
import sk.open.topology.units.DataSize
import sk.open.topology.units.bytes
import sk.open.topology.units.gbps
import sk.open.topology.units.gigabytes
import sk.open.topology.units.kilometers
import sk.open.topology.units.mbps
import sk.open.topology.units.megabytes
import sk.open.topology.units.meters
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.microseconds

class ModelTest {
    @Test
    fun `buffer architectures calculate capacities reservations and multicast limits`() {
        val shared = SharedBuffer(capacity = 10.megabytes, alpha = 1.0, multicastReserved = 2.megabytes)
        assertEquals(10.megabytes, shared.totalCapacity(12))
        assertEquals(2.megabytes, shared.reserved(12, 48))
        assertEquals(6.megabytes, shared.multicastDepthCeiling(12, 48))

        val dedicated = DedicatedBuffer(perPort = 2.megabytes)
        assertEquals(8.megabytes, dedicated.totalCapacity(4))
        assertEquals(8.megabytes, dedicated.reserved(4, 8))
        assertEquals(2.megabytes, dedicated.multicastDepthCeiling(4, 8))

        val hybrid =
            HybridBuffer(
                capacity = 20.megabytes,
                perPortGuaranteed = 1.megabytes,
                perQueueGuaranteed = 100.bytes,
                headroom = 1.megabytes,
                multicastReserved = 2.megabytes,
            )
        assertEquals(5.megabytes + 800.bytes, hybrid.reserved(2, 8))
        assertEquals(DataSize(15.megabytes.bytes - 800.bytes.bytes), hybrid.sharedPool(2, 8))
        assertTrue(hybrid.multicastDepthCeiling(2, 8) > 3.megabytes)

        val ingressVoq =
            VoqBuffer(
                ingressCapacity = 4.gigabytes,
                egressCapacity = 8.megabytes,
                multicastQueueing = MulticastQueueing.INGRESS_FABRIC_QUEUES,
            )
        val egressVoq = ingressVoq.copy(multicastQueueing = MulticastQueueing.EGRESS)
        assertEquals(4.gigabytes + 8.megabytes, ingressVoq.totalCapacity(5))
        assertEquals(0.bytes, ingressVoq.reserved(5, 20))
        assertEquals(4.gigabytes, ingressVoq.multicastDepthCeiling(5, 20))
        assertEquals(8.megabytes, egressVoq.multicastUsableCapacity)
    }

    @Test
    fun `buffer and hardware constructors reject invalid resource limits`() {
        assertFailsWith<IllegalArgumentException> { SharedBuffer(capacity = 0.bytes) }
        assertFailsWith<IllegalArgumentException> { SharedBuffer(alpha = 0.0) }
        assertFailsWith<IllegalArgumentException> { SharedBuffer(multicastReserved = 33.megabytes) }
        assertFailsWith<IllegalArgumentException> { DedicatedBuffer(perPort = 0.bytes) }
        assertFailsWith<IllegalArgumentException> { VoqBuffer(egressCapacity = 0.bytes) }
        assertFailsWith<IllegalArgumentException> { ForwardingEngine(-1) }
        assertFailsWith<IllegalArgumentException> { MulticastReplication(throughput = 0.gbps) }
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
    fun `interface link and bundle formulas validate endpoints`() {
        val iface =
            NetworkInterface(
                "uplink",
                slot = 1,
                port = 2,
                speed = 10.gbps,
                mtu = 9000,
                l2Overhead = 22.bytes,
                shapingRate = 3.gbps,
            )
        assertEquals(3.gbps, iface.egressRate)
        assertEquals(1022.bytes, iface.frameSize(1000.bytes))
        assertEquals(9022.bytes, iface.maxFrameSize)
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
                        engine(2) { buffer = DedicatedBuffer(perPort = 1.megabytes) }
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
        assertTrue(router.packetRateOversubscription > 0.0)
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
        assertTrue(Coax().equipmentDelay(1.kilometers) == Defaults.COAX_ACCESS_LATENCY)
        assertEquals(2, DslTechnology.values().size - 1)

        val smf = SingleModeFibre(regeneratorSpacing = 600.kilometers)
        assertEquals(1, smf.regeneratorsOver(1200.kilometers))
        assertEquals(0, smf.regeneratorsOver(100.kilometers))
        val mmf = MultiModeFibre(MultiModeGrade.OM4)
        assertEquals(400.meters, mmf.maxLength)
        assertEquals(kotlin.time.Duration.ZERO, mmf.equipmentDelay(100.meters))
        assertTrue(HollowCoreFibre().delay(1.kilometers) < SingleModeFibre().delay(1.kilometers))

        val relay = RadioRelay(maxHopLength = 50.kilometers, perHopLatency = 100.microseconds)
        assertEquals(1, relay.hopsOver(1.kilometers))
        assertEquals(2, relay.hopsOver(51.kilometers))
        assertEquals(200.microseconds, relay.equipmentDelay(51.kilometers))
        assertEquals(Satellite(orbit = Orbit.LEO).altitude, Satellite(orbit = Orbit.LEO).slantRange(0.kilometers))
        assertFailsWith<IllegalArgumentException> {
            TwistedPair(category = TwistedPairCategory.CAT8).let {
                Link("too-long", InterfaceRef("a", "p"), InterfaceRef("b", "p"), 31.meters, it)
            }
        }
        assertFailsWith<IllegalArgumentException> { Satellite(minElevationDegrees = 90.0) }
        assertIs<WirelessMedium>(FreeSpaceOptics())
    }
}

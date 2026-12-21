package sk.open.topology.sample

import sk.open.topology.model.InterfaceRef
import sk.open.topology.model.MultiModeFibre
import sk.open.topology.model.MulticastFabricPriority
import sk.open.topology.model.RadioRelay
import sk.open.topology.model.ReplicationArchitecture
import sk.open.topology.model.VoqBuffer
import sk.open.topology.runtime.endToEndDelays
import sk.open.topology.units.gbps
import sk.open.topology.units.gigabytes
import sk.open.topology.units.mbps
import sk.open.topology.units.meters
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds

class SampleTopologyE2ETest {
    @Test
    fun `sample campus topology and traffic exercise multicast forwarding end to end`() {
        val topology = buildSampleTopology()
        val state = buildSampleState(topology)
        val reports = state.endToEndDelays(topology).associateBy { it.streamId }

        assertEquals("campus-multicast", topology.name)
        assertEquals(5, topology.routers.size)
        assertEquals(8, topology.links.size)
        assertEquals(2, topology.bundleOrNull("core-ae0")?.members?.size)
        assertTrue(topology.links.any { it.medium is MultiModeFibre })
        assertTrue(topology.links.any { it.medium is RadioRelay })
        assertEquals(
            ReplicationArchitecture.FABRIC,
            topology
                .router("core1")
                .hardware.replication.architecture,
        )
        assertEquals(MulticastFabricPriority.BELOW_UNICAST, topology.router("core1").hardware.multicastFabricPriority)
        assertTrue(
            topology
                .router("core1")
                .hardware
                .engine(1)
                .buffer is VoqBuffer,
        )
        assertEquals(
            8.gigabytes,
            (
                topology
                    .router("core1")
                    .hardware
                    .engine(1)
                    .buffer as VoqBuffer
            ).ingressCapacity,
        )

        val video = state.streams.single { it.id == "tv-ch1" }
        val market = state.streams.single { it.id == "market-data" }
        assertEquals(4, video.forwarding.size)
        assertEquals(4, video.fanOutAt("core1"))
        assertEquals(500.mbps, market.bandwidth)
        assertEquals(11, reports.getValue("tv-ch1").receivers.size)
        assertEquals(2, reports.getValue("market-data").receivers.size)
        assertTrue(reports.getValue("tv-ch1").receivers.all { it.hops.isNotEmpty() })
        assertTrue(reports.values.all { it.worstCaseDelay > it.bestCaseDelay })
        assertTrue(reports.getValue("tv-ch1").worstCaseDelay < 1.milliseconds)
        assertTrue(reports.values.any { it.errors.isNotEmpty() })
        assertTrue(state.egressDemand(InterfaceRef("edge2", "eth0/0")) < topology.interfaceAt(InterfaceRef("edge2", "eth0/0")).speed)
        assertTrue(state.fabricDemand(topology, "core1").coreDemand > 0.gbps)
        assertEquals(
            200.meters,
            topology
                .bundleOrNull("core-ae0")!!
                .members
                .first()
                .length,
        )
    }
}

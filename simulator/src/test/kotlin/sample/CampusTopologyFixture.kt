package sk.open.mnetcast.jungle.simulator.sample

import sk.open.mnetcast.jungle.simulator.builder.networkState
import sk.open.mnetcast.jungle.simulator.builder.routerTemplate
import sk.open.mnetcast.jungle.simulator.builder.topology
import sk.open.mnetcast.jungle.simulator.model.CongestionManagement
import sk.open.mnetcast.jungle.simulator.model.MultiModeFibre
import sk.open.mnetcast.jungle.simulator.model.MultiModeGrade
import sk.open.mnetcast.jungle.simulator.model.MulticastFabricPriority
import sk.open.mnetcast.jungle.simulator.model.MulticastQueueing
import sk.open.mnetcast.jungle.simulator.model.RadioBand
import sk.open.mnetcast.jungle.simulator.model.RadioRelay
import sk.open.mnetcast.jungle.simulator.model.ReplicationArchitecture
import sk.open.mnetcast.jungle.simulator.model.SchedulerAlgorithm
import sk.open.mnetcast.jungle.simulator.model.SharedBuffer
import sk.open.mnetcast.jungle.simulator.model.SwitchingMode
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.model.VoqBuffer
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.units.bpps
import sk.open.mnetcast.jungle.simulator.units.bytes
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.gigabytes
import sk.open.mnetcast.jungle.simulator.units.kilobytes
import sk.open.mnetcast.jungle.simulator.units.kilometers
import sk.open.mnetcast.jungle.simulator.units.mbps
import sk.open.mnetcast.jungle.simulator.units.megabytes
import sk.open.mnetcast.jungle.simulator.units.meters
import sk.open.mnetcast.jungle.simulator.units.mpps
import sk.open.mnetcast.jungle.simulator.units.tbps
import kotlin.time.Duration.Companion.microseconds
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.nanoseconds

private val coreChassis =
    routerTemplate {
        hardware {
            model = "core-chassis-vOQ"
            switchFabricBandwidth = 14.4.tbps
            fabricSpeedup = 1.5
            multicastFabricPriority = MulticastFabricPriority.BELOW_UNICAST
            forwardingRate = 6.bpps
            baselineLatency = 3.5.microseconds
            fabricLatency = 2.microseconds
            replication {
                architecture = ReplicationArchitecture.FABRIC
                throughput = 7.2.tbps
                rate = 3.bpps
            }
            buffer =
                VoqBuffer(
                    ingressCapacity = 8.gigabytes,
                    egressCapacity = 32.megabytes,
                    multicastQueueing = MulticastQueueing.EGRESS,
                )
        }
        slot(1, lineCard = "36x100G", engine = 1) { ports(36, 100.gbps) }
        slot(2, lineCard = "36x100G-2chip", engine = 2) {
            ports(18, 100.gbps)
            ports(18, 100.gbps) { forwardingEngine = 3 }
        }
    }

private val edgeSwitch =
    routerTemplate {
        hardware {
            model = "edge-1ru"
            switchFabricBandwidth = 1.28.tbps
            forwardingRate = 960.mpps
            baselineLatency = 350.nanoseconds
            switchingMode = SwitchingMode.CUT_THROUGH
            replication {
                architecture = ReplicationArchitecture.EGRESS
                throughput = 640.gbps
                rate = 480.mpps
            }
            buffer = SharedBuffer(capacity = 12.megabytes, perPortGuaranteed = 0.bytes, alpha = 1.0)
        }
        slot(0, lineCard = "fixed-48x10G") { ports(48, 10.gbps) }
        slot(1, lineCard = "fixed-4x100G") {
            ports(4, 100.gbps) {
                mtu = 9216
                description = "uplink"
            }
        }
    }

internal fun buildSampleTopology(): Topology =
    topology("campus-multicast") {
        router("core1", coreChassis)
        router("core2", coreChassis) {
            hardware { engine(0) { buffer = SharedBuffer(capacity = 4.megabytes, perPortGuaranteed = 0.bytes) } }
            slot(9, lineCard = "mgmt", engine = 0) { port(name = "mgmt0", speed = 1.gbps) { description = "out-of-band" } }
        }

        router("edge1", edgeSwitch)
        router("edge2", edgeSwitch) {
            qos("edge2-video-first") {
                scheduler = SchedulerAlgorithm.STRICT_PRIORITY_DWRR
                queue(0, "best-effort") {
                    dscp(0)
                    weight = 40
                    congestion = CongestionManagement.WRED
                }
                queue(1, "video") {
                    dscp(32, 34, 36, 38)
                    strictPriority = true
                    maxDepth = 2.megabytes
                    shapingFraction = 0.6
                }
                queue(2, "control") {
                    dscp(48, 56)
                    strictPriority = true
                    shapingFraction = 0.05
                }
            }
        }
        router("edge3", edgeSwitch) {
            hardware {
                baselineLatency = 500.nanoseconds
                buffer =
                    SharedBuffer(
                        capacity = 12.megabytes,
                        perPortGuaranteed = 32.kilobytes,
                        multicastReserved = 1.megabytes,
                    )
            }
        }

        bundle("core1", "core2", id = "core-ae0") {
            length = 200.meters
            medium = MultiModeFibre(MultiModeGrade.OM4)
            members("eth1/0" to "eth1/0", "eth2/0" to "eth2/0")
        }

        listOf("edge1", "edge2", "edge3").forEachIndexed { i, edge ->
            link("$edge:eth1/0", "core1:eth1/${i + 1}") { length = (10 * (i + 1)).kilometers }
            link("$edge:eth1/1", "core2:eth1/${i + 1}") {
                length = (12 * (i + 1)).kilometers
                if (edge == "edge3") medium = RadioRelay(RadioBand.MICROWAVE)
            }
        }
    }

internal fun buildSampleState(topology: Topology): NetworkState =
    networkState(topology) {
        stream("tv-ch1") {
            source = "10.1.0.10"
            group = "232.1.1.1"
            bandwidth = 2.gbps
            packetSize = 1000.bytes
            burst = 64.kilobytes
            peakRate = 10.gbps
            maxDelay = 1.milliseconds
            forward("edge1", from = "eth0/0", "eth1/0", "eth0/1", "eth0/2")
            forward("core1", from = "eth1/1", "eth1/2", "eth1/3", "eth2/5", "eth2/20")
            forward("edge2", from = "eth1/0", "eth0/0", "eth0/1", "eth0/2", "eth0/3", "eth0/4")
            forward("edge3", from = "eth1/0", "eth0/0", "eth0/1")
        }
        stream("market-data") {
            group = "239.10.0.1"
            bandwidth = 500.mbps
            packetSize = 256.bytes
            dscp = 46
            maxDelay = 100.microseconds
            forward("edge1", from = "eth0/10", "eth1/0")
            forward("core1", from = "eth1/1", "eth1/2")
            forward("edge2", from = "eth1/0", "eth0/0", "eth0/20")
        }

        interfaceLoad("edge2", "eth0/0") {
            backgroundTraffic = 7.gbps
            background(1, 1.gbps, burst = 128.kilobytes)
            background(2, 50.mbps, burst = 9.kilobytes)
            backgroundPacketSize = 500.bytes
        }
        interfaceLoad("core1", "eth1/2") {
            backgroundTraffic = 40.gbps
            backgroundPacketSize = 350.bytes
        }
    }

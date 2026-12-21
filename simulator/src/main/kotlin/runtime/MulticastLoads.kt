package sk.open.mnetcast.jungle.simulator.runtime

import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.PacketRate

/**
 * The multicast demands of every interface and router of [topology] in [state] with [delivery], in one pass over
 * the streams: [NetworkState.multicastEgress], [NetworkState.multicastIngress],
 * [NetworkState.replicationDemand], [NetworkState.replicationThroughputDemand] and the multicast part of
 * [NetworkState.forwardingDemand]. Each stream counts with the same rounded rate as there, and the sums are
 * integers, so the values are the same.
 */
internal class MulticastLoads(
    state: NetworkState,
    private val topology: Topology,
    delivery: StreamDelivery,
) {
    private val egress = LongArray(topology.interfaceRefs.size)
    private val ingress = LongArray(topology.interfaceRefs.size)
    private val replication = LongArray(topology.routers.size)
    private val replicationThroughput = LongArray(topology.routers.size)
    private val forwarding = LongArray(topology.routers.size)

    init {
        for (s in state.streams) {
            val layout = s.layout
            val ports = s.ports(topology)
            for (entry in 0 until layout.entries) {
                val arriving = delivery.arrivingAtEntry(s, entry)
                val router = ports.routers[entry]
                if (router >= 0) {
                    val fanOut = s.forwarding[entry].fanOut
                    replication[router] += (s.packetRate * (fanOut * arriving)).packetsPerSecond
                    replicationThroughput[router] += (s.bandwidth * (fanOut * arriving)).bitsPerSecond
                    forwarding[router] += (s.packetRate * arriving).packetsPerSecond
                }
                val incoming = ports.ingress[entry]
                if (incoming >= 0) ingress[incoming] += (s.bandwidth * arriving).bitsPerSecond
                val standby = ports.standby[entry]
                if (standby >= 0) ingress[standby] += (s.bandwidth * delivery.standbyAtEntry(s, entry)).bitsPerSecond
            }
            for (slot in 0 until layout.slots) {
                val port = ports.egress[slot]
                if (port >= 0 && layout.canonical[slot]) egress[port] += (s.bandwidth * delivery.offeredAtSlot(s, slot)).bitsPerSecond
            }
        }
    }

    /** [NetworkState.multicastEgress] of the interface numbered [port] ([Topology.interfaceNumber]). */
    fun egress(port: Int): Bandwidth = Bandwidth(egress[port])

    /** [NetworkState.multicastEgress] of [ref]. */
    fun egress(ref: InterfaceRef): Bandwidth = topology.interfaceNumber(ref).let { if (it < 0) Bandwidth.ZERO else egress(it) }

    /** [NetworkState.multicastIngress] of the interface numbered [port]. */
    fun ingress(port: Int): Bandwidth = Bandwidth(ingress[port])

    /** [NetworkState.multicastIngress] of [ref]. */
    fun ingress(ref: InterfaceRef): Bandwidth = topology.interfaceNumber(ref).let { if (it < 0) Bandwidth.ZERO else ingress(it) }

    /** [NetworkState.replicationDemand] of the router numbered [router] ([Topology.routerNumber]). */
    fun replication(router: Int): PacketRate = PacketRate(replication[router])

    /** [NetworkState.replicationDemand] of [routerId]. */
    fun replication(routerId: RouterId): PacketRate = replication(topology.routerNumber(routerId))

    /** [NetworkState.replicationThroughputDemand] of the router numbered [router]. */
    fun replicationThroughput(router: Int): Bandwidth = Bandwidth(replicationThroughput[router])

    /** [NetworkState.replicationThroughputDemand] of [routerId]. */
    fun replicationThroughput(routerId: RouterId): Bandwidth = replicationThroughput(topology.routerNumber(routerId))

    /** The multicast part of [NetworkState.forwardingDemand] of the router numbered [router]. */
    fun forwarding(router: Int): PacketRate = PacketRate(forwarding[router])
}

/** [MulticastLoads] of this state with [delivery]. */
internal fun NetworkState.multicastLoads(
    topology: Topology,
    delivery: StreamDelivery,
): MulticastLoads = MulticastLoads(this, topology, delivery)

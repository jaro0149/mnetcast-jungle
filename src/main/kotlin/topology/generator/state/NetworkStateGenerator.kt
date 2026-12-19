package sk.open.topology.generator.state

import sk.open.topology.builder.NetworkStateBuilder
import sk.open.topology.model.Defaults
import sk.open.topology.model.InterfaceRef
import sk.open.topology.model.Topology
import sk.open.topology.runtime.NetworkState
import sk.open.topology.units.Bandwidth
import sk.open.topology.units.DataSize
import sk.open.topology.units.bytes
import java.util.Random
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.roundToLong
import kotlin.time.Duration
import kotlin.time.Duration.Companion.nanoseconds

/**
 * Generates a Gaussian-varied runtime [NetworkState] for an existing [Topology].
 *
 * Each stream gets a connected source-to-receiver tree made from the topology's physical links and
 * unconnected endpoint ports. Stream bandwidths, subscriber and replication targets, packet profiles,
 * and interface utilization targets are sampled around the supplied means or the model defaults.
 * Egress background fills its sampled target after multicast; unlinked ingress background uses an
 * independent target, while linked ingress background mirrors the peer's egress background. Multicast
 * that alone exceeds a port's target remains visible as overload.
 *
 * Example:
 * ```
 * val state = NetworkStateGenerator(
 *     topology = topology,
 *     meanInterfaceLoad = 0.55,
 *     streamCount = 12,
 *     meanStreamBandwidth = 800.mbps,
 *     meanSubscribersPerStream = 8.0,
 *     meanReplicationPointsPerStream = 2.0,
 *     seed = 41L,
 * ).generate()
 * ```
 *
 * `meanInterfaceLoad` is a fraction in `0.0..1.0`. A seed makes repeated calls to [generate]
 * reproducible.
 *
 * @param topology static network to populate; it is not modified.
 * @param meanInterfaceLoad target mean interface utilization as a fraction in `0.0..1.0`.
 * @param streamCount exact number of multicast streams to generate; must not be negative.
 * @param meanStreamBandwidth positive mean layer-3 bandwidth for each stream.
 * @param meanSubscribersPerStream positive mean receiver count target; actual counts are bounded by
 * available unconnected ports and are at least two so each stream has a replication point.
 * @param meanReplicationPointsPerStream mean replication-point target; must be at least one. The
 * resulting tree uses only replication points supported by the available topology.
 * @param seed optional seed for reproducible state snapshots.
 */
class NetworkStateGenerator(
    val topology: Topology,
    val meanInterfaceLoad: Double,
    val streamCount: Int,
    val meanStreamBandwidth: Bandwidth,
    val meanSubscribersPerStream: Double,
    val meanReplicationPointsPerStream: Double,
    val seed: Long? = null,
) {
    init {
        require(
            meanInterfaceLoad.isFinite() &&
                meanInterfaceLoad >= NetworkStateGeneratorSettings.MINIMUM_INTERFACE_LOAD_FRACTION &&
                meanInterfaceLoad <= NetworkStateGeneratorSettings.MAXIMUM_INTERFACE_LOAD_FRACTION,
        ) {
            "Mean interface load must be finite and in 0.0..1.0"
        }
        require(streamCount >= NetworkStateGeneratorSettings.MINIMUM_STREAM_COUNT) { "Stream count must not be negative" }
        require(meanStreamBandwidth > Bandwidth.ZERO) { "Mean stream bandwidth must be positive" }
        require(meanSubscribersPerStream.isFinite() && meanSubscribersPerStream > NetworkStateGeneratorSettings.MINIMUM_SUBSCRIBER_MEAN) {
            "Mean subscribers per stream must be finite and positive"
        }
        require(
            meanReplicationPointsPerStream.isFinite() &&
                meanReplicationPointsPerStream >= NetworkStateGeneratorSettings.MINIMUM_REPLICATION_POINT_MEAN,
        ) {
            "Mean replication points per stream must be finite and at least one"
        }
    }

    /**
     * Builds and validates one runtime snapshot for [topology].
     *
     * A stream requires one source port and at least two reachable receiver ports, all of which
     * must be unconnected in the physical topology. No such topology is needed when [streamCount]
     * is zero.
     *
     * @return the generated state, with queue-valid egress background and receive background on every interface.
     * @throws IllegalArgumentException if the topology cannot host a requested source and two receivers.
     */
    fun generate(): NetworkState {
        val random = seed?.let(::Random) ?: Random()
        val planner = MulticastTreePlanner(topology, random)
        val streams = planStreams(planner, random)
        val builder = NetworkStateBuilder(topology)
        addStreamProfiles(builder, streams, random)
        val multicastByInterface = multicastBandwidthByInterface(streams)
        val egressLoads = generateEgressLoads(multicastByInterface, random)
        val ingressBackgroundByInterface = generateIngressBackground(streams, egressLoads, random)
        addInterfaceLoads(builder, egressLoads, ingressBackgroundByInterface)
        return builder.build()
    }

    private fun planStreams(
        planner: MulticastTreePlanner,
        random: Random,
    ): List<GeneratedStream> =
        List(streamCount) { index ->
            val bandwidth =
                sampleBandwidth(
                    meanStreamBandwidth.bitsPerSecond.toDouble(),
                    NetworkStateGeneratorSettings.STREAM_BANDWIDTH_VARIATION,
                    random,
                )
            val subscriberTarget = sampleCount(meanSubscribersPerStream, random)
            val replicationTarget =
                sampleCount(meanReplicationPointsPerStream, random)
                    .coerceAtLeast(NetworkStateGeneratorSettings.MINIMUM_TARGET_COUNT)
            val tree = planner.plan(subscriberTarget, replicationTarget)
            GeneratedStream(index, bandwidth, tree)
        }

    private fun addStreamProfiles(
        builder: NetworkStateBuilder,
        streams: List<GeneratedStream>,
        random: Random,
    ) {
        streams.forEach { stream ->
            val maximumPacketBytes =
                stream.tree.forwarding
                    .flatMap { entry ->
                        listOf(entry.incomingRef) + entry.outgoingRefs
                    }.minOf { topology.interfaceAt(it).mtu }
            val packetSize =
                DataSize(
                    sampleGaussian(
                        mean = Defaults.STREAM_PACKET_SIZE.bytes.toDouble(),
                        standardDeviation =
                            Defaults.STREAM_PACKET_SIZE.bytes * NetworkStateGeneratorSettings.STREAM_PACKET_VARIATION,
                        minimum = NetworkStateGeneratorSettings.MINIMUM_PACKET_SIZE_BYTES,
                        maximum = maximumPacketBytes.toDouble(),
                        random = random,
                    ).roundToLong(),
                )
            val dscp =
                sampleGaussian(
                    Defaults.STREAM_DSCP.toDouble(),
                    NetworkStateGeneratorSettings.DSCP_VARIATION,
                    NetworkStateGeneratorSettings.MINIMUM_DSCP,
                    NetworkStateGeneratorSettings.MAXIMUM_DSCP,
                    random,
                ).roundToInt()
            val burstPackets =
                sampleGaussian(
                    NetworkStateGeneratorSettings.BURST_PACKET_MEAN,
                    NetworkStateGeneratorSettings.BURST_PACKET_VARIATION,
                    NetworkStateGeneratorSettings.MINIMUM_BURST_PACKETS,
                    NetworkStateGeneratorSettings.MAXIMUM_BURST_PACKETS,
                    random,
                )
            val burst = DataSize(max(packetSize.bytes, (packetSize.bytes * burstPackets).roundToLong()))
            val peakRate =
                sampleBandwidth(
                    stream.bandwidth.bitsPerSecond * NetworkStateGeneratorSettings.PEAK_RATE_FACTOR,
                    NetworkStateGeneratorSettings.PEAK_RATE_VARIATION,
                    random,
                )
            val maxDelay = sampleDelay(random)

            builder.stream(stream.id) {
                source = stream.sourceAddress
                group = stream.groupAddress
                bandwidth = stream.bandwidth
                this.packetSize = packetSize
                this.dscp = dscp
                this.burst = burst
                this.peakRate = maxOf(stream.bandwidth, peakRate)
                this.maxDelay = maxDelay
                stream.tree.forwarding.forEach { entry ->
                    forward(entry.routerId, entry.incoming, *entry.outgoing.toTypedArray())
                }
            }
        }
    }

    private fun multicastBandwidthByInterface(streams: List<GeneratedStream>): Map<InterfaceRef, Bandwidth> {
        val multicastByInterface = mutableMapOf<InterfaceRef, Bandwidth>()
        streams.forEach { stream ->
            stream.tree.forwarding.forEach { entry ->
                entry.outgoingRefs.forEach { ref ->
                    multicastByInterface.merge(ref, stream.bandwidth, Bandwidth::plus)
                }
            }
        }
        return multicastByInterface
    }

    private fun generateEgressLoads(
        multicastByInterface: Map<InterfaceRef, Bandwidth>,
        random: Random,
    ): Map<InterfaceRef, GeneratedInterfaceLoad> {
        val egressLoads = linkedMapOf<InterfaceRef, GeneratedInterfaceLoad>()
        topology.routers.forEach { router ->
            router.interfaces.forEach { iface ->
                val ref = InterfaceRef(router.id, iface.name)
                val targetUtilization = sampleInterfaceUtilization(random)
                val target = scale(iface.egressRate, targetUtilization)
                val background = maxOf(Bandwidth.ZERO, target - (multicastByInterface[ref] ?: Bandwidth.ZERO))
                val packetSize = sampleBackgroundPacketSize(iface.mtu, random)
                val queueTraffic = allocateBackground(background, router.qosOf(iface).queues.map { it.id }, packetSize, random)
                egressLoads[ref] = GeneratedInterfaceLoad(background, packetSize, queueTraffic)
            }
        }
        return egressLoads
    }

    private fun generateIngressBackground(
        streams: List<GeneratedStream>,
        egressLoads: Map<InterfaceRef, GeneratedInterfaceLoad>,
        random: Random,
    ): Map<InterfaceRef, Bandwidth> {
        val multicastByIngress = mutableMapOf<InterfaceRef, Bandwidth>()
        streams.forEach { stream ->
            stream.tree.forwarding.forEach { entry ->
                multicastByIngress.merge(entry.incomingRef, stream.bandwidth, Bandwidth::plus)
            }
        }

        val ingressBackgroundByInterface = linkedMapOf<InterfaceRef, Bandwidth>()
        topology.routers.forEach { router ->
            router.interfaces.forEach { iface ->
                val ref = InterfaceRef(router.id, iface.name)
                val peer = topology.linkAt(ref)?.otherEnd(ref)
                val background =
                    if (peer != null) {
                        egressLoads.getValue(peer).backgroundTraffic
                    } else {
                        val target = scale(iface.speed, sampleInterfaceUtilization(random))
                        maxOf(Bandwidth.ZERO, target - (multicastByIngress[ref] ?: Bandwidth.ZERO))
                    }
                ingressBackgroundByInterface[ref] = background
            }
        }
        return ingressBackgroundByInterface
    }

    private fun addInterfaceLoads(
        builder: NetworkStateBuilder,
        egressLoads: Map<InterfaceRef, GeneratedInterfaceLoad>,
        ingressBackgroundByInterface: Map<InterfaceRef, Bandwidth>,
    ) {
        topology.routers.forEach { router ->
            router.interfaces.forEach { iface ->
                val ref = InterfaceRef(router.id, iface.name)
                val egressLoad = egressLoads.getValue(ref)
                builder.interfaceLoad(router.id, iface.name) {
                    backgroundTraffic = egressLoad.backgroundTraffic
                    backgroundPacketSize = egressLoad.packetSize
                    ingressBackgroundTraffic = ingressBackgroundByInterface.getValue(ref)
                    egressLoad.queueTraffic.forEach { traffic ->
                        background(traffic.queueId, traffic.rate, traffic.burst)
                    }
                }
            }
        }
    }

    private fun sampleInterfaceUtilization(random: Random): Double =
        sampleGaussian(
            mean = meanInterfaceLoad,
            standardDeviation = meanInterfaceLoad * NetworkStateGeneratorSettings.INTERFACE_LOAD_VARIATION,
            minimum = NetworkStateGeneratorSettings.MINIMUM_INTERFACE_LOAD_FRACTION,
            maximum = NetworkStateGeneratorSettings.MAXIMUM_INTERFACE_LOAD_FRACTION,
            random = random,
        )

    private fun sampleCount(
        mean: Double,
        random: Random,
    ): Int =
        sampleGaussian(
            mean,
            max(NetworkStateGeneratorSettings.MINIMUM_POSITIVE_SAMPLE, mean * NetworkStateGeneratorSettings.COUNT_VARIATION),
            NetworkStateGeneratorSettings.MINIMUM_POSITIVE_SAMPLE,
            NetworkStateGeneratorSettings.MAXIMUM_INTEGER_SAMPLE,
            random,
        ).roundToInt()

    private fun sampleBandwidth(
        meanBitsPerSecond: Double,
        variation: Double,
        random: Random,
    ): Bandwidth =
        Bandwidth(
            sampleGaussian(
                meanBitsPerSecond,
                meanBitsPerSecond * variation,
                NetworkStateGeneratorSettings.MINIMUM_POSITIVE_SAMPLE,
                NetworkStateGeneratorSettings.MAXIMUM_LONG_SAMPLE,
                random,
            ).roundToLong(),
        )

    private fun sampleDelay(random: Random): Duration =
        sampleGaussian(
            NetworkStateGeneratorSettings.DEFAULT_DELAY_NANOSECONDS,
            NetworkStateGeneratorSettings.DEFAULT_DELAY_NANOSECONDS * NetworkStateGeneratorSettings.DELAY_VARIATION,
            NetworkStateGeneratorSettings.MINIMUM_POSITIVE_SAMPLE,
            NetworkStateGeneratorSettings.MAXIMUM_LONG_SAMPLE,
            random,
        ).roundToLong().nanoseconds

    private fun sampleBackgroundPacketSize(
        mtu: Int,
        random: Random,
    ): DataSize =
        DataSize(
            sampleGaussian(
                mean = NetworkStateGeneratorSettings.DEFAULT_BACKGROUND_PACKET_BYTES,
                standardDeviation =
                    NetworkStateGeneratorSettings.DEFAULT_BACKGROUND_PACKET_BYTES *
                        NetworkStateGeneratorSettings.BACKGROUND_PACKET_VARIATION,
                minimum = NetworkStateGeneratorSettings.MINIMUM_PACKET_SIZE_BYTES,
                maximum = mtu.toDouble(),
                random = random,
            ).roundToLong(),
        )

    private fun allocateBackground(
        total: Bandwidth,
        queueIds: List<Int>,
        packetSize: DataSize,
        random: Random,
    ): List<QueueTraffic> {
        if (total == Bandwidth.ZERO || queueIds.isEmpty()) return emptyList()
        val weights =
            queueIds.map {
                sampleGaussian(
                    NetworkStateGeneratorSettings.MEAN_QUEUE_WEIGHT,
                    NetworkStateGeneratorSettings.QUEUE_WEIGHT_VARIATION,
                    NetworkStateGeneratorSettings.MINIMUM_QUEUE_WEIGHT,
                    NetworkStateGeneratorSettings.MAXIMUM_QUEUE_WEIGHT,
                    random,
                )
            }
        val weightTotal =
            weights.sum().takeIf { it > NetworkStateGeneratorSettings.MINIMUM_QUEUE_WEIGHT } ?: queueIds.size.toDouble()
        var remaining = total.bitsPerSecond
        return queueIds.mapIndexedNotNull { index, queueId ->
            val rateBits =
                if (index == queueIds.lastIndex) {
                    remaining
                } else {
                    (total.bitsPerSecond * (weights[index] / weightTotal))
                        .roundToLong()
                        .coerceIn(NetworkStateGeneratorSettings.MINIMUM_QUEUE_RATE_BITS_PER_SECOND, remaining)
                }
            remaining -= rateBits
            if (rateBits == NetworkStateGeneratorSettings.MINIMUM_QUEUE_RATE_BITS_PER_SECOND) {
                null
            } else {
                val defaultBurstBytes =
                    max(packetSize.bytes, rateBits / NetworkStateGeneratorSettings.BACKGROUND_BURST_DIVISOR)
                val burstBytes =
                    sampleGaussian(
                        mean = defaultBurstBytes.toDouble(),
                        standardDeviation = defaultBurstBytes * NetworkStateGeneratorSettings.BACKGROUND_BURST_VARIATION,
                        minimum = packetSize.bytes.toDouble(),
                        maximum = NetworkStateGeneratorSettings.MAXIMUM_LONG_SAMPLE,
                        random = random,
                    ).roundToLong()
                QueueTraffic(queueId, Bandwidth(rateBits), DataSize(burstBytes))
            }
        }
    }

    private fun scale(
        bandwidth: Bandwidth,
        fraction: Double,
    ) = Bandwidth((bandwidth.bitsPerSecond * fraction).roundToLong())

    private fun sampleGaussian(
        mean: Double,
        standardDeviation: Double,
        minimum: Double,
        maximum: Double,
        random: Random,
    ): Double = (mean + random.nextGaussian() * standardDeviation).coerceIn(minimum, maximum)

    private data class GeneratedStream(
        val index: Int,
        val bandwidth: Bandwidth,
        val tree: MulticastTreePlan,
    ) {
        private val streamNumber: Int get() = index + NetworkStateGeneratorSettings.FIRST_STREAM_NUMBER
        val id: String
            get() =
                NetworkStateGeneratorSettings.GENERATED_STREAM_ID_PREFIX +
                    streamNumber.toString().padStart(
                        NetworkStateGeneratorSettings.GENERATED_STREAM_ID_WIDTH,
                        NetworkStateGeneratorSettings.GENERATED_STREAM_ID_PADDING,
                    )
        val groupAddress: String
            get() =
                NetworkStateGeneratorSettings.GENERATED_STREAM_GROUP_PREFIX +
                    streamNumber.toString(NetworkStateGeneratorSettings.GENERATED_ADDRESS_RADIX)
        val sourceAddress: String
            get() =
                NetworkStateGeneratorSettings.GENERATED_STREAM_SOURCE_PREFIX +
                    streamNumber.toString(NetworkStateGeneratorSettings.GENERATED_ADDRESS_RADIX)
    }

    private data class GeneratedInterfaceLoad(
        val backgroundTraffic: Bandwidth,
        val packetSize: DataSize,
        val queueTraffic: List<QueueTraffic>,
    )

    private data class QueueTraffic(
        val queueId: Int,
        val rate: Bandwidth,
        val burst: DataSize,
    )
}

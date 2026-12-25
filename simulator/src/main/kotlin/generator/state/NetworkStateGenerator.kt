package sk.open.mnetcast.jungle.simulator.generator.state

import org.tinylog.kotlin.Logger
import sk.open.mnetcast.jungle.simulator.builder.NetworkStateBuilder
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.QosPolicy
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.routing.FlowKey
import sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane
import sk.open.mnetcast.jungle.simulator.routing.Routing
import sk.open.mnetcast.jungle.simulator.routing.route
import sk.open.mnetcast.jungle.simulator.runtime.MulticastForwardingEntry
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.settings.EcmpTieBreak
import sk.open.mnetcast.jungle.simulator.settings.MINIMUM_PACKET_SIZE
import sk.open.mnetcast.jungle.simulator.settings.NetworkStateSettings
import sk.open.mnetcast.jungle.simulator.settings.StreamClass
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.DataSize
import java.util.Random
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.roundToLong
import kotlin.math.sqrt
import kotlin.time.Duration
import kotlin.time.Duration.Companion.nanoseconds
import kotlin.time.DurationUnit

/**
 * Generates a Gaussian-varied runtime [NetworkState] for an existing [Topology].
 *
 * Each stream gets a source and receivers among the unconnected endpoint ports, and the tree between them
 * that native multicast would build over the topology's link metrics: the shortest-path tree
 * ([sk.open.mnetcast.jungle.simulator.routing.MulticastTreeBuilder.sourceTree]), or with
 * [NetworkStateSettings.sharedTreeProbability] the shared tree through a rendezvous point sampled among the
 * [Topology.rendezvousPointCandidates] ([sk.open.mnetcast.jungle.simulator.routing.MulticastTreeBuilder.sharedTree]). Each
 * stream records its [sk.open.mnetcast.jungle.simulator.runtime.MulticastIntent], so its tree can be rebuilt by
 * [sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane]. Stream bandwidths, subscriber and replication targets,
 * packet profiles and edge-port utilization targets are sampled around the supplied means or the model defaults.
 *
 * Background traffic is a unicast traffic matrix between the edge ports, sampled without looking at the streams
 * (gravity model, see [NetworkStateSettings.maximumLinkUtilization]) and kept in [NetworkState.backgroundMatrix].
 * It is routed over the unicast paths next to the multicast and backs off where multicast leaves too little
 * capacity ([sk.open.mnetcast.jungle.simulator.routing.route]); multicast itself does not back off and may overload ports, which
 * stays visible. Edge ports carry about their sampled background, links what the routes put on them, and a
 * linked port's ingress equals its peer's egress. [sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane] re-routes the
 * same matrix after every action, so moving a stream never meets background sized for the initial placement.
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
 * @param meanInterfaceLoad mean background utilization of the edge ports (where background enters and
 * leaves the network) as a fraction in `0.0..1.0`; links carry what the routed traffic matrix puts on them.
 * @param streamCount exact number of multicast streams to generate; must not be negative.
 * @param meanStreamBandwidth positive mean layer-3 bandwidth for each stream.
 * @param meanSubscribersPerStream positive mean receiver count target; actual counts are bounded by
 * available unconnected ports and are at least two so each stream has a replication point.
 * @param meanReplicationPointsPerStream mean replication-point target; must be at least one. The
 * resulting tree uses only replication points supported by the available topology.
 * @param seed optional seed for reproducible state snapshots.
 * @param ecmpTieBreak how a stream's tree picks one of several equal-cost paths
 * ([sk.open.mnetcast.jungle.simulator.routing.Routing.tieBreak]).
 * @param settings spreads and means of stream profiles and background load ([NetworkStateSettings]).
 * @param routing the routing to place the traffic with, over [topology], without failures and with [ecmpTieBreak];
 * `null` = a new one per [generate]. Pass the one the state is used with afterwards (for example the control plane's):
 * it keeps the background matrix prepared, which is expensive on large networks. The generated state is the same.
 */
class NetworkStateGenerator(
    val topology: Topology,
    val meanInterfaceLoad: Double,
    val streamCount: Int,
    val meanStreamBandwidth: Bandwidth,
    val meanSubscribersPerStream: Double,
    val meanReplicationPointsPerStream: Double,
    val seed: Long? = null,
    val ecmpTieBreak: EcmpTieBreak = EcmpTieBreak.HIGHEST_NEIGHBOR,
    val settings: NetworkStateSettings = NetworkStateSettings(),
    private val routing: Routing? = null,
) {
    init {
        require(meanInterfaceLoad in 0.0..1.0) { "Mean interface load must be finite and in 0.0..1.0" }
        require(streamCount >= 0) { "Stream count must not be negative" }
        require(meanStreamBandwidth > Bandwidth.ZERO) { "Mean stream bandwidth must be positive" }
        require(meanSubscribersPerStream.isFinite() && meanSubscribersPerStream > 0.0) {
            "Mean subscribers per stream must be finite and positive"
        }
        require(meanReplicationPointsPerStream.isFinite() && meanReplicationPointsPerStream >= 1.0) {
            "Mean replication points per stream must be finite and at least one"
        }
        routing?.let {
            require(it.topology === topology) { "The routing must be over the generator's topology" }
            require(it.failedLinks.isEmpty() && it.failedRouters.isEmpty()) { "The routing must have no failures" }
            require(it.tieBreak == ecmpTieBreak) { "The routing breaks ties by ${it.tieBreak}, the generator by $ecmpTieBreak" }
        }
    }

    /**
     * Builds one runtime snapshot for [topology]. It is valid by construction, so the builder's reference
     * validation is skipped ([sk.open.mnetcast.jungle.simulator.builder.networkState]'s `validate`).
     *
     * A stream requires one source port and at least two reachable receiver ports, all of which
     * must be unconnected in the physical topology. No such topology is needed when [streamCount]
     * is zero.
     *
     * @return the generated state, with routed, queue-valid egress background and receive background on every interface.
     * @throws IllegalArgumentException if the topology cannot host a requested source and two receivers.
     */
    fun generate(): NetworkState {
        Logger.debug { "Generating a state: $streamCount streams of $meanStreamBandwidth, edge load $meanInterfaceLoad, seed $seed" }
        val random = seed?.let(::Random) ?: Random()
        val routing = routing ?: Routing(topology, tieBreak = ecmpTieBreak)
        val planner =
            MulticastTreePlanner(topology, random, routing, settings.sharedTreeProbability, settings.sourceSites, settings.siteAffinity)
        val streams = planStreams(planner, random)
        val builder = NetworkStateBuilder(topology)
        addStreamProfiles(builder, streams, random)
        val hotSpots =
            if (settings.hotSpotProbability >
                0.0
            ) {
                topology.routers
                    .filter { random.nextDouble() < settings.hotSpotProbability }
                    .map { it.id }
                    .toSet()
            } else {
                emptySet()
            }
        // Drawn only with transit ports, so that topologies without them see the same random sequence.
        val providers = topology.transitPorts.map { topology.interfaceAt(it).transitProvider!! }.distinct()
        val providerWeights =
            providers.shuffled(random).withIndex().associate { (rank, provider) ->
                provider to (rank + 1.0).pow(-settings.transitProviderSkew)
            }
        val matrix =
            BackgroundTrafficPlanner(
                routing,
                settings.maximumLinkUtilization,
                transitShare = settings.transitShare,
                transitUpstreamRatio = settings.transitUpstreamRatio,
                transitGateways = settings.transitGateways,
                providerWeight = { providerWeights.getValue(it) },
                hotSpotFactor = { if (it in hotSpots) settings.hotSpotFactor else 1.0 },
            ) { sampleInterfaceUtilization(random) }.plan()
        val background =
            routing.route(
                matrix,
                multicastEgress = multicastBy(streams) { entry -> entry.outgoingRefs },
                multicastIngress = multicastBy(streams) { entry -> listOf(entry.incomingRef) },
            )
        val egressLoads = generateEgressLoads(background.egress, random)
        addInterfaceLoads(builder, egressLoads, background.ingress)
        builder.backgroundMatrix = matrix
        // Background was routed around the offered multicast; give it the room multicast dropped upstream leaves.
        val state = MulticastControlPlane(routing).rerouteBackground(builder.build(validate = false))
        Logger.debug { "Generated ${state.streams.size} streams and ${matrix.demands.size} background demands" }
        Logger.trace { "Generated streams: ${state.streams}" }
        return state
    }

    private fun planStreams(
        planner: MulticastTreePlanner,
        random: Random,
    ): List<GeneratedStream> {
        val classes = settings.streamClasses
        val shareTotal = classes.sumOf { it.share }
        // Tiers keep their ratios but are scaled so that the mix averages to the mean stream bandwidth.
        val tierScale = meanStreamBandwidth.bitsPerSecond / (classes.sumOf { it.share * it.bandwidth.bitsPerSecond } / shareTotal)
        val popularity = popularityWeights(random)
        // Class audiences scale the subscriber targets, normalised so that the mean subscriber count is kept.
        val meanAudience = classes.sumOf { it.share * it.audience } / shareTotal
        return List(streamCount) { index ->
            val streamClass = sampleClass(classes, shareTotal, random)
            val bandwidth =
                sampleBandwidth(
                    streamClass.bandwidth.bitsPerSecond * tierScale,
                    settings.bandwidthDeviation,
                    random,
                )
            val appeal = popularity[index] * streamClass.audience / meanAudience
            val subscriberTarget = sampleCount(meanSubscribersPerStream * appeal, random)
            val replicationTarget =
                sampleCount(meanReplicationPointsPerStream, random)
                    .coerceAtLeast(1)
            val tree = planner.plan(subscriberTarget, replicationTarget, GeneratedStream.flowOf(index))
            val viewers = tree.receivers.associateWith { sampleViewers(topology.interfaceAt(it).subscribers, appeal, random) }
            GeneratedStream(index, bandwidth, tree, streamClass, viewers)
        }
    }

    private fun sampleClass(
        classes: List<StreamClass>,
        shareTotal: Double,
        random: Random,
    ): StreamClass {
        var draw = random.nextDouble() * shareTotal
        for (streamClass in classes) {
            draw -= streamClass.share
            if (draw < 0.0) return streamClass
        }
        return classes.last()
    }

    /**
     * Relative popularity of each stream, averaging 1: Zipf weights `1 / rank^s` over randomly assigned ranks.
     * All 1 without a [NetworkStateSettings.popularityExponent] (no random draw is made then).
     */
    private fun popularityWeights(random: Random): List<Double> {
        if (settings.popularityExponent == 0.0 || streamCount == 0) return List(streamCount) { 1.0 }
        val ranks = (1..streamCount).toMutableList()
        for (i in ranks.lastIndex downTo 1) {
            val j = random.nextInt(i + 1)
            ranks[i] = ranks[j].also { ranks[j] = ranks[i] }
        }
        val weights = ranks.map { 1.0 / it.toDouble().pow(settings.popularityExponent) }
        val mean = weights.average()
        return weights.map { it / mean }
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
                        mean = settings.packetSize.bytes.toDouble(),
                        standardDeviation = settings.packetSize.bytes * settings.packetSizeDeviation,
                        minimum = MINIMUM_PACKET_SIZE.bytes.toDouble(),
                        maximum = maximumPacketBytes.toDouble(),
                        random = random,
                    ).roundToLong(),
                )
            val streamClass = stream.streamClass
            val burst = sampleBurst(stream.bandwidth, streamClass, packetSize, random)
            val peakRate =
                sampleBandwidth(
                    stream.bandwidth.bitsPerSecond * settings.peakRateFactor,
                    settings.peakRateDeviation,
                    random,
                )
            val maxDelay = sampleDelay(streamClass, random)

            builder.stream(stream.id) {
                source = stream.sourceAddress
                group = stream.groupAddress
                bandwidth = stream.bandwidth
                this.packetSize = packetSize
                this.dscp = streamClass.dscp
                this.burst = burst
                this.peakRate = maxOf(stream.bandwidth, peakRate)
                this.maxDelay = maxDelay
                sourcePort = stream.tree.source
                stream.tree.receivers.forEach { receiver(it, stream.viewers.getValue(it)) }
                rendezvousPoint = stream.tree.rendezvousPoint
                forward(stream.tree.forwarding)
                controlState(stream.tree.controlState)
            }
        }
    }

    private fun multicastBy(
        streams: List<GeneratedStream>,
        refsOf: (MulticastForwardingEntry) -> List<InterfaceRef>,
    ): Map<InterfaceRef, Bandwidth> {
        val load = mutableMapOf<InterfaceRef, Bandwidth>()
        streams.forEach { stream ->
            stream.tree.forwarding.forEach { entry -> refsOf(entry).forEach { load.merge(it, stream.bandwidth, Bandwidth::plus) } }
        }
        return load
    }

    private fun generateEgressLoads(
        background: Map<InterfaceRef, Bandwidth>,
        random: Random,
    ): Map<InterfaceRef, GeneratedInterfaceLoad> {
        val egressLoads = linkedMapOf<InterfaceRef, GeneratedInterfaceLoad>()
        topology.routers.forEach { router ->
            router.interfaces.forEach { iface ->
                val ref = InterfaceRef(router.id, iface.name)
                val rate = background.getValue(ref)
                val packetSize = sampleBackgroundPacketSize(iface.mtu, random)
                val queueTraffic = allocateBackground(rate, router.qosOf(iface), iface.egressRate, packetSize, random)
                egressLoads[ref] = GeneratedInterfaceLoad(rate, packetSize, queueTraffic)
            }
        }
        return egressLoads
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
            standardDeviation = meanInterfaceLoad * settings.interfaceLoadDeviation,
            minimum = 0.0,
            maximum = 1.0,
            random = random,
        )

    /**
     * Viewers of a stream behind a receiver site of [subscribers]: Poisson with mean `subscribers x
     * meanViewingShare x appeal`, at least 1 (the site joined because someone watches). 1 without a draw for a site
     * of unknown size.
     */
    private fun sampleViewers(
        subscribers: Int,
        appeal: Double,
        random: Random,
    ): Int {
        if (subscribers == 0) return 1
        val mean = subscribers * settings.meanViewingShare * appeal
        val count =
            if (mean < POISSON_NORMAL_LIMIT) {
                // Knuth: count uniform draws until their product falls below e^-mean.
                val limit = exp(-mean)
                var product = random.nextDouble()
                var k = 0
                while (product > limit) {
                    product *= random.nextDouble()
                    k++
                }
                k
            } else {
                (mean + sqrt(mean) * random.nextGaussian()).roundToInt()
            }
        return count.coerceAtLeast(1)
    }

    private fun sampleCount(
        mean: Double,
        random: Random,
    ): Int =
        sampleGaussian(
            mean,
            max(1.0, mean * settings.countDeviation),
            1.0,
            Int.MAX_VALUE.toDouble(),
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
                1.0,
                Long.MAX_VALUE.toDouble(),
                random,
            ).roundToLong(),
        )

    /**
     * Burst of a stream of [bandwidth] in [streamClass]: one I-frame for video (capped by
     * [NetworkStateSettings.maximumStreamBurst]), otherwise a sampled number of packets. At least one packet.
     */
    private fun sampleBurst(
        bandwidth: Bandwidth,
        streamClass: StreamClass,
        packetSize: DataSize,
        random: Random,
    ): DataSize {
        val bytes =
            streamClass.frameRate?.let { fps ->
                val frame = bandwidth.bitsPerSecond / BITS_PER_BYTE / fps
                minOf((frame * streamClass.iFrameFactor).roundToLong(), settings.maximumStreamBurst.bytes)
            } ?: run {
                val packets =
                    sampleGaussian(settings.burstPackets, settings.burstPacketsDeviation, 1.0, settings.maximumBurstPackets, random)
                (packetSize.bytes * packets).roundToLong()
            }
        return DataSize(max(packetSize.bytes, bytes))
    }

    private fun sampleDelay(
        streamClass: StreamClass,
        random: Random,
    ): Duration {
        val mean = streamClass.maxDelay.inWholeNanoseconds.toDouble()
        return sampleGaussian(mean, mean * settings.maxDelayDeviation, 1.0, Long.MAX_VALUE.toDouble(), random).roundToLong().nanoseconds
    }

    private fun sampleBackgroundPacketSize(
        mtu: Int,
        random: Random,
    ): DataSize =
        DataSize(
            sampleGaussian(
                mean = settings.backgroundPacketSize.bytes.toDouble(),
                standardDeviation = settings.backgroundPacketSize.bytes * settings.backgroundPacketSizeDeviation,
                minimum = MINIMUM_PACKET_SIZE.bytes.toDouble(),
                maximum = mtu.toDouble(),
                random = random,
            ).roundToLong(),
        )

    /**
     * Splits [total] over the queues of [qos]: each [NetworkStateSettings.backgroundClasses] class gets its share
     * (varied per port) and lands in the queue its DSCP maps to. A shaped queue keeps at most
     * [NetworkStateSettings.shapedQueueBackgroundShare] of its shaped rate on a port of [portRate]; the excess and
     * the rounding remainder go to the default queue. In the order of the policy's queues.
     */
    private fun allocateBackground(
        total: Bandwidth,
        qos: QosPolicy,
        portRate: Bandwidth,
        packetSize: DataSize,
        random: Random,
    ): List<QueueTraffic> {
        if (total == Bandwidth.ZERO) return emptyList()
        val weights =
            settings.backgroundClasses.map {
                it.share * sampleGaussian(1.0, settings.backgroundClassDeviation, 0.0, Double.MAX_VALUE, random)
            }
        val weightTotal = weights.sum().takeIf { it > 0.0 }
        val byQueue = LinkedHashMap<Int, Long>()
        qos.queues.forEach { byQueue[it.id] = 0L }
        settings.backgroundClasses.forEachIndexed { index, backgroundClass ->
            val share = weightTotal?.let { weights[index] / it } ?: (1.0 / weights.size)
            byQueue.merge(qos.queueFor(backgroundClass.dscp).id, (total.bitsPerSecond * share).toLong(), Long::plus)
        }
        qos.queues.filter { it.isShaped && it.id != qos.defaultQueueId }.forEach { queue ->
            val limit = (queue.shapedRate(portRate).bitsPerSecond * settings.shapedQueueBackgroundShare).toLong()
            val excess = byQueue.getValue(queue.id) - limit
            if (excess > 0) {
                byQueue[queue.id] = limit
                byQueue.merge(qos.defaultQueueId, excess, Long::plus)
            }
        }
        byQueue.merge(qos.defaultQueueId, total.bitsPerSecond - byQueue.values.sum(), Long::plus)
        return byQueue.mapNotNull { (queueId, rateBits) ->
            if (rateBits == 0L) {
                null
            } else {
                val defaultBurstBytes =
                    max(
                        packetSize.bytes,
                        (rateBits.toDouble() / BITS_PER_BYTE * settings.backgroundBurstTime.toDouble(DurationUnit.SECONDS)).toLong(),
                    )
                val burstBytes =
                    sampleGaussian(
                        mean = defaultBurstBytes.toDouble(),
                        standardDeviation = defaultBurstBytes * settings.backgroundBurstDeviation,
                        minimum = packetSize.bytes.toDouble(),
                        maximum = Long.MAX_VALUE.toDouble(),
                        random = random,
                    ).roundToLong()
                QueueTraffic(queueId, Bandwidth(rateBits), DataSize(burstBytes))
            }
        }
    }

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
        val streamClass: StreamClass,
        val viewers: Map<InterfaceRef, Int>,
    ) {
        private val streamNumber: Int get() = numberOf(index)
        val id: String
            get() =
                "generated-stream-" + streamNumber.toString().padStart(STREAM_ID_WIDTH, '0')
        val groupAddress: String get() = flowOf(index).group
        val sourceAddress: String get() = flowOf(index).source!!

        companion object {
            private fun numberOf(index: Int) = index + 1

            /** Source and group address of the stream with [index]. */
            fun flowOf(index: Int): FlowKey {
                val number = numberOf(index).toString(HEX_RADIX)
                return FlowKey(source = "2001:db8::$number", group = "ff3e::$number")
            }
        }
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

private const val STREAM_ID_WIDTH = 5

/** Mean above which viewer counts are drawn from the normal approximation of the Poisson distribution. */
private const val POISSON_NORMAL_LIMIT = 30.0
private const val HEX_RADIX = 16
private const val BITS_PER_BYTE = 8.0

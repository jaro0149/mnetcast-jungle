package sk.open.mnetcast.jungle.simulator.generator.topology

import sk.open.mnetcast.jungle.simulator.model.CongestionManagement
import sk.open.mnetcast.jungle.simulator.model.Defaults
import sk.open.mnetcast.jungle.simulator.model.MulticastFabricPriority
import sk.open.mnetcast.jungle.simulator.model.MulticastQueueing
import sk.open.mnetcast.jungle.simulator.model.MulticastReplication
import sk.open.mnetcast.jungle.simulator.model.PacketBuffer
import sk.open.mnetcast.jungle.simulator.model.QosPolicy
import sk.open.mnetcast.jungle.simulator.model.QueueConfig
import sk.open.mnetcast.jungle.simulator.model.ReplicationArchitecture
import sk.open.mnetcast.jungle.simulator.model.SchedulerAlgorithm
import sk.open.mnetcast.jungle.simulator.model.SharedBuffer
import sk.open.mnetcast.jungle.simulator.model.VoqBuffer
import sk.open.mnetcast.jungle.simulator.settings.GalaxyRouterSettings
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.DataSize
import sk.open.mnetcast.jungle.simulator.units.PacketRate
import sk.open.mnetcast.jungle.simulator.units.bytes
import sk.open.mnetcast.jungle.simulator.units.kilobytes
import sk.open.mnetcast.jungle.simulator.units.megabytes
import java.util.Random
import kotlin.math.roundToInt
import kotlin.math.roundToLong
import kotlin.time.Duration
import kotlin.time.Duration.Companion.microseconds

/** Samples varied router settings around model defaults while respecting generated port demand. */
internal class RouterSettingsSampler(
    private val random: Random,
    private val settings: GalaxyRouterSettings = GalaxyRouterSettings(),
) {
    /** Samples settings for [role] using the physical [portSpeeds] assigned to its interfaces. */
    fun sample(
        role: RouterTierRole,
        portSpeeds: List<Bandwidth>,
    ): RouterSettings {
        val enginePortSpeeds =
            if (portSpeeds.isEmpty()) {
                listOf(emptyList())
            } else {
                portSpeeds.chunked(MAXIMUM_PORTS_PER_SLOT)
            }
        val qos = sampleQosPolicy(role)
        val totalBandwidth =
            Bandwidth(
                portSpeeds.fold(0L) { total, speed ->
                    Math.addExact(total, speed.bitsPerSecond)
                },
            )
        val minimumPacketRate =
            PacketRate(
                portSpeeds.fold(0L) { total, speed ->
                    Math.addExact(total, minimumFramePacketRate(speed))
                },
            )
        val hasFabric = enginePortSpeeds.size > 1
        val voqProbability =
            if (role == RouterTierRole.CORE ||
                role == RouterTierRole.BRIDGE
            ) {
                settings.coreVoqBufferProbability
            } else {
                settings.voqBufferProbability
            }
        val buffers = enginePortSpeeds.map { speeds -> sampleBuffer(speeds.size, voqProbability) }

        return RouterSettings(
            model =
                if (role != RouterTierRole.CORE && random.nextDouble() < settings.roleHardwareModelProbability) {
                    role.hardwareModel
                } else {
                    Defaults.HARDWARE_MODEL
                },
            switchFabricBandwidth = sampleBandwidth(Defaults.SWITCH_FABRIC_BANDWIDTH, totalBandwidth),
            fabricSpeedup = if (hasFabric) sampleFabricSpeedup() else Defaults.FABRIC_SPEEDUP,
            multicastFabricPriority =
                if (hasFabric) {
                    sampleEnum(MulticastFabricPriority.entries, Defaults.MULTICAST_FABRIC_PRIORITY)
                } else {
                    Defaults.MULTICAST_FABRIC_PRIORITY
                },
            forwardingRate = samplePacketRate(Defaults.FORWARDING_RATE, minimumPacketRate),
            baselineLatency = sampleLatency(Defaults.BASELINE_LATENCY, settings.baselineLatencyStep),
            fabricLatency =
                if (hasFabric) {
                    sampleLatency(MULTI_ENGINE_FABRIC_LATENCY, settings.fabricLatencyStep)
                } else {
                    Defaults.FABRIC_LATENCY
                },
            replication =
                MulticastReplication(
                    throughput = sampleBandwidth(Defaults.REPLICATION_THROUGHPUT, totalBandwidth),
                    rate = samplePacketRate(Defaults.REPLICATION_RATE, minimumPacketRate),
                    architecture =
                        if (hasFabric) {
                            sampleEnum(ReplicationArchitecture.entries, Defaults.REPLICATION_ARCHITECTURE)
                        } else {
                            Defaults.REPLICATION_ARCHITECTURE
                        },
                    maxRoutes = sampleStateLimit(settings.multicastRouteLimit, role),
                    maxOutgoingInterfaces = sampleStateLimit(settings.multicastOutgoingInterfaceLimit, role),
                ).let { if (replicatesInSoftware(role)) inSoftware(it) else it },
            buffers = buffers,
            qos = qos,
            rendezvousPointCandidate = random.nextDouble() < rendezvousPointProbability(role),
        )
    }

    private fun rendezvousPointProbability(role: RouterTierRole): Double =
        when (role) {
            RouterTierRole.CORE -> settings.coreRendezvousPointProbability
            RouterTierRole.TRANSPORT, RouterTierRole.BRIDGE -> settings.rendezvousPointProbability
            RouterTierRole.ACCESS, RouterTierRole.ISLAND -> 0.0
        }

    /** Draws whether an access or island router replicates in software; no draw if that can never happen. */
    private fun replicatesInSoftware(role: RouterTierRole): Boolean =
        settings.softwareReplicationProbability > 0.0 &&
            (role == RouterTierRole.ACCESS || role == RouterTierRole.ISLAND) &&
            random.nextDouble() < settings.softwareReplicationProbability

    /** [hardware] moved to the CPU: its latency, and the CPU's ceilings where they are lower. */
    private fun inSoftware(hardware: MulticastReplication) =
        hardware.copy(
            softwareLatency = settings.softwareReplicationLatency,
            softwareJitter = settings.softwareReplicationJitter,
            throughput = minOf(hardware.throughput, settings.softwareReplicationThroughput),
            rate = minOf(hardware.rate, settings.softwareReplicationRate),
        )

    private fun sampleStateLimit(
        typical: Int,
        role: RouterTierRole,
    ): Int {
        val share = if (role == RouterTierRole.ACCESS || role == RouterTierRole.ISLAND) settings.accessMulticastStateShare else 1.0
        return (typical * share * scaleFactor(settings.capacityStep)).roundToInt().coerceAtLeast(1)
    }

    private fun sampleBandwidth(
        default: Bandwidth,
        minimum: Bandwidth,
    ): Bandwidth = maxOf(sampleScaled(default, settings.capacityStep), minimum)

    private fun samplePacketRate(
        default: PacketRate,
        minimum: PacketRate,
    ): PacketRate = maxOf(sampleScaled(default, settings.capacityStep), minimum)

    private fun minimumFramePacketRate(speed: Bandwidth): Long = speed.wireRatePacketRate(MINIMUM_FRAME_SIZE).packetsPerSecond

    private fun sampleFabricSpeedup(): Double =
        Defaults.FABRIC_SPEEDUP +
            nonNegativeOffset() * settings.parameterStep

    private fun sampleLatency(
        default: Duration,
        step: Duration,
    ): Duration = (default + step * sampleOffset()).coerceAtLeast(Duration.ZERO)

    /** A deep VOQ buffer with [voqProbability], otherwise an on-chip shared buffer for [portCount] ports. */
    private fun sampleBuffer(
        portCount: Int,
        voqProbability: Double,
    ): PacketBuffer = if (random.nextDouble() < voqProbability) sampleVoqBuffer() else sampleSharedBuffer(portCount)

    /** Shared buffer whose capacity is at least twice its reservations, so the shared pool never vanishes. */
    private fun sampleSharedBuffer(portCount: Int): SharedBuffer {
        val perPort = sampleScaled(Defaults.PER_PORT_GUARANTEED_BUFFER, settings.parameterStep)
        val multicastReserved = MULTICAST_RESERVATION_STEP * nonNegativeOffset()
        val reserved = perPort * portCount + multicastReserved
        val capacity = maxOf(sampleScaled(Defaults.SHARED_BUFFER_CAPACITY, settings.capacityStep), reserved * 2)
        return SharedBuffer(capacity = capacity, perPortGuaranteed = perPort, alpha = sampleAlpha(), multicastReserved = multicastReserved)
    }

    private fun sampleVoqBuffer(): VoqBuffer =
        VoqBuffer(
            ingressCapacity = sampleScaled(Defaults.VOQ_INGRESS_CAPACITY, settings.capacityStep),
            egressCapacity = sampleScaled(Defaults.VOQ_EGRESS_CAPACITY, settings.capacityStep),
            multicastQueueing = sampleEnum(MulticastQueueing.entries, Defaults.VOQ_MULTICAST_QUEUEING),
        )

    private fun sampleAlpha(): Double = Defaults.BUFFER_ALPHA * scaleFactor(settings.parameterStep)

    private fun sampleQosPolicy(role: RouterTierRole): QosPolicy {
        val defaults = QosPolicy.DEFAULT
        val sampledQueues =
            defaults.queues.map { queue ->
                val sampledDepth =
                    queue.maxDepth ?: if (queue.id == defaults.defaultQueueId) sampleQueueDepth() else null
                queue.copy(
                    weight =
                        (queue.weight * scaleFactor(settings.parameterStep))
                            .roundToInt()
                            .coerceAtLeast(1),
                    maxDepth = sampledDepth,
                    congestion = sampleEnum(CongestionManagement.entries, queue.congestion),
                    shapingFraction =
                        queue.shapingFraction?.let { fraction ->
                            (fraction * scaleFactor(settings.parameterStep)).coerceIn(MINIMUM_SHAPING_FRACTION, 1.0)
                        },
                )
            }
        val useRoleProfile = random.nextDouble() < settings.roleQosProbability
        val queues = if (useRoleProfile) applyRoleProfile(role, sampledQueues) else sampledQueues
        return QosPolicy(
            name = if (useRoleProfile) "${role.label}-${defaults.name}" else defaults.name,
            scheduler = sampleEnum(SchedulerAlgorithm.entries, defaults.scheduler),
            queues = queues,
            defaultQueueId = defaults.defaultQueueId,
        )
    }

    private fun applyRoleProfile(
        role: RouterTierRole,
        queues: List<QueueConfig>,
    ): List<QueueConfig> =
        queues.map { queue ->
            when (role) {
                RouterTierRole.ACCESS -> {
                    when (queue.id) {
                        BUSINESS_QUEUE_ID -> {
                            queue.copy(dscp = queue.dscp + ACCESS_BUSINESS_DSCP)
                        }

                        VIDEO_QUEUE_ID -> {
                            queue.copy(
                                dscp = queue.dscp + ACCESS_VIDEO_DSCP,
                                strictPriority = true,
                                shapingFraction = ROLE_PRIORITY_QUEUE_SHAPING_FRACTION,
                            )
                        }

                        else -> {
                            queue
                        }
                    }
                }

                RouterTierRole.TRANSPORT -> {
                    when (queue.id) {
                        BUSINESS_QUEUE_ID -> {
                            queue.copy(dscp = queue.dscp + TRANSPORT_BUSINESS_DSCP)
                        }

                        VIDEO_QUEUE_ID -> {
                            queue.copy(
                                dscp = queue.dscp + TRANSPORT_VIDEO_DSCP,
                                strictPriority = true,
                                shapingFraction = ROLE_PRIORITY_QUEUE_SHAPING_FRACTION,
                            )
                        }

                        else -> {
                            queue
                        }
                    }
                }

                RouterTierRole.CORE, RouterTierRole.BRIDGE, RouterTierRole.ISLAND -> {
                    when (queue.id) {
                        BUSINESS_QUEUE_ID -> {
                            queue.copy(dscp = queue.dscp + CORE_BUSINESS_DSCP)
                        }

                        CONTROL_QUEUE_ID -> {
                            queue.copy(dscp = queue.dscp + CORE_CONTROL_DSCP)
                        }

                        else -> {
                            queue
                        }
                    }
                }
            }
        }

    /** No limit (most common), or a limit of 2 or 4 MB. */
    private fun sampleQueueDepth(): DataSize? = nonNegativeOffset().takeIf { it > 0 }?.let { QUEUE_DEPTH_STEP * it }

    private fun <T> sampleEnum(
        values: List<T>,
        default: T,
    ): T {
        val defaultIndex = values.indexOf(default)
        check(defaultIndex >= 0) { "Default setting $default is not among its alternatives" }
        val offset =
            (random.nextGaussian() * settings.enumStandardDeviation)
                .roundToInt()
                .coerceIn(-defaultIndex, values.lastIndex - defaultIndex)
        return values[defaultIndex + offset]
    }

    private fun nonNegativeOffset(): Int = sampleOffset(minimum = 0)

    /** Gaussian whole-step offset, clamped to [minimum]..[MAXIMUM_OFFSET]. */
    private fun sampleOffset(minimum: Int = -MAXIMUM_OFFSET): Int =
        (random.nextGaussian() * settings.offsetStandardDeviation).roundToInt().coerceIn(minimum, MAXIMUM_OFFSET)

    private fun sampleScaled(
        default: Bandwidth,
        step: Double,
    ): Bandwidth = default * scaleFactor(step)

    private fun sampleScaled(
        default: PacketRate,
        step: Double,
    ): PacketRate = default * scaleFactor(step)

    private fun sampleScaled(
        default: DataSize,
        step: Double,
    ): DataSize = DataSize((default.bytes * scaleFactor(step)).roundToLong().coerceAtLeast(1L))

    private fun scaleFactor(step: Double): Double = 1.0 + sampleOffset() * step
}

/** Router-wide and per-engine settings sampled together so capacities match the emitted topology. */
internal data class RouterSettings(
    val model: String,
    val switchFabricBandwidth: Bandwidth,
    val fabricSpeedup: Double,
    val multicastFabricPriority: MulticastFabricPriority,
    val forwardingRate: PacketRate,
    val baselineLatency: Duration,
    val fabricLatency: Duration,
    val replication: MulticastReplication,
    val buffers: List<PacketBuffer>,
    val qos: QosPolicy,
    val rendezvousPointCandidate: Boolean,
)

/** Smallest Ethernet frame; ports must be forwardable at line rate with it. */
internal val MINIMUM_FRAME_SIZE = 64.bytes

/** Queue of the default QoS policy that carries video; strict priority in the access and transport role profiles. */
internal const val VIDEO_QUEUE_ID = 2

private const val MAXIMUM_OFFSET = 2
private val MULTI_ENGINE_FABRIC_LATENCY = 2.microseconds
private val MULTICAST_RESERVATION_STEP = 256.kilobytes
private val QUEUE_DEPTH_STEP = 2.megabytes
private const val MINIMUM_SHAPING_FRACTION = 0.01
private const val BUSINESS_QUEUE_ID = 1
private const val CONTROL_QUEUE_ID = 3
private const val ACCESS_BUSINESS_DSCP = 8
private const val ACCESS_VIDEO_DSCP = 42
private const val TRANSPORT_BUSINESS_DSCP = 16
private const val TRANSPORT_VIDEO_DSCP = 44
private const val CORE_BUSINESS_DSCP = 24
private const val CORE_CONTROL_DSCP = 44
private const val ROLE_PRIORITY_QUEUE_SHAPING_FRACTION = 0.15

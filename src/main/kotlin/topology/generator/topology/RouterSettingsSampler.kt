package sk.open.topology.generator.topology

import sk.open.topology.model.CongestionManagement
import sk.open.topology.model.DedicatedBuffer
import sk.open.topology.model.Defaults
import sk.open.topology.model.HybridBuffer
import sk.open.topology.model.MulticastFabricPriority
import sk.open.topology.model.MulticastQueueing
import sk.open.topology.model.MulticastReplication
import sk.open.topology.model.PacketBuffer
import sk.open.topology.model.QosPolicy
import sk.open.topology.model.QueueConfig
import sk.open.topology.model.ReplicationArchitecture
import sk.open.topology.model.SchedulerAlgorithm
import sk.open.topology.model.SharedBuffer
import sk.open.topology.model.SwitchingMode
import sk.open.topology.model.VoqBuffer
import sk.open.topology.units.Bandwidth
import sk.open.topology.units.DataSize
import sk.open.topology.units.PacketRate
import sk.open.topology.units.bytes
import java.util.Random
import kotlin.math.roundToInt
import kotlin.math.roundToLong
import kotlin.time.Duration
import kotlin.time.Duration.Companion.nanoseconds

/** Samples varied router settings around model defaults while respecting generated port demand. */
internal class RouterSettingsSampler(
    private val random: Random,
) {
    /** Samples settings for [role] using the physical [portSpeeds] assigned to its interfaces. */
    fun sample(
        role: RouterTierRole,
        portSpeeds: List<Bandwidth>,
    ): RouterSettings {
        val enginePortSpeeds =
            if (portSpeeds.isEmpty()) {
                listOf(emptyList<Bandwidth>())
            } else {
                portSpeeds.chunked(GalaxyGeneratorSettings.MAXIMUM_PORTS_PER_SLOT)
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
        val buffers =
            enginePortSpeeds.map { speeds ->
                sampleBuffer(speeds.size, speeds.size * qos.queues.size)
            }

        return RouterSettings(
            model =
                if (role != RouterTierRole.CORE && random.nextDouble() < GalaxyGeneratorSettings.ROUTER_OVERRIDE_PROBABILITY) {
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
            baselineLatency = sampleLatency(Defaults.BASELINE_LATENCY, GalaxyGeneratorSettings.BASELINE_LATENCY_VARIATION_NANOSECONDS),
            switchingMode = sampleEnum(SwitchingMode.entries, Defaults.SWITCHING_MODE),
            fabricLatency =
                if (hasFabric) {
                    sampleLatency(
                        GalaxyGeneratorSettings.MULTI_ENGINE_FABRIC_LATENCY_NANOSECONDS.nanoseconds,
                        GalaxyGeneratorSettings.FABRIC_LATENCY_VARIATION_NANOSECONDS,
                    )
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
                    hardwareAccelerated = Defaults.HARDWARE_REPLICATION,
                ),
            buffers = buffers,
            qos = qos,
        )
    }

    private fun sampleBandwidth(
        default: Bandwidth,
        minimum: Bandwidth,
    ): Bandwidth = maxOf(sampleScaled(default, GalaxyGeneratorSettings.BANDWIDTH_VARIATION_STEP), minimum)

    private fun samplePacketRate(
        default: PacketRate,
        minimum: PacketRate,
    ): PacketRate = maxOf(sampleScaled(default, GalaxyGeneratorSettings.PACKET_RATE_VARIATION_STEP), minimum)

    private fun minimumFramePacketRate(speed: Bandwidth): Long =
        speed.wireRatePacketRate(GalaxyGeneratorSettings.MINIMUM_ETHERNET_FRAME_SIZE_BYTES.bytes).packetsPerSecond

    private fun sampleFabricSpeedup(): Double =
        Defaults.FABRIC_SPEEDUP +
            sampleOffset(minimum = 0, maximum = GalaxyGeneratorSettings.MAXIMUM_SETTING_OFFSET) *
            GalaxyGeneratorSettings.FABRIC_SPEEDUP_VARIATION_STEP

    private fun sampleLatency(
        default: Duration,
        stepNanoseconds: Double,
    ): Duration {
        val offset = sampleOffset()
        val sampled = default.inWholeNanoseconds + (offset * stepNanoseconds).roundToLong()
        return sampled.coerceAtLeast(0L).nanoseconds
    }

    private fun sampleBuffer(
        portCount: Int,
        queueCount: Int,
    ): PacketBuffer =
        when (sampleBufferProfile()) {
            BufferProfile.HYBRID -> sampleHybridBuffer(portCount, queueCount)
            BufferProfile.SHARED -> sampleSharedBuffer()
            BufferProfile.DEDICATED -> sampleDedicatedBuffer()
            BufferProfile.VOQ -> sampleVoqBuffer()
        }

    private fun sampleBufferProfile(): BufferProfile {
        val profile =
            sampleOffset(
                minimum = GalaxyGeneratorSettings.MINIMUM_BUFFER_PROFILE,
                maximum = GalaxyGeneratorSettings.MAXIMUM_BUFFER_PROFILE,
                standardDeviation = GalaxyGeneratorSettings.BUFFER_PROFILE_STANDARD_DEVIATION,
            )
        return BufferProfile.entries[profile]
    }

    private fun sampleHybridBuffer(
        portCount: Int,
        queueCount: Int,
    ): HybridBuffer {
        val perPort = sampleScaled(Defaults.HYBRID_PER_PORT_GUARANTEED, GalaxyGeneratorSettings.BUFFER_GUARANTEE_VARIATION_STEP)
        val perQueue = DataSize(nonNegativeOffset() * GalaxyGeneratorSettings.HYBRID_QUEUE_GUARANTEE_STEP_BYTES)
        val headroom = DataSize(nonNegativeOffset() * GalaxyGeneratorSettings.HYBRID_HEADROOM_STEP_BYTES)
        val multicastReserved = DataSize(nonNegativeOffset() * GalaxyGeneratorSettings.HYBRID_MULTICAST_RESERVATION_STEP_BYTES)
        val reserved =
            Math.addExact(
                Math.addExact(
                    Math.multiplyExact(perPort.bytes, portCount.toLong()),
                    Math.multiplyExact(perQueue.bytes, queueCount.toLong()),
                ),
                Math.addExact(headroom.bytes, multicastReserved.bytes),
            )
        val capacityForSharedPool =
            Math.multiplyExact(reserved, GalaxyGeneratorSettings.HYBRID_BUFFER_CAPACITY_PER_GUARANTEE_MULTIPLIER)
        val capacity =
            maxOf(
                sampleScaled(Defaults.SHARED_BUFFER_CAPACITY, GalaxyGeneratorSettings.BUFFER_CAPACITY_VARIATION_STEP).bytes,
                capacityForSharedPool,
                GalaxyGeneratorSettings.MINIMUM_BUFFER_CAPACITY_BYTES,
            )

        return HybridBuffer(
            capacity = DataSize(capacity),
            perPortGuaranteed = perPort,
            perQueueGuaranteed = perQueue,
            headroom = headroom,
            alpha = sampleAlpha(),
            multicastReserved = multicastReserved,
        )
    }

    private fun sampleSharedBuffer(): SharedBuffer {
        val capacity = sampleScaled(Defaults.SHARED_BUFFER_CAPACITY, GalaxyGeneratorSettings.BUFFER_CAPACITY_VARIATION_STEP)
        val multicastReserved =
            DataSize(nonNegativeOffset() * GalaxyGeneratorSettings.SHARED_MULTICAST_RESERVATION_STEP_BYTES)
        return SharedBuffer(capacity = capacity, alpha = sampleAlpha(), multicastReserved = multicastReserved)
    }

    private fun sampleDedicatedBuffer(): DedicatedBuffer =
        DedicatedBuffer(
            perPort = sampleScaled(Defaults.DEDICATED_BUFFER_PER_PORT, GalaxyGeneratorSettings.DEDICATED_BUFFER_VARIATION_STEP),
        )

    private fun sampleVoqBuffer(): VoqBuffer =
        VoqBuffer(
            ingressCapacity = sampleScaled(Defaults.VOQ_INGRESS_CAPACITY, GalaxyGeneratorSettings.BUFFER_CAPACITY_VARIATION_STEP),
            egressCapacity = sampleScaled(Defaults.VOQ_EGRESS_CAPACITY, GalaxyGeneratorSettings.BUFFER_CAPACITY_VARIATION_STEP),
            multicastQueueing = sampleEnum(MulticastQueueing.entries, Defaults.VOQ_MULTICAST_QUEUEING),
        )

    private fun sampleAlpha(): Double =
        Defaults.BUFFER_ALPHA +
            sampleOffset() * GalaxyGeneratorSettings.BUFFER_ALPHA_VARIATION_STEP

    private fun sampleQosPolicy(role: RouterTierRole): QosPolicy {
        val defaults = QosPolicy.DEFAULT
        val sampledQueues =
            defaults.queues.map { queue ->
                val sampledDepth =
                    queue.maxDepth ?: if (queue.id == defaults.defaultQueueId) sampleQueueDepth() else null
                queue.copy(
                    weight =
                        (queue.weight * (1.0 + sampleOffset() * GalaxyGeneratorSettings.QOS_WEIGHT_VARIATION_STEP))
                            .roundToInt()
                            .coerceAtLeast(1),
                    maxDepth = sampledDepth,
                    congestion = sampleEnum(CongestionManagement.entries, queue.congestion),
                    shapingFraction =
                        queue.shapingFraction?.let { fraction ->
                            (fraction * (1.0 + sampleOffset() * GalaxyGeneratorSettings.SHAPING_FRACTION_VARIATION_STEP))
                                .coerceAtLeast(GalaxyGeneratorSettings.MINIMUM_SHAPING_FRACTION)
                                .coerceAtMost(1.0)
                        },
                )
            }
        val useRoleProfile = random.nextDouble() < GalaxyGeneratorSettings.ROLE_QOS_VARIATION_PROBABILITY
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
                        GalaxyGeneratorSettings.ACCESS_BUSINESS_QUEUE_ID -> {
                            queue.copy(dscp = queue.dscp + GalaxyGeneratorSettings.ACCESS_BUSINESS_DSCP)
                        }

                        GalaxyGeneratorSettings.ACCESS_VIDEO_QUEUE_ID -> {
                            queue.copy(
                                dscp = queue.dscp + GalaxyGeneratorSettings.ACCESS_VIDEO_DSCP,
                                strictPriority = true,
                                shapingFraction = GalaxyGeneratorSettings.ROLE_PRIORITY_QUEUE_SHAPING_FRACTION,
                            )
                        }

                        else -> {
                            queue
                        }
                    }
                }

                RouterTierRole.TRANSPORT -> {
                    when (queue.id) {
                        GalaxyGeneratorSettings.ACCESS_BUSINESS_QUEUE_ID -> {
                            queue.copy(dscp = queue.dscp + GalaxyGeneratorSettings.TRANSPORT_BUSINESS_DSCP)
                        }

                        GalaxyGeneratorSettings.ACCESS_VIDEO_QUEUE_ID -> {
                            queue.copy(
                                dscp = queue.dscp + GalaxyGeneratorSettings.TRANSPORT_VIDEO_DSCP,
                                strictPriority = true,
                                shapingFraction = GalaxyGeneratorSettings.ROLE_PRIORITY_QUEUE_SHAPING_FRACTION,
                            )
                        }

                        else -> {
                            queue
                        }
                    }
                }

                RouterTierRole.CORE, RouterTierRole.BRIDGE, RouterTierRole.ISLAND -> {
                    when (queue.id) {
                        GalaxyGeneratorSettings.ACCESS_BUSINESS_QUEUE_ID -> {
                            queue.copy(dscp = queue.dscp + GalaxyGeneratorSettings.CORE_BUSINESS_DSCP)
                        }

                        GalaxyGeneratorSettings.CONTROL_QUEUE_ID -> {
                            queue.copy(dscp = queue.dscp + GalaxyGeneratorSettings.CORE_CONTROL_DSCP)
                        }

                        else -> {
                            queue
                        }
                    }
                }
            }
        }

    private fun sampleQueueDepth(): DataSize? {
        val offset = nonNegativeOffset(GalaxyGeneratorSettings.MAXIMUM_QOS_QUEUE_DEPTH_OFFSET)
        return if (offset == 0) {
            null
        } else {
            DataSize(offset * GalaxyGeneratorSettings.QOS_QUEUE_DEPTH_STEP_BYTES)
        }
    }

    private fun <T> sampleEnum(
        values: List<T>,
        default: T,
    ): T {
        val defaultIndex = values.indexOf(default)
        check(defaultIndex >= 0) { "Default setting $default is not among its alternatives" }
        val offset =
            (random.nextGaussian() * GalaxyGeneratorSettings.ENUM_SETTING_STANDARD_DEVIATION)
                .roundToInt()
                .coerceIn(-defaultIndex, values.lastIndex - defaultIndex)
        return values[defaultIndex + offset]
    }

    private fun nonNegativeOffset(maximum: Int = GalaxyGeneratorSettings.MAXIMUM_SETTING_OFFSET): Int =
        sampleOffset(minimum = 0, maximum = maximum)

    private fun sampleOffset(
        minimum: Int = GalaxyGeneratorSettings.MINIMUM_SETTING_OFFSET,
        maximum: Int = GalaxyGeneratorSettings.MAXIMUM_SETTING_OFFSET,
        standardDeviation: Double = GalaxyGeneratorSettings.SETTING_OFFSET_STANDARD_DEVIATION,
    ): Int = (random.nextGaussian() * standardDeviation).roundToInt().coerceIn(minimum, maximum)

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
    ): DataSize =
        DataSize((default.bytes * scaleFactor(step)).roundToLong().coerceAtLeast(GalaxyGeneratorSettings.MINIMUM_BUFFER_CAPACITY_BYTES))

    private fun scaleFactor(step: Double): Double = 1.0 + sampleOffset() * step

    private enum class BufferProfile {
        HYBRID,
        SHARED,
        DEDICATED,
        VOQ,
    }
}

/** Router-wide and per-engine settings sampled together so capacities match the emitted topology. */
internal data class RouterSettings(
    val model: String,
    val switchFabricBandwidth: Bandwidth,
    val fabricSpeedup: Double,
    val multicastFabricPriority: MulticastFabricPriority,
    val forwardingRate: PacketRate,
    val baselineLatency: Duration,
    val switchingMode: SwitchingMode,
    val fabricLatency: Duration,
    val replication: MulticastReplication,
    val buffers: List<PacketBuffer>,
    val qos: QosPolicy,
)

package sk.open.topology.generator

import sk.open.topology.builder.TopologyBuilder
import sk.open.topology.builder.topology
import sk.open.topology.model.Defaults
import sk.open.topology.model.FreeSpaceOptics
import sk.open.topology.model.HybridBuffer
import sk.open.topology.model.LinkMedium
import sk.open.topology.model.MultiModeFibre
import sk.open.topology.model.MultiModeGrade
import sk.open.topology.model.RadioRelay
import sk.open.topology.model.RouterId
import sk.open.topology.model.SingleModeFibre
import sk.open.topology.model.Topology
import sk.open.topology.model.TwistedPair
import sk.open.topology.model.TwistedPairCategory
import sk.open.topology.units.Bandwidth
import sk.open.topology.units.DataSize
import sk.open.topology.units.Length
import sk.open.topology.units.PacketRate
import sk.open.topology.units.bytes
import sk.open.topology.units.gbps
import sk.open.topology.units.kilometers
import sk.open.topology.units.meters
import java.util.Random
import kotlin.math.roundToInt
import kotlin.time.Duration.Companion.nanoseconds

/** Emits a planned graph as a validated topology with physical links and bundles. */
internal class TopologyEmitter(
    private val random: Random,
) {
    /** Builds a validated [Topology] from [plan] using the shared random sequence. */
    fun emit(
        name: String,
        plan: TopologyPlan,
    ): Topology {
        val linkGroups = plan.links.mapIndexed(::createLinkGroup)
        val portSpeedsByRouter = collectPortSpeeds(linkGroups)
        var linkNumber = GalaxyGeneratorSettings.FIRST_LINK_NUMBER

        fun nextLinkId(): String {
            val id =
                "${GalaxyGeneratorSettings.LINK_ID_PREFIX}-${linkNumber.toString().padStart(GalaxyGeneratorSettings.LINK_ID_WIDTH, '0')}"
            linkNumber++
            return id
        }

        return topology(name) {
            defaultPortSpeed = Defaults.PORT_SPEED
            defaultLinkLength = Defaults.LINK_LENGTH
            defaultLinkMedium = Defaults.LINK_MEDIUM

            val portsByRouter = emitRouters(plan.routers, portSpeedsByRouter)
            emitLinkGroups(linkGroups, portsByRouter, ::nextLinkId)
        }
    }

    private fun collectPortSpeeds(linkGroups: List<EmittedLinkGroup>): Map<RouterId, List<Bandwidth>> {
        val portSpeedsByRouter = mutableMapOf<RouterId, MutableList<Bandwidth>>()
        linkGroups.forEach { group ->
            group.members.forEach { member ->
                portSpeedsByRouter.getOrPut(group.link.firstRouter) { mutableListOf() } += member.firstSpeed
                portSpeedsByRouter.getOrPut(group.link.secondRouter) { mutableListOf() } += member.secondSpeed
            }
        }
        return portSpeedsByRouter
    }

    private fun TopologyBuilder.emitRouters(
        routers: List<PlannedRouter>,
        portSpeedsByRouter: Map<RouterId, List<Bandwidth>>,
    ): MutableMap<RouterId, MutableList<String>> {
        val portsByRouter = mutableMapOf<RouterId, MutableList<String>>()
        routers.forEach { node ->
            val portSpeeds = portSpeedsByRouter[node.id].orEmpty()
            val aggregatePortBandwidth = totalPortBandwidth(portSpeeds)
            val minimumPacketRate = totalMinimumFramePacketRate(portSpeeds)
            val switchFabricBandwidth = maxOf(Defaults.SWITCH_FABRIC_BANDWIDTH, aggregatePortBandwidth)
            val forwardingRate = maxOf(Defaults.FORWARDING_RATE, minimumPacketRate)
            val replicationThroughput = maxOf(Defaults.REPLICATION_THROUGHPUT, aggregatePortBandwidth)
            val replicationRate = maxOf(Defaults.REPLICATION_RATE, minimumPacketRate)
            val engineCount =
                (portSpeeds.size + GalaxyGeneratorSettings.MAXIMUM_PORTS_PER_SLOT - 1) /
                    GalaxyGeneratorSettings.MAXIMUM_PORTS_PER_SLOT
            val bufferCapacity =
                minimumHybridBufferCapacity(minOf(portSpeeds.size, GalaxyGeneratorSettings.MAXIMUM_PORTS_PER_SLOT))
            router(node.id) {
                hardware {
                    if (node.role != RouterTierRole.CORE && random.nextDouble() < GalaxyGeneratorSettings.ROUTER_OVERRIDE_PROBABILITY) {
                        model = node.role.hardwareModel
                        baselineLatency =
                            sampleGaussian(
                                GalaxyGeneratorSettings.ROUTER_LATENCY_MEAN_NANOSECONDS,
                                GalaxyGeneratorSettings.ROUTER_LATENCY_STANDARD_DEVIATION_NANOSECONDS,
                            ).coerceIn(
                                GalaxyGeneratorSettings.MINIMUM_ROUTER_LATENCY_NANOSECONDS,
                                GalaxyGeneratorSettings.MAXIMUM_ROUTER_LATENCY_NANOSECONDS,
                            ).nanoseconds
                    }

                    this.switchFabricBandwidth = switchFabricBandwidth
                    this.forwardingRate = forwardingRate
                    if (engineCount > 1) {
                        fabricLatency = GalaxyGeneratorSettings.MULTI_ENGINE_FABRIC_LATENCY_NANOSECONDS.nanoseconds
                    }
                    replication {
                        throughput = replicationThroughput
                        rate = replicationRate
                    }
                    buffer = HybridBuffer(capacity = bufferCapacity)
                }
                if (portSpeeds.isNotEmpty()) {
                    portsByRouter[node.id] = mutableListOf()
                    portSpeeds.chunked(GalaxyGeneratorSettings.MAXIMUM_PORTS_PER_SLOT).forEachIndexed { slotNumber, speeds ->
                        slot(slotNumber, engine = slotNumber) {
                            speeds.forEach { speed ->
                                portsByRouter.getValue(node.id) += port(speed = speed)
                            }
                        }
                    }
                }
            }
        }
        return portsByRouter
    }

    private fun TopologyBuilder.emitLinkGroups(
        linkGroups: List<EmittedLinkGroup>,
        portsByRouter: MutableMap<RouterId, MutableList<String>>,
        nextLinkId: () -> String,
    ) {
        linkGroups.forEach { group ->
            val plannedLink = group.link
            val memberPorts =
                group.members.map {
                    portsByRouter.getValue(plannedLink.firstRouter).removeAt(0) to
                        portsByRouter.getValue(plannedLink.secondRouter).removeAt(0)
                }
            if (group.bundleId == null) {
                val (firstPort, secondPort) = memberPorts.single()
                link(plannedLink.firstRouter port firstPort, plannedLink.secondRouter port secondPort) {
                    id = nextLinkId()
                    length = group.length
                    medium = group.medium
                }
            } else {
                bundle(plannedLink.firstRouter, plannedLink.secondRouter, id = group.bundleId) {
                    length = group.length
                    medium = group.medium
                    memberPorts.forEach { (firstPort, secondPort) ->
                        member(firstPort, secondPort) { id = nextLinkId() }
                    }
                }
            }
        }
    }

    private fun totalPortBandwidth(portSpeeds: List<Bandwidth>): Bandwidth =
        Bandwidth(
            portSpeeds.fold(0L) { total, speed ->
                Math.addExact(total, speed.bitsPerSecond)
            },
        )

    private fun totalMinimumFramePacketRate(portSpeeds: List<Bandwidth>): PacketRate =
        PacketRate(
            portSpeeds.fold(0L) { total, speed ->
                Math.addExact(
                    total,
                    speed.wireRatePacketRate(GalaxyGeneratorSettings.MINIMUM_ETHERNET_FRAME_SIZE_BYTES.bytes).packetsPerSecond,
                )
            },
        )

    private fun minimumHybridBufferCapacity(portCount: Int): DataSize {
        val guarantees = Math.multiplyExact(Defaults.HYBRID_PER_PORT_GUARANTEED.bytes, portCount.toLong())
        val capacityForSharedPool =
            Math.multiplyExact(guarantees, GalaxyGeneratorSettings.HYBRID_BUFFER_CAPACITY_PER_GUARANTEE_MULTIPLIER)
        return DataSize(maxOf(Defaults.SHARED_BUFFER_CAPACITY.bytes, capacityForSharedPool))
    }

    private fun createLinkGroup(
        index: Int,
        plannedLink: PlannedLink,
    ): EmittedLinkGroup {
        val memberCount = sampleBundleMemberCount(plannedLink.region)
        val (length, medium) = sampleLink(plannedLink.region)
        val sharedSpeed = samplePortSpeed(medium, length)
        val members = List(memberCount) { EmittedLinkMember(sharedSpeed, sharedSpeed) }
        val bundleId =
            if (memberCount > GalaxyGeneratorSettings.SINGLE_LINK_MEMBER_COUNT) {
                val bundleNumber =
                    (index + GalaxyGeneratorSettings.FIRST_BUNDLE_NUMBER)
                        .toString()
                        .padStart(GalaxyGeneratorSettings.BUNDLE_ID_WIDTH, '0')
                "${GalaxyGeneratorSettings.BUNDLE_ID_PREFIX}-${plannedLink.region.bundleLabel}-$bundleNumber"
            } else {
                null
            }
        return EmittedLinkGroup(plannedLink, members, bundleId, length, medium)
    }

    private fun sampleBundleMemberCount(region: LinkRegion): Int =
        when (region) {
            LinkRegion.INTRA_GALAXY -> {
                if (random.nextDouble() < GalaxyGeneratorSettings.INTRA_GALAXY_BUNDLE_PROBABILITY) {
                    sampleGaussian(
                        GalaxyGeneratorSettings.INTRA_GALAXY_BUNDLE_MEMBER_MEAN,
                        GalaxyGeneratorSettings.INTRA_GALAXY_BUNDLE_MEMBER_STANDARD_DEVIATION,
                    ).roundToInt().coerceIn(
                        GalaxyGeneratorSettings.MINIMUM_INTRA_GALAXY_BUNDLE_MEMBER_COUNT,
                        GalaxyGeneratorSettings.MAXIMUM_INTRA_GALAXY_BUNDLE_MEMBER_COUNT,
                    )
                } else {
                    GalaxyGeneratorSettings.SINGLE_LINK_MEMBER_COUNT
                }
            }

            LinkRegion.INTER_GALAXY -> {
                sampleGaussian(
                    GalaxyGeneratorSettings.INTER_GALAXY_BUNDLE_MEMBER_MEAN,
                    GalaxyGeneratorSettings.INTER_GALAXY_BUNDLE_MEMBER_STANDARD_DEVIATION,
                ).roundToInt().coerceIn(
                    GalaxyGeneratorSettings.MINIMUM_INTER_GALAXY_BUNDLE_MEMBER_COUNT,
                    GalaxyGeneratorSettings.MAXIMUM_INTER_GALAXY_BUNDLE_MEMBER_COUNT,
                )
            }

            LinkRegion.INTER_CLUSTER -> {
                sampleGaussian(
                    GalaxyGeneratorSettings.INTER_CLUSTER_BUNDLE_MEMBER_MEAN,
                    GalaxyGeneratorSettings.INTER_CLUSTER_BUNDLE_MEMBER_STANDARD_DEVIATION,
                ).roundToInt().coerceIn(
                    GalaxyGeneratorSettings.MINIMUM_INTER_CLUSTER_BUNDLE_MEMBER_COUNT,
                    GalaxyGeneratorSettings.MAXIMUM_INTER_CLUSTER_BUNDLE_MEMBER_COUNT,
                )
            }

            LinkRegion.ISLAND -> {
                GalaxyGeneratorSettings.SINGLE_LINK_MEMBER_COUNT
            }
        }

    private fun samplePortSpeed(
        medium: LinkMedium,
        length: Length,
    ): Bandwidth =
        when (medium) {
            is SingleModeFibre -> {
                if (length > GalaxyGeneratorSettings.SINGLE_MODE_LONG_REACH_LIMIT_KILOMETERS.kilometers) {
                    GalaxyGeneratorSettings.SINGLE_MODE_LONG_REACH_SPEED_GBPS.gbps
                } else if (random.nextDouble() < GalaxyGeneratorSettings.DEFAULT_SETTING_PROBABILITY) {
                    Defaults.PORT_SPEED
                } else {
                    val alternatives = listOf(1.gbps, 25.gbps, 40.gbps, 100.gbps)
                    alternatives[random.nextInt(alternatives.size)]
                }
            }

            is MultiModeFibre, is TwistedPair -> {
                GalaxyGeneratorSettings.SHORT_REACH_COPPER_AND_MULTIMODE_SPEED_GBPS.gbps
            }

            is RadioRelay, is FreeSpaceOptics -> {
                GalaxyGeneratorSettings.WIRELESS_SPEED_GBPS.gbps
            }

            else -> {
                error("No generated speed profile for medium $medium")
            }
        }

    private fun sampleLink(region: LinkRegion): Pair<Length, LinkMedium> {
        val choice = random.nextDouble()
        return when {
            choice < GalaxyGeneratorSettings.DEFAULT_MEDIUM_CHOICE_LIMIT -> {
                val length =
                    if (random.nextDouble() < GalaxyGeneratorSettings.DEFAULT_SETTING_PROBABILITY) {
                        Defaults.LINK_LENGTH
                    } else {
                        sampleGaussian(
                            if (region == LinkRegion.INTRA_GALAXY) {
                                GalaxyGeneratorSettings.INTRA_GALAXY_LINK_LENGTH_MEAN_KILOMETERS
                            } else {
                                GalaxyGeneratorSettings.INTER_GALAXY_LINK_LENGTH_MEAN_KILOMETERS
                            },
                            GalaxyGeneratorSettings.DEFAULT_MEDIUM_LENGTH_STANDARD_DEVIATION_KILOMETERS,
                        ).coerceIn(
                            GalaxyGeneratorSettings.MINIMUM_DEFAULT_MEDIUM_LENGTH_KILOMETERS,
                            GalaxyGeneratorSettings.MAXIMUM_DEFAULT_MEDIUM_LENGTH_KILOMETERS,
                        ).kilometers
                    }
                length to Defaults.LINK_MEDIUM
            }

            choice < GalaxyGeneratorSettings.MULTI_MODE_FIBRE_CHOICE_LIMIT -> {
                sampleGaussian(
                    GalaxyGeneratorSettings.MULTI_MODE_FIBRE_LENGTH_MEAN_METERS,
                    GalaxyGeneratorSettings.MULTI_MODE_FIBRE_LENGTH_STANDARD_DEVIATION_METERS,
                ).coerceIn(
                    GalaxyGeneratorSettings.MINIMUM_MULTI_MODE_FIBRE_LENGTH_METERS,
                    GalaxyGeneratorSettings.MAXIMUM_MULTI_MODE_FIBRE_LENGTH_METERS,
                ).meters to MultiModeFibre(grade = MultiModeGrade.OM4)
            }

            choice < GalaxyGeneratorSettings.TWISTED_PAIR_CHOICE_LIMIT -> {
                sampleGaussian(
                    GalaxyGeneratorSettings.TWISTED_PAIR_LENGTH_MEAN_METERS,
                    GalaxyGeneratorSettings.TWISTED_PAIR_LENGTH_STANDARD_DEVIATION_METERS,
                ).coerceIn(
                    GalaxyGeneratorSettings.MINIMUM_TWISTED_PAIR_LENGTH_METERS,
                    GalaxyGeneratorSettings.MAXIMUM_TWISTED_PAIR_LENGTH_METERS,
                ).meters to TwistedPair(category = TwistedPairCategory.CAT6A)
            }

            choice < GalaxyGeneratorSettings.RADIO_RELAY_CHOICE_LIMIT -> {
                sampleGaussian(
                    GalaxyGeneratorSettings.RADIO_RELAY_LENGTH_MEAN_KILOMETERS,
                    GalaxyGeneratorSettings.RADIO_RELAY_LENGTH_STANDARD_DEVIATION_KILOMETERS,
                ).coerceIn(
                    GalaxyGeneratorSettings.MINIMUM_RADIO_RELAY_LENGTH_KILOMETERS,
                    GalaxyGeneratorSettings.MAXIMUM_RADIO_RELAY_LENGTH_KILOMETERS,
                ).kilometers to RadioRelay()
            }

            else -> {
                sampleGaussian(
                    GalaxyGeneratorSettings.FREE_SPACE_OPTICS_LENGTH_MEAN_KILOMETERS,
                    GalaxyGeneratorSettings.FREE_SPACE_OPTICS_LENGTH_STANDARD_DEVIATION_KILOMETERS,
                ).coerceIn(
                    GalaxyGeneratorSettings.MINIMUM_FREE_SPACE_OPTICS_LENGTH_KILOMETERS,
                    GalaxyGeneratorSettings.MAXIMUM_FREE_SPACE_OPTICS_LENGTH_KILOMETERS,
                ).kilometers to FreeSpaceOptics()
            }
        }
    }

    private fun sampleGaussian(
        mean: Double,
        deviation: Double,
    ) = mean + random.nextGaussian() * deviation
}

/** Physical members and shared settings emitted for one planned router-to-router connection. */
private data class EmittedLinkGroup(
    val link: PlannedLink,
    val members: List<EmittedLinkMember>,
    val bundleId: String?,
    val length: Length,
    val medium: LinkMedium,
)

/** Speeds assigned to the two interface ends of one emitted physical link. */
private data class EmittedLinkMember(
    val firstSpeed: Bandwidth,
    val secondSpeed: Bandwidth,
)

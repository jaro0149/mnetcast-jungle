package sk.open.topology.generator.topology

import sk.open.topology.builder.TopologyBuilder
import sk.open.topology.builder.topology
import sk.open.topology.model.Defaults
import sk.open.topology.model.FreeSpaceOptics
import sk.open.topology.model.LinkMedium
import sk.open.topology.model.MultiModeFibre
import sk.open.topology.model.MultiModeGrade
import sk.open.topology.model.QosPolicy
import sk.open.topology.model.RadioRelay
import sk.open.topology.model.RouterId
import sk.open.topology.model.SingleModeFibre
import sk.open.topology.model.Topology
import sk.open.topology.model.TwistedPair
import sk.open.topology.model.TwistedPairCategory
import sk.open.topology.units.Bandwidth
import sk.open.topology.units.DataSize
import sk.open.topology.units.Length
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
        val portProfilesByRouter = collectPortProfiles(plan.routers, linkGroups)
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

            val portsByRouter = emitRouters(plan.routers, portProfilesByRouter)
            emitLinkGroups(linkGroups, portsByRouter, ::nextLinkId)
        }
    }

    private fun collectPortProfiles(
        routers: List<PlannedRouter>,
        linkGroups: List<EmittedLinkGroup>,
    ): Map<RouterId, List<EmittedPortProfile>> {
        val routerById = routers.associateBy { it.id }
        val profilesByRouter = routers.associate { it.id to mutableListOf<EmittedPortProfile>() }
        linkGroups.forEach { group ->
            group.members.forEach { member ->
                val link = group.link
                profilesByRouter.getValue(link.firstRouter) +=
                    samplePortProfile(
                        member.firstSpeed,
                        routerById.getValue(link.firstRouter).role,
                        isEdge = false,
                        linkProfile = group.interfaceProfile,
                        description = "${link.region.bundleLabel} link",
                    )
                profilesByRouter.getValue(link.secondRouter) +=
                    samplePortProfile(
                        member.secondSpeed,
                        routerById.getValue(link.secondRouter).role,
                        isEdge = false,
                        linkProfile = group.interfaceProfile,
                        description = "${link.region.bundleLabel} link",
                    )
            }
        }
        routers.forEach { router ->
            repeat(router.edgePortCount) { index ->
                profilesByRouter.getValue(router.id) +=
                    samplePortProfile(
                        sampleEdgePortSpeed(),
                        router.role,
                        isEdge = true,
                        linkProfile = sampleInterfaceProfile(GalaxyGeneratorSettings.EDGE_INTERFACE_PROFILE_VARIATION_PROBABILITY),
                        description = "Endpoint-facing edge port ${index + 1}",
                        edgeName =
                            "edge-${(index + 1).toString().padStart(GalaxyGeneratorSettings.EDGE_PORT_ID_WIDTH, '0')}",
                    )
            }
        }
        return profilesByRouter
    }

    private fun TopologyBuilder.emitRouters(
        routers: List<PlannedRouter>,
        portProfilesByRouter: Map<RouterId, List<EmittedPortProfile>>,
    ): MutableMap<RouterId, MutableList<String>> {
        val portsByRouter = mutableMapOf<RouterId, MutableList<String>>()
        routers.forEach { node ->
            val portProfiles = portProfilesByRouter[node.id].orEmpty()
            val settings = RouterSettingsSampler(random).sample(node.role, portProfiles.map { it.speed })
            router(node.id) {
                qos = settings.qos
                hardware {
                    model = settings.model
                    switchFabricBandwidth = settings.switchFabricBandwidth
                    fabricSpeedup = settings.fabricSpeedup
                    multicastFabricPriority = settings.multicastFabricPriority
                    forwardingRate = settings.forwardingRate
                    baselineLatency = settings.baselineLatency
                    switchingMode = settings.switchingMode
                    fabricLatency = settings.fabricLatency
                    buffer = settings.buffers.first()
                    settings.buffers.forEachIndexed { engineId, engineBuffer ->
                        engine(engineId) {
                            buffer = engineBuffer
                        }
                    }
                    replication {
                        throughput = settings.replication.throughput
                        rate = settings.replication.rate
                        architecture = settings.replication.architecture
                        hardwareAccelerated = settings.replication.hardwareAccelerated
                    }
                }
                if (portProfiles.isNotEmpty()) {
                    portsByRouter[node.id] = mutableListOf()
                    portProfiles
                        .chunked(GalaxyGeneratorSettings.MAXIMUM_PORTS_PER_SLOT)
                        .forEachIndexed { slotNumber, profiles ->
                            slot(slotNumber, engine = slotNumber) {
                                profiles.forEachIndexed { portNumber, profile ->
                                    val interfaceQos =
                                        profile.isEdge &&
                                            random.nextDouble() < GalaxyGeneratorSettings.EDGE_QOS_OVERRIDE_PROBABILITY
                                    portsByRouter.getValue(node.id) +=
                                        port(
                                            speed = profile.speed,
                                            name = profile.edgeName,
                                        ) {
                                            mtu = profile.mtu
                                            l2Overhead = profile.l2Overhead
                                            description = profile.description
                                            shapingRate = profile.shapingRate
                                            if (interfaceQos) qos = edgeQosOverride(settings.qos, profile.speed, portNumber)
                                        }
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

    private fun createLinkGroup(
        index: Int,
        plannedLink: PlannedLink,
    ): EmittedLinkGroup {
        val memberCount = sampleBundleMemberCount(plannedLink.region)
        val (length, medium) = sampleLink(plannedLink.region)
        val sharedSpeed = samplePortSpeed(medium, length)
        val members = List(memberCount) { EmittedLinkMember(sharedSpeed, sharedSpeed) }
        val interfaceProfile = sampleInterfaceProfile(GalaxyGeneratorSettings.LINK_INTERFACE_PROFILE_VARIATION_PROBABILITY)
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
        return EmittedLinkGroup(plannedLink, members, bundleId, length, medium, interfaceProfile)
    }

    private fun samplePortProfile(
        speed: Bandwidth,
        role: RouterTierRole,
        isEdge: Boolean,
        linkProfile: LinkInterfaceProfile,
        description: String,
        edgeName: String? = null,
    ): EmittedPortProfile {
        val shaperProbability =
            if (isEdge || role == RouterTierRole.ACCESS) {
                GalaxyGeneratorSettings.INTERFACE_SHAPER_PROBABILITY
            } else {
                GalaxyGeneratorSettings.INTERFACE_SHAPER_PROBABILITY / GalaxyGeneratorSettings.TWO_ACCESS_LAYERS
            }
        val shapingRate =
            if (random.nextDouble() < shaperProbability) {
                val fraction =
                    sampleGaussian(
                        GalaxyGeneratorSettings.INTERFACE_SHAPER_MEAN_FRACTION,
                        GalaxyGeneratorSettings.INTERFACE_SHAPER_STANDARD_DEVIATION,
                    ).coerceIn(
                        GalaxyGeneratorSettings.INTERFACE_SHAPER_MINIMUM_FRACTION,
                        GalaxyGeneratorSettings.INTERFACE_SHAPER_MAXIMUM_FRACTION,
                    )
                speed * fraction
            } else {
                null
            }
        return EmittedPortProfile(
            speed = speed,
            mtu = linkProfile.mtu,
            l2Overhead = linkProfile.l2Overhead,
            shapingRate = shapingRate,
            description = description,
            isEdge = isEdge,
            edgeName = edgeName,
        )
    }

    private fun sampleInterfaceProfile(variationProbability: Double): LinkInterfaceProfile {
        if (random.nextDouble() >= variationProbability) {
            return LinkInterfaceProfile(Defaults.MTU, Defaults.L2_OVERHEAD)
        }
        val alternatives =
            listOf(
                LinkInterfaceProfile(GalaxyGeneratorSettings.VLAN_MTU, GalaxyGeneratorSettings.VLAN_L2_OVERHEAD_BYTES.bytes),
                LinkInterfaceProfile(GalaxyGeneratorSettings.JUMBO_MTU, Defaults.L2_OVERHEAD),
                LinkInterfaceProfile(GalaxyGeneratorSettings.JUMBO_MTU, GalaxyGeneratorSettings.QINQ_L2_OVERHEAD_BYTES.bytes),
                LinkInterfaceProfile(GalaxyGeneratorSettings.VXLAN_MTU, GalaxyGeneratorSettings.VXLAN_L2_OVERHEAD_BYTES.bytes),
            )
        val index =
            sampleGaussian(
                GalaxyGeneratorSettings.INTERFACE_PROFILE_ALTERNATIVE_MEAN,
                GalaxyGeneratorSettings.INTERFACE_PROFILE_ALTERNATIVE_STANDARD_DEVIATION,
            ).roundToInt().coerceIn(GalaxyGeneratorSettings.ZERO_BASED_FIRST_GALAXY_INDEX, alternatives.lastIndex)
        return alternatives[index]
    }

    private fun sampleEdgePortSpeed(): Bandwidth =
        if (random.nextDouble() >= GalaxyGeneratorSettings.EDGE_PORT_SPEED_ALTERNATIVE_PROBABILITY) {
            Defaults.PORT_SPEED
        } else {
            val alternatives = listOf(1.gbps, 25.gbps, 40.gbps)
            alternatives[
                sampleGaussian(
                    GalaxyGeneratorSettings.EDGE_PORT_SPEED_ALTERNATIVE_MEAN,
                    GalaxyGeneratorSettings.EDGE_PORT_SPEED_ALTERNATIVE_STANDARD_DEVIATION,
                ).roundToInt().coerceIn(GalaxyGeneratorSettings.ZERO_BASED_FIRST_GALAXY_INDEX, alternatives.lastIndex),
            ]
        }

    private fun edgeQosOverride(
        routerQos: QosPolicy,
        portSpeed: Bandwidth,
        portNumber: Int,
    ): QosPolicy =
        routerQos.copy(
            name = "${routerQos.name}-edge-$portNumber",
            queues =
                routerQos.queues.mapIndexed { index, queue ->
                    if (index == routerQos.queues.lastIndex) {
                        queue.copy(shapingRate = portSpeed * GalaxyGeneratorSettings.EDGE_QOS_QUEUE_SHAPER_FRACTION)
                    } else {
                        queue
                    }
                },
        )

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
    val interfaceProfile: LinkInterfaceProfile,
)

/** Matching MTU and encapsulation settings used on both ends of a physical link group. */
private data class LinkInterfaceProfile(
    val mtu: Int,
    val l2Overhead: DataSize,
)

/** Settings for one physical router interface, either linked or reserved for an endpoint. */
private data class EmittedPortProfile(
    val speed: Bandwidth,
    val mtu: Int,
    val l2Overhead: DataSize,
    val shapingRate: Bandwidth?,
    val description: String,
    val isEdge: Boolean,
    val edgeName: String?,
)

/** Speeds assigned to the two interface ends of one emitted physical link. */
private data class EmittedLinkMember(
    val firstSpeed: Bandwidth,
    val secondSpeed: Bandwidth,
)

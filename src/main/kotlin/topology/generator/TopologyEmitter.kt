package sk.open.topology.generator

import sk.open.topology.builder.topology
import sk.open.topology.model.Defaults
import sk.open.topology.model.FreeSpaceOptics
import sk.open.topology.model.LinkMedium
import sk.open.topology.model.MultiModeFibre
import sk.open.topology.model.RadioRelay
import sk.open.topology.model.RouterId
import sk.open.topology.model.Topology
import sk.open.topology.model.TwistedPair
import sk.open.topology.units.Bandwidth
import sk.open.topology.units.Length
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
        val portsByRouter = mutableMapOf<RouterId, MutableList<String>>()
        val linkGroups = plan.links.mapIndexed(::createLinkGroup)
        val portSpeedsByRouter = mutableMapOf<RouterId, MutableList<Bandwidth>>()
        linkGroups.forEach { group ->
            group.members.forEach { member ->
                portSpeedsByRouter.getOrPut(group.link.firstRouter) { mutableListOf() } += member.firstSpeed
                portSpeedsByRouter.getOrPut(group.link.secondRouter) { mutableListOf() } += member.secondSpeed
            }
        }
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

            plan.routers.forEach { node ->
                val portSpeeds = portSpeedsByRouter[node.id].orEmpty()
                router(node.id) {
                    if (node.role != RouterTierRole.CORE && random.nextDouble() < GalaxyGeneratorSettings.ROUTER_OVERRIDE_PROBABILITY) {
                        hardware {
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
                    }
                    if (portSpeeds.isNotEmpty()) {
                        slot(0) {
                            portsByRouter[node.id] = portSpeeds.map { speed -> port(speed = speed) }.toMutableList()
                        }
                    }
                }
            }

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
    }

    private fun createLinkGroup(
        index: Int,
        plannedLink: PlannedLink,
    ): EmittedLinkGroup {
        val memberCount = sampleBundleMemberCount(plannedLink.region)
        val sharedSpeed = if (memberCount > GalaxyGeneratorSettings.SINGLE_LINK_MEMBER_COUNT) samplePortSpeed() else null
        val members =
            List(memberCount) {
                EmittedLinkMember(
                    firstSpeed = sharedSpeed ?: samplePortSpeed(),
                    secondSpeed = sharedSpeed ?: samplePortSpeed(),
                )
            }
        val (length, medium) = sampleLink(plannedLink.region)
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

    private fun samplePortSpeed() =
        if (random.nextDouble() < GalaxyGeneratorSettings.DEFAULT_SETTING_PROBABILITY) {
            Defaults.PORT_SPEED
        } else {
            sampleGaussian(
                GalaxyGeneratorSettings.PORT_SPEED_MEAN_GBPS,
                GalaxyGeneratorSettings.PORT_SPEED_STANDARD_DEVIATION_GBPS,
            ).coerceIn(
                GalaxyGeneratorSettings.MINIMUM_PORT_SPEED_GBPS,
                GalaxyGeneratorSettings.MAXIMUM_PORT_SPEED_GBPS,
            ).gbps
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
                ).meters to MultiModeFibre()
            }

            choice < GalaxyGeneratorSettings.TWISTED_PAIR_CHOICE_LIMIT -> {
                sampleGaussian(
                    GalaxyGeneratorSettings.TWISTED_PAIR_LENGTH_MEAN_METERS,
                    GalaxyGeneratorSettings.TWISTED_PAIR_LENGTH_STANDARD_DEVIATION_METERS,
                ).coerceIn(
                    GalaxyGeneratorSettings.MINIMUM_TWISTED_PAIR_LENGTH_METERS,
                    GalaxyGeneratorSettings.MAXIMUM_TWISTED_PAIR_LENGTH_METERS,
                ).meters to TwistedPair()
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

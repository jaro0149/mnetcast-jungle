package sk.open.mnetcast.jungle.simulator.generator.topology

import sk.open.mnetcast.jungle.simulator.builder.TopologyBuilder
import sk.open.mnetcast.jungle.simulator.builder.topology
import sk.open.mnetcast.jungle.simulator.model.Defaults
import sk.open.mnetcast.jungle.simulator.model.FreeSpaceOptics
import sk.open.mnetcast.jungle.simulator.model.Link
import sk.open.mnetcast.jungle.simulator.model.LinkMedium
import sk.open.mnetcast.jungle.simulator.model.MultiModeFibre
import sk.open.mnetcast.jungle.simulator.model.MultiModeGrade
import sk.open.mnetcast.jungle.simulator.model.QosPolicy
import sk.open.mnetcast.jungle.simulator.model.RadioRelay
import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.model.SingleModeFibre
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.model.TwistedPair
import sk.open.mnetcast.jungle.simulator.model.TwistedPairCategory
import sk.open.mnetcast.jungle.simulator.model.WirelessMedium
import sk.open.mnetcast.jungle.simulator.model.ipv4Text
import sk.open.mnetcast.jungle.simulator.settings.GalaxyLinkSettings
import sk.open.mnetcast.jungle.simulator.settings.GalaxySettings
import sk.open.mnetcast.jungle.simulator.settings.GalaxyStructureSettings
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.Length
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.kilometers
import sk.open.mnetcast.jungle.simulator.units.meters
import sk.open.mnetcast.jungle.simulator.units.sum
import java.util.Random
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.roundToInt

/**
 * Emits a planned graph as a validated topology with physical links and bundles.
 *
 * @param random the shared random sequence for everything but site sizes.
 * @param settings distributions of the generated values.
 * @param siteRandom random sequence of what is attached at the edge of the network, the edge ports' subscribers
 * and where transit providers attach, kept apart so that the rest of the plan's draws do not shift with them.
 */
internal class TopologyEmitter(
    private val random: Random,
    private val settings: GalaxySettings = GalaxySettings(),
    private val siteRandom: Random = Random(DEFAULT_SITE_SEED),
) {
    private val links = settings.links

    /** Builds a validated [Topology] from [plan] using the shared random sequence. */
    fun emit(
        name: String,
        plan: TopologyPlan,
    ): Topology {
        val placement = if (links.geographicLengths) RouterPlacement(plan, random, links).place() else null
        val linkGroups = plan.links.mapIndexed { index, link -> createLinkGroup(index, link, placement) }
        val portProfilesByRouter = collectPortProfiles(plan.routers, linkGroups)
        var linkNumber = 1

        fun nextLinkId(): String {
            val id =
                "link-${linkNumber.toString().padStart(LINK_ID_WIDTH, '0')}"
            linkNumber++
            return id
        }

        return topology(name) {
            defaultPortSpeed = Defaults.PORT_SPEED
            defaultLinkLength = Defaults.LINK_LENGTH
            defaultLinkMedium = Defaults.LINK_MEDIUM

            val portsByRouter = emitRouters(plan.routers, portProfilesByRouter, placement?.sites.orEmpty())
            emitLinkGroups(linkGroups, portsByRouter, plan.routers.associate { it.id to it.role }, ::nextLinkId)
        }
    }

    /**
     * Subscribers of one edge port's site: log-normal with mean [GalaxyStructureSettings.meanSiteSubscribers] and
     * spread [GalaxyStructureSettings.siteSubscriberSpread], at least 1; 0 (unknown) with a mean of 0. Drawn from
     * [siteRandom], so the rest of the topology does not depend on them.
     */
    private fun sampleSiteSubscribers(): Int {
        val structure = settings.structure
        if (structure.meanSiteSubscribers == 0) return 0
        val sigma = structure.siteSubscriberSpread
        val mu = ln(structure.meanSiteSubscribers.toDouble()) - sigma * sigma / 2
        return exp(mu + sigma * siteRandom.nextGaussian()).roundToInt().coerceAtLeast(1)
    }

    private fun collectPortProfiles(
        routers: List<PlannedRouter>,
        linkGroups: List<EmittedLinkGroup>,
    ): Map<RouterId, List<EmittedPortProfile>> {
        val routerById = routers.associateBy { it.id }
        val profilesByRouter = routers.associate { it.id to mutableListOf<EmittedPortProfile>() }
        // Drawn before the site sizes, so that the attachments do not depend on whether sites have sizes.
        val transit = transitAttachments(routers)
        // Every physical link gets a /31 from 10.0.0.0/8, in emission order: the lower address on its first router.
        var nextAddress = LINK_ADDRESS_BASE
        linkGroups.forEach { group ->
            group.members.forEach { member ->
                val link = group.link
                profilesByRouter.getValue(link.firstRouter) +=
                    samplePortProfile(
                        member.firstSpeed,
                        routerById.getValue(link.firstRouter).role,
                        isEdge = false,
                        mtu = group.mtu,
                        description = "${link.region.bundleLabel} link",
                        address = ipv4Text(nextAddress),
                    )
                profilesByRouter.getValue(link.secondRouter) +=
                    samplePortProfile(
                        member.secondSpeed,
                        routerById.getValue(link.secondRouter).role,
                        isEdge = false,
                        mtu = group.mtu,
                        description = "${link.region.bundleLabel} link",
                        address = ipv4Text(nextAddress + 1),
                    )
                nextAddress += 2
            }
        }
        routers.forEach { router ->
            repeat(router.edgePortCount) { index ->
                profilesByRouter.getValue(router.id) +=
                    samplePortProfile(
                        sampleEdgePortSpeed(),
                        router.role,
                        isEdge = true,
                        mtu = sampleMtu(),
                        description = "Endpoint-facing edge port ${index + 1}",
                        edgeName =
                            "edge-${(index + 1).toString().padStart(EDGE_PORT_ID_WIDTH, '0')}",
                        subscribers = sampleSiteSubscribers(),
                    )
            }
        }
        transit.forEach { (routerId, provider) ->
            profilesByRouter.getValue(routerId) +=
                EmittedPortProfile(
                    speed = settings.structure.transitPortSpeed,
                    mtu = Defaults.MTU,
                    shapingRate = null,
                    description = "Transit to $provider",
                    isEdge = false,
                    edgeName = null,
                    transitProvider = provider,
                )
        }
        return profilesByRouter
    }

    /**
     * Where the transit providers attach: provider `transit-N` on [GalaxyStructureSettings.transitAttachments]
     * distinct core or bridge routers drawn from [siteRandom] (routers with endpoint ports only if there are no
     * others), as (router, provider) pairs.
     */
    private fun transitAttachments(routers: List<PlannedRouter>): List<Pair<RouterId, String>> {
        val structure = settings.structure
        if (structure.transitProviders == 0) return emptyList()
        val upstream = routers.filter { it.role == RouterTierRole.CORE || it.role == RouterTierRole.BRIDGE }
        val candidates = upstream.filter { it.edgePortCount == 0 }.ifEmpty { upstream }.map { it.id }
        if (candidates.isEmpty()) return emptyList()
        return (1..structure.transitProviders).flatMap { number ->
            val provider = "transit-$number"
            candidates
                .shuffled(siteRandom)
                .take(structure.transitAttachments)
                .map { it to provider }
        }
    }

    private fun TopologyBuilder.emitRouters(
        routers: List<PlannedRouter>,
        portProfilesByRouter: Map<RouterId, List<EmittedPortProfile>>,
        sites: Map<RouterId, String>,
    ): MutableMap<RouterId, MutableList<String>> {
        val portsByRouter = mutableMapOf<RouterId, MutableList<String>>()
        val firstCore = routers.firstOrNull { it.role == RouterTierRole.CORE }?.id
        routers.forEach { node ->
            val portProfiles = portProfilesByRouter[node.id].orEmpty()
            val settings = RouterSettingsSampler(random, settings.routers).sample(node.role, portProfiles.map { it.speed })
            router(node.id) {
                qos = settings.qos
                rendezvousPointCandidate = settings.rendezvousPointCandidate || node.id == firstCore
                site = sites[node.id]
                hardware {
                    model = settings.model
                    switchFabricBandwidth = settings.switchFabricBandwidth
                    fabricSpeedup = settings.fabricSpeedup
                    multicastFabricPriority = settings.multicastFabricPriority
                    forwardingRate = settings.forwardingRate
                    baselineLatency = settings.baselineLatency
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
                        maxRoutes = settings.replication.maxRoutes
                        maxOutgoingInterfaces = settings.replication.maxOutgoingInterfaces
                        softwareLatency = settings.replication.softwareLatency
                        softwareJitter = settings.replication.softwareJitter
                    }
                }
                if (portProfiles.isNotEmpty()) {
                    portsByRouter[node.id] = mutableListOf()
                    portProfiles
                        .chunked(MAXIMUM_PORTS_PER_SLOT)
                        .forEachIndexed { slotNumber, profiles ->
                            slot(slotNumber, engine = slotNumber) {
                                profiles.forEachIndexed { portNumber, profile ->
                                    val interfaceQos =
                                        profile.isEdge &&
                                            random.nextDouble() < links.edgeQosOverrideProbability
                                    portsByRouter.getValue(node.id) +=
                                        port(
                                            speed = profile.speed,
                                            name = profile.edgeName,
                                        ) {
                                            mtu = profile.mtu
                                            description = profile.description
                                            shapingRate = profile.shapingRate
                                            subscribers = profile.subscribers
                                            address = profile.address
                                            transitProvider = profile.transitProvider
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
        roles: Map<RouterId, RouterTierRole>,
        nextLinkId: () -> String,
    ) {
        linkGroups.forEach { group ->
            val plannedLink = group.link
            val (forwardMetric, reverseLinkMetric) = sampleMetrics(group, roles)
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
                    metric = forwardMetric
                    reverseMetric = reverseLinkMetric
                }
            } else {
                bundle(plannedLink.firstRouter, plannedLink.secondRouter, id = group.bundleId) {
                    length = group.length
                    medium = group.medium
                    metric = forwardMetric
                    reverseMetric = reverseLinkMetric
                    memberPorts.forEach { (firstPort, secondPort) ->
                        member(firstPort, secondPort) { id = nextLinkId() }
                    }
                }
            }
        }
    }

    /**
     * Samples the routing metric of [group] in both directions. The mean is the automatic metric of the group's
     * capacity ([Link.autoMetric] of all members together), i.e. what the link costs without an override, times
     * the [metricFactor] of the link's role, region and medium; the standard deviation is a fixed proportion of
     * the mean. A sample that rounds to the automatic metric is no override (`null`). The reverse direction
     * usually reuses the forward value; occasionally it is sampled on its own, giving an asymmetric link.
     */
    private fun sampleMetrics(
        group: EmittedLinkGroup,
        roles: Map<RouterId, RouterTierRole>,
    ): Pair<Int?, Int?> {
        val automatic = Link.autoMetric(group.members.map { minOf(it.firstSpeed, it.secondSpeed) }.sum())
        val mean = automatic * metricFactor(group, roles)

        fun sample(): Int? =
            sampleGaussian(mean, mean * links.metricStandardDeviation)
                .roundToInt()
                .coerceIn(1, Link.MAX_METRIC)
                .takeIf { it != automatic }

        val forward = sample()
        val reverse = if (random.nextDouble() < links.asymmetricMetricProbability) sample() ?: automatic else null
        return forward to reverse?.takeIf { it != (forward ?: automatic) }
    }

    /**
     * Bias of [group]'s metric: [GalaxyLinkSettings.coreMetricFactor] between two core routers, the region's
     * factor between galaxies, clusters or along island chains, 1 elsewhere; times
     * [GalaxyLinkSettings.wirelessMetricFactor] on radio relay or free-space optics.
     */
    private fun metricFactor(
        group: EmittedLinkGroup,
        roles: Map<RouterId, RouterTierRole>,
    ): Double {
        val link = group.link
        val place =
            when {
                link.region == LinkRegion.INTER_GALAXY -> links.interGalaxyMetricFactor
                link.region == LinkRegion.INTER_CLUSTER -> links.interClusterMetricFactor
                link.region == LinkRegion.ISLAND -> links.islandMetricFactor
                roles[link.firstRouter] == RouterTierRole.CORE && roles[link.secondRouter] == RouterTierRole.CORE -> links.coreMetricFactor
                else -> 1.0
            }
        return place * if (group.medium is WirelessMedium) links.wirelessMetricFactor else 1.0
    }

    private fun createLinkGroup(
        index: Int,
        plannedLink: PlannedLink,
        placement: Placement?,
    ): EmittedLinkGroup {
        val memberCount = sampleBundleMemberCount(plannedLink.region)
        val (length, medium) =
            if (placement == null) {
                sampleLink(plannedLink.region)
            } else {
                val (first, second) = plannedLink.firstRouter to plannedLink.secondRouter
                val distance = placement.positions.getValue(first).distanceTo(placement.positions.getValue(second))
                geographicLink(distance, placement.sameSite(first, second))
            }
        val sharedSpeed = samplePortSpeed(medium, length)
        val members = List(memberCount) { EmittedLinkMember(sharedSpeed, sharedSpeed) }
        val mtu = sampleMtu()
        val bundleId =
            if (memberCount > 1) {
                "bundle-${plannedLink.region.bundleLabel}-${(index + 1).toString().padStart(BUNDLE_ID_WIDTH, '0')}"
            } else {
                null
            }
        return EmittedLinkGroup(plannedLink, members, bundleId, length, medium, mtu)
    }

    private fun samplePortProfile(
        speed: Bandwidth,
        role: RouterTierRole,
        isEdge: Boolean,
        mtu: Int,
        description: String,
        edgeName: String? = null,
        subscribers: Int = 0,
        address: String? = null,
    ): EmittedPortProfile {
        val shaperProbability =
            if (isEdge || role == RouterTierRole.ACCESS) links.shaperProbability else links.shaperProbability / 2
        val shapingRate =
            if (random.nextDouble() < shaperProbability) {
                val fraction =
                    sampleGaussian(SHAPER_MEAN_FRACTION, SHAPER_FRACTION_STANDARD_DEVIATION)
                        .coerceIn(MINIMUM_SHAPER_FRACTION, MAXIMUM_SHAPER_FRACTION)
                speed * fraction
            } else {
                null
            }
        return EmittedPortProfile(
            speed = speed,
            mtu = mtu,
            shapingRate = shapingRate,
            description = description,
            isEdge = isEdge,
            edgeName = edgeName,
            subscribers = subscribers,
            address = address,
        )
    }

    /** Standard 1500 B MTU, or a jumbo MTU with [GalaxyLinkSettings.jumboMtuProbability]; both ends of a link share it. */
    private fun sampleMtu(): Int = if (random.nextDouble() < links.jumboMtuProbability) JUMBO_MTU else Defaults.MTU

    private fun sampleEdgePortSpeed(): Bandwidth =
        if (random.nextDouble() >= links.edgePortSpeedAlternativeProbability) {
            Defaults.PORT_SPEED
        } else {
            val alternatives = listOf(1.gbps, 25.gbps, 40.gbps)
            alternatives[
                sampleGaussian(EDGE_SPEED_ALTERNATIVE_MEAN_INDEX, EDGE_SPEED_ALTERNATIVE_INDEX_DEVIATION)
                    .roundToInt()
                    .coerceIn(0, alternatives.lastIndex),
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
                        queue.copy(shapingRate = portSpeed * EDGE_QOS_QUEUE_SHAPER_FRACTION)
                    } else {
                        queue
                    }
                },
        )

    private fun sampleBundleMemberCount(region: LinkRegion): Int =
        when (region) {
            LinkRegion.INTRA_GALAXY -> {
                if (random.nextDouble() < links.intraGalaxyBundleProbability) links.intraGalaxyBundleMembers.sample(random) else 1
            }

            LinkRegion.INTER_GALAXY -> {
                links.interGalaxyBundleMembers.sample(random)
            }

            LinkRegion.INTER_CLUSTER -> {
                links.interClusterBundleMembers.sample(random)
            }

            LinkRegion.ISLAND -> {
                1
            }
        }

    private fun samplePortSpeed(
        medium: LinkMedium,
        length: Length,
    ): Bandwidth =
        when (medium) {
            is SingleModeFibre -> {
                if (length > LONG_REACH_LIMIT) {
                    LONG_REACH_SPEED
                } else if (random.nextDouble() < links.defaultSpeedProbability) {
                    Defaults.PORT_SPEED
                } else {
                    val alternatives = listOf(1.gbps, 25.gbps, 40.gbps, 100.gbps)
                    alternatives[random.nextInt(alternatives.size)]
                }
            }

            is MultiModeFibre, is TwistedPair -> {
                SHORT_REACH_SPEED
            }

            is RadioRelay, is FreeSpaceOptics -> {
                WIRELESS_SPEED
            }
        }

    private fun sampleLink(region: LinkRegion): Pair<Length, LinkMedium> {
        var choice = random.nextDouble()

        fun chosen(share: Double): Boolean {
            if (choice < share) return true
            choice -= share
            return false
        }

        return when {
            chosen(1.0 - links.multiModeFibreShare - links.twistedPairShare - links.radioRelayShare - links.freeSpaceOpticsShare) -> {
                val length =
                    if (random.nextDouble() < links.defaultLengthProbability) {
                        Defaults.LINK_LENGTH
                    } else {
                        val mean = if (region == LinkRegion.INTRA_GALAXY) links.intraGalaxyLength else links.interGalaxyLength
                        sampleGaussian(mean.inKilometers, links.lengthStandardDeviation.inKilometers)
                            .coerceIn(MINIMUM_SINGLE_MODE_KILOMETERS, MAXIMUM_SINGLE_MODE_KILOMETERS)
                            .kilometers
                    }
                length to Defaults.LINK_MEDIUM
            }

            chosen(links.multiModeFibreShare) -> {
                sampleGaussian(180.0, 70.0).coerceIn(1.0, 390.0).meters to MultiModeFibre(grade = MultiModeGrade.OM4)
            }

            chosen(links.twistedPairShare) -> {
                sampleGaussian(45.0, 20.0).coerceIn(1.0, 99.0).meters to TwistedPair(category = TwistedPairCategory.CAT6A)
            }

            chosen(links.radioRelayShare) -> {
                sampleGaussian(5.0, 2.0).coerceIn(0.1, 45.0).kilometers to RadioRelay()
            }

            else -> {
                sampleGaussian(1.5, 0.8).coerceIn(0.1, 4.9).kilometers to FreeSpaceOptics()
            }
        }
    }

    /**
     * Length and medium of a link between routers [distanceKilometers] apart: the distance times a route factor
     * drawn from [GalaxyLinkSettings.routeFactor] (cables follow roads and ducts), at least 10 m.
     *
     * - Between sites, the medium is drawn by its share as usual, but one whose reach does not cover the length
     *   (multi-mode fibre 390 m, twisted pair 99 m, free-space optics 4.9 km, radio relay 45 km) falls back to
     *   single-mode fibre.
     * - Inside a site ([sameSite]) the link is an in-building patch of at most 95 m: with
     *   [GalaxyLinkSettings.inSiteShortReachProbability] multi-mode fibre or twisted pair (in the ratio of their
     *   shares), otherwise single-mode fibre; never a wireless medium.
     */
    private fun geographicLink(
        distanceKilometers: Double,
        sameSite: Boolean,
    ): Pair<Length, LinkMedium> {
        val factor = links.routeFactor.start + random.nextDouble() * (links.routeFactor.endInclusive - links.routeFactor.start)
        if (sameSite) {
            val kilometers = (distanceKilometers * factor).coerceIn(MINIMUM_GEOGRAPHIC_KILOMETERS, IN_BUILDING_KILOMETERS)
            val shortReach = links.multiModeFibreShare + links.twistedPairShare
            val medium =
                when {
                    shortReach <= 0.0 || random.nextDouble() >= links.inSiteShortReachProbability -> Defaults.LINK_MEDIUM
                    random.nextDouble() * shortReach < links.multiModeFibreShare -> MultiModeFibre(grade = MultiModeGrade.OM4)
                    else -> TwistedPair(category = TwistedPairCategory.CAT6A)
                }
            return kilometers.kilometers to medium
        }
        val kilometers = (distanceKilometers * factor).coerceIn(MINIMUM_GEOGRAPHIC_KILOMETERS, MAXIMUM_SINGLE_MODE_KILOMETERS)
        // Each medium with its share and the lengths it reaches; single-mode fibre takes the rest.
        val options =
            listOf(
                Triple(links.multiModeFibreShare, 0.0..0.39) { MultiModeFibre(grade = MultiModeGrade.OM4) },
                Triple(links.twistedPairShare, 0.0..0.099) { TwistedPair(category = TwistedPairCategory.CAT6A) },
                Triple(links.radioRelayShare, 0.1..45.0) { RadioRelay() },
                Triple(links.freeSpaceOpticsShare, 0.1..4.9) { FreeSpaceOptics() },
            )
        var choice = random.nextDouble()
        val drawn = options.firstOrNull { (share, _, _) -> (choice < share).also { if (!it) choice -= share } }
        val medium = drawn?.takeIf { (_, reach, _) -> kilometers in reach }?.third?.invoke() ?: Defaults.LINK_MEDIUM
        return kilometers.kilometers to medium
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
    val mtu: Int,
)

/** Settings for one physical router interface, either linked or reserved for an endpoint. */
private data class EmittedPortProfile(
    val speed: Bandwidth,
    val mtu: Int,
    val shapingRate: Bandwidth?,
    val description: String,
    val isEdge: Boolean,
    val edgeName: String?,
    val subscribers: Int = 0,
    val address: String? = null,
    val transitProvider: String? = null,
)

/** Speeds assigned to the two interface ends of one emitted physical link. */
private data class EmittedLinkMember(
    val firstSpeed: Bandwidth,
    val secondSpeed: Bandwidth,
)

/** First link address, 10.0.0.0. */
private const val LINK_ADDRESS_BASE = 0x0A00_0000L

/** Seed of the site sizes when the emitter is not given their own random sequence. */
internal const val DEFAULT_SITE_SEED = 0x5173L

/** Most interfaces per slot; each slot has its own forwarding engine. */
internal const val MAXIMUM_PORTS_PER_SLOT = 48

/** MTU of jumbo-frame links and edge ports. */
internal const val JUMBO_MTU = 9000

/** Single-mode links longer than this run at [LONG_REACH_SPEED] (10GBASE-ER/ZR optics). */
internal val LONG_REACH_LIMIT = 10.kilometers

/** Speed of long single-mode links. */
internal val LONG_REACH_SPEED = 10.gbps

/** Speed of multi-mode fibre (10GBASE-SR over OM4) and twisted-pair (10GBASE-T over Cat6A) links. */
internal val SHORT_REACH_SPEED = 10.gbps

/** Speed of radio-relay and free-space-optics links. */
internal val WIRELESS_SPEED = 1.gbps

private const val LINK_ID_WIDTH = 5
private const val BUNDLE_ID_WIDTH = 5
private const val EDGE_PORT_ID_WIDTH = 2
private const val MINIMUM_SINGLE_MODE_KILOMETERS = 0.05

/** Shortest geographic link: two routers in one rack row. */
private const val MINIMUM_GEOGRAPHIC_KILOMETERS = 0.01

/** Longest in-building link: within twisted pair's reach. */
private const val IN_BUILDING_KILOMETERS = 0.095
private const val MAXIMUM_SINGLE_MODE_KILOMETERS = 40.0
private const val SHAPER_MEAN_FRACTION = 0.5
private const val SHAPER_FRACTION_STANDARD_DEVIATION = 0.15
private const val MINIMUM_SHAPER_FRACTION = 0.25
private const val MAXIMUM_SHAPER_FRACTION = 0.75
private const val EDGE_QOS_QUEUE_SHAPER_FRACTION = 0.10
private const val EDGE_SPEED_ALTERNATIVE_MEAN_INDEX = 1.0
private const val EDGE_SPEED_ALTERNATIVE_INDEX_DEVIATION = 0.8

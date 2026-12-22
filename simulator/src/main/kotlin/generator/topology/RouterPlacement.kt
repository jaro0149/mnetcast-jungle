package sk.open.mnetcast.jungle.simulator.generator.topology

import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.settings.GalaxyLinkSettings
import java.util.Random
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.sin

/** A router's position on a plane, in kilometres. */
internal data class Position(
    val x: Double,
    val y: Double,
) {
    fun distanceTo(other: Position): Double = hypot(x - other.x, y - other.y)
}

/** Where the routers of a plan stand: each router's position and site (building). */
internal data class Placement(
    val positions: Map<RouterId, Position>,
    val sites: Map<RouterId, String>,
) {
    /** `true` if [first] and [second] stand in one site. */
    fun sameSite(
        first: RouterId,
        second: RouterId,
    ): Boolean = sites.getValue(first) == sites.getValue(second)
}

/**
 * Places the routers of a [TopologyPlan] in sites (buildings, points of presence) on a plane, so that link
 * lengths follow from where the routers are and are consistent with each other (a detour is never shorter than
 * the direct way, up to the route factor):
 *
 * - galaxy centres follow a random walk in galaxy order, one step of about [GalaxyLinkSettings.interGalaxyLength]
 *   (spread [GalaxyLinkSettings.lengthStandardDeviation]) each: galaxies next to each other in a cluster chain,
 *   and the ends of neighbouring clusters, are one step apart; shortcuts between farther galaxies are longer;
 * - a galaxy's core routers share one site at the centre; its other routers are grouped, in plan order, into
 *   sites of about [GalaxyLinkSettings.routersPerSite] routers (neighbouring transport or access routers of one
 *   tier, as in a point of presence), scattered around the centre by [GalaxyLinkSettings.intraGalaxyLength];
 * - inside a site the routers are within about [SITE_RADIUS_KILOMETERS] of its point;
 * - bridge and island routers, which belong to no galaxy, each get a site near their already placed neighbours.
 */
internal class RouterPlacement(
    private val plan: TopologyPlan,
    private val random: Random,
    private val links: GalaxyLinkSettings,
) {
    fun place(): Placement {
        val positions = HashMap<RouterId, Position>()
        val sites = HashMap<RouterId, String>()
        val galaxies = plan.routers.filter { galaxyOf(it.id) != null }.groupBy { galaxyOf(it.id)!! }
        var centre = Position(0.0, 0.0)
        galaxies.keys.sorted().forEachIndexed { index, galaxy ->
            if (index > 0) {
                val step =
                    gaussian(links.interGalaxyLength.inKilometers, links.lengthStandardDeviation.inKilometers)
                        .coerceAtLeast(MINIMUM_STEP_KILOMETERS)
                centre = centre.moved(step, random.nextDouble() * 2 * Math.PI)
            }
            val (core, others) = galaxies.getValue(galaxy).partition { it.role == RouterTierRole.CORE }
            var siteNumber = 0

            fun site(
                routers: List<PlannedRouter>,
                point: Position,
            ) {
                siteNumber++
                val name = "$galaxy-site-${siteNumber.toString().padStart(SITE_ID_WIDTH, '0')}"
                routers.forEach { router ->
                    sites[router.id] = name
                    positions[router.id] = point.jittered(SITE_RADIUS_KILOMETERS)
                }
            }
            if (core.isNotEmpty()) site(core, centre)
            var rest = others
            while (rest.isNotEmpty()) {
                // Neighbouring routers of one tier share a site; 1 + Poisson(mean − 1) routers per site.
                val size = 1 + poisson(links.routersPerSite - 1)
                val tier = rest.first().role
                val members = rest.take(size).takeWhile { it.role == tier }
                site(members, centre.jittered(links.intraGalaxyLength.inKilometers))
                rest = rest.drop(members.size)
            }
        }
        // Routers outside galaxies (bridges, islands) are planned as chains: place each next to its placed neighbours.
        val neighbours = HashMap<RouterId, MutableList<RouterId>>()
        plan.links.forEach { link ->
            neighbours.getOrPut(link.firstRouter, ::mutableListOf) += link.secondRouter
            neighbours.getOrPut(link.secondRouter, ::mutableListOf) += link.firstRouter
        }
        var pending = plan.routers.map { it.id }.filter { it !in positions }
        while (pending.isNotEmpty()) {
            val placeable = pending.filter { id -> neighbours[id].orEmpty().any { it in positions } }
            val next = placeable.ifEmpty { listOf(pending.first()) }
            next.forEach { id ->
                val placed = neighbours[id].orEmpty().mapNotNull { positions[it] }
                val anchor = if (placed.isEmpty()) centre else Position(placed.map { it.x }.average(), placed.map { it.y }.average())
                val step =
                    gaussian(links.interGalaxyLength.inKilometers / 2, links.lengthStandardDeviation.inKilometers / 2)
                        .coerceAtLeast(MINIMUM_STEP_KILOMETERS)
                positions[id] = anchor.moved(step, random.nextDouble() * 2 * Math.PI)
                sites[id] = "$id-site"
            }
            pending = pending - next.toSet()
        }
        return Placement(positions, sites)
    }

    private fun Position.jittered(spread: Double) = Position(x + random.nextGaussian() * spread, y + random.nextGaussian() * spread)

    /** Knuth's Poisson sampler; the means here are small. */
    private fun poisson(mean: Double): Int {
        if (mean <= 0.0) return 0
        val limit = exp(-mean)
        var count = 0
        var product = random.nextDouble()
        while (product > limit) {
            count++
            product *= random.nextDouble()
        }
        return count
    }

    private fun Position.moved(
        distance: Double,
        angle: Double,
    ) = Position(x + distance * cos(angle), y + distance * sin(angle))

    private fun gaussian(
        mean: Double,
        deviation: Double,
    ) = mean + random.nextGaussian() * deviation

    private fun galaxyOf(id: RouterId): String? = id.takeIf { it.startsWith("g") }?.substringBefore('-')
}

/** Spread of the routers of one site around its point: a building, tens of metres. */
internal const val SITE_RADIUS_KILOMETERS = 0.02

/** Digits of the site number in a site name, e.g. `g001-site-03`. */
private const val SITE_ID_WIDTH = 2

/** Shortest step between galaxy centres or towards a bridge or island router. */
private const val MINIMUM_STEP_KILOMETERS = 0.5

package sk.open.topology.generator.topology

import sk.open.topology.model.RouterId
import java.util.Random
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

/** A router's position on a plane, in kilometres. */
internal data class Position(
    val x: Double,
    val y: Double,
) {
    fun distanceTo(other: Position): Double = hypot(x - other.x, y - other.y)
}

/**
 * Places the routers of a [TopologyPlan] on a plane, so that link lengths follow from where the routers are
 * and are consistent with each other (a detour is never shorter than the direct way, up to the route factor):
 *
 * - galaxy centres follow a random walk in galaxy order, one step of about [GalaxyLinkSettings.interGalaxyLength]
 *   (spread [GalaxyLinkSettings.lengthStandardDeviation]) each: galaxies next to each other in a cluster chain,
 *   and the ends of neighbouring clusters, are one step apart; shortcuts between farther galaxies are longer;
 * - a galaxy's core routers share one site (a point of presence), within [CORE_SITE_RADIUS_KILOMETERS] of the
 *   centre; its other routers are scattered around the centre by [GalaxyLinkSettings.intraGalaxyLength];
 * - bridge and island routers, which belong to no galaxy, are placed near their already placed neighbours.
 */
internal class RouterPlacement(
    private val plan: TopologyPlan,
    private val random: Random,
    private val links: GalaxyLinkSettings,
) {
    fun place(): Map<RouterId, Position> {
        val positions = HashMap<RouterId, Position>()
        val galaxies = plan.routers.filter { galaxyOf(it.id) != null }.groupBy { galaxyOf(it.id)!! }
        var centre = Position(0.0, 0.0)
        galaxies.keys.sorted().forEachIndexed { index, galaxy ->
            if (index > 0) {
                val step =
                    gaussian(links.interGalaxyLength.inKilometers, links.lengthStandardDeviation.inKilometers)
                        .coerceAtLeast(MINIMUM_STEP_KILOMETERS)
                centre = centre.moved(step, random.nextDouble() * 2 * Math.PI)
            }
            galaxies.getValue(galaxy).forEach { router ->
                val spread = if (router.role == RouterTierRole.CORE) CORE_SITE_RADIUS_KILOMETERS else links.intraGalaxyLength.inKilometers
                positions[router.id] = Position(centre.x + random.nextGaussian() * spread, centre.y + random.nextGaussian() * spread)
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
            }
            pending = pending - next.toSet()
        }
        return positions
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

/** Core routers of a galaxy share a site: their distance from the galaxy centre has this spread. */
internal const val CORE_SITE_RADIUS_KILOMETERS = 0.05

/** Shortest step between galaxy centres or towards a bridge or island router. */
private const val MINIMUM_STEP_KILOMETERS = 0.5

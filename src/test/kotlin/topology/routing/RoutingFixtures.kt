package sk.open.topology.routing

import sk.open.topology.builder.topology
import sk.open.topology.model.InterfaceRef
import sk.open.topology.model.Topology

/**
 * One link of a test network: `from:to-<to>` <-> `to:to-<from>`, with id `from-to`.
 *
 * @property metric cost from [from] to [to]; `null` = automatic.
 * @property reverseMetric cost from [to] to [from]; `null` = [metric].
 */
internal data class TestLink(
    val from: String,
    val to: String,
    val metric: Int? = null,
    val reverseMetric: Int? = null,
)

/**
 * Builds a test network of 10G routers. Every router gets [edgePorts] edge ports `edge0`, `edge1`, ... and
 * one port `to-<peer>` per link. Routers in [rendezvousPoints] are rendezvous point candidates.
 */
internal fun network(
    vararg links: TestLink,
    edgePorts: Int = 2,
    extraRouters: List<String> = emptyList(),
    rendezvousPoints: Set<String> = emptySet(),
): Topology {
    val routers = (links.flatMap { listOf(it.from, it.to) } + extraRouters).distinct()
    return topology("test") {
        routers.forEach { id ->
            router(id) {
                rendezvousPointCandidate = id in rendezvousPoints
                slot(0) {
                    repeat(edgePorts) { port(name = "edge$it") }
                    links.filter { it.from == id }.forEach { port(name = "to-${it.to}") }
                    links.filter { it.to == id }.forEach { port(name = "to-${it.from}") }
                }
            }
        }
        links.forEach { l ->
            link("${l.from}:to-${l.to}", "${l.to}:to-${l.from}") {
                id = "${l.from}-${l.to}"
                metric = l.metric
                reverseMetric = l.reverseMetric
            }
        }
    }
}

/** Shorthand for an edge port reference. */
internal fun edge(
    router: String,
    index: Int = 0,
) = InterfaceRef(router, "edge$index")

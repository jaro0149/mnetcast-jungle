package sk.open.mnetcast.jungle.simulator.generator.topology

import sk.open.mnetcast.jungle.simulator.model.RouterId

/** Planned routers and links passed from [GalaxyPlanner] to [TopologyEmitter]. */
internal data class TopologyPlan(
    /** Planned routers in their emission order. */
    val routers: List<PlannedRouter>,
    /** Logical links in their emission order. */
    val links: List<PlannedLink>,
)

/** A router selected by the planner, before its topology interfaces are emitted. */
internal data class PlannedRouter(
    /** Stable router identifier used in the generated topology. */
    val id: RouterId,
    /** Hierarchical function of this router. */
    val role: RouterTierRole,
    /** Number of unconnected endpoint-facing interfaces to emit on this router. */
    val edgePortCount: Int = 0,
)

/** One logical router connection, before physical links or bundle members are emitted. */
internal data class PlannedLink(
    /** Identifier of the first endpoint. */
    val firstRouter: RouterId,
    /** Identifier of the second endpoint. */
    val secondRouter: RouterId,
    /** Network layer where this connection belongs. */
    val region: LinkRegion,
)

/** Router categories with stable serialized name fragments and model names. */
internal enum class RouterTierRole(
    /** Stable lowercase text used in router identifiers. */
    val label: String,
    /** Hardware model assigned when the router receives a hardware override. */
    val hardwareModel: String,
) {
    /** Core-layer router. */
    CORE("core", "core-router"),

    /** Transport-layer router. */
    TRANSPORT("transport", "transport-router"),

    /** Access-layer router. */
    ACCESS("access", "access-router"),

    /** Intermediary router used to bridge galaxies or clusters. */
    BRIDGE("bridge", "bridge-router"),

    /** Router used in an occasional island chain. */
    ISLAND("island", "island-router"),
}

/** Region of the topology in which a planned logical link is placed. */
internal enum class LinkRegion(
    /** Stable label included in generated bundle identifiers. */
    val bundleLabel: String,
) {
    /** Link within one galaxy. */
    INTRA_GALAXY("intra-galaxy"),

    /** Link between galaxies belonging to the same cluster. */
    INTER_GALAXY("inter-galaxy"),

    /** Link between adjacent clusters. */
    INTER_CLUSTER("inter-cluster"),

    /** Link that forms or attaches an island chain. */
    ISLAND("island"),
}

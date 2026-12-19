package sk.open.topology.generator.state

import sk.open.topology.model.InterfaceRef
import sk.open.topology.runtime.MulticastForwardingEntry

/**
 * Topology-bounded forwarding state for one generated stream.
 *
 * @property source the unconnected interface behind which the stream source is placed.
 * @property receivers distinct unconnected receiver-facing interfaces.
 * @property forwarding one entry for each router traversed by the multicast tree.
 */
internal data class MulticastTreePlan(
    val source: InterfaceRef,
    val receivers: List<InterfaceRef>,
    val forwarding: List<MulticastForwardingEntry>,
)

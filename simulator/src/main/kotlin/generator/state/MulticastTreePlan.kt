package sk.open.mnetcast.jungle.simulator.generator.state

import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.runtime.MulticastControlState
import sk.open.mnetcast.jungle.simulator.runtime.MulticastForwardingEntry

/**
 * Topology-bounded forwarding state for one generated stream.
 *
 * @property source the unconnected interface behind which the stream source is placed.
 * @property receivers distinct unconnected receiver-facing interfaces.
 * @property forwarding one entry for each router traversed by the multicast tree.
 * @property rendezvousPoint root of the shared tree the forwarding follows; `null` for a shortest-path tree.
 * @property controlState shared-tree state without forwarding ([sk.open.mnetcast.jungle.simulator.routing.MulticastTree.controlState]).
 */
internal data class MulticastTreePlan(
    val source: InterfaceRef,
    val receivers: List<InterfaceRef>,
    val forwarding: List<MulticastForwardingEntry>,
    val rendezvousPoint: RouterId? = null,
    val controlState: List<MulticastControlState> = emptyList(),
)

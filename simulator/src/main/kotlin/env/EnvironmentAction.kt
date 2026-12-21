package sk.open.mnetcast.jungle.simulator.env

import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.runtime.RpfOverride
import sk.open.mnetcast.jungle.simulator.units.Bandwidth

/**
 * One move of an agent: a lever of [MulticastControlPlane] with its arguments. [applyTo] carries it out.
 *
 * Stream actions change one stream's tree (its [sk.open.mnetcast.jungle.simulator.runtime.MulticastIntent]); router actions change
 * the routers' configuration ([sk.open.mnetcast.jungle.simulator.runtime.MulticastPolicy]) and every tree it affects. Receivers
 * joining and leaving are not actions: they are what the network's users do.
 */
sealed interface EnvironmentAction {
    /** The state after this action, carried out by [control]. */
    fun applyTo(
        state: NetworkState,
        control: MulticastControlPlane,
    ): NetworkState

    /** Leave the network as it is. */
    data object NoOp : EnvironmentAction {
        override fun applyTo(
            state: NetworkState,
            control: MulticastControlPlane,
        ) = state
    }

    /** An action on one stream. */
    sealed interface StreamAction : EnvironmentAction {
        val streamId: String
    }

    /** An action on one router's configuration. */
    sealed interface RouterAction : EnvironmentAction {
        val router: RouterId
    }

    /** [MulticastControlPlane.moveRendezvousPoint]: the stream on the shared tree through [rendezvousPoint]. */
    data class MoveRendezvousPoint(
        override val streamId: String,
        val rendezvousPoint: RouterId,
    ) : StreamAction {
        override fun applyTo(
            state: NetworkState,
            control: MulticastControlPlane,
        ) = control.moveRendezvousPoint(state, streamId, rendezvousPoint)
    }

    /** [MulticastControlPlane.useSourceTree]: the stream on its shortest-path tree. */
    data class UseSourceTree(
        override val streamId: String,
    ) : StreamAction {
        override fun applyTo(
            state: NetworkState,
            control: MulticastControlPlane,
        ) = control.useSourceTree(state, streamId)
    }

    /** [MulticastControlPlane.setBidirectional]: the stream's shared tree bidirectional ([enabled]) or not. */
    data class SetBidirectional(
        override val streamId: String,
        val enabled: Boolean,
    ) : StreamAction {
        override fun applyTo(
            state: NetworkState,
            control: MulticastControlPlane,
        ) = control.setBidirectional(state, streamId, enabled)
    }

    /** [MulticastControlPlane.setMofrr]: MoFRR on [router] on or off ([enabled]). */
    data class SetMofrr(
        override val router: RouterId,
        val enabled: Boolean,
    ) : RouterAction {
        override fun applyTo(
            state: NetworkState,
            control: MulticastControlPlane,
        ) = control.setMofrr(state, router, enabled)
    }

    /** [MulticastControlPlane.setSptThreshold]: [router]'s SPT switchover threshold; `null` = never switch. */
    data class SetSptThreshold(
        override val router: RouterId,
        val threshold: Bandwidth?,
    ) : RouterAction {
        override fun applyTo(
            state: NetworkState,
            control: MulticastControlPlane,
        ) = control.setSptThreshold(state, router, threshold)
    }

    /** [MulticastControlPlane.setRpfOverride]: the static RPF route [override]. */
    data class SetRpfOverride(
        val override: RpfOverride,
    ) : RouterAction {
        override val router: RouterId get() = override.router

        override fun applyTo(
            state: NetworkState,
            control: MulticastControlPlane,
        ) = control.setRpfOverride(state, override)
    }

    /** [MulticastControlPlane.removeRpfOverride]: [router]'s static RPF route towards [upstream] removed. */
    data class RemoveRpfOverride(
        override val router: RouterId,
        val upstream: RouterId,
    ) : RouterAction {
        override fun applyTo(
            state: NetworkState,
            control: MulticastControlPlane,
        ) = control.removeRpfOverride(state, router, upstream)
    }
}

package sk.open.mnetcast.jungle.simulator.env

import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.runtime.MulticastControlState
import sk.open.mnetcast.jungle.simulator.runtime.MulticastForwardingEntry
import sk.open.mnetcast.jungle.simulator.runtime.MulticastPolicy
import sk.open.mnetcast.jungle.simulator.runtime.MulticastStream
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState

/**
 * What an action changed in the routers: the reconfiguration cost of going from one [NetworkState] to another (the
 * ζ term of the reward, section 8 of the gap analysis). Counts PIM state, not traffic: a router whose forwarding
 * entry for a stream changed (other incoming, outgoing or standby interface, or other kind), appeared or went away
 * had to process joins or prunes; a router whose configuration ([MulticastPolicy]) changed was configured.
 *
 * Background re-routing is not counted: unicast follows the routes on its own.
 *
 * @property changedStreams ids of the streams whose forwarding or control state differs, or that exist in only one
 * of the states.
 * @property routers routers with any change: forwarding entries, control state, or configuration.
 * @property addedEntries forwarding entries in the new state on routers that had none for the stream.
 * @property removedEntries forwarding entries of the old state on routers that have none for the stream now.
 * @property modifiedEntries forwarding entries present in both but different.
 * @property controlStateChanges control state entries ([MulticastStream.controlState]: (*,G) joins kept in place,
 * (S,G,rpt) prunes) added, removed or changed.
 * @property configuredRouters routers whose static RPF routes, SPT threshold or MoFRR setting changed.
 */
data class Reconfiguration(
    val changedStreams: Set<String>,
    val routers: Set<RouterId>,
    val addedEntries: Int,
    val removedEntries: Int,
    val modifiedEntries: Int,
    val controlStateChanges: Int,
    val configuredRouters: Set<RouterId>,
) {
    /** Forwarding entries added, removed or modified. */
    val changedEntries: Int get() = addedEntries + removedEntries + modifiedEntries

    /** `true` if no router changed. */
    val isEmpty: Boolean get() = routers.isEmpty()

    companion object {
        /** Nothing changed. */
        val NONE = Reconfiguration(emptySet(), emptySet(), 0, 0, 0, 0, emptySet())

        /**
         * What changes in the routers going from [before] to [after]. Streams are matched by id; streams that are
         * the same object in both are skipped without comparing them, so diffing the result of a single action
         * ([NetworkState.withStream]) costs little.
         *
         * Example:
         * ```
         * val moved = control.moveRendezvousPoint(state, "tv-1", "core-2")
         * Reconfiguration.between(state, moved).routers.size   // routers that re-joined or pruned
         * ```
         */
        fun between(
            before: NetworkState,
            after: NetworkState,
        ): Reconfiguration {
            val diff = Diff()
            val old = before.streams.associateBy { it.id }
            val seen = HashSet<String>()
            after.streams.forEach { stream ->
                seen += stream.id
                val previous = old[stream.id]
                if (previous !== stream) diff.streams(stream.id, previous, stream)
            }
            before.streams.filterNot { it.id in seen }.forEach { diff.streams(it.id, it, null) }
            val configured = configuredRouters(before.multicastPolicy, after.multicastPolicy)
            return Reconfiguration(
                changedStreams = diff.changedStreams,
                routers = diff.routers + configured,
                addedEntries = diff.added,
                removedEntries = diff.removed,
                modifiedEntries = diff.modified,
                controlStateChanges = diff.controlStateChanges,
                configuredRouters = configured,
            )
        }

        /** Routers whose configuration differs between policies [a] and [b]. */
        private fun configuredRouters(
            a: MulticastPolicy,
            b: MulticastPolicy,
        ): Set<RouterId> {
            if (a == b) return emptySet()
            val routers = HashSet<RouterId>()
            (a.rpfOverrides.toSet() xor b.rpfOverrides.toSet()).mapTo(routers) { it.router }
            (a.sptThresholds.keys + b.sptThresholds.keys).filterTo(routers) { a.sptThresholds[it] != b.sptThresholds[it] }
            routers += a.mofrr xor b.mofrr
            return routers
        }

        private infix fun <T> Set<T>.xor(other: Set<T>): Set<T> = (this - other) + (other - this)
    }

    /** Accumulates the differences of stream pairs. */
    private class Diff {
        val changedStreams = LinkedHashSet<String>()
        val routers = LinkedHashSet<RouterId>()
        var added = 0
        var removed = 0
        var modified = 0
        var controlStateChanges = 0

        fun streams(
            id: String,
            before: MulticastStream?,
            after: MulticastStream?,
        ) {
            val forwarding = entries(before?.forwarding.orEmpty(), after?.forwarding.orEmpty())
            val control = controlState(before?.controlState.orEmpty(), after?.controlState.orEmpty())
            if (forwarding || control) changedStreams += id
        }

        private fun entries(
            before: List<MulticastForwardingEntry>,
            after: List<MulticastForwardingEntry>,
        ): Boolean {
            if (before == after) return false
            val old = before.associateBy { it.routerId }
            val new = after.associateBy { it.routerId }
            var changed = false
            new.forEach { (router, entry) ->
                val previous = old[router]
                when {
                    previous == null -> added++
                    previous != entry -> modified++
                    else -> return@forEach
                }
                routers += router
                changed = true
            }
            old.keys.filterNot(new::containsKey).forEach {
                removed++
                routers += it
                changed = true
            }
            return changed
        }

        private fun controlState(
            before: List<MulticastControlState>,
            after: List<MulticastControlState>,
        ): Boolean {
            if (before == after) return false
            val old = before.toSet()
            val new = after.toSet()
            val differing = (old - new) + (new - old)
            // A changed entry (same router and kind, other interfaces) counts once.
            controlStateChanges += differing.map { it.routerId to it.kind }.toSet().size
            differing.mapTo(routers) { it.routerId }
            return differing.isNotEmpty()
        }
    }
}

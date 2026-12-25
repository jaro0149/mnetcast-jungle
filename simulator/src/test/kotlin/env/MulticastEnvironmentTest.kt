package sk.open.mnetcast.jungle.simulator.env

import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.MoveRendezvousPoint
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.SetMofrr
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.SetSptThreshold
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.StreamAction
import sk.open.mnetcast.jungle.simulator.generator.state.NetworkStateGenerator
import sk.open.mnetcast.jungle.simulator.generator.topology.GalaxyTopologyGenerator
import sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane
import sk.open.mnetcast.jungle.simulator.routing.Routing
import sk.open.mnetcast.jungle.simulator.runtime.MulticastPolicy
import sk.open.mnetcast.jungle.simulator.settings.ApplicationSettings
import sk.open.mnetcast.jungle.simulator.settings.EcmpTieBreak
import sk.open.mnetcast.jungle.simulator.settings.RewardWeights
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertSame
import kotlin.test.assertTrue

class MulticastEnvironmentTest {
    private val topology = GalaxyTopologyGenerator(clusterCount = 2, meanGalaxySize = 8.0, meanClusterSize = 2.0, seed = 21L).generate()
    private val initial =
        NetworkStateGenerator(
            topology,
            meanInterfaceLoad = 0.4,
            streamCount = 30,
            meanStreamBandwidth = 20.mbps,
            meanSubscribersPerStream = 5.0,
            meanReplicationPointsPerStream = 2.0,
            seed = 22L,
        ).generate()

    @Test
    fun `observations have one row per router, link direction and stream, all finite`() {
        val env = MulticastEnvironment(topology, initial)
        val o = env.observe(initial)
        assertEquals(topology.routers.size, o.routers.rows)
        assertEquals(2 * topology.links.size, o.links.rows)
        assertEquals(initial.streams.size, o.streams.rows)
        assertEquals(1, o.global.rows)
        assertEquals(ObservationEncoder.ROUTER_FEATURES, o.routers.names)
        listOf(o.routers, o.links, o.streams, o.global).forEach { table ->
            assertTrue(table.values.all { it.isFinite() }, "finite features in ${table.names}")
        }
        assertEquals(4 * topology.links.size, o.linkEnds.size)
        val first = topology.links.first()
        assertEquals(topology.routers.indexOfFirst { it.id == first.a.routerId }, o.linkEnds[0])
        assertEquals(topology.routers.indexOfFirst { it.id == first.b.routerId }, o.linkEnds[1])
        assertEquals(o.linkEnds[0], o.linkEnds[3])
        assertEquals(initial.streams.sumOf { it.forwarding.size } * 2, o.treeEntries.size)
        assertEquals(o.treeEntries.size / 2, o.treeFanOut.size)
        initial.streams.forEachIndexed { i, s ->
            val rp = s.intent?.rendezvousPoint
            assertEquals(rp?.let { id -> topology.routers.indexOfFirst { it.id == id } } ?: -1, o.streamRendezvousPoints[i])
            assertEquals(if (rp != null) 1f else 0f, o.streams[i, "shared_tree"])
        }
        val summary = env.metrics(initial).summary
        assertEquals(summary.viewerLossRate.toFloat(), o.global[0, "viewer_loss_rate"])
        assertEquals(
            1.0f,
            o.routers
                .row(0)
                .size
                .toFloat() / ObservationEncoder.ROUTER_FEATURES.size,
        )
    }

    @Test
    fun `an environment from settings uses the routing the state was generated with`() {
        val settings = ApplicationSettings()
        val routing = Routing(topology, tieBreak = settings.environment.routingTieBreak)
        val state = NetworkStateGenerator(topology, 0.4, 30, 20.mbps, 5.0, 2.0, seed = 22L, routing = routing).generate()
        val prepared = assertNotNull(routing.preparedMatrix)
        val env = MulticastEnvironment(topology, state, settings, routing = routing)
        assertSame(routing, env.control.routing)

        val mask = env.mask(state)
        val move =
            env.actionSpace.actions.indices
                .first { mask[it] && env.actionSpace[it] is MoveRendezvousPoint }
        val transition = env.apply(state, move)
        assertSame(prepared, routing.preparedMatrix, "an action does not prepare the background matrix again")
        assertEquals(MulticastEnvironment(topology, initial, settings).apply(initial, move).after, transition.after)
    }

    @Test
    fun `an environment from settings refuses a routing that does not fit`() {
        val other = GalaxyTopologyGenerator(clusterCount = 1, meanGalaxySize = 8.0, meanClusterSize = 1.0, seed = 21L).generate()
        listOf(Routing(other), Routing(topology, tieBreak = EcmpTieBreak.FLOW_HASH)).forEach { routing ->
            assertFailsWith<IllegalArgumentException> {
                MulticastEnvironment(topology, initial, ApplicationSettings(), routing = routing)
            }
        }
    }

    @Test
    fun `an action leads to the next state, its reconfiguration and its reward`() {
        val env = MulticastEnvironment(topology, initial)
        val mask = env.mask(initial)
        assertEquals(env.actionSpace.size, mask.size)
        assertTrue(mask[0], "no-op is always allowed")
        val index =
            env.actionSpace.actions.indices
                .first { mask[it] && env.actionSpace[it] is MoveRendezvousPoint }
        val action = env.actionSpace[index] as MoveRendezvousPoint

        val t = env.apply(initial, index)
        assertSame(initial, t.before)
        assertEquals(
            action.rendezvousPoint,
            t.after
                .stream(action.streamId)
                .intent!!
                .rendezvousPoint,
        )
        assertEquals(setOf(action.streamId), t.reconfiguration.changedStreams)
        assertEquals(RewardWeights().reconfiguration * t.reconfiguration.routers.size, t.reward.reconfiguration, 1e-12)
        assertTrue(t.reward.total.isFinite() && t.reward.total <= 0.0)
        assertSame(t.metrics, env.metrics(t.after), "observing the new state reuses its evaluation")
        assertEquals(
            env.encoder
                .encode(t.metrics)
                .global.values
                .toList(),
            env
                .observe(t.after)
                .global.values
                .toList(),
        )

        val noOp = env.apply(initial, 0)
        assertSame(initial, noOp.after)
        assertTrue(noOp.reconfiguration.isEmpty)
        assertEquals(env.rewardOf(initial), noOp.reward)
    }

    @Test
    fun `with lookahead, allowed stream actions never lose receivers`() {
        val control = MulticastControlPlane(Routing(topology))
        val env = MulticastEnvironment(topology, initial, control, masker = ActionMasker(control, lookahead = true))
        val mask = env.mask(initial)
        val plain = ActionMasker(control).mask(initial, env.actionSpace)
        mask.indices.forEach { assertTrue(!mask[it] || plain[it], "lookahead only masks more") }
        val allowed =
            env.actionSpace.actions.indices
                .filter { mask[it] && env.actionSpace[it] is StreamAction }
                .take(15)
        assertTrue(allowed.isNotEmpty())
        allowed.forEach { i ->
            val action = env.actionSpace[i] as StreamAction
            val before = initial.stream(action.streamId).unreachedReceivers(topology).size
            val after =
                action
                    .applyTo(initial, control)
                    .stream(action.streamId)
                    .unreachedReceivers(topology)
                    .size
            assertTrue(after <= before, "$action")
        }
        // MoFRR on a router without multicast state changes nothing, and is masked.
        topology.routers.firstOrNull { initial.streamsWithStateAt(it.id).isEmpty() }?.let { idle ->
            assertEquals(MaskReason.NO_EFFECT, env.masker.reason(initial, SetMofrr(idle.id, true)))
        }
    }

    @Test
    fun `the MoFRR and SPT lookahead rebuilds every stream the setting changes`() {
        val control = MulticastControlPlane(Routing(topology))
        val routers = topology.routers.map { it.id }
        // Some routers already protect and switch, so that turning both off is checked too.
        val policy =
            MulticastPolicy(
                mofrr = routers.filterIndexed { i, _ -> i % 3 == 0 }.toSet(),
                sptThresholds = routers.filterIndexed { i, _ -> i % 4 == 0 }.associateWith { Bandwidth.ZERO },
            )
        val state = control.applyPolicy(control.rebuildAll(initial), policy)
        assertTrue(Reconfiguration.between(state, control.applyPolicy(state, policy)).isEmpty, "the state is converged")
        val masker = ActionMasker(control, lookahead = true)
        val actions =
            ActionSpace(
                routers.flatMap { r ->
                    listOf(
                        SetMofrr(r, true),
                        SetMofrr(r, false),
                        SetSptThreshold(r, Bandwidth.ZERO),
                        SetSptThreshold(r, 15.mbps),
                        SetSptThreshold(r, null),
                    )
                },
            )
        var effective = 0
        actions.actions.forEach { action ->
            val reason = masker.reason(state, action)
            if (reason == MaskReason.NO_CHANGE) return@forEach
            val changed = Reconfiguration.between(state, action.applyTo(state, control)).changedStreams
            if (changed.isEmpty()) {
                assertEquals(MaskReason.NO_EFFECT, reason, "$action changes no tree")
            } else {
                effective++
                assertTrue(reason != MaskReason.NO_EFFECT, "$action changes $changed")
            }
        }
        assertTrue(effective > 0)

        // MoFRR's lookahead builds the standby paths on the primary tree: the same tree as a full rebuild.
        val primaryPolicy = policy.copy(mofrr = emptySet())
        state.streams.filter { it.intent != null }.forEach { stream ->
            val primary = control.treeOf(stream, primaryPolicy)
            listOf(policy, policy.withMofrr(routers[1], true), policy.withMofrr(routers[0], false)).forEach { p ->
                assertEquals(control.rebuild(stream, p), control.protect(stream, primary, p), stream.id)
            }
        }
    }
}

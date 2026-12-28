package sk.open.mnetcast.jungle.simulator.env

import sk.open.mnetcast.jungle.simulator.builder.networkState
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.MoveRendezvousPoint
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.NoOp
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.RemoveRpfOverride
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.SetBidirectional
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.SetMofrr
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.SetRpfOverride
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.SetSptThreshold
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction.UseSourceTree
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane
import sk.open.mnetcast.jungle.simulator.routing.Routing
import sk.open.mnetcast.jungle.simulator.routing.TestLink
import sk.open.mnetcast.jungle.simulator.routing.edge
import sk.open.mnetcast.jungle.simulator.routing.network
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.runtime.RpfOverride
import sk.open.mnetcast.jungle.simulator.settings.ActionSpaceSettings
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.mbps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

class ActionMaskerTest {
    private val topo =
        network(
            TestLink("s", "x", metric = 1),
            TestLink("x", "a", metric = 1),
            TestLink("x", "b", metric = 1),
            TestLink("s", "rp", metric = 5),
            TestLink("rp", "a", metric = 5),
            TestLink("rp", "b", metric = 5),
            rendezvousPoints = setOf("rp", "x"),
        )
    private val control = MulticastControlPlane(Routing(topo))

    private fun state(topology: Topology = topo): NetworkState =
        networkState(topology) {
            stream("tv") {
                group = "232.1.1.1"
                bandwidth = 10.mbps
                sourcePort = edge("s")
                receivers(edge("a"), edge("b"))
            }
            stream("radio") {
                group = "232.1.1.2"
                bandwidth = 1.mbps
                forward("s", "edge1", "to-x")
                forward("x", "to-s", "to-a")
                forward("a", "to-x", "edge1")
            }
        }

    @Test
    fun `the action space numbers every lever`() {
        val space = ActionSpace.of(topo, state())
        assertEquals(NoOp, space[0])
        assertEquals(UseSourceTree("tv"), space[1])
        assertEquals(MoveRendezvousPoint("tv", topo.rendezvousPointCandidates.first()), space[2])
        listOf(
            SetBidirectional("radio", true),
            SetMofrr("rp", true),
            SetSptThreshold("a", Bandwidth.ZERO),
            SetSptThreshold("a", null),
            RemoveRpfOverride("b", "s"),
            SetRpfOverride(RpfOverride("b", "s", "rp")),
            SetRpfOverride(RpfOverride("a", "x", "rp")),
        ).forEach { assertTrue(space.indexOf(it) >= 0, "$it is in the space") }
        assertEquals(-1, space.indexOf(MoveRendezvousPoint("tv", "a")), "a is no RP candidate")
        assertEquals(-1, space.indexOf(SetRpfOverride(RpfOverride("a", "s", "b"))), "a and b are not adjacent")
        space.actions.forEachIndexed { i, action -> assertEquals(i, space.indexOf(action)) }

        val small =
            ActionSpace
                .of(
                    topo,
                    state(),
                    ActionSpaceSettings(
                        noOp = false,
                        bidirectional = false,
                        mofrr = false,
                        sptThresholds = emptyList(),
                        rpfOverrides = false,
                    ),
                )
        assertEquals(2 * (1 + topo.rendezvousPointCandidates.size), small.size)
    }

    @Test
    fun `actions that change nothing or cannot work are masked`() {
        val state = state()
        val masker = ActionMasker(control)
        assertNull(masker.reason(state, NoOp))
        assertEquals(MaskReason.NO_CHANGE, masker.reason(state, UseSourceTree("tv")))
        assertNull(masker.reason(state, MoveRendezvousPoint("tv", "rp")))
        assertEquals(MaskReason.NOT_A_CANDIDATE, masker.reason(state, MoveRendezvousPoint("tv", "a")))
        assertEquals(MaskReason.NO_RENDEZVOUS_POINT, masker.reason(state, SetBidirectional("tv", true)))
        assertEquals(MaskReason.NO_CHANGE, masker.reason(state, SetBidirectional("tv", false)))
        assertEquals(MaskReason.NO_INTENT, masker.reason(state, MoveRendezvousPoint("radio", "rp")))
        assertEquals(MaskReason.UNKNOWN_STREAM, masker.reason(state, UseSourceTree("nope")))

        val shared = control.moveRendezvousPoint(state, "tv", "rp")
        assertNull(masker.reason(shared, UseSourceTree("tv")))
        assertNull(masker.reason(shared, SetBidirectional("tv", true)))
        assertEquals(MaskReason.NO_CHANGE, masker.reason(shared, MoveRendezvousPoint("tv", "rp")))

        assertNull(masker.reason(state, SetMofrr("a", true)))
        assertEquals(MaskReason.NO_CHANGE, masker.reason(state, SetMofrr("a", false)))
        assertEquals(MaskReason.NO_CHANGE, masker.reason(state, SetSptThreshold("a", null)))
        assertNull(masker.reason(state, SetSptThreshold("a", Bandwidth.ZERO)))
        assertEquals(MaskReason.UNKNOWN_ROUTER, masker.reason(state, SetMofrr("nope", true)))

        assertNull(masker.reason(state, SetRpfOverride(RpfOverride("a", "s", "rp"))))
        assertEquals(MaskReason.NO_WORKING_LINK, masker.reason(state, SetRpfOverride(RpfOverride("a", "s", "b"))))
        assertEquals(MaskReason.NO_CHANGE, masker.reason(state, RemoveRpfOverride("a", "s")))
        val overridden = control.setRpfOverride(state, RpfOverride("a", "s", "rp"))
        assertEquals(MaskReason.NO_CHANGE, masker.reason(overridden, SetRpfOverride(RpfOverride("a", "s", "rp"))))
        assertNull(masker.reason(overridden, RemoveRpfOverride("a", "s")))

        val space = ActionSpace.of(topo, state)
        val mask = masker.mask(state, space)
        space.actions.forEachIndexed { i, action -> assertEquals(masker.reason(state, action) == null, mask[i], "$action") }
    }

    @Test
    fun `failures mask the failed routers and the links down`() {
        val state = state()
        val failed = MulticastControlPlane(Routing(topo, failedRouters = setOf("rp")))
        val masker = ActionMasker(failed)
        assertEquals(MaskReason.ROUTER_FAILED, masker.reason(state, MoveRendezvousPoint("tv", "rp")))
        assertEquals(MaskReason.ROUTER_FAILED, masker.reason(state, SetMofrr("rp", true)))
        assertEquals(MaskReason.ROUTER_FAILED, masker.reason(state, SetRpfOverride(RpfOverride("a", "s", "rp"))))
        val linkDown = ActionMasker(MulticastControlPlane(Routing(topo, failedLinks = setOf("rp-a"))))
        assertEquals(MaskReason.NO_WORKING_LINK, linkDown.reason(state, SetRpfOverride(RpfOverride("a", "s", "rp"))))
    }

    @Test
    fun `lookahead masks RPF loops, idle levers and overflowing state tables`() {
        val state = state()
        val plain = ActionMasker(control)
        val ahead = ActionMasker(control, lookahead = true)

        // x looks for s through a, and a through x: an RPF loop that cuts both receivers off.
        val loop = SetRpfOverride(RpfOverride("x", "s", "a"))
        assertNull(plain.reason(state, loop))
        assertEquals(MaskReason.RECEIVERS_LOST, ahead.reason(state, loop))
        assertTrue(
            loop
                .applyTo(state, control)
                .stream("tv")
                .unreachedReceivers(topo)
                .isNotEmpty(),
        )

        // rp holds no state, so MoFRR there changes nothing; on a it adds a standby path.
        assertEquals(MaskReason.NO_EFFECT, ahead.reason(state, SetMofrr("rp", true)))
        assertNull(ahead.reason(state, SetMofrr("a", true)))
        assertNull(ahead.reason(state, MoveRendezvousPoint("tv", "rp")))

        // rp holds one route at most: as RP it needs the group's (*,G) and the source's (S,G).
        val limited =
            topo.copy(
                routers =
                    topo.routers.map { r ->
                        if (r.id !=
                            "rp"
                        ) {
                            r
                        } else {
                            r.copy(hardware = r.hardware.copy(replication = r.hardware.replication.copy(maxRoutes = 1)))
                        }
                    },
            )
        val limitedControl = MulticastControlPlane(Routing(limited))
        assertEquals(
            MaskReason.STATE_TABLE_OVERFLOW,
            ActionMasker(limitedControl, lookahead = true).reason(state(limited), MoveRendezvousPoint("tv", "rp")),
        )
        assertNull(ActionMasker(limitedControl).reason(state(limited), MoveRendezvousPoint("tv", "rp")))
    }

    @Test
    fun `overrides behind loss are offered only where they can relieve an overloaded link`() {
        // Both streams reach b over the slow link from x; the way over y has room. c is a dead end behind b.
        val slow =
            network(
                TestLink("s", "x", metric = 1),
                TestLink("x", "b", metric = 1, speed = 50.mbps),
                TestLink("s", "y", metric = 5),
                TestLink("y", "b", metric = 5),
                TestLink("b", "c", metric = 1),
                rendezvousPoints = setOf("y"),
            )
        val slowControl = MulticastControlPlane(Routing(slow))
        val state =
            networkState(slow) {
                listOf("tv", "sport").forEachIndexed { i, id ->
                    stream(id) {
                        group = "232.1.1.${i + 1}"
                        bandwidth = 40.mbps
                        sourcePort = edge("s", i)
                        receivers(edge("b"), edge("c"))
                    }
                }
            }
        val masker = ActionMasker(slowControl, overridesBehindLoss = true)
        val relief = SetRpfOverride(RpfOverride("b", "s", "y"))

        assertNull(masker.reason(state, relief))
        assertEquals(MaskReason.NO_EFFECT, masker.reason(state, SetRpfOverride(RpfOverride("b", "s", "x"))), "the way it already takes")
        assertEquals(MaskReason.RECEIVERS_LOST, masker.reason(state, SetRpfOverride(RpfOverride("b", "s", "c"))), "c looks for s through b")
        assertEquals(MaskReason.NOT_BEHIND_LOSS, masker.reason(state, SetRpfOverride(RpfOverride("b", "y", "x"))), "no stream looks for y")
        assertEquals(MaskReason.NOT_BEHIND_LOSS, masker.reason(state, SetRpfOverride(RpfOverride("x", "s", "b"))), "x is before the link")
        assertEquals(MaskReason.NOT_BEHIND_LOSS, masker.reason(state, SetRpfOverride(RpfOverride("c", "s", "b"))), "c is further behind")
        assertNull(masker.reason(state, MoveRendezvousPoint("tv", "y")), "other actions are not restricted")
        assertNull(masker.reason(state, SetMofrr("y", true)), "nor checked with lookahead")

        val rows = slow.routers.withIndex().associate { (i, router) -> router.id to i }

        fun lossOn(
            observed: Observation,
            from: String,
            to: String,
        ): Float {
            val row =
                (0 until observed.links.rows).single {
                    observed.linkEnds[2 * it] == rows[from] && observed.linkEnds[2 * it + 1] == rows[to]
                }
            return observed.links[row, "loss"]
        }
        val encoder = ObservationEncoder()
        val overloaded = encoder.encode(StateMetrics(state, slowControl.routing))
        // 80 Mbit/s are sent into a link of 50 Mbit/s; the bursts can add a little.
        assertTrue(lossOn(overloaded, "x", "b") in 0.37f..0.6f, "loss ${lossOn(overloaded, "x", "b")}")
        assertEquals(1, (0 until overloaded.links.rows).count { overloaded.links[it, "loss"] > 0f }, "only on the overloaded direction")
        assertEquals(emptyList(), overloaded.rpfOverrides.toList())

        val relieved = relief.applyTo(state, slowControl)
        val after = encoder.encode(StateMetrics(relieved, slowControl.routing))
        assertEquals(0f, lossOn(after, "x", "b"))
        assertEquals(listOf("b", "s", "y").map(rows::getValue), after.rpfOverrides.toList())
        assertEquals(MaskReason.NOT_BEHIND_LOSS, masker.reason(relieved, SetRpfOverride(RpfOverride("b", "s", "x"))), "no loss is left")
        assertNull(masker.reason(relieved, RemoveRpfOverride("b", "s")), "a route that is set can always be removed")
    }
}

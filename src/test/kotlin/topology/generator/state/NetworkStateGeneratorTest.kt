package sk.open.topology.generator.state

import sk.open.topology.builder.topology
import sk.open.topology.model.InterfaceRef
import sk.open.topology.model.Topology
import sk.open.topology.runtime.MulticastStream
import sk.open.topology.runtime.NetworkState
import sk.open.topology.units.Bandwidth
import sk.open.topology.units.gbps
import sk.open.topology.units.mbps
import java.util.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** Tests for Gaussian sampling, topology-aware multicast trees, and runtime-state invariants. */
class NetworkStateGeneratorTest {
    @Test
    fun `validates generation inputs`() {
        val topology = oneRouterTopology("validation", 4)
        assertFailsWith<IllegalArgumentException> { generator(topology, meanInterfaceLoad = -0.01) }
        assertFailsWith<IllegalArgumentException> { generator(topology, meanInterfaceLoad = Double.NaN) }
        assertFailsWith<IllegalArgumentException> { generator(topology, meanInterfaceLoad = Double.POSITIVE_INFINITY) }
        assertFailsWith<IllegalArgumentException> { generator(topology, meanInterfaceLoad = 1.01) }
        assertFailsWith<IllegalArgumentException> { generator(topology, meanInterfaceLoad = 45.0) }
        assertFailsWith<IllegalArgumentException> { generator(topology, meanInterfaceLoad = 100.0) }
        assertFailsWith<IllegalArgumentException> { generator(topology, meanInterfaceLoad = 101.0) }
        assertFailsWith<IllegalArgumentException> { generator(topology, streamCount = -1) }
        assertFailsWith<IllegalArgumentException> { generator(topology, meanStreamBandwidth = Bandwidth.ZERO) }
        assertFailsWith<IllegalArgumentException> { generator(topology, meanSubscribersPerStream = 0.0) }
        assertFailsWith<IllegalArgumentException> { generator(topology, meanSubscribersPerStream = Double.POSITIVE_INFINITY) }
        assertFailsWith<IllegalArgumentException> { generator(topology, meanReplicationPointsPerStream = 0.5) }
        assertFailsWith<IllegalArgumentException> { generator(topology, meanReplicationPointsPerStream = Double.NaN) }
    }

    @Test
    fun `generates no streams without endpoint requirements at fractional load`() {
        val topology = oneRouterTopology("idle", 30)
        val state = generator(topology, streamCount = 0, meanInterfaceLoad = 0.45).generate()
        assertTrue(state.streams.isEmpty())
        assertEquals(30, state.interfaceLoads.size)
        val averageLoad =
            state.interfaceLoads.keys
                .map { state.egressUtilization(topology, it) }
                .average()
        assertEquals(0.45, averageLoad, 0.04)
        val averageIngressLoad =
            state.interfaceLoads.keys
                .map { state.ingressUtilization(topology, it) }
                .average()
        assertEquals(0.45, averageIngressLoad, 0.04)
    }

    @Test
    fun `mirrors linked peer background and independently samples endpoint ingress`() {
        val topology = chainTopology()
        val generator = generator(topology, meanInterfaceLoad = 0.4, streamCount = 0, seed = 2027L)
        val state = generator.generate()
        val repeatedState = generator.generate()
        val refs = topology.routers.flatMap { router -> router.interfaces.map { InterfaceRef(router.id, it.name) } }

        assertEquals(state, repeatedState)
        refs.forEach { ref ->
            val peer = topology.linkAt(ref)?.otherEnd(ref)
            if (peer != null) {
                assertEquals(
                    state.interfaceLoads.getValue(peer).backgroundTraffic,
                    state.interfaceLoads.getValue(ref).ingressBackgroundTraffic,
                )
            }
        }
        val endpointRefs = refs.filter { topology.linkAt(it) == null }
        assertTrue(endpointRefs.all { state.interfaceLoads.getValue(it).ingressBackgroundTraffic > Bandwidth.ZERO })
        assertTrue(
            endpointRefs.any {
                state.interfaceLoads.getValue(it).ingressBackgroundTraffic != state.interfaceLoads.getValue(it).backgroundTraffic
            },
        )
    }

    @Test
    fun `multicast above ingress target remains visible without background traffic`() {
        val topology = oneRouterTopology("ingress-overload", 5)
        val state =
            generator(
                topology,
                meanInterfaceLoad = 0.2,
                streamCount = 1,
                meanStreamBandwidth = 20.gbps,
                meanSubscribersPerStream = 2.0,
                seed = 2028L,
            ).generate()
        val overloadedIngresses =
            state.interfaceLoads.keys.filter { ref ->
                state.multicastIngress(ref) > topology.interfaceAt(ref).speed
            }

        assertTrue(overloadedIngresses.isNotEmpty())
        overloadedIngresses.forEach { ref ->
            assertEquals(Bandwidth.ZERO, state.interfaceLoads.getValue(ref).ingressBackgroundTraffic)
            assertTrue(state.ingressUtilization(topology, ref) > 1.0)
        }
    }

    @Test
    fun `accepts interface load fraction boundaries`() {
        val topology = oneRouterTopology("load-boundaries", 4)
        val emptyLoad = generator(topology, streamCount = 0, meanInterfaceLoad = 0.0).generate()
        val fullLoad = generator(topology, streamCount = 0, meanInterfaceLoad = 1.0).generate()

        assertEquals(4, emptyLoad.interfaceLoads.size)
        assertEquals(4, fullLoad.interfaceLoads.size)
        assertTrue(fullLoad.interfaceLoads.keys.all { fullLoad.egressUtilization(topology, it) <= 1.0 })
    }

    @Test
    fun `generates connected branching trees from endpoint ports`() {
        val topology = chainTopology()
        val state = generator(topology, streamCount = 12, seed = 41L).generate()
        assertEquals(12, state.streams.size)
        state.streams.forEach { stream ->
            assertConnectedTree(topology, stream)
            assertTrue(stream.forwarding.any { it.fanOut > 1 })
            assertTrue(
                stream.packetSize.bytes <=
                    stream.forwarding
                        .flatMap { entry ->
                            listOf(entry.incomingRef) + entry.outgoingRefs
                        }.minOf { topology.interfaceAt(it).mtu },
            )
        }
    }

    @Test
    fun `keeps each stream inside one component when the topology is disconnected`() {
        val topology =
            topology("components") {
                router("island-a") { slot(0) { ports(5, 10.gbps) } }
                router("island-b") { slot(0) { ports(5, 10.gbps) } }
            }
        val state = generator(topology, streamCount = 20, seed = 42L).generate()
        state.streams.forEach { stream ->
            assertConnectedTree(topology, stream)
            assertEquals(
                1,
                stream.forwarding
                    .map { it.routerId }
                    .toSet()
                    .size,
            )
        }
    }

    @Test
    fun `routes through parallel bundled links without inventing interfaces`() {
        val topology =
            topology("bundle") {
                router("left") { slot(0) { ports(5, 10.gbps) } }
                router("right") { slot(0) { ports(5, 10.gbps) } }
                bundle("left", "right", id = "parallel") {
                    members("eth0/0" to "eth0/0", "eth0/1" to "eth0/1")
                }
            }
        val state = generator(topology, streamCount = 8, seed = 43L).generate()
        assertEquals(1, topology.bundles.size)
        state.streams.forEach { stream ->
            assertConnectedTree(topology, stream)
            assertTrue(
                stream.forwarding.all { entry ->
                    entry.incoming in topology.router(entry.routerId).interfaces.map { it.name } &&
                        entry.outgoing.all { name -> name in topology.router(entry.routerId).interfaces.map { it.name } }
                },
            )
        }
    }

    @Test
    fun `selects receiver locations that approach the replication target`() {
        val topology = branchingTopology()
        val plan = MulticastTreePlanner(topology, Random(50L)).plan(subscriberTarget = 8, replicationTarget = 3)
        val replicationPoints = plan.forwarding.count { it.fanOut > 1 }
        assertTrue(replicationPoints >= 3, "Expected at least three feasible replication points, got $replicationPoints")
        assertEquals(8, plan.receivers.size)
    }

    @Test
    fun `planner preserves seeded branching plans across consecutive streams`() {
        val planner = MulticastTreePlanner(branchingTopology(), Random(2029L))
        val actual =
            List(3) {
                planner.plan(subscriberTarget = 7, replicationTarget = 2).let { plan ->
                    PlannerSnapshot(
                        plan.source,
                        plan.receivers,
                        plan.forwarding.map { entry ->
                            PlannerForwardingSnapshot(entry.routerId, entry.incoming, entry.outgoing.toList())
                        },
                    )
                }
            }

        fun ref(
            routerId: String,
            port: Int,
        ) = InterfaceRef(routerId, "eth0/$port")

        fun forwarding(
            routerId: String,
            incoming: Int,
            vararg outgoing: Int,
        ) = PlannerForwardingSnapshot(routerId, "eth0/$incoming", outgoing.map { "eth0/$it" })

        assertEquals(
            listOf(
                PlannerSnapshot(
                    ref("leaf-c", 4),
                    listOf(
                        ref("center", 5),
                        ref("leaf-a", 5),
                        ref("leaf-c", 7),
                        ref("leaf-b", 7),
                        ref("leaf-a", 4),
                        ref("leaf-c", 5),
                        ref("leaf-a", 6),
                    ),
                    listOf(
                        forwarding("center", 2, 5, 0, 1),
                        forwarding("leaf-a", 0, 5, 4, 6),
                        forwarding("leaf-b", 0, 7),
                        forwarding("leaf-c", 4, 0, 7, 5),
                    ),
                ),
                PlannerSnapshot(
                    ref("leaf-b", 3),
                    listOf(
                        ref("leaf-a", 6),
                        ref("center", 3),
                        ref("leaf-a", 3),
                        ref("leaf-c", 3),
                        ref("leaf-c", 7),
                        ref("leaf-a", 4),
                        ref("leaf-c", 6),
                    ),
                    listOf(
                        forwarding("center", 1, 0, 3, 2),
                        forwarding("leaf-a", 0, 6, 3, 4),
                        forwarding("leaf-b", 3, 0),
                        forwarding("leaf-c", 0, 3, 7, 6),
                    ),
                ),
                PlannerSnapshot(
                    ref("leaf-a", 2),
                    listOf(
                        ref("leaf-c", 7),
                        ref("leaf-b", 2),
                        ref("leaf-b", 7),
                        ref("leaf-c", 1),
                        ref("leaf-a", 3),
                        ref("leaf-c", 4),
                        ref("leaf-c", 5),
                    ),
                    listOf(
                        forwarding("center", 0, 2, 1),
                        forwarding("leaf-a", 2, 0, 3),
                        forwarding("leaf-b", 0, 2, 7),
                        forwarding("leaf-c", 0, 7, 1, 4, 5),
                    ),
                ),
            ),
            actual,
        )
    }

    @Test
    fun `fails clearly when a component lacks a source and two receivers`() {
        val topology = oneRouterTopology("too-small", 2)
        val failure = assertFailsWith<IllegalArgumentException> { generator(topology, streamCount = 1).generate() }
        assertTrue(failure.message.orEmpty().contains("three unconnected endpoint ports"))
    }

    @Test
    fun `allocates shaped interface load to effective qos queues`() {
        val topology =
            topology("shaped") {
                router("edge") {
                    qos("edge-policy") {
                        defaultQueue = 4
                        queue(4, "default")
                        queue(9, "video") { dscp(32, 34, 36) }
                    }
                    slot(0) {
                        ports(8, 10.gbps) { shapingRate = 5.gbps }
                    }
                }
            }
        val state = generator(topology, meanInterfaceLoad = 0.75, streamCount = 3, seed = 44L).generate()
        state.interfaceLoads.forEach { (ref, load) ->
            val router = topology.router(ref.routerId)
            val iface = topology.interfaceAt(ref)
            val validQueues =
                router
                    .qosOf(iface)
                    .queues
                    .map { it.id }
                    .toSet()
            assertTrue(load.backgroundByQueue.keys.all { it in validQueues })
            assertTrue(load.backgroundByQueue.values.sumOf { it.rate.bitsPerSecond } <= load.backgroundTraffic.bitsPerSecond)
            assertTrue(state.egressDemand(ref) <= iface.egressRate)
            assertTrue(load.backgroundPacketSize != null)
        }
    }

    @Test
    fun `does not hide multicast overload with negative or capped background traffic`() {
        val topology = oneRouterTopology("overload", 3)
        val state =
            generator(
                topology,
                meanInterfaceLoad = 0.0,
                streamCount = 1,
                meanStreamBandwidth = 20.gbps,
                meanSubscribersPerStream = 2.0,
                seed = 45L,
            ).generate()
        val stream = state.streams.single()
        val overloaded =
            stream.forwarding
                .single()
                .outgoing
                .map { InterfaceRef("r1", it) }
        assertTrue(overloaded.all { state.interfaceLoads.getValue(it).backgroundTraffic == Bandwidth.ZERO })
        assertTrue(overloaded.all { state.egressUtilization(topology, it) > 1.0 })
    }

    @Test
    fun `seeded generation is repeatable`() {
        val topology = chainTopology()
        val configured = generator(topology, streamCount = 15, seed = 46L)
        assertEquals(configured.generate(), configured.generate())
        assertFalse(configured.generate().streams.isEmpty())
    }

    @Test
    fun `preserves seeded stream profiles and interface loads`() {
        val topology = oneRouterTopology("snapshot", 5)
        val state =
            generator(
                topology,
                meanInterfaceLoad = 0.4,
                streamCount = 2,
                meanStreamBandwidth = 500.mbps,
                meanSubscribersPerStream = 2.0,
                meanReplicationPointsPerStream = 1.0,
                seed = 2026L,
            ).generate()
        val streamProfiles =
            state.streams.map { stream ->
                StreamProfileSnapshot(
                    stream.bandwidth.bitsPerSecond,
                    stream.packetSize.bytes,
                    stream.dscp,
                    stream.burst.bytes,
                    stream.peakRate?.bitsPerSecond,
                    stream.maxDelay?.inWholeNanoseconds,
                )
            }
        val interfaceLoads =
            state.interfaceLoads.map { (ref, load) ->
                InterfaceLoadSnapshot(
                    ref,
                    load.backgroundTraffic.bitsPerSecond,
                    load.backgroundPacketSize?.bytes,
                    load.backgroundByQueue.mapValues { (_, traffic) ->
                        QueueTrafficSnapshot(traffic.rate.bitsPerSecond, traffic.burst.bytes)
                    },
                )
            }
        assertEquals(
            listOf(
                StreamProfileSnapshot(535489636L, 1290L, 32, 5728L, 695843473L, 5656119L),
                StreamProfileSnapshot(514882201L, 1500L, 33, 6519L, 800173041L, 4085684L),
            ),
            streamProfiles,
        )
        assertEquals(
            listOf(
                InterfaceLoadSnapshot(
                    InterfaceRef("r1", "eth0/0"),
                    2713962159L,
                    490L,
                    mapOf(
                        0 to QueueTrafficSnapshot(363349694L, 51182L),
                        1 to QueueTrafficSnapshot(701944122L, 70051L),
                        2 to QueueTrafficSnapshot(740189209L, 68570L),
                        3 to QueueTrafficSnapshot(908479134L, 78339L),
                    ),
                ),
                InterfaceLoadSnapshot(
                    InterfaceRef("r1", "eth0/1"),
                    5323691682L,
                    665L,
                    mapOf(
                        0 to QueueTrafficSnapshot(1311632076L, 181572L),
                        1 to QueueTrafficSnapshot(1138500639L, 99629L),
                        2 to QueueTrafficSnapshot(1484358526L, 157239L),
                        3 to QueueTrafficSnapshot(1389200441L, 187512L),
                    ),
                ),
                InterfaceLoadSnapshot(
                    InterfaceRef("r1", "eth0/2"),
                    3478771798L,
                    472L,
                    mapOf(
                        0 to QueueTrafficSnapshot(1393394137L, 200491L),
                        1 to QueueTrafficSnapshot(671326236L, 98794L),
                        2 to QueueTrafficSnapshot(406029349L, 43620L),
                        3 to QueueTrafficSnapshot(1008022076L, 95302L),
                    ),
                ),
                InterfaceLoadSnapshot(
                    InterfaceRef("r1", "eth0/3"),
                    2625176446L,
                    390L,
                    mapOf(
                        0 to QueueTrafficSnapshot(1010323591L, 132077L),
                        1 to QueueTrafficSnapshot(940850319L, 189854L),
                        2 to QueueTrafficSnapshot(497861440L, 78466L),
                        3 to QueueTrafficSnapshot(176141096L, 21340L),
                    ),
                ),
                InterfaceLoadSnapshot(
                    InterfaceRef("r1", "eth0/4"),
                    2766090498L,
                    585L,
                    mapOf(
                        0 to QueueTrafficSnapshot(719101877L, 82143L),
                        1 to QueueTrafficSnapshot(424184497L, 45550L),
                        2 to QueueTrafficSnapshot(1020428762L, 89112L),
                        3 to QueueTrafficSnapshot(602375362L, 90804L),
                    ),
                ),
            ),
            interfaceLoads,
        )
    }

    @Test
    fun `samples stream and interface loads around their supplied means`() {
        val topology = oneRouterTopology("sampled", 240)
        val streamState =
            generator(
                topology,
                meanInterfaceLoad = 0.0,
                streamCount = 400,
                meanStreamBandwidth = 1.gbps,
                meanSubscribersPerStream = 5.0,
                meanReplicationPointsPerStream = 1.0,
                seed = 47L,
            ).generate()
        val meanBandwidth = streamState.streams.map { it.bandwidth.bitsPerSecond }.average() / 1e9
        assertEquals(1.0, meanBandwidth, 0.05)
        val meanSubscribers = streamState.streams.map { receiverCount(topology, it).toDouble() }.average()
        assertEquals(5.0, meanSubscribers, 0.15)
        assertTrue(streamState.streams.all { it.forwarding.any { entry -> entry.fanOut > 1 } })

        val loadState = generator(topology, meanInterfaceLoad = 0.6, streamCount = 0, seed = 48L).generate()
        val interfaceUtilizations = loadState.interfaceLoads.keys.map { loadState.egressUtilization(topology, it) }
        assertEquals(0.6, interfaceUtilizations.average(), 0.025)
        assertTrue(interfaceUtilizations.max() - interfaceUtilizations.min() > 0.15)
    }

    @Test
    fun `planner validates requested target counts`() {
        val planner = MulticastTreePlanner(oneRouterTopology("planner", 4), Random(49L))
        assertFailsWith<IllegalArgumentException> { planner.plan(0, 1) }
        assertFailsWith<IllegalArgumentException> { planner.plan(2, 0) }
    }

    private fun generator(
        topology: Topology,
        meanInterfaceLoad: Double = 0.35,
        streamCount: Int = 1,
        meanStreamBandwidth: Bandwidth = 500.mbps,
        meanSubscribersPerStream: Double = 4.0,
        meanReplicationPointsPerStream: Double = 1.0,
        seed: Long = 1L,
    ) = NetworkStateGenerator(
        topology,
        meanInterfaceLoad,
        streamCount,
        meanStreamBandwidth,
        meanSubscribersPerStream,
        meanReplicationPointsPerStream,
        seed,
    )

    private fun oneRouterTopology(
        name: String,
        portCount: Int,
    ): Topology =
        topology(name) {
            router("r1") { slot(0) { ports(portCount, 10.gbps) } }
        }

    private fun chainTopology(): Topology =
        topology("chain") {
            router("r1") { slot(0) { ports(5, 10.gbps) } }
            router("r2") { slot(0) { ports(5, 10.gbps) } }
            router("r3") { slot(0) { ports(5, 10.gbps) } }
            link("r1:eth0/0", "r2:eth0/0")
            link("r2:eth0/1", "r3:eth0/0")
        }

    private fun branchingTopology(): Topology =
        topology("branching") {
            router("center") { slot(0) { ports(8, 10.gbps) } }
            router("leaf-a") { slot(0) { ports(8, 10.gbps) } }
            router("leaf-b") { slot(0) { ports(8, 10.gbps) } }
            router("leaf-c") { slot(0) { ports(8, 10.gbps) } }
            link("center:eth0/0", "leaf-a:eth0/0")
            link("center:eth0/1", "leaf-b:eth0/0")
            link("center:eth0/2", "leaf-c:eth0/0")
        }

    private fun assertConnectedTree(
        topology: Topology,
        stream: MulticastStream,
    ) {
        val entryPoints = stream.entryPoints(topology)
        assertEquals(1, entryPoints.size)
        val source = entryPoints.single().incomingRef
        assertEquals(null, topology.linkAt(source))
        val reachable = mutableSetOf(source.routerId)
        var changed: Boolean
        do {
            changed = false
            stream.forwarding.filter { it.routerId in reachable }.forEach { entry ->
                entry.outgoingRefs.forEach { outgoing ->
                    val link = topology.linkAt(outgoing) ?: return@forEach
                    val remote = link.otherEnd(outgoing)
                    if (stream.entryAt(remote.routerId)?.incoming == remote.interfaceName && reachable.add(remote.routerId)) {
                        changed = true
                    }
                }
            }
        } while (changed)
        assertEquals(stream.forwarding.map { it.routerId }.toSet(), reachable)
        val receiverPorts =
            stream.forwarding
                .flatMap { entry -> entry.outgoingRefs }
                .filter { topology.linkAt(it) == null }
        assertTrue(receiverPorts.size >= 2)
        assertEquals(receiverPorts.size, receiverPorts.toSet().size)
    }

    private fun receiverCount(
        topology: Topology,
        stream: MulticastStream,
    ): Int =
        stream.forwarding
            .flatMap { entry -> entry.outgoingRefs }
            .count { topology.linkAt(it) == null }

    private data class StreamProfileSnapshot(
        val bandwidthBitsPerSecond: Long,
        val packetSizeBytes: Long,
        val dscp: Int,
        val burstBytes: Long,
        val peakRateBitsPerSecond: Long?,
        val maxDelayNanoseconds: Long?,
    )

    private data class InterfaceLoadSnapshot(
        val ref: InterfaceRef,
        val backgroundTrafficBitsPerSecond: Long,
        val backgroundPacketSizeBytes: Long?,
        val queues: Map<Int, QueueTrafficSnapshot>,
    )

    private data class QueueTrafficSnapshot(
        val rateBitsPerSecond: Long,
        val burstBytes: Long,
    )

    private data class PlannerSnapshot(
        val source: InterfaceRef,
        val receivers: List<InterfaceRef>,
        val forwarding: List<PlannerForwardingSnapshot>,
    )

    private data class PlannerForwardingSnapshot(
        val routerId: String,
        val incoming: String,
        val outgoing: List<String>,
    )
}

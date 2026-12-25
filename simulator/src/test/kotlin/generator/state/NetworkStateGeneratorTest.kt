package sk.open.mnetcast.jungle.simulator.generator.state

import sk.open.mnetcast.jungle.simulator.builder.topology
import sk.open.mnetcast.jungle.simulator.generator.topology.GalaxyTopologyGenerator
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.routing.FlowKey
import sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane
import sk.open.mnetcast.jungle.simulator.routing.Routing
import sk.open.mnetcast.jungle.simulator.routing.TestLink
import sk.open.mnetcast.jungle.simulator.routing.edge
import sk.open.mnetcast.jungle.simulator.routing.network
import sk.open.mnetcast.jungle.simulator.runtime.MulticastStream
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.settings.BackgroundClass
import sk.open.mnetcast.jungle.simulator.settings.EcmpTieBreak
import sk.open.mnetcast.jungle.simulator.settings.NetworkStateSettings
import sk.open.mnetcast.jungle.simulator.settings.StreamClass
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.gbps
import sk.open.mnetcast.jungle.simulator.units.mbps
import java.util.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds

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
    fun `background yields to multicast and multicast overload stays visible`() {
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
    fun `generated trees follow link metrics instead of hop count`() {
        val topology =
            topology("metrics") {
                router("a") { slot(0) { ports(6, 10.gbps) } }
                router("b") { slot(0) { ports(6, 10.gbps) } }
                router("c") { slot(0) { ports(2, 10.gbps) } }
                link("a:eth0/0", "b:eth0/0") {
                    id = "a-b"
                    metric = 100
                }
                link("a:eth0/1", "c:eth0/0") { metric = 1 }
                link("c:eth0/1", "b:eth0/1") { metric = 1 }
            }
        val expensive =
            topology.links
                .single { it.id == "a-b" }
                .endpoints
                .toSet()
        val state = generator(topology, streamCount = 20, meanSubscribersPerStream = 4.0, seed = 51L).generate()
        assertTrue(state.streams.any { stream -> stream.forwarding.any { it.routerId == "c" } }, "some stream crosses routers")
        state.streams.forEach { stream ->
            assertConnectedTree(topology, stream)
            assertTrue(stream.forwarding.none { entry -> entry.outgoingRefs.any { it in expensive } }, "stream ${stream.id} uses a-b")
        }
    }

    @Test
    fun `generated trees on galaxy topologies equal the trees their intents ask for`() {
        val topology = GalaxyTopologyGenerator(clusterCount = 3, meanGalaxySize = 9.0, meanClusterSize = 2.0, seed = 52L).generate()
        EcmpTieBreak.entries.forEach { tieBreak ->
            val state =
                NetworkStateGenerator(
                    topology,
                    meanInterfaceLoad = 0.3,
                    streamCount = 25,
                    meanStreamBandwidth = 100.mbps,
                    meanSubscribersPerStream = 6.0,
                    meanReplicationPointsPerStream = 2.0,
                    seed = 53L,
                    ecmpTieBreak = tieBreak,
                ).generate()
            state.validateAgainst(topology)
            val control = MulticastControlPlane(Routing(topology, tieBreak = tieBreak))
            state.streams.forEach { stream ->
                val intent = stream.intent!!
                assertEquals(stream.entryPoints(topology).single().incomingRef, intent.sourcePort)
                assertEquals(intent.receivers, stream.receiverPorts(topology))
                assertTrue(intent.rendezvousPoint == null || intent.rendezvousPoint in topology.rendezvousPointCandidates)
                assertEquals(control.treeOf(stream).entries, stream.forwarding, "stream ${stream.id} with $tieBreak")
            }
            val shared = state.streams.count { it.intent!!.usesSharedTree }
            assertTrue(shared in 1 until state.streams.size, "$shared of ${state.streams.size} streams on shared trees")
            // Internet transit enters on the providers' transit ports, and the background knows its fabric crossings.
            assertTrue(state.backgroundMatrix!!.transitRouters.isEmpty())
            assertTrue(topology.transitPorts.isNotEmpty())
            assertTrue(topology.transitPorts.all { state.interfaceLoads.getValue(it).ingressBackgroundTraffic > Bandwidth.ZERO })
            assertTrue(state.streams.none { s -> s.intent!!.receivers.any { it in topology.transitPorts } })
            assertTrue(
                state.interfaceLoads.values
                    .filter { it.backgroundTraffic > Bandwidth.ZERO }
                    .all { it.backgroundFromFabric != null },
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
        val plan = MulticastTreePlanner(topology, Random(50L)).plan(subscriberTarget = 8, replicationTarget = 3, flow = FLOW)
        val replicationPoints = plan.forwarding.count { it.fanOut > 1 }
        assertTrue(replicationPoints >= 3, "Expected at least three feasible replication points, got $replicationPoints")
        assertEquals(8, plan.receivers.size)
    }

    @Test
    fun `planner preserves seeded branching plans across consecutive streams`() {
        val planner = MulticastTreePlanner(branchingTopology(), Random(2029L))
        val actual =
            List(3) {
                planner.plan(subscriberTarget = 7, replicationTarget = 2, flow = FLOW).let { plan ->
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
                        ref("center", 7),
                        ref("center", 3),
                        ref("leaf-c", 5),
                        ref("leaf-b", 4),
                        ref("leaf-a", 2),
                        ref("leaf-a", 4),
                        ref("center", 5),
                    ),
                    listOf(
                        forwarding("center", 2, 3, 5, 7, 0, 1),
                        forwarding("leaf-a", 0, 2, 4),
                        forwarding("leaf-b", 0, 4),
                        forwarding("leaf-c", 4, 0, 5),
                    ),
                ),
                PlannerSnapshot(
                    ref("leaf-a", 4),
                    listOf(
                        ref("leaf-a", 6),
                        ref("leaf-b", 4),
                        ref("leaf-b", 1),
                        ref("leaf-a", 7),
                        ref("center", 5),
                        ref("center", 7),
                        ref("leaf-b", 2),
                    ),
                    listOf(
                        forwarding("center", 0, 5, 7, 1),
                        forwarding("leaf-a", 4, 0, 6, 7),
                        forwarding("leaf-b", 0, 1, 2, 4),
                    ),
                ),
                PlannerSnapshot(
                    ref("leaf-b", 4),
                    listOf(
                        ref("leaf-c", 7),
                        ref("leaf-b", 1),
                        ref("center", 6),
                        ref("leaf-c", 1),
                        ref("leaf-a", 4),
                        ref("leaf-b", 5),
                        ref("leaf-c", 4),
                    ),
                    listOf(
                        forwarding("center", 1, 6, 0, 2),
                        forwarding("leaf-a", 0, 4),
                        forwarding("leaf-b", 4, 0, 1, 5),
                        forwarding("leaf-c", 0, 1, 4, 7),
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
            assertTrue(load.backgroundTraffic <= iface.egressRate)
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
                StreamProfileSnapshot(547680858L, 1500L, 34, 6724L, 619056581L, 5250045L),
                StreamProfileSnapshot(622347397L, 1413L, 34, 4424L, 810256283L, 4148981L),
            ),
            streamProfiles,
        )
        assertEquals(
            listOf(
                InterfaceLoadSnapshot(
                    InterfaceRef("r1", "eth0/0"),
                    4185664450L,
                    448L,
                    mapOf(
                        0 to QueueTrafficSnapshot(3241935605L, 455199L),
                        1 to QueueTrafficSnapshot(601538148L, 69219L),
                        2 to QueueTrafficSnapshot(212398732L, 25215L),
                        3 to QueueTrafficSnapshot(129791965L, 16946L),
                    ),
                ),
                InterfaceLoadSnapshot(
                    InterfaceRef("r1", "eth0/1"),
                    3475474119L,
                    486L,
                    mapOf(
                        0 to QueueTrafficSnapshot(2448574283L, 502180L),
                        1 to QueueTrafficSnapshot(649241015L, 84054L),
                        2 to QueueTrafficSnapshot(252969433L, 37506L),
                        3 to QueueTrafficSnapshot(124689388L, 18137L),
                    ),
                ),
                InterfaceLoadSnapshot(
                    InterfaceRef("r1", "eth0/2"),
                    3101347347L,
                    459L,
                    mapOf(
                        0 to QueueTrafficSnapshot(2270576450L, 224497L),
                        1 to QueueTrafficSnapshot(504373174L, 47920L),
                        2 to QueueTrafficSnapshot(202524430L, 34586L),
                        3 to QueueTrafficSnapshot(123873293L, 21478L),
                    ),
                ),
                InterfaceLoadSnapshot(
                    InterfaceRef("r1", "eth0/3"),
                    3590645329L,
                    522L,
                    mapOf(
                        0 to QueueTrafficSnapshot(2508471975L, 303772L),
                        1 to QueueTrafficSnapshot(605917100L, 84754L),
                        2 to QueueTrafficSnapshot(292491587L, 38475L),
                        3 to QueueTrafficSnapshot(183764667L, 16254L),
                    ),
                ),
                InterfaceLoadSnapshot(
                    InterfaceRef("r1", "eth0/4"),
                    4657825465L,
                    684L,
                    mapOf(
                        0 to QueueTrafficSnapshot(2925853608L, 334869L),
                        1 to QueueTrafficSnapshot(1129338541L, 109864L),
                        2 to QueueTrafficSnapshot(425770444L, 65135L),
                        3 to QueueTrafficSnapshot(176862872L, 17038L),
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
        assertFailsWith<IllegalArgumentException> { planner.plan(0, 1, FLOW) }
        assertFailsWith<IllegalArgumentException> { planner.plan(2, 0, FLOW) }
    }

    @Test
    fun `applies and validates public state settings`() {
        val topology = GalaxyTopologyGenerator(clusterCount = 2, meanGalaxySize = 8.0, meanClusterSize = 2.0, seed = 7L).generate()
        val settings =
            NetworkStateSettings(
                streamClasses = listOf(StreamClass("ef", 1.0, 1.mbps, dscp = 46, maxDelay = 2.milliseconds)),
                bandwidthDeviation = 0.0,
                maxDelayDeviation = 0.0,
                peakRateFactor = 1.0,
                peakRateDeviation = 0.0,
            )
        val state =
            NetworkStateGenerator(topology, 0.4, 10, 20.mbps, 4.0, 1.0, seed = 8L, settings = settings).generate()
        state.validateAgainst(topology)
        assertEquals(10, state.streams.size)
        state.streams.forEach { stream ->
            assertEquals(20.mbps, stream.bandwidth)
            assertEquals(46, stream.dscp)
            assertEquals(2.milliseconds, stream.maxDelay)
            assertEquals(20.mbps, stream.peakRate)
        }

        assertFailsWith<IllegalArgumentException> { NetworkStateSettings(sharedTreeProbability = 1.5) }
        assertFailsWith<IllegalArgumentException> { NetworkStateSettings(maximumLinkUtilization = 0.0) }
        assertFailsWith<IllegalArgumentException> { NetworkStateSettings(streamClasses = emptyList()) }
        assertFailsWith<IllegalArgumentException> { StreamClass("x", 1.0, 1.mbps, dscp = 64, maxDelay = 1.milliseconds) }
        assertFailsWith<IllegalArgumentException> { StreamClass("x", 0.0, 1.mbps, dscp = 0, maxDelay = 1.milliseconds) }
        assertFailsWith<IllegalArgumentException> { NetworkStateSettings(popularityExponent = -1.0) }
        assertFailsWith<IllegalArgumentException> { NetworkStateSettings(sourceSites = -1) }
        assertFailsWith<IllegalArgumentException> { NetworkStateSettings(bandwidthDeviation = -0.1) }
        assertFailsWith<IllegalArgumentException> { NetworkStateSettings(burstPackets = 20.0) }
        assertFailsWith<IllegalArgumentException> { NetworkStateSettings(peakRateFactor = 0.9) }
        assertFailsWith<IllegalArgumentException> { StreamClass("x", 1.0, 1.mbps, dscp = 0, maxDelay = kotlin.time.Duration.ZERO) }
    }

    @Test
    fun `streams follow their service class`() {
        val topology = GalaxyTopologyGenerator(clusterCount = 2, meanGalaxySize = 10.0, meanClusterSize = 2.0, seed = 31L).generate()
        val settings = NetworkStateSettings(bandwidthDeviation = 0.0, maxDelayDeviation = 0.0, peakRateDeviation = 0.0)
        val mixMean = StreamClass.DEFAULT_MIX.sumOf { it.share * it.bandwidth.bitsPerSecond } / StreamClass.DEFAULT_MIX.sumOf { it.share }
        val state =
            NetworkStateGenerator(topology, 0.3, 200, Bandwidth(mixMean.toLong()), 4.0, 1.0, seed = 32L, settings = settings).generate()
        val seen = mutableSetOf<String>()
        state.streams.forEach { stream ->
            // The mix averages to its own mean, so every tier keeps its absolute bitrate.
            val streamClass =
                StreamClass.DEFAULT_MIX.singleOrNull { kotlin.math.abs(it.bandwidth.bitsPerSecond - stream.bandwidth.bitsPerSecond) <= 1 }
            assertNotNull(streamClass, "${stream.id}: ${stream.bandwidth} is a tier")
            assertEquals(streamClass.dscp, stream.dscp)
            assertEquals(streamClass.maxDelay, stream.maxDelay)
            seen += streamClass.name
            val fps = streamClass.frameRate
            if (fps != null) {
                val iFrame = stream.bandwidth.bitsPerSecond / 8.0 / fps * streamClass.iFrameFactor
                val expected = minOf(iFrame, settings.maximumStreamBurst.bytes.toDouble()).coerceAtLeast(stream.packetSize.bytes.toDouble())
                assertEquals(expected, stream.burst.bytes.toDouble(), 1.0, "${stream.id}: one I-frame")
            } else {
                assertTrue(stream.burst.bytes <= stream.packetSize.bytes * settings.maximumBurstPackets, "${stream.id}: a few packets")
            }
        }
        assertEquals(StreamClass.DEFAULT_MIX.map { it.name }.toSet(), seen)
        val hd = state.streams.count { it.dscp == 34 && it.maxDelay == StreamClass.HD.maxDelay && it.bandwidth == StreamClass.HD.bandwidth }
        assertTrue(hd in 60..100, "about 40 % HD, got $hd of 200")
    }

    @Test
    fun `popularity is Zipf-distributed and sources sit at a few sites`() {
        val topology = GalaxyTopologyGenerator(clusterCount = 2, meanGalaxySize = 12.0, meanClusterSize = 2.0, seed = 41L).generate()

        fun generate(settings: NetworkStateSettings) =
            NetworkStateGenerator(topology, 0.2, 60, 10.mbps, 6.0, 1.0, seed = 42L, settings = settings).generate()

        val zipf = generate(NetworkStateSettings(countDeviation = 0.0, popularityExponent = 1.0))
        val flat = generate(NetworkStateSettings(countDeviation = 0.0, popularityExponent = 0.0))
        val zipfCounts = zipf.streams.map { it.intent!!.receivers.size }.sorted()
        val flatCounts = flat.streams.map { it.intent!!.receivers.size }.sorted()
        assertTrue(flatCounts.last() <= 10, "equal popularity: every stream near the mean of 6: $flatCounts")
        assertTrue(zipfCounts.last() >= 5 * zipfCounts[zipfCounts.size / 2], "a few streams are much more popular: $zipfCounts")
        assertEquals(2, zipfCounts.first(), "the long tail has the fewest receivers")

        val components = componentsOf(Routing(topology))
        val sourceRouters = zipf.streams.map { it.intent!!.sourcePort.routerId }.toSet()
        assertTrue(
            sourceRouters.groupBy { components.getValue(it) }.values.all { it.size <= 2 },
            "two source sites per component: $sourceRouters",
        )
        val anywhere = generate(NetworkStateSettings(sourceSites = 0)).streams.map { it.intent!!.sourcePort.routerId }.toSet()
        assertTrue(anywhere.size > sourceRouters.size, "without sites, sources spread over many routers")
    }

    @Test
    fun `a given routing gives the same state and keeps its matrix prepared`() {
        val topology = GalaxyTopologyGenerator(clusterCount = 2, meanGalaxySize = 8.0, meanClusterSize = 2.0, seed = 81L).generate()
        val routing = Routing(topology)

        fun state(routing: Routing?) = NetworkStateGenerator(topology, 0.5, 10, 20.mbps, 4.0, 2.0, seed = 82L, routing = routing).generate()
        val shared = state(routing)
        assertEquals(state(null), shared)
        assertSame(shared.backgroundMatrix, assertNotNull(routing.preparedMatrix).first)
    }

    @Test
    fun `a given routing must fit the generator`() {
        val topology = GalaxyTopologyGenerator(clusterCount = 1, meanGalaxySize = 8.0, meanClusterSize = 1.0, seed = 81L).generate()
        val other = GalaxyTopologyGenerator(clusterCount = 1, meanGalaxySize = 8.0, meanClusterSize = 1.0, seed = 82L).generate()
        listOf(
            Routing(other),
            Routing(topology, failedLinks = setOf(topology.links.first().id)),
            Routing(topology, failedRouters = setOf(topology.routers.first().id)),
            Routing(topology, tieBreak = EcmpTieBreak.FLOW_HASH),
        ).forEach { routing ->
            assertFailsWith<IllegalArgumentException> {
                NetworkStateGenerator(topology, 0.5, 1, 20.mbps, 4.0, 2.0, seed = 82L, routing = routing)
            }
        }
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
        settings = UNIFORM,
    )

    @Test
    fun `background follows its class mix and stays within shaped queues`() {
        val topology = GalaxyTopologyGenerator(clusterCount = 2, meanGalaxySize = 8.0, meanClusterSize = 2.0, seed = 81L).generate()
        val state = NetworkStateGenerator(topology, 0.5, 10, 20.mbps, 4.0, 2.0, seed = 82L).generate()
        val byClass = HashMap<String, Long>()
        var total = 0L
        state.interfaceLoads.forEach { (ref, load) ->
            val router = topology.router(ref.routerId)
            val iface = topology.interfaceAt(ref)
            val qos = router.qosOf(iface)
            total += load.backgroundTraffic.bitsPerSecond
            load.backgroundByQueue.forEach { (queueId, traffic) ->
                byClass.merge(qos.queue(queueId).name, traffic.rate.bitsPerSecond, Long::plus)
                val queue = qos.queue(queueId)
                if (queue.isShaped && queueId != qos.defaultQueueId) {
                    assertTrue(traffic.rate <= queue.shapedRate(iface.egressRate) * 0.5, "$ref queue $queueId: ${traffic.rate}")
                }
            }
        }
        val share = byClass.mapValues { it.value.toDouble() / total }
        // Access routers map more markings to the business and video queues; the mix stays close to the profile.
        assertTrue(share.getValue("best-effort") in 0.68..0.76, "$share")
        assertTrue(share.getValue("business") in 0.15..0.22, "$share")
        assertTrue(share.getValue("multicast-video") in 0.04..0.09, "$share")
        assertTrue(share.getValue("network-control") in 0.02..0.05, "$share")

        // Classes whose marking no queue takes are best effort; a class too big for its shaped queue spills there too.
        val custom =
            NetworkStateGenerator(
                topology,
                0.5,
                10,
                20.mbps,
                4.0,
                2.0,
                seed = 82L,
                settings =
                    NetworkStateSettings(
                        backgroundClasses = listOf(BackgroundClass("scavenger", dscp = 8, share = 0.5), BackgroundClass("voice", 46, 0.5)),
                    ),
            ).generate()
        custom.interfaceLoads
            .filter { (ref, load) ->
                load.backgroundTraffic > Bandwidth.ZERO &&
                    topology.router(ref.routerId).qosOf(topology.interfaceAt(ref)).name == "default-4q"
            }.forEach { (ref, load) ->
                val iface = topology.interfaceAt(ref)
                val control = topology.router(ref.routerId).qosOf(iface).queue(3)
                val limit = control.shapedRate(iface.egressRate) * 0.5
                assertEquals(minOf(limit, load.backgroundByQueue.getValue(3).rate), load.backgroundByQueue.getValue(3).rate)
                assertTrue(load.backgroundByQueue.keys.all { it == 0 || it == 3 }, "$ref: ${load.backgroundByQueue.keys}")
                assertEquals(
                    load.backgroundTraffic,
                    load.backgroundByQueue.values
                        .map { it.rate }
                        .reduce(Bandwidth::plus),
                )
            }
        assertFailsWith<IllegalArgumentException> { NetworkStateSettings(backgroundClasses = emptyList()) }
        assertFailsWith<IllegalArgumentException> { NetworkStateSettings(shapedQueueBackgroundShare = 1.5) }
        assertFailsWith<IllegalArgumentException> { BackgroundClass("x", 64, 1.0) }
        assertFailsWith<IllegalArgumentException> { BackgroundClass("x", 0, 0.0) }
        assertFailsWith<IllegalArgumentException> { BackgroundClass(" ", 0, 1.0) }
    }

    @Test
    fun `shared-tree receivers are chosen for the branches of the shared tree`() {
        // Shortest paths run s -> x -> {a, b}; a and b join the RP directly, x joins it through s.
        // Receivers {a, b, rp} branch twice on the source tree (x, s) but once on the shared tree (rp, fan-out 3);
        // counted on the shared tree, the third receiver after {a, b} is x (branches at rp and s).
        val topology =
            network(
                TestLink("s", "x", metric = 1),
                TestLink("x", "a", metric = 1),
                TestLink("x", "b", metric = 1),
                TestLink("s", "rp", metric = 2),
                TestLink("rp", "a", metric = 3),
                TestLink("rp", "b", metric = 3),
                edgePorts = 1,
                rendezvousPoints = setOf("rp"),
            )
        val fromS =
            (1L..80L)
                .map { seed ->
                    seed to
                        MulticastTreePlanner(topology, Random(seed), sharedTreeProbability = 1.0)
                            .plan(subscriberTarget = 1, replicationTarget = 2, flow = FLOW)
                }.filter { (_, plan) -> plan.source == edge("s") }
        assertTrue(fromS.size >= 5, "${fromS.size} plans start at s")
        fromS.forEach { (seed, plan) ->
            assertEquals("rp", plan.rendezvousPoint)
            assertEquals(2, plan.forwarding.count { it.fanOut > 1 }, "seed $seed: receivers ${plan.receivers}")
        }
    }

    @Test
    fun `audiences differ by class and receivers concentrate on line-up sites`() {
        val topology = GalaxyTopologyGenerator(clusterCount = 2, meanGalaxySize = 10.0, meanClusterSize = 2.0, seed = 91L).generate()

        fun generate(siteAffinity: Double) =
            NetworkStateGenerator(
                topology,
                0.3,
                200,
                20.mbps,
                12.0,
                1.0,
                seed = 92L,
                settings = NetworkStateSettings(siteAffinity = siteAffinity),
            ).generate()

        val lineUps = generate(1.0)
        // Classes are told apart by their delay budgets: TV 100-150 ms, contribution 10 ms, market data 1 ms.
        val receivers =
            lineUps.streams.groupBy { (it.maxDelay!!.inWholeMilliseconds >= 50) }.mapValues { (_, s) ->
                s.map { it.intent!!.receivers.size }.average()
            }
        assertTrue(receivers.getValue(false) < 0.5 * receivers.getValue(true), "niche vs TV receivers: $receivers")

        fun topShare(state: NetworkState) =
            state.streams
                .flatMap { it.intent!!.receivers }
                .groupingBy { it }
                .eachCount()
                .values
                .max()
                .toDouble() / state.streams.size
        val independent = generate(0.0)
        assertTrue(
            topShare(lineUps) > 0.4 && topShare(lineUps) > 1.5 * topShare(independent),
            "busiest site carries ${topShare(lineUps)} of the streams with line-ups, ${topShare(independent)} without",
        )
        assertFailsWith<IllegalArgumentException> { NetworkStateSettings(siteAffinity = -1.0) }
        assertFailsWith<IllegalArgumentException> { StreamClass.HD.copy(audience = 0.0) }
    }

    @Test
    fun `viewers follow site sizes and stream appeal`() {
        val topology = GalaxyTopologyGenerator(clusterCount = 2, meanGalaxySize = 10.0, meanClusterSize = 2.0, seed = 93L).generate()
        val state = NetworkStateGenerator(topology, 0.3, 200, 20.mbps, 8.0, 1.0, seed = 94L).generate()
        val viewers = state.streams.flatMap { s -> s.intent!!.receivers.map { it to s.intent.viewersAt(it) } }
        assertTrue(viewers.all { it.second >= 1 })

        // Viewers per site are subscribers x 1 % x appeal. Appeal averages 1 over streams, but popular streams also have
        // more receivers, so per receiver it averages more: streams with many receivers have more viewers per subscriber.
        fun viewersPerSubscriber(streams: List<MulticastStream>) =
            streams.sumOf { it.intent!!.totalViewers }.toDouble() /
                streams.sumOf { s -> s.intent!!.receivers.sumOf { topology.interfaceAt(it).subscribers } }
        val byReach = state.streams.sortedBy { it.intent!!.receivers.size }
        val niche = viewersPerSubscriber(byReach.take(byReach.size / 4))
        val popular = viewersPerSubscriber(byReach.takeLast(byReach.size / 4))
        assertTrue(popular > 2 * niche, "viewers per subscriber: popular streams $popular, niche $niche")
        assertTrue(viewersPerSubscriber(state.streams) in 0.005..0.05, "${viewersPerSubscriber(state.streams)}")
        // Large sites have more viewers per stream than small ones, and carry more streams.
        val bySize = viewers.sortedBy { topology.interfaceAt(it.first).subscribers }
        val small = bySize.take(bySize.size / 4).map { it.second }.average()
        val large = bySize.takeLast(bySize.size / 4).map { it.second }.average()
        assertTrue(large > 3 * small, "viewers per stream: large sites $large, small $small")
        val busiest =
            viewers
                .groupingBy { it.first }
                .eachCount()
                .maxBy { it.value }
                .key
        val sizes =
            topology.routers
                .flatMap { r -> r.interfaces.filter { topology.linkAt(r.ref(it.name)) == null } }
                .map { it.subscribers }
                .sorted()
        assertTrue(topology.interfaceAt(busiest).subscribers >= sizes[sizes.size * 3 / 4], "the busiest site is a large one")
        assertFailsWith<IllegalArgumentException> { NetworkStateSettings(meanViewingShare = 1.5) }
    }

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

    private companion object {
        val FLOW = FlowKey("2001:db8::1", "ff3e::1")

        /** One stream class, equal popularity, sources and receivers anywhere: streams vary only around the given means. */
        val UNIFORM =
            NetworkStateSettings(
                streamClasses = listOf(StreamClass("uniform", 1.0, 1.mbps, dscp = 34, maxDelay = 5.milliseconds)),
                popularityExponent = 0.0,
                sourceSites = 0,
                siteAffinity = 0.0,
            )
    }
}

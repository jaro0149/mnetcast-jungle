package sk.open.mnetcast.jungle.simulator.runtime

import sk.open.mnetcast.jungle.simulator.model.CongestionManagement
import sk.open.mnetcast.jungle.simulator.model.InterfaceRef
import sk.open.mnetcast.jungle.simulator.model.Link
import sk.open.mnetcast.jungle.simulator.model.NetworkInterface
import sk.open.mnetcast.jungle.simulator.model.QosPolicy
import sk.open.mnetcast.jungle.simulator.model.QueueConfig
import sk.open.mnetcast.jungle.simulator.model.Router
import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.model.ServiceRates
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.DataSize
import sk.open.mnetcast.jungle.simulator.units.PacketRate
import sk.open.mnetcast.jungle.simulator.units.bytes
import sk.open.mnetcast.jungle.simulator.units.sum
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicReferenceArray
import kotlin.math.sqrt
import kotlin.time.Duration
import kotlin.time.Duration.Companion.nanoseconds
import kotlin.time.Duration.Companion.seconds

/*
 * Delay, loss and QoS checks of a multicast stream along its distribution tree.
 *
 * The delay of one hop (router + the link behind its egress port) is
 *
 *   Router.transitDelay           forwarding latency, fabric latency, egress serialization
 * + queueing                      egress queue, for the stream and everything sharing its queue
 * + Link.delay                    propagation + transmission equipment
 *
 * and a receiver's delay is the sum over the hops from the router where the stream enters to the
 * port towards the receiver. The fixed part (transit + link) is the delay of a packet that never
 * waits; queueing is given as an expected value and as bounds on top of it.
 */

/** How serious a [QosFinding] is. */
enum class Severity {
    /** The stream is delivered, but not as the policy intends, or part of its behaviour is not modelled. */
    WARNING,

    /** Packets of the stream are dropped, or its delay is unbounded or over its budget. */
    ERROR,
}

/**
 * What a [QosFinding] is about, and what its [QosFinding.magnitude] means. Loss rates are fractions of the
 * stream's packets lost at the finding's place, in `0..1`; they are the same values as in [HopDelay.losses].
 */
enum class FindingCode {
    /** The DSCP is not classified by the egress policy; the default queue is used. Magnitude 0. */
    UNCLASSIFIED_DSCP,

    /** The queue uses WRED (early drops) or ECN (ignored by UDP); early drops are not quantified. Magnitude 0. */
    EARLY_DROP,

    /** Packets are larger than the egress MTU and dropped. Magnitude: loss rate 1. */
    MTU_EXCEEDED,

    /** The egress port is offered more than its rate. Who loses is decided per queue ([QUEUE_OVERLOAD]). Magnitude: utilization − 1. */
    EGRESS_OVERLOAD,

    /** The ingress port receives more than its speed; the excess is dropped from all traffic alike. Magnitude: loss rate. */
    INGRESS_OVERLOAD,

    /** The queue's traffic exceeds the rate it actually gets ([HopDelay.serviceRate]). Magnitude: loss rate. */
    QUEUE_OVERLOAD,

    /**
     * The queue's traffic exceeds its guaranteed rate ([HopDelay.guaranteedServiceRate]), or the queue can be
     * starved: it is served only thanks to capacity other queues leave idle. Magnitude: the share of its traffic
     * above the guarantee, `(rate − guaranteed) / rate`.
     */
    GUARANTEE_EXCEEDED,

    /** The queue's combined burst exceeds its effective depth. Magnitude: loss rate (see [HopDelay.losses]). */
    BUFFER_OVERFLOW,

    /** The router's fabric drops multicast on the hop's way between engines. Magnitude: loss rate. */
    FABRIC_LOSS,

    /** The router's replication rate or throughput is exceeded. Magnitude: loss rate. */
    REPLICATION_OVERLOAD,

    /** The router's multicast state tables are full and the stream was not installed. Magnitude: loss rate 1. */
    STATE_TABLE_FULL,

    /** The router's forwarding rate is exceeded. Magnitude: loss rate. */
    FORWARDING_OVERLOAD,

    /** The stream's forwarding entries form a loop with no entry point. Magnitude: loss rate 1. */
    NO_ENTRY_POINT,

    /** Copies return to a router already on their path. Magnitude: loss rate 1 for the branch. */
    FORWARDING_LOOP,

    /** Copies go to a router without forwarding state for the stream. Magnitude: loss rate 1 for the branch. */
    NO_FORWARDING_STATE,

    /** Copies arrive on another interface than the next router accepts the stream on. Magnitude: loss rate 1 for the branch. */
    RPF_FAILURE,

    /** A receiver of the [MulticastStream.intent] is not reached by the tree. Magnitude: loss rate 1. */
    RECEIVER_UNREACHED,

    /** A receiver's delay bound exceeds [MulticastStream.maxDelay]. Magnitude: `bound / budget − 1` (infinite if unbounded). */
    BUDGET_EXCEEDED,
}

/**
 * One problem found by [endToEndDelay].
 *
 * @property code what the problem is; also defines the meaning of [magnitude].
 * @property severity how serious it is.
 * @property at the interface where it happens: usually an ingress or egress port of a hop.
 * @property magnitude size of the problem, see [FindingCode].
 * @property affectedReceivers receiver ports reached through the place of the problem (for receivers that
 * are not reached at all, see [FindingCode.RECEIVER_UNREACHED]).
 * @property message human-readable description.
 */
data class QosFinding(
    val code: FindingCode,
    val severity: Severity,
    val at: InterfaceRef,
    val magnitude: Double,
    val affectedReceivers: Set<InterfaceRef>,
    val message: String,
) {
    override fun toString() = "$severity $code at $at: $message"
}

/**
 * Delay and loss of one hop of a stream: through router [routerId] from [ingress] to [egress], then over the
 * link behind [egress] (if any).
 *
 * @property routerId router of the hop.
 * @property ingress interface the stream arrives on.
 * @property egress interface the copy leaves on.
 * @property queue egress queue the stream is classified into on [egress].
 * @property arrivingBurst burst of the stream when it reaches this hop: its [MulticastStream.burst] plus what
 * queueing on earlier hops added.
 * @property transitDelay [Router.multicastTransitDelay] from [ingress] to [egress]: including the CPU-path latency
 * of a router that replicates in software.
 * @property queueingDelay [Router.queueingDelayBound] of [queue] at its [serviceRate]: the bound while the other
 * queues stay at their current demand; [Duration.INFINITE] if the queue is overloaded.
 * @property link link behind [egress]; `null` if [egress] is an edge port towards receivers.
 * @property guaranteedQueueingDelay the same bound at [guaranteedServiceRate]: holds whatever the other queues
 * do; [Duration.INFINITE] if the traffic exceeds the guarantee.
 * @property expectedQueueingDelay typical wait in [queue]: an M/D/1 wait at [serviceRate], half the stream's own
 * arriving burst, and the expected wait for a frame of another queue being sent; at most the time to drain a
 * full queue and at most [queueingDelay]. [Duration.INFINITE] only if the queue gets no service at all.
 * @property queueingDelayDeviation estimated standard deviation of the wait: about the M/D/1 wait itself, the
 * spread of a uniform position in the own burst, and of the occasional wait behind another queue's frame. A
 * queue that stays full has a long but steady wait. At most [queueingDelay].
 * @property serviceRate rate [queue] actually gets ([Router.workConservingServiceRate]).
 * @property guaranteedServiceRate rate [queue] is guaranteed ([Router.minimumServiceRate]).
 * @property losses loss rate of the stream at this hop by cause, in `0..1`; causes of the router (ingress,
 * replication, forwarding, state tables) are included in every hop of the router.
 * @property replicationSkew most the copy for [egress] waits for the router's other copies of the packet when they
 * are made one after another ([Router.replicationSkew]); zero where copies are made in parallel. Counted in full
 * in the bounds and by half in the expected delay.
 * @property replicationWait expected wait for a busy CPU on a router that replicates in software: an M/D/1 wait
 * with the router's replication utilization `ρ` (at most [MAX_CPU_UTILIZATION]) and this packet's copies as the
 * service time, `ρ s / (2 (1 − ρ))` with `s` = fan-out / [sk.open.mnetcast.jungle.simulator.model.MulticastReplication.rate];
 * zero in hardware. Counted in the expected delay, not in the bounds: CPU scheduling has no worst case.
 * @property replicationDeviation standard deviation of the hop's replication delay: the copy's place among copies
 * made one after another (uniform over [replicationSkew]), and in software the CPU path's own spread
 * ([sk.open.mnetcast.jungle.simulator.model.MulticastReplication.softwareJitter]) and the spread of [replicationWait] (about the
 * wait itself).
 */
data class HopDelay(
    val routerId: RouterId,
    val ingress: String,
    val egress: String,
    val queue: QueueConfig,
    val arrivingBurst: DataSize,
    val transitDelay: Duration,
    val queueingDelay: Duration,
    val link: Link?,
    val guaranteedQueueingDelay: Duration,
    val expectedQueueingDelay: Duration,
    val queueingDelayDeviation: Duration,
    val serviceRate: Bandwidth,
    val guaranteedServiceRate: Bandwidth,
    val losses: Map<FindingCode, Double>,
    val replicationSkew: Duration = Duration.ZERO,
    val replicationWait: Duration = Duration.ZERO,
    val replicationDeviation: Duration = Duration.ZERO,
) {
    /** [egress] as a global reference. */
    val egressRef: InterfaceRef get() = InterfaceRef(routerId, egress)

    /** [Link.delay] of [link]; zero at an edge port. */
    val linkDelay: Duration get() = link?.delay ?: Duration.ZERO

    /** Delay of a packet that does not wait in the queue: [transitDelay] + [linkDelay]. */
    val fixedDelay: Duration get() = transitDelay + linkDelay

    /** Upper bound of the hop's delay: [fixedDelay] + [replicationSkew] + [queueingDelay]. */
    val delayBound: Duration get() = fixedDelay + replicationSkew + queueingDelay

    /** Loss rate of the stream at this hop over all causes: `1 − Π(1 − loss)`. */
    val lossRate: Double get() = combinedLoss(losses.values)
}

/**
 * Path of a stream from the router where it enters to one receiver port.
 *
 * @property receiver edge port the last hop sends the stream out of.
 * @property hops hops in order from the first router; the last one's [HopDelay.egress] is [receiver].
 */
data class ReceiverPath(
    val receiver: InterfaceRef,
    val hops: List<HopDelay>,
) {
    // The sums are computed once (a path is immutable); every delay figure below starts from them.

    /** Delay of a packet that never waits: the sum of [HopDelay.fixedDelay]. */
    val fixedDelay: Duration = hops.fold(Duration.ZERO) { sum, hop -> sum + hop.fixedDelay }

    /** Most a packet can wait in queues at the current load: the sum of [HopDelay.queueingDelay]. */
    val queueingDelay: Duration = hops.fold(Duration.ZERO) { sum, hop -> sum + hop.queueingDelay }

    /** Most the copies wait for other copies of the same packet: the sum of [HopDelay.replicationSkew]. */
    val replicationSkew: Duration = hops.fold(Duration.ZERO) { sum, hop -> sum + hop.replicationSkew }

    /**
     * Upper bound of the end-to-end delay: [fixedDelay] + [replicationSkew] + [queueingDelay]; [Duration.INFINITE]
     * if a queue is overloaded.
     */
    val delayBound: Duration get() = fixedDelay + replicationSkew + queueingDelay

    /**
     * Upper bound that holds whatever other queues do: [fixedDelay] + [replicationSkew] + the sum of
     * [HopDelay.guaranteedQueueingDelay].
     */
    val guaranteedDelayBound: Duration get() = hops.fold(fixedDelay + replicationSkew) { sum, hop -> sum + hop.guaranteedQueueingDelay }

    /**
     * Typical end-to-end delay: [fixedDelay] + half the [replicationSkew] (a copy's place among the others is
     * arbitrary) + the sum of [HopDelay.expectedQueueingDelay] and [HopDelay.replicationWait].
     */
    val expectedDelay: Duration
        get() = hops.fold(fixedDelay + replicationSkew / 2) { sum, hop -> sum + hop.expectedQueueingDelay + hop.replicationWait }

    /**
     * Estimated delay variation, p99 − p50 of the end-to-end delay. The waits of the hops add up, so their spread
     * is about normal, and p99 − p50 = 2.33 sigma:
     *
     * - queues: `sigma = sqrt(sum of HopDelay.queueingDelayDeviation²)`, at most the [queueingDelay] bound;
     * - replication: `sigma = sqrt(sum of HopDelay.replicationDeviation²)` (place among sequential copies, CPU path);
     *
     * the two parts are independent and add as `sqrt(a² + b²)`. [Duration.INFINITE] if a queue gets no service.
     */
    val jitter: Duration
        get() {
            if (hops.any { it.expectedQueueingDelay.isInfinite() }) return Duration.INFINITE
            val queues = minOf((rootSumOfSquares(hops.map { it.queueingDelayDeviation }) * P99_MINUS_P50).nanoseconds, queueingDelay)
            val replication = rootSumOfSquares(hops.map { it.replicationDeviation }) * P99_MINUS_P50
            return rootSumOfSquares(listOf(queues, replication.nanoseconds)).nanoseconds
        }

    /** Fraction of the stream's packets lost on the way: `1 − Π(1 − hop loss)` over [hops]. */
    val lossRate: Double get() = combinedLoss(hops.map { it.lossRate })
}

/**
 * How well one receiver gets a stream: continuous figures for a reward, from its [ReceiverPath] or, if the tree
 * does not reach it, with full loss.
 *
 * @property receiver the receiver port.
 * @property reached `false` for a receiver of the [MulticastStream.intent] that the tree does not reach.
 * @property fixedDelay [ReceiverPath.fixedDelay]; [Duration.INFINITE] if not [reached].
 * @property expectedDelay [ReceiverPath.expectedDelay]; [Duration.INFINITE] if not [reached].
 * @property delayBound [ReceiverPath.delayBound]; may be [Duration.INFINITE], so not suited as a reward directly.
 * @property guaranteedDelayBound [ReceiverPath.guaranteedDelayBound].
 * @property jitter [ReceiverPath.jitter]; zero if not [reached].
 * @property lossRate [ReceiverPath.lossRate]; 1 if not [reached].
 * @property budgetMargin [MulticastStream.maxDelay] − [expectedDelay] (negative = over budget); `null` without a
 * budget or if not [reached].
 * @property viewers subscribers watching the stream behind [receiver] ([MulticastIntent.viewersAt]; 1 for streams
 * without an intent): the weight of this receiver in a reward.
 */
data class ReceiverQuality(
    val receiver: InterfaceRef,
    val reached: Boolean,
    val fixedDelay: Duration,
    val expectedDelay: Duration,
    val delayBound: Duration,
    val guaranteedDelayBound: Duration,
    val jitter: Duration,
    val lossRate: Double,
    val budgetMargin: Duration?,
    val viewers: Int = 1,
) {
    /** `true` if reached within the budget (or without one). */
    val withinBudget: Boolean get() = reached && (budgetMargin == null || !budgetMargin.isNegative())

    companion object {
        /** Quality of the receiver at the end of [path], against [maxDelay], watched by [viewers]. */
        fun of(
            path: ReceiverPath,
            maxDelay: Duration?,
            viewers: Int = 1,
        ) = ReceiverQuality(
            receiver = path.receiver,
            reached = true,
            fixedDelay = path.fixedDelay,
            expectedDelay = path.expectedDelay,
            delayBound = path.delayBound,
            guaranteedDelayBound = path.guaranteedDelayBound,
            jitter = path.jitter,
            lossRate = path.lossRate,
            budgetMargin = maxDelay?.let { it - path.expectedDelay },
            viewers = viewers,
        )

        /** Quality of a [receiver] the tree does not reach, watched by [viewers]. */
        fun unreached(
            receiver: InterfaceRef,
            viewers: Int = 1,
        ) = ReceiverQuality(
            receiver = receiver,
            reached = false,
            fixedDelay = Duration.INFINITE,
            expectedDelay = Duration.INFINITE,
            delayBound = Duration.INFINITE,
            guaranteedDelayBound = Duration.INFINITE,
            jitter = Duration.ZERO,
            lossRate = 1.0,
            budgetMargin = null,
            viewers = viewers,
        )
    }
}

/**
 * Result of [endToEndDelay] for one stream.
 *
 * @property streamId [MulticastStream.id].
 * @property maxDelay the stream's delay budget ([MulticastStream.maxDelay]).
 * @property receivers one path per receiver port reached by the tree.
 * @property findings problems found on the way, errors and warnings, in the order found.
 * @property quality one entry per receiver: those in [receivers], then the receivers of the
 * [MulticastStream.intent] that the tree does not reach.
 */
data class StreamDelayReport(
    val streamId: String,
    val maxDelay: Duration?,
    val receivers: List<ReceiverPath>,
    val findings: List<QosFinding>,
    val quality: List<ReceiverQuality>,
) {
    /** Largest [ReceiverPath.delayBound]; zero if there are no receivers. */
    val worstCaseDelay: Duration get() = receivers.maxOfOrNull { it.delayBound } ?: Duration.ZERO

    /** Smallest [ReceiverPath.fixedDelay]: the fastest any receiver can get a packet. Zero if there are no receivers. */
    val bestCaseDelay: Duration get() = receivers.minOfOrNull { it.fixedDelay } ?: Duration.ZERO

    /** Mean [ReceiverQuality.lossRate] over [quality]; zero without receivers. */
    val meanLossRate: Double get() = quality.map { it.lossRate }.average().takeIf { it.isFinite() } ?: 0.0

    /** Viewers of the stream: the sum of [ReceiverQuality.viewers]. */
    val viewers: Int get() = quality.sumOf { it.viewers }

    /** Viewers' worth of lost stream: `sum of viewers x lossRate` over [quality]. */
    val lostViewers: Double get() = quality.sumOf { it.viewers * it.lossRate }

    /** Viewers not getting the stream within its budget ([ReceiverQuality.withinBudget]), unreached ones included. */
    val viewersOverBudget: Int get() = quality.filter { !it.withinBudget }.sumOf { it.viewers }

    /** Findings of [Severity.ERROR]. */
    val errors: List<QosFinding> get() = findings.filter { it.severity == Severity.ERROR }

    /** `true` if there is no error: every receiver gets the stream within its budget, without drops. */
    val isCompliant: Boolean get() = errors.isEmpty()
}

/**
 * Computes the delay and loss of stream [streamId] to each of its receivers and checks every hop.
 *
 * **Path.** The tree is walked from each forwarding entry whose incoming interface is not fed by
 * another entry (the router where the stream enters). An outgoing interface with a link leads to the
 * next router; one without a link is a receiver port and ends a [ReceiverPath]. Delays run from the last
 * bit arriving at the first router to the last bit leaving the receiver port; the links from the source
 * and to the receiver hosts are not modelled.
 *
 * **Queueing per hop** ([HopDelay]). The stream's queue on the egress port carries the other streams
 * ([NetworkState.streamsInQueue]), the background ([NetworkState.backgroundInQueue]) and this stream with its
 * burst grown on earlier hops. The queue is served at the rate it actually gets while the other queues offer
 * their current demand ([Router.workConservingServiceRate]); the bounds at that rate and at the guaranteed rate
 * ([Router.minimumServiceRate]) and an expected wait are computed. After a hop the stream's burst grows by
 * `bandwidth x queueingDelay`; the other streams in the queue bring the bursts they have grown on their own way
 * there ([StreamDelivery.burstAt]). A stream's [MulticastStream.peakRate] counts on the router where it enters
 * ([MulticastStream.entryPoints]); behind it the stream may have been queued, so its peak rate is the rate its
 * upstream queue sends at (port speed, port shaper or queue shaper, the lowest) or the speed of the port it
 * arrives on. Copies made one after another (software or ingress replication) wait for each other
 * ([HopDelay.replicationSkew]).
 *
 * **Loss per hop** ([HopDelay.losses]), by cause, as the fraction of the stream's packets dropped:
 *
 * | Cause                    | Loss rate                                                                    |
 * |--------------------------|------------------------------------------------------------------------------|
 * | ingress port overloaded  | `1 − speed / receive demand`, all arriving traffic alike                     |
 * | queue overloaded         | `1 − service rate / queue traffic`                                           |
 * | buffer overflow          | `(burst − depth) / burst`: a greedy source loses the excess of every full burst |
 * | fabric                   | the multicast loss of the engines' fabric links and the core, as a share of their multicast |
 * | replication, forwarding  | `1 − capacity / demand` of the router                                        |
 * | state tables full        | 1 for streams that do not fit; streams are installed in [NetworkState.streams] order |
 * | MTU exceeded             | 1                                                                            |
 *
 * A receiver loses `1 − Π(1 − hop loss)` over its path ([ReceiverPath.lossRate]).
 *
 * **Dropped packets do not load later hops.** Every stream counts on a hop only with the share of its packets
 * that get there ([NetworkState.delivery]): queues, ports, replication, forwarding and fabric see the traffic
 * left after the losses upstream. Since losses depend on that load and the load on losses, all streams are
 * analysed together until the shares settle. The result is kept with the state (per topology object), so
 * [endToEndDelay] of further streams, [endToEndDelays], [NetworkState.delivery] and
 * [NetworkState.networkSummary] of the same state reuse it.
 *
 * **Bursts behind losses.** The stream's burst grows on each hop by its carried rate (what is left of it) x the
 * queueing delay, and is at most the depth of the queue it leaves: what exceeded the depth was dropped there.
 *
 * **Bursts of competing streams.** Each stream's grown burst at every queue is part of the same fixed point:
 * a round uses the bursts the other streams had in the previous one. Bursts depend on queueing delays and
 * those on the bursts of everyone in the queue, also around cycles of streams that delay each other; the
 * depth cap keeps that bounded.
 *
 * **Checks**, reported as [QosFinding]s with a [FindingCode], a magnitude and the receivers they affect:
 *
 * | Check                                                           | Code                 | Severity |
 * |-----------------------------------------------------------------|----------------------|----------|
 * | DSCP not classified by the egress policy (default queue used)   | UNCLASSIFIED_DSCP    | WARNING  |
 * | queue uses WRED (early drops) or ECN (UDP ignores marks)        | EARLY_DROP           | WARNING  |
 * | packet larger than the egress MTU                               | MTU_EXCEEDED         | ERROR    |
 * | egress port demand above its rate                               | EGRESS_OVERLOAD      | WARNING  |
 * | ingress port overloaded ([NetworkState.ingressUtilization] > 1) | INGRESS_OVERLOAD     | ERROR    |
 * | queue traffic above the rate it actually gets                   | QUEUE_OVERLOAD       | ERROR    |
 * | queue traffic above its guaranteed rate, or queue can be starved | GUARANTEE_EXCEEDED  | WARNING  |
 * | queue's combined burst larger than its effective depth          | BUFFER_OVERFLOW      | ERROR    |
 * | fabric links or core drop multicast ([FabricDemand])            | FABRIC_LOSS          | ERROR    |
 * | replication demand above the router's replication rate/throughput | REPLICATION_OVERLOAD | ERROR  |
 * | stream not installed: multicast state tables full ([NetworkState.multicastStateOverflows]) | STATE_TABLE_FULL | ERROR |
 * | packet rate above the router's forwarding rate ([NetworkState.forwardingDemand]) | FORWARDING_OVERLOAD | ERROR |
 * | entries form a loop without entry point                         | NO_ENTRY_POINT       | ERROR    |
 * | copies return to a router on their path                         | FORWARDING_LOOP      | ERROR    |
 * | copies sent to a router without state                           | NO_FORWARDING_STATE  | ERROR    |
 * | copies arrive on the wrong interface (RPF)                      | RPF_FAILURE          | ERROR    |
 * | receiver of the [MulticastStream.intent] not reached by the tree | RECEIVER_UNREACHED  | ERROR    |
 * | receiver's delay bound above [MulticastStream.maxDelay]         | BUDGET_EXCEEDED      | ERROR    |
 *
 * Example:
 * ```
 * val report = state.endToEndDelay(topo, "tv-ch1")
 * report.quality.forEach { println("${it.receiver}: ${it.expectedDelay} (bound ${it.delayBound}), loss ${it.lossRate}") }
 * report.findings.filter { it.code == FindingCode.QUEUE_OVERLOAD }.forEach(::println)
 * ```
 *
 * @throws NoSuchElementException if there is no stream [streamId], or the snapshot refers to routers or
 * interfaces not in [topology] (see [NetworkState.validateAgainst]).
 */
fun NetworkState.endToEndDelay(
    topology: Topology,
    streamId: String,
): StreamDelayReport {
    val index = streams.indexOfFirst { it.id == streamId }
    if (index < 0) throw NoSuchElementException("No stream '$streamId'")
    return settle(topology).reports[index]
}

/** [endToEndDelay] of every stream, in the order of [NetworkState.streams]. */
fun NetworkState.endToEndDelays(topology: Topology): List<StreamDelayReport> = settle(topology).reports

/**
 * The share of each stream that reaches each point of its tree ([StreamDelivery]) after the losses found by
 * [endToEndDelay]: a stream's share behind a hop is its share before it times `1 − loss` of the hop. Packets
 * of a branch that ends in a loop, RPF failure or router without state reach nothing behind it.
 *
 * The delivery also holds the burst each stream brings into each queue ([StreamDelivery.burstAt]).
 *
 * Losses depend on the load and the load on the losses upstream, and bursts on the queueing caused by the
 * other streams' bursts, so this is a fixed point: starting from the offered load and initial bursts, all
 * streams are analysed with the shares and bursts of the previous round (averaged from the second round on,
 * against oscillation) until no share moves by more than 1e-6 and no burst by more than that fraction (or one
 * byte), or for at most 50 rounds. Without losses and with every stream in one hop's queues only, it takes one
 * round; streams over several hops take at least two.
 *
 * Pass the result to the demand functions of [NetworkState] for the load that actually arrives, e.g.
 * `state.egressUtilization(topology, ref, state.delivery(topology))`.
 */
fun NetworkState.delivery(topology: Topology): StreamDelivery = settle(topology).delivery

/** Result of [settle]: the shares and the reports computed with them. */
private class Settled(
    override val delivery: StreamDelivery,
    val reports: List<StreamDelayReport>,
) : Delivered

/** Runs the analysis of all streams to the fixed point of their shares; see [delivery]. */
private fun NetworkState.settle(topology: Topology): Settled = evaluated(topology) { settleUncached(topology) }

private fun NetworkState.settleUncached(topology: Topology): Settled {
    val evaluation = Evaluation(this, topology)
    var current = startingDelivery(topology)
    var lastDistance = Double.MAX_VALUE
    for (round in 0 until MAX_DELIVERY_ROUNDS) {
        val context = evaluation.round(current)
        val analyses = streams.map { StreamDelayAnalysis(context, it) }
        // Each analysis also measures its own change against the round's delivery, on the same thread. Reports
        // are built only for the round that settles.
        val changes = analyses.runAll { it.walk().changeFrom(context.delivery) }
        val next = StreamDelivery(analyses.associate { it.streamId to it.shares })
        val distance = changes.maxOrNull() ?: 0.0
        if (distance <= DELIVERY_TOLERANCE) return Settled(current, analyses.runAll { it.report() })
        current = if (round == 0 || distance <= lastDistance * FAST_CONVERGENCE) next else current.averagedWith(next, streams)
        lastDistance = distance
    }
    val context = evaluation.round(current)
    return Settled(current, streams.map { StreamDelayAnalysis(context, it) }.runAll { it.walk().report() })
}

/**
 * Runs [run] on every analysis, in parallel ([parallelMap]): within a round the analyses only read the previous
 * round's delivery and the shared memos (concurrent maps of values that do not depend on who computes them first).
 */
private fun <T> List<StreamDelayAnalysis>.runAll(run: (StreamDelayAnalysis) -> T): List<T> = parallelMap(run)

/**
 * What the analyses of all streams of one state share, computed once per state ([Evaluation]) or once per
 * delivery round ([Round]): the streams of each queue, the installed multicast state and per-router and
 * per-port demands. Without it every stream's walk would recompute them from all streams.
 */
private class Evaluation(
    val state: NetworkState,
    val topology: Topology,
) {
    private val ports = AtomicReferenceArray<PortStatic?>(topology.interfaceRefs.size)
    private val installed = AtomicReferenceArray<Set<String>?>(topology.routers.size)

    /** [NetworkState.interfaceLoads] of each interface by number ([Topology.interfaceNumber]). */
    val interfaceLoads: Array<InterfaceLoad?> = Array(topology.interfaceRefs.size) { state.interfaceLoads[topology.interfaceRefs[it]] }

    /** The background part of [NetworkState.forwardingDemand] of each router by number ([Topology.routerNumber]). */
    val backgroundPacketRates: Array<PacketRate> = Array(topology.routers.size) { state.backgroundPacketRateAt(topology.routers[it].id) }
    private val profiles = ConcurrentHashMap<String, Array<TrafficProfile>>(MEMO_CAPACITY)
    private val plans = ConcurrentHashMap<String, StreamPlan>(MEMO_CAPACITY)
    private val installedEntries = ConcurrentHashMap<String, BooleanArray>(MEMO_CAPACITY)

    fun round(delivery: StreamDelivery) = Round(this, delivery)

    /** What does not change between rounds about the egress port numbered [port] ([Topology.interfaceNumber]). */
    fun port(port: Int): PortStatic = ports.memo(port) { PortStatic(this, topology.interfaceRefs[port]) }

    /** The topology objects along [s]'s tree. */
    fun plan(s: MulticastStream): StreamPlan = plans.memo(s.id) { StreamPlan(topology, s) }

    /**
     * Streams [router] has multicast state for: in [NetworkState.streams] order, every stream that needs state
     * there is installed if the routing entries it adds ([NetworkState.multicastRouteTable]: entries other streams
     * already installed are shared) and the outgoing interfaces it adds to them fit the route and the
     * outgoing-interface limits.
     */
    fun installedStreams(
        number: Int,
        router: Router,
    ): Set<String> =
        installed.memo(number) {
            val limits = router.hardware.replication
            val table = HashMap<MulticastRouteKey, MutableSet<String>>()
            var outgoing = 0
            val streams = HashSet<String>()
            state.streamsWithStateAt(router.id).forEach { s ->
                val routes = s.routesAt(router.id)
                val newRoutes = routes.count { (key, _) -> key !in table }
                val newOutgoing = routes.sumOf { (key, out) -> table[key]?.let { have -> out.count { it !in have } } ?: out.size }
                if (table.size + newRoutes <= limits.maxRoutes && outgoing + newOutgoing <= limits.maxOutgoingInterfaces) {
                    routes.forEach { (key, out) -> table.getOrPut(key, ::HashSet) += out }
                    outgoing += newOutgoing
                    streams += s.id
                }
            }
            streams
        }

    /**
     * [MulticastStream.profile] of [s] on router [routerId]. Where it enters the tree, with its own
     * [MulticastStream.peakRate]. Behind that it may have been queued and leaves its upstream queue in bursts, but
     * never faster than that queue sends ([QueueConfig.shapedRate] of the upstream port's
     * [NetworkInterface.egressRate]) or the port it arrives on receives: that is its peak rate there (at least its
     * bandwidth), with one packet on top.
     */
    fun profileAt(
        s: MulticastStream,
        routerId: RouterId,
    ): TrafficProfile =
        s.layout.entryIndex[routerId]?.let { profileAtEntry(s, it) }
            ?: computeProfile(s, routerId, s.entryPoints(topology).map { it.routerId }.toSet())

    /** For each entry of [s] (with [plan]): whether its router installed [s] ([installedStreams]). */
    fun installedAt(
        s: MulticastStream,
        plan: StreamPlan,
    ): BooleanArray =
        installedEntries.memo(s.id) {
            BooleanArray(s.layout.entries) { s.id in installedStreams(plan.ports.routers[it], plan.routers[it]) }
        }

    /** [profileAt] the router of [s]'s entry at position [entry] of its [StreamLayout]. */
    fun profileAtEntry(
        s: MulticastStream,
        entry: Int,
    ): TrafficProfile =
        profiles.memo(s.id) {
            val entryRouters = s.entryPoints(topology).map { it.routerId }.toSet()
            Array(s.layout.entries) { i -> computeProfile(s, s.layout.routerIds[i], entryRouters) }
        }[entry]

    private fun computeProfile(
        s: MulticastStream,
        routerId: RouterId,
        entryRouters: Set<RouterId>,
    ): TrafficProfile {
        if (routerId in entryRouters) return s.profile
        val peak = upstreamPeak(s, routerId) ?: return s.profile.withoutPeakRate()
        return s.profile.copy(peakRate = maxOf(peak, s.bandwidth), maxPacket = s.packetSize)
    }

    /** Fastest [s] can arrive at [routerId] from the router before it; `null` if it has no upstream link there. */
    private fun upstreamPeak(
        s: MulticastStream,
        routerId: RouterId,
    ): Bandwidth? {
        val incoming = s.entryAt(routerId)?.incomingRef ?: return null
        val upstream = topology.linkAt(incoming)?.otherEnd(incoming) ?: return null
        val upstreamRouter = topology.router(upstream.routerId)
        val port = upstreamRouter.interfaceNamed(upstream.interfaceName)
        val queueRate = upstreamRouter.qosOf(port).queueFor(s.dscp).shapedRate(port.egressRate)
        return minOf(queueRate, topology.interfaceAt(incoming).speed)
    }
}

/**
 * The topology objects along [stream]'s tree, by the positions of its [StreamLayout]: each entry's router, incoming
 * interface and outgoing interfaces (in [MulticastForwardingEntry.outgoing] order); each slot's interface, link
 * (`null` at an edge port), the interface at the link's other end and the position of the entry there (-1 if the
 * stream has none).
 */
private class StreamPlan(
    topology: Topology,
    stream: MulticastStream,
) {
    private val layout = stream.layout
    val ports: StreamPorts = stream.ports(topology)
    val routers: Array<Router> = Array(layout.entries) { topology.router(layout.routerIds[it]) }
    val ingress: Array<NetworkInterface> = Array(layout.entries) { routers[it].interfaceNamed(stream.forwarding[it].incoming) }
    val outgoing: Array<List<NetworkInterface>> =
        Array(layout.entries) { i -> stream.forwarding[i].outgoing.map(routers[i]::interfaceNamed) }
    val egress: Array<NetworkInterface>
    val links: Array<Link?> = Array(layout.slots) { topology.linkAt(layout.slotRefs[it]) }
    val nextRefs: Array<InterfaceRef?> = Array(layout.slots) { slot -> links[slot]?.otherEnd(layout.slotRefs[slot]) }
    val nextEntries = IntArray(layout.slots) { slot -> nextRefs[slot]?.let { layout.entryIndex[it.routerId] } ?: -1 }

    /** The QoS policy of each slot's interface ([Router.qosOf]) and the queue the stream takes there. */
    val policies: Array<QosPolicy>
    val queues: Array<QueueConfig>

    /** [Router.multicastTransitDelay] of each slot's copy. */
    val transitDelays: Array<Duration>

    /** [Router.replicationSkew] of each slot's copy. */
    val replicationSkews: Array<Duration>

    init {
        val entryOfSlot = IntArray(layout.slots)
        for (i in 0 until layout.entries) for (slot in layout.firstSlot[i] until layout.firstSlot[i + 1]) entryOfSlot[slot] = i
        egress = Array(layout.slots) { routers[entryOfSlot[it]].interfaceNamed(layout.slotNames[it]) }
        policies = Array(layout.slots) { routers[entryOfSlot[it]].qosOf(egress[it]) }
        queues = Array(layout.slots) { policies[it].queueFor(stream.dscp) }
        transitDelays =
            Array(layout.slots) {
                val e = entryOfSlot[it]
                routers[e].multicastTransitDelay(ingress[e], egress[it], stream.packetSize)
            }
        replicationSkews =
            Array(layout.slots) {
                val e = entryOfSlot[it]
                routers[e].replicationSkew(ingress[e], egress[it], outgoing[e], stream.packetSize)
            }
    }
}

/**
 * What a hop needs about egress port [ref] that stays the same during an evaluation, per queue in policy order:
 * the streams ([NetworkState.streamsInQueue]), the background ([NetworkState.backgroundInQueue]) and the smallest
 * stream packet; and the typical packet of every queue for WRR (its smallest stream packet, else the background's,
 * else the MTU).
 */
private class PortStatic(
    evaluation: Evaluation,
    val ref: InterfaceRef,
) {
    private val state = evaluation.state
    private val topology = evaluation.topology
    val router: Router = topology.router(ref.routerId)
    val egress: NetworkInterface = router.interfaceNamed(ref.interfaceName)
    val policy = router.qosOf(egress)
    val queues: List<QueueConfig> = policy.queues
    val streams: List<List<MulticastStream>>
    val background: List<TrafficProfile> = queues.map { state.backgroundInQueue(topology, ref, it.id) }
    val smallestPacket: List<DataSize?>
    val packetSizes: Map<Int, DataSize>

    /** Slot of [ref] in each stream's [StreamLayout], per queue as [streams]. */
    val slots: List<IntArray>

    /** [Evaluation.profileAt] this router of each stream, per queue as [streams]. */
    val profiles: List<List<TrafficProfile>>

    init {
        val out = state.streamsOut(ref)
        streams = queues.map { q -> out.filter { policy.queueFor(it.dscp).id == q.id } }
        slots = streams.map { inQueue -> IntArray(inQueue.size) { inQueue[it].layout.slotOf.getValue(ref) } }
        profiles = streams.map { inQueue -> inQueue.map { evaluation.profileAt(it, ref.routerId) } }
        smallestPacket = streams.map { inQueue -> inQueue.minOfOrNull { it.packetSize } }
        val backgroundPacket = state.interfaceLoads[ref]?.backgroundPacketSize
        packetSizes = queues.indices.associate { i -> queues[i].id to (smallestPacket[i] ?: backgroundPacket ?: egress.mtu.bytes) }
    }

    /** [Router.effectiveQueueDepth] of each queue. */
    val depths: List<DataSize> = queues.map { router.effectiveQueueDepth(egress, it) }

    /** [Router.nonPreemptionDelay] of each queue. */
    val nonPreemptionDelays: List<Duration> = queues.map { router.nonPreemptionDelay(egress, it) }

    /** [Router.minimumServiceRate] of each queue with its [smallestPacket]; `null` for a queue without streams. */
    val guaranteed: List<Bandwidth?> =
        queues.indices.map { i -> smallestPacket[i]?.let { router.minimumServiceRate(egress, queues[i], it) } }

    /** Position of queue [queueId] in [queues]. */
    fun indexOf(queueId: Int): Int = queues.indexOfFirst { it.id == queueId }

    /** [Router.workConservingServiceRate] of the port's queues. */
    val service = ServiceRates(router, egress)

    /** [packetSizes] in bytes, by queue position. */
    val packetSizeBytes = LongArray(queues.size) { packetSizes.getValue(queues[it].id).bytes }
}

/**
 * What a hop needs about egress port [port] in one round, per queue: the sum of its streams' profiles as they reach
 * it (each with its burst and share of the round's delivery, see [QueueAggregate]) and its rate with the
 * background.
 */
private class PortRound(
    val port: PortStatic,
    round: Round,
) {
    val aggregates: List<QueueAggregate> =
        port.streams.indices.map { q ->
            val inQueue = port.streams[q]
            QueueAggregate().apply {
                inQueue.indices.forEach { k ->
                    val s = inQueue[k]
                    val slot = port.slots[q][k]
                    add(port.profiles[q][k], round.delivery.burstAtSlot(s, slot), round.delivery.offeredAtSlot(s, slot))
                }
            }
        }

    /** Multicast sent out of the port: [NetworkState.multicastEgress] (the same integer sum, in another order). */
    val multicast: Bandwidth = Bandwidth(aggregates.sumOf { it.rate })

    /** Rate of every queue in bps, by position. */
    val demand = LongArray(port.queues.size) { i -> aggregates[i].rate + port.background[i].rate.bitsPerSecond }
}

/** The part of an [Evaluation] that depends on the [delivery] of one round. */
private class Round(
    val evaluation: Evaluation,
    val delivery: StreamDelivery,
) {
    val state: NetworkState get() = evaluation.state
    val topology: Topology get() = evaluation.topology
    private val loads = MulticastLoads(state, topology, delivery)
    private val fabric = AtomicReferenceArray<FabricDemand?>(topology.routers.size)
    private val ports = AtomicReferenceArray<PortRound?>(topology.interfaceRefs.size)

    /** [PortRound] of the egress port numbered [port] ([Topology.interfaceNumber]). */
    fun port(port: Int): PortRound = ports.memo(port) { PortRound(evaluation.port(port), this) }

    /**
     * Profile of the streams in the queue at [index] of [port] other than [stream], each with its burst and share
     * of the previous round: the sum ([TrafficProfile.plus]) of all of them, with [stream]'s own part taken out
     * again.
     */
    fun othersInQueue(
        port: PortRound,
        index: Int,
        stream: MulticastStream,
        entry: Int,
        slot: Int,
    ): TrafficProfile {
        // A stream that reaches a hop is one of the port's streams in its queue, so it was added there.
        return port.aggregates[index].without(
            evaluation.profileAtEntry(stream, entry),
            delivery.burstAtSlot(stream, slot),
            delivery.offeredAtSlot(stream, slot),
        )
    }

    /** [NetworkState.ingressUtilization] of the interface numbered [port]. */
    fun ingressUtilization(port: Int): Double =
        (loads.ingress(port) + (evaluation.interfaceLoads[port]?.ingressBackgroundTraffic ?: Bandwidth.ZERO)) /
            topology.numberedInterfaces[port].speed

    /** [NetworkState.egressUtilization] of the interface numbered [port]. */
    fun egressUtilization(port: Int): Double =
        (port(port).multicast + (evaluation.interfaceLoads[port]?.backgroundTraffic ?: Bandwidth.ZERO)) /
            topology.numberedInterfaces[port].egressRate

    /** [NetworkState.replicationDemand] and [NetworkState.replicationThroughputDemand] of the router numbered [router]. */
    fun replication(router: Int): Pair<PacketRate, Bandwidth> = loads.replication(router) to loads.replicationThroughput(router)

    /** [NetworkState.forwardingDemand] of the router numbered [router]. */
    fun forwarding(router: Int): PacketRate = loads.forwarding(router) + evaluation.backgroundPacketRates[router]

    /** [NetworkState.fabricDemand] of the router numbered [router]. */
    fun fabric(router: Int): FabricDemand = fabric.memo(router) { state.fabricDemand(topology, topology.routers[router].id, delivery) }
}

/**
 * A sum of [TrafficProfile]s ([TrafficProfile.plus]) that a member can be taken out of again: every part adds up,
 * and the sum has a peak rate only while no member lacks one.
 */
private class QueueAggregate {
    /** Sum of the members' rates in bps. */
    var rate = 0L
        private set
    private var burst = 0L
    private var peak = 0L
    private var maxPacket = 0L
    private var count = 0
    private var unbounded = 0

    /**
     * Adds a stream with [profile] on the router that reaches the queue with [burst] and [share] of its packets: the
     * profile with that burst, its rate thinned to the share ([thinnedTo]), as plain numbers.
     */
    fun add(
        profile: TrafficProfile,
        burst: DataSize,
        share: Double,
    ) {
        val rate = thinnedRate(profile, share)
        this.rate += rate
        this.burst += burst.bytes
        count++
        val effective = effectivePeak(profile, burst, rate)
        if (effective < 0) {
            unbounded++
        } else {
            peak += effective
            maxPacket += profile.maxPacket.bytes
        }
    }

    /** The sum without the member added with [profile], [burst] and [share] (see [add]). */
    fun without(
        profile: TrafficProfile,
        burst: DataSize,
        share: Double,
    ): TrafficProfile {
        val rate = thinnedRate(profile, share)
        val effective = effectivePeak(profile, burst, rate)
        return total(
            this.rate - rate,
            this.burst - burst.bytes,
            peak - (if (effective < 0) 0L else effective),
            maxPacket - (if (effective < 0) 0L else profile.maxPacket.bytes),
            unbounded - (if (effective < 0) 1 else 0),
            count - 1,
        )
    }

    /** The rate of [profile] thinned to [share], in bps: [thinnedTo]'s. */
    private fun thinnedRate(
        profile: TrafficProfile,
        share: Double,
    ): Long = if (share >= 1.0) profile.rate.bitsPerSecond else (profile.rate * share).bitsPerSecond

    /** [TrafficProfile.effectivePeakRate] of [profile] with [burst] and [rate], in bps; -1 if unbounded. */
    private fun effectivePeak(
        profile: TrafficProfile,
        burst: DataSize,
        rate: Long,
    ): Long = profile.peakRate?.bitsPerSecond ?: if (burst == DataSize.ZERO) rate else -1L

    private fun total(
        rate: Long,
        burst: Long,
        peak: Long,
        maxPacket: Long,
        unbounded: Int,
        count: Int,
    ): TrafficProfile =
        if (count == 0) {
            TrafficProfile.NONE
        } else if (unbounded > 0) {
            TrafficProfile(Bandwidth(rate), DataSize(burst))
        } else {
            TrafficProfile(Bandwidth(rate), DataSize(burst), Bandwidth(peak), DataSize(maxPacket))
        }
}

/** Where a finding applies, to find the receivers it affects. */
private sealed interface Scope {
    data class AtRouter(
        val routerId: RouterId,
    ) : Scope

    data class AtEgress(
        val ref: InterfaceRef,
    ) : Scope

    data class AtReceiver(
        val ref: InterfaceRef,
    ) : Scope

    data object Nowhere : Scope
}

/** Mean and standard deviation of a queueing wait. */
private data class Wait(
    val mean: Duration,
    val deviation: Duration,
)

private data class PendingFinding(
    val code: FindingCode,
    val severity: Severity,
    val at: InterfaceRef,
    val magnitude: Double,
    val scope: Scope,
    /** Built only for the reports of the round that settles. */
    val message: () -> String,
)

/** Walks one stream's tree; see [endToEndDelay]. */
private class StreamDelayAnalysis(
    private val context: Round,
    private val stream: MulticastStream,
) {
    private val state: NetworkState get() = context.state
    private val topology: Topology get() = context.topology
    private val delivery: StreamDelivery get() = context.delivery

    val streamId: String get() = stream.id

    private val layout = stream.layout
    private val plan = context.evaluation.plan(stream)

    /** Whether each entry's router installed the stream ([Evaluation.installedStreams]), by entry position. */
    private val installed = context.evaluation.installedAt(stream, plan)

    /** Depth in bytes of the queue of each egress slot the walk reached ([Router.effectiveQueueDepth]). */
    private val depths = LongArray(layout.slots)

    /** Entries on the path of the walk to the current one (loop detection). */
    private val onPath = BooleanArray(layout.entries)

    /** Share of the stream that arrives at each entry's router the walk reached; see [StreamDelivery.arrivingAt]. */
    private val arriving = DoubleArray(layout.entries)

    /** Share of the stream that arrives at each entry's router as its MoFRR standby copy. */
    private val standby = DoubleArray(layout.entries)

    /** Share of the stream that reaches each egress slot's queue the walk reached; see [StreamDelivery.offeredAt]. */
    private val offered = DoubleArray(layout.slots)

    /** Burst in bytes the stream brings into each egress slot's queue the walk reached, else -1; see [StreamDelivery.burstAt]. */
    private val bursts = LongArray(layout.slots) { -1 }

    /** What the [walk] found, as this stream's part of the next round's delivery. */
    val shares: StreamShares get() = StreamShares(layout, arriving, offered, bursts, standby)

    /** [StreamDelivery.distanceTo] [previous] of what the [walk] found, over this stream's tree. */
    fun changeFrom(previous: StreamDelivery): Double = StreamDelivery(mapOf(streamId to shares)).distanceTo(previous, listOf(stream))

    private val findings = mutableListOf<PendingFinding>()
    private val receivers = mutableListOf<ReceiverPath>()
    private val checkedFabricCores = HashSet<RouterId>()

    /** Walks the tree: fills [arriving], [offered] and [bursts], and finds the receivers' paths and the findings. */
    fun walk(): StreamDelayAnalysis {
        val roots = stream.entryPoints(topology)
        if (roots.isEmpty() && stream.forwarding.isNotEmpty()) {
            error(
                FindingCode.NO_ENTRY_POINT,
                stream.forwarding.first().incomingRef,
                1.0,
                Scope.Nowhere,
                { "the stream has no entry point: its forwarding entries form a loop" },
            )
        }
        roots.forEach { visit(layout.entryIndex.getValue(it.routerId), stream.burst, emptyList(), 1.0) }
        return this
    }

    /** The report of the [walk]: adds the findings about receivers (unreached, over budget) and resolves all. */
    fun report(): StreamDelayReport {
        val reached = receivers.map { it.receiver }.toSet()
        val unreached =
            stream.intent
                ?.receivers
                ?.filter { it !in reached }
                ?.sortedWith(compareBy({ it.routerId }, { it.interfaceName }))
                .orEmpty()
        unreached.forEach {
            error(
                FindingCode.RECEIVER_UNREACHED,
                it,
                1.0,
                Scope.AtReceiver(it),
                { "receiver is not reached by the stream's tree (no route, or missing forwarding state)" },
            )
        }
        stream.maxDelay?.let { budget ->
            receivers
                .filter { it.delayBound > budget }
                .forEach {
                    error(
                        FindingCode.BUDGET_EXCEEDED,
                        it.receiver,
                        it.delayBound / budget - 1,
                        Scope.AtReceiver(it.receiver),
                        { "delay bound ${it.delayBound} exceeds the budget $budget" },
                    )
                }
        }

        fun viewersAt(port: InterfaceRef) = stream.intent?.viewersAt(port)?.takeIf { it > 0 } ?: 1
        val quality =
            receivers.map { ReceiverQuality.of(it, stream.maxDelay, viewersAt(it.receiver)) } +
                unreached.map { ReceiverQuality.unreached(it, viewersAt(it)) }
        return StreamDelayReport(stream.id, stream.maxDelay, receivers.toList(), findings.map(::resolve), quality)
    }

    /** Receivers behind each router and each egress port of the walk, in [receivers] order. */
    private val receiversBehind: Pair<Map<RouterId, Set<InterfaceRef>>, Map<InterfaceRef, Set<InterfaceRef>>> by lazy {
        val byRouter = HashMap<RouterId, MutableSet<InterfaceRef>>()
        val byEgress = HashMap<InterfaceRef, MutableSet<InterfaceRef>>()
        for (path in receivers) {
            for (hop in path.hops) {
                byRouter.getOrPut(hop.routerId, ::LinkedHashSet) += path.receiver
                byEgress.getOrPut(hop.egressRef, ::LinkedHashSet) += path.receiver
            }
        }
        byRouter to byEgress
    }

    private fun resolve(f: PendingFinding): QosFinding {
        val affected =
            when (val scope = f.scope) {
                is Scope.AtRouter -> receiversBehind.first[scope.routerId].orEmpty()
                is Scope.AtEgress -> receiversBehind.second[scope.ref].orEmpty()
                is Scope.AtReceiver -> setOf(scope.ref)
                Scope.Nowhere -> emptySet()
            }
        return QosFinding(f.code, f.severity, f.at, f.magnitude, affected, f.message())
    }

    private fun visit(
        index: Int,
        burst: DataSize,
        upstream: List<HopDelay>,
        share: Double,
    ) {
        val entry = stream.forwarding[index]
        val router = plan.routers[index]
        arriving[index] = share
        val routerLosses = routerLosses(router, entry, index)
        val ingress = plan.ingress[index]
        onPath[index] = true
        val outgoing = plan.outgoing[index]
        for (slot in layout.firstSlot[index] until layout.firstSlot[index + 1]) {
            val hop = hop(router, ingress, plan.egress[slot], index, slot, outgoing, burst, routerLosses, share)
            val path = upstream + hop
            val link = hop.link
            if (link == null) {
                receivers += ReceiverPath(hop.egressRef, path)
                continue
            }
            val next = plan.nextRefs[slot]!!
            val nextIndex = plan.nextEntries[slot]
            val nextEntry = if (nextIndex < 0) null else stream.forwarding[nextIndex]
            val branch = Scope.AtEgress(hop.egressRef)
            when {
                // MoFRR: the standby copy is received and dropped there; it is not forwarded, so it cannot loop.
                nextEntry != null && nextEntry.standby == next.interfaceName -> {
                    standby[nextIndex] = share * (1 - hop.lossRate)
                }

                nextIndex >= 0 && onPath[nextIndex] -> {
                    error(FindingCode.FORWARDING_LOOP, hop.egressRef, 1.0, branch) { "forwarding loop: copies return to ${next.routerId}" }
                }

                nextEntry == null -> {
                    error(
                        FindingCode.NO_FORWARDING_STATE,
                        hop.egressRef,
                        1.0,
                        branch,
                        { "copies go to ${next.routerId}, which has no forwarding state for the stream and drops them" },
                    )
                }

                nextEntry.incoming != next.interfaceName -> {
                    error(
                        FindingCode.RPF_FAILURE,
                        hop.egressRef,
                        1.0,
                        branch,
                        { "copies arrive at $next, but ${next.routerId} expects the stream on ${nextEntry.incoming} (RPF) and drops them" },
                    )
                }

                else -> {
                    visit(nextIndex, burstAfter(hop, slot, burst), path, share * (1 - hop.lossRate))
                }
            }
        }
        onPath[index] = false
    }

    /**
     * The stream's burst behind [hop]: [burst] grown by its carried rate x the queueing delay (not grown if the
     * delay is unbounded), at most the depth of the hop's queue, and at least one packet.
     */
    private fun burstAfter(
        hop: HopDelay,
        slot: Int,
        burst: DataSize,
    ): DataSize {
        val carried = stream.bandwidth * offered[slot]
        val grown = if (hop.queueingDelay.isFinite()) burst + carried.volumeIn(hop.queueingDelay) else burst
        return maxOf(stream.packetSize, minOf(grown, DataSize(depths[slot])))
    }

    /** Losses of the stream on [router] that apply to all its hops: ingress, replication, state tables, forwarding. */
    private fun routerLosses(
        router: Router,
        entry: MulticastForwardingEntry,
        index: Int,
    ): Map<FindingCode, Double> {
        val losses = linkedMapOf<FindingCode, Double>()
        val scope = Scope.AtRouter(router.id)
        val ingressRef = entry.incomingRef
        val routerNumber = plan.ports.routers[index]
        val ingressUtilization = context.ingressUtilization(plan.ports.ingress[index])
        if (ingressUtilization > 1.0) {
            val loss = 1 - 1 / ingressUtilization
            losses[FindingCode.INGRESS_OVERLOAD] = loss
            error(
                FindingCode.INGRESS_OVERLOAD,
                ingressRef,
                loss,
                scope,
                {
                    "ingress overloaded: demand ${state.ingressDemand(ingressRef, delivery)} exceeds receive capacity " +
                        "${topology.interfaceAt(ingressRef).speed}; ${percent(loss)} of the stream is dropped"
                },
            )
        }

        val replication = router.hardware.replication
        val (rate, throughput) = context.replication(routerNumber)
        val replicationUtilization = maxOf(rate / replication.rate, throughput / replication.throughput)
        if (replicationUtilization > 1.0) {
            val loss = 1 - 1 / replicationUtilization
            losses[FindingCode.REPLICATION_OVERLOAD] = loss
            error(
                FindingCode.REPLICATION_OVERLOAD,
                ingressRef,
                loss,
                scope,
                {
                    "replication on ${router.id} is overloaded ($rate of ${replication.rate}, $throughput of ${replication.throughput}); " +
                        "${percent(loss)} of the copies are dropped"
                },
            )
        }

        if (!installed[index]) {
            losses[FindingCode.STATE_TABLE_FULL] = 1.0
            error(
                FindingCode.STATE_TABLE_FULL,
                ingressRef,
                1.0,
                scope,
                {
                    "multicast state on ${router.id} is full (${state.multicastRoutes(router.id)} of ${replication.maxRoutes} routes, " +
                        "${state.outgoingInterfaceEntries(router.id)} of ${replication.maxOutgoingInterfaces} " +
                        "outgoing-interface entries); " +
                        "the stream is not installed and not forwarded"
                },
            )
        }

        val forwarding = context.forwarding(routerNumber)
        val forwardingUtilization = forwarding / router.hardware.forwardingRate
        if (forwardingUtilization > 1.0) {
            val loss = 1 - 1 / forwardingUtilization
            losses[FindingCode.FORWARDING_OVERLOAD] = loss
            error(
                FindingCode.FORWARDING_OVERLOAD,
                ingressRef,
                loss,
                scope,
                {
                    "forwarding on ${router.id} is overloaded: $forwarding exceeds " +
                        "its forwarding rate ${router.hardware.forwardingRate}; " +
                        "${percent(loss)} of the packets are dropped"
                },
            )
        }
        return losses
    }

    /** Computes one hop and records its findings. */
    private fun hop(
        router: Router,
        ingress: NetworkInterface,
        egress: NetworkInterface,
        entry: Int,
        slot: Int,
        outgoing: List<NetworkInterface>,
        burst: DataSize,
        routerLosses: Map<FindingCode, Double>,
        arrivingShare: Double,
    ): HopDelay {
        val ref = layout.slotRefs[slot]
        val scope = Scope.AtEgress(ref)
        val policy = plan.policies[slot]
        val queue = plan.queues[slot]

        // Losses before the queue: the router's, the fabric's and the MTU's. What is left enters the queue.
        val losses = LinkedHashMap(routerLosses)
        if (stream.packetSize > egress.mtu.bytes) {
            losses[FindingCode.MTU_EXCEEDED] = 1.0
            error(
                FindingCode.MTU_EXCEEDED,
                ref,
                1.0,
                scope,
                { "packets of ${stream.packetSize} exceed the MTU of ${egress.mtu} B and are dropped" },
            )
        }
        if (router.crossesFabric(ingress, egress)) {
            fabricLoss(router, plan.ports.routers[entry], ingress, egress, ref)?.let {
                losses[FindingCode.FABRIC_LOSS] = it
            }
        }
        val queuedShare = arrivingShare * (1 - combinedLoss(losses.values))
        offered[slot] = queuedShare
        bursts[slot] = burst.bytes

        val port = context.port(plan.ports.egress[slot])
        val index = port.port.indexOf(queue.id)
        val others = context.othersInQueue(port, index, stream, entry, slot) + port.port.background[index]
        val own =
            context.evaluation
                .profileAtEntry(stream, entry)
                .copy(burst = burst)
                .thinnedTo(queuedShare)
        val traffic = others + own
        val smallestPacket = minOf(stream.packetSize, port.port.smallestPacket[index] ?: stream.packetSize)

        val demand = port.demand.copyOf().also { it[index] = traffic.rate.bitsPerSecond }
        val packetSizes =
            if (port.port.packetSizeBytes[index] == smallestPacket.bytes) {
                port.port.packetSizeBytes
            } else {
                port.port.packetSizeBytes
                    .copyOf()
                    .also { it[index] = smallestPacket.bytes }
            }
        val guaranteed =
            port.port.guaranteed[index]?.takeIf { smallestPacket == port.port.smallestPacket[index] }
                ?: router.minimumServiceRate(egress, queue, smallestPacket)
        val service = Bandwidth(port.port.service.rate(index, demand, packetSizes))

        fun bound(rate: Bandwidth) =
            router.queueingDelayBound(
                egress,
                queue,
                traffic.burst,
                traffic.rate,
                traffic.effectivePeakRate,
                traffic.maxPacket,
                smallestPacket,
                rate,
            )
        val queueing = bound(service)
        val depth = port.port.depths[index]
        depths[slot] = depth.bytes
        val otherQueues = Bandwidth(demand.indices.sumOf { if (it == index) 0L else demand[it] })

        if (policy.queues.none { stream.dscp in it.dscp }) {
            warning(
                FindingCode.UNCLASSIFIED_DSCP,
                ref,
                scope,
                {
                    "DSCP ${stream.dscp} is not classified by QoS policy ${policy.name}; " +
                        "the stream falls into the default queue ${queue.name}"
                },
            )
        }
        when (queue.congestion) {
            CongestionManagement.WRED -> {
                warning(
                    FindingCode.EARLY_DROP,
                    ref,
                    scope,
                    { "queue ${queue.name} uses WRED: packets of the stream can be dropped before the queue is full" },
                )
            }

            CongestionManagement.ECN -> {
                warning(
                    FindingCode.EARLY_DROP,
                    ref,
                    scope,
                    { "queue ${queue.name} uses ECN, which UDP multicast ignores: packets are dropped as with tail drop" },
                )
            }

            CongestionManagement.TAIL_DROP -> {}
        }
        val utilization = context.egressUtilization(plan.ports.egress[slot])
        if (utilization > 1.0) {
            warning(
                FindingCode.EGRESS_OVERLOAD,
                ref,
                scope,
                { "port overloaded: demand ${state.egressDemand(ref, delivery)} exceeds ${egress.egressRate}" },
                utilization - 1,
            )
        }
        if (traffic.rate > service) {
            val loss = if (service == Bandwidth.ZERO) 1.0 else 1 - service / traffic.rate
            losses[FindingCode.QUEUE_OVERLOAD] = loss
            error(
                FindingCode.QUEUE_OVERLOAD,
                ref,
                loss,
                scope,
                { "queue ${queue.name} is overloaded: traffic ${traffic.rate} exceeds the $service it gets; ${percent(loss)} is dropped" },
            )
        } else if (guaranteed == Bandwidth.ZERO) {
            warning(
                FindingCode.GUARANTEE_EXCEEDED,
                ref,
                scope,
                {
                    "queue ${queue.name} can be starved by an unshaped queue served before it; " +
                        "it is served only while that queue leaves room"
                },
                1.0,
            )
        } else if (traffic.rate > guaranteed) {
            warning(
                FindingCode.GUARANTEE_EXCEEDED,
                ref,
                scope,
                {
                    "queue ${queue.name}: traffic ${traffic.rate} exceeds its guaranteed rate $guaranteed; " +
                        "it is served from capacity other queues leave idle"
                },
                1 - guaranteed / traffic.rate,
            )
        }
        if (traffic.burst > depth) {
            val loss = 1 - depth / traffic.burst
            losses[FindingCode.BUFFER_OVERFLOW] = loss
            error(
                FindingCode.BUFFER_OVERFLOW,
                ref,
                loss,
                scope,
                { "queue ${queue.name}: bursts of up to ${traffic.burst} exceed its depth $depth; up to ${percent(loss)} is dropped" },
            )
        }
        val wait = expectedWait(port.port.nonPreemptionDelays[index], egress, traffic.rate, service, burst, depth, otherQueues, queueing)
        val skew = plan.replicationSkews[slot]
        val cpuWait = cpuWait(router, plan.ports.routers[entry], outgoing.size)
        val skewDeviation = skew / sqrt(UNIFORM_VARIANCE_DIVISOR)
        return HopDelay(
            routerId = router.id,
            ingress = ingress.name,
            egress = egress.name,
            queue = queue,
            arrivingBurst = burst,
            transitDelay = plan.transitDelays[slot],
            queueingDelay = queueing,
            link = plan.links[slot],
            guaranteedQueueingDelay = bound(guaranteed),
            expectedQueueingDelay = wait.mean,
            queueingDelayDeviation = wait.deviation,
            serviceRate = service,
            guaranteedServiceRate = guaranteed,
            losses = losses,
            replicationSkew = skew,
            replicationWait = cpuWait,
            replicationDeviation =
                rootSumOfSquares(listOf(skewDeviation, router.hardware.replication.softwareJitter, cpuWait)).nanoseconds,
        )
    }

    /** [HopDelay.replicationWait] of a packet replicated to [fanOut] ports on [router]. */
    private fun cpuWait(
        router: Router,
        routerNumber: Int,
        fanOut: Int,
    ): Duration {
        val replication = router.hardware.replication
        if (!replication.isSoftware) return Duration.ZERO
        val (rate, throughput) = context.replication(routerNumber)
        val rho = minOf(maxOf(rate / replication.rate, throughput / replication.throughput), MAX_CPU_UTILIZATION)
        val service = fanOut.toDouble() / replication.rate.packetsPerSecond
        return (service * rho / (2 * (1 - rho))).seconds
    }

    /**
     * Expected wait of the stream's packets in its queue and its spread, see [HopDelay.expectedQueueingDelay] and
     * [HopDelay.queueingDelayDeviation]. With `ρ` = queue traffic / [service], `x` the stream packet's
     * transmission time and `b` its own burst's at [service], and `T` a frame of another queue at port speed:
     *
     * | Part                         | Mean                      | Standard deviation         |
     * |------------------------------|---------------------------|----------------------------|
     * | M/D/1 queue                  | `ρ x / (2 (1 − ρ))`       | about the mean             |
     * | position in the own burst    | `b / 2`                   | `b / sqrt(12)` (uniform)   |
     * | behind another queue's frame | `busy x T / 2`            | `T sqrt(busy/3 − busy²/4)` |
     *
     * where `busy` is the share of the port the other queues use. The first two parts together are at most a
     * full queue drained at [service]; at `ρ >= 1` the queue stays full, with that wait and no spread.
     */
    private fun expectedWait(
        frame: Duration,
        egress: NetworkInterface,
        rate: Bandwidth,
        service: Bandwidth,
        burst: DataSize,
        depth: DataSize,
        otherQueues: Bandwidth,
        bound: Duration,
    ): Wait {
        if (service == Bandwidth.ZERO) return Wait(Duration.INFINITE, Duration.INFINITE)
        val busy = (otherQueues / egress.egressRate).coerceIn(0.0, 1.0)
        val blocking = frame * (busy / 2)
        val blockingDeviation = frame * sqrt(maxOf(0.0, busy / 3 - busy * busy / 4))
        val full = service.serializationDelay(depth)
        val rho = rate / service
        val (queued, queuedDeviation) =
            if (rho >= 1.0) {
                full to Duration.ZERO
            } else {
                val md1 = service.serializationDelay(stream.packetSize) * (rho / (2 * (1 - rho)))
                val own = service.serializationDelay(burst)
                shorter(full, md1 + own / 2) to shorter(full, deviation(md1, own / sqrt(UNIFORM_VARIANCE_DIVISOR)))
            }
        return Wait(shorter(blocking + queued, bound), shorter(deviation(queuedDeviation, blockingDeviation), bound))
    }

    /** `sqrt(a² + b²)`: the standard deviation of the sum of independent parts. */
    private fun deviation(
        a: Duration,
        b: Duration,
    ): Duration {
        val x = a.inWholeNanoseconds.toDouble()
        val y = b.inWholeNanoseconds.toDouble()
        return sqrt(x * x + y * y).nanoseconds
    }

    /** Loss rate of multicast between the engines of [ingress] and [egress] on [router], recording findings; `null` if none. */
    private fun fabricLoss(
        router: Router,
        routerNumber: Int,
        ingress: NetworkInterface,
        egress: NetworkInterface,
        at: InterfaceRef,
    ): Double? {
        val demand = context.fabric(routerNumber)
        val from = demand.engine(router.engineOf(ingress).id)
        val to = demand.engine(router.engineOf(egress).id)
        val toFabric = share(from.multicastLossToFabric, from.multicastToFabric)
        val fromFabric = share(to.multicastLossFromFabric, to.multicastFromFabric)
        val core = share(demand.coreMulticastLoss, demand.coreMulticastDemand)
        val scope = Scope.AtEgress(at)
        val linkLoss = combinedLoss(listOf(toFabric, fromFabric))
        if (linkLoss > 0.0) {
            error(
                FindingCode.FABRIC_LOSS,
                at,
                linkLoss,
                scope,
                {
                    "the fabric of ${router.id} drops ${from.multicastLossToFabric + to.multicastLossFromFabric} of multicast between " +
                        "engines ${from.engineId} and ${to.engineId}; ${percent(linkLoss)} of the stream"
                },
            )
        }
        if (core > 0.0 && checkedFabricCores.add(router.id)) {
            error(
                FindingCode.FABRIC_LOSS,
                at,
                core,
                Scope.AtRouter(router.id),
                {
                    "the fabric core of ${router.id} is overloaded (${demand.coreDemand} of ${demand.coreCapacity}) " +
                        "and drops ${demand.coreMulticastLoss} of multicast; ${percent(core)} of the stream"
                },
            )
        }
        return combinedLoss(listOf(toFabric, fromFabric, core)).takeIf { it > 0.0 }
    }

    private fun warning(
        code: FindingCode,
        at: InterfaceRef,
        scope: Scope,
        message: () -> String,
        magnitude: Double = 0.0,
    ) {
        findings += PendingFinding(code, Severity.WARNING, at, magnitude, scope, message)
    }

    private fun error(
        code: FindingCode,
        at: InterfaceRef,
        magnitude: Double,
        scope: Scope,
        message: () -> String,
    ) {
        findings += PendingFinding(code, Severity.ERROR, at, magnitude, scope, message)
    }
}

/** This traffic with only [share] of its rate left after losses; burst and peak rate stay. */
private fun TrafficProfile.thinnedTo(share: Double): TrafficProfile = if (share >= 1.0) this else copy(rate = rate * share)

/** Most rounds of [delivery]. */
private const val MAX_DELIVERY_ROUNDS = 50

/**
 * [key]'s value in this memo, computed by [compute] on the first call. Reads first without locking:
 * [ConcurrentHashMap.computeIfAbsent] locks the key's bin even when the key is present, which made concurrent
 * analyses wait on each other.
 */
private inline fun <K : Any, V : Any> ConcurrentHashMap<K, V>.memo(
    key: K,
    crossinline compute: (K) -> V,
): V = get(key) ?: computeIfAbsent(key) { compute(it) }

/** The element at [index], computed by [compute] the first time; racing threads compute equal values, one is kept. */
private inline fun <V : Any> AtomicReferenceArray<V?>.memo(
    index: Int,
    compute: () -> V,
): V = get(index) ?: compute().let { if (compareAndSet(index, null, it)) it else get(index)!! }

/** Initial capacity of the evaluation's memo maps: sized for a few thousand interfaces, so they rarely resize. */
private const val MEMO_CAPACITY = 4096

/** While the rounds of [delivery] shrink their change by at least 10 %, they are taken undamped; otherwise averaged. */
private const val FAST_CONVERGENCE = 0.9

/** [delivery] stops when no share moves by more than this. */
private const val DELIVERY_TOLERANCE = 1e-6

/** The shorter of [a] and [b] ([minOf] without boxing the durations). */
private fun shorter(
    a: Duration,
    b: Duration,
): Duration = if (a <= b) a else b

/** `1 − Π(1 − loss)`: the combined loss of independent drop points. */
private fun combinedLoss(losses: Collection<Double>): Double = 1 - losses.fold(1.0) { kept, loss -> kept * (1 - loss) }

/** [lost] as a share of [total]; zero if [total] is zero. */
private fun share(
    lost: Bandwidth,
    total: Bandwidth,
): Double = if (total == Bandwidth.ZERO) 0.0 else (lost / total).coerceIn(0.0, 1.0)

private fun percent(loss: Double) = "%.1f %%".format(loss * 100)

/** A uniform distribution of width `w` has variance `w² / 12`. */
private const val UNIFORM_VARIANCE_DIVISOR = 12.0

/** Highest CPU utilization in [HopDelay.replicationWait]: above it the CPU drops copies and its queue stays full. */
const val MAX_CPU_UTILIZATION = 0.99

/** `sqrt(sum of d²)` in nanoseconds: the standard deviation of a sum of independent parts with deviations [parts]. */
private fun rootSumOfSquares(parts: List<Duration>): Double =
    sqrt(
        parts.sumOf {
            it.inWholeNanoseconds
                .toDouble()
                .let { d -> d * d }
        },
    )

/** p99 − p50 of a normal distribution, in standard deviations. */
private const val P99_MINUS_P50 = 2.326

package sk.open.mnetcast.jungle.simulator.env

import sk.open.mnetcast.jungle.simulator.model.RouterId
import sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane
import sk.open.mnetcast.jungle.simulator.routing.Routing
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.runtime.StreamDelayReport
import sk.open.mnetcast.jungle.simulator.runtime.endToEndDelays

/**
 * Weights of the reward of section 8 of the gap analysis:
 * ```
 * reward = − Σ w_r · [ α·lossRate(r) + β·max(0, expectedDelay(r) − budget_s)/budget_s + γ·jitter(r)/budget_s ]
 *          − δ · multicast bandwidth on links (Gbps)
 *          − ε · max(0, max link / fabric / replication utilization − headroomThreshold)
 *          − ζ · routers reconfigured by the action
 *          − η · viewers a single failure would cut off
 *          − θ · Σ_failures weight · (the first line, in the switchover window of the failure)
 * ```
 * Loss should dominate (α ≫ β, γ). The viewer sums (first, η and θ lines) are divided by all viewers when
 * [perViewer] is set, so that the reward does not grow with the audience: the loss term is then α times the
 * viewer-weighted loss rate.
 *
 * Receivers the tree does not reach count with loss rate 1 and no delay or jitter term; streams without a budget
 * ([sk.open.mnetcast.jungle.simulator.runtime.MulticastStream.maxDelay]) have neither term either.
 *
 * @property loss α.
 * @property delay β, per budget of delay above the budget, capped at [maxDelayExcess] budgets.
 * @property jitter γ, per budget of jitter.
 * @property efficiency δ, per Gbps of multicast on links ([sk.open.mnetcast.jungle.simulator.runtime.NetworkSummary.multicastLinkBandwidth]).
 * @property headroom ε, per unit of the highest utilization above [headroomThreshold].
 * @property headroomThreshold utilization from which the headroom term counts.
 * @property reconfiguration ζ, per router whose state or configuration the action changed ([Reconfiguration.routers]).
 * @property protection η, per unprotected viewer ([sk.open.mnetcast.jungle.simulator.runtime.NetworkSummary.unprotectedViewers]).
 * @property switchover θ, applied to the [FailureScenario]s of the [RewardFunction].
 * @property perViewer divide the viewer sums by all viewers.
 * @property maxDelayExcess cap of the delay term per receiver, in budgets.
 */
data class RewardWeights(
    val loss: Double = 1.0,
    val delay: Double = 0.1,
    val jitter: Double = 0.05,
    val efficiency: Double = 0.0,
    val headroom: Double = 0.5,
    val headroomThreshold: Double = 0.8,
    val reconfiguration: Double = 0.001,
    val protection: Double = 0.05,
    val switchover: Double = 1.0,
    val perViewer: Boolean = true,
    val maxDelayExcess: Double = 10.0,
) {
    init {
        listOf(loss, delay, jitter, efficiency, headroom, reconfiguration, protection, switchover, maxDelayExcess).forEach {
            require(it >= 0 && it.isFinite()) { "Reward weights must be finite and not negative" }
        }
    }
}

/**
 * A failure the reward weighs the switchover window of ([MulticastControlPlane.switchoverWindow]): the state right
 * after [failedLinks] and [failedRouters] fail, before PIM re-converges.
 *
 * @property weight how much the window counts, e.g. the failure's probability × the time re-convergence takes.
 */
data class FailureScenario(
    val failedLinks: Set<String> = emptySet(),
    val failedRouters: Set<RouterId> = emptySet(),
    val weight: Double = 1.0,
) {
    init {
        require(weight >= 0 && weight.isFinite()) { "Scenario weight must be finite and not negative" }
    }
}

/**
 * The reward of one state, term by term. Every term is a penalty already multiplied by its weight, so
 * [total] = `−(sum of the terms)`.
 *
 * @property loss α term.
 * @property delay β term.
 * @property jitter γ term.
 * @property efficiency δ term.
 * @property headroom ε term.
 * @property reconfiguration ζ term.
 * @property protection η term.
 * @property switchover θ term.
 */
data class RewardBreakdown(
    val loss: Double,
    val delay: Double,
    val jitter: Double,
    val efficiency: Double,
    val headroom: Double,
    val reconfiguration: Double,
    val protection: Double,
    val switchover: Double,
) {
    /** The reward: minus all penalties. */
    val total: Double get() = -(loss + delay + jitter + efficiency + headroom + reconfiguration + protection + switchover)
}

/**
 * Computes the reward of section 8 of the gap analysis from a state's evaluation ([StateMetrics]) and the
 * [Reconfiguration] that led to it.
 *
 * @property weights the weights of the terms.
 * @property scenarios failures whose switchover window the θ term weighs. Each costs a background re-routing and
 * an evaluation per reward, so keep the list short (e.g. the few most likely failures). Their failures add to those
 * of the routing the state was built with.
 */
class RewardFunction(
    val weights: RewardWeights = RewardWeights(),
    val scenarios: List<FailureScenario> = emptyList(),
) {
    /** Control planes for the [scenarios], per base routing (the last one asked about). */
    @Volatile
    private var windows: Pair<Routing, List<MulticastControlPlane>>? = null

    /** The reward of [metrics]' state, reached by [reconfiguration]. */
    fun of(
        metrics: StateMetrics,
        reconfiguration: Reconfiguration = Reconfiguration.NONE,
    ): RewardBreakdown {
        val summary = metrics.summary
        val scale = if (weights.perViewer && summary.viewers > 0) 1.0 / summary.viewers else 1.0
        val quality = quality(metrics.reports)
        return RewardBreakdown(
            loss = weights.loss * quality.loss * scale,
            delay = weights.delay * quality.delay * scale,
            jitter = weights.jitter * quality.jitter * scale,
            efficiency = weights.efficiency * summary.multicastLinkBandwidth.inGbps,
            headroom = weights.headroom * maxOf(0.0, metrics.maxUtilization - weights.headroomThreshold),
            reconfiguration = weights.reconfiguration * reconfiguration.routers.size,
            protection = weights.protection * summary.unprotectedViewers * scale,
            switchover =
                if (scenarios.isEmpty() || weights.switchover == 0.0) {
                    0.0
                } else {
                    switchoverQuality(metrics).let { q ->
                        weights.switchover * (weights.loss * q[0] + weights.delay * q[1] + weights.jitter * q[2]) * scale
                    }
                },
        )
    }

    /**
     * The quality sums of the switchover windows: loss, delay above budget and jitter as in the α, β and γ terms,
     * unweighted by them, summed over the scenarios times their weights, and divided by all viewers if
     * [RewardWeights.perViewer] is set. The θ term is `θ · (α, β, γ) · these`.
     */
    internal fun switchoverWindows(metrics: StateMetrics): DoubleArray {
        if (scenarios.isEmpty()) return DoubleArray(3)
        val viewers = metrics.summary.viewers
        val scale = if (weights.perViewer && viewers > 0) 1.0 / viewers else 1.0
        return switchoverQuality(metrics).also { q -> q.indices.forEach { q[it] *= scale } }
    }

    /** The quality sums (loss, delay, jitter; not divided by viewers) of the scenarios' switchover windows, weighted by scenario. */
    private fun switchoverQuality(metrics: StateMetrics): DoubleArray {
        val planes =
            windows?.takeIf { it.first === metrics.routing }?.second
                ?: scenarios
                    .map { s ->
                        val base = metrics.routing
                        MulticastControlPlane(
                            Routing(base.topology, base.failedLinks + s.failedLinks, base.tieBreak, base.failedRouters + s.failedRouters),
                        )
                    }.also { windows = metrics.routing to it }
        val sums = DoubleArray(3)
        scenarios.indices.forEach { i ->
            val window: NetworkState = planes[i].switchoverWindow(metrics.state)
            val q = quality(window.endToEndDelays(metrics.topology))
            sums[0] += scenarios[i].weight * q.loss
            sums[1] += scenarios[i].weight * q.delay
            sums[2] += scenarios[i].weight * q.jitter
        }
        return sums
    }

    /** Viewer-weighted sums of loss, delay above budget and jitter, unweighted by α, β, γ. */
    private fun quality(reports: List<StreamDelayReport>): Quality {
        var loss = 0.0
        var delay = 0.0
        var jitter = 0.0
        reports.forEach { report ->
            val budget = report.maxDelay?.takeIf { it.isPositive() }
            report.quality.forEach { q ->
                loss += q.viewers * q.lossRate
                if (budget != null && q.reached) {
                    val excess = ((q.expectedDelay - budget) / budget).coerceIn(0.0, weights.maxDelayExcess)
                    delay += q.viewers * excess
                    jitter += q.viewers * (q.jitter / budget)
                }
            }
        }
        return Quality(loss, delay, jitter)
    }

    private class Quality(
        val loss: Double,
        val delay: Double,
        val jitter: Double,
    )
}

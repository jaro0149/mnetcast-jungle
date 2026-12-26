package sk.open.mnetcast.jungle.simulator.settings

import kotlinx.serialization.Serializable
import sk.open.mnetcast.jungle.simulator.env.RewardCalibration
import sk.open.mnetcast.jungle.simulator.env.RewardFunction
import sk.open.mnetcast.jungle.simulator.env.RewardTerm
import sk.open.mnetcast.jungle.simulator.model.RouterId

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
 * @property efficiency δ, per Gbps of multicast on links.
 * @property headroom ε, per unit of the highest utilization above [headroomThreshold].
 * @property headroomThreshold utilization from which the headroom term counts.
 * @property reconfiguration ζ, per router whose state or configuration the action changed.
 * @property protection η, per unprotected viewer.
 * @property switchover θ, applied to the [FailureScenario]s of the [RewardFunction].
 * @property perViewer divide the viewer sums by all viewers.
 * @property maxDelayExcess cap of the delay term per receiver, in budgets.
 */
@Serializable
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
 * How much of the reward's change each term should make up after calibration: a term's weight is set so
 * that the typical change an action makes to it is its share of the calibration's target. Loss gets the largest
 * share, so that it dominates as section 8 of the gap analysis asks; a share of 0 turns a term off.
 */
@Serializable
data class RewardShares(
    val loss: Double = 0.4,
    val delay: Double = 0.15,
    val jitter: Double = 0.05,
    val efficiency: Double = 0.1,
    val headroom: Double = 0.1,
    val reconfiguration: Double = 0.05,
    val protection: Double = 0.1,
    val switchover: Double = 0.05,
) {
    init {
        RewardTerm.entries.forEach { require(this[it] >= 0 && this[it].isFinite()) { "Reward shares must be finite and not negative" } }
    }

    /** The share of [term]. */
    operator fun get(term: RewardTerm): Double =
        when (term) {
            RewardTerm.LOSS -> loss
            RewardTerm.DELAY -> delay
            RewardTerm.JITTER -> jitter
            RewardTerm.EFFICIENCY -> efficiency
            RewardTerm.HEADROOM -> headroom
            RewardTerm.RECONFIGURATION -> reconfiguration
            RewardTerm.PROTECTION -> protection
            RewardTerm.SWITCHOVER -> switchover
        }
}

/**
 * Sampling policy for reward calibration, distinct from the topology-specific calibrated result.
 *
 * @property minChange the smallest typical change of a term, at weight 1, that counts as measured. The default is the relative
 * precision of the delivery and background evaluations: a smaller change cannot be told from noise.
 */
@Serializable
data class RewardCalibrationSettings(
    val shares: RewardShares = RewardShares(),
    val target: Double = 1.0,
    val walks: Int = 2,
    val walkLength: Int = 5,
    val actionsPerState: Int = 6,
    val seed: Long = 1,
    val minChange: Double = 1e-6,
) {
    init {
        require(target > 0 && target.isFinite()) { "Target must be positive" }
        require(walks > 0 && walkLength > 0 && actionsPerState > 0) {
            "Walks, their length and the actions per state must be positive"
        }
        require(minChange >= 0 && minChange.isFinite()) { "The smallest change must be finite and not negative" }
    }

    fun create(): RewardCalibration = RewardCalibration(shares, target, walks, walkLength, actionsPerState, seed, minChange)
}

/**
 * A failure the reward weighs the switchover window of ([sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane.switchoverWindow]):
 * the state right after [failedLinks] and [failedRouters] fail, before PIM re-converges.
 *
 * @property weight how much the window counts, e.g. the failure's probability × the time re-convergence takes.
 */
@Serializable
data class FailureScenario(
    val failedLinks: Set<String> = emptySet(),
    val failedRouters: Set<RouterId> = emptySet(),
    val weight: Double = 1.0,
) {
    init {
        require(weight >= 0 && weight.isFinite()) { "Scenario weight must be finite and not negative" }
    }
}

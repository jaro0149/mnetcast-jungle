package sk.open.mnetcast.jungle.simulator.env

import org.tinylog.kotlin.Logger
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.settings.RewardShares
import sk.open.mnetcast.jungle.simulator.settings.RewardWeights
import kotlin.math.sqrt
import kotlin.random.Random

/** The terms of the reward ([RewardBreakdown]), in its order. */
enum class RewardTerm {
    LOSS,
    DELAY,
    JITTER,
    EFFICIENCY,
    HEADROOM,
    RECONFIGURATION,
    PROTECTION,
    SWITCHOVER,
}

/** The term [term] of this breakdown. */
operator fun RewardBreakdown.get(term: RewardTerm): Double =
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

/** The weight of [term]: α … θ. */
operator fun RewardWeights.get(term: RewardTerm): Double =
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

/** These weights with [term]'s weight set to [weight]. */
fun RewardWeights.withWeight(
    term: RewardTerm,
    weight: Double,
): RewardWeights =
    when (term) {
        RewardTerm.LOSS -> copy(loss = weight)
        RewardTerm.DELAY -> copy(delay = weight)
        RewardTerm.JITTER -> copy(jitter = weight)
        RewardTerm.EFFICIENCY -> copy(efficiency = weight)
        RewardTerm.HEADROOM -> copy(headroom = weight)
        RewardTerm.RECONFIGURATION -> copy(reconfiguration = weight)
        RewardTerm.PROTECTION -> copy(protection = weight)
        RewardTerm.SWITCHOVER -> copy(switchover = weight)
    }

/**
 * What [RewardCalibration.calibrate] found.
 *
 * @property weights the calibrated weights.
 * @property reward a reward function with [weights] and the environment's failure scenarios.
 * @property change per term, the root mean square of the change an action made to it at weight 1 (the switchover
 * term at the calibrated α, β and γ): the scale the weight divides by.
 * @property uncalibrated terms the sampled actions changed by less than [RewardCalibration.minChange], or not at all (without
 * failure scenarios, the switchover term): they keep the environment's weight.
 * @property transitions the number of actions sampled.
 */
class RewardCalibrationResult(
    val weights: RewardWeights,
    val reward: RewardFunction,
    val change: Map<RewardTerm, Double>,
    val uncalibrated: Set<RewardTerm>,
    val transitions: Int,
)

/**
 * Sets the reward weights for a topology and its traffic from sampled actions, instead of the starting values of
 * section 8 of the gap analysis. The terms are measured in different units (loss rates, budgets, Gbps, routers), and
 * how much an action changes each depends on the network: the tree cost δ in particular has no default that fits
 * every topology. The calibration therefore:
 *
 * 1. takes [walks] random walks of [walkLength] steps from the start state; in every state of a walk it carries out
 *    [actionsPerState] random allowed actions (not [EnvironmentAction.NoOp]) and continues from one of them;
 * 2. measures, per term at weight 1, the change every action made to the reward of the state it was taken in
 *    (for the reconfiguration term: the routers it changed);
 * 3. sets each term's weight to `share × target / rms(change)`, so that a typical action changes the term by its
 *    [RewardShares] part of [target]. The switchover term is measured last, with the calibrated α, β and γ.
 *
 * A term that the sampled actions did not change (e.g. headroom in a lightly loaded network), or by less than [minChange],
 * cannot be scaled: dividing by numerical noise would give it a huge weight. It keeps the environment's weight and is listed
 * in [RewardCalibrationResult.uncalibrated]. Calibrate on states like those
 * training will see: the weights fit the traffic and failures they were measured on.
 *
 * Every sampled action costs an evaluation (and, for router actions, the rebuild of every stream; see
 * [sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane.applyPolicy]), and every failure scenario one more per state.
 *
 * Example:
 * ```
 * val env = MulticastEnvironment(topology, state, reward = RewardFunction(scenarios = scenarios))
 * val calibration = RewardCalibration(seed = 7).calibrate(env, state)
 * val calibrated = MulticastEnvironment(topology, state, reward = calibration.reward)
 * ```
 *
 * @property shares the part of [target] each term's typical change should be.
 * @property target the typical change of the whole reward an action should make.
 * @property walks the number of random walks.
 * @property walkLength the states visited per walk.
 * @property actionsPerState the actions sampled in every state.
 * @property seed the seed of the walks.
 * @property minChange the smallest typical change, at weight 1, that a term is calibrated on.
 */
class RewardCalibration(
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
        require(walks > 0 && walkLength > 0 && actionsPerState > 0) { "Walks, their length and the actions per state must be positive" }
        require(minChange >= 0 && minChange.isFinite()) { "The smallest change must be finite and not negative" }
    }

    /** Weights for [environment]'s topology and traffic, measured from [start]. */
    fun calibrate(
        environment: MulticastEnvironment,
        start: NetworkState,
    ): RewardCalibrationResult {
        Logger.debug { "Calibrating: $walks walks of $walkLength states, $actionsPerState actions each, seed $seed" }
        val base = environment.reward.weights
        val scenarios = environment.reward.scenarios
        val unit =
            RewardTerm.entries
                .filter { it != RewardTerm.SWITCHOVER }
                .fold(base.copy(switchover = 0.0)) { weights, term -> weights.withWeight(term, 1.0) }
        val raw = RewardFunction(unit)
        val random = Random(seed)
        val windows = RewardFunction(base, scenarios)
        val measureWindows = scenarios.isNotEmpty() && shares.switchover > 0

        // Per term, the sum of the squared changes at weight 1; per sampled action, the changes of the switchover
        // windows' loss, delay and jitter sums, which the θ term weighs by the α, β and γ calibrated below. Only
        // numbers are kept: an evaluated state is large.
        val squares = DoubleArray(RewardTerm.entries.size)
        val windowChanges = ArrayList<DoubleArray>()
        var samples = 0
        repeat(walks) {
            var state = start
            var remainingSteps = walkLength
            while (remainingSteps > 0) {
                remainingSteps--
                val metrics = environment.metrics(state)
                val before = raw.of(metrics)
                val beforeWindows = if (measureWindows) windows.switchoverWindows(metrics) else null
                val mask = environment.mask(state)
                val allowed =
                    (0 until environment.actionSpace.size).filter { mask[it] && environment.actionSpace[it] != EnvironmentAction.NoOp }
                if (allowed.isEmpty()) break
                val taken = (0 until actionsPerState).map { allowed[random.nextInt(allowed.size)] }.distinct()
                val continueWith = random.nextInt(taken.size)
                var next = state
                taken.forEachIndexed { i, index ->
                    val t = environment.apply(state, index)
                    val after = raw.of(t.metrics, t.reconfiguration)
                    RewardTerm.entries.forEach { term ->
                        val d = after[term] - if (term == RewardTerm.RECONFIGURATION) 0.0 else before[term]
                        squares[term.ordinal] += d * d
                    }
                    if (beforeWindows != null) {
                        val afterWindows = windows.switchoverWindows(t.metrics)
                        windowChanges += DoubleArray(3) { afterWindows[it] - beforeWindows[it] }
                    }
                    samples++
                    if (i == continueWith) next = t.after
                }
                state = next
            }
        }
        require(samples > 0) { "No allowed action in the start state: nothing to calibrate on" }

        val change = HashMap<RewardTerm, Double>()
        val uncalibrated = LinkedHashSet<RewardTerm>()
        var weights = base

        fun scale(
            term: RewardTerm,
            rms: Double,
        ) {
            change[term] = rms
            when {
                shares[term] == 0.0 -> weights = weights.withWeight(term, 0.0)
                rms > 0 && rms >= minChange && rms.isFinite() -> weights = weights.withWeight(term, shares[term] * target / rms)
                else -> uncalibrated += term
            }
        }
        RewardTerm.entries
            .filter { it != RewardTerm.SWITCHOVER }
            .forEach { scale(it, sqrt(squares[it.ordinal] / samples)) }

        // The switchover term weighs α, β and γ: measured with the calibrated ones, θ = 1.
        val switchover =
            windowChanges.sumOf { d ->
                val change = weights.loss * d[0] + weights.delay * d[1] + weights.jitter * d[2]
                change * change
            }
        scale(RewardTerm.SWITCHOVER, if (windowChanges.isEmpty()) 0.0 else sqrt(switchover / samples))
        Logger.info { "Calibrated the reward weights on $samples transitions" }
        Logger.debug { "Calibrated weights: $weights; typical changes: ${change.toSortedMap()}; not calibrated: $uncalibrated" }
        return RewardCalibrationResult(weights, RewardFunction(weights, scenarios), change, uncalibrated, samples)
    }
}

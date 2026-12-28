package sk.open.mnetcast.jungle.simulator.env

import org.tinylog.kotlin.Logger
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane
import sk.open.mnetcast.jungle.simulator.routing.Routing
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.settings.ApplicationSettings
import sk.open.mnetcast.jungle.simulator.settings.FailureScenario

/**
 * One action carried out: the state before and after, what changed in the routers and the reward of the new state.
 *
 * @property before the state the action was taken in.
 * @property action the action.
 * @property after the resulting state.
 * @property reconfiguration what the action changed in the routers.
 * @property reward the reward of [after], with [reconfiguration] as its ζ term.
 * @property metrics the evaluation of [after], for its observation ([MulticastEnvironment.observe]).
 */
class Transition(
    val before: NetworkState,
    val action: EnvironmentAction,
    val after: NetworkState,
    val reconfiguration: Reconfiguration,
    val reward: RewardBreakdown,
    val metrics: StateMetrics,
)

private data class ConfiguredEnvironment(
    val control: MulticastControlPlane,
    val actionSpace: ActionSpace,
    val reward: RewardFunction,
    val masker: ActionMasker,
    val encoder: ObservationEncoder,
)

private fun configuredEnvironment(
    topology: Topology,
    initial: NetworkState,
    settings: ApplicationSettings,
    scenarios: List<FailureScenario>,
    given: Routing?,
): ConfiguredEnvironment {
    val options = settings.environment
    val routing = given ?: Routing(topology, tieBreak = options.routingTieBreak)
    require(routing.tieBreak == options.routingTieBreak) {
        "The routing breaks ties by ${routing.tieBreak}, the settings by ${options.routingTieBreak}"
    }
    val control = MulticastControlPlane(routing, exact = options.exactControlPlane)
    return ConfiguredEnvironment(
        control = control,
        actionSpace = ActionSpace.of(topology, initial, options.actionSpace),
        reward = settings.newRewardFunction(scenarios),
        masker = ActionMasker(control, options.actionMaskLookahead, options.actionMaskOverridesBehindLoss),
        encoder = ObservationEncoder(options.observationDelayScale),
    )
}

/**
 * The environment layer over the simulation: maps a state to an observation and an action mask, and a state and
 * an action to the next state and its reward. It holds no state of its own between calls: there is no episode or
 * time (states are steady states; section 1 of the gap analysis), so the caller decides where an episode starts,
 * which state an action is taken in, and when to stop.
 *
 * Example:
 * ```
 * val env = MulticastEnvironment(topology, initial)
 * var state = initial
 * repeat(100) {
 *     val observation = env.observe(state)
 *     val mask = env.mask(state)
 *     val index = policy.choose(observation, mask)
 *     val transition = env.apply(state, index)
 *     learn(observation, index, transition.reward.total)
 *     state = transition.after
 * }
 * ```
 *
 * @property topology the network.
 * @property actionSpace the numbered actions; by default every lever over [initial]'s streams.
 * @property control the control plane actions are carried out with; its routing's failures apply.
 * @property reward the reward function.
 * @property masker the action masks.
 * @property encoder the observation encoding.
 */
class MulticastEnvironment(
    val topology: Topology,
    initial: NetworkState,
    val control: MulticastControlPlane = MulticastControlPlane(Routing(topology)),
    val actionSpace: ActionSpace = ActionSpace.of(topology, initial),
    val reward: RewardFunction = RewardFunction(),
    val masker: ActionMasker = ActionMasker(control),
    val encoder: ObservationEncoder = ObservationEncoder(),
) {
    /**
     * Builds all environment components from one reusable application settings snapshot.
     *
     * The control plane uses `routing`, which must be over `topology` and break ties as the settings do; `null` = a new
     * one. Pass the one `initial` was generated with
     * ([sk.open.mnetcast.jungle.simulator.generator.state.NetworkStateGenerator]): it keeps the background matrix prepared,
     * so that the first action does not have to prepare it again.
     */
    constructor(
        topology: Topology,
        initial: NetworkState,
        settings: ApplicationSettings,
        scenarios: List<FailureScenario> = emptyList(),
        routing: Routing? = null,
    ) : this(topology, initial, configuredEnvironment(topology, initial, settings, scenarios, routing))

    @Suppress("unused")
    private constructor(
        topology: Topology,
        initial: NetworkState,
        components: ConfiguredEnvironment,
    ) : this(topology, initial, components.control, components.actionSpace, components.reward, components.masker, components.encoder)

    init {
        require(control.routing.topology === topology) { "The control plane must route over the environment's topology" }
        require(masker.control === control) { "The masker must use the environment's control plane" }
        require(initial.topologyName == topology.name) {
            "State of topology '${initial.topologyName}' does not belong to '${topology.name}'"
        }
    }

    /** The evaluation of the state last asked about, so that observing, masking and rewarding it evaluate it once. */
    @Volatile
    private var last: StateMetrics? = null

    /** The evaluation of [state]: computed lazily, shared with the last call about the same state object. */
    fun metrics(state: NetworkState): StateMetrics =
        last?.takeIf { it.state === state } ?: StateMetrics(state, control.routing).also { last = it }

    /** What the agent sees of [state]. */
    fun observe(state: NetworkState): Observation {
        Logger.debug { "Observing a state of ${state.streams.size} streams" }
        return encoder.encode(metrics(state))
    }

    /** Which of [actionSpace]'s actions are allowed in [state]. */
    fun mask(state: NetworkState): BooleanArray =
        masker.mask(state, actionSpace).also { mask -> Logger.debug { "Mask allows ${mask.count { it }} of ${mask.size} actions" } }

    /** The reward of [state] as it is, without a reconfiguration term: e.g. for the first state of an episode. */
    fun rewardOf(state: NetworkState): RewardBreakdown = reward.of(metrics(state)).also { Logger.debug { "Reward ${it.total}: $it" } }

    /** [apply] of the action numbered [index] in [actionSpace]. */
    fun apply(
        state: NetworkState,
        index: Int,
    ): Transition = apply(state, actionSpace[index])

    /**
     * [action] carried out in [state]: the next state, what changed in the routers, and the next state's reward.
     * The action is not checked against the mask; a masked one is carried out if the control plane accepts it.
     */
    fun apply(
        state: NetworkState,
        action: EnvironmentAction,
    ): Transition {
        val next = action.applyTo(state, control)
        val reconfiguration = Reconfiguration.between(state, next)
        val metrics = metrics(next)
        val breakdown = reward.of(metrics, reconfiguration)
        Logger.debug { "Applied $action: reward ${breakdown.total}, ${reconfiguration.routers.size} routers reconfigured" }
        Logger.trace { "Transition: $breakdown, $reconfiguration, ${metrics.summary}" }
        return Transition(state, action, next, reconfiguration, breakdown, metrics)
    }
}

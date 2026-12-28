package sk.open.mnetcast.jungle.simulator.api.session

import org.tinylog.kotlin.Logger
import sk.open.mnetcast.jungle.simulator.api.dto.CalibrateRequest
import sk.open.mnetcast.jungle.simulator.api.dto.CreateSessionRequest
import sk.open.mnetcast.jungle.simulator.env.ActionMasker
import sk.open.mnetcast.jungle.simulator.env.ActionSpace
import sk.open.mnetcast.jungle.simulator.env.EnvironmentAction
import sk.open.mnetcast.jungle.simulator.env.MaskReason
import sk.open.mnetcast.jungle.simulator.env.MulticastEnvironment
import sk.open.mnetcast.jungle.simulator.env.Observation
import sk.open.mnetcast.jungle.simulator.env.ObservationEncoder
import sk.open.mnetcast.jungle.simulator.env.RewardBreakdown
import sk.open.mnetcast.jungle.simulator.env.RewardCalibration
import sk.open.mnetcast.jungle.simulator.env.RewardCalibrationResult
import sk.open.mnetcast.jungle.simulator.env.RewardFunction
import sk.open.mnetcast.jungle.simulator.env.StateMetrics
import sk.open.mnetcast.jungle.simulator.env.Transition
import sk.open.mnetcast.jungle.simulator.generator.state.NetworkStateGenerator
import sk.open.mnetcast.jungle.simulator.generator.topology.GalaxyTopologyGenerator
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.routing.MulticastControlPlane
import sk.open.mnetcast.jungle.simulator.routing.Routing
import sk.open.mnetcast.jungle.simulator.runtime.NetworkState
import sk.open.mnetcast.jungle.simulator.settings.ApplicationSettings
import sk.open.mnetcast.jungle.simulator.settings.RewardCalibrationSettings
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap

/**
 * The action mask of a state together with why each masked action is masked: index of the action to its
 * [MaskReason].
 */
class MaskWithReasons(
    val mask: BooleanArray,
    val reasons: Map<Int, MaskReason>,
)

/**
 * One RL use case: a generated topology, the environment components built from the session's settings, and the
 * current state. The environment itself holds no state between calls, so the session does: [step] advances
 * [current] (unless it is a what-if), [reset] takes it back to [initialState], [calibrate] replaces the reward.
 *
 * Every method is synchronized on the session, so concurrent clients see one consistent sequence of states, and
 * observing, masking and rewarding the current state evaluate it once (the environment's metrics cache).
 *
 * @property id the session's handle in the REST API, carried in the `Session-Id` header.
 * @property topology the generated network.
 * @property initialState the state the session was created with; [reset] returns to it and the calibration walks start from it.
 * @property control the control plane the actions are carried out with.
 * @property actionSpace the numbered actions.
 * @property masker the action masker.
 * @property encoder the observation encoder.
 * @property settings what the session was built from; fixed for its lifetime.
 */
class SimulationSession(
    val id: String,
    val topology: Topology,
    val initialState: NetworkState,
    val control: MulticastControlPlane,
    val actionSpace: ActionSpace,
    reward: RewardFunction,
    val masker: ActionMasker,
    val encoder: ObservationEncoder,
    val settings: SessionSettings,
) {
    private val lock = Any()
    private var environment = MulticastEnvironment(topology, initialState, control, actionSpace, reward, masker, encoder)
    private var current = initialState
    private var stepCount = 0L
    private var calibrated = false

    /** `true` once [calibrate] has replaced the reward. */
    val isCalibrated: Boolean get() = synchronized(lock) { calibrated }

    /** The state the session is on. */
    val state: NetworkState get() = synchronized(lock) { current }

    /** The session's version: bumped on every committed [step], 0 again after a [reset]. */
    val version: Long get() = synchronized(lock) { stepCount }

    /** The evaluation of the current state, computed once and shared with [observe], [mask] and [reward]. */
    fun metrics(): StateMetrics = synchronized(lock) { environment.metrics(current) }

    /** What an agent sees of the current state. */
    fun observe(): Observation = synchronized(lock) { environment.observe(current) }

    /** Which of [actionSpace]'s actions are allowed in the current state. */
    fun mask(): BooleanArray = synchronized(lock) { environment.mask(current) }

    /** The mask of the current state, with the reason of every masked action. */
    fun maskWithReasons(): MaskWithReasons =
        synchronized(lock) {
            val reasons = LinkedHashMap<Int, MaskReason>()
            val mask = BooleanArray(actionSpace.size)
            actionSpace.actions.forEachIndexed { i, action ->
                val reason = masker.reason(current, action)
                mask[i] = reason == null
                if (reason != null) reasons[i] = reason
            }
            MaskWithReasons(mask, reasons)
        }

    /** The reward of the current state as it is, without a reconfiguration term. */
    fun reward(): RewardBreakdown = synchronized(lock) { environment.rewardOf(current) }

    /**
     * [action] carried out in the current state. A committed step makes after the session's current state and
     * bumps its version; a what-if leaves the session where it was.
     */
    fun step(
        action: EnvironmentAction,
        commit: Boolean,
    ): Transition =
        synchronized(lock) {
            val transition = environment.apply(current, action)
            if (commit) {
                current = transition.after
                stepCount++
            }
            Logger.debug { if (commit) "Committed the step as version $stepCount" else "Evaluated a what-if on version $stepCount" }
            transition
        }

    /**
     * Back to [initialState] and version 0, as the session was when created, without generating anything again. A
     * calibrated reward is kept: it belongs to the network, not to the steps taken.
     */
    fun reset() =
        synchronized(lock) {
            Logger.debug { "Resetting the session from version $stepCount" }
            current = initialState
            stepCount = 0
        }

    /**
     * Calibrate the reward weights from random walks over [initialState] (the state training starts from), and make
     * the calibrated reward the session's.
     */
    fun calibrate(calibration: RewardCalibration): RewardCalibrationResult =
        synchronized(lock) {
            val result = calibration.calibrate(environment, initialState)
            environment = MulticastEnvironment(topology, initialState, control, actionSpace, result.reward, masker, encoder)
            calibrated = true
            result
        }
}

/** The sessions of the REST API, by id. */
class SessionStore {
    private val sessions = ConcurrentHashMap<String, SimulationSession>()

    /**
     * Generate a topology and a state for [request], build the environment, and register the session. Everything is
     * built from [server]'s settings with the request's overrides applied. [id] must be new.
     */
    fun create(
        request: CreateSessionRequest,
        server: ApplicationSettings,
        id: String = UUID.randomUUID().toString(),
    ): SimulationSession {
        val settings = SessionSettings.of(server, request.settings)
        Logger.debug { "Creating a session with $settings" }
        val topology =
            GalaxyTopologyGenerator(
                clusterCount = request.topology.clusterCount,
                meanGalaxySize = request.topology.meanGalaxySize,
                meanClusterSize = request.topology.meanClusterSize,
                seed = request.topology.seed,
                settings = settings.generators.galaxy,
            ).generate(request.topology.name)
        // Fail fast on failure scenarios naming unknown links or routers: the reward would meet them later anyway.
        request.failureScenarios.forEach { scenario ->
            Routing(topology, scenario.failedLinks, settings.environment.routingTieBreak, scenario.failedRouters)
        }
        val options = settings.environment
        // Shared by the generator and the control plane, so that the background matrix is prepared only once.
        val routing = Routing(topology, tieBreak = options.routingTieBreak)
        val state =
            NetworkStateGenerator(
                topology,
                meanInterfaceLoad = request.state.meanInterfaceLoad,
                streamCount = request.state.streamCount,
                meanStreamBandwidth = request.state.meanStreamBandwidth,
                meanSubscribersPerStream = request.state.meanSubscribersPerStream,
                meanReplicationPointsPerStream = request.state.meanReplicationPointsPerStream,
                seed = request.state.seed,
                ecmpTieBreak = options.routingTieBreak,
                settings = settings.generators.networkState,
                routing = routing,
            ).generate()
        val control = MulticastControlPlane(routing, exact = options.exactControlPlane)
        val session =
            SimulationSession(
                id = id,
                topology = topology,
                initialState = state,
                control = control,
                actionSpace = ActionSpace.of(topology, state, options.actionSpace),
                reward = RewardFunction(options.rewardWeights, request.failureScenarios),
                masker = ActionMasker(control, options.actionMaskLookahead, options.actionMaskOverridesBehindLoss),
                encoder = ObservationEncoder(options.observationDelayScale),
                settings = settings,
            )
        // Registered last, so that a refused calibration leaves no session behind.
        request.calibrate?.let { session.calibrate(calibrationOf(it, options.calibration)) }
        sessions[session.id] = session
        Logger.info {
            "Created the session: ${topology.routers.size} routers, ${topology.links.size} links, ${state.streams.size} streams, " +
                "${session.actionSpace.size} actions"
        }
        return session
    }

    /** The session with [id]. @throws NoSuchElementException if there is none. */
    fun get(id: String): SimulationSession = sessions[id] ?: throw NoSuchElementException("No session '$id'")

    /** All live sessions. */
    fun list(): List<SimulationSession> = sessions.values.toList()

    /** Drop the session with [id]; `true` when there was one. */
    fun remove(id: String): Boolean = (sessions.remove(id) != null).also { if (it) Logger.info("Dropped the session") }

    /** Number of live sessions. */
    val count: Int get() = sessions.size
}

/** [overrides] applied to the calibration settings [base]: every `null` keeps the setting's value. */
internal fun calibrationOf(
    overrides: CalibrateRequest,
    base: RewardCalibrationSettings,
): RewardCalibration =
    RewardCalibration(
        shares = base.shares,
        target = overrides.target ?: base.target,
        walks = overrides.walks ?: base.walks,
        walkLength = overrides.walkLength ?: base.walkLength,
        actionsPerState = overrides.actionsPerState ?: base.actionsPerState,
        seed = overrides.seed ?: base.seed,
        minChange = base.minChange,
    )

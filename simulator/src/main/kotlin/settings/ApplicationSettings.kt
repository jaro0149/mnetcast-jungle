package sk.open.mnetcast.jungle.simulator.settings

import kotlinx.serialization.Serializable
import sk.open.mnetcast.jungle.simulator.env.RewardCalibration
import sk.open.mnetcast.jungle.simulator.env.RewardFunction
import sk.open.mnetcast.jungle.simulator.runtime.PARALLEL_PROPERTY

/** All startup policy profiles used by a simulator application. */
@Serializable
data class ApplicationSettings(
    val generators: GeneratorSettings = GeneratorSettings(),
    val environment: EnvironmentSettings = EnvironmentSettings(),
    val parallel: ParallelSettings = ParallelSettings(),
    val api: ApiSettings = ApiSettings(),
    val logging: LoggingSettings = LoggingSettings(),
) {
    /** A new calibration policy; call it separately for each network/use case. */
    fun newRewardCalibration(): RewardCalibration = environment.calibration.create()

    /** A reward function using these fallback weights and caller-provided, use-case-specific failures. */
    fun newRewardFunction(scenarios: List<FailureScenario> = emptyList()): RewardFunction =
        RewardFunction(environment.rewardWeights, scenarios)

    companion object {
        /** Loads settings from process environment variables, falling back to library defaults. */
        fun loadFromEnvironment(environment: Map<String, String> = System.getenv()): ApplicationSettings {
            val settings = fromEnvironment(environment)
            if (PARALLEL_EVALUATION_ENV in environment) settings.parallel.applyToRuntime()
            return settings
        }

        /** Parses a supplied environment snapshot without changing process-wide state. */
        fun fromEnvironment(environment: Map<String, String>): ApplicationSettings {
            val defaults = ApplicationSettings(parallel = ParallelSettings(System.getProperty(PARALLEL_PROPERTY) != "false"))
            return EnvironmentVariableDecoder(environment).decode(defaults)
        }
    }
}

/** Reusable generator profiles; per-use-case sizes, counts and seeds remain generator arguments. */
@Serializable
data class GeneratorSettings(
    val galaxy: GalaxySettings = GalaxySettings(),
    val networkState: NetworkStateSettings = NetworkStateSettings(),
)

/** Process-wide parallel evaluation policy. */
@Serializable
data class ParallelSettings(
    val enabled: Boolean = true,
) {
    /** Applies this option to the simulator's existing system-property switch. */
    fun applyToRuntime() {
        System.setProperty(PARALLEL_PROPERTY, enabled.toString())
    }
}

/** Environment variable controlling parallel evaluation, for example `MNETCAST_PARALLEL_ENABLED=false`. */
const val PARALLEL_EVALUATION_ENV = "MNETCAST_PARALLEL_ENABLED"
